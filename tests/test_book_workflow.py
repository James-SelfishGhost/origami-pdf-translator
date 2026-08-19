"""Contract tests for the production full-book stage adapters."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from origami_pdf import book_workflow
from origami_pdf.book_workflow import (
    REFERENCE_PAGES,
    BookStageWorker,
    BookWorkflowConfig,
    BookWorkflowError,
    book_page_paths,
    book_translation_dir,
    build_full_book_spec,
)
from origami_pdf.full_book import (
    BookStage,
    FullBookCancelled,
    FullBookRunSpec,
    PageRole,
    StageOutcomeStatus,
    StageTask,
    stage_config_identity,
)
from origami_pdf.manifest import PageArtifact, RenderManifest, atomic_write_json
from origami_pdf.ocr import (
    BackendMetadata,
    OCRPage,
    OCRRegion,
    normalize_box,
    write_ocr_page,
)
from origami_pdf.rendering.audit import AuditStatus
from origami_pdf.translation.corrective_vision import (
    VISION_CORRECTIVE_REPORT_NAME,
    VisionCorrectiveConfig,
    VisionCorrectiveReport,
)
from origami_pdf.translation.glossary import GlossaryArtifact
from origami_pdf.translation.models import (
    GlossaryEntry,
    GlossarySource,
    TranslationBatchResult,
    TranslationResult,
    TranslatorProvenance,
)
from origami_pdf.translation.openrouter import (
    DEFAULT_CORRECTIVE_FALLBACK_MODEL,
    ModelPricePolicy,
    TranslationConfigurationError,
    TranslationHTTPError,
    TranslationLengthError,
    TranslationProviderError,
    TranslationRouteUnavailableError,
    TranslationSchemaError,
    TranslationTransientProviderError,
    TranslationTransportError,
)
from origami_pdf.translation.scorecard import (
    RegionTranslationScore,
    TranslationCriterion,
    TranslationScorecard,
)
from origami_pdf.translation.vision import VisionCandidate
from origami_pdf.translation.workflow import (
    PacketTranslationPage,
    TranslationArtifact,
    TranslationChunkArtifact,
    TranslationFallbackError,
    TranslationPacketError,
    TranslationPacketManifest,
)

DOCUMENT_ID = "a" * 64
PAGE_COUNT = 6
MODEL = "z-ai/glm-5.2"
PROMPT_VERSION = "origami-translation-v7"

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


# --------------------------------------------------------------------------- #
# Fixtures and builders
# --------------------------------------------------------------------------- #


def backend_metadata() -> BackendMetadata:
    return BackendMetadata(name="fake", version="1", device="cpu", details={})


def ocr_page(page_index: int, image_sha256: str) -> OCRPage:
    metadata = backend_metadata()
    region = OCRRegion(
        region_id=f"p{page_index + 1:04d}-r0001",
        page_index=page_index,
        polygon=normalize_box([10.0, 10.0, 90.0, 40.0], width_px=100, height_px=100),
        text="山折りにする",
        reading_order=0,
        backend=metadata,
    )
    return OCRPage(
        document_id=DOCUMENT_ID,
        source_image_sha256=image_sha256,
        page_index=page_index,
        width_px=100,
        height_px=100,
        regions=(region,),
        backend=metadata,
    )


def translation_artifact(
    page_index: int, image_sha256: str, *, needs_review: bool = False
) -> TranslationArtifact:
    region_id = f"p{page_index + 1:04d}-r0001"
    provenance = TranslatorProvenance(
        requested_model=MODEL,
        resolved_model=MODEL,
        provider="fake",
        prompt_version=PROMPT_VERSION,
    )
    result = TranslationResult(
        region_id=region_id,
        source_text="山折りにする",
        english="Mountain fold.",
        glossary_terms=[],
        preserve_tokens=[],
        confidence="high",
        ambiguities=[],
        needs_review=needs_review,
        review_reason="ambiguous source" if needs_review else None,
        translator=provenance,
    )
    return TranslationArtifact(
        document_id=DOCUMENT_ID,
        source_image_sha256=image_sha256,
        request_sha256=hashlib.sha256(f"request-{page_index}".encode()).hexdigest(),
        zdr=True,
        model=MODEL,
        prompt_version=PROMPT_VERSION,
        page_index=page_index,
        source_region_ids=[region_id],
        result=TranslationBatchResult(
            requested_region_ids=[region_id],
            results=[result],
            provenance=provenance,
            cost=0.001,
        ),
    )


def accepted_glossary(*, document_id: str = DOCUMENT_ID) -> GlossaryArtifact:
    return GlossaryArtifact(
        document_id=document_id,
        glossary_version="origami-fukui-v1",
        reviewer="reviewer",
        reviewed_at=datetime(2026, 8, 1, tzinfo=UTC),
        entries=[
            GlossaryEntry(
                source_term="山折り",
                english="mountain fold",
                status="accepted",
                sources=[
                    GlossarySource(
                        page_index=8,
                        region_id="p0009-r0001",
                        evidence_text="山折り",
                    )
                ],
            )
        ],
    )


@dataclass(frozen=True, slots=True)
class Run:
    """One prepared content-addressed run directory."""

    root: Path
    source_pdf: Path
    config: BookWorkflowConfig
    spec: FullBookRunSpec
    glossary: GlossaryArtifact

    def paths(self, page_index: int):
        return book_page_paths(
            self.root,
            page_index,
            dpi=self.config.dpi,
            ocr_backend=self.config.ocr_backend,
        )

    def write_image(self, page_index: int, payload: bytes = b"page-image") -> str:
        paths = self.paths(page_index)
        image = paths.page_dir / f"source-{self.config.dpi}dpi.png"
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(payload + str(page_index).encode())
        return hashlib.sha256(image.read_bytes()).hexdigest()

    def write_render_manifest(self, page_indexes: list[int]) -> None:
        pages = []
        for page_index in page_indexes:
            paths = self.paths(page_index)
            image = paths.page_dir / f"source-{self.config.dpi}dpi.png"
            pages.append(
                PageArtifact(
                    page_index=page_index,
                    width_px=100,
                    height_px=100,
                    source_image=image.relative_to(self.root).as_posix(),
                    sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                )
            )
        atomic_write_json(
            self.root / f"render-{self.config.dpi}dpi.json",
            RenderManifest(
                document_id=DOCUMENT_ID,
                source_sha256=DOCUMENT_ID,
                dpi=self.config.dpi,
                pages=pages,
            ),
        )

    def write_ocr(self, page_index: int, image_sha256: str) -> None:
        write_ocr_page(
            self.paths(page_index).ocr_json, ocr_page(page_index, image_sha256)
        )

    def prepare_pages(self, page_indexes: list[int]) -> dict[int, str]:
        digests = {index: self.write_image(index) for index in page_indexes}
        self.write_render_manifest(page_indexes)
        for index, digest in digests.items():
            self.write_ocr(index, digest)
        return digests

    def task(
        self,
        stage: BookStage,
        page_index: int,
        *,
        attempt: int = 1,
        input_artifact=None,
    ) -> StageTask:
        return StageTask(
            spec=self.spec,
            run_root=self.root,
            page_index=page_index,
            stage=stage,
            attempt=attempt,
            input_identity="0" * 64 if input_artifact is None else input_artifact[1],
            config_identity=stage_config_identity(self.spec, stage),
            input_artifact=None if input_artifact is None else input_artifact[0],
        )


@pytest.fixture
def run(tmp_path: Path) -> Run:
    root = tmp_path / "runs" / DOCUMENT_ID
    root.mkdir(parents=True)
    source_pdf = root / "source.pdf"
    source_pdf.write_bytes(b"%PDF-1.7 fake")
    config = BookWorkflowConfig(reference_pages=(0, 2))
    glossary = accepted_glossary()
    spec = build_full_book_spec(
        config,
        document_id=DOCUMENT_ID,
        page_count=PAGE_COUNT,
        glossary=glossary,
        proof_config_sha256="b" * 64,
    )
    return Run(
        root=root,
        source_pdf=source_pdf,
        config=config,
        spec=spec,
        glossary=glossary,
    )


def worker(run: Run, **overrides) -> BookStageWorker:
    defaults = {
        "spec": run.spec,
        "run_root": run.root,
        "source_pdf": run.source_pdf,
        "glossary": run.glossary,
        "render_pages": _forbidden("render_pdf_pages"),
        "ocr_backend_factory": _forbidden("ocr backend construction"),
        "translate_packet": _forbidden("translate_ocr_packet"),
        "review_packet": _forbidden("review_translation_packet"),
        "render_proof": _forbidden("render_book_page_proof"),
    }
    defaults.update(overrides)
    return BookStageWorker(run.config, **defaults)


def _forbidden(name: str):
    def _call(*args, **kwargs):
        raise AssertionError(f"{name} must not be invoked")

    return _call


# --------------------------------------------------------------------------- #
# Render adoption
# --------------------------------------------------------------------------- #


def test_render_adopts_recorded_canonical_image_without_rendering(run: Run) -> None:
    run.write_image(0)
    run.write_render_manifest([0])

    outcome = worker(run)(run.task(BookStage.RENDER, 0))

    assert outcome.status is StageOutcomeStatus.COMPLETE
    assert outcome.output_artifact == "pages/p0001/source-300dpi.png"


def test_render_refuses_to_adopt_an_image_that_drifted_from_its_manifest(
    run: Run,
) -> None:
    run.write_image(0)
    run.write_render_manifest([0])
    image = run.paths(0).page_dir / "source-300dpi.png"
    image.write_bytes(b"tampered")
    calls: list[list[int]] = []

    def render_pages(path: Path, run_dir: Path, page_indexes: list[int], dpi: int):
        calls.append(page_indexes)
        image.write_bytes(b"re-rendered")
        return [
            PageArtifact(
                page_index=page_indexes[0],
                width_px=100,
                height_px=100,
                source_image=image.relative_to(run_dir).as_posix(),
                sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
            )
        ]

    outcome = worker(run, render_pages=render_pages)(run.task(BookStage.RENDER, 0))

    assert calls == [[0]]
    assert outcome.status is StageOutcomeStatus.COMPLETE
    manifest = RenderManifest.model_validate_json(
        (run.root / "render-300dpi.json").read_text(encoding="utf-8")
    )
    assert manifest.pages[0].sha256 == hashlib.sha256(b"re-rendered").hexdigest()


def test_render_records_every_new_page_in_one_manifest(run: Run) -> None:
    def render_pages(path: Path, run_dir: Path, page_indexes: list[int], dpi: int):
        page_index = page_indexes[0]
        image = run_dir / "pages" / f"p{page_index + 1:04d}" / f"source-{dpi}dpi.png"
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(f"page-{page_index}".encode())
        return [
            PageArtifact(
                page_index=page_index,
                width_px=100,
                height_px=100,
                source_image=image.relative_to(run_dir).as_posix(),
                sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
            )
        ]

    stage_worker = worker(run, render_pages=render_pages)
    for page_index in (1, 0):
        assert (
            stage_worker(run.task(BookStage.RENDER, page_index)).status
            is StageOutcomeStatus.COMPLETE
        )

    manifest = RenderManifest.model_validate_json(
        (run.root / "render-300dpi.json").read_text(encoding="utf-8")
    )
    assert [page.page_index for page in manifest.pages] == [0, 1]


# --------------------------------------------------------------------------- #
# OCR adoption
# --------------------------------------------------------------------------- #


def test_ocr_adopts_canonical_artifact_without_building_a_backend(run: Run) -> None:
    digest = run.write_image(0)
    run.write_ocr(0, digest)

    outcome = worker(run)(
        run.task(
            BookStage.OCR,
            0,
            input_artifact=("pages/p0001/source-300dpi.png", digest),
        )
    )

    assert outcome.status is StageOutcomeStatus.COMPLETE
    assert outcome.output_artifact == "pages/p0001/ocr/yomitoku.json"


def test_ocr_rejects_an_artifact_produced_from_another_image(run: Run) -> None:
    digest = run.write_image(0)
    run.write_ocr(0, "c" * 64)
    recognized: list[int] = []

    class Backend:
        metadata = backend_metadata()

        def recognize(
            self, image: Path, page_index: int, *, document_id: str
        ) -> OCRPage:
            recognized.append(page_index)
            return ocr_page(page_index, hashlib.sha256(image.read_bytes()).hexdigest())

    backend = Backend()
    outcome = worker(run, ocr_backend_factory=lambda: backend)(
        run.task(
            BookStage.OCR,
            0,
            input_artifact=("pages/p0001/source-300dpi.png", digest),
        )
    )

    assert recognized == [0]
    assert outcome.status is StageOutcomeStatus.COMPLETE
    from origami_pdf.ocr import read_ocr_page

    assert read_ocr_page(run.paths(0).ocr_json).source_image_sha256 == digest


def test_ocr_builds_exactly_one_backend_for_the_whole_run(run: Run) -> None:
    digests = {index: run.write_image(index) for index in (0, 1)}
    constructed: list[int] = []

    class Backend:
        metadata = backend_metadata()

        def recognize(
            self, image: Path, page_index: int, *, document_id: str
        ) -> OCRPage:
            return ocr_page(page_index, hashlib.sha256(image.read_bytes()).hexdigest())

    def factory():
        constructed.append(1)
        return Backend()

    stage_worker = worker(run, ocr_backend_factory=factory)
    for page_index, digest in digests.items():
        stage_worker(
            run.task(
                BookStage.OCR,
                page_index,
                input_artifact=(
                    f"pages/p{page_index + 1:04d}/source-300dpi.png",
                    digest,
                ),
            )
        )

    assert constructed == [1]


# --------------------------------------------------------------------------- #
# Translation batch
# --------------------------------------------------------------------------- #


def packet_manifest(
    output_dir: Path, page_indexes: list[int], digests: dict[int, str]
) -> TranslationPacketManifest:
    pages = []
    for page_index in page_indexes:
        name = f"p{page_index + 1:04d}.translation.json"
        path = output_dir / name
        atomic_write_json(path, translation_artifact(page_index, digests[page_index]))
        pages.append(
            PacketTranslationPage(
                page_index=page_index,
                source_ocr_sha256=hashlib.sha256(str(page_index).encode()).hexdigest(),
                source_image_sha256=digests[page_index],
                request_sha256=hashlib.sha256(
                    f"request-{page_index}".encode()
                ).hexdigest(),
                translation_path=name,
                translation_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                estimated_cost=0.01,
                actual_cost=0.002,
                cache_hit=False,
                needs_review=0,
            )
        )
    return TranslationPacketManifest(
        document_id=DOCUMENT_ID,
        glossary_version="origami-fukui-v1",
        model=MODEL,
        prompt_version=PROMPT_VERSION,
        zdr=True,
        pages=pages,
        cache_hits=0,
        estimated_cost=round(0.01 * len(pages), 12),
        actual_cost=round(0.002 * len(pages), 12),
    )


def test_translation_is_one_batch_over_every_ocr_page_in_source_order(
    run: Run,
) -> None:
    digests = run.prepare_pages(list(range(PAGE_COUNT)))
    calls: list[dict[str, object]] = []

    def translate(ocr_paths, **kwargs):
        calls.append({"ocr_paths": list(ocr_paths), **kwargs})
        return packet_manifest(kwargs["output_dir"], list(range(PAGE_COUNT)), digests)

    stage_worker = worker(run, translate_packet=translate)
    outcomes = [
        stage_worker(run.task(BookStage.TRANSLATE, page_index))
        for page_index in (2, 0, 5, 1, 3, 4)
    ]

    assert len(calls) == 1
    call = calls[0]
    assert call["ocr_paths"] == [
        run.paths(index).ocr_json for index in range(PAGE_COUNT)
    ]
    assert call["output_dir"] == run.root / "full-book" / "translation"
    assert call["glossary"] is run.glossary
    assert call["model"] == MODEL
    assert call["prompt_version"] == PROMPT_VERSION
    assert call["zdr"] is True
    assert call["fallback_model"] == DEFAULT_CORRECTIVE_FALLBACK_MODEL
    assert call["fallback_price_policy"] is None
    assert call["max_regions_per_request"] == 20
    assert "max_estimated_run_dollars" not in call
    assert "max_estimated_request_dollars" not in call
    assert {outcome.status for outcome in outcomes} == {StageOutcomeStatus.COMPLETE}
    assert outcomes[1].output_artifact == "full-book/translation/p0001.translation.json"

    manifest = json.loads(
        (
            run.root / "full-book" / "translation" / "book.translation-manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert manifest["status"] == "complete"
    assert manifest["requested_pages"] == list(range(PAGE_COUNT))
    assert manifest["actual_cost"] == pytest.approx(0.012)


def test_translation_only_batches_pages_whose_ocr_exists(run: Run) -> None:
    digests = run.prepare_pages([0, 1, 2])
    seen: list[list[Path]] = []

    def translate(ocr_paths, **kwargs):
        seen.append(list(ocr_paths))
        return packet_manifest(kwargs["output_dir"], [0, 1, 2], digests)

    stage_worker = worker(run, translate_packet=translate)
    assert (
        stage_worker(run.task(BookStage.TRANSLATE, 0)).status
        is StageOutcomeStatus.COMPLETE
    )
    missing = stage_worker(run.task(BookStage.TRANSLATE, 4))
    assert seen == [[run.paths(index).ocr_json for index in (0, 1, 2)]]
    assert missing.status is StageOutcomeStatus.FAILED
    assert missing.retryable is False


def test_translation_refuses_a_glossary_from_another_document(run: Run) -> None:
    with pytest.raises(BookWorkflowError, match="another document"):
        BookStageWorker(
            run.config,
            spec=run.spec,
            run_root=run.root,
            source_pdf=run.source_pdf,
            glossary=accepted_glossary(document_id="d" * 64),
        )


def test_translation_refuses_non_reference_pages_before_the_reference_set(
    tmp_path: Path,
) -> None:
    root = tmp_path / "runs" / DOCUMENT_ID
    root.mkdir(parents=True)
    (root / "source.pdf").write_bytes(b"%PDF-1.7 fake")
    config = BookWorkflowConfig(reference_pages=(0, 2))
    glossary = accepted_glossary()
    spec = build_full_book_spec(
        config,
        document_id=DOCUMENT_ID,
        page_count=PAGE_COUNT,
        glossary=glossary,
        execute_pages=(3, 4),
        proof_config_sha256="b" * 64,
    )
    prepared = Run(
        root=root,
        source_pdf=root / "source.pdf",
        config=config,
        spec=spec,
        glossary=glossary,
    )
    prepared.prepare_pages([3, 4])

    outcome = worker(prepared)(prepared.task(BookStage.TRANSLATE, 3))

    assert outcome.status is StageOutcomeStatus.FAILED
    assert outcome.retryable is False
    assert "reference pages 1, 3" in (outcome.detail or "")


def test_translation_recovers_sibling_artifacts_after_a_route_failure(
    run: Run,
) -> None:
    digests = run.prepare_pages([0, 1, 2])

    def translate(ocr_paths, **kwargs):
        output_dir = kwargs["output_dir"]
        for page_index in (0, 1):
            atomic_write_json(
                output_dir / f"p{page_index + 1:04d}.translation.json",
                translation_artifact(page_index, digests[page_index]),
            )
        raise TranslationPacketError(
            [
                (
                    2,
                    TranslationRouteUnavailableError(
                        404,
                        "No endpoints found that can handle the requested parameters",
                    ),
                ),
            ]
        )

    stage_worker = worker(run, translate_packet=translate)
    settled = [
        stage_worker(run.task(BookStage.TRANSLATE, index)) for index in (0, 1, 2)
    ]

    assert settled[0].status is StageOutcomeStatus.COMPLETE
    assert settled[0].output_artifact == "full-book/translation/p0001.translation.json"
    assert settled[1].status is StageOutcomeStatus.COMPLETE
    assert settled[2].status is StageOutcomeStatus.FAILED
    assert settled[2].retryable is True

    manifest = json.loads(
        (
            run.root / "full-book" / "translation" / "book.translation-manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert manifest["status"] == "partial"
    assert [page["page_index"] for page in manifest["pages"]] == [0, 1]
    assert all(page["recovered"] for page in manifest["pages"])
    assert manifest["failures"][0]["retryable"] is True


def test_transient_primary_with_dead_fallback_retries_only_three_shared_epochs(
    run: Run,
) -> None:
    digests = run.prepare_pages([0, 1, 2])
    calls: list[list[Path]] = []
    recovered_bytes: dict[int, bytes] = {}

    def translate(ocr_paths, **kwargs):
        calls.append(list(ocr_paths))
        output_dir = kwargs["output_dir"]
        if len(calls) == 1:
            page_index = 0
            path = output_dir / f"p{page_index + 1:04d}.translation.json"
            atomic_write_json(
                path, translation_artifact(page_index, digests[page_index])
            )
            recovered_bytes[page_index] = path.read_bytes()
        else:
            for page_index, expected in recovered_bytes.items():
                path = output_dir / f"p{page_index + 1:04d}.translation.json"
                assert path.read_bytes() == expected
        raise TranslationPacketError(
            [
                (
                    page_index,
                    TranslationFallbackError(
                        primary_model=MODEL,
                        primary_error=TranslationTransientProviderError(
                            "finish_reason=error"
                        ),
                        fallback_model=DEFAULT_CORRECTIVE_FALLBACK_MODEL,
                        fallback_error=TranslationRouteUnavailableError(
                            404,
                            "No endpoints found that can handle the requested "
                            "parameters",
                        ),
                    ),
                )
                for page_index in (1, 2)
            ]
        )

    stage_worker = worker(run, translate_packet=translate)
    for attempt in (1, 2, 3, 4):
        for page_index in (1, 2):
            failed = stage_worker(
                run.task(BookStage.TRANSLATE, page_index, attempt=attempt)
            )
            assert failed.status is StageOutcomeStatus.FAILED
            assert failed.retryable is True

    assert len(calls) == 3
    assert all(
        call == [run.paths(index).ocr_json for index in (0, 1, 2)] for call in calls
    )
    recovered = stage_worker(run.task(BookStage.TRANSLATE, 0, attempt=4))
    assert recovered.status is StageOutcomeStatus.COMPLETE
    assert recovered.output_artifact == "full-book/translation/p0001.translation.json"
    for page_index, expected in recovered_bytes.items():
        path = (
            run.root
            / "full-book"
            / "translation"
            / f"p{page_index + 1:04d}.translation.json"
        )
        assert path.read_bytes() == expected


def test_translation_does_not_recover_an_artifact_from_another_configuration(
    run: Run,
) -> None:
    digests = run.prepare_pages([0])
    stale = translation_artifact(0, digests[0]).model_copy(
        update={"prompt_version": "origami-translation-v1"}
    )
    atomic_write_json(
        run.root / "full-book" / "translation" / "p0001.translation.json", stale
    )

    def translate(ocr_paths, **kwargs):
        raise TranslationTransportError("connection reset")

    outcome = worker(run, translate_packet=translate)(run.task(BookStage.TRANSLATE, 0))

    assert outcome.status is StageOutcomeStatus.FAILED
    assert outcome.retryable is False
    manifest = json.loads(
        (
            run.root / "full-book" / "translation" / "book.translation-manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert manifest["status"] == "failed"
    assert manifest["pages"] == []


@pytest.mark.parametrize(
    ("error", "retryable"),
    [
        (
            TranslationRouteUnavailableError(
                404,
                "No endpoints found that can handle the requested parameters",
            ),
            True,
        ),
        (TranslationTransportError("connection reset"), False),
        (TranslationHTTPError(408, "timeout"), True),
        (TranslationHTTPError(409, "request conflict"), True),
        (TranslationHTTPError(425, "too early"), True),
        (TranslationHTTPError(429, "rate limited"), True),
        (TranslationHTTPError(503, "unavailable"), True),
        (TranslationHTTPError(599, "upstream timeout"), True),
        (TranslationHTTPError(600, "invalid status"), False),
        (
            TranslationHTTPError(
                404, "No endpoints found that satisfy the max price for this request"
            ),
            False,
        ),
        (TranslationLengthError("finish_reason=length"), False),
        (TranslationTransientProviderError("finish_reason=error"), True),
        (TranslationProviderError("model refused the request"), False),
        (TranslationSchemaError("invalid model response"), True),
        (
            TranslationSchemaError("persisted chunk invariant", model_response=False),
            False,
        ),
        (TranslationHTTPError(400, "bad request"), False),
        (TranslationHTTPError(401, "unauthorized"), False),
        (TranslationConfigurationError("unsupported model"), False),
        (OSError("disk full"), False),
    ],
)
def test_retry_classification_preserves_transient_and_final_boundaries(
    run: Run, error: Exception, retryable: bool
) -> None:
    run.prepare_pages([0])

    def translate(ocr_paths, **kwargs):
        raise error

    outcome = worker(run, translate_packet=translate)(run.task(BookStage.TRANSLATE, 0))

    assert outcome.status is StageOutcomeStatus.FAILED
    assert outcome.retryable is retryable


def test_generic_deterministic_404_is_final(run: Run) -> None:
    run.prepare_pages([0])

    def translate(ocr_paths, **kwargs):
        raise TranslationHTTPError(404, "stored evidence was not found")

    outcome = worker(run, translate_packet=translate)(run.task(BookStage.TRANSLATE, 0))

    assert outcome.status is StageOutcomeStatus.FAILED
    assert outcome.retryable is False


# --------------------------------------------------------------------------- #
# Review batch
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class FakeReviewPage:
    page_index: int
    review_path: str
    revision_path: str
    reviewed_translation_path: str
    reviewed_translation_sha256: str
    scorecard_path: str
    review_request_sha256: str
    cache_hit: bool
    estimated_cost: float
    actual_cost: float | None
    needs_review: int
    consumed_dependencies: tuple[object, ...] = ()


@dataclass(frozen=True, slots=True)
class FakeReviewManifest:
    pages: tuple[FakeReviewPage, ...]
    cache_hits: int
    estimated_cost: float
    actual_cost: float | None


def write_review_outputs(
    output_dir: Path,
    page_indexes: list[int],
    digests: dict[int, str],
    unresolved: set[int],
) -> FakeReviewManifest:
    pages = []
    for page_index in page_indexes:
        label = f"p{page_index + 1:04d}"
        reviewed = output_dir / f"{label}.reviewed.json"
        atomic_write_json(
            reviewed,
            translation_artifact(
                page_index,
                digests[page_index],
                needs_review=page_index in unresolved,
            ),
        )
        scorecard = output_dir / f"{label}.scorecard.json"
        scorecard.write_text("{}", encoding="utf-8")
        review = output_dir / f"{label}.review.json"
        review.write_text("{}", encoding="utf-8")
        revision = output_dir / f"{label}.revisions.json"
        revision.write_text("{}", encoding="utf-8")
        pages.append(
            FakeReviewPage(
                page_index=page_index,
                review_path=review.name,
                revision_path=revision.name,
                reviewed_translation_path=reviewed.name,
                reviewed_translation_sha256=hashlib.sha256(
                    reviewed.read_bytes()
                ).hexdigest(),
                scorecard_path=scorecard.name,
                review_request_sha256=hashlib.sha256(
                    f"review-{page_index}".encode()
                ).hexdigest(),
                cache_hit=False,
                estimated_cost=0.01,
                actual_cost=0.003,
                needs_review=1 if page_index in unresolved else 0,
            )
        )
    return FakeReviewManifest(
        pages=tuple(pages),
        cache_hits=0,
        estimated_cost=round(0.01 * len(pages), 12),
        actual_cost=round(0.003 * len(pages), 12),
    )


def test_review_is_one_batch_and_propagates_unresolved_regions(run: Run) -> None:
    digests = run.prepare_pages(list(range(PAGE_COUNT)))
    for page_index in range(PAGE_COUNT):
        atomic_write_json(
            run.paths(page_index).translation_json,
            translation_artifact(page_index, digests[page_index]),
        )
    calls: list[dict[str, object]] = []

    def review(ocr_paths, translation_paths, **kwargs):
        calls.append(
            {
                "ocr_paths": list(ocr_paths),
                "translation_paths": list(translation_paths),
                **kwargs,
            }
        )
        return write_review_outputs(
            kwargs["output_dir"], list(range(PAGE_COUNT)), digests, {3}
        )

    stage_worker = worker(run, review_packet=review)
    outcomes = {
        page_index: stage_worker(run.task(BookStage.REVISE, page_index))
        for page_index in range(PAGE_COUNT)
    }

    assert len(calls) == 1
    call = calls[0]
    assert call["translation_paths"] == [
        run.paths(index).translation_json for index in range(PAGE_COUNT)
    ]
    assert call["output_dir"] == run.root / "full-book" / "review"
    assert call["model"] == run.config.review_model
    assert call["prompt_version"] == run.config.review_prompt_version
    assert (
        call["max_regions_per_review_request"]
        == run.config.max_regions_per_review_request
    )
    assert list(call["context_ocr_paths"]) == []
    assert outcomes[0].status is StageOutcomeStatus.COMPLETE
    assert outcomes[0].output_artifact == "full-book/review/p0001.reviewed.json"
    assert outcomes[3].status is StageOutcomeStatus.NEEDS_REVIEW
    assert "1 region(s) remain unresolved" in (outcomes[3].detail or "")


def test_review_supplies_neighbour_context_for_a_partial_selection(
    tmp_path: Path,
) -> None:
    root = tmp_path / "runs" / DOCUMENT_ID
    root.mkdir(parents=True)
    (root / "source.pdf").write_bytes(b"%PDF-1.7 fake")
    config = BookWorkflowConfig(reference_pages=(0, 2))
    glossary = accepted_glossary()
    spec = build_full_book_spec(
        config,
        document_id=DOCUMENT_ID,
        page_count=PAGE_COUNT,
        glossary=glossary,
        execute_pages=(2, 3),
        proof_config_sha256="b" * 64,
    )
    prepared = Run(
        root=root,
        source_pdf=root / "source.pdf",
        config=config,
        spec=spec,
        glossary=glossary,
    )
    digests = prepared.prepare_pages([1, 2, 3, 4])
    for page_index in (2, 3):
        atomic_write_json(
            prepared.paths(page_index).translation_json,
            translation_artifact(page_index, digests[page_index]),
        )
    captured: dict[str, object] = {}

    def review(ocr_paths, translation_paths, **kwargs):
        captured.update(kwargs)
        return write_review_outputs(kwargs["output_dir"], [2, 3], digests, set())

    worker(prepared, review_packet=review)(prepared.task(BookStage.REVISE, 2))

    assert list(captured["context_ocr_paths"]) == [
        prepared.paths(1).ocr_json,
        prepared.paths(4).ocr_json,
    ]


def test_review_recovers_reviewed_pages_after_an_aggregate_failure(run: Run) -> None:
    digests = run.prepare_pages([0, 1])
    for page_index in (0, 1):
        atomic_write_json(
            run.paths(page_index).translation_json,
            translation_artifact(page_index, digests[page_index]),
        )

    def review(ocr_paths, translation_paths, **kwargs):
        write_review_outputs(kwargs["output_dir"], [0], digests, {0})
        raise TranslationRouteUnavailableError(
            404, "No endpoints found that can handle the requested parameters"
        )

    stage_worker = worker(run, review_packet=review)
    first = stage_worker(run.task(BookStage.REVISE, 0))
    second = stage_worker(run.task(BookStage.REVISE, 1))

    assert first.status is StageOutcomeStatus.NEEDS_REVIEW
    assert first.output_artifact == "full-book/review/p0001.reviewed.json"
    assert second.status is StageOutcomeStatus.FAILED
    assert second.retryable is True
    manifest = json.loads(
        (run.root / "full-book" / "review" / "book.review-manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert manifest["status"] == "partial"
    assert manifest["needs_review"] == 1


def test_review_field_name_schema_retry_is_bounded_to_three_shared_epochs(
    run: Run,
) -> None:
    digests = run.prepare_pages([0, 1])
    for page_index in (0, 1):
        atomic_write_json(
            run.paths(page_index).translation_json,
            translation_artifact(page_index, digests[page_index]),
        )
    calls = 0

    def review(ocr_paths, translation_paths, **kwargs):
        nonlocal calls
        calls += 1
        raise TranslationSchemaError(
            "schema validation: response used 'id' instead of 'region_id'"
        )

    stage_worker = worker(run, review_packet=review)
    for attempt in (1, 2, 3, 4):
        for page_index in (0, 1):
            outcome = stage_worker(
                run.task(BookStage.REVISE, page_index, attempt=attempt)
            )
            assert outcome.status is StageOutcomeStatus.FAILED
            assert outcome.retryable is True

    assert calls == 3


# --------------------------------------------------------------------------- #
# Optional crop-vision correction
# --------------------------------------------------------------------------- #


def corrective_run(tmp_path: Path) -> Run:
    root = tmp_path / "runs" / DOCUMENT_ID
    root.mkdir(parents=True)
    source_pdf = root / "source.pdf"
    source_pdf.write_bytes(b"%PDF-1.7 fake")
    config = BookWorkflowConfig(
        reference_pages=(0,),
        vision_corrective=VisionCorrectiveConfig(
            candidate=VisionCandidate(
                model="fixture/vision",
                provider="fixture",
                endpoint_tag="fixture:vision",
                pricing_snapshot_utc="2026-08-16T00:00:00Z",
                input_usd_per_million_tokens=0.1,
                output_usd_per_million_tokens=0.2,
                internal_reasoning_usd_per_million_tokens=0.2,
                image_token_model="gemini3_fixed",
            )
        ),
    )
    glossary = accepted_glossary()
    spec = build_full_book_spec(
        config,
        document_id=DOCUMENT_ID,
        page_count=1,
        glossary=glossary,
        proof_config_sha256="b" * 64,
    )
    return Run(
        root=root,
        source_pdf=source_pdf,
        config=config,
        spec=spec,
        glossary=glossary,
    )


def prepare_corrective_inputs(prepared: Run, *, needs_review: bool) -> str:
    image_sha256 = prepared.prepare_pages([0])[0]
    paths = prepared.paths(0)
    draft = translation_artifact(0, image_sha256)
    reviewed = translation_artifact(0, image_sha256, needs_review=needs_review)
    atomic_write_json(paths.translation_json, draft)
    atomic_write_json(paths.reviewed_translation_json, reviewed)
    paths.review_json.write_text('{"review":"original"}\n', encoding="utf-8")
    paths.revision_json.write_text('{"revision":"original"}\n', encoding="utf-8")
    passed = TranslationCriterion(status="pass")
    score = RegionTranslationScore(
        region_id=reviewed.source_region_ids[0],
        source_meaning_preserved=passed,
        fold_type_and_direction=passed,
        reference_point_or_edge=passed,
        layer_repetition_and_symmetry=passed,
        measurements_and_labels_preserved=passed,
        terminology_consistency=passed,
        natural_concise_english=passed,
        safe_region_length=passed,
        disposition="needs_review" if needs_review else "accepted",
        notes="Editorial review is still required." if needs_review else None,
    )
    atomic_write_json(
        paths.scorecard_json,
        TranslationScorecard(
            document_id=DOCUMENT_ID,
            source_image_sha256=image_sha256,
            source_request_sha256=reviewed.request_sha256,
            page_index=0,
            requested_region_ids=reviewed.source_region_ids,
            regions=[score],
            reviewer="fixture-reviewer",
            reviewed_at=datetime(2026, 8, 16, tzinfo=UTC),
        ),
    )
    return image_sha256


def fake_corrective_report(requested_region_ids: list[str]):
    def correct(ocr, image, reviewed, scorecard, output_dir, *, config):
        output_dir.mkdir(parents=True, exist_ok=True)
        if requested_region_ids:
            report = SimpleNamespace(requested_region_ids=requested_region_ids)
            atomic_write_json(
                output_dir / VISION_CORRECTIVE_REPORT_NAME,
                {"requested_region_ids": requested_region_ids},
            )
            return report
        report = VisionCorrectiveReport(
            queue_path="vision-corrective.queue.json",
            queue_sha256="1" * 64,
            request_sha256="2" * 64,
            crop_manifest_path=None,
            crop_manifest_sha256=None,
            benchmark_report_path=None,
            benchmark_report_sha256=None,
            requested_region_ids=[],
            decisions=[],
            network_requests=0,
            cache_hits=0,
            estimated_network_cost=0.0,
            actual_network_cost=0.0,
            needs_review=0,
        )
        atomic_write_json(output_dir / VISION_CORRECTIVE_REPORT_NAME, report)
        return report

    return correct


def test_clear_empty_corrective_queue_completes_as_exact_passthrough(
    tmp_path: Path,
) -> None:
    prepared = corrective_run(tmp_path)
    prepare_corrective_inputs(prepared, needs_review=False)
    captured: dict[str, object] = {}

    def render_proof(source_pdf, page, run_root, **kwargs):
        captured["page"] = page
        return SimpleNamespace(
            status=AuditStatus.PASS,
            evidence_json="full-book/pages/p0001/page.evidence.json",
            detail=None,
        )

    stage_worker = worker(
        prepared,
        correct_vision=fake_corrective_report([]),
        review_with_vision=_forbidden("vision-informed semantic review"),
        render_proof=render_proof,
        ocr_backend_factory=lambda: object(),
    )
    outcome = stage_worker(prepared.task(BookStage.VISION_CORRECT, 0))

    assert outcome.status is StageOutcomeStatus.COMPLETE
    assert outcome.output_artifact == "full-book/vision-corrective/page-0001/stage.json"
    stage = json.loads(
        prepared.paths(0).vision_corrective_stage_json.read_text(encoding="utf-8")
    )
    assert stage["needs_review"] == 0
    assert stage["reviewed_translation"] == "full-book/review/p0001.reviewed.json"
    assert stage["revision"] == "full-book/review/p0001.revisions.json"
    assert stage["scorecard"] == "full-book/review/p0001.scorecard.json"
    assert (
        stage["reviewed_translation_sha256"]
        == hashlib.sha256(
            prepared.paths(0).reviewed_translation_json.read_bytes()
        ).hexdigest()
    )

    proof = stage_worker(prepared.task(BookStage.PROOF, 0))
    page_input = captured["page"]
    assert page_input.translation_json == Path("full-book/review/p0001.reviewed.json")
    assert page_input.revision_json == Path("full-book/review/p0001.revisions.json")
    assert page_input.scorecard_json == Path("full-book/review/p0001.scorecard.json")
    assert proof.status is StageOutcomeStatus.COMPLETE


def test_unresolved_nonvisual_empty_queue_gets_corrective_semantic_review(
    tmp_path: Path,
) -> None:
    prepared = corrective_run(tmp_path)
    image_sha256 = prepare_corrective_inputs(prepared, needs_review=True)
    calls: list[dict[str, object]] = []

    def review_correction(ocr_paths, translation_paths, **kwargs):
        calls.append({"translation_paths": list(translation_paths), **kwargs})
        manifest = write_review_outputs(
            kwargs["output_dir"], [0], {0: image_sha256}, set()
        )
        (kwargs["output_dir"] / "p0001.review.json").write_text(
            '{"review":"correction"}\n', encoding="utf-8"
        )
        return manifest

    outcome = worker(
        prepared,
        correct_vision=fake_corrective_report([]),
        review_with_vision=review_correction,
    )(prepared.task(BookStage.VISION_CORRECT, 0))

    assert outcome.status is StageOutcomeStatus.COMPLETE
    assert calls[0]["translation_paths"] == [
        prepared.paths(0).reviewed_translation_json
    ]
    assert calls[0]["vision_evidence_paths"] == {}
    stage = json.loads(
        prepared.paths(0).vision_corrective_stage_json.read_text(encoding="utf-8")
    )
    assert stage["needs_review"] == 0
    assert stage["reviewed_translation"].endswith(
        "/semantic-review/p0001.reviewed.json"
    )


def test_nonempty_corrective_queue_retains_vision_semantic_review(
    tmp_path: Path,
) -> None:
    prepared = corrective_run(tmp_path)
    image_sha256 = prepare_corrective_inputs(prepared, needs_review=True)
    calls: list[dict[str, object]] = []

    def review_with_vision(ocr_paths, translation_paths, **kwargs):
        calls.append({"translation_paths": list(translation_paths), **kwargs})
        manifest = write_review_outputs(
            kwargs["output_dir"], [0], {0: image_sha256}, set()
        )
        (kwargs["output_dir"] / "p0001.review.json").write_text(
            '{"review":"vision"}\n', encoding="utf-8"
        )
        return manifest

    outcome = worker(
        prepared,
        correct_vision=fake_corrective_report(["p0001-r0001"]),
        review_with_vision=review_with_vision,
    )(prepared.task(BookStage.VISION_CORRECT, 0))

    assert outcome.status is StageOutcomeStatus.COMPLETE
    assert len(calls) == 1
    assert calls[0]["translation_paths"] == [
        prepared.paths(0).reviewed_translation_json
    ]
    assert calls[0]["vision_evidence_paths"] == {
        0: prepared.paths(0).vision_corrective_report_json
    }
    stage = json.loads(
        prepared.paths(0).vision_corrective_stage_json.read_text(encoding="utf-8")
    )
    assert stage["reviewed_translation"].endswith(
        "/semantic-review/p0001.reviewed.json"
    )
    assert stage["needs_review"] == 0


def test_corrective_review_retries_once_to_verify_applied_correction(
    tmp_path: Path,
) -> None:
    prepared = corrective_run(tmp_path)
    image_sha256 = prepare_corrective_inputs(prepared, needs_review=True)
    calls: list[dict[str, object]] = []

    def review_correction(ocr_paths, translation_paths, **kwargs):
        calls.append({"translation_paths": list(translation_paths), **kwargs})
        blocked_pages = {0} if len(calls) == 1 else set()
        manifest = write_review_outputs(
            kwargs["output_dir"], [0], {0: image_sha256}, blocked_pages
        )
        (kwargs["output_dir"] / "p0001.review.json").write_text(
            '{"review":"correction"}\n', encoding="utf-8"
        )
        return manifest

    outcome = worker(
        prepared,
        correct_vision=fake_corrective_report(["p0001-r0001"]),
        review_with_vision=review_correction,
    )(prepared.task(BookStage.VISION_CORRECT, 0))

    assert outcome.status is StageOutcomeStatus.COMPLETE
    assert len(calls) == 2
    assert calls[1]["translation_paths"] == [
        prepared.paths(0).vision_reviewed_translation_json
    ]
    stage = json.loads(
        prepared.paths(0).vision_corrective_stage_json.read_text(encoding="utf-8")
    )
    assert stage["reviewed_translation"].endswith(
        "/semantic-review/verification-1/p0001.reviewed.json"
    )


#: The exact strict-schema rejection a corrective re-review can exhaust against.
PRESERVE_TOKEN_REJECTION = (
    "Structured review omitted preserve tokens for region p0001-r0001: ['IN']"
)


def test_exhausted_corrective_rejection_blocks_review_on_the_retained_source(
    tmp_path: Path,
) -> None:
    prepared = corrective_run(tmp_path)
    prepare_corrective_inputs(prepared, needs_review=True)
    calls = 0

    def review_correction(ocr_paths, translation_paths, **kwargs):
        nonlocal calls
        calls += 1
        raise TranslationSchemaError(PRESERVE_TOKEN_REJECTION)

    attempts = prepared.spec.max_attempts
    outcome = worker(
        prepared,
        correct_vision=fake_corrective_report(["p0001-r0001"]),
        review_with_vision=review_correction,
    )(prepared.task(BookStage.VISION_CORRECT, 0, attempt=attempts))

    assert calls == 1
    assert outcome.status is StageOutcomeStatus.NEEDS_REVIEW
    assert outcome.retryable is False
    assert outcome.output_artifact == "full-book/vision-corrective/page-0001/stage.json"
    detail = outcome.detail or ""
    assert f"exhausted {attempts} bounded attempt(s)" in detail
    assert "1 region(s) remain unresolved in the retained semantic review" in detail
    assert detail.endswith(f"TranslationSchemaError: {PRESERVE_TOKEN_REJECTION}")
    stage = json.loads(
        prepared.paths(0).vision_corrective_stage_json.read_text(encoding="utf-8")
    )
    assert stage["needs_review"] == 1
    assert stage["semantic_review"] == "full-book/review/p0001.review.json"
    assert stage["reviewed_translation"] == "full-book/review/p0001.reviewed.json"
    assert (
        stage["reviewed_translation_sha256"]
        == hashlib.sha256(
            prepared.paths(0).reviewed_translation_json.read_bytes()
        ).hexdigest()
    )


def test_corrective_rejection_still_retries_while_an_attempt_remains(
    tmp_path: Path,
) -> None:
    prepared = corrective_run(tmp_path)
    prepare_corrective_inputs(prepared, needs_review=True)

    def review_correction(ocr_paths, translation_paths, **kwargs):
        raise TranslationSchemaError(PRESERVE_TOKEN_REJECTION)

    assert prepared.spec.max_attempts > 1
    outcome = worker(
        prepared,
        correct_vision=fake_corrective_report(["p0001-r0001"]),
        review_with_vision=review_correction,
    )(prepared.task(BookStage.VISION_CORRECT, 0, attempt=1))

    assert outcome.status is StageOutcomeStatus.FAILED
    assert outcome.retryable is True
    assert PRESERVE_TOKEN_REJECTION in (outcome.detail or "")
    assert not prepared.paths(0).vision_corrective_stage_json.exists()


@pytest.mark.parametrize(
    "error",
    [
        TranslationSchemaError(
            "merged review chunks do not match the page: missing=['p0001-r0001']",
            model_response=False,
        ),
        TranslationLengthError("finish_reason=length"),
        TranslationRouteUnavailableError(
            404, "No endpoints found that can handle the requested parameters"
        ),
        TranslationTransportError("connection reset"),
    ],
)
def test_only_a_rejected_model_response_becomes_a_corrective_review_blocker(
    tmp_path: Path, error: Exception
) -> None:
    prepared = corrective_run(tmp_path)
    prepare_corrective_inputs(prepared, needs_review=True)

    def review_correction(ocr_paths, translation_paths, **kwargs):
        raise error

    outcome = worker(
        prepared,
        correct_vision=fake_corrective_report(["p0001-r0001"]),
        review_with_vision=review_correction,
    )(prepared.task(BookStage.VISION_CORRECT, 0, attempt=prepared.spec.max_attempts))

    assert outcome.status is StageOutcomeStatus.FAILED
    assert outcome.detail == f"{type(error).__name__}: {error}"
    assert not prepared.paths(0).vision_corrective_stage_json.exists()


def test_exhausted_verification_retains_the_first_corrective_review(
    tmp_path: Path,
) -> None:
    prepared = corrective_run(tmp_path)
    image_sha256 = prepare_corrective_inputs(prepared, needs_review=True)
    calls: list[Path] = []

    def review_correction(ocr_paths, translation_paths, **kwargs):
        calls.append(kwargs["output_dir"])
        if len(calls) == 1:
            return write_review_outputs(
                kwargs["output_dir"], [0], {0: image_sha256}, {0}
            )
        raise TranslationSchemaError(PRESERVE_TOKEN_REJECTION)

    outcome = worker(
        prepared,
        correct_vision=fake_corrective_report(["p0001-r0001"]),
        review_with_vision=review_correction,
    )(prepared.task(BookStage.VISION_CORRECT, 0, attempt=prepared.spec.max_attempts))

    assert len(calls) == 2
    assert outcome.status is StageOutcomeStatus.NEEDS_REVIEW
    detail = outcome.detail or ""
    assert "1 region(s) remain unresolved in the retained semantic review" in detail
    assert detail.endswith(f"TranslationSchemaError: {PRESERVE_TOKEN_REJECTION}")
    stage = json.loads(
        prepared.paths(0).vision_corrective_stage_json.read_text(encoding="utf-8")
    )
    assert stage["needs_review"] == 1
    assert stage["reviewed_translation"].endswith(
        "/semantic-review/p0001.reviewed.json"
    )
    assert stage["semantic_review"].endswith("/semantic-review/p0001.review.json")


# --------------------------------------------------------------------------- #
# Proof delegation
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class FakeProof:
    page_index: int
    status: AuditStatus
    evidence_json: str
    detail: str | None
    evidence: object | None = None


def prepare_proof_inputs(run: Run, page_index: int) -> None:
    digest = run.write_image(page_index)
    run.write_render_manifest([page_index])
    run.write_ocr(page_index, digest)
    paths = run.paths(page_index)
    atomic_write_json(paths.translation_json, translation_artifact(page_index, digest))
    atomic_write_json(
        paths.reviewed_translation_json, translation_artifact(page_index, digest)
    )
    paths.revision_json.write_text("{}", encoding="utf-8")
    paths.scorecard_json.write_text("{}", encoding="utf-8")


def test_proof_delegates_canonical_page_inputs_and_maps_a_pass(run: Run) -> None:
    prepare_proof_inputs(run, 0)
    captured: dict[str, object] = {}

    def render_proof(source_pdf, page, run_root, **kwargs):
        captured["source_pdf"] = source_pdf
        captured["page"] = page
        captured["run_root"] = run_root
        captured.update(kwargs)
        return FakeProof(
            page_index=page.page_index,
            status=AuditStatus.PASS,
            evidence_json="full-book/pages/page-0001/page.evidence.json",
            detail=None,
        )

    backend = object()
    outcome = worker(
        run, render_proof=render_proof, ocr_backend_factory=lambda: backend
    )(run.task(BookStage.PROOF, 0))

    page_input = captured["page"]
    assert page_input.page_index == 0
    assert page_input.source_image == Path("pages/p0001/source-300dpi.png")
    assert page_input.ocr_json == Path("pages/p0001/ocr/yomitoku.json")
    assert page_input.translation_json == Path("full-book/review/p0001.reviewed.json")
    assert page_input.revision_json == Path("full-book/review/p0001.revisions.json")
    assert page_input.scorecard_json == Path("full-book/review/p0001.scorecard.json")
    assert captured["ocr_backend"] is backend
    assert captured["input_root"] == run.root
    assert outcome.status is StageOutcomeStatus.COMPLETE
    assert outcome.output_artifact == "full-book/pages/page-0001/page.evidence.json"
    assert outcome.detail is None


def test_proof_maps_a_non_passing_audit_to_needs_review(run: Run) -> None:
    prepare_proof_inputs(run, 0)

    def render_proof(source_pdf, page, run_root, **kwargs):
        return FakeProof(
            page_index=page.page_index,
            status=AuditStatus.FAIL,
            evidence_json="full-book/pages/page-0001/page.evidence.json",
            detail="raster OCR found Japanese residue: r0001",
        )

    outcome = worker(
        run, render_proof=render_proof, ocr_backend_factory=lambda: object()
    )(run.task(BookStage.PROOF, 0))

    assert outcome.status is StageOutcomeStatus.NEEDS_REVIEW
    assert outcome.output_artifact == "full-book/pages/page-0001/page.evidence.json"
    assert outcome.detail == "raster OCR found Japanese residue: r0001"


def test_proof_maps_an_exact_residue_only_waiver_to_complete(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare_proof_inputs(run, 0)
    waiver = SimpleNamespace(page_index=0)
    page_result = object()
    residue_evidence = object()
    evidence = SimpleNamespace(result=page_result, residue_evidence=residue_evidence)
    captured: dict[str, object] = {}

    def render_proof(source_pdf, page, run_root, **kwargs):
        return FakeProof(
            page_index=page.page_index,
            status=AuditStatus.FAIL,
            evidence_json="full-book/pages/page-0001/page.evidence.json",
            detail="page proof audit is fail: ['raster_japanese_residue']",
            evidence=evidence,
        )

    def waiver_check(waivers, evidence, page_indexes, **kwargs):
        captured["waivers"] = waivers
        captured["evidence"] = evidence
        captured["page_indexes"] = page_indexes
        return SimpleNamespace(status=AuditStatus.PASS)

    def apply_waivers(pages, waivers, *, waivers_validated):
        captured["pages"] = pages
        captured["waivers_validated"] = waivers_validated
        return SimpleNamespace(statuses={0: AuditStatus.PASS})

    monkeypatch.setattr(book_workflow, "residue_waiver_check", waiver_check)
    monkeypatch.setattr(book_workflow, "effective_pages", apply_waivers)
    outcome = worker(
        run,
        decision=SimpleNamespace(residue_waivers=(waiver,)),
        render_proof=render_proof,
        ocr_backend_factory=lambda: object(),
    )(run.task(BookStage.PROOF, 0))

    assert outcome.status is StageOutcomeStatus.COMPLETE
    assert captured == {
        "waivers": (waiver,),
        "evidence": (residue_evidence,),
        "page_indexes": (0,),
        "pages": (page_result,),
        "waivers_validated": True,
    }


def test_proof_fails_when_a_reviewed_input_is_missing(run: Run) -> None:
    digest = run.write_image(0)
    run.write_ocr(0, digest)

    outcome = worker(run)(run.task(BookStage.PROOF, 0))

    assert outcome.status is StageOutcomeStatus.FAILED
    assert "reviewed translation" in (outcome.detail or "")


# --------------------------------------------------------------------------- #
# Configuration identity
# --------------------------------------------------------------------------- #


def stage_hashes(config: BookWorkflowConfig, glossary: GlossaryArtifact) -> dict:
    spec = build_full_book_spec(
        config,
        document_id=DOCUMENT_ID,
        page_count=PAGE_COUNT,
        glossary=glossary,
        proof_config_sha256="b" * 64,
    )
    return {stage: stage_config_identity(spec, stage) for stage in spec.stages}


def test_reference_pages_default_to_the_reviewed_terminology_set() -> None:
    assert REFERENCE_PAGES == (0, 8, 9, 12, 73, 80, 111)
    assert BookWorkflowConfig().reference_pages == REFERENCE_PAGES
    assert BookWorkflowConfig().fallback_model == DEFAULT_CORRECTIVE_FALLBACK_MODEL
    assert BookWorkflowConfig().max_attempts == 3


@pytest.mark.parametrize(
    ("change", "invalidated"),
    [
        ({"dpi": 400}, {BookStage.RENDER}),
        ({"ocr_lite": False}, {BookStage.OCR, BookStage.PROOF}),
        ({"ocr_device": "mps"}, {BookStage.OCR, BookStage.PROOF}),
        ({"translation_prompt_version": "v9"}, {BookStage.TRANSLATE}),
        ({"fallback_model": None}, {BookStage.TRANSLATE}),
        ({"max_regions_per_request": 10}, {BookStage.TRANSLATE}),
        ({"review_prompt_version": "review-v9"}, {BookStage.REVISE}),
        ({"max_regions_per_review_request": 9}, {BookStage.REVISE}),
        ({"zdr": False}, {BookStage.TRANSLATE, BookStage.REVISE}),
        ({"max_output_tokens": 4096}, {BookStage.TRANSLATE, BookStage.REVISE}),
        ({"reference_pages": (0, 3)}, {BookStage.TRANSLATE}),
    ],
)
def test_behaviour_changing_settings_invalidate_exactly_their_stages(
    change: dict, invalidated: set[BookStage]
) -> None:
    glossary = accepted_glossary()
    base = BookWorkflowConfig(reference_pages=(0, 2))
    changed = base.model_copy(update=change)

    before = stage_hashes(base, glossary)
    after = stage_hashes(changed, glossary)

    assert {stage for stage in before if before[stage] != after[stage]} == invalidated


def test_fallback_price_policy_is_part_of_translation_config_identity() -> None:
    glossary = accepted_glossary()
    base = BookWorkflowConfig(
        reference_pages=(0, 2),
        fallback_model="example/unpriced-fallback",
        fallback_price_policy=ModelPricePolicy(
            input_usd_per_million_tokens=1.0,
            output_usd_per_million_tokens=6.0,
        ),
        allow_unpriced_model=True,
    )
    changed = base.model_copy(
        update={
            "fallback_price_policy": ModelPricePolicy(
                input_usd_per_million_tokens=1.25,
                output_usd_per_million_tokens=6.5,
            )
        }
    )

    before = stage_hashes(base, glossary)
    after = stage_hashes(changed, glossary)
    assert {stage for stage in before if before[stage] != after[stage]} == {
        BookStage.TRANSLATE
    }


def test_scheduling_settings_never_invalidate_a_stage() -> None:
    glossary = accepted_glossary()
    base = BookWorkflowConfig(reference_pages=(0, 2))
    scheduled = base.model_copy(
        update={"max_page_workers": 4, "max_attempts": 3, "max_api_concurrency": 4}
    )

    assert stage_hashes(base, glossary) == stage_hashes(scheduled, glossary)


def test_glossary_content_invalidates_translation_and_review() -> None:
    config = BookWorkflowConfig(reference_pages=(0, 2))
    base = accepted_glossary()
    revised = base.model_copy(
        update={
            "entries": [
                GlossaryEntry(
                    source_term="山折り",
                    english="mountain crease",
                    status="accepted",
                    sources=[
                        GlossarySource(
                            page_index=8,
                            region_id="p0009-r0001",
                            evidence_text="山折り",
                        )
                    ],
                )
            ]
        }
    )

    before = stage_hashes(config, base)
    after = stage_hashes(config, revised)

    assert {stage for stage in before if before[stage] != after[stage]} == {
        BookStage.TRANSLATE,
        BookStage.REVISE,
    }


def test_proof_decision_hash_invalidates_only_the_proof_stage() -> None:
    config = BookWorkflowConfig(reference_pages=(0, 2))
    glossary = accepted_glossary()
    first = build_full_book_spec(
        config,
        document_id=DOCUMENT_ID,
        page_count=PAGE_COUNT,
        glossary=glossary,
        proof_config_sha256="b" * 64,
    )
    second = build_full_book_spec(
        config,
        document_id=DOCUMENT_ID,
        page_count=PAGE_COUNT,
        glossary=glossary,
        proof_config_sha256="c" * 64,
    )

    changed = {
        stage
        for stage in first.stages
        if stage_config_identity(first, stage) != stage_config_identity(second, stage)
    }
    assert changed == {BookStage.PROOF}


def test_corrective_review_policy_version_invalidates_only_vision_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepared = corrective_run(tmp_path)
    before = prepared.spec
    monkeypatch.setattr(
        book_workflow,
        "VISION_CORRECTIVE_STAGE_POLICY_VERSION",
        "corrective-semantic-rereview-next",
    )
    after = build_full_book_spec(
        prepared.config,
        document_id=DOCUMENT_ID,
        page_count=1,
        glossary=prepared.glossary,
        proof_config_sha256="b" * 64,
    )

    changed = {
        stage
        for stage in before.stages
        if stage_config_identity(before, stage) != stage_config_identity(after, stage)
    }
    assert changed == {BookStage.VISION_CORRECT}


def test_revision_application_policy_invalidates_revise_and_vision_stages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepared = corrective_run(tmp_path)
    before = prepared.spec
    monkeypatch.setattr(
        book_workflow,
        "REVISION_APPLICATION_POLICY_VERSION",
        "needs-review-effective-english-next",
    )
    after = build_full_book_spec(
        prepared.config,
        document_id=DOCUMENT_ID,
        page_count=1,
        glossary=prepared.glossary,
        proof_config_sha256="b" * 64,
    )

    changed = {
        stage
        for stage in before.stages
        if stage_config_identity(before, stage) != stage_config_identity(after, stage)
    }
    assert changed == {BookStage.REVISE, BookStage.VISION_CORRECT}


def test_translation_execution_policy_invalidates_only_translation_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepared = corrective_run(tmp_path)
    before = prepared.spec
    monkeypatch.setattr(
        book_workflow,
        "TRANSLATION_EXECUTION_POLICY_VERSION",
        "recoverable-http-fallback-next",
    )
    after = build_full_book_spec(
        prepared.config,
        document_id=DOCUMENT_ID,
        page_count=1,
        glossary=prepared.glossary,
        proof_config_sha256="b" * 64,
    )

    changed = {
        stage
        for stage in before.stages
        if stage_config_identity(before, stage) != stage_config_identity(after, stage)
    }
    assert changed == {BookStage.TRANSLATE}


def test_spec_refuses_a_glossary_from_another_document() -> None:
    with pytest.raises(ValueError, match="another document"):
        build_full_book_spec(
            BookWorkflowConfig(reference_pages=(0, 2)),
            document_id=DOCUMENT_ID,
            page_count=PAGE_COUNT,
            glossary=accepted_glossary(document_id="e" * 64),
            proof_config_sha256="b" * 64,
        )


def test_canonical_page_paths_follow_the_full_book_layout(tmp_path: Path) -> None:
    paths = book_page_paths(tmp_path, 12)

    assert paths.ocr_json == tmp_path / "pages" / "p0013" / "ocr" / "yomitoku.json"
    assert (
        paths.translation_json
        == tmp_path / "full-book" / "translation" / "p0013.translation.json"
    )
    assert (
        paths.reviewed_translation_json
        == tmp_path / "full-book" / "review" / "p0013.reviewed.json"
    )
    assert (
        paths.proof_evidence_json
        == tmp_path / "full-book" / "pages" / "page-0013" / "page.evidence.json"
    )
    assert paths.post_clean_dir == tmp_path / "full-book" / "post-clean" / "page-0013"


# --------------------------------------------------------------------------- #
# Inner-layer cooperative stop
# --------------------------------------------------------------------------- #


class StoppedSignal:
    """A stop signal that is already set."""

    def is_cancelled(self) -> bool:
        return True


def test_a_stopped_worker_dispatches_no_translation_batch(run: Run) -> None:
    run.prepare_pages(list(range(PAGE_COUNT)))
    stage_worker = worker(
        run,
        translate_packet=_forbidden("translate_ocr_packet"),
        cancellation=StoppedSignal(),
    )

    with pytest.raises(FullBookCancelled, match="whole-book translation batch"):
        stage_worker(run.task(BookStage.TRANSLATE, 0))


def test_a_stopped_worker_dispatches_no_review_batch(run: Run) -> None:
    digests = run.prepare_pages(list(range(PAGE_COUNT)))
    for page_index in range(PAGE_COUNT):
        atomic_write_json(
            run.paths(page_index).translation_json,
            translation_artifact(page_index, digests[page_index]),
        )
    stage_worker = worker(
        run,
        review_packet=_forbidden("review_translation_packet"),
        cancellation=StoppedSignal(),
    )

    with pytest.raises(FullBookCancelled, match="semantic review batch"):
        stage_worker(run.task(BookStage.REVISE, 0))


def test_a_stopped_batch_is_not_cached_as_a_settled_outcome(run: Run) -> None:
    digests = run.prepare_pages(list(range(PAGE_COUNT)))
    calls: list[int] = []
    stopped = True

    def translate(ocr_paths, **kwargs):
        calls.append(len(list(ocr_paths)))
        if stopped:
            raise FullBookCancelled("stopped between requests")
        return packet_manifest(kwargs["output_dir"], list(range(PAGE_COUNT)), digests)

    stage_worker = worker(run, translate_packet=translate)

    with pytest.raises(FullBookCancelled):
        stage_worker(run.task(BookStage.TRANSLATE, 0))
    stopped = False
    outcome = stage_worker(run.task(BookStage.TRANSLATE, 0))

    # The stopped batch left no settled outcome behind, so the resumed run
    # dispatches it again instead of replaying a cancellation as evidence.
    assert calls == [PAGE_COUNT, PAGE_COUNT]
    assert outcome.status is StageOutcomeStatus.COMPLETE


def test_a_cancelled_stage_is_never_recorded_as_a_page_failure(run: Run) -> None:
    run.prepare_pages([0])
    stage_worker = worker(
        run,
        translate_packet=_forbidden("translate_ocr_packet"),
        cancellation=StoppedSignal(),
    )

    # `__call__` converts every other adapter error into failure evidence; a
    # cooperative stop must propagate instead so the ledger entry stays pending.
    with pytest.raises(FullBookCancelled):
        stage_worker(run.task(BookStage.TRANSLATE, 0))


def translation_chunk(
    page_index: int,
    image_sha256: str,
    *,
    cost: float,
    estimated_cost: float | None,
) -> TranslationChunkArtifact:
    """Build one persisted chunk response for a page that never merged."""

    artifact = translation_artifact(page_index, image_sha256)
    return TranslationChunkArtifact(
        document_id=artifact.document_id,
        source_image_sha256=artifact.source_image_sha256,
        page_request_sha256=artifact.request_sha256,
        request_sha256=hashlib.sha256(f"chunk-{page_index}".encode()).hexdigest(),
        zdr=artifact.zdr,
        model=artifact.model,
        prompt_version=artifact.prompt_version,
        page_index=page_index,
        chunk_index=0,
        chunk_count=1,
        source_region_ids=list(artifact.source_region_ids),
        estimated_cost=estimated_cost,
        result=artifact.result.model_copy(update={"cost": cost}),
    )


def test_a_cooperative_stop_persists_the_responses_it_already_paid_for(
    run: Run,
) -> None:
    """A stop is not an excuse to lose a receipt.

    The inner dispatcher persists each answered chunk before it observes the
    stop signal. The batch manifest it leaves behind must record those paid
    responses, so the browser can show the spend of a run that never settled a
    single page.
    """

    digests = run.prepare_pages(list(range(PAGE_COUNT)))

    def translate(ocr_paths, **kwargs):
        output_dir = Path(kwargs["output_dir"])
        chunk_path = output_dir / ".chunks" / "p0001" / "c0001.translation-chunk.json"
        atomic_write_json(
            chunk_path,
            translation_chunk(0, digests[0], cost=0.0042, estimated_cost=0.0075),
        )
        raise FullBookCancelled("stopped between requests")

    stage_worker = worker(run, translate_packet=translate)

    with pytest.raises(FullBookCancelled):
        stage_worker(run.task(BookStage.TRANSLATE, 0))

    manifest_path = (
        book_translation_dir(run.root) / book_workflow.BOOK_TRANSLATION_MANIFEST_NAME
    )
    manifest = book_workflow.BookBatchManifest.model_validate_json(
        manifest_path.read_text(encoding="utf-8")
    )

    assert manifest.status == "failed"
    assert manifest.pages == ()
    assert [failure.error_type for failure in manifest.failures] == [
        "FullBookCancelled"
    ]
    assert manifest.failures[0].retryable is True
    assert len(manifest.receipts) == 1
    receipt = manifest.receipts[0]
    assert receipt.stage is BookStage.TRANSLATE
    assert receipt.page_index == 0
    assert receipt.source == "chunk_artifact"
    assert receipt.measured_cost == pytest.approx(0.0042)
    assert receipt.estimated_cost == pytest.approx(0.0075)
    assert manifest.actual_cost == pytest.approx(0.0042)
    assert manifest.estimated_cost == pytest.approx(0.0075)


def test_pages_one_to_ten_name_exact_reference_prerequisite_consumers() -> None:
    deliverables = tuple(range(10))
    prerequisites = (12, 73, 80, 111)
    spec = build_full_book_spec(
        BookWorkflowConfig(),
        document_id=DOCUMENT_ID,
        page_count=114,
        glossary=accepted_glossary(),
        deliverable_pages=deliverables,
        prerequisite_pages=prerequisites,
    )

    assert spec.deliverable_pages == deliverables
    assert spec.prerequisite_pages == prerequisites
    assert all(
        spec.requirement_for(page).role is PageRole.CONTEXT_PREREQUISITE
        and spec.requirement_for(page).terminal_stage is BookStage.OCR
        for page in prerequisites
    )
    for page in deliverables:
        dependencies = spec.requirement_for(page).dependencies
        assert (
            tuple(dependency.prerequisite_page_index for dependency in dependencies)
            == prerequisites
        )
        assert all(
            dependency.consumer_stage is BookStage.TRANSLATE
            and dependency.required_stage is BookStage.OCR
            for dependency in dependencies
        )


def test_translation_manifest_must_attest_exact_planned_dependencies(
    tmp_path: Path,
) -> None:
    root = tmp_path / "runs" / DOCUMENT_ID
    root.mkdir(parents=True)
    source_pdf = root / "source.pdf"
    source_pdf.write_bytes(b"%PDF-1.7 fake")
    config = BookWorkflowConfig(reference_pages=(2,))
    glossary = accepted_glossary()
    spec = build_full_book_spec(
        config,
        document_id=DOCUMENT_ID,
        page_count=3,
        glossary=glossary,
        deliverable_pages=(0,),
        prerequisite_pages=(2,),
        proof_config_sha256="b" * 64,
    )
    prepared = Run(
        root=root,
        source_pdf=source_pdf,
        config=config,
        spec=spec,
        glossary=glossary,
    )
    digests = prepared.prepare_pages([0, 2])

    def translate(ocr_paths, **kwargs):
        assert kwargs["context_ocr_paths_by_page"] == {0: (prepared.paths(2).ocr_json,)}
        return packet_manifest(kwargs["output_dir"], [0], digests)

    outcome = worker(prepared, translate_packet=translate)(
        prepared.task(BookStage.TRANSLATE, 0)
    )

    assert outcome.status is StageOutcomeStatus.FAILED
    assert "dependency evidence does not match" in (outcome.detail or "")
