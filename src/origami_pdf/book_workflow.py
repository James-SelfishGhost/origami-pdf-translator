"""Production stage adapters for one whole-book run.

`full_book.py` owns the ledger, the stage-major scheduler, and the identity
rules; this module owns the five default production adapters and the opt-in
crop-vision corrective adapter, plus their exact configuration identities.

Three properties shape everything here:

* **Adoption before work.** Render and OCR first prove that the canonical
  artifact already on disk belongs to this document, page, and configuration.
  A proven artifact is adopted verbatim, so a resumed or previously rendered
  book never repeats a raster or a 3 GiB OCR backend load.
* **Whole-book batches.** Contextual translation and semantic review are
  document-scoped: each is invoked exactly once per worker instance over the
  complete source-ordered page list, so every page sees its true neighbours.
  The aggregate result is memoized and then answered page by page, which keeps
  the per-page ledger honest without re-entering the batch 114 times.
* **Evidence before exceptions.** A failed batch still persists every sibling
  artifact it produced plus an aggregate manifest, so a partial spend is always
  inspectable and never repeated.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Annotated, Literal, Protocol

from pydantic import Field, field_validator, model_validator

from .full_book import (
    MAX_BOOK_PAGES,
    MAX_STAGE_ATTEMPTS,
    MAX_STAGE_WORKERS,
    BookStage,
    Cancellation,
    ConsumedArtifactDependency,
    FullBookCancelled,
    FullBookRunSpec,
    PageDependencyRequirement,
    PageRequirement,
    PageRole,
    StageConfiguration,
    StageOutcome,
    StageOutcomeStatus,
    StageTask,
)
from .manifest import (
    NonEmptyString,
    PageArtifact,
    RenderManifest,
    Sha256,
    StrictModel,
    atomic_write_json,
)
from .ocr import OCRBackend, OCRPage, read_ocr_page, write_ocr_page
from .pdf import render_pdf_pages
from .progress import normalize_relative_path
from .rendering.audit import AuditStatus
from .rendering.cleanup import CleanupConfig
from .rendering.packet import PacketPageInput
from .rendering.proof_aggregate import effective_pages, residue_waiver_check
from .rendering.typeset import TypesetConfig
from .run import sha256_file
from .translation.corrective_vision import (
    VISION_CORRECTIVE_REPORT_NAME,
    VisionCorrectiveConfig,
    VisionCorrectiveReport,
    reviewed_unresolved_region_ids,
    run_vision_corrective_stage,
)
from .translation.glossary import GlossaryArtifact
from .translation.models import UsageMetadata
from .translation.openrouter import (
    DEFAULT_CORRECTIVE_FALLBACK_MODEL,
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_OPENROUTER_MODEL,
    DEFAULT_PROMPT_VERSION,
    DEFAULT_REASONING_CONFIG,
    DEFAULT_REVIEW_PROMPT_VERSION,
    INPUT_TOKEN_ESTIMATOR_VERSION,
    MAX_MODEL_CONTEXT_TOKENS,
    MAX_OUTPUT_TOKENS,
    MAX_REQUEST_ITEMS,
    ModelPricePolicy,
    ReasoningConfig,
    TranslationHTTPError,
    TranslationRouteUnavailableError,
    TranslationSchemaError,
    TranslationTransientProviderError,
    resolve_model_price_policy,
    schema_response_reserve_tokens,
)
from .translation.receipts import (
    FAILED_CALL_GLOB,
    read_failed_call_artifact,
)
from .translation.review import (
    DEFAULT_MAX_REGIONS_PER_REVIEW_REQUEST,
    TranslationReviewArtifact,
    read_translation_review_artifact,
    read_translation_review_chunk_artifact,
)
from .translation.workflow import (
    DEFAULT_MAX_REGIONS_PER_REQUEST,
    MAX_API_CONCURRENCY,
    TranslationArtifact,
    TranslationFallbackError,
    TranslationPacketError,
    TranslationPacketManifest,
    read_translation_artifact,
    read_translation_chunk_artifact,
    translate_ocr_packet,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .rendering.book import BookDecisionFile, BookPageProof

    # `run_request` binds this module's configuration into the authoritative run
    # request, so its models are imported for typing only and resolved lazily.
    from .run_request import FinalizerConfig, ProofRunConfig
    from .translation.review import TranslationReviewPacketManifest

SOURCE_PAGE_DIRNAME = "pages"
BOOK_ROOT_DIRNAME = "full-book"
BOOK_TRANSLATION_DIRNAME = "translation"
BOOK_REVIEW_DIRNAME = "review"
BOOK_PAGE_DIRNAME = "pages"
BOOK_VISION_CORRECTIVE_DIRNAME = "vision-corrective"
BOOK_POST_CLEAN_DIRNAME = "post-clean"

BOOK_TRANSLATION_MANIFEST_NAME = "book.translation-manifest.json"
BOOK_REVIEW_MANIFEST_NAME = "book.review-manifest.json"
BOOK_PAGE_EVIDENCE_NAME = "page.evidence.json"
BOOK_PROOF_PDF_NAME = "proof.pdf"
BOOK_PAGE_AUDIT_NAME = "audit.json"
BOOK_VISION_CORRECTIVE_STAGE_NAME = "stage.json"
#: ``v4`` records the corrective stage's disposition policy for a rejected
#: re-review response: an exhausted strict-schema failure is persisted as a
#: review blocker bound to the retained reviewed artifacts instead of as a
#: failure with no output. The bump also restarts entries that a prior policy
#: left exhausted; their settled artifacts re-derive from the crop-vision and
#: page-review caches, so accepted billable work is not paid for twice.
VISION_CORRECTIVE_STAGE_POLICY_VERSION = "corrective-semantic-rereview-v4"
REVISION_APPLICATION_POLICY_VERSION = "needs-review-effective-english-v7"
TRANSLATION_EXECUTION_POLICY_VERSION = "transient-provider-finish-retry-v9"

#: The reviewed terminology pages. Their translations and the accepted glossary
#: derived from them are a prerequisite for translating the rest of the book.
REFERENCE_PAGES: tuple[int, ...] = (0, 8, 9, 12, 73, 80, 111)

#: Packages whose version can change rendered page bytes.
_RENDER_PACKAGES: tuple[str, ...] = ("pypdfium2", "pypdf", "pillow")
#: Packages whose version can change recognized text.
_OCR_PACKAGES: tuple[str, ...] = ("yomitoku", "torch", "onnxruntime")


RelativePath = Annotated[str, Field(min_length=1)]


class BookWorkflowError(RuntimeError):
    """Raised when a book stage cannot honour its own preconditions."""


# --------------------------------------------------------------------------- #
# Canonical run layout
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class BookPagePaths:
    """Every canonical artifact location for one zero-based source page."""

    run_root: Path
    page_index: int
    dpi: int
    page_dir: Path
    ocr_json: Path
    translation_json: Path
    review_json: Path
    revision_json: Path
    reviewed_translation_json: Path
    scorecard_json: Path
    vision_corrective_dir: Path
    vision_corrective_report_json: Path
    vision_semantic_dir: Path
    vision_review_json: Path
    vision_revision_json: Path
    vision_reviewed_translation_json: Path
    vision_scorecard_json: Path
    vision_corrective_stage_json: Path
    proof_dir: Path
    proof_evidence_json: Path
    proof_artifact_json: Path
    proof_pdf: Path
    post_clean_dir: Path

    def source_image(self) -> Path | None:
        """Return the existing canonical page image, or None when unrendered.

        The rendered name is data dependent: a page whose embedded image is
        pixel-verified against the rendered reference is stored natively.
        """

        candidates = [self.page_dir / f"source-{self.dpi}dpi.png"]
        candidates.extend(
            sorted(self.page_dir.glob("source-native.*"), key=lambda path: path.name)
        )
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return None


def book_page_paths(
    run_root: str | Path,
    page_index: int,
    *,
    dpi: int = 300,
    ocr_backend: str = "yomitoku",
) -> BookPagePaths:
    """Return the canonical artifact paths for one page of a full-book run."""

    if page_index < 0:
        raise ValueError(f"page index must be zero-based: {page_index}")
    root = Path(run_root)
    label = f"p{page_index + 1:04d}"
    page_label = f"page-{page_index + 1:04d}"
    page_dir = root / SOURCE_PAGE_DIRNAME / label
    book_root = root / BOOK_ROOT_DIRNAME
    translation_dir = book_root / BOOK_TRANSLATION_DIRNAME
    review_dir = book_root / BOOK_REVIEW_DIRNAME
    vision_corrective_dir = book_root / BOOK_VISION_CORRECTIVE_DIRNAME / page_label
    vision_semantic_dir = vision_corrective_dir / "semantic-review"
    proof_dir = book_root / BOOK_PAGE_DIRNAME / page_label
    return BookPagePaths(
        run_root=root,
        page_index=page_index,
        dpi=dpi,
        page_dir=page_dir,
        ocr_json=page_dir / "ocr" / f"{ocr_backend}.json",
        translation_json=translation_dir / f"{label}.translation.json",
        review_json=review_dir / f"{label}.review.json",
        revision_json=review_dir / f"{label}.revisions.json",
        reviewed_translation_json=review_dir / f"{label}.reviewed.json",
        scorecard_json=review_dir / f"{label}.scorecard.json",
        vision_corrective_dir=vision_corrective_dir,
        vision_corrective_report_json=(
            vision_corrective_dir / VISION_CORRECTIVE_REPORT_NAME
        ),
        vision_semantic_dir=vision_semantic_dir,
        vision_review_json=vision_semantic_dir / f"{label}.review.json",
        vision_revision_json=vision_semantic_dir / f"{label}.revisions.json",
        vision_reviewed_translation_json=vision_semantic_dir / f"{label}.reviewed.json",
        vision_scorecard_json=vision_semantic_dir / f"{label}.scorecard.json",
        vision_corrective_stage_json=(
            vision_corrective_dir / BOOK_VISION_CORRECTIVE_STAGE_NAME
        ),
        proof_dir=proof_dir,
        proof_evidence_json=proof_dir / BOOK_PAGE_EVIDENCE_NAME,
        proof_artifact_json=proof_dir / BOOK_PAGE_AUDIT_NAME,
        proof_pdf=proof_dir / BOOK_PROOF_PDF_NAME,
        post_clean_dir=book_root / BOOK_POST_CLEAN_DIRNAME / page_label,
    )


def book_translation_dir(run_root: str | Path) -> Path:
    """Return the whole-book draft translation directory."""

    return Path(run_root) / BOOK_ROOT_DIRNAME / BOOK_TRANSLATION_DIRNAME


def book_review_dir(run_root: str | Path) -> Path:
    """Return the whole-book review directory."""

    return Path(run_root) / BOOK_ROOT_DIRNAME / BOOK_REVIEW_DIRNAME


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


REPAIR_TEXT_PROMPT_VERSION = "origami-repair-text-v1"
REPAIR_VISION_PROMPT_VERSION = "origami-repair-vision-v1"
REPAIR_LAYOUT_PROMPT_VERSION = "origami-repair-layout-v1"
REPAIR_POLICY_VERSION = "origami-repair-policy-v1"
DEFAULT_REPAIR_VISION_MODEL = "openai/gpt-5.6-terra"
MAX_REPAIR_TIMEOUT_SECONDS = 600.0
MAX_REPAIR_CROPS_PER_REQUEST = 32
MAX_REPAIR_CROP_PIXELS = 12_000_000
MAX_REPAIR_CROP_BYTES = 8 * 1024 * 1024
MAX_REPAIR_PAGE_IMAGE_PIXELS = 100_000_000
MAX_REPAIR_PAGE_IMAGE_BYTES = 32 * 1024 * 1024
RepairNetworkRole = Literal[
    "repair_text",
    "repair_text_fallback",
    "repair_vision",
    "repair_vision_fallback",
]


class RepairConfig(StrictModel):
    """Opt-in, identity-bearing controls for later automatic repair stages.

    This configuration selects routes and bounds only.  It does not authorize a
    proposal to edit OCR, reviewed translations, layout decisions, audits, or
    accepted output.
    """

    schema_version: Literal[1] = 1
    policy_version: Literal["origami-repair-policy-v1"] = REPAIR_POLICY_VERSION
    enabled: bool = False
    proposal_mode: Literal["automatic", "require_human_approval"] = "automatic"

    text_model: NonEmptyString = DEFAULT_OPENROUTER_MODEL
    text_fallback_model: NonEmptyString | None = DEFAULT_CORRECTIVE_FALLBACK_MODEL
    text_price_policy: ModelPricePolicy | None = None
    text_fallback_price_policy: ModelPricePolicy | None = None
    text_prompt_version: Literal["origami-repair-text-v1"] = REPAIR_TEXT_PROMPT_VERSION
    layout_prompt_version: Literal["origami-repair-layout-v1"] = (
        REPAIR_LAYOUT_PROMPT_VERSION
    )
    text_request_context_limit_tokens: Annotated[
        int, Field(ge=1, le=MAX_MODEL_CONTEXT_TOKENS)
    ] = MAX_MODEL_CONTEXT_TOKENS
    text_max_output_tokens: Annotated[int, Field(ge=1, le=MAX_OUTPUT_TOKENS)] = (
        DEFAULT_MAX_OUTPUT_TOKENS
    )
    text_timeout_seconds: Annotated[
        float, Field(gt=0.0, le=MAX_REPAIR_TIMEOUT_SECONDS, allow_inf_nan=False)
    ] = 120.0
    text_reasoning: ReasoningConfig = DEFAULT_REASONING_CONFIG

    vision_model: NonEmptyString = DEFAULT_REPAIR_VISION_MODEL
    vision_fallback_model: NonEmptyString | None = None
    vision_price_policy: ModelPricePolicy | None = None
    vision_fallback_price_policy: ModelPricePolicy | None = None
    vision_prompt_version: Literal["origami-repair-vision-v1"] = (
        REPAIR_VISION_PROMPT_VERSION
    )
    vision_request_context_limit_tokens: Annotated[
        int, Field(ge=1, le=MAX_MODEL_CONTEXT_TOKENS)
    ] = MAX_MODEL_CONTEXT_TOKENS
    vision_max_output_tokens: Annotated[int, Field(ge=1, le=4096)] = 4096
    vision_timeout_seconds: Annotated[
        float, Field(gt=0.0, le=MAX_REPAIR_TIMEOUT_SECONDS, allow_inf_nan=False)
    ] = 120.0
    vision_reasoning: ReasoningConfig = DEFAULT_REASONING_CONFIG
    vision_input_mode: Literal["crops", "adaptive"] = "crops"
    max_vision_crops_per_request: Annotated[
        int, Field(ge=1, le=MAX_REPAIR_CROPS_PER_REQUEST)
    ] = 8
    max_crop_pixels: Annotated[int, Field(ge=1, le=MAX_REPAIR_CROP_PIXELS)] = (
        MAX_REPAIR_CROP_PIXELS
    )
    max_crop_bytes: Annotated[int, Field(ge=1, le=MAX_REPAIR_CROP_BYTES)] = (
        MAX_REPAIR_CROP_BYTES
    )
    max_page_image_pixels: Annotated[
        int, Field(ge=1, le=MAX_REPAIR_PAGE_IMAGE_PIXELS)
    ] = MAX_REPAIR_PAGE_IMAGE_PIXELS
    max_page_image_bytes: Annotated[
        int, Field(ge=1, le=MAX_REPAIR_PAGE_IMAGE_BYTES)
    ] = MAX_REPAIR_PAGE_IMAGE_BYTES
    full_page_gate_relative_path: NonEmptyString | None = None

    max_attempts_per_finding: Annotated[int, Field(ge=1, le=8)] = 3
    max_page_repair_cycles: Annotated[int, Field(ge=1, le=4)] = 2
    max_api_concurrency: Annotated[int, Field(ge=1, le=MAX_API_CONCURRENCY)] = 1

    @field_validator("full_page_gate_relative_path")
    @classmethod
    def gate_path_is_confined(cls, value: str | None) -> str | None:
        if value is None:
            return None
        relative = PurePosixPath(value)
        if relative.is_absolute() or any(
            part in {"", ".", ".."} for part in relative.parts
        ):
            raise ValueError(
                "repair full-page gate path must be normalized and relative"
            )
        if relative.name != "gate.decision.json":
            raise ValueError("repair full-page gate path must name gate.decision.json")
        return relative.as_posix()

    @model_validator(mode="after")
    def routes_and_request_bounds_are_consistent(self) -> RepairConfig:
        for name, primary, fallback, fallback_policy in (
            (
                "repair text",
                self.text_model,
                self.text_fallback_model,
                self.text_fallback_price_policy,
            ),
            (
                "repair vision",
                self.vision_model,
                self.vision_fallback_model,
                self.vision_fallback_price_policy,
            ),
        ):
            if fallback is None and fallback_policy is not None:
                raise ValueError(
                    f"{name} fallback price policy requires a fallback model"
                )
            if fallback == primary:
                raise ValueError(f"{name} primary and fallback models must be distinct")
        for name, output_tokens, context_limit, reasoning in (
            (
                "repair text",
                self.text_max_output_tokens,
                self.text_request_context_limit_tokens,
                self.text_reasoning,
            ),
            (
                "repair vision",
                self.vision_max_output_tokens,
                self.vision_request_context_limit_tokens,
                self.vision_reasoning,
            ),
        ):
            if output_tokens >= context_limit:
                raise ValueError(
                    f"{name} reserves {output_tokens} output tokens, which leaves no "
                    f"input context inside its {context_limit}-token limit"
                )
            if reasoning.mode == "budget":
                assert reasoning.max_tokens is not None
                reserve = schema_response_reserve_tokens(1)
                if reasoning.max_tokens + reserve > output_tokens:
                    raise ValueError(
                        f"a {reasoning.max_tokens}-token {name} reasoning budget "
                        f"leaves no {reserve}-token schema-response reserve inside "
                        f"{output_tokens} output tokens"
                    )
        return self

    def model_for_role(self, role: RepairNetworkRole) -> str | None:
        return {
            "repair_text": self.text_model,
            "repair_text_fallback": self.text_fallback_model,
            "repair_vision": self.vision_model,
            "repair_vision_fallback": self.vision_fallback_model,
        }[role]

    def price_policy_for_role(self, role: RepairNetworkRole) -> ModelPricePolicy | None:
        """Return only the reviewed ceiling configured for this exact role."""

        return {
            "repair_text": self.text_price_policy,
            "repair_text_fallback": self.text_fallback_price_policy,
            "repair_vision": self.vision_price_policy,
            "repair_vision_fallback": self.vision_fallback_price_policy,
        }[role]


class BookWorkflowConfig(StrictModel):
    """Every setting that can change what a full-book stage produces.

    Scheduling settings (`max_page_workers`, `max_attempts`,
    `max_api_concurrency`) are carried here for convenience but are excluded
    from every stage configuration hash: they change when work happens, never
    what the work produces. No total dollar budget rejects work. Per-token
    OpenRouter routing ceilings are explicit persisted price policies and enter
    each affected stage identity.
    """

    schema_version: Literal[1] = 1

    dpi: Annotated[int, Field(ge=72, le=600)] = 300

    ocr_backend: Literal["yomitoku"] = "yomitoku"
    ocr_device: NonEmptyString = "cpu"
    ocr_lite: bool = True

    translation_model: NonEmptyString = DEFAULT_OPENROUTER_MODEL
    translation_prompt_version: NonEmptyString = DEFAULT_PROMPT_VERSION
    translation_price_policy: ModelPricePolicy | None = None
    fallback_model: NonEmptyString | None = DEFAULT_CORRECTIVE_FALLBACK_MODEL
    fallback_price_policy: ModelPricePolicy | None = None
    max_regions_per_request: Annotated[int, Field(ge=1, le=MAX_REQUEST_ITEMS)] = (
        DEFAULT_MAX_REGIONS_PER_REQUEST
    )
    translation_max_output_tokens: (
        Annotated[int, Field(ge=1, le=MAX_OUTPUT_TOKENS)] | None
    ) = None
    translation_request_context_limit_tokens: (
        Annotated[int, Field(ge=1, le=MAX_MODEL_CONTEXT_TOKENS)] | None
    ) = None
    translation_reasoning: ReasoningConfig = DEFAULT_REASONING_CONFIG

    review_model: NonEmptyString = DEFAULT_OPENROUTER_MODEL
    review_prompt_version: NonEmptyString = DEFAULT_REVIEW_PROMPT_VERSION
    review_price_policy: ModelPricePolicy | None = None
    max_regions_per_review_request: Annotated[
        int, Field(ge=1, le=MAX_REQUEST_ITEMS)
    ] = DEFAULT_MAX_REGIONS_PER_REVIEW_REQUEST
    review_max_output_tokens: (
        Annotated[int, Field(ge=1, le=MAX_OUTPUT_TOKENS)] | None
    ) = None
    review_request_context_limit_tokens: (
        Annotated[int, Field(ge=1, le=MAX_MODEL_CONTEXT_TOKENS)] | None
    ) = None
    review_reasoning: ReasoningConfig = DEFAULT_REASONING_CONFIG
    vision_corrective: VisionCorrectiveConfig | None = None
    repair: RepairConfig | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    zdr: bool = True
    max_output_tokens: Annotated[int, Field(ge=1, le=MAX_OUTPUT_TOKENS)] = (
        DEFAULT_MAX_OUTPUT_TOKENS
    )
    allow_unpriced_model: bool = False

    reference_pages: tuple[int, ...] = REFERENCE_PAGES

    max_api_concurrency: Annotated[int, Field(ge=1, le=MAX_API_CONCURRENCY)] = 1
    max_page_workers: Annotated[int, Field(ge=1, le=MAX_STAGE_WORKERS)] = 1
    max_attempts: Annotated[int, Field(ge=1, le=MAX_STAGE_ATTEMPTS)] = 3

    @model_validator(mode="after")
    def reference_pages_are_strict(self) -> BookWorkflowConfig:
        pages = list(self.reference_pages)
        if not pages:
            raise ValueError("a full-book run requires reviewed reference pages")
        if pages != sorted(set(pages)) or pages[0] < 0:
            raise ValueError(
                "reference_pages must be unique, zero-based, and ascending"
            )
        if self.fallback_model is None and self.fallback_price_policy is not None:
            raise ValueError("fallback_price_policy requires fallback_model")
        return self

    @model_validator(mode="after")
    def request_settings_leave_room_for_a_response(self) -> BookWorkflowConfig:
        """Reject only impossible request settings, before any network call."""

        for stage, output_tokens, context_limit, reasoning in (
            (
                "translation",
                self.effective_translation_max_output_tokens,
                self.translation_request_context_limit_tokens,
                self.translation_reasoning,
            ),
            (
                "review",
                self.effective_review_max_output_tokens,
                self.review_request_context_limit_tokens,
                self.review_reasoning,
            ),
        ):
            if context_limit is not None and output_tokens >= context_limit:
                raise ValueError(
                    f"{stage} reserves {output_tokens} output tokens, which leaves no "
                    f"input context inside its {context_limit}-token limit"
                )
            if reasoning.mode == "budget":
                assert reasoning.max_tokens is not None
                reserve = schema_response_reserve_tokens(1)
                if reasoning.max_tokens + reserve > output_tokens:
                    raise ValueError(
                        f"a {reasoning.max_tokens}-token {stage} reasoning budget "
                        f"leaves no {reserve}-token schema-response reserve inside "
                        f"{output_tokens} output tokens"
                    )
        return self

    @property
    def effective_translation_max_output_tokens(self) -> int:
        """Return the output ceiling translation requests actually dispatch."""

        if self.translation_max_output_tokens is None:
            return self.max_output_tokens
        return self.translation_max_output_tokens

    def resolve_repair_price_policy(self, role: RepairNetworkRole) -> ModelPricePolicy:
        """Resolve accounting prices while preserving optional wire ceilings."""

        repair = self.repair
        if repair is None or not repair.enabled:
            raise ValueError("repair pricing is unavailable while repair is disabled")
        model = repair.model_for_role(role)
        if model is None:
            raise ValueError(f"{role} is not configured")
        return resolve_model_price_policy(
            model,
            allow_unpriced_model=self.allow_unpriced_model,
            price_policy=repair.price_policy_for_role(role),
        )

    @property
    def effective_review_max_output_tokens(self) -> int:
        """Return the output ceiling semantic-review requests actually dispatch."""

        if self.review_max_output_tokens is None:
            return self.max_output_tokens
        return self.review_max_output_tokens

    @property
    def ocr_artifact_name(self) -> str:
        """Return the canonical OCR artifact filename for this backend."""

        return f"{self.ocr_backend}.json"

    def page_paths(self, run_root: str | Path, page_index: int) -> BookPagePaths:
        """Return one page's canonical paths under this configuration."""

        return book_page_paths(
            run_root,
            page_index,
            dpi=self.dpi,
            ocr_backend=self.ocr_backend,
        )


def _canonical_digest(payload: Mapping[str, object]) -> str:
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _package_versions(names: Iterable[str]) -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = package_version(name)
        except PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


def glossary_identity(glossary: GlossaryArtifact) -> str:
    """Return the exact digest of authoritative glossary binding content."""

    return _canonical_digest(glossary.authoritative_content)


def _price_payload(policy: ModelPricePolicy) -> dict[str, object]:
    return {
        "as_of": policy.as_of,
        "input_usd_per_million_tokens": policy.input_usd_per_million_tokens,
        "output_usd_per_million_tokens": policy.output_usd_per_million_tokens,
        "source": policy.source,
    }


def _provider_payload(policy: ModelPricePolicy, *, zdr: bool) -> dict[str, object]:
    """Record the routing and pricing this stage is configured against.

    ``max_price`` here is the resolved pricing identity -- the explicit ceiling
    when one is configured, otherwise the project's pinned pricing. It is not a
    claim about the wire: a request only carries ``provider.max_price`` when an
    explicit ceiling was configured. Keeping the resolved pricing in this digest
    keeps a re-priced model out of an already-cached stage result.
    """

    return {
        "max_price": {
            "completion": policy.output_usd_per_million_tokens,
            "prompt": policy.input_usd_per_million_tokens,
        },
        "plugins": False,
        "require_parameters": True,
        "sort": "throughput",
        "tools": False,
        "zdr": zdr,
    }


def _ocr_tier_payload(config: BookWorkflowConfig) -> dict[str, object]:
    """Describe the requested OCR tier without loading the adapter."""

    if not config.ocr_lite:
        return {"config_tier": "full", "device": config.ocr_device}
    return {
        "batch_bucketing": True,
        "config_tier": "lite",
        "detector_infer_onnx": config.ocr_device == "cpu",
        "device": config.ocr_device,
        "dynamic_width": True,
        "text_recognizer_model": _yomitoku_lite_recognizer(),
    }


def _yomitoku_lite_recognizer() -> str:
    """Return the pinned CPU-oriented recognizer used by the lite profile."""

    from .cli import _YOMITOKU_LITE_RECOGNIZER

    return _YOMITOKU_LITE_RECOGNIZER


def _render_config_payload(
    config: BookWorkflowConfig, *, document_id: str
) -> dict[str, object]:
    return {
        "dpi": config.dpi,
        "image_policy": "verified-native-else-pdfium-raster",
        "renderer_packages": _package_versions(_RENDER_PACKAGES),
        "source_sha256": document_id,
    }


def _ocr_config_payload(
    config: BookWorkflowConfig, *, document_id: str
) -> dict[str, object]:
    return {
        "artifact_name": config.ocr_artifact_name,
        "backend": config.ocr_backend,
        "backend_packages": _package_versions(_OCR_PACKAGES),
        "source_sha256": document_id,
        "tier": _ocr_tier_payload(config),
    }


def _glossary_payload(glossary: GlossaryArtifact | None) -> dict[str, object]:
    """Describe the accepted glossary a network stage would bind.

    A run whose reviewed terminology has not settled yet still needs a complete,
    resumable spec so its local stages can execute. Such a run reports an
    explicitly unbound glossary rather than inventing one, and the resulting
    stage identity deliberately differs from every bound identity.
    """

    if glossary is None:
        return {"document_id": None, "identity": None, "version": None}
    return {
        "document_id": glossary.document_id,
        "identity": glossary_identity(glossary),
        "version": glossary.glossary_version,
    }


def _request_settings_payload(
    *,
    reasoning: ReasoningConfig,
    max_output_tokens: int,
    request_context_limit_tokens: int | None,
) -> dict[str, object]:
    """Describe one stage's request settings, omitting the historical defaults.

    A stage configured the way this codebase has always dispatched contributes
    nothing here, so an existing run's stage identities stay exactly as its
    persisted ledger recorded them. Any deliberate reasoning, per-stage output,
    or context-planning choice enters the identity together with the estimator
    version that produced the planning bound.
    """

    settings: dict[str, object] = {}
    if not reasoning.is_dispatch_default:
        settings["reasoning"] = reasoning.identity()
    if request_context_limit_tokens is not None:
        settings["input_token_estimator_version"] = INPUT_TOKEN_ESTIMATOR_VERSION
        settings["request_context_limit_tokens"] = request_context_limit_tokens
        settings["planned_max_output_tokens"] = max_output_tokens
    return settings


def _translate_config_payload(
    config: BookWorkflowConfig,
    *,
    document_id: str,
    glossary: GlossaryArtifact | None,
    price_policy: ModelPricePolicy,
    fallback_price_policy: ModelPricePolicy | None,
) -> dict[str, object]:
    return {
        "allow_unpriced_model": config.allow_unpriced_model,
        "batch": {
            "context": "adjacent-source-page-neighbours",
            "reference_pages": list(config.reference_pages),
            "scope": "whole-run-source-order",
        },
        "glossary": _glossary_payload(glossary),
        "fallback": (
            {
                "model": config.fallback_model,
                "price_policy": _price_payload(fallback_price_policy),
                "provider": _provider_payload(fallback_price_policy, zdr=config.zdr),
            }
            if config.fallback_model is not None and fallback_price_policy is not None
            else None
        ),
        "images": False,
        "max_regions_per_request": config.max_regions_per_request,
        "max_output_tokens": config.effective_translation_max_output_tokens,
        **_request_settings_payload(
            reasoning=config.translation_reasoning,
            max_output_tokens=config.effective_translation_max_output_tokens,
            request_context_limit_tokens=(
                config.translation_request_context_limit_tokens
            ),
        ),
        "translation_execution_policy": TRANSLATION_EXECUTION_POLICY_VERSION,
        "model": config.translation_model,
        "price_policy": _price_payload(price_policy),
        "prompt_version": config.translation_prompt_version,
        "provider": _provider_payload(price_policy, zdr=config.zdr),
        "source_sha256": document_id,
        "zdr": config.zdr,
    }


def _revise_config_payload(
    config: BookWorkflowConfig,
    *,
    document_id: str,
    glossary: GlossaryArtifact | None,
    price_policy: ModelPricePolicy,
) -> dict[str, object]:
    return {
        "allow_unpriced_model": config.allow_unpriced_model,
        "batch": {
            "context": "halo-ocr-pages",
            "scope": "whole-run-source-order",
        },
        "glossary": _glossary_payload(glossary),
        "images": False,
        "max_regions_per_review_request": config.max_regions_per_review_request,
        "max_output_tokens": config.effective_review_max_output_tokens,
        **_request_settings_payload(
            reasoning=config.review_reasoning,
            max_output_tokens=config.effective_review_max_output_tokens,
            request_context_limit_tokens=config.review_request_context_limit_tokens,
        ),
        "model": config.review_model,
        "price_policy": _price_payload(price_policy),
        "prompt_version": config.review_prompt_version,
        "provider": _provider_payload(price_policy, zdr=config.zdr),
        "revision_application_policy": REVISION_APPLICATION_POLICY_VERSION,
        "source_sha256": document_id,
        "zdr": config.zdr,
    }


def _vision_corrective_config_payload(
    config: BookWorkflowConfig,
    *,
    document_id: str,
    glossary: GlossaryArtifact | None,
    review_price_policy: ModelPricePolicy,
) -> dict[str, object]:
    corrective = config.vision_corrective
    if corrective is None:
        raise ValueError("vision corrective stage requires opt-in configuration")
    return {
        "candidate": corrective.candidate.model_dump(mode="json"),
        "crop_policy": {
            "inputs": ["confined-region", "adjacent-diagram"],
            "whole_pages": False,
        },
        "semantic_review": {
            "glossary_identity": (
                None if glossary is None else glossary_identity(glossary)
            ),
            "glossary_version": (
                None if glossary is None else glossary.glossary_version
            ),
            "max_regions_per_review_request": (config.max_regions_per_review_request),
            "corrective_review_policy": VISION_CORRECTIVE_STAGE_POLICY_VERSION,
            "revision_application_policy": REVISION_APPLICATION_POLICY_VERSION,
            "max_output_tokens": config.effective_review_max_output_tokens,
            **_request_settings_payload(
                reasoning=config.review_reasoning,
                max_output_tokens=config.effective_review_max_output_tokens,
                request_context_limit_tokens=(
                    config.review_request_context_limit_tokens
                ),
            ),
            "model": config.review_model,
            "price_policy": _price_payload(review_price_policy),
            "prompt_version": config.review_prompt_version,
            "provider": _provider_payload(review_price_policy, zdr=config.zdr),
            "zdr": config.zdr,
        },
        "max_output_tokens": corrective.max_output_tokens,
        "prompt_version": corrective.prompt_version,
        "source_sha256": document_id,
        "timeout_seconds": corrective.timeout_seconds,
        "zdr": corrective.zdr,
    }


def _proof_config_payload(
    config: BookWorkflowConfig,
    *,
    document_id: str,
    proof_config_sha256: str,
    finalizer: FinalizerConfig | None = None,
) -> dict[str, object]:
    """Describe one page proof's complete configuration identity.

    The finalizer's audit tolerances shape the audit a page proof records, so a
    non-default finalizer invalidates exactly the proofs audited under the old
    tolerances. A default finalizer contributes nothing, which keeps an existing
    run's persisted proof identities unchanged.
    """

    payload: dict[str, object] = {
        "post_clean_ocr": _ocr_config_payload(config, document_id=document_id),
        "proof_config_sha256": proof_config_sha256,
        "source_sha256": document_id,
    }
    if finalizer is not None:
        from .run_request import FinalizerConfig as _FinalizerConfig

        if finalizer != _FinalizerConfig():
            payload["finalizer_config_sha256"] = finalizer.config_sha256()
    return payload


_STAGE_ADAPTERS: Mapping[BookStage, str] = {
    BookStage.RENDER: "origami-pdf.pdf.render_pdf_pages",
    BookStage.OCR: "origami-pdf.ocr",
    BookStage.TRANSLATE: "origami-pdf.translation.translate_ocr_packet",
    BookStage.REVISE: "origami-pdf.translation.review_translation_packet",
    BookStage.VISION_CORRECT: ("origami-pdf.translation.run_vision_corrective_stage"),
    BookStage.PROOF: "origami-pdf.rendering.book.render_book_page_proof",
}


def build_full_book_spec(
    config: BookWorkflowConfig,
    *,
    document_id: str,
    page_count: int,
    glossary: GlossaryArtifact | None,
    stages: Sequence[BookStage] | None = None,
    execute_pages: Sequence[int] | None = None,
    deliverable_pages: Sequence[int] | None = None,
    prerequisite_pages: Sequence[int] = (),
    proof: ProofRunConfig | None = None,
    finalizer: FinalizerConfig | None = None,
    proof_config_sha256: str | None = None,
) -> FullBookRunSpec:
    """Bind one configuration to one document as an exact, resumable run spec.

    Every configured stage gets an adapter id and a configuration digest built
    from the settings that can change that stage's bytes: the source and
    glossary identities, the renderer and OCR adapter metadata, the model,
    prompt version, ZDR flag, resolved pricing and provider routing, the batch
    composition policy, and the reviewed proof decision digest.

    `glossary` is `None` only while a run's reviewed terminology has not settled.
    The spec still describes every configured stage so the local stages remain
    resumable, and every glossary-bound stage identity records that it is
    unbound instead of borrowing another document's terminology.

    A `proof` configuration is bound by its own complete digest, and a
    `finalizer` configuration is bound because its audit tolerances shape the
    per-page audit a proof records. Both default to the library defaults, whose
    identities are exactly what an existing run's persisted proofs already
    record. `proof_config_sha256` remains available for a caller that has already
    derived that digest, but it cannot be combined with `proof`.
    """

    if page_count < 1 or page_count > MAX_BOOK_PAGES:
        raise ValueError(f"page_count outside the supported range: {page_count}")
    if glossary is not None and glossary.document_id != document_id:
        raise ValueError(
            f"the accepted glossary belongs to another document: {glossary.document_id}"
        )
    default_stages = tuple(
        stage for stage in BookStage if stage is not BookStage.VISION_CORRECT
    )
    if config.vision_corrective is not None:
        default_stages = tuple(BookStage)
    selected_stages = tuple(stages) if stages is not None else default_stages
    if not selected_stages:
        raise ValueError("a full-book run requires at least one stage")
    if BookStage.VISION_CORRECT in selected_stages and config.vision_corrective is None:
        raise ValueError(
            "vision_correct stage requires BookWorkflowConfig.vision_corrective"
        )
    invalid = [page for page in config.reference_pages if page >= page_count]
    if invalid:
        raise ValueError(f"reference pages outside the document: {invalid}")

    translate_price = resolve_model_price_policy(
        config.translation_model,
        allow_unpriced_model=config.allow_unpriced_model,
        price_policy=config.translation_price_policy,
    )
    if config.fallback_model is None:
        if config.fallback_price_policy is not None:
            raise ValueError("fallback_price_policy requires fallback_model")
        fallback_price = None
    else:
        fallback_price = resolve_model_price_policy(
            config.fallback_model,
            allow_unpriced_model=config.allow_unpriced_model,
            price_policy=config.fallback_price_policy,
        )
    review_price = resolve_model_price_policy(
        config.review_model,
        allow_unpriced_model=config.allow_unpriced_model,
        price_policy=config.review_price_policy,
    )

    payloads: dict[BookStage, dict[str, object]] = {
        BookStage.RENDER: _render_config_payload(config, document_id=document_id),
        BookStage.OCR: _ocr_config_payload(config, document_id=document_id),
        BookStage.TRANSLATE: _translate_config_payload(
            config,
            document_id=document_id,
            glossary=glossary,
            price_policy=translate_price,
            fallback_price_policy=fallback_price,
        ),
        BookStage.REVISE: _revise_config_payload(
            config,
            document_id=document_id,
            glossary=glossary,
            price_policy=review_price,
        ),
    }
    if BookStage.VISION_CORRECT in selected_stages:
        payloads[BookStage.VISION_CORRECT] = _vision_corrective_config_payload(
            config,
            document_id=document_id,
            glossary=glossary,
            review_price_policy=review_price,
        )
    if BookStage.PROOF in selected_stages:
        if proof is not None and proof_config_sha256 is not None:
            raise ValueError(
                "supply either a ProofRunConfig or an already-derived "
                "proof_config_sha256, not both"
            )
        resolved_proof = proof_config_sha256
        if resolved_proof is None:
            if proof is not None:
                resolved_proof = proof.proof_config_sha256()
            else:
                from .rendering.book import book_proof_config_sha256

                resolved_proof = book_proof_config_sha256(None)
        payloads[BookStage.PROOF] = _proof_config_payload(
            config,
            document_id=document_id,
            proof_config_sha256=resolved_proof,
            finalizer=finalizer,
        )

    stage_configs = tuple(
        StageConfiguration(
            stage=stage,
            adapter_id=_STAGE_ADAPTERS[stage],
            config_sha256=_canonical_digest(
                {"payload": payloads[stage], "stage": stage.value}
            ),
        )
        for stage in selected_stages
    )
    if deliverable_pages is None:
        deliverables = (
            tuple(range(page_count)) if execute_pages is None else tuple(execute_pages)
        )
    else:
        deliverables = tuple(deliverable_pages)
    prerequisites = tuple(prerequisite_pages)
    if execute_pages is not None and set(execute_pages) != {
        *deliverables,
        *prerequisites,
    }:
        raise ValueError(
            "execute_pages must equal the explicit deliverable/prerequisite union"
        )
    if list(deliverables) != sorted(set(deliverables)) or any(
        page < 0 or page >= page_count for page in deliverables
    ):
        raise ValueError("deliverable_pages must be unique, ascending, and in range")
    if list(prerequisites) != sorted(set(prerequisites)) or any(
        page < 0 or page >= page_count for page in prerequisites
    ):
        raise ValueError("prerequisite_pages must be unique, ascending, and in range")
    if set(deliverables) & set(prerequisites):
        raise ValueError("a page cannot be both deliverable and prerequisite")
    if prerequisites and (
        BookStage.TRANSLATE not in selected_stages
        or BookStage.OCR not in selected_stages
    ):
        raise ValueError(
            "context prerequisites require both OCR and translation stages"
        )
    context_stage = BookStage.OCR
    requirements = tuple(
        PageRequirement(
            page_index=page_index,
            role=(
                PageRole.DELIVERABLE
                if page_index in set(deliverables)
                else PageRole.CONTEXT_PREREQUISITE
            ),
            terminal_stage=(
                selected_stages[-1]
                if page_index in set(deliverables)
                else context_stage
            ),
            dependencies=(
                (
                    *(
                        PageDependencyRequirement(
                            prerequisite_page_index=prerequisite,
                            consumer_stage=BookStage.TRANSLATE,
                            required_stage=context_stage,
                        )
                        for prerequisite in prerequisites
                    ),
                    *(
                        PageDependencyRequirement(
                            prerequisite_page_index=prerequisite,
                            consumer_stage=BookStage.REVISE,
                            required_stage=context_stage,
                        )
                        for prerequisite in prerequisites
                        if BookStage.REVISE in selected_stages
                        and abs(prerequisite - page_index) == 1
                    ),
                )
                if page_index in set(deliverables)
                else ()
            ),
        )
        for page_index in sorted({*deliverables, *prerequisites})
    )
    return FullBookRunSpec(
        document_id=document_id,
        source_sha256=document_id,
        page_count=page_count,
        stages=selected_stages,
        stage_configs=stage_configs,
        page_requirements=requirements,
        reference_pages=tuple(
            page for page in config.reference_pages if page < page_count
        ),
        max_workers=config.max_page_workers,
        max_attempts=config.max_attempts,
    )


# --------------------------------------------------------------------------- #
# Persisted batch evidence
# --------------------------------------------------------------------------- #


#: Receipts a single projection may carry. Totals stay exact when the list is
#: truncated, so a large book still reports its complete measured spend.
MAX_PROJECTED_RECEIPTS = 200


class BookCallReceipt(StrictModel):
    """One persisted billed provider response for one exact chunk request.

    A settled receipt is one persisted chunk response, not necessarily one
    provider call: a bisected chunk settles as one artifact whose
    `usage.requests` counts every response that was billed for it. A failed
    receipt is one response the provider billed and strict validation then
    rejected; it carries no model content. `measured_cost` is only ever what
    the provider reported, and `estimated_cost` is only ever a pre-dispatch
    estimate that was actually persisted.

    Schema 2 added `outcome`, `response_id`, `attempt`, and the `failed_call`
    source. Schema 1 receipts persisted in an older batch manifest still read,
    and project as settled responses with no reported response identity.
    """

    schema_version: Literal[1, 2] = 2
    stage: BookStage
    page_index: Annotated[int, Field(ge=0)]
    chunk_index: Annotated[int, Field(ge=0)]
    chunk_count: Annotated[int, Field(ge=1)]
    request_sha256: Sha256
    #: `page_evidence` is a settled page artifact's own chunk evidence;
    #: `chunk_artifact` is a standalone chunk a partial or stopped page left;
    #: `failed_call` is a billed response strict validation rejected.
    source: Literal["page_evidence", "chunk_artifact", "failed_call"]
    #: `failed` marks spend that bought no usable content. It is still spend.
    outcome: Literal["settled", "failed"] = "settled"
    #: The provider's own response ID, when it reported one. It is the exact
    #: way to tell repeated billed responses to one request digest apart.
    response_id: str | None = None
    #: The persisted ordinal a failed call was filed under. It distinguishes
    #: repeated billed responses when the provider reported no response ID.
    attempt: Annotated[int, Field(ge=1)] | None = None
    usage: UsageMetadata | None = None
    measured_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None = None
    estimated_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None = None

    @model_validator(mode="after")
    def chunk_belongs_to_its_count(self) -> BookCallReceipt:
        if self.chunk_index >= self.chunk_count:
            raise ValueError("a receipt chunk index must be below its chunk count")
        if (self.source == "failed_call") != (self.outcome == "failed"):
            raise ValueError("only a failed call receipt records a failed outcome")
        return self

    @property
    def identity(self) -> tuple[BookStage, str, str | None]:
        """Return the exact dedupe key for one billed response.

        One request digest can be answered, and billed, more than once. The
        provider's response ID separates those answers; without one, a failed
        call falls back to its persisted ordinal. A settled response reports
        neither, which is exactly what makes a complete page and its own chunk
        copy of that single response count once.
        """

        if self.response_id:
            return (self.stage, self.request_sha256, f"id:{self.response_id}")
        if self.attempt is not None:
            return (self.stage, self.request_sha256, f"attempt:{self.attempt}")
        return (self.stage, self.request_sha256, None)

    def contradicts(self, other: BookCallReceipt) -> bool:
        """Report whether two copies of one identity disagree on the facts.

        `source` and `attempt` are where a candidate was found and how it was
        filed, not what the provider did, so they never make a duplicate of one
        response look like a conflicting one.
        """

        excluded = {"source", "attempt"}
        return self.model_dump(exclude=excluded) != other.model_dump(exclude=excluded)


class ReceiptTotals(StrictModel):
    """Accounting summed over one canonical, deduplicated receipt set.

    Every sum counts only what a persisted receipt actually recorded. A receipt
    the provider never priced or metered is counted in its own counter instead
    of being guessed at, so a visible total is never a partly invented one.

    Schema 2 added `failed_receipts` and `failed_cost`. A billed response that
    strict validation rejected is counted in every cumulative sum, because the
    money left regardless, and is also reported on its own so a reader can see
    how much of the spend bought nothing usable.
    """

    schema_version: Literal[2] = 2
    #: Persisted receipts counted exactly once.
    receipts: Annotated[int, Field(ge=0)] = 0
    #: Billed provider responses those receipts represent.
    requests: Annotated[int, Field(ge=0)] = 0
    prompt_tokens: Annotated[int, Field(ge=0)] = 0
    completion_tokens: Annotated[int, Field(ge=0)] = 0
    reasoning_tokens: Annotated[int, Field(ge=0)] = 0
    total_tokens: Annotated[int, Field(ge=0)] = 0
    #: Provider-reported cost only. It is never estimated or extrapolated.
    measured_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] = 0.0
    #: Sum of the pre-dispatch estimates that were actually persisted.
    estimated_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] = 0.0
    #: The most expensive single receipt, for a per-call comparison.
    max_receipt_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None = None
    #: Receipts whose spend the provider never reported.
    unpriced_receipts: Annotated[int, Field(ge=0)] = 0
    #: Receipts with no provider usage metadata at all.
    unmetered_receipts: Annotated[int, Field(ge=0)] = 0
    #: Receipts persisted without a pre-dispatch estimate.
    unestimated_receipts: Annotated[int, Field(ge=0)] = 0
    #: Receipt candidates that were unreadable or contradicted a counted one.
    rejected_receipts: Annotated[int, Field(ge=0)] = 0
    #: Receipts for billed responses strict validation rejected.
    failed_receipts: Annotated[int, Field(ge=0)] = 0
    #: The measured spend inside `measured_cost` those failed receipts carry.
    failed_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] = 0.0

    @classmethod
    def of(
        cls, receipts: Iterable[BookCallReceipt], *, rejected: int = 0
    ) -> ReceiptTotals:
        """Sum one deduplicated receipt set without inventing a missing value."""

        counted = requests = prompt = completion = reasoning = total = 0
        unpriced = unmetered = unestimated = failed = 0
        measured = estimated = failed_measured = 0.0
        dearest: float | None = None
        for receipt in receipts:
            counted += 1
            if receipt.outcome == "failed":
                failed += 1
                failed_measured += receipt.measured_cost or 0.0
            usage = receipt.usage
            if usage is None or usage.requests is None:
                unmetered += 1
            if usage is not None:
                requests += usage.requests or 0
                prompt += usage.prompt_tokens or 0
                completion += usage.completion_tokens or 0
                reasoning += usage.reasoning_tokens or 0
                total += usage.total_tokens or 0
            if receipt.measured_cost is None:
                unpriced += 1
            else:
                measured += receipt.measured_cost
                dearest = max(receipt.measured_cost, dearest or 0.0)
            if receipt.estimated_cost is None:
                unestimated += 1
            else:
                estimated += receipt.estimated_cost
        return cls(
            receipts=counted,
            requests=requests,
            prompt_tokens=prompt,
            completion_tokens=completion,
            reasoning_tokens=reasoning,
            total_tokens=total,
            measured_cost=round(measured, 12),
            estimated_cost=round(estimated, 12),
            max_receipt_cost=dearest,
            unpriced_receipts=unpriced,
            unmetered_receipts=unmetered,
            unestimated_receipts=unestimated,
            rejected_receipts=rejected,
            failed_receipts=failed,
            failed_cost=round(failed_measured, 12),
        )


class BookStageReceiptTotals(StrictModel):
    """One network stage's receipt-backed subtotal."""

    stage: BookStage
    totals: ReceiptTotals


@dataclass(frozen=True, slots=True)
class BookReceipts:
    """One run's canonical receipt set, deduplicated by stage and request."""

    receipts: tuple[BookCallReceipt, ...] = ()
    #: Candidates that were unreadable, misfiled, or contradicted a counted one.
    rejected: int = 0

    def totals(self) -> ReceiptTotals:
        """Return the cumulative accounting for every counted receipt."""

        return ReceiptTotals.of(self.receipts, rejected=self.rejected)

    def stage_totals(self) -> tuple[BookStageReceiptTotals, ...]:
        """Return one subtotal per stage that recorded a receipt."""

        return tuple(
            BookStageReceiptTotals(
                stage=stage,
                totals=ReceiptTotals.of(
                    receipt for receipt in self.receipts if receipt.stage is stage
                ),
            )
            for stage in RECEIPT_STAGES
            if any(receipt.stage is stage for receipt in self.receipts)
        )

    def most_expensive_first(
        self, limit: int = MAX_PROJECTED_RECEIPTS
    ) -> tuple[BookCallReceipt, ...]:
        """Return a bounded receipt list, dearest first, then document order."""

        order = {stage: index for index, stage in enumerate(RECEIPT_STAGES)}
        ranked = sorted(
            self.receipts,
            key=lambda receipt: (
                -(receipt.measured_cost or 0.0),
                order.get(receipt.stage, len(order)),
                receipt.page_index,
                receipt.chunk_index,
            ),
        )
        return tuple(ranked[:limit])


class BookBatchPage(StrictModel):
    """One page's outcome inside a whole-book batch call."""

    page_index: Annotated[int, Field(ge=0)]
    artifact: RelativePath
    artifact_sha256: Sha256
    request_sha256: Sha256 | None = None
    cache_hit: bool | None = None
    estimated_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None = None
    actual_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None = None
    needs_review: Annotated[int, Field(ge=0)] | None = None
    recovered: bool = False

    @field_validator("artifact")
    @classmethod
    def artifact_is_relative(cls, value: str) -> str:
        return normalize_relative_path(value)


class BookBatchFailure(StrictModel):
    """One page or aggregate failure recorded before the exception propagates."""

    page_index: Annotated[int, Field(ge=0)] | None = None
    error_type: NonEmptyString
    detail: NonEmptyString
    retryable: bool


class BookBatchManifest(StrictModel):
    """Aggregate cost and disposition evidence for one whole-book batch call."""

    schema_version: Literal[1] = 1
    stage: BookStage
    status: Literal["complete", "partial", "failed"]
    document_id: Sha256
    config_sha256: Sha256
    model: NonEmptyString
    prompt_version: NonEmptyString
    zdr: bool
    glossary_version: NonEmptyString
    glossary_identity: Sha256
    requested_pages: tuple[Annotated[int, Field(ge=0)], ...]
    pages: tuple[BookBatchPage, ...] = ()
    cache_hits: Annotated[int, Field(ge=0)] = 0
    needs_review: Annotated[int, Field(ge=0)] = 0
    estimated_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None = None
    actual_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None = None
    #: Every paid response this batch could prove from persisted evidence for
    #: its requested pages. A failed batch settles no page yet may still have
    #: paid for standalone chunks, so this may be non-empty while `pages` is not.
    receipts: tuple[BookCallReceipt, ...] = ()
    failures: tuple[BookBatchFailure, ...] = ()

    @model_validator(mode="after")
    def status_matches_evidence(self) -> BookBatchManifest:
        requested = list(self.requested_pages)
        if requested != sorted(set(requested)):
            raise ValueError("requested pages must be unique and in document order")
        settled = [page.page_index for page in self.pages]
        if settled != sorted(set(settled)):
            raise ValueError("batch pages must be unique and in document order")
        if not set(requested).issuperset(settled):
            raise ValueError("batch pages must belong to the requested pages")
        if self.status == "complete":
            if self.failures or settled != requested:
                raise ValueError("a complete batch settles every requested page")
        elif not self.failures:
            raise ValueError("an incomplete batch must record why it stopped")
        if self.status == "failed" and self.pages:
            raise ValueError("a failed batch recovered no page artifact")
        return self


class BookVisionCorrectiveStageArtifact(StrictModel):
    """Binds vision evidence to corrective semantic outputs or exact passthroughs."""

    schema_version: Literal[1] = 1
    document_id: Sha256
    page_index: Annotated[int, Field(ge=0)]
    vision_report: RelativePath
    vision_report_sha256: Sha256
    semantic_review: RelativePath
    semantic_review_sha256: Sha256
    revision: RelativePath
    revision_sha256: Sha256
    reviewed_translation: RelativePath
    reviewed_translation_sha256: Sha256
    scorecard: RelativePath
    scorecard_sha256: Sha256
    needs_review: Annotated[int, Field(ge=0)]

    @field_validator(
        "vision_report",
        "semantic_review",
        "revision",
        "reviewed_translation",
        "scorecard",
    )
    @classmethod
    def artifact_paths_are_relative(cls, value: str) -> str:
        return normalize_relative_path(value)


# --------------------------------------------------------------------------- #
# Canonical receipt reconstruction
# --------------------------------------------------------------------------- #

#: Every stage that can pay OpenRouter, in dispatch order.
RECEIPT_STAGES: tuple[BookStage, ...] = (
    BookStage.TRANSLATE,
    BookStage.REVISE,
    BookStage.VISION_CORRECT,
)

BOOK_CHUNK_DIRNAME = ".chunks"
_PAGE_DIR_GLOB = "p[0-9][0-9][0-9][0-9]"
_CHUNK_GLOB = "c[0-9][0-9][0-9][0-9]"
_TRANSLATION_PAGE_SUFFIX = ".translation.json"
_TRANSLATION_CHUNK_SUFFIX = ".translation-chunk.json"
_REVIEW_PAGE_SUFFIX = ".review.json"
_REVIEW_CHUNK_SUFFIX = ".review.json"


def book_receipt_roots(
    run_root: str | Path, stage: BookStage
) -> tuple[tuple[Path, bool], ...]:
    """Return each directory that can hold one stage's receipts.

    The flag reports whether the directory holds review-shaped artifacts. A
    corrective-vision run keeps one semantic-review directory per page, plus one
    per verification round, and each is a receipt root of its own.
    """

    root = Path(run_root)
    if stage is BookStage.TRANSLATE:
        return ((book_translation_dir(root), False),)
    if stage is BookStage.REVISE:
        return ((book_review_dir(root), True),)
    if stage is not BookStage.VISION_CORRECT:
        return ()
    corrective = root / BOOK_ROOT_DIRNAME / BOOK_VISION_CORRECTIVE_DIRNAME
    roots: list[tuple[Path, bool]] = []
    for page_dir in sorted(corrective.glob("page-[0-9][0-9][0-9][0-9]")):
        semantic = page_dir / "semantic-review"
        if not semantic.is_dir():
            continue
        roots.append((semantic, True))
        roots.extend(
            (verification, True)
            for verification in sorted(semantic.glob("verification-*"))
            if verification.is_dir()
        )
    return tuple(roots)


def book_stage_receipts(
    run_root: str | Path,
    *,
    stage: BookStage,
    document_id: str,
    manifest: BookBatchManifest | None = None,
    pages: Sequence[int] | None = None,
) -> BookReceipts:
    """Reconstruct one stage's canonical receipts from persisted evidence.

    Each page contributes settled evidence from exactly one source: a page
    artifact that verifies against this run contributes its own chunk evidence,
    and a page without one contributes its standalone chunk artifacts. A page
    is never counted from both, so a resumed run cannot bill the same response
    twice.

    Failed-call receipts are always read. A billed response that strict
    validation rejected is spend that a later successful retry never refunds,
    so a settled page must not hide it.
    """

    wanted = None if pages is None else set(pages)
    digests = {} if manifest is None else _manifest_page_digests(run_root, manifest)
    collected: dict[tuple[BookStage, str, str | None], BookCallReceipt] = {}
    rejected = 0
    for directory, review_shaped in book_receipt_roots(run_root, stage):
        page_suffix = _REVIEW_PAGE_SUFFIX if review_shaped else _TRANSLATION_PAGE_SUFFIX
        for page_index in _receipt_page_indexes(directory, page_suffix):
            if wanted is not None and page_index not in wanted:
                continue
            label = f"p{page_index + 1:04d}"
            chunk_dir = directory / BOOK_CHUNK_DIRNAME / label
            page_receipts = _page_evidence_receipts(
                directory / f"{label}{page_suffix}",
                stage=stage,
                page_index=page_index,
                document_id=document_id,
                review_shaped=review_shaped,
                expected_sha256=digests.get(page_index),
            )
            if page_receipts is None:
                page_receipts, misfiled = _chunk_artifact_receipts(
                    chunk_dir,
                    stage=stage,
                    page_index=page_index,
                    document_id=document_id,
                    review_shaped=review_shaped,
                )
                rejected += misfiled
            failed, misfiled = _failed_call_receipts(
                chunk_dir,
                stage=stage,
                page_index=page_index,
                document_id=document_id,
                review_shaped=review_shaped,
            )
            rejected += misfiled
            for receipt in (*page_receipts, *failed):
                counted = collected.get(receipt.identity)
                if counted is None:
                    collected[receipt.identity] = receipt
                elif counted.contradicts(receipt):
                    rejected += 1
    return BookReceipts(
        receipts=tuple(
            sorted(
                collected.values(),
                key=lambda receipt: (
                    receipt.page_index,
                    receipt.chunk_index,
                    receipt.outcome == "failed",
                    receipt.attempt or 0,
                    receipt.response_id or "",
                ),
            )
        ),
        rejected=rejected,
    )


def book_run_receipts(
    run_root: str | Path,
    *,
    document_id: str,
    manifests: Sequence[BookBatchManifest | None] = (),
) -> BookReceipts:
    """Reconstruct every stage's receipts as one canonical, deduplicated set.

    `manifests` are optional verification evidence: when a batch manifest
    records a page's artifact digest, only that exact artifact may contribute
    page evidence. Missing manifests never hide a paid response, because the
    persisted chunk artifacts remain the fallback source.
    """

    by_stage = {
        manifest.stage: manifest for manifest in manifests if manifest is not None
    }
    receipts: list[BookCallReceipt] = []
    rejected = 0
    for stage in RECEIPT_STAGES:
        stage_receipts = book_stage_receipts(
            run_root,
            stage=stage,
            document_id=document_id,
            manifest=by_stage.get(stage),
        )
        receipts.extend(stage_receipts.receipts)
        rejected += stage_receipts.rejected
    return BookReceipts(receipts=tuple(receipts), rejected=rejected)


def _manifest_page_digests(
    run_root: str | Path, manifest: BookBatchManifest
) -> dict[int, str]:
    """Return the artifact digest a manifest requires for each settled page."""

    root = Path(run_root)
    digests: dict[int, str] = {}
    for page in manifest.pages:
        candidate = root.joinpath(*PurePosixPath(page.artifact).parts)
        label = f"p{page.page_index + 1:04d}"
        if candidate.name.startswith(label):
            digests[page.page_index] = page.artifact_sha256
    return digests


def _receipt_page_indexes(directory: Path, page_suffix: str) -> list[int]:
    """Return every page a directory holds a page artifact or chunk dir for."""

    indexes: set[int] = set()
    if directory.is_dir():
        for path in directory.glob(f"{_PAGE_DIR_GLOB}{page_suffix}"):
            index = _page_label_index(path.name)
            if index is not None:
                indexes.add(index)
    chunk_root = directory / BOOK_CHUNK_DIRNAME
    if chunk_root.is_dir():
        for path in chunk_root.glob(_PAGE_DIR_GLOB):
            index = _page_label_index(path.name)
            if index is not None and path.is_dir():
                indexes.add(index)
    return sorted(indexes)


def _page_label_index(name: str) -> int | None:
    """Return the zero-based page index a `pNNNN` label names."""

    digits = name[1:5]
    if not name.startswith("p") or not digits.isdigit() or int(digits) < 1:
        return None
    return int(digits) - 1


def _page_evidence_receipts(
    path: Path,
    *,
    stage: BookStage,
    page_index: int,
    document_id: str,
    review_shaped: bool,
    expected_sha256: str | None,
) -> list[BookCallReceipt] | None:
    """Return one settled page artifact's receipts, or None when unverified."""

    if not path.is_file():
        return None
    try:
        if expected_sha256 is not None and sha256_file(path) != expected_sha256:
            return None
        artifact: TranslationReviewArtifact | TranslationArtifact = (
            read_translation_review_artifact(path)
            if review_shaped
            else read_translation_artifact(path)
        )
    except (OSError, ValueError):
        return None
    if artifact.document_id != document_id or artifact.page_index != page_index:
        return None
    if isinstance(artifact, TranslationReviewArtifact):
        return [
            BookCallReceipt(
                stage=stage,
                page_index=page_index,
                chunk_index=chunk.chunk_index,
                chunk_count=chunk.chunk_count,
                request_sha256=chunk.chunk_request_sha256,
                source="page_evidence",
                response_id=chunk.response_id,
                usage=chunk.usage,
                measured_cost=chunk.cost,
                estimated_cost=chunk.estimated_cost,
            )
            for chunk in artifact.chunks
        ]
    if artifact.chunk_evidence:
        return [
            BookCallReceipt(
                stage=stage,
                page_index=page_index,
                chunk_index=chunk.chunk_index,
                chunk_count=chunk.chunk_count,
                request_sha256=chunk.request_sha256,
                source="page_evidence",
                response_id=chunk.response_id,
                usage=chunk.usage,
                measured_cost=chunk.cost,
                estimated_cost=chunk.estimated_cost,
            )
            for chunk in artifact.chunk_evidence
        ]
    # A translation persisted before per-chunk evidence existed still proves one
    # paid page request, keyed by the page request digest it recorded.
    return [
        BookCallReceipt(
            stage=stage,
            page_index=page_index,
            chunk_index=0,
            chunk_count=1,
            request_sha256=artifact.request_sha256,
            source="page_evidence",
            response_id=artifact.result.response_id,
            usage=artifact.result.usage,
            measured_cost=artifact.result.cost,
            estimated_cost=None,
        )
    ]


def _chunk_artifact_receipts(
    chunk_dir: Path,
    *,
    stage: BookStage,
    page_index: int,
    document_id: str,
    review_shaped: bool,
) -> tuple[list[BookCallReceipt], int]:
    """Return one page's standalone chunk receipts and its rejected candidates."""

    if not chunk_dir.is_dir():
        return [], 0
    suffix = _REVIEW_CHUNK_SUFFIX if review_shaped else _TRANSLATION_CHUNK_SUFFIX
    receipts: list[BookCallReceipt] = []
    rejected = 0
    for path in sorted(chunk_dir.glob(f"{_CHUNK_GLOB}{suffix}")):
        expected_index = int(path.name[1:5]) - 1
        try:
            if review_shaped:
                chunk = read_translation_review_chunk_artifact(path)
                request_sha256 = chunk.chunk_request_sha256
                estimated_cost: float | None = chunk.estimated_cost
            else:
                chunk = read_translation_chunk_artifact(path)
                request_sha256 = chunk.request_sha256
                estimated_cost = chunk.estimated_cost
        except (OSError, ValueError):
            rejected += 1
            continue
        if (
            chunk.document_id != document_id
            or chunk.page_index != page_index
            or chunk.chunk_index != expected_index
        ):
            rejected += 1
            continue
        receipts.append(
            BookCallReceipt(
                stage=stage,
                page_index=page_index,
                chunk_index=chunk.chunk_index,
                chunk_count=chunk.chunk_count,
                request_sha256=request_sha256,
                source="chunk_artifact",
                response_id=chunk.result.response_id,
                usage=chunk.result.usage,
                measured_cost=chunk.result.cost,
                estimated_cost=estimated_cost,
            )
        )
    return receipts, rejected


def _failed_call_receipts(
    chunk_dir: Path,
    *,
    stage: BookStage,
    page_index: int,
    document_id: str,
    review_shaped: bool,
) -> tuple[list[BookCallReceipt], int]:
    """Return one page's billed-but-rejected receipts and its rejected candidates.

    A failed call is filed by the dispatch that paid for it, so it belongs to
    the receipt root it sits under. `kind` is checked against that root's
    dispatch shape, which catches a misfiled artifact without asking the
    adapter to know a pipeline stage it never sees.
    """

    if not chunk_dir.is_dir():
        return [], 0
    expected_kind = "review" if review_shaped else "translation"
    receipts: list[BookCallReceipt] = []
    rejected = 0
    for path in sorted(chunk_dir.glob(FAILED_CALL_GLOB)):
        expected_index = int(path.name[1:5]) - 1
        try:
            artifact = read_failed_call_artifact(path)
        except (OSError, ValueError):
            rejected += 1
            continue
        if (
            artifact.kind != expected_kind
            or artifact.document_id != document_id
            or artifact.page_index != page_index
            or artifact.chunk_index != expected_index
        ):
            rejected += 1
            continue
        billed = artifact.failure.billed
        receipts.append(
            BookCallReceipt(
                stage=stage,
                page_index=page_index,
                chunk_index=artifact.chunk_index,
                chunk_count=artifact.chunk_count,
                request_sha256=artifact.request_sha256,
                source="failed_call",
                outcome="failed",
                response_id=billed.response_id,
                attempt=artifact.attempt,
                usage=billed.usage,
                measured_cost=billed.cost,
                estimated_cost=billed.estimated_cost,
            )
        )
    return receipts, rejected


# --------------------------------------------------------------------------- #
# Injected adapter contracts
# --------------------------------------------------------------------------- #


class RenderPages(Protocol):
    """`origami_pdf.pdf.render_pdf_pages`."""

    def __call__(
        self, path: Path, run_dir: Path, page_indexes: list[int], dpi: int
    ) -> list[PageArtifact]: ...


class TranslatePacket(Protocol):
    """`origami_pdf.translation.translate_ocr_packet`."""

    def __call__(
        self,
        ocr_paths: list[Path],
        *,
        output_dir: Path,
        glossary: GlossaryArtifact,
        model: str,
        prompt_version: str,
        zdr: bool,
        max_output_tokens: int,
        reasoning: ReasoningConfig,
        request_context_limit_tokens: int | None,
        max_api_concurrency: int,
        max_regions_per_request: int,
        allow_unpriced_model: bool,
        price_policy: ModelPricePolicy | None,
        fallback_model: str | None,
        fallback_price_policy: ModelPricePolicy | None,
        cancellation: Cancellation | None,
        context_ocr_paths_by_page: Mapping[int, Sequence[Path]],
        dependency_root: Path,
    ) -> TranslationPacketManifest: ...


class ReviewPacket(Protocol):
    """`origami_pdf.translation.review_translation_packet`."""

    def __call__(
        self,
        ocr_paths: Sequence[Path],
        translation_paths: Sequence[Path],
        *,
        output_dir: Path,
        glossary: GlossaryArtifact,
        model: str,
        context_ocr_paths: Sequence[Path],
        prompt_version: str,
        zdr: bool,
        max_output_tokens: int,
        reasoning: ReasoningConfig,
        request_context_limit_tokens: int | None,
        max_api_concurrency: int,
        max_regions_per_review_request: int,
        allow_unpriced_model: bool,
        price_policy: ModelPricePolicy | None,
        cancellation: Cancellation | None,
        dependency_root: Path,
    ) -> TranslationReviewPacketManifest: ...


class ReviewWithVision(Protocol):
    """Semantic review with one page's dedicated crop-vision evidence."""

    def __call__(
        self,
        ocr_paths: Sequence[Path],
        translation_paths: Sequence[Path],
        *,
        output_dir: Path,
        glossary: GlossaryArtifact,
        model: str,
        context_ocr_paths: Sequence[Path],
        prompt_version: str,
        zdr: bool,
        max_output_tokens: int,
        reasoning: ReasoningConfig,
        request_context_limit_tokens: int | None,
        max_api_concurrency: int,
        max_regions_per_review_request: int,
        allow_unpriced_model: bool,
        price_policy: ModelPricePolicy | None,
        vision_evidence_paths: Mapping[int, Path],
        cancellation: Cancellation | None,
        dependency_root: Path,
    ) -> TranslationReviewPacketManifest: ...


class CorrectVision(Protocol):
    """`origami_pdf.translation.run_vision_corrective_stage`."""

    def __call__(
        self,
        ocr_json: Path,
        source_image: Path,
        reviewed_translation_json: Path,
        scorecard_json: Path,
        output_dir: Path,
        *,
        config: VisionCorrectiveConfig,
    ) -> VisionCorrectiveReport: ...


class RenderBookPageProof(Protocol):
    """`origami_pdf.rendering.book.render_book_page_proof`."""

    def __call__(
        self,
        source_pdf: str | Path,
        page: PacketPageInput,
        run_root: str | Path,
        *,
        decision: BookDecisionFile | None,
        typeset_config: TypesetConfig | None,
        cleanup_config: CleanupConfig | None,
        audit_tolerances: Mapping[str, float] | None,
        ocr_backend: OCRBackend | None,
        input_root: str | Path | None,
    ) -> BookPageProof: ...


def _default_ocr_backend(config: BookWorkflowConfig) -> OCRBackend:
    """Build the run's single OCR backend from the one construction policy."""

    from .cli import _build_ocr_backend

    return _build_ocr_backend(
        config.ocr_backend,
        device=config.ocr_device,
        lite=config.ocr_lite,
    )


def _default_review_packet() -> ReviewPacket:
    from .translation.review import review_translation_packet

    return review_translation_packet


def _default_review_with_vision() -> ReviewWithVision:
    from .translation.review import review_translation_packet

    return review_translation_packet


def _default_render_proof() -> RenderBookPageProof:
    from .rendering.book import render_book_page_proof

    return render_book_page_proof


@dataclass(frozen=True, slots=True)
class _PageResult:
    """One page's settled artifact inside a batch."""

    artifact: str
    needs_review: int


@dataclass(frozen=True, slots=True)
class _BatchOutcome:
    """One whole-book batch call, answered page by page."""

    pages: Mapping[int, _PageResult]
    detail: str | None
    retryable: bool

    def outcome_for(self, page_index: int, stage: BookStage) -> StageOutcome:
        settled = self.pages.get(page_index)
        if settled is not None:
            if settled.needs_review:
                return StageOutcome(
                    status=StageOutcomeStatus.NEEDS_REVIEW,
                    output_artifact=settled.artifact,
                    detail=(
                        f"{settled.needs_review} region(s) remain unresolved after "
                        f"{stage.value}"
                    ),
                )
            return StageOutcome(
                status=StageOutcomeStatus.COMPLETE,
                output_artifact=settled.artifact,
            )
        return StageOutcome(
            status=StageOutcomeStatus.FAILED,
            detail=self.detail
            or f"the whole-book {stage.value} batch produced no artifact for this page",
            retryable=self.retryable,
        )


@dataclass(frozen=True, slots=True)
class _BatchEpochOutcome:
    """The shared result produced for one scheduler attempt epoch."""

    attempt: int
    outcome: _BatchOutcome


@dataclass(frozen=True, slots=True)
class _CorrectiveReview:
    """The exact semantic artifacts the corrective stage binds for one page."""

    semantic_review: Path
    revision: Path
    reviewed_translation: Path
    scorecard: Path
    needs_review: int


def _retryable_error(error: BaseException) -> bool:
    """Report whether a transient provider/model response merits another epoch."""

    if isinstance(error, TranslationPacketError):
        failures = error.page_failures
        return bool(failures) and all(
            _retryable_error(failure) for _, failure in failures
        )
    if isinstance(error, TranslationFallbackError):
        return _retryable_error(error.primary_error)
    if isinstance(error, TranslationTransientProviderError):
        return True
    if isinstance(error, TranslationSchemaError):
        return error.model_response
    if isinstance(error, TranslationRouteUnavailableError):
        return True
    if isinstance(error, TranslationHTTPError):
        return (
            error.status_code in {408, 409, 425, 429} or 500 <= error.status_code <= 599
        )
    return False


def _detail(error: BaseException) -> str:
    text = f"{type(error).__name__}: {error}".strip()
    return text if text else type(error).__name__


# --------------------------------------------------------------------------- #
# The production worker
# --------------------------------------------------------------------------- #


class BookStageWorker:
    """The production `StageWorker` for every configured full-book stage.

    One instance serves one `run_full_book` invocation: it owns the single OCR
    backend, the document-scoped translation and review batches, and the opt-in
    per-page vision-informed semantic re-review, so successful work is not repeated.
    """

    def __init__(
        self,
        config: BookWorkflowConfig,
        *,
        spec: FullBookRunSpec,
        run_root: str | Path,
        source_pdf: str | Path,
        glossary: GlossaryArtifact | None,
        decision: BookDecisionFile | None = None,
        typeset_config: TypesetConfig | None = None,
        cleanup_config: CleanupConfig | None = None,
        audit_tolerances: Mapping[str, float] | None = None,
        render_pages: RenderPages | None = None,
        ocr_backend_factory: Callable[[], OCRBackend] | None = None,
        translate_packet: TranslatePacket | None = None,
        review_packet: ReviewPacket | None = None,
        review_with_vision: ReviewWithVision | None = None,
        correct_vision: CorrectVision | None = None,
        render_proof: RenderBookPageProof | None = None,
        cancellation: Cancellation | None = None,
    ) -> None:
        if glossary is not None and glossary.document_id != spec.document_id:
            raise BookWorkflowError(
                "the accepted glossary belongs to another document: "
                f"{glossary.document_id}"
            )
        if tuple(spec.reference_pages) != tuple(
            page for page in config.reference_pages if page < spec.page_count
        ):
            raise BookWorkflowError(
                "the run spec does not carry the configured reference pages"
            )
        self._config = config
        self._spec = spec
        self._root = Path(run_root)
        self._source_pdf = Path(source_pdf)
        self._glossary = glossary
        self._decision = decision
        self._typeset_config = typeset_config
        self._cleanup_config = cleanup_config
        self._audit_tolerances = audit_tolerances
        self._render_pages: RenderPages = render_pages or render_pdf_pages
        self._ocr_backend_factory = ocr_backend_factory or (
            lambda: _default_ocr_backend(config)
        )
        self._translate_packet: TranslatePacket = (
            translate_packet or translate_ocr_packet
        )
        self._review_packet = review_packet
        self._review_with_vision: ReviewWithVision = (
            review_with_vision or _default_review_with_vision()
        )
        self._correct_vision: CorrectVision = (
            correct_vision or run_vision_corrective_stage
        )
        self._render_proof = render_proof
        self._cancellation = cancellation

        self._backend: OCRBackend | None = None
        self._backend_lock = threading.Lock()
        self._render_lock = threading.Lock()
        self._translation: _BatchEpochOutcome | None = None
        self._translation_lock = threading.Lock()
        self._review: _BatchEpochOutcome | None = None
        self._review_lock = threading.Lock()

    # -- dispatch ---------------------------------------------------------- #

    def __call__(self, task: StageTask) -> StageOutcome:
        """Run exactly one page-stage attempt and report its evidence."""

        if task.spec.document_id != self._spec.document_id:
            return StageOutcome(
                status=StageOutcomeStatus.FAILED,
                detail="stage task belongs to another document",
            )
        handlers: Mapping[BookStage, Callable[[StageTask], StageOutcome]] = {
            BookStage.RENDER: self._render,
            BookStage.OCR: self._ocr,
            BookStage.TRANSLATE: self._translate,
            BookStage.REVISE: self._revise,
            BookStage.VISION_CORRECT: self._vision_correct,
            BookStage.PROOF: self._proof,
        }
        handler = handlers.get(task.stage)
        if handler is None:  # pragma: no cover - BookStage is exhaustive
            return StageOutcome(
                status=StageOutcomeStatus.FAILED,
                detail=f"no production adapter for stage {task.stage.value}",
            )
        try:
            return handler(task)
        except FullBookCancelled:
            # A cooperative stop is never one page's failure evidence.
            raise
        except Exception as error:  # noqa: BLE001 - one page's failure is evidence
            return StageOutcome(
                status=StageOutcomeStatus.FAILED,
                detail=_detail(error),
                retryable=_retryable_error(error),
            )

    # -- shared helpers ---------------------------------------------------- #

    def _relative(self, path: Path) -> str:
        resolved = Path(path)
        try:
            return normalize_relative_path(resolved.relative_to(self._root).as_posix())
        except ValueError as error:
            raise BookWorkflowError(
                f"stage output escapes the run root: {resolved}"
            ) from error

    def _paths(self, page_index: int) -> BookPagePaths:
        return self._config.page_paths(self._root, page_index)

    def _raise_if_cancelled(self, what: str) -> None:
        """Stop before this layer submits provider work it was asked not to.

        Every already-submitted call inside a running batch still settles and
        persists its own artifacts; this guard only refuses to start more.
        """

        if self._cancellation is not None and self._cancellation.is_cancelled():
            raise FullBookCancelled(f"stopped before dispatching {what}")

    @property
    def _bound_glossary(self) -> GlossaryArtifact:
        """Return the accepted glossary every network stage must bind.

        A run whose reviewed terminology has not settled never dispatches these
        stages, so reaching this guard means a caller tried to translate or
        review without the prerequisite rather than that any glossary is
        optional here.
        """

        if self._glossary is None:
            raise BookWorkflowError(
                "this stage requires the run's accepted glossary; the reviewed "
                "terminology pages have not settled"
            )
        return self._glossary

    def ocr_backend(self) -> OCRBackend:
        """Return this run's single OCR backend, constructing it on first use."""

        with self._backend_lock:
            if self._backend is None:
                self._backend = self._ocr_backend_factory()
            return self._backend

    # -- render ------------------------------------------------------------ #

    def _render(self, task: StageTask) -> StageOutcome:
        adopted = self._adopt_rendered_page(task.page_index)
        if adopted is not None:
            return StageOutcome(
                status=StageOutcomeStatus.COMPLETE, output_artifact=adopted
            )
        artifacts = self._render_pages(
            self._source_pdf, self._root, [task.page_index], self._config.dpi
        )
        artifact = next(
            (item for item in artifacts if item.page_index == task.page_index), None
        )
        if artifact is None:
            raise BookWorkflowError(
                f"the renderer produced no artifact for page {task.page_index + 1}"
            )
        image_path = self._root / artifact.source_image
        digest = sha256_file(image_path)
        if digest != artifact.sha256:
            raise BookWorkflowError(
                f"rendered page {task.page_index + 1} does not match its digest"
            )
        self._record_rendered_page(artifact)
        return StageOutcome(
            status=StageOutcomeStatus.COMPLETE,
            output_artifact=self._relative(image_path),
        )

    def _render_manifest_path(self) -> Path:
        return self._root / f"render-{self._config.dpi}dpi.json"

    def _read_render_manifest(self) -> RenderManifest | None:
        path = self._render_manifest_path()
        if not path.is_file():
            return None
        manifest = RenderManifest.model_validate_json(path.read_text(encoding="utf-8"))
        if manifest.document_id != self._spec.document_id:
            raise BookWorkflowError(
                f"render manifest belongs to another document: {path}"
            )
        if manifest.dpi != self._config.dpi:  # pragma: no cover - name carries the dpi
            raise BookWorkflowError(f"render manifest records another dpi: {path}")
        return manifest

    def _adopt_rendered_page(self, page_index: int) -> str | None:
        """Adopt an already rendered canonical page image, or return None.

        Adoption requires recorded provenance: the run's render manifest must
        name this page at this dpi, and the file on disk must still hash to the
        digest that manifest recorded.
        """

        manifest = self._read_render_manifest()
        if manifest is None:
            return None
        recorded = next(
            (page for page in manifest.pages if page.page_index == page_index), None
        )
        if recorded is None:
            return None
        image_path = self._root / recorded.source_image
        expected_dir = self._paths(page_index).page_dir
        if image_path.parent != expected_dir or not image_path.is_file():
            return None
        if sha256_file(image_path) != recorded.sha256:
            return None
        return self._relative(image_path)

    def _record_rendered_page(self, artifact: PageArtifact) -> None:
        """Merge one rendered page into the run's render manifest."""

        with self._render_lock:
            manifest = self._read_render_manifest()
            pages = [] if manifest is None else list(manifest.pages)
            pages = [page for page in pages if page.page_index != artifact.page_index]
            pages.append(artifact)
            pages.sort(key=lambda page: page.page_index)
            atomic_write_json(
                self._render_manifest_path(),
                RenderManifest(
                    document_id=self._spec.document_id,
                    source_sha256=self._spec.source_sha256,
                    dpi=self._config.dpi,
                    pages=pages,
                ),
            )

    # -- ocr ---------------------------------------------------------------- #

    def _ocr(self, task: StageTask) -> StageOutcome:
        paths = self._paths(task.page_index)
        image_path, image_sha256 = self._source_image(task)
        adopted = self._adopt_ocr_page(paths, task.page_index, image_sha256)
        if adopted is not None:
            return StageOutcome(
                status=StageOutcomeStatus.COMPLETE, output_artifact=adopted
            )
        page = self.ocr_backend().recognize(
            image_path,
            task.page_index,
            document_id=self._spec.document_id,
        )
        self._require_ocr_identity(page, task.page_index, image_sha256)
        write_ocr_page(paths.ocr_json, page)
        return StageOutcome(
            status=StageOutcomeStatus.COMPLETE,
            output_artifact=self._relative(paths.ocr_json),
        )

    def _source_image(self, task: StageTask) -> tuple[Path, str]:
        """Return the page image this stage must read, with its exact digest."""

        if task.input_artifact is not None:
            image_path = self._root / task.input_artifact
            if not image_path.is_file():
                raise BookWorkflowError(f"rendered page image is missing: {image_path}")
            return image_path, task.input_identity
        image_path = self._paths(task.page_index).source_image()
        if image_path is None:
            raise BookWorkflowError(
                f"page {task.page_index + 1} has no canonical rendered image"
            )
        return image_path, sha256_file(image_path)

    def _adopt_ocr_page(
        self, paths: BookPagePaths, page_index: int, image_sha256: str
    ) -> str | None:
        """Adopt canonical OCR that provably belongs to this exact page image."""

        if not paths.ocr_json.is_file():
            return None
        try:
            page = read_ocr_page(paths.ocr_json)
            self._require_ocr_identity(page, page_index, image_sha256)
        except (ValueError, BookWorkflowError):
            return None
        return self._relative(paths.ocr_json)

    def _require_ocr_identity(
        self, page: OCRPage, page_index: int, image_sha256: str
    ) -> None:
        if page.document_id != self._spec.document_id:
            raise BookWorkflowError("OCR page belongs to another document")
        if page.page_index != page_index:
            raise BookWorkflowError("OCR page records another page index")
        if page.source_image_sha256 != image_sha256:
            raise BookWorkflowError("OCR page was produced from another source image")

    def _translation_context(
        self, targets: Sequence[int]
    ) -> Mapping[int, tuple[Path, ...]]:
        """Return exact per-consumer prerequisite artifacts for translation."""

        return {
            page_index: tuple(
                self._paths(dependency.prerequisite_page_index).ocr_json
                for dependency in self._spec.dependencies_for(
                    page_index, BookStage.TRANSLATE
                )
            )
            for page_index in targets
        }

    def _expected_dependencies(
        self, page_index: int, stage: BookStage
    ) -> tuple[ConsumedArtifactDependency, ...]:
        requirements = self._spec.dependencies_for(page_index, stage)
        paths: list[tuple[int, BookStage, Path]] = []
        for requirement in requirements:
            if requirement.required_stage is not BookStage.OCR:
                raise BookWorkflowError(
                    "the workflow has no artifact resolver for dependency stage "
                    f"{requirement.required_stage.value}"
                )
            paths.append(
                (
                    requirement.prerequisite_page_index,
                    requirement.required_stage,
                    self._paths(requirement.prerequisite_page_index).ocr_json,
                )
            )
        if (
            stage is BookStage.REVISE
            and not requirements
            and not self._spec.prerequisite_pages
        ):
            paths = []
            for path in self._review_context(self._review_targets()):
                context_page = read_ocr_page(path).page_index
                if abs(context_page - page_index) == 1:
                    paths.append((context_page, BookStage.OCR, path))
        dependencies: list[ConsumedArtifactDependency] = []
        for prerequisite_page, required_stage, path in paths:
            if not path.is_file():
                raise BookWorkflowError(
                    f"dependency artifact is missing for page {prerequisite_page + 1}"
                )
            dependencies.append(
                ConsumedArtifactDependency(
                    prerequisite_page_index=prerequisite_page,
                    required_stage=required_stage,
                    artifact_path=self._relative(path),
                    artifact_sha256=sha256_file(path),
                )
            )
        return tuple(dependencies)

    # -- translate ---------------------------------------------------------- #

    def _translate(self, task: StageTask) -> StageOutcome:
        with self._translation_lock:
            cached = self._translation
            if cached is None or (
                cached.outcome.retryable
                and cached.attempt < task.attempt <= self._config.max_attempts
            ):
                # The stop signal is observed inside the batch lock, so a page
                # waiting for the shared batch never starts a new one either.
                self._raise_if_cancelled("the whole-book translation batch")
                cached = _BatchEpochOutcome(
                    attempt=task.attempt,
                    outcome=self._run_translation_batch(),
                )
                self._translation = cached
        return cached.outcome.outcome_for(task.page_index, BookStage.TRANSLATE)

    def _translation_targets(self) -> list[int]:
        """Return deliverable pages whose OCR is on disk, in source order."""

        targets: list[int] = []
        for page_index in self._spec.deliverable_pages:
            if self._paths(page_index).ocr_json.is_file():
                targets.append(page_index)
        return targets

    def _require_translation_prerequisites(self) -> None:
        """Require every declared context artifact before provider dispatch."""

        missing = [
            page
            for page in self._spec.prerequisite_pages
            if not self._paths(page).ocr_json.is_file()
        ]
        if missing:
            raise BookWorkflowError(
                "context prerequisite pages "
                + ", ".join(str(page + 1) for page in missing)
                + " must have canonical OCR before deliverable translation"
            )
        if not self._spec.prerequisite_pages and self._spec.execute_pages is not None:
            legacy_missing = [
                page
                for page in self._spec.reference_pages
                if page not in set(self._spec.deliverable_pages)
                and not self._paths(page).translation_json.is_file()
            ]
            if legacy_missing:
                raise BookWorkflowError(
                    "reference pages "
                    + ", ".join(str(page + 1) for page in legacy_missing)
                    + " must be translated before any other page"
                )

    def _run_translation_batch(self) -> _BatchOutcome:
        targets = self._translation_targets()
        if not targets:
            return _BatchOutcome(
                pages={},
                detail="no deliverable page has a canonical OCR artifact to translate",
                retryable=False,
            )
        self._require_translation_prerequisites()
        output_dir = book_translation_dir(self._root)
        ocr_paths = [self._paths(page).ocr_json for page in targets]
        try:
            manifest = self._translate_packet(
                ocr_paths,
                output_dir=output_dir,
                glossary=self._bound_glossary,
                model=self._config.translation_model,
                prompt_version=self._config.translation_prompt_version,
                zdr=self._config.zdr,
                max_output_tokens=(
                    self._config.effective_translation_max_output_tokens
                ),
                reasoning=self._config.translation_reasoning,
                request_context_limit_tokens=(
                    self._config.translation_request_context_limit_tokens
                ),
                max_api_concurrency=self._config.max_api_concurrency,
                max_regions_per_request=self._config.max_regions_per_request,
                allow_unpriced_model=self._config.allow_unpriced_model,
                price_policy=self._config.translation_price_policy,
                fallback_model=self._config.fallback_model,
                fallback_price_policy=self._config.fallback_price_policy,
                cancellation=self._cancellation,
                context_ocr_paths_by_page=self._translation_context(targets),
                dependency_root=self._root,
            )
        except FullBookCancelled as stop:
            # The inner dispatcher stopped between requests. Every settled page
            # artifact and chunk cache entry it already wrote stays on disk, so
            # this batch is retried from that persisted evidence on resume, and
            # the paid responses it already produced are recorded now.
            self._write_batch_manifest(
                stage=BookStage.TRANSLATE,
                requested=targets,
                pages=[record for record, _ in self._recover_translations(targets)],
                failure=stop,
            )
            raise
        except Exception as error:  # noqa: BLE001 - persist evidence, then report
            recovered = self._recover_translations(targets)
            self._write_batch_manifest(
                stage=BookStage.TRANSLATE,
                requested=targets,
                pages=[record for record, _ in recovered],
                failure=error,
            )
            return _BatchOutcome(
                pages={record.page_index: result for record, result in recovered},
                detail=_detail(error),
                retryable=_retryable_error(error),
            )
        settled = self._translation_pages(manifest, output_dir)
        self._write_batch_manifest(
            stage=BookStage.TRANSLATE,
            requested=targets,
            pages=[record for record, _ in settled],
            cache_hits=manifest.cache_hits,
            estimated_cost=manifest.estimated_cost,
            actual_cost=manifest.actual_cost,
        )
        return _BatchOutcome(
            pages={record.page_index: result for record, result in settled},
            detail=None,
            retryable=False,
        )

    def _translation_pages(
        self, manifest: TranslationPacketManifest, output_dir: Path
    ) -> list[tuple[BookBatchPage, _PageResult]]:
        settled: list[tuple[BookBatchPage, _PageResult]] = []
        for page in manifest.pages:
            expected_dependencies = self._expected_dependencies(
                page.page_index, BookStage.TRANSLATE
            )
            if page.consumed_dependencies != expected_dependencies:
                raise BookWorkflowError(
                    "translation manifest dependency evidence does not match the "
                    f"planned context for page {page.page_index + 1}"
                )
            path = output_dir / page.translation_path
            artifact = self._relative(path)
            settled.append(
                (
                    BookBatchPage(
                        page_index=page.page_index,
                        artifact=artifact,
                        artifact_sha256=page.translation_sha256,
                        request_sha256=page.request_sha256,
                        cache_hit=page.cache_hit,
                        estimated_cost=page.estimated_cost,
                        actual_cost=page.actual_cost,
                        needs_review=page.needs_review,
                    ),
                    # A draft region marked for review is exactly the work the
                    # revise stage exists to resolve, so it never blocks here.
                    _PageResult(artifact=artifact, needs_review=0),
                )
            )
        return settled

    def _recover_translations(
        self, targets: Sequence[int]
    ) -> list[tuple[BookBatchPage, _PageResult]]:
        """Keep every sibling translation a failed batch already paid for."""

        recovered: list[tuple[BookBatchPage, _PageResult]] = []
        for page_index in targets:
            paths = self._paths(page_index)
            artifact = self._valid_translation(paths, page_index)
            if artifact is None:
                continue
            relative = self._relative(paths.translation_json)
            recovered.append(
                (
                    BookBatchPage(
                        page_index=page_index,
                        artifact=relative,
                        artifact_sha256=sha256_file(paths.translation_json),
                        request_sha256=artifact.request_sha256,
                        needs_review=sum(
                            result.needs_review for result in artifact.result.results
                        ),
                        recovered=True,
                    ),
                    _PageResult(artifact=relative, needs_review=0),
                )
            )
        return recovered

    def _valid_translation(
        self, paths: BookPagePaths, page_index: int
    ) -> TranslationArtifact | None:
        """Return a translation that provably belongs to this page and config."""

        if not paths.translation_json.is_file():
            return None
        try:
            artifact = TranslationArtifact.model_validate_json(
                paths.translation_json.read_text(encoding="utf-8")
            )
        except ValueError:
            return None
        if artifact.document_id != self._spec.document_id:
            return None
        if artifact.page_index != page_index:
            return None
        if (
            artifact.model != self._config.translation_model
            or artifact.prompt_version != self._config.translation_prompt_version
            or artifact.zdr != self._config.zdr
        ):
            return None
        if not paths.ocr_json.is_file():
            return None
        try:
            page = read_ocr_page(paths.ocr_json)
        except ValueError:
            return None
        if page.source_image_sha256 != artifact.source_image_sha256:
            return None
        split_region_limit = (
            self._config.max_regions_per_request
            if sum(region.text.strip() != "" for region in page.regions)
            > self._config.max_regions_per_request
            else None
        )
        if artifact.max_regions_per_request != split_region_limit:
            return None
        return artifact

    # -- revise -------------------------------------------------------------- #

    def _revise(self, task: StageTask) -> StageOutcome:
        with self._review_lock:
            cached = self._review
            if cached is None or (
                cached.outcome.retryable
                and cached.attempt < task.attempt <= self._config.max_attempts
            ):
                self._raise_if_cancelled("the whole-book semantic review batch")
                cached = _BatchEpochOutcome(
                    attempt=task.attempt,
                    outcome=self._run_review_batch(),
                )
                self._review = cached
        return cached.outcome.outcome_for(task.page_index, BookStage.REVISE)

    def _review_targets(self) -> list[int]:
        targets: list[int] = []
        for page_index in self._spec.deliverable_pages:
            paths = self._paths(page_index)
            if paths.ocr_json.is_file() and paths.translation_json.is_file():
                targets.append(page_index)
        return targets

    def _review_context(self, targets: Sequence[int]) -> list[Path]:
        """Return the halo OCR pages that keep review context stable.

        A reviewed page's identity depends on its immediate neighbours, so a
        partial run must still supply them. Context pages are never reviewed.
        """
        declared = {
            dependency.prerequisite_page_index
            for page_index in targets
            for dependency in self._spec.dependencies_for(page_index, BookStage.REVISE)
        }
        if self._spec.prerequisite_pages:
            return [
                self._paths(page).ocr_json
                for page in sorted(declared)
                if self._paths(page).ocr_json.is_file()
            ]

        selected = set(targets)
        context: list[int] = []
        for page_index in targets:
            for neighbour in (page_index - 1, page_index + 1):
                if neighbour < 0 or neighbour >= self._spec.page_count:
                    continue
                if neighbour in selected or neighbour in context:
                    continue
                if self._paths(neighbour).ocr_json.is_file():
                    context.append(neighbour)
        return [self._paths(page).ocr_json for page in sorted(context)]

    def _run_review_batch(self) -> _BatchOutcome:
        targets = self._review_targets()
        if not targets:
            return _BatchOutcome(
                pages={},
                detail="no selected page has a draft translation to review",
                retryable=False,
            )
        review_packet = self._review_packet or _default_review_packet()
        output_dir = book_review_dir(self._root)
        try:
            manifest = review_packet(
                [self._paths(page).ocr_json for page in targets],
                [self._paths(page).translation_json for page in targets],
                output_dir=output_dir,
                glossary=self._bound_glossary,
                model=self._config.review_model,
                context_ocr_paths=self._review_context(targets),
                prompt_version=self._config.review_prompt_version,
                zdr=self._config.zdr,
                max_output_tokens=self._config.effective_review_max_output_tokens,
                reasoning=self._config.review_reasoning,
                request_context_limit_tokens=(
                    self._config.review_request_context_limit_tokens
                ),
                max_api_concurrency=self._config.max_api_concurrency,
                max_regions_per_review_request=(
                    self._config.max_regions_per_review_request
                ),
                allow_unpriced_model=self._config.allow_unpriced_model,
                price_policy=self._config.review_price_policy,
                cancellation=self._cancellation,
                dependency_root=self._root,
            )
        except FullBookCancelled as stop:
            # Reviewed pages and cached chunks already persisted stay reusable,
            # and the review responses already paid for are recorded now.
            self._write_batch_manifest(
                stage=BookStage.REVISE,
                requested=targets,
                pages=[record for record, _ in self._recover_reviews(targets)],
                failure=stop,
            )
            raise
        except Exception as error:  # noqa: BLE001 - persist evidence, then report
            recovered = self._recover_reviews(targets)
            self._write_batch_manifest(
                stage=BookStage.REVISE,
                requested=targets,
                pages=[record for record, _ in recovered],
                failure=error,
            )
            return _BatchOutcome(
                pages={record.page_index: result for record, result in recovered},
                detail=_detail(error),
                retryable=_retryable_error(error),
            )
        settled = self._review_pages(manifest, output_dir)
        self._write_batch_manifest(
            stage=BookStage.REVISE,
            requested=targets,
            pages=[record for record, _ in settled],
            cache_hits=manifest.cache_hits,
            estimated_cost=manifest.estimated_cost,
            actual_cost=manifest.actual_cost,
        )
        return _BatchOutcome(
            pages={record.page_index: result for record, result in settled},
            detail=None,
            retryable=False,
        )

    def _review_pages(
        self, manifest: TranslationReviewPacketManifest, output_dir: Path
    ) -> list[tuple[BookBatchPage, _PageResult]]:
        settled: list[tuple[BookBatchPage, _PageResult]] = []
        for page in manifest.pages:
            expected_dependencies = self._expected_dependencies(
                page.page_index, BookStage.REVISE
            )
            if page.consumed_dependencies != expected_dependencies:
                raise BookWorkflowError(
                    "review manifest dependency evidence does not match the "
                    f"planned context for page {page.page_index + 1}"
                )
            reviewed = output_dir / page.reviewed_translation_path
            artifact = self._relative(reviewed)
            settled.append(
                (
                    BookBatchPage(
                        page_index=page.page_index,
                        artifact=artifact,
                        artifact_sha256=page.reviewed_translation_sha256,
                        request_sha256=page.review_request_sha256,
                        cache_hit=page.cache_hit,
                        estimated_cost=page.estimated_cost,
                        actual_cost=page.actual_cost,
                        needs_review=page.needs_review,
                    ),
                    _PageResult(
                        artifact=artifact,
                        needs_review=page.needs_review,
                    ),
                )
            )
            self._require_scorecard(output_dir / page.scorecard_path, page.page_index)
        return settled

    def _require_scorecard(self, scorecard_path: Path, page_index: int) -> None:
        if not scorecard_path.is_file():
            raise BookWorkflowError(
                f"review produced no scorecard for page {page_index + 1}"
            )

    def _recover_reviews(
        self, targets: Sequence[int]
    ) -> list[tuple[BookBatchPage, _PageResult]]:
        """Keep every reviewed page a failed review batch already produced."""

        recovered: list[tuple[BookBatchPage, _PageResult]] = []
        for page_index in targets:
            paths = self._paths(page_index)
            if not paths.reviewed_translation_json.is_file():
                continue
            if not paths.scorecard_json.is_file():
                continue
            artifact = self._valid_reviewed_translation(paths, page_index)
            if artifact is None:
                continue
            relative = self._relative(paths.reviewed_translation_json)
            unresolved = sum(result.needs_review for result in artifact.result.results)
            recovered.append(
                (
                    BookBatchPage(
                        page_index=page_index,
                        artifact=relative,
                        artifact_sha256=sha256_file(paths.reviewed_translation_json),
                        request_sha256=artifact.request_sha256,
                        needs_review=unresolved,
                        recovered=True,
                    ),
                    _PageResult(artifact=relative, needs_review=unresolved),
                )
            )
        return recovered

    def _valid_reviewed_translation(
        self, paths: BookPagePaths, page_index: int
    ) -> TranslationArtifact | None:
        try:
            artifact = TranslationArtifact.model_validate_json(
                paths.reviewed_translation_json.read_text(encoding="utf-8")
            )
        except ValueError:
            return None
        if artifact.document_id != self._spec.document_id:
            return None
        if artifact.page_index != page_index:
            return None
        return artifact

    # -- opt-in crop-vision correction --------------------------------------- #

    def _vision_correct(self, task: StageTask) -> StageOutcome:
        """Correct one page's review-blocked ambiguity from bounded crop vision.

        The corrective re-review is a page-local model call. When its response
        exhausts this stage's bounded attempts against strict validation, the
        page becomes a persisted review blocker that retains the reviewed
        artifacts it started from and names the exact rejection, rather than a
        failure that discards a whole book run's other settled pages.
        """

        config = self._config.vision_corrective
        if config is None:
            raise BookWorkflowError(
                "vision_correct stage has no opt-in corrective configuration"
            )
        paths = self._paths(task.page_index)
        source_image = paths.source_image()
        if source_image is None:
            raise BookWorkflowError(
                f"page {task.page_index + 1} has no canonical rendered image"
            )
        required = {
            "OCR": paths.ocr_json,
            "reviewed translation": paths.reviewed_translation_json,
            "scorecard": paths.scorecard_json,
        }
        missing = [label for label, path in required.items() if not path.is_file()]
        if missing:
            raise BookWorkflowError(
                f"page {task.page_index + 1} lacks corrective input: "
                + ", ".join(missing)
            )
        self._raise_if_cancelled(
            f"page {task.page_index + 1} bounded corrective crop vision"
        )
        report = self._correct_vision(
            paths.ocr_json,
            source_image,
            paths.reviewed_translation_json,
            paths.scorecard_json,
            paths.vision_corrective_dir,
            config=config,
        )
        unresolved = reviewed_unresolved_region_ids(
            paths.reviewed_translation_json,
            paths.scorecard_json,
            document_id=self._spec.document_id,
            page_index=task.page_index,
        )
        if not report.requested_region_ids and not unresolved:
            artifact = self._write_vision_stage_evidence(
                paths,
                task.page_index,
                semantic_review=paths.review_json,
                revision=paths.revision_json,
                reviewed_translation=paths.reviewed_translation_json,
                scorecard=paths.scorecard_json,
                needs_review=0,
            )
            return StageOutcome(
                status=StageOutcomeStatus.COMPLETE,
                output_artifact=artifact,
            )
        vision_evidence_paths = (
            {task.page_index: paths.vision_corrective_report_json}
            if report.requested_region_ids
            else {}
        )
        # The semantic review that blocked this page stays authoritative until a
        # validated re-review supersedes it, so a rejected corrective response
        # never discards reviewed source text.
        settled = _CorrectiveReview(
            semantic_review=paths.review_json,
            revision=paths.revision_json,
            reviewed_translation=paths.reviewed_translation_json,
            scorecard=paths.scorecard_json,
            needs_review=len(unresolved),
        )
        rejected: str | None = None
        translation_input = paths.reviewed_translation_json
        for attempt in range(2):
            output_dir = (
                paths.vision_semantic_dir
                if attempt == 0
                else paths.vision_semantic_dir / f"verification-{attempt}"
            )
            self._raise_if_cancelled(
                f"page {task.page_index + 1} corrective semantic re-review "
                f"attempt {attempt + 1}"
            )
            try:
                reviewed = self._review_with_vision(
                    [paths.ocr_json],
                    [translation_input],
                    output_dir=output_dir,
                    glossary=self._bound_glossary,
                    model=self._config.review_model,
                    context_ocr_paths=self._review_context([task.page_index]),
                    prompt_version=self._config.review_prompt_version,
                    zdr=self._config.zdr,
                    max_output_tokens=self._config.effective_review_max_output_tokens,
                    reasoning=self._config.review_reasoning,
                    request_context_limit_tokens=(
                        self._config.review_request_context_limit_tokens
                    ),
                    max_api_concurrency=self._config.max_api_concurrency,
                    max_regions_per_review_request=(
                        self._config.max_regions_per_review_request
                    ),
                    allow_unpriced_model=self._config.allow_unpriced_model,
                    price_policy=self._config.review_price_policy,
                    vision_evidence_paths=vision_evidence_paths,
                    cancellation=self._cancellation,
                    dependency_root=self._root,
                )
            except TranslationSchemaError as error:
                if not error.model_response or task.attempt < task.spec.max_attempts:
                    # A bounded attempt remains, or the rejection is an invariant
                    # over already-persisted evidence rather than one provider
                    # response. Neither is this page's editorial blocker.
                    raise
                rejected = _detail(error)
                break
            page = next(
                (item for item in reviewed.pages if item.page_index == task.page_index),
                None,
            )
            if page is None:
                raise BookWorkflowError(
                    "corrective semantic review produced no page artifact"
                )
            settled = _CorrectiveReview(
                semantic_review=output_dir / page.review_path,
                revision=output_dir / page.revision_path,
                reviewed_translation=output_dir / page.reviewed_translation_path,
                scorecard=output_dir / page.scorecard_path,
                needs_review=page.needs_review,
            )
            if page.needs_review == 0:
                break
            translation_input = settled.reviewed_translation
        artifact = self._write_vision_stage_evidence(
            paths,
            task.page_index,
            semantic_review=settled.semantic_review,
            revision=settled.revision,
            reviewed_translation=settled.reviewed_translation,
            scorecard=settled.scorecard,
            needs_review=settled.needs_review,
        )
        if rejected is not None:
            return StageOutcome(
                status=StageOutcomeStatus.NEEDS_REVIEW,
                output_artifact=artifact,
                detail=(
                    "corrective semantic re-review exhausted "
                    f"{task.attempt} bounded attempt(s) without a valid model "
                    f"response; {settled.needs_review} region(s) remain "
                    "unresolved in the retained semantic review: "
                    f"{rejected}"
                ),
            )
        if settled.needs_review:
            return StageOutcome(
                status=StageOutcomeStatus.NEEDS_REVIEW,
                output_artifact=artifact,
                detail=(
                    f"{settled.needs_review} region(s) remain unresolved after "
                    + (
                        "vision-informed semantic review"
                        if report.requested_region_ids
                        else "automated corrective semantic review"
                    )
                ),
            )
        return StageOutcome(
            status=StageOutcomeStatus.COMPLETE,
            output_artifact=artifact,
        )

    def _write_vision_stage_evidence(
        self,
        paths: BookPagePaths,
        page_index: int,
        *,
        semantic_review: Path,
        revision: Path,
        reviewed_translation: Path,
        scorecard: Path,
        needs_review: int,
    ) -> str:
        stage_evidence = BookVisionCorrectiveStageArtifact(
            document_id=self._spec.document_id,
            page_index=page_index,
            vision_report=self._relative(paths.vision_corrective_report_json),
            vision_report_sha256=sha256_file(paths.vision_corrective_report_json),
            semantic_review=self._relative(semantic_review),
            semantic_review_sha256=sha256_file(semantic_review),
            revision=self._relative(revision),
            revision_sha256=sha256_file(revision),
            reviewed_translation=self._relative(reviewed_translation),
            reviewed_translation_sha256=sha256_file(reviewed_translation),
            scorecard=self._relative(scorecard),
            scorecard_sha256=sha256_file(scorecard),
            needs_review=needs_review,
        )
        atomic_write_json(paths.vision_corrective_stage_json, stage_evidence)
        return self._relative(paths.vision_corrective_stage_json)

    def _vision_stage_proof_inputs(
        self, paths: BookPagePaths, page_index: int
    ) -> tuple[Path, Path, Path]:
        try:
            stage = BookVisionCorrectiveStageArtifact.model_validate_json(
                paths.vision_corrective_stage_json.read_text(encoding="utf-8")
            )
        except (OSError, UnicodeDecodeError, ValueError) as error:
            raise BookWorkflowError(
                f"page {page_index + 1} has no valid vision corrective stage evidence"
            ) from error
        if (
            stage.document_id != self._spec.document_id
            or stage.page_index != page_index
        ):
            raise BookWorkflowError(
                f"page {page_index + 1} vision corrective evidence belongs to "
                "another source page"
            )

        root = self._root.resolve()
        verified: dict[str, Path] = {}
        for name, relative, expected_sha in (
            (
                "vision report",
                stage.vision_report,
                stage.vision_report_sha256,
            ),
            (
                "semantic review",
                stage.semantic_review,
                stage.semantic_review_sha256,
            ),
            ("revision", stage.revision, stage.revision_sha256),
            (
                "reviewed translation",
                stage.reviewed_translation,
                stage.reviewed_translation_sha256,
            ),
            ("scorecard", stage.scorecard, stage.scorecard_sha256),
        ):
            candidate = self._root / relative
            resolved = candidate.resolve()
            if (
                not resolved.is_relative_to(root)
                or not resolved.is_file()
                or sha256_file(resolved) != expected_sha
            ):
                raise BookWorkflowError(
                    f"page {page_index + 1} vision corrective {name} is missing "
                    "or changed"
                )
            verified[name] = candidate
        return (
            verified["reviewed translation"],
            verified["revision"],
            verified["scorecard"],
        )

    # -- proof ---------------------------------------------------------------- #

    def _proof(self, task: StageTask) -> StageOutcome:
        paths = self._paths(task.page_index)
        source_image = paths.source_image()
        if source_image is None:
            raise BookWorkflowError(
                f"page {task.page_index + 1} has no canonical rendered image"
            )
        corrected = BookStage.VISION_CORRECT in task.spec.stages
        if corrected:
            translation_json, revision_json, scorecard_json = (
                self._vision_stage_proof_inputs(paths, task.page_index)
            )
        else:
            translation_json = paths.reviewed_translation_json
            revision_json = paths.revision_json
            scorecard_json = paths.scorecard_json
        required = {
            "OCR": paths.ocr_json,
            "reviewed translation": translation_json,
            "revision": revision_json,
            "scorecard": scorecard_json,
        }
        missing = [name for name, path in required.items() if not path.is_file()]
        if missing:
            raise BookWorkflowError(
                f"page {task.page_index + 1} is missing its "
                + ", ".join(sorted(missing))
                + " artifact"
            )
        page_input = PacketPageInput(
            page_index=task.page_index,
            source_image=Path(self._relative(source_image)),
            ocr_json=Path(self._relative(paths.ocr_json)),
            translation_json=Path(self._relative(translation_json)),
            revision_json=Path(self._relative(revision_json)),
            scorecard_json=Path(self._relative(scorecard_json)),
        )
        render_proof = self._render_proof or _default_render_proof()
        proof = render_proof(
            self._source_pdf,
            page_input,
            self._root,
            decision=self._decision,
            typeset_config=self._typeset_config,
            cleanup_config=self._cleanup_config,
            audit_tolerances=self._audit_tolerances,
            ocr_backend=self.ocr_backend(),
            input_root=self._root,
        )
        effectively_passes = proof.status is AuditStatus.PASS
        if (
            not effectively_passes
            and self._decision is not None
            and proof.evidence.residue_evidence is not None
        ):
            page_waivers = tuple(
                waiver
                for waiver in self._decision.residue_waivers
                if waiver.page_index == task.page_index
            )
            waiver_check = residue_waiver_check(
                page_waivers,
                (proof.evidence.residue_evidence,),
                (task.page_index,),
                name="book_page_residue_waivers",
                label=f"page {task.page_index + 1}",
            )
            effective = effective_pages(
                (proof.evidence.result,),
                page_waivers,
                waivers_validated=waiver_check.status is AuditStatus.PASS,
            )
            effectively_passes = (
                effective.statuses.get(task.page_index) is AuditStatus.PASS
            )
        if effectively_passes:
            return StageOutcome(
                status=StageOutcomeStatus.COMPLETE,
                output_artifact=proof.evidence_json,
            )
        return StageOutcome(
            status=StageOutcomeStatus.NEEDS_REVIEW,
            output_artifact=proof.evidence_json,
            detail=proof.detail
            or f"page proof did not pass: {AuditStatus(proof.status).value}",
        )

    # -- batch evidence -------------------------------------------------------- #

    def _write_batch_manifest(
        self,
        *,
        stage: BookStage,
        requested: Sequence[int],
        pages: Sequence[BookBatchPage],
        cache_hits: int | None = None,
        estimated_cost: float | None = None,
        actual_cost: float | None = None,
        failure: BaseException | None = None,
    ) -> Path:
        """Persist one batch's aggregate cost, receipts, and disposition.

        Every write reconstructs the receipts the requested pages can prove, so
        a failed or cooperatively stopped batch persists the paid responses it
        already produced instead of leaving them invisible. A batch that could
        not report its own aggregate cost adopts the receipt-backed sums, which
        include any request an earlier attempt of the same batch paid for.
        """

        if stage is BookStage.TRANSLATE:
            directory = book_translation_dir(self._root)
            name = BOOK_TRANSLATION_MANIFEST_NAME
            model = self._config.translation_model
            prompt_version = self._config.translation_prompt_version
        else:
            directory = book_review_dir(self._root)
            name = BOOK_REVIEW_MANIFEST_NAME
            model = self._config.review_model
            prompt_version = self._config.review_prompt_version
        if failure is None:
            status: Literal["complete", "partial", "failed"] = "complete"
            failures: tuple[BookBatchFailure, ...] = ()
        else:
            status = "partial" if pages else "failed"
            failures = _batch_failures(failure)
        receipts = book_stage_receipts(
            self._root,
            stage=stage,
            document_id=self._spec.document_id,
            pages=requested,
        )
        totals = receipts.totals()
        manifest = BookBatchManifest(
            stage=stage,
            status=status,
            document_id=self._spec.document_id,
            config_sha256=self._spec.stage_configuration(stage).config_sha256,
            model=model,
            prompt_version=prompt_version,
            zdr=self._config.zdr,
            glossary_version=self._bound_glossary.glossary_version,
            glossary_identity=glossary_identity(self._bound_glossary),
            requested_pages=tuple(requested),
            pages=tuple(pages),
            cache_hits=(
                cache_hits
                if cache_hits is not None
                else sum(1 for page in pages if page.cache_hit)
            ),
            needs_review=sum(page.needs_review or 0 for page in pages),
            estimated_cost=(
                estimated_cost
                if estimated_cost is not None
                else _recorded_cost(
                    totals.estimated_cost,
                    totals.receipts - totals.unestimated_receipts,
                )
            ),
            actual_cost=(
                actual_cost
                if actual_cost is not None
                else _recorded_cost(
                    totals.measured_cost,
                    totals.receipts - totals.unpriced_receipts,
                )
            ),
            receipts=receipts.receipts,
            failures=failures,
        )
        path = directory / name
        atomic_write_json(path, manifest)
        return path


def _recorded_cost(total: float, counted: int) -> float | None:
    """Return a receipt-backed cost, or None when nothing recorded one."""

    return None if counted <= 0 else total


def _stop_failure(stop: FullBookCancelled) -> BookBatchFailure:
    """Describe why a stopped batch is incomplete without calling it a failure."""

    return BookBatchFailure(
        error_type=type(stop).__name__,
        detail=_detail(stop),
        # A cooperative stop is resumed, not repaired: the persisted chunk
        # evidence below is exactly what the next attempt reuses.
        retryable=True,
    )


def _batch_failures(error: BaseException) -> tuple[BookBatchFailure, ...]:
    if isinstance(error, FullBookCancelled):
        return (_stop_failure(error),)
    if isinstance(error, TranslationPacketError) and error.page_failures:
        return tuple(
            BookBatchFailure(
                page_index=page_index,
                error_type=type(page_error).__name__,
                detail=_detail(page_error),
                retryable=_retryable_error(page_error),
            )
            for page_index, page_error in error.page_failures
        )
    return (
        BookBatchFailure(
            error_type=type(error).__name__,
            detail=_detail(error),
            retryable=_retryable_error(error),
        ),
    )
