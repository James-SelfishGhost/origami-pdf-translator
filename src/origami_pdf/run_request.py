"""The authoritative persisted configuration for one whole-book run.

`full-book/run.request.json` is the only runnable configuration. Browser state,
CLI options, and in-memory job state are never authoritative: a run executes
exactly the request that was persisted before work started, and every identity a
stage or the finalizer hashes is derived from this artifact.

Three rules shape this module:

* **Strict and bounded.** Every setting is a strict Pydantic field with an
  explicit range. Unknown fields are rejected, so a stale browser cannot smuggle
  an unsupported control past validation.
* **Exact binding.** A request names one document digest, one page count, the
  pages the operator asked for, and the reference pages those pages require. A
  mismatch against the run on disk is refused before any stage is dispatched.
* **Identity preservation.** Default `ProofRunConfig` and `FinalizerConfig`
  values reproduce the identities the current library and CLI already produce,
  so adopting this artifact never invalidates an existing accepted run.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import Field, field_validator, model_validator

from .book_workflow import REFERENCE_PAGES, BookWorkflowConfig
from .full_book import MAX_BOOK_PAGES
from .manifest import NonEmptyString, Sha256, StrictModel, atomic_write_json
from .rendering.cleanup import CleanupConfig
from .rendering.typeset import TypesetConfig
from .translation.openrouter import (
    INPUT_TOKEN_ESTIMATOR_VERSION,
    MAX_MODEL_CONTEXT_TOKENS,
    PINNED_MODEL_PRICING,
    ModelPricePolicy,
    ModelReasoningCapability,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .rendering.book import BookDecisionFile

#: The run-relative location of the authoritative request artifact.
RUN_REQUEST_ARTIFACT_NAME = "full-book/run.request.json"

#: The canonical reviewed book decision and accepted glossary bindings.
DEFAULT_DECISION_RELATIVE_PATH = "full-book/book.decision.json"
DEFAULT_GLOSSARY_RELATIVE_PATH = "glossary/accepted.json"

#: A request is a small settings document; anything larger is not one.
MAX_RUN_REQUEST_BYTES = 1024 * 1024

#: The fixed acceptance floors a finalizer configuration can never weaken.
MINIMUM_READABILITY_FONT_SIZE_PT = 6.0
MINIMUM_TEXT_CONTRAST_RATIO = 4.5
MAXIMUM_PAGE_BOX_TOLERANCE_PT = 0.25


class RunRequestError(ValueError):
    """Raised when a request cannot be bound to the run it claims to configure."""


def _relative_artifact_path(value: str) -> str:
    """Confine one run-relative artifact reference to the run directory."""

    path = PurePosixPath(value)
    if path.is_absolute() or not value or ".." in path.parts or "." in path.parts:
        raise ValueError(
            f"run artifact references must be relative paths inside the run: {value!r}"
        )
    if value != value.strip() or path.as_posix() != value:
        raise ValueError(f"run artifact reference is not canonical: {value!r}")
    return value


RelativeArtifactPath = Annotated[NonEmptyString, Field(max_length=255)]
PageIndex = Annotated[int, Field(ge=0, lt=MAX_BOOK_PAGES)]


def _canonical_digest(payload: Mapping[str, object]) -> str:
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


# --------------------------------------------------------------------------- #
# Proof configuration
# --------------------------------------------------------------------------- #


class CleanupSettings(StrictModel):
    """The deterministic source-cleanup controls, bounded to reviewed ranges."""

    feather_margin_px: Annotated[int, Field(ge=0, le=32)] = 3
    sample_margin_px: Annotated[int, Field(ge=1, le=64)] = 12

    def config(self) -> CleanupConfig:
        """Return the library cleanup configuration these settings describe."""

        return CleanupConfig(
            feather_margin_px=self.feather_margin_px,
            sample_margin_px=self.sample_margin_px,
        )


class TypesetSettings(StrictModel):
    """Every supported typesetting control, bounded exactly as the engine is.

    The ranges mirror `TypesetConfig.__post_init__`, so an invalid combination is
    rejected by this schema instead of failing halfway through a page proof.
    """

    font_candidates: Annotated[tuple[NonEmptyString, ...], Field(max_length=16)] = ()
    use_discovered_fonts: bool = True
    minimum_font_size_pt: Annotated[
        float, Field(ge=MINIMUM_READABILITY_FONT_SIZE_PT, le=72.0, allow_inf_nan=False)
    ] = 6.0
    minimum_horizontal_scale_percent: Annotated[
        float, Field(ge=50.0, le=100.0, allow_inf_nan=False)
    ] = 75.0
    maximum_relocation_distance_pt: Annotated[
        float, Field(ge=0.0, le=288.0, allow_inf_nan=False)
    ] = 36.0
    maximum_font_size_pt: Annotated[
        float, Field(ge=6.0, le=288.0, allow_inf_nan=False)
    ] = 72.0
    font_size_step_pt: Annotated[float, Field(gt=0.0, le=4.0, allow_inf_nan=False)] = (
        0.25
    )
    leading_ratio: Annotated[float, Field(ge=0.8, le=3.0, allow_inf_nan=False)] = 1.2
    fit_retry_leading_ratio: Annotated[
        float, Field(ge=0.8, le=3.0, allow_inf_nan=False)
    ] = 0.8
    padding_pt: Annotated[float, Field(ge=0.0, le=36.0, allow_inf_nan=False)] = 1.5
    fit_retry_padding_pt: Annotated[
        float, Field(ge=0.0, le=36.0, allow_inf_nan=False)
    ] = 0.0
    image_aspect_tolerance: Annotated[
        float, Field(ge=0.0, le=0.25, allow_inf_nan=False)
    ] = 0.01
    maximum_horizontal_expansion_pt: Annotated[
        float, Field(ge=0.0, le=288.0, allow_inf_nan=False)
    ] = 72.0
    maximum_vertical_expansion_pt: Annotated[
        float, Field(ge=0.0, le=288.0, allow_inf_nan=False)
    ] = 36.0
    background_sample_margin_px: Annotated[int, Field(ge=1, le=64)] = 12
    minimum_background_sample_pixels: Annotated[int, Field(ge=1, le=4096)] = 16
    background_color_tolerance: Annotated[int, Field(ge=0, le=255)] = 12
    source_ink_minimum_delta: Annotated[int, Field(ge=1, le=255)] = 24
    source_ink_extreme_percentile: Annotated[
        float, Field(ge=50.0, le=100.0, allow_inf_nan=False)
    ] = 99.0
    maximum_foreground_fraction: Annotated[
        float, Field(ge=0.0, le=1.0, allow_inf_nan=False)
    ] = 0.0
    maximum_reviewed_background_outlier_fraction: Annotated[
        float, Field(ge=0.0, le=0.05, allow_inf_nan=False)
    ] = 0.015

    @model_validator(mode="after")
    def settings_build_a_valid_engine_config(self) -> TypesetSettings:
        # The engine owns the cross-field invariants; proving them here keeps a
        # rejected browser form from becoming a mid-proof failure.
        self.config()
        return self

    def config(self) -> TypesetConfig:
        """Return the library typesetting configuration these settings describe."""

        return TypesetConfig(
            font_candidates=tuple(Path(name) for name in self.font_candidates),
            use_discovered_fonts=self.use_discovered_fonts,
            minimum_font_size_pt=self.minimum_font_size_pt,
            minimum_horizontal_scale_percent=self.minimum_horizontal_scale_percent,
            maximum_relocation_distance_pt=self.maximum_relocation_distance_pt,
            maximum_font_size_pt=self.maximum_font_size_pt,
            font_size_step_pt=self.font_size_step_pt,
            leading_ratio=self.leading_ratio,
            fit_retry_leading_ratio=self.fit_retry_leading_ratio,
            padding_pt=self.padding_pt,
            fit_retry_padding_pt=self.fit_retry_padding_pt,
            image_aspect_tolerance=self.image_aspect_tolerance,
            maximum_horizontal_expansion_pt=self.maximum_horizontal_expansion_pt,
            maximum_vertical_expansion_pt=self.maximum_vertical_expansion_pt,
            background_sample_margin_px=self.background_sample_margin_px,
            minimum_background_sample_pixels=self.minimum_background_sample_pixels,
            background_color_tolerance=self.background_color_tolerance,
            source_ink_minimum_delta=self.source_ink_minimum_delta,
            source_ink_extreme_percentile=self.source_ink_extreme_percentile,
            maximum_foreground_fraction=self.maximum_foreground_fraction,
            maximum_reviewed_background_outlier_fraction=(
                self.maximum_reviewed_background_outlier_fraction
            ),
        )


class ProofRunConfig(StrictModel):
    """Everything that shapes one rendered, post-clean-verified page proof.

    The proof stage hashes this whole object through
    `proof_config_sha256`. A default instance reproduces the digest the current
    library produces for an unconfigured proof, so adopting a persisted request
    never invalidates an already-proved page.
    """

    schema_version: Literal[1] = 1
    typeset: TypesetSettings = TypesetSettings()
    cleanup: CleanupSettings = CleanupSettings()
    #: The proof's own post-clean pass always reads the rendered proof on CPU.
    #: Its adapter tier comes from the run's OCR configuration, which the proof
    #: stage payload already carries; only the backend identity lives here.
    post_clean_ocr_backend: Literal["yomitoku"] = "yomitoku"

    def typeset_config(self) -> TypesetConfig:
        """Return the typesetting configuration a proof render must receive."""

        return self.typeset.config()

    def cleanup_config(self) -> CleanupConfig:
        """Return the cleanup configuration a proof render must receive."""

        return self.cleanup.config()

    def proof_config_sha256(self, decision: BookDecisionFile | None = None) -> str:
        """Return the exact proof identity for this configuration and decision."""

        from .rendering.book import book_proof_config_sha256

        return book_proof_config_sha256(
            decision,
            typeset_config=self.typeset_config(),
            cleanup_config=self.cleanup_config(),
        )


# --------------------------------------------------------------------------- #
# Finalizer configuration
# --------------------------------------------------------------------------- #


class FinalizerConfig(StrictModel):
    """The only audit tolerances a run may choose, with their floors in schema.

    `page_box_tolerance_pt` may not exceed the fixed geometry floor,
    `minimum_font_size_pt` may not fall below the 6 pt readability floor, and
    `minimum_text_contrast_ratio` may not fall below 4.5:1. Japanese residue and
    the decoded-pixel visual-integrity comparison have no tolerance at all: the
    two literal fields below exist so a configuration states the floor it cannot
    weaken instead of silently omitting it.
    """

    schema_version: Literal[1] = 1
    page_box_tolerance_pt: Annotated[
        float, Field(ge=0.0, le=MAXIMUM_PAGE_BOX_TOLERANCE_PT, allow_inf_nan=False)
    ] = 0.01
    minimum_font_size_pt: Annotated[
        float, Field(ge=MINIMUM_READABILITY_FONT_SIZE_PT, le=72.0, allow_inf_nan=False)
    ] = MINIMUM_READABILITY_FONT_SIZE_PT
    minimum_text_contrast_ratio: Annotated[
        float, Field(ge=MINIMUM_TEXT_CONTRAST_RATIO, le=21.0, allow_inf_nan=False)
    ] = MINIMUM_TEXT_CONTRAST_RATIO
    require_zero_unwaived_japanese_residue: Literal[True] = True
    require_visual_integrity_outside_masks: Literal[True] = True

    def audit_tolerances(self) -> dict[str, float]:
        """Return the exact `audit_pdf` tolerance keywords this run selected."""

        return {
            "box_tolerance_pt": self.page_box_tolerance_pt,
            "minimum_font_size_pt": self.minimum_font_size_pt,
            "minimum_text_contrast_ratio": self.minimum_text_contrast_ratio,
        }

    def config_sha256(self) -> str:
        """Return the identity final audit and finalizer provenance must record."""

        return _canonical_digest(self.model_dump(mode="json"))


# --------------------------------------------------------------------------- #
# Model metadata snapshots
# --------------------------------------------------------------------------- #


class ModelPricingSnapshot(StrictModel):
    """One dated price snapshot for a model without project-pinned pricing."""

    input_usd_per_million_tokens: Annotated[
        float, Field(gt=0.0, le=1000.0, allow_inf_nan=False)
    ]
    output_usd_per_million_tokens: Annotated[
        float, Field(gt=0.0, le=1000.0, allow_inf_nan=False)
    ]
    source: NonEmptyString
    as_of: NonEmptyString

    def price_policy(self) -> ModelPricePolicy:
        """Return the routing/estimation ceiling this snapshot describes."""

        return ModelPricePolicy(
            input_usd_per_million_tokens=self.input_usd_per_million_tokens,
            output_usd_per_million_tokens=self.output_usd_per_million_tokens,
            source=self.source,
            as_of=self.as_of,
        )


class ModelSnapshot(StrictModel):
    """What the model picker observed about one model, without inventing support.

    Every availability field is tri-state: `True` observed available, `False`
    observed unavailable, `None` never verified. A `None` is never treated as a
    block; it is reported as an unverified capability warning instead.
    """

    model: NonEmptyString
    context_length_tokens: (
        Annotated[int, Field(ge=1, le=MAX_MODEL_CONTEXT_TOKENS)] | None
    ) = None
    # Provider output ceilings are observation provenance, not the dispatch cap;
    # they may legitimately exceed this application's MAX_OUTPUT_TOKENS setting.
    max_output_tokens: (
        Annotated[int, Field(ge=1, le=MAX_MODEL_CONTEXT_TOKENS)] | None
    ) = None
    pricing: ModelPricingSnapshot | None = None
    reasoning: ModelReasoningCapability | None = None
    route_available: bool | None = None
    zdr_route_available: bool | None = None
    capability_verified: bool = False
    observed_at: datetime | None = None
    source: NonEmptyString | None = None

    @field_validator("observed_at")
    @classmethod
    def observation_is_timezone_aware(cls, value: datetime | None) -> datetime | None:
        if value is not None and (value.tzinfo is None or value.utcoffset() is None):
            raise ValueError("model snapshot observed_at must be timezone-aware")
        return value

    @model_validator(mode="after")
    def unverified_capability_claims_nothing(self) -> ModelSnapshot:
        if self.model != self.model.strip():
            raise ValueError("model id must not have surrounding whitespace")
        if self.capability_verified and self.source is None:
            raise ValueError("a verified capability snapshot must name its source")
        return self

    def unavailable_for(self, *, zdr: bool) -> bool:
        """Report an observed route block for exactly the selected privacy mode."""

        if self.route_available is False:
            return True
        return zdr and self.zdr_route_available is False


class PrivacySettings(StrictModel):
    """Simple per-run permission for bounded corrective-vision uploads."""

    allow_bounded_crop_uploads: bool = False

    @model_validator(mode="before")
    @classmethod
    def migrate_legacy_acknowledgement_fields(cls, value: object) -> object:
        if not isinstance(value, Mapping):
            return value
        migrated = dict(value)
        legacy_allow = migrated.pop("bounded_crop_upload_acknowledged", None)
        migrated.pop("non_zdr_route_acknowledged", None)
        migrated.pop("acknowledged_by", None)
        migrated.pop("acknowledged_at", None)
        if "allow_bounded_crop_uploads" not in migrated and legacy_allow is not None:
            migrated["allow_bounded_crop_uploads"] = legacy_allow
        return migrated


# --------------------------------------------------------------------------- #
# The request
# --------------------------------------------------------------------------- #

#: Every network-backed stage whose model a credential/route probe must cover.
NetworkStage = Literal[
    "translate", "revise", "fallback", "vision_correct", "vision_fallback"
]


class RunRequest(StrictModel):
    """One document, one page selection, and one complete run configuration."""

    schema_version: Literal[1] = 1
    document_id: Sha256
    source_sha256: Sha256
    page_count: Annotated[int, Field(ge=1, le=MAX_BOOK_PAGES)]
    #: Zero-based pages the operator asked for; `None` means the whole book.
    requested_pages: Annotated[tuple[PageIndex, ...], Field(min_length=1)] | None = None
    #: Zero-based reference pages a partial selection needs before it can run.
    prerequisite_pages: tuple[PageIndex, ...] = ()
    workflow: BookWorkflowConfig = BookWorkflowConfig()
    proof: ProofRunConfig = ProofRunConfig()
    finalizer: FinalizerConfig = FinalizerConfig()
    model_snapshots: Annotated[tuple[ModelSnapshot, ...], Field(max_length=32)] = ()
    privacy: PrivacySettings = PrivacySettings()
    include_informational_queue_items: bool = False
    decision_relative_path: RelativeArtifactPath = DEFAULT_DECISION_RELATIVE_PATH
    glossary_relative_path: RelativeArtifactPath = DEFAULT_GLOSSARY_RELATIVE_PATH

    @field_validator("decision_relative_path", "glossary_relative_path")
    @classmethod
    def artifact_paths_stay_inside_the_run(cls, value: str) -> str:
        return _relative_artifact_path(value)

    @model_validator(mode="after")
    def request_binds_one_document_and_page_set(self) -> RunRequest:
        if self.document_id != self.source_sha256:
            raise ValueError(
                "a content-addressed run identifies its document by its source digest"
            )
        if self.requested_pages is not None:
            requested = list(self.requested_pages)
            if requested != sorted(set(requested)):
                raise ValueError("requested_pages must be unique and ascending")
            if requested[-1] >= self.page_count:
                raise ValueError("requested_pages must fall inside the document")
        prerequisites = list(self.prerequisite_pages)
        if prerequisites != sorted(set(prerequisites)):
            raise ValueError("prerequisite_pages must be unique and ascending")
        if prerequisites and prerequisites[-1] >= self.page_count:
            raise ValueError("prerequisite_pages must fall inside the document")
        expected = derived_prerequisite_pages(
            requested_pages=self.requested_pages,
            reference_pages=self.workflow.reference_pages,
            page_count=self.page_count,
        )
        if tuple(prerequisites) != expected:
            raise ValueError(
                "prerequisite_pages must be exactly the configured reference pages "
                f"a selection still needs: expected {list(expected)}"
            )
        outside = [
            page for page in self.workflow.reference_pages if page >= self.page_count
        ]
        if outside:
            raise ValueError(f"reference pages outside the document: {outside}")
        if self.proof.post_clean_ocr_backend != self.workflow.ocr_backend:
            raise ValueError(
                "the proof post-clean OCR backend must be the run's OCR backend"
            )
        if (
            self.workflow.vision_corrective is not None
            and not self.privacy.allow_bounded_crop_uploads
        ):
            raise ValueError(
                "bounded crop-vision correction requires the cropped API upload toggle"
            )
        models = [snapshot.model for snapshot in self.model_snapshots]
        if len(models) != len(set(models)):
            raise ValueError("model snapshots must be unique per model id")
        return self

    # -- page selection ---------------------------------------------------- #

    @property
    def is_whole_book(self) -> bool:
        """Report whether this request covers every source page."""

        return self.requested_pages is None

    @property
    def execute_pages(self) -> tuple[int, ...] | None:
        """Return the exact pages to schedule, or `None` for the whole book."""

        if self.requested_pages is None:
            return None
        return tuple(sorted({*self.requested_pages, *self.prerequisite_pages}))

    def labels_page(self, page_index: int) -> Literal["requested", "prerequisite"]:
        """Report how one scheduled page must be reported to a reviewer."""

        if self.requested_pages is None or page_index in self.requested_pages:
            return "requested"
        if page_index in self.prerequisite_pages:
            return "prerequisite"
        raise RunRequestError(f"page {page_index + 1} is not part of this request")

    # -- model bindings ---------------------------------------------------- #

    def stage_models(self) -> dict[NetworkStage, str]:
        """Return the selected model for every configured network-backed stage."""

        models: dict[NetworkStage, str] = {
            "translate": self.workflow.translation_model,
            "revise": self.workflow.review_model,
        }
        if self.workflow.fallback_model is not None:
            models["fallback"] = self.workflow.fallback_model
        if self.workflow.vision_corrective is not None:
            models["vision_correct"] = self.workflow.vision_corrective.candidate.model
            fallback = self.workflow.vision_corrective.fallback_candidate
            if fallback is not None:
                models["vision_fallback"] = fallback.model
        return models

    def snapshot_for(self, model: str) -> ModelSnapshot | None:
        """Return the recorded metadata snapshot for one model id, if any."""

        for snapshot in self.model_snapshots:
            if snapshot.model == model:
                return snapshot
        return None

    def unavailable_routes(self) -> tuple[tuple[NetworkStage, str], ...]:
        """Return every stage whose model route is observed unavailable.

        An unverified model is never reported here: absent metadata is a warning,
        not evidence that a route cannot serve the request.
        """

        blocked: list[tuple[NetworkStage, str]] = []
        for stage, model in self.stage_models().items():
            if stage in {"vision_correct", "vision_fallback"}:
                continue
            snapshot = self.snapshot_for(model)
            if snapshot is not None and snapshot.unavailable_for(zdr=self.workflow.zdr):
                blocked.append((stage, model))
        vision = self.workflow.vision_corrective
        if vision is not None:
            vision_models = [vision.candidate.model]
            if vision.fallback_candidate is not None:
                vision_models.append(vision.fallback_candidate.model)
            snapshots = [self.snapshot_for(model) for model in vision_models]
            if all(snapshot is not None for snapshot in snapshots) and all(
                snapshot.unavailable_for(zdr=vision.zdr)
                for snapshot in snapshots
                if snapshot is not None
            ):
                blocked.append(("vision_correct", " or ".join(vision_models)))
        return tuple(blocked)

    def unverified_models(self) -> tuple[str, ...]:
        """Return every selected model without verified capability metadata."""

        return tuple(
            sorted(
                {
                    model
                    for model in self.stage_models().values()
                    if (snapshot := self.snapshot_for(model)) is None
                    or not snapshot.capability_verified
                }
            )
        )

    # -- identity and binding ---------------------------------------------- #

    def request_sha256(self) -> str:
        """Return the identity of the complete runnable configuration.

        Observed model metadata is provenance, not configuration, so it is
        excluded: recording a fresh pricing snapshot must not invalidate work.
        """

        return _canonical_digest(
            self.model_dump(mode="json", exclude={"model_snapshots"})
        )

    def validate_against_source(
        self, *, document_id: str, source_sha256: str, page_count: int
    ) -> None:
        """Refuse a request that does not describe exactly this run's source."""

        if self.document_id != document_id or self.source_sha256 != source_sha256:
            raise RunRequestError(
                "the run request belongs to another document: "
                f"{self.document_id} != {document_id}"
            )
        if self.page_count != page_count:
            raise RunRequestError(
                "the run request records another page count: "
                f"{self.page_count} != {page_count}"
            )
        if self.requested_pages is not None and self.requested_pages[-1] >= page_count:
            raise RunRequestError("the run request selects pages outside the document")

    def with_expanded_prerequisites(self) -> RunRequest:
        """Return this request with its derived prerequisite pages made exact."""

        return expand_prerequisite_pages(self)


def derived_prerequisite_pages(
    *,
    requested_pages: tuple[int, ...] | None,
    reference_pages: tuple[int, ...],
    page_count: int,
) -> tuple[int, ...]:
    """Return the reference pages a selection still needs, in page order.

    A whole-book run has no separate prerequisites: every reference page is
    already requested work.
    """

    if requested_pages is None:
        return ()
    selected = set(requested_pages)
    return tuple(
        sorted(
            page
            for page in reference_pages
            if page < page_count and page not in selected
        )
    )


def expand_prerequisite_pages(request: RunRequest) -> RunRequest:
    """Return one request whose prerequisite pages match its selection exactly.

    A partial selection can never silently omit a configured reference page, so
    this is the only supported way to build a page subset request.
    """

    expected = derived_prerequisite_pages(
        requested_pages=request.requested_pages,
        reference_pages=request.workflow.reference_pages,
        page_count=request.page_count,
    )
    if expected == request.prerequisite_pages:
        return request
    return request.model_copy(update={"prerequisite_pages": expected})


def bind_run_request(
    request: RunRequest,
    *,
    document_id: str,
    source_sha256: str | None = None,
    page_count: int,
) -> RunRequest:
    """Bind one submitted request to exactly one run, or refuse it.

    Prerequisite pages are re-derived first, so a submitted partial selection
    cannot omit a configured reference page. Document identity is never
    rewritten: a request describing another document or page count is rejected.
    """

    bound = expand_prerequisite_pages(request)
    bound.validate_against_source(
        document_id=document_id,
        source_sha256=source_sha256 if source_sha256 is not None else document_id,
        page_count=page_count,
    )
    return bound


def materialize_pinned_price_policies(
    workflow: BookWorkflowConfig,
) -> BookWorkflowConfig:
    """Expose every implicit project price ceiling in the persisted request."""

    def effective(
        model: str | None,
        configured: ModelPricePolicy | None,
    ) -> ModelPricePolicy | None:
        if configured is not None or model is None:
            return configured
        return PINNED_MODEL_PRICING.get(model.strip().lower())

    updates = {
        "translation_price_policy": effective(
            workflow.translation_model,
            workflow.translation_price_policy,
        ),
        "review_price_policy": effective(
            workflow.review_model,
            workflow.review_price_policy,
        ),
        "fallback_price_policy": effective(
            workflow.fallback_model,
            workflow.fallback_price_policy,
        ),
    }
    if all(getattr(workflow, field) == value for field, value in updates.items()):
        return workflow
    return workflow.model_copy(update=updates)


def default_run_request(
    *,
    document_id: str,
    source_sha256: str | None = None,
    page_count: int,
    requested_pages: tuple[int, ...] | None = None,
    workflow: BookWorkflowConfig | None = None,
    proof: ProofRunConfig | None = None,
    finalizer: FinalizerConfig | None = None,
    model_snapshots: tuple[ModelSnapshot, ...] = (),
    privacy: PrivacySettings | None = None,
    include_informational_queue_items: bool = False,
    decision_relative_path: str = DEFAULT_DECISION_RELATIVE_PATH,
    glossary_relative_path: str = DEFAULT_GLOSSARY_RELATIVE_PATH,
) -> RunRequest:
    """Build the runnable default request for one freshly imported document.

    Every default reproduces the library and CLI defaults, so a browser never
    invents configuration: it edits an already-runnable request.
    """

    resolved_workflow = materialize_pinned_price_policies(
        workflow or BookWorkflowConfig()
    )
    references = tuple(
        page for page in resolved_workflow.reference_pages if page < page_count
    )
    if not references:
        raise RunRequestError(
            "a full-book run requires reviewed reference pages inside the document"
        )
    if references != tuple(resolved_workflow.reference_pages):
        resolved_workflow = resolved_workflow.model_copy(
            update={"reference_pages": references}
        )
    return RunRequest(
        document_id=document_id,
        source_sha256=source_sha256 if source_sha256 is not None else document_id,
        page_count=page_count,
        requested_pages=requested_pages,
        prerequisite_pages=derived_prerequisite_pages(
            requested_pages=requested_pages,
            reference_pages=resolved_workflow.reference_pages,
            page_count=page_count,
        ),
        workflow=resolved_workflow,
        proof=proof or ProofRunConfig(),
        finalizer=finalizer or FinalizerConfig(),
        model_snapshots=model_snapshots,
        privacy=privacy or PrivacySettings(),
        include_informational_queue_items=include_informational_queue_items,
        decision_relative_path=decision_relative_path,
        glossary_relative_path=glossary_relative_path,
    )


def run_request_path(run_dir: str | Path) -> Path:
    """Return the authoritative request location inside one run directory."""

    return Path(run_dir) / PurePosixPath(RUN_REQUEST_ARTIFACT_NAME)


def parse_run_request(payload: bytes | str) -> RunRequest:
    """Validate one untrusted JSON document as a strict run request.

    A submitted document may omit `prerequisite_pages` entirely: the reference
    pages its selection needs are derived here, so a browser cannot save a
    partial selection that silently omits one. A submitted value must already be
    exact, and the persisted artifact always names every prerequisite.
    """

    if isinstance(payload, str):
        payload = payload.encode("utf-8")
    if len(payload) > MAX_RUN_REQUEST_BYTES:
        raise RunRequestError(
            f"a run request may not exceed {MAX_RUN_REQUEST_BYTES} bytes"
        )
    try:
        document = json.loads(payload)
    except json.JSONDecodeError as error:
        raise RunRequestError(
            f"a run request must be one JSON object: {error}"
        ) from None
    if isinstance(document, dict) and "prerequisite_pages" not in document:
        document["prerequisite_pages"] = _submitted_prerequisite_pages(document)
        payload = json.dumps(document, ensure_ascii=False).encode("utf-8")
    return RunRequest.model_validate_json(payload)


def _submitted_prerequisite_pages(document: Mapping[str, object]) -> list[int]:
    """Derive prerequisite pages for a submitted document, or leave them empty.

    Malformed selections are left for strict validation to report exactly; this
    only fills in what a well-formed partial selection implies.
    """

    page_count = document.get("page_count")
    requested = document.get("requested_pages")
    if (
        not isinstance(page_count, int)
        or isinstance(page_count, bool)
        or not isinstance(requested, list)
        or not all(
            isinstance(page, int) and not isinstance(page, bool) for page in requested
        )
    ):
        return []
    workflow = document.get("workflow")
    references: object = REFERENCE_PAGES
    if isinstance(workflow, Mapping):
        references = workflow.get("reference_pages", REFERENCE_PAGES)
    elif workflow is not None:
        return []
    if not isinstance(references, (list, tuple)) or not all(
        isinstance(page, int) and not isinstance(page, bool) for page in references
    ):
        return []
    return list(
        derived_prerequisite_pages(
            requested_pages=tuple(requested),
            reference_pages=tuple(references),
            page_count=page_count,
        )
    )


def read_run_request(path: str | Path) -> RunRequest:
    """Read one bounded, strictly validated persisted run request."""

    artifact = Path(path)
    with artifact.open("rb") as stream:
        payload = stream.read(MAX_RUN_REQUEST_BYTES + 1)
    if len(payload) > MAX_RUN_REQUEST_BYTES:
        raise RunRequestError(
            f"run request exceeds the {MAX_RUN_REQUEST_BYTES}-byte input limit: {path}"
        )
    return RunRequest.model_validate_json(payload)


def write_run_request(path: str | Path, request: RunRequest) -> bool:
    """Atomically persist one run request, returning False when unchanged."""

    return atomic_write_json(Path(path), request)


def run_request_for_run(
    run_dir: str | Path,
    *,
    document_id: str,
    source_sha256: str | None = None,
    page_count: int,
) -> RunRequest:
    """Return the persisted request for one run, or the runnable default.

    A persisted request must describe exactly this run: a mismatch is a hard
    error, never a silent fall back to defaults that would run different work.
    """

    path = run_request_path(run_dir)
    if path.is_file():
        request = read_run_request(path)
        request.validate_against_source(
            document_id=document_id,
            source_sha256=(source_sha256 if source_sha256 is not None else document_id),
            page_count=page_count,
        )
        workflow = materialize_pinned_price_policies(request.workflow)
        if workflow is not request.workflow:
            request = request.model_copy(update={"workflow": workflow})
        return request
    return default_run_request(
        document_id=document_id,
        source_sha256=source_sha256,
        page_count=page_count,
    )


def input_token_estimator_version() -> str:
    """Return the versioned planning estimator every request records."""

    return INPUT_TOKEN_ESTIMATOR_VERSION
