"""Strict full-book stage ledger and bounded page-stage scheduler.

The ledger is the durable truth for one whole document: it always describes
every source page and every configured stage, so a resumed run can prove which
work is still reusable. Execution is stage-major: one configured stage settles
for every selected page before the next stage starts, so a contextual stage
never runs ahead of the document-wide evidence it reads. `RunProgress` stays the
operational aggregate written for the dashboard; a page remains `running` until
its final stage is accepted.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable, Generator, Mapping, Sequence
from concurrent.futures import ALL_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal, Protocol, cast

from pydantic import BeforeValidator, Field, field_validator, model_validator

from .manifest import NonEmptyString, Sha256, StrictModel, atomic_write_json
from .progress import (
    PROGRESS_ARTIFACT_NAME,
    Clock,
    PageProgressState,
    RunProgressState,
    aware_timestamp,
    create_progress,
    finalize_progress,
    normalize_relative_path,
    relative_artifact_path,
    update_page_progress,
    utc_now,
    write_progress,
)
from .run import sha256_file

LEDGER_ARTIFACT_NAME = "full_book.ledger.json"
REPORT_ARTIFACT_NAME = "full_book.report.json"

MAX_BOOK_PAGES = 10_000
MAX_STAGE_WORKERS = 32
MAX_STAGE_ATTEMPTS = 8
_MAX_LEDGER_BYTES = 64 * 1024 * 1024
_MAX_REPORT_BYTES = 16 * 1024 * 1024

RelativePath = Annotated[str, Field(min_length=1)]


class FullBookError(RuntimeError):
    """Raised when a full-book run cannot proceed against its persisted ledger."""


class FullBookCancelled(FullBookError):
    """Raised by one scheduler layer that observed a cooperative stop signal.

    Cancellation is never a page failure: the layer that raises this has not
    submitted the work it was about to submit, so the affected ledger entry
    returns to its exact pre-attempt state and remains resumable.
    """


class Cancellation(Protocol):
    """One cooperative stop signal shared by both scheduler layers.

    Implementations must be safe to poll from every worker thread and must
    never report a cancelled signal as uncancelled again.
    """

    def is_cancelled(self) -> bool: ...


class BookStage(StrEnum):
    """One page-scoped pipeline stage."""

    RENDER = "render"
    OCR = "ocr"
    TRANSLATE = "translate"
    REVISE = "revise"
    VISION_CORRECT = "vision_correct"
    PROOF = "proof"


@contextmanager
def provider_call_activity(
    cancellation: Cancellation | None,
    *,
    stage: BookStage,
    page_index: int,
    chunk_index: int,
    chunk_count: int,
    model: str,
    region_count: int,
) -> Generator[None]:
    """Expose one live provider call when the cancellation object supports it.

    The persisted ledger remains authoritative. This optional hook only gives an
    in-process coordinator enough detail to explain why cooperative cancellation
    is still waiting; command-line callers and test tokens need only implement
    :meth:`Cancellation.is_cancelled`.
    """

    reporter = getattr(cancellation, "provider_call", None)
    if not callable(reporter):
        yield
        return
    activity = cast(
        AbstractContextManager[None],
        reporter(
            stage=stage,
            page_index=page_index,
            chunk_index=chunk_index,
            chunk_count=chunk_count,
            model=model,
            region_count=region_count,
        ),
    )
    with activity:
        yield


_STAGE_ORDER: tuple[BookStage, ...] = (
    BookStage.RENDER,
    BookStage.OCR,
    BookStage.TRANSLATE,
    BookStage.REVISE,
    BookStage.VISION_CORRECT,
    BookStage.PROOF,
)
_STAGE_POSITION = {stage: position for position, stage in enumerate(_STAGE_ORDER)}

_WITHOUT_VISION_STAGES: tuple[BookStage, ...] = (
    BookStage.RENDER,
    BookStage.OCR,
    BookStage.TRANSLATE,
    BookStage.REVISE,
    BookStage.PROOF,
)
_WITH_VISION_STAGES = _STAGE_ORDER

# Before model-response schema failures were declared retryable, corrective
# review persisted them as final. These prefixes are limited to errors emitted
# while validating a provider response; cached-artifact and merge invariants
# deliberately use different messages and remain final.
_LEGACY_RETRYABLE_MODEL_FAILURE_PREFIXES = (
    "TranslationLengthError:",
    "TranslationSchemaError: OpenRouter ",
    "TranslationSchemaError: Invalid OpenRouter ",
    "TranslationSchemaError: Structured ",
    "TranslationSchemaError: review chunk contains duplicate region IDs:",
    "TranslationSchemaError: review chunk does not match its exact request:",
)
_LEGACY_EMPTY_VISION_DETAIL = (
    "semantic review is blocked, but no eligible OCR, meaning, or diagram ambiguity "
    "has bounded vision evidence"
)
_MODEL_CALL_STAGES = frozenset(
    {BookStage.TRANSLATE, BookStage.REVISE, BookStage.VISION_CORRECT}
)


class StageState(StrEnum):
    """One page-stage's persisted state."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETE = "complete"
    NEEDS_REVIEW = "needs_review"
    FAILED = "failed"


_OUTPUT_STATES = frozenset({StageState.COMPLETE, StageState.NEEDS_REVIEW})
_DETAIL_STATES = frozenset({StageState.NEEDS_REVIEW, StageState.FAILED})


class StageConfiguration(StrictModel):
    """The exact adapter and settings identity that shapes one stage's output."""

    stage: BookStage
    adapter_id: NonEmptyString
    config_sha256: Sha256


class PageRole(StrEnum):
    """Why one source page is scheduled."""

    DELIVERABLE = "deliverable"
    CONTEXT_PREREQUISITE = "context_prerequisite"


class PageDependencyRequirement(StrictModel):
    """One planned cross-page artifact consumption."""

    prerequisite_page_index: Annotated[int, Field(ge=0)]
    consumer_stage: BookStage
    required_stage: BookStage


class ConsumedArtifactDependency(StrictModel):
    """One exact prerequisite artifact consumed by a page-stage request."""

    prerequisite_page_index: Annotated[int, Field(ge=0)]
    required_stage: BookStage
    artifact_path: RelativePath
    artifact_sha256: Sha256

    @field_validator("artifact_path")
    @classmethod
    def artifact_is_relative(cls, value: str) -> str:
        return normalize_relative_path(value)


class PageRequirement(StrictModel):
    """The authoritative terminal stage and dependencies for one scheduled page."""

    page_index: Annotated[int, Field(ge=0)]
    role: PageRole
    terminal_stage: BookStage
    dependencies: Annotated[
        tuple[PageDependencyRequirement, ...], BeforeValidator(tuple)
    ] = ()

    @model_validator(mode="after")
    def dependency_order_is_canonical(self) -> PageRequirement:
        keys = [
            (
                _STAGE_POSITION[item.consumer_stage],
                item.prerequisite_page_index,
                _STAGE_POSITION[item.required_stage],
            )
            for item in self.dependencies
        ]
        if keys != sorted(set(keys)):
            raise ValueError(
                "page dependencies must be unique and in consumer-stage/page order"
            )
        if self.role is PageRole.CONTEXT_PREREQUISITE and self.dependencies:
            raise ValueError("context-prerequisite pages cannot consume prerequisites")
        return self


class FullBookRunSpec(StrictModel):
    """Versioned, page-authoritative description of one book or subset run."""

    schema_version: Literal[2] = 2
    document_id: Sha256
    source_sha256: Sha256
    page_count: Annotated[int, Field(ge=1, le=MAX_BOOK_PAGES)]
    stages: Annotated[
        tuple[BookStage, ...], BeforeValidator(tuple), Field(min_length=1)
    ]
    stage_configs: Annotated[
        tuple[StageConfiguration, ...], BeforeValidator(tuple), Field(min_length=1)
    ]
    page_requirements: Annotated[
        tuple[PageRequirement, ...], BeforeValidator(tuple), Field(min_length=1)
    ]
    reference_pages: Annotated[tuple[int, ...], BeforeValidator(tuple)] = ()
    max_workers: Annotated[int, Field(ge=1, le=MAX_STAGE_WORKERS)] = 1
    max_attempts: Annotated[int, Field(ge=1, le=MAX_STAGE_ATTEMPTS)] = 1

    @model_validator(mode="before")
    @classmethod
    def migrate_v1_spec(cls, value: object) -> object:
        """Read a v1 flat selection as an explicit v2 requirement map."""

        if not isinstance(value, Mapping):
            return value
        payload = dict(value)
        version = payload.get("schema_version")
        if version == 2 or "page_requirements" in payload:
            # Keep JSON-mode validation intact. Returning a rebuilt Python dict
            # here makes strict nested tuple fields reject their JSON arrays.
            return value
        if version not in {None, 1}:
            return payload
        stages = tuple(BookStage(stage) for stage in payload.get("stages", ()))
        page_count = payload.get("page_count")
        if not isinstance(page_count, int) or not stages:
            return payload
        references = tuple(payload.get("reference_pages", ()))
        legacy_execute = payload.pop("execute_pages", None)
        selected = (
            tuple(range(page_count))
            if legacy_execute is None
            else tuple(legacy_execute)
        )
        if legacy_execute is not None:
            if not selected:
                raise ValueError("execute_pages must select at least one page")
            _require_page_subset(selected, page_count, "execute_pages")
        prerequisite_pages = (
            tuple(page for page in selected if page in set(references))
            if legacy_execute is not None
            and BookStage.TRANSLATE in stages
            and BookStage.OCR in stages
            and any(page not in set(references) for page in selected)
            else ()
        )
        context_stage = _legacy_context_stage(stages)
        requirements = []
        for page_index in selected:
            role = (
                PageRole.CONTEXT_PREREQUISITE
                if page_index in prerequisite_pages
                else PageRole.DELIVERABLE
            )
            dependencies = (
                tuple(
                    PageDependencyRequirement(
                        prerequisite_page_index=prerequisite,
                        consumer_stage=BookStage.TRANSLATE,
                        required_stage=context_stage,
                    )
                    for prerequisite in prerequisite_pages
                )
                if role is PageRole.DELIVERABLE
                else ()
            )
            requirements.append(
                PageRequirement(
                    page_index=page_index,
                    role=role,
                    terminal_stage=(
                        context_stage
                        if role is PageRole.CONTEXT_PREREQUISITE
                        else stages[-1]
                    ),
                    dependencies=dependencies,
                )
            )
        payload["schema_version"] = 2
        payload["page_requirements"] = tuple(requirements)
        return payload

    @model_validator(mode="after")
    def selections_are_strict(self) -> FullBookRunSpec:
        ordered = sorted(set(self.stages), key=_STAGE_POSITION.__getitem__)
        if list(self.stages) != ordered:
            raise ValueError("stages must be unique and in canonical pipeline order")
        _require_page_subset(self.reference_pages, self.page_count, "reference_pages")
        indexes = [item.page_index for item in self.page_requirements]
        if indexes != sorted(set(indexes)):
            raise ValueError(
                "page_requirements must be unique and in source document order"
            )
        if any(page >= self.page_count for page in indexes):
            raise ValueError("page_requirements must stay inside the document")
        by_page = {item.page_index: item for item in self.page_requirements}
        prerequisites = {
            page
            for page, item in by_page.items()
            if item.role is PageRole.CONTEXT_PREREQUISITE
        }
        consumed: set[int] = set()
        for item in self.page_requirements:
            if item.terminal_stage not in self.stages:
                raise ValueError("every terminal_stage must be configured")
            if (
                item.role is PageRole.DELIVERABLE
                and item.terminal_stage is not self.stages[-1]
            ):
                raise ValueError(
                    "deliverable pages must require the final configured stage"
                )
            if (
                item.role is PageRole.CONTEXT_PREREQUISITE
                and item.terminal_stage is BookStage.PROOF
            ):
                raise ValueError("context-prerequisite pages cannot require proof")
            for dependency in item.dependencies:
                if dependency.consumer_stage not in self.stages:
                    raise ValueError("dependency consumer_stage must be configured")
                if dependency.required_stage not in self.stages:
                    raise ValueError("dependency required_stage must be configured")
                prerequisite = by_page.get(dependency.prerequisite_page_index)
                if prerequisite is None or (
                    prerequisite.role is not PageRole.CONTEXT_PREREQUISITE
                ):
                    raise ValueError(
                        "dependencies must name a scheduled context-prerequisite page"
                    )
                if (
                    _STAGE_POSITION[dependency.consumer_stage]
                    > _STAGE_POSITION[item.terminal_stage]
                ):
                    raise ValueError(
                        "dependency consumer_stage exceeds the deliverable requirement"
                    )
                if (
                    _STAGE_POSITION[dependency.required_stage]
                    > _STAGE_POSITION[prerequisite.terminal_stage]
                ):
                    raise ValueError(
                        "dependency required_stage exceeds the prerequisite requirement"
                    )
                if (
                    _STAGE_POSITION[dependency.required_stage]
                    >= _STAGE_POSITION[dependency.consumer_stage]
                ):
                    raise ValueError(
                        "a dependency must be produced before its consumer stage"
                    )
                consumed.add(dependency.prerequisite_page_index)
        if consumed != prerequisites:
            raise ValueError(
                "every context-prerequisite page must be consumed by a deliverable"
            )
        for page_index in prerequisites:
            required = max(
                (
                    dependency.required_stage
                    for item in self.page_requirements
                    for dependency in item.dependencies
                    if dependency.prerequisite_page_index == page_index
                ),
                key=_STAGE_POSITION.__getitem__,
            )
            if by_page[page_index].terminal_stage is not required:
                raise ValueError(
                    "a prerequisite terminal_stage must equal its last needed stage"
                )
        return self

    @model_validator(mode="after")
    def configuration_is_exact(self) -> FullBookRunSpec:
        """Bind the run to its source bytes and to one configuration per stage."""

        if self.document_id != self.source_sha256:
            raise ValueError("document_id must be the source_sha256 digest")
        configured = tuple(config.stage for config in self.stage_configs)
        if configured != self.stages:
            raise ValueError(
                "stage_configs must describe every configured stage exactly once"
            )
        return self

    @property
    def selected_pages(self) -> tuple[int, ...]:
        return tuple(item.page_index for item in self.page_requirements)

    @property
    def deliverable_pages(self) -> tuple[int, ...]:
        return tuple(
            item.page_index
            for item in self.page_requirements
            if item.role is PageRole.DELIVERABLE
        )

    @property
    def prerequisite_pages(self) -> tuple[int, ...]:
        return tuple(
            item.page_index
            for item in self.page_requirements
            if item.role is PageRole.CONTEXT_PREREQUISITE
        )

    @property
    def execute_pages(self) -> tuple[int, ...] | None:
        """Compatibility projection for callers that only need flat selection."""

        if self.deliverable_pages == tuple(range(self.page_count)):
            return None
        return self.selected_pages

    def requirement_for(self, page_index: int) -> PageRequirement:
        for requirement in self.page_requirements:
            if requirement.page_index == page_index:
                return requirement
        raise ValueError(f"page is not scheduled by this run: {page_index}")

    def required_stages(self, page_index: int) -> tuple[BookStage, ...]:
        terminal = self.requirement_for(page_index).terminal_stage
        return self.stages[: self.stages.index(terminal) + 1]

    def dependencies_for(
        self, page_index: int, stage: BookStage
    ) -> tuple[PageDependencyRequirement, ...]:
        return tuple(
            dependency
            for dependency in self.requirement_for(page_index).dependencies
            if dependency.consumer_stage is stage
        )

    def stage_configuration(self, stage: BookStage) -> StageConfiguration:
        """Return the configuration bound to exactly one configured stage."""

        for configuration in self.stage_configs:
            if configuration.stage is stage:
                return configuration
        raise ValueError(f"stage is not configured for this run: {stage.value}")


class StageEntry(StrictModel):
    """One page-stage's persisted state, identities, and verified output."""

    stage: BookStage
    state: StageState
    attempts: Annotated[int, Field(ge=0)]
    updated_at: datetime
    input_identity: Sha256 | None = None
    config_identity: Sha256 | None = None
    output_artifact: RelativePath | None = None
    output_sha256: Sha256 | None = None
    detail: NonEmptyString | None = None
    consumed_dependencies: tuple[ConsumedArtifactDependency, ...] = ()
    retryable: bool = False

    @field_validator("updated_at")
    @classmethod
    def timestamp_is_aware(cls, value: datetime) -> datetime:
        return aware_timestamp(value)

    @field_validator("output_artifact")
    @classmethod
    def artifact_is_relative(cls, value: str | None) -> str | None:
        return None if value is None else normalize_relative_path(value)

    @model_validator(mode="after")
    def state_is_consistent(self) -> StageEntry:
        attempted = self.state is not StageState.PENDING
        if attempted != (self.attempts >= 1):
            raise ValueError("only an attempted stage may record attempts")
        identities = (self.input_identity, self.config_identity)
        if attempted and any(identity is None for identity in identities):
            raise ValueError("an attempted stage requires input and config identities")
        if not attempted and any(identity is not None for identity in identities):
            raise ValueError("a pending stage cannot record identities")
        if not attempted and self.consumed_dependencies:
            raise ValueError("a pending stage cannot record consumed dependencies")
        dependency_keys = [
            (
                dependency.prerequisite_page_index,
                _STAGE_POSITION[dependency.required_stage],
                dependency.artifact_path,
            )
            for dependency in self.consumed_dependencies
        ]
        if dependency_keys != sorted(set(dependency_keys)):
            raise ValueError(
                "consumed dependencies must be unique and in page/stage/path order"
            )
        if (self.state in _OUTPUT_STATES) != (self.output_artifact is not None):
            raise ValueError("only a finished stage may record an output artifact")
        if (self.output_artifact is None) != (self.output_sha256 is None):
            raise ValueError("output artifacts and digests must be recorded together")
        if (self.state in _DETAIL_STATES) != (self.detail is not None):
            raise ValueError("only a failed or reviewed stage may record a detail")
        if self.retryable and self.state is not StageState.FAILED:
            raise ValueError("only a failed stage may be retryable")
        return self

    @property
    def verified_output(self) -> tuple[str, str]:
        """Return one finished stage's persisted artifact path and digest."""

        if self.output_artifact is None or self.output_sha256 is None:
            raise FullBookError(f"stage {self.stage.value} has no persisted output")
        return self.output_artifact, self.output_sha256


class PageLedger(StrictModel):
    """Every configured stage for exactly one source page."""

    page_index: Annotated[int, Field(ge=0)]
    stages: Annotated[tuple[StageEntry, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def stages_are_ordered(self) -> PageLedger:
        positions = [_STAGE_POSITION[entry.stage] for entry in self.stages]
        if positions != sorted(set(positions)):
            raise ValueError("page stages must be unique and in canonical order")
        return self


class FullBookLedger(StrictModel):
    """Persisted stage ledger covering every page of one document."""

    schema_version: Literal[1, 2] = 2
    spec: FullBookRunSpec
    started_at: datetime
    updated_at: datetime
    pages: Annotated[tuple[PageLedger, ...], Field(min_length=1)]

    @field_validator("started_at", "updated_at")
    @classmethod
    def timestamp_is_aware(cls, value: datetime) -> datetime:
        return aware_timestamp(value)

    @model_validator(mode="after")
    def coverage_is_exact(self) -> FullBookLedger:
        indexes = [page.page_index for page in self.pages]
        if indexes != list(range(self.spec.page_count)):
            raise ValueError(
                "ledger pages must cover every zero-based document page exactly once"
            )
        for page in self.pages:
            if tuple(entry.stage for entry in page.stages) != self.spec.stages:
                raise ValueError(
                    f"page {page.page_index} does not cover the configured stages"
                )
        if self.updated_at < self.started_at:
            raise ValueError("updated_at cannot precede started_at")
        for page in self.pages:
            for entry in page.stages:
                if not self.started_at <= entry.updated_at <= self.updated_at:
                    raise ValueError(
                        "stage timestamps must fall within the ledger timestamps"
                    )
        return self


class StageFailure(StrictModel):
    """One page-stage that exhausted its bounded attempts."""

    page_index: Annotated[int, Field(ge=0)]
    stage: BookStage
    attempts: Annotated[int, Field(ge=1)]
    detail: NonEmptyString


class StageReview(StrictModel):
    """One page-stage whose persisted output requires review."""

    page_index: Annotated[int, Field(ge=0)]
    stage: BookStage
    output_artifact: RelativePath
    detail: NonEmptyString

    @field_validator("output_artifact")
    @classmethod
    def artifact_is_relative(cls, value: str) -> str:
        return normalize_relative_path(value)


class FullBookRunReport(StrictModel):
    """Deterministic summary of exactly one full-book run invocation."""

    schema_version: Literal[1] = 1
    document_id: Sha256
    status: RunProgressState
    started_at: datetime
    updated_at: datetime
    page_count: Annotated[int, Field(ge=1, le=MAX_BOOK_PAGES)]
    selected_pages: Annotated[tuple[int, ...], Field(min_length=1)]
    completed_pages: tuple[int, ...] = ()
    reused_stages: Annotated[int, Field(ge=0)] = 0
    executed_attempts: Annotated[int, Field(ge=0)] = 0
    failures: tuple[StageFailure, ...] = ()
    reviews: tuple[StageReview, ...] = ()
    incomplete_pages: tuple[int, ...] = ()
    dispatched_stages: tuple[BookStage, ...] | None = None
    cancelled: bool = False

    @field_validator("started_at", "updated_at")
    @classmethod
    def timestamp_is_aware(cls, value: datetime) -> datetime:
        return aware_timestamp(value)

    @model_validator(mode="after")
    def summary_is_consistent(self) -> FullBookRunReport:
        _require_page_subset(self.selected_pages, self.page_count, "selected_pages")
        _require_page_subset(self.completed_pages, self.page_count, "completed_pages")
        _require_page_subset(self.incomplete_pages, self.page_count, "incomplete_pages")
        selected = set(self.selected_pages)
        if not selected.issuperset(self.completed_pages):
            raise ValueError("completed pages must be selected pages")
        if not selected.issuperset(self.incomplete_pages):
            raise ValueError("incomplete pages must be selected pages")
        if set(self.completed_pages) & set(self.incomplete_pages):
            raise ValueError("a page cannot be both completed and incomplete")
        reported = [failure.page_index for failure in self.failures]
        reported.extend(review.page_index for review in self.reviews)
        if not selected.issuperset(reported):
            raise ValueError("reported stages must belong to the selected pages")
        if self.dispatched_stages is not None:
            dispatched = list(self.dispatched_stages)
            if not dispatched:
                raise ValueError("a run report must dispatch at least one stage")
            if dispatched != sorted(set(dispatched), key=_STAGE_POSITION.__getitem__):
                raise ValueError(
                    "dispatched stages must be unique and in canonical pipeline order"
                )
        if self.status is RunProgressState.RUNNING:
            raise ValueError("a run report cannot be running")
        # Unsettled selected work is always reported as incomplete, so no
        # interrupted or undispatched run can claim a terminal disposition.
        if bool(self.incomplete_pages) != (self.status is RunProgressState.INCOMPLETE):
            raise ValueError("unsettled selected pages must match an incomplete run")
        if self.status is RunProgressState.FAILED and not self.failures:
            raise ValueError("a failed run requires at least one failed stage")
        if self.failures and self.status not in {
            RunProgressState.FAILED,
            RunProgressState.INCOMPLETE,
        }:
            raise ValueError("stage failures must match a failed or incomplete run")
        if self.status is RunProgressState.NEEDS_REVIEW and not self.reviews:
            raise ValueError("a review run requires at least one reviewed stage")
        if self.status is RunProgressState.COMPLETE and (
            self.reviews or self.completed_pages != self.selected_pages
        ):
            raise ValueError("a complete run requires every selected page accepted")
        return self


class StageOutcomeStatus(StrEnum):
    """How one worker invocation finished."""

    COMPLETE = "complete"
    NEEDS_REVIEW = "needs_review"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class StageTask:
    """Everything one worker needs for exactly one page-stage attempt."""

    spec: FullBookRunSpec
    run_root: Path
    page_index: int
    stage: BookStage
    attempt: int
    input_identity: str
    config_identity: str
    input_artifact: str | None
    consumed_dependencies: tuple[ConsumedArtifactDependency, ...] = ()


@dataclass(frozen=True, slots=True)
class StageOutcome:
    """One worker's result for exactly one page-stage attempt."""

    status: StageOutcomeStatus
    output_artifact: str | None = None
    detail: str | None = None
    retryable: bool = False

    def __post_init__(self) -> None:
        if self.status is StageOutcomeStatus.FAILED:
            if self.output_artifact is not None:
                raise ValueError("a failed stage outcome cannot claim an output")
            if not (self.detail or "").strip():
                raise ValueError("a failed stage outcome requires a detail")
            return
        if self.retryable:
            raise ValueError("only a failed stage outcome may be retryable")
        if self.output_artifact is None:
            raise ValueError("a finished stage outcome requires an output artifact")
        normalize_relative_path(self.output_artifact)
        if self.status is StageOutcomeStatus.NEEDS_REVIEW:
            if not (self.detail or "").strip():
                raise ValueError("a review stage outcome requires a detail")
        elif self.detail is not None:
            raise ValueError("only a failed or reviewed outcome may carry a detail")


StageWorker = Callable[[StageTask], StageOutcome]


def page_input_identity(spec: FullBookRunSpec, page_index: int) -> str:
    """Return the first stage's input identity for one source page."""

    if not 0 <= page_index < spec.page_count:
        raise ValueError(f"page index outside the document: {page_index}")
    return _canonical_digest(
        {
            "document_id": spec.document_id,
            "page_index": page_index,
            "source_sha256": spec.source_sha256,
        }
    )


def stage_config_identity(spec: FullBookRunSpec, stage: BookStage) -> str:
    """Return the identity of every configured input that shapes one stage.

    Scheduling settings such as worker count, attempt bounds, and the executed
    page selection never change a stage's output, so they never feed this id.
    """

    configuration = spec.stage_configuration(stage)
    return _canonical_digest(
        {
            "adapter_id": configuration.adapter_id,
            "config_sha256": configuration.config_sha256,
            "document_id": spec.document_id,
            "page_count": spec.page_count,
            "source_sha256": spec.source_sha256,
            "stage": stage.value,
        }
    )


def dispatch_batches(
    spec: FullBookRunSpec, stage: BookStage | None = None
) -> tuple[tuple[int, ...], ...]:
    """Return eligible reference and remaining batches for one required stage."""

    selected = (
        spec.selected_pages
        if stage is None
        else tuple(
            page for page in spec.selected_pages if stage in spec.required_stages(page)
        )
    )
    selection = set(selected)
    references = tuple(page for page in spec.reference_pages if page in selection)
    dispatched = set(references)
    remaining = tuple(page for page in selected if page not in dispatched)
    return tuple(batch for batch in (references, remaining) if batch)


def dispatch_order(spec: FullBookRunSpec) -> tuple[int, ...]:
    """Return one stage's pages with configured reference pages dispatched first."""

    return tuple(page for batch in dispatch_batches(spec) for page in batch)


def create_ledger(spec: FullBookRunSpec, *, clock: Clock = utc_now) -> FullBookLedger:
    """Create one pending ledger covering every page and configured stage."""

    now = aware_timestamp(clock())
    return FullBookLedger(
        spec=spec,
        started_at=now,
        updated_at=now,
        pages=tuple(
            PageLedger(
                page_index=page_index,
                stages=tuple(
                    StageEntry(
                        stage=stage,
                        state=StageState.PENDING,
                        attempts=0,
                        updated_at=now,
                    )
                    for stage in spec.stages
                ),
            )
            for page_index in range(spec.page_count)
        ),
    )


def write_ledger(path: str | Path, ledger: FullBookLedger) -> bool:
    """Atomically persist the ledger with deterministic JSON encoding."""

    return atomic_write_json(Path(path), ledger)


def read_ledger(path: str | Path) -> FullBookLedger:
    """Read one bounded, strictly validated ledger artifact."""

    artifact = Path(path)
    with artifact.open("rb") as stream:
        payload = stream.read(_MAX_LEDGER_BYTES + 1)
    if len(payload) > _MAX_LEDGER_BYTES:
        raise ValueError(f"ledger artifact exceeds {_MAX_LEDGER_BYTES} bytes")
    return FullBookLedger.model_validate_json(payload)


def read_report(path: str | Path) -> FullBookRunReport:
    """Read one bounded, strictly validated run report artifact."""

    artifact = Path(path)
    with artifact.open("rb") as stream:
        payload = stream.read(_MAX_REPORT_BYTES + 1)
    if len(payload) > _MAX_REPORT_BYTES:
        raise ValueError(f"report artifact exceeds {_MAX_REPORT_BYTES} bytes")
    return FullBookRunReport.model_validate_json(payload)


def load_ledger(
    spec: FullBookRunSpec, run_root: str | Path, *, clock: Clock = utc_now
) -> FullBookLedger:
    """Resume a compatible ledger or create one, resetting interrupted stages.

    The opt-in stage-list migration inserts ``vision_correct`` between ``revise``
    and ``proof``. Resume also resets only the legacy empty-queue corrective
    blocker when its persisted queue and exact reviewed sources prove that no
    unresolved region remains. Both reconciliations are atomically persisted
    before any stage can be dispatched.
    """

    path = Path(run_root) / LEDGER_ARTIFACT_NAME
    if not path.is_file():
        return create_ledger(spec, clock=clock)
    try:
        persisted = read_ledger(path)
    except (OSError, ValueError) as error:
        raise FullBookError(f"unreadable full-book ledger: {path}") from error
    _require_compatible_run(persisted.spec, spec)
    now = max(aware_timestamp(clock()), persisted.updated_at)
    if persisted.spec.stages != spec.stages:
        migrated = _migrate_vision_correct(persisted, spec, now)
        write_ledger(path, migrated)
        return migrated
    pages: list[PageLedger] = []
    reconciled = False
    selected_pages = set(spec.selected_pages)
    for page in persisted.pages:
        recovered_page = PageLedger(
            page_index=page.page_index,
            stages=tuple(_recovered(entry, now) for entry in page.stages),
        )
        if page.page_index in selected_pages:
            recovered_page, changed = _reconcile_legacy_empty_vision_queue(
                recovered_page,
                spec,
                Path(run_root),
                now,
            )
            reconciled = reconciled or changed
        pages.append(recovered_page)
    loaded = FullBookLedger(
        spec=spec,
        started_at=persisted.started_at,
        updated_at=now,
        pages=tuple(pages),
    )
    if reconciled:
        write_ledger(path, loaded)
    return loaded


def stage_output_is_reusable(
    entry: StageEntry,
    run_root: str | Path,
    *,
    input_identity: str,
    config_identity: str,
    consumed_dependencies: Sequence[ConsumedArtifactDependency] | None = None,
) -> bool:
    """Report whether one finished stage's persisted output can be reused as is."""

    if entry.state not in _OUTPUT_STATES:
        return False
    if (entry.input_identity, entry.config_identity) != (
        input_identity,
        config_identity,
    ):
        return False
    if consumed_dependencies is not None and entry.consumed_dependencies != tuple(
        consumed_dependencies
    ):
        return False
    artifact, digest = entry.verified_output
    root = Path(run_root)
    try:
        contained = root / relative_artifact_path(root / artifact, root)
        return contained.is_file() and sha256_file(contained) == digest
    except (OSError, ValueError):
        return False


def dispatched_stage_prefix(
    spec: FullBookRunSpec, stages: Sequence[BookStage] | None
) -> tuple[BookStage, ...]:
    """Return the leading configured stages one invocation may dispatch.

    Restricting dispatch is how a blocked prerequisite still executes the local
    stages it can prove: the ledger keeps every configured stage, and the
    undispatched entries stay pending instead of becoming failures.
    """

    if stages is None:
        return spec.stages
    prefix = tuple(stages)
    if not prefix:
        raise ValueError("a dispatch must cover at least one configured stage")
    if spec.stages[: len(prefix)] != prefix:
        raise ValueError(
            "dispatched stages must be a leading prefix of the configured stages"
        )
    return prefix


def run_full_book(
    spec: FullBookRunSpec,
    run_root: str | Path,
    *,
    worker: StageWorker,
    clock: Clock = utc_now,
    cancellation: Cancellation | None = None,
    stages: Sequence[BookStage] | None = None,
) -> FullBookRunReport:
    """Execute the dispatched stages across every selected page, stage by stage.

    Scheduling is stage-major: one configured stage settles for every selected
    page before the next stage is dispatched, and selected reference pages settle
    as a completed prerequisite batch inside each stage before that stage's
    remaining pages start. A page only enters a stage while every earlier
    configured stage of that page is complete, so one failed or reviewed stage
    blocks just its own page. The ledger is persisted after every stage
    transition, verified finished outputs are reused without invoking the worker,
    and one deterministic report is written once every started page has settled.
    Pages outside `spec.execute_pages` are persisted untouched.

    `stages` restricts dispatch to a leading prefix of the configured stages;
    `cancellation` is polled before this layer submits each page-stage. Both
    leave the remaining ledger entries pending, so the report reports
    `INCOMPLETE` and the aggregate progress artifact is not finalized: an
    interrupted or deliberately partial run can never claim a terminal state.
    """

    root = Path(run_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    dispatched = dispatched_stage_prefix(spec, stages)
    state = _RunState(load_ledger(spec, root, clock=clock), root, clock=clock)
    stopped = _stop_requested(cancellation)
    with ThreadPoolExecutor(
        max_workers=spec.max_workers, thread_name_prefix="full-book"
    ) as pool:
        for stage in dispatched:
            batches = dispatch_batches(spec, stage)
            # Reference pages are a prerequisite barrier within every stage:
            # each selected reference page settles this stage before any
            # remaining page starts it.
            for batch in batches:
                futures: list[Future[None]] = []
                for page_index in batch:
                    # The outer layer must observe the stop signal before it
                    # submits more work, not only before it starts a stage.
                    if _stop_requested(cancellation):
                        stopped = True
                        break
                    futures.append(
                        pool.submit(
                            _run_page_stage,
                            state,
                            worker,
                            page_index,
                            stage,
                            cancellation,
                        )
                    )
                # Already-submitted page work settles and persists before this
                # invocation reports its cutoff.
                wait(futures, return_when=ALL_COMPLETED)
                for future in futures:
                    error = future.exception()
                    if error is not None:
                        raise error
                stopped = stopped or state.cancelled or _stop_requested(cancellation)
                if stopped:
                    break
            if stopped:
                break
    return state.finalize(dispatched_stages=dispatched, cancelled=stopped)


def _stop_requested(cancellation: Cancellation | None) -> bool:
    return cancellation is not None and cancellation.is_cancelled()


class _RunState:
    """Serializes ledger and progress persistence across bounded page workers."""

    def __init__(
        self, ledger: FullBookLedger, root: Path, *, clock: Clock = utc_now
    ) -> None:
        self._lock = threading.Lock()
        self._clock = clock
        self.root = root
        self.spec = ledger.spec
        self._ledger_path = root / LEDGER_ARTIFACT_NAME
        self._progress_path = root / PROGRESS_ARTIFACT_NAME
        self._started_at = ledger.started_at
        self._updated_at = ledger.updated_at
        self._pages = {page.page_index: page for page in ledger.pages}
        self._reused = 0
        self._attempts = 0
        self._cancelled = False
        with self._lock:
            self._progress = create_progress(
                self.spec.document_id,
                self.spec.selected_pages,
                clock=self._now,
                stage="preparing full-book run",
            )
            self._persist_ledger()
            self._persist_progress()

    def entry(self, page_index: int, stage: BookStage) -> StageEntry:
        """Return one persisted stage entry owned by the calling page's task."""

        for entry in self._pages[page_index].stages:
            if entry.stage is stage:
                return entry
        raise KeyError(stage)

    @property
    def cancelled(self) -> bool:
        """Report an inner dispatcher stop observed by a submitted page task."""

        with self._lock:
            return self._cancelled

    def mark_cancelled(self) -> None:
        """Tell the outer scheduler that provider dispatch stopped cooperatively."""

        with self._lock:
            self._cancelled = True

    def record_stage(
        self, page_index: int, build: Callable[[datetime], StageEntry]
    ) -> StageEntry:
        """Persist exactly one stage transition and return the stored entry."""

        with self._lock:
            stored = build(self._now())
            page = self._pages[page_index]
            self._pages[page_index] = PageLedger(
                page_index=page_index,
                stages=tuple(
                    stored if current.stage is stored.stage else current
                    for current in page.stages
                ),
            )
            if stored.state is StageState.RUNNING:
                self._attempts += 1
            self._persist_ledger()
        return stored

    def restore_unsubmitted_stage(self, page_index: int, entry: StageEntry) -> None:
        """Restore exact pre-attempt evidence after dispatch stops before submission."""

        with self._lock:
            page = self._pages[page_index]
            self._pages[page_index] = PageLedger(
                page_index=page_index,
                stages=tuple(
                    entry if current.stage is entry.stage else current
                    for current in page.stages
                ),
            )
            self._attempts -= 1
            self._persist_ledger()

    def count_reuse(self) -> None:
        with self._lock:
            self._reused += 1

    def mark_page_running(self, page_index: int, stage_text: str) -> None:
        self._mark_page(page_index, PageProgressState.RUNNING, stage_text)

    def mark_page_finished(
        self,
        page_index: int,
        state: PageProgressState,
        stage_text: str,
        *,
        output_artifact: str | None = None,
        error: str | None = None,
    ) -> None:
        self._mark_page(
            page_index,
            state,
            stage_text,
            output_artifact=output_artifact,
            error=error,
        )

    def finalize(
        self,
        *,
        dispatched_stages: tuple[BookStage, ...],
        cancelled: bool,
    ) -> FullBookRunReport:
        """Write the deterministic report, then finalize settled progress.

        An incomplete invocation still writes its report, because that report is
        the persisted cutoff evidence a resume reads. Its aggregate progress
        artifact deliberately stays running: finalizing it would claim that
        unsettled pages had reached a terminal state. A stopped invocation may
        leave a page's operational progress running even when its ledger settled,
        so it is never finalized either.
        """

        with self._lock:
            report = _build_report(
                self._snapshot(),
                reused_stages=self._reused,
                executed_attempts=self._attempts,
                dispatched_stages=dispatched_stages,
                cancelled=cancelled,
            )
            atomic_write_json(self.root / REPORT_ARTIFACT_NAME, report)
            if report.status is not RunProgressState.INCOMPLETE and not cancelled:
                self._progress = finalize_progress(
                    self._progress,
                    result_artifact=REPORT_ARTIFACT_NAME,
                    report_artifact=None,
                    final_status=report.status,
                    clock=self._now,
                )
                self._persist_progress()
        return report

    def _mark_page(
        self,
        page_index: int,
        state: PageProgressState,
        stage_text: str,
        *,
        output_artifact: str | None = None,
        error: str | None = None,
    ) -> None:
        with self._lock:
            self._progress = update_page_progress(
                self._progress,
                page_index,
                state,
                stage=stage_text,
                clock=self._now,
                output_artifact=output_artifact,
                error=error,
            )
            self._persist_progress()

    def _snapshot(self) -> FullBookLedger:
        return FullBookLedger(
            spec=self.spec,
            started_at=self._started_at,
            updated_at=self._updated_at,
            pages=tuple(self._pages[index] for index in range(self.spec.page_count)),
        )

    def _persist_ledger(self) -> None:
        write_ledger(self._ledger_path, self._snapshot())

    def _persist_progress(self) -> None:
        write_progress(self._progress_path, self._progress)

    def _now(self) -> datetime:
        # Clamp wall-clock jitter so persisted timestamps never move backwards.
        self._updated_at = max(aware_timestamp(self._clock()), self._updated_at)
        return self._updated_at


@dataclass(frozen=True, slots=True)
class StageInput:
    """One page-stage's proven upstream identity and artifact."""

    identity: str
    artifact: str | None
    consumed_dependencies: tuple[ConsumedArtifactDependency, ...] = ()


StageEntryLookup = Callable[[int, BookStage], StageEntry]


def stage_input(
    spec: FullBookRunSpec,
    entry_of: StageEntryLookup,
    page_index: int,
    stage: BookStage,
) -> StageInput | None:
    """Return one page-stage's input, or None while an upstream stage is unsettled.

    The opt-in vision corrective stage may consume a semantic-review artifact
    whose disposition is ``needs_review``. Once that stage completes after a
    page-complete semantic re-review, its downstream stages may also traverse
    that original review disposition. No other reviewed or failed stage is
    bypassed.
    """

    resolved = StageInput(identity=page_input_identity(spec, page_index), artifact=None)
    upstream_stages = spec.stages[: spec.stages.index(stage)]
    vision_resolved = (
        BookStage.VISION_CORRECT in upstream_stages
        and entry_of(page_index, BookStage.VISION_CORRECT).state is StageState.COMPLETE
    )
    for upstream in upstream_stages:
        entry = entry_of(page_index, upstream)
        corrective_input = (
            upstream is BookStage.REVISE
            and entry.state is StageState.NEEDS_REVIEW
            and (stage is BookStage.VISION_CORRECT or vision_resolved)
        )
        if entry.state is not StageState.COMPLETE and not corrective_input:
            return None
        artifact, digest = entry.verified_output
        resolved = StageInput(identity=digest, artifact=artifact)
    dependencies: list[ConsumedArtifactDependency] = []
    for requirement in spec.dependencies_for(page_index, stage):
        entry = entry_of(
            requirement.prerequisite_page_index, requirement.required_stage
        )
        if entry.state is not StageState.COMPLETE:
            return None
        artifact, digest = entry.verified_output
        dependencies.append(
            ConsumedArtifactDependency(
                prerequisite_page_index=requirement.prerequisite_page_index,
                required_stage=requirement.required_stage,
                artifact_path=artifact,
                artifact_sha256=digest,
            )
        )
    consumed = tuple(dependencies)
    if consumed:
        resolved = StageInput(
            identity=_canonical_digest(
                {
                    "consumed_dependencies": [
                        dependency.model_dump(mode="json") for dependency in consumed
                    ],
                    "upstream_identity": resolved.identity,
                }
            ),
            artifact=resolved.artifact,
            consumed_dependencies=consumed,
        )
    return resolved


def ledger_stage_input(
    ledger: FullBookLedger, page_index: int, stage: BookStage
) -> StageInput | None:
    """Return one persisted page-stage's proven upstream identity and artifact."""

    pages = {page.page_index: page for page in ledger.pages}

    def entry_of(index: int, wanted: BookStage) -> StageEntry:
        for entry in pages[index].stages:
            if entry.stage is wanted:
                return entry
        raise KeyError(wanted)

    return stage_input(ledger.spec, entry_of, page_index, stage)


def _run_page_stage(
    state: _RunState,
    worker: StageWorker,
    page_index: int,
    stage: BookStage,
    cancellation: Cancellation | None = None,
) -> None:
    spec = state.spec
    label = page_index + 1
    if _stop_requested(cancellation):
        # A queued page that never started leaves its pending entry untouched.
        return
    if stage is spec.stages[0]:
        state.mark_page_running(page_index, f"page {label} starting")
    resolved = stage_input(spec, state.entry, page_index, stage)
    if resolved is None:
        # This page already reported its disposition at the blocking stage.
        return
    config_identity = stage_config_identity(spec, stage)
    entry = state.entry(page_index, stage)
    if stage_output_is_reusable(
        entry,
        state.root,
        input_identity=resolved.identity,
        config_identity=config_identity,
        consumed_dependencies=resolved.consumed_dependencies,
    ):
        state.count_reuse()
    else:
        state.mark_page_running(page_index, f"page {label} {stage.value}")
        try:
            entry = _attempt_stage(
                state,
                worker,
                page_index,
                entry,
                input_identity=resolved.identity,
                config_identity=config_identity,
                input_artifact=resolved.artifact,
                consumed_dependencies=resolved.consumed_dependencies,
                cancellation=cancellation,
            )
        except FullBookCancelled:
            # An unsubmitted attempt is not evidence: the prior entry is restored
            # and this invocation reports its cutoff instead of a failure.
            state.mark_cancelled()
            return
    if entry.state is StageState.FAILED:
        state.mark_page_finished(
            page_index,
            PageProgressState.FAILED,
            f"page {label} {stage.value} failed",
            error=entry.detail,
        )
        return
    if (
        entry.state is StageState.NEEDS_REVIEW
        and stage is BookStage.REVISE
        and BookStage.VISION_CORRECT in spec.stages
        and state.entry(page_index, BookStage.VISION_CORRECT).state in _OUTPUT_STATES
    ):
        # A persisted corrective disposition supersedes the original semantic
        # review on resume. Leave aggregate progress running until that newer
        # stage reasserts its own state.
        return
    if entry.state is StageState.NEEDS_REVIEW:
        artifact, _ = entry.verified_output
        state.mark_page_finished(
            page_index,
            PageProgressState.NEEDS_REVIEW,
            f"page {label} {stage.value} awaiting review",
            output_artifact=artifact,
        )
        return
    if stage is spec.requirement_for(page_index).terminal_stage:
        artifact, _ = entry.verified_output
        state.mark_page_finished(
            page_index,
            PageProgressState.COMPLETE,
            (
                f"page {label} context ready"
                if spec.requirement_for(page_index).role
                is PageRole.CONTEXT_PREREQUISITE
                else f"page {label} accepted"
            ),
            output_artifact=artifact,
        )


def _attempt_stage(
    state: _RunState,
    worker: StageWorker,
    page_index: int,
    entry: StageEntry,
    *,
    input_identity: str,
    config_identity: str,
    input_artifact: str | None,
    consumed_dependencies: tuple[ConsumedArtifactDependency, ...] = (),
    cancellation: Cancellation | None = None,
) -> StageEntry:
    """Attempt one stage until it finishes or exhausts its bounded attempts."""

    spec = state.spec
    stage = entry.stage
    entry = _restartable(entry, input_identity, config_identity)
    if entry.state is StageState.FAILED and not entry.retryable:
        # A failure the worker never declared retryable is final for this identity.
        return entry
    while entry.attempts < spec.max_attempts:
        if _stop_requested(cancellation):
            # Never spend a bounded attempt this invocation has been told to
            # stop before submitting.
            raise FullBookCancelled(
                f"page {page_index + 1} {stage.value} stopped before its attempt"
            )
        persisted_entry = entry
        attempt = entry.attempts + 1
        state.record_stage(
            page_index,
            lambda now, attempt=attempt: StageEntry(
                stage=stage,
                state=StageState.RUNNING,
                attempts=attempt,
                updated_at=now,
                input_identity=input_identity,
                config_identity=config_identity,
                consumed_dependencies=consumed_dependencies,
            ),
        )
        try:
            outcome = _invoke(
                worker,
                StageTask(
                    spec=spec,
                    run_root=state.root,
                    page_index=page_index,
                    stage=stage,
                    attempt=attempt,
                    input_identity=input_identity,
                    config_identity=config_identity,
                    input_artifact=input_artifact,
                    consumed_dependencies=consumed_dependencies,
                ),
            )
        except FullBookCancelled:
            # The inner dispatcher stopped before submitting provider work.
            # Discard only this invocation's provisional RUNNING transition;
            # every field on the prior settled attempt remains authoritative.
            state.restore_unsubmitted_stage(page_index, persisted_entry)
            raise
        entry = state.record_stage(
            page_index,
            lambda now, attempt=attempt, outcome=outcome: finished_stage_entry(
                stage,
                attempt,
                outcome,
                state.root,
                input_identity=input_identity,
                config_identity=config_identity,
                consumed_dependencies=consumed_dependencies,
                updated_at=now,
            ),
        )
        persisted_entry = entry
        if entry.state is not StageState.FAILED or not entry.retryable:
            break
    return entry


def finished_stage_entry(
    stage: BookStage,
    attempt: int,
    outcome: StageOutcome,
    root: Path,
    *,
    input_identity: str,
    config_identity: str,
    updated_at: datetime,
    consumed_dependencies: tuple[ConsumedArtifactDependency, ...] = (),
) -> StageEntry:
    """Return the settled ledger entry one worker outcome proves on disk."""

    common = {
        "stage": stage,
        "attempts": attempt,
        "updated_at": updated_at,
        "input_identity": input_identity,
        "config_identity": config_identity,
        "consumed_dependencies": consumed_dependencies,
    }
    if outcome.status is StageOutcomeStatus.FAILED:
        return StageEntry(
            state=StageState.FAILED,
            detail=outcome.detail,
            retryable=outcome.retryable,
            **common,
        )
    declared = outcome.output_artifact or ""
    try:
        artifact = relative_artifact_path(root / declared, root)
        digest = sha256_file(root / artifact)
    except (OSError, ValueError) as error:
        return StageEntry(
            state=StageState.FAILED,
            detail=f"unusable stage output {declared}: {error}",
            **common,
        )
    return StageEntry(
        state=(
            StageState.COMPLETE
            if outcome.status is StageOutcomeStatus.COMPLETE
            else StageState.NEEDS_REVIEW
        ),
        output_artifact=artifact,
        output_sha256=digest,
        detail=outcome.detail,
        **common,
    )


def _invoke(worker: StageWorker, task: StageTask) -> StageOutcome:
    # One page's worker failure must never discard a sibling page's evidence.
    try:
        outcome = worker(task)
    except FullBookCancelled:
        # A cooperative stop is not this page's evidence; restore its prior state.
        raise
    except Exception as error:  # noqa: BLE001 - bounded per-stage isolation
        return StageOutcome(
            status=StageOutcomeStatus.FAILED,
            detail=f"{type(error).__name__}: {error}".strip(),
        )
    if not isinstance(outcome, StageOutcome):
        # A protocol violation is this page's evidence, never a sibling's crash.
        return StageOutcome(
            status=StageOutcomeStatus.FAILED,
            detail=(
                f"stage worker returned {type(outcome).__name__}, expected StageOutcome"
            ),
        )
    return outcome


def _restartable(
    entry: StageEntry, input_identity: str, config_identity: str
) -> StageEntry:
    """Return the entry to attempt, resetting attempts for invalidated work."""

    identities = (entry.input_identity, entry.config_identity)
    if entry.state is StageState.FAILED and identities == (
        input_identity,
        config_identity,
    ):
        return entry
    return StageEntry(
        stage=entry.stage,
        state=StageState.PENDING,
        attempts=0,
        updated_at=entry.updated_at,
    )


def _recovered(entry: StageEntry, now: datetime) -> StageEntry:
    """Recover interrupted work and safely reclassify legacy model failures."""

    if (
        entry.state is StageState.FAILED
        and not entry.retryable
        and entry.stage in _MODEL_CALL_STAGES
        and entry.detail is not None
        and entry.detail.startswith(_LEGACY_RETRYABLE_MODEL_FAILURE_PREFIXES)
    ):
        return StageEntry(
            stage=entry.stage,
            state=entry.state,
            attempts=entry.attempts,
            updated_at=now,
            input_identity=entry.input_identity,
            config_identity=entry.config_identity,
            consumed_dependencies=entry.consumed_dependencies,
            detail=entry.detail,
            retryable=True,
        )
    if entry.state is not StageState.RUNNING:
        return entry
    return StageEntry(
        stage=entry.stage,
        state=StageState.PENDING,
        attempts=0,
        updated_at=now,
    )


def _reconcile_legacy_empty_vision_queue(
    page: PageLedger,
    spec: FullBookRunSpec,
    run_root: Path,
    now: datetime,
) -> tuple[PageLedger, bool]:
    """Reset only the obsolete empty-queue blocker whose sources are now clear."""

    vision = next(
        (entry for entry in page.stages if entry.stage is BookStage.VISION_CORRECT),
        None,
    )
    if (
        vision is None
        or vision.state is not StageState.NEEDS_REVIEW
        or vision.detail != _LEGACY_EMPTY_VISION_DETAIL
        or vision.output_artifact is None
        or vision.output_sha256 is None
    ):
        return page, False
    expected_report = PurePosixPath(
        "full-book",
        "vision-corrective",
        f"page-{page.page_index + 1:04d}",
        "vision-corrective.report.json",
    )
    if PurePosixPath(vision.output_artifact) != expected_report:
        return page, False
    if not _legacy_empty_vision_sources_are_clear(page, spec, run_root, vision):
        return page, False

    reset = StageEntry(
        stage=BookStage.VISION_CORRECT,
        state=StageState.PENDING,
        attempts=0,
        updated_at=now,
    )
    return (
        PageLedger(
            page_index=page.page_index,
            stages=tuple(
                reset if entry.stage is BookStage.VISION_CORRECT else entry
                for entry in page.stages
            ),
        ),
        True,
    )


def _legacy_empty_vision_sources_are_clear(
    page: PageLedger,
    spec: FullBookRunSpec,
    run_root: Path,
    vision: StageEntry,
) -> bool:
    """Prove an empty legacy report and its exact reviewed sources are resolved."""

    from .translation.corrective_vision import (
        read_vision_corrective_queue,
        read_vision_corrective_report,
        reviewed_unresolved_region_ids,
    )

    vision_output = vision.output_artifact
    if vision_output is None:
        return False

    revise = next(
        (entry for entry in page.stages if entry.stage is BookStage.REVISE),
        None,
    )
    revise_output = None if revise is None else revise.output_artifact
    expected_reviewed = PurePosixPath(
        "full-book", "review", f"p{page.page_index + 1:04d}.reviewed.json"
    )
    if (
        revise is None
        or revise.state not in _OUTPUT_STATES
        or revise_output != expected_reviewed.as_posix()
        or revise.output_sha256 is None
    ):
        return False
    scorecard_relative = PurePosixPath(
        "full-book", "review", f"p{page.page_index + 1:04d}.scorecard.json"
    )
    report_path = run_root / vision_output
    reviewed_path = run_root / expected_reviewed
    scorecard_path = run_root / scorecard_relative
    try:
        root = run_root.resolve()
        for candidate in (report_path, reviewed_path, scorecard_path):
            if not candidate.resolve().is_relative_to(root):
                return False
        if (
            not report_path.is_file()
            or sha256_file(report_path) != vision.output_sha256
            or not reviewed_path.is_file()
            or not scorecard_path.is_file()
        ):
            return False
        reviewed_sha256 = sha256_file(reviewed_path)
        scorecard_sha256 = sha256_file(scorecard_path)
        if reviewed_sha256 != revise.output_sha256:
            return False
        report = read_vision_corrective_report(report_path)
        if (
            report.queue_path != "vision-corrective.queue.json"
            or report.requested_region_ids
            or report.decisions
        ):
            return False
        queue_path = report_path.parent / report.queue_path
        if (
            not queue_path.resolve().is_relative_to(root)
            or not queue_path.is_file()
            or sha256_file(queue_path) != report.queue_sha256
        ):
            return False
        queue = read_vision_corrective_queue(queue_path)
        if (
            queue.document_id != spec.document_id
            or queue.page_index != page.page_index
            or queue.request_sha256 != report.request_sha256
            or queue.requested_region_ids
            or queue.entries
            or queue.reviewed_translation_sha256 != reviewed_sha256
            or queue.scorecard_sha256 != scorecard_sha256
        ):
            return False
        return not reviewed_unresolved_region_ids(
            reviewed_path,
            scorecard_path,
            document_id=spec.document_id,
            page_index=page.page_index,
        )
    except (OSError, UnicodeDecodeError, ValueError):
        return False


def page_is_unsettled(
    page: PageLedger,
    *,
    vision_completed: bool,
    required_stages: Sequence[BookStage] | None = None,
) -> bool:
    """Report whether one page still owes work that nothing has settled.

    A page is unsettled only while its first unaccepted stage is pending or
    running. A page whose earliest unaccepted stage failed or needs review is
    settled: its remaining pending entries are blocked by recorded evidence,
    not by interrupted or undispatched work.
    """

    required = None if required_stages is None else set(required_stages)
    for entry in page.stages:
        if required is not None and entry.stage not in required:
            continue
        if entry.state is StageState.COMPLETE:
            continue
        if (
            entry.stage is BookStage.REVISE
            and entry.state is StageState.NEEDS_REVIEW
            and vision_completed
        ):
            continue
        return entry.state in {StageState.PENDING, StageState.RUNNING}
    return False


def _build_report(
    ledger: FullBookLedger,
    *,
    reused_stages: int,
    executed_attempts: int,
    dispatched_stages: tuple[BookStage, ...] | None = None,
    cancelled: bool = False,
) -> FullBookRunReport:
    spec = ledger.spec
    selected = spec.selected_pages
    failures: list[StageFailure] = []
    reviews: list[StageReview] = []
    completed: list[int] = []
    incomplete: list[int] = []
    for page_index in selected:
        page = ledger.pages[page_index]
        required_stages = spec.required_stages(page_index)
        required_entries = tuple(
            entry for entry in page.stages if entry.stage in required_stages
        )
        vision_completed = any(
            entry.stage is BookStage.VISION_CORRECT
            and entry.state is StageState.COMPLETE
            for entry in required_entries
        )
        for entry in required_entries:
            if entry.state is StageState.FAILED:
                failures.append(
                    StageFailure(
                        page_index=page_index,
                        stage=entry.stage,
                        attempts=entry.attempts,
                        detail=_required_detail(page_index, entry),
                    )
                )
            elif entry.state is StageState.NEEDS_REVIEW and not (
                entry.stage is BookStage.REVISE and vision_completed
            ):
                artifact, _ = entry.verified_output
                reviews.append(
                    StageReview(
                        page_index=page_index,
                        stage=entry.stage,
                        output_artifact=artifact,
                        detail=_required_detail(page_index, entry),
                    )
                )
        if page_is_unsettled(
            page,
            vision_completed=vision_completed,
            required_stages=required_stages,
        ):
            incomplete.append(page_index)
        elif all(
            entry.state is StageState.COMPLETE
            or (
                entry.stage is BookStage.REVISE
                and entry.state is StageState.NEEDS_REVIEW
                and vision_completed
            )
            for entry in required_entries
        ):
            completed.append(page_index)
    if incomplete:
        status = RunProgressState.INCOMPLETE
    elif failures:
        status = RunProgressState.FAILED
    elif reviews:
        status = RunProgressState.NEEDS_REVIEW
    else:
        status = RunProgressState.COMPLETE
    return FullBookRunReport(
        document_id=spec.document_id,
        status=status,
        started_at=ledger.started_at,
        updated_at=ledger.updated_at,
        page_count=spec.page_count,
        selected_pages=selected,
        completed_pages=tuple(completed),
        reused_stages=reused_stages,
        executed_attempts=executed_attempts,
        failures=tuple(failures),
        reviews=tuple(reviews),
        incomplete_pages=tuple(incomplete),
        dispatched_stages=dispatched_stages,
        cancelled=cancelled,
    )


def _required_detail(page_index: int, entry: StageEntry) -> str:
    if entry.detail is None:
        raise FullBookError(
            f"page {page_index} stage {entry.stage.value} is missing its detail"
        )
    return entry.detail


def _require_compatible_run(persisted: FullBookRunSpec, spec: FullBookRunSpec) -> None:
    mismatches = [
        field
        for field in ("document_id", "source_sha256", "page_count")
        if getattr(persisted, field) != getattr(spec, field)
    ]
    if persisted.stages != spec.stages and not (
        persisted.stages == _WITHOUT_VISION_STAGES
        and spec.stages == _WITH_VISION_STAGES
    ):
        mismatches.append("stages")
    if mismatches:
        raise FullBookError(
            "persisted ledger describes a different run: " + ", ".join(mismatches)
        )


def _migrate_vision_correct(
    persisted: FullBookLedger, spec: FullBookRunSpec, now: datetime
) -> FullBookLedger:
    """Insert the one optional stage without replaying accepted billable work."""

    selected_pages = set(spec.selected_pages)
    pages: list[PageLedger] = []
    for page in persisted.pages:
        migrated_entries: list[StageEntry] = []
        for entry in page.stages:
            if entry.stage is BookStage.PROOF:
                migrated_entries.append(
                    StageEntry(
                        stage=BookStage.VISION_CORRECT,
                        state=StageState.PENDING,
                        attempts=0,
                        updated_at=now,
                    )
                )
                if (
                    page.page_index in selected_pages
                    and entry.state is not StageState.PENDING
                ):
                    entry = StageEntry(
                        stage=BookStage.PROOF,
                        state=StageState.PENDING,
                        attempts=0,
                        updated_at=now,
                    )
            migrated_entries.append(_recovered(entry, now))
        pages.append(
            PageLedger(page_index=page.page_index, stages=tuple(migrated_entries))
        )
    return FullBookLedger(
        spec=spec,
        started_at=persisted.started_at,
        updated_at=now,
        pages=tuple(pages),
    )


def _legacy_context_stage(stages: Sequence[BookStage]) -> BookStage:
    """Return the v1 reference artifact stage used by v2 context dependencies."""

    if BookStage.OCR in stages:
        return BookStage.OCR
    return stages[0]


def _require_page_subset(pages: Sequence[int], page_count: int, field: str) -> None:
    if list(pages) != sorted(set(pages)):
        raise ValueError(f"{field} must be unique and ascending")
    if any(not 0 <= page < page_count for page in pages):
        raise ValueError(f"{field} must reference pages inside the document")


def _canonical_digest(payload: dict[str, object]) -> str:
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()
