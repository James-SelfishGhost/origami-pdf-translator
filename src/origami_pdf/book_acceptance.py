"""Immutable human acceptance of one exact passing finalization transaction.

Acceptance is deliberately later than finalization. This module never repairs,
rebuilds a queue, reruns a finalizer, or copies an output. It re-reads and
hash-verifies the complete passing evidence set under the shared run mutation
lock, then appends one content-addressed human decision inside the final output
scope.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal, Never

from pydantic import Field, field_validator, model_validator

from .book_repair import (
    RepairAccountingTotals,
    read_repair_page,
    read_repair_session,
    repair_config_sha256,
    repair_session_path,
)
from .book_service import (
    FINALIZATION_RESULT_NAME,
    FinalizationArtifact,
    build_run_spec,
    read_book_finalization_manifest,
    read_finalization_result,
    resolve_run_binding,
    resolve_run_dir,
)
from .full_book import (
    LEDGER_ARTIFACT_NAME,
    BookStage,
    FullBookLedger,
    PageRole,
    StageEntry,
    StageState,
    read_ledger,
)
from .manifest import (
    DocumentManifest,
    NonEmptyString,
    Sha256,
    StrictModel,
    atomic_write_json,
)
from .mutation_lock import (
    RUN_MUTATION_LOCK_RELATIVE_PATH,
    RunMutationLockError,
    run_mutation_lock,
)
from .rendering.audit import AuditCheck, AuditReport, AuditStatus
from .rendering.book import (
    BOOK_ROOT_DIR,
    BookDecisionFile,
    SubsetProofArtifact,
    SubsetScope,
    build_subset_proof_artifact,
    build_subset_scope,
    read_book_audit_artifact,
    read_book_page_evidence,
    read_subset_manifest,
    read_subset_report,
    subset_artifact_paths,
    subset_dependencies_from_ledger,
    subset_scope_id,
)
from .rendering.workflow import PageProofArtifact
from .review_decisions import (
    ReviewDecisionAction,
    read_review_decisions,
    review_decisions_path,
)
from .review_queue import (
    ReviewCategory,
    ReviewPriority,
    ReviewQueue,
    ReviewQueueItem,
    category_priority,
    read_review_queue,
    review_queue_path,
)
from .run import sha256_file
from .run_request import RunRequest, read_run_request, run_request_path
from .translation.openrouter import ReasoningConfig

ACCEPTANCE_SCHEMA_VERSION = 1
ACCEPTANCE_IDENTITY_VERSION = "origami-book-acceptance:v1"
ACCEPTANCE_DIRECTORY_NAME = "acceptance"
ACCEPTANCE_VERSION_DIRECTORY = "v1"
ACCEPTANCE_TRANSACTION_DIRECTORY = "transactions"
ACCEPTANCE_LATEST_NAME = "latest.json"
ACCEPTANCE_INDEX_NAME = "index.json"
MAX_ACCEPTANCE_BYTES = 64 * 1024 * 1024

OutputRole = Literal["translated_pdf", "source_reference_pdf"]
ScopeKind = Literal["whole_book", "subset"]
Clock = Callable[[], datetime]


class AcceptanceRefusalCode(StrEnum):
    """Stable machine-readable reasons an approval can be refused."""

    INVALID_DECISION = "invalid_decision"
    RUN_UNAVAILABLE = "run_unavailable"
    MUTATION_LOCKED = "mutation_locked"
    PREREQUISITE_MISSING = "prerequisite_missing"
    PREREQUISITE_INVALID = "prerequisite_invalid"
    PATH_ESCAPE = "path_escape"
    SYMLINK_ARTIFACT = "symlink_artifact"
    ARTIFACT_CHANGED = "artifact_changed"
    SOURCE_CHANGED = "source_changed"
    REQUEST_MISMATCH = "request_mismatch"
    LEDGER_MISMATCH = "ledger_mismatch"
    SCOPE_MISMATCH = "scope_mismatch"
    CONFIG_MISMATCH = "config_mismatch"
    COVERAGE_INCOMPLETE = "coverage_incomplete"
    PREREQUISITE_SELECTED = "prerequisite_selected"
    OUTPUT_ROLE_INVALID = "output_role_invalid"
    QUEUE_BLOCKED = "queue_blocked"
    UNSUPPORTED_WAIVER = "unsupported_waiver"
    FINALIZATION_MISSING = "finalization_missing"
    FINALIZATION_NOT_PASSING = "finalization_not_passing"
    FINALIZATION_STALE = "finalization_stale"
    MANIFEST_MISMATCH = "manifest_mismatch"
    AUDIT_MISSING = "audit_missing"
    AUDIT_FAILED = "audit_failed"
    SEARCHABILITY_FAILED = "searchability_failed"
    VISUAL_AUDIT_FAILED = "visual_audit_failed"
    REPAIR_MISSING = "repair_missing"
    REPAIR_STALE = "repair_stale"
    EXTERNAL_DESTINATION_UNACKNOWLEDGED = "external_destination_unacknowledged"
    ACCEPTANCE_HISTORY_INVALID = "acceptance_history_invalid"
    ACCEPTANCE_NOT_FOUND = "acceptance_not_found"
    ACCEPTANCE_NOT_CURRENT = "acceptance_not_current"


class AcceptanceRefused(RuntimeError):
    """A named refusal that never represents a successful acceptance."""

    def __init__(self, code: AcceptanceRefusalCode, detail: str) -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"{code.value}: {detail}")


def _refuse(code: AcceptanceRefusalCode, detail: str) -> Never:
    raise AcceptanceRefused(code, detail)


def _aware(value: datetime, label: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{label} must be timezone-aware")
    return value


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _normalized_relative(value: str) -> str:
    relative = PurePosixPath(value)
    if relative.is_absolute() or any(
        part in ("", ".", "..") for part in relative.parts
    ):
        raise ValueError("artifact paths must be normalized run-relative paths")
    return relative.as_posix()


class AcceptanceArtifact(StrictModel):
    """One regular, non-symlink run artifact and its current exact digest."""

    artifact: Annotated[NonEmptyString, Field(max_length=2048)]
    sha256: Sha256

    @field_validator("artifact")
    @classmethod
    def path_is_relative(cls, value: str) -> str:
        return _normalized_relative(value)

    @property
    def key(self) -> tuple[str, str]:
        return (self.artifact, self.sha256)


class AcceptancePageRole(StrictModel):
    page_index: Annotated[int, Field(ge=0)]
    role: Literal["deliverable", "context_prerequisite"]
    selected_for_delivery: bool

    @model_validator(mode="after")
    def context_is_never_selected(self) -> AcceptancePageRole:
        if self.role == "context_prerequisite" and self.selected_for_delivery:
            raise ValueError("a context prerequisite cannot be an accepted deliverable")
        return self


class AcceptanceOutputScopeEvidence(StrictModel):
    kind: ScopeKind
    scope_id: Sha256 | None = None
    page_count: Annotated[int, Field(ge=1)]
    ordered_deliverable_pages: Annotated[
        tuple[Annotated[int, Field(ge=0)], ...], Field(min_length=1)
    ]
    prerequisite_pages: tuple[Annotated[int, Field(ge=0)], ...] = ()
    page_roles: Annotated[tuple[AcceptancePageRole, ...], Field(min_length=1)]
    selected_output_roles: Annotated[tuple[OutputRole, ...], Field(min_length=1)]
    run_spec_sha256: Sha256
    stage_config_sha256: Sha256
    ledger_sha256: Sha256
    finalizer_config_sha256: Sha256
    dependency_ledger_sha256: Sha256
    proof_evidence_sha256: Sha256

    @model_validator(mode="after")
    def scope_is_exact(self) -> AcceptanceOutputScopeEvidence:
        deliverables = list(self.ordered_deliverable_pages)
        prerequisites = list(self.prerequisite_pages)
        if deliverables != sorted(set(deliverables)):
            raise ValueError("deliverable pages must be unique and in source order")
        if prerequisites != sorted(set(prerequisites)):
            raise ValueError("prerequisite pages must be unique and in source order")
        if set(deliverables) & set(prerequisites):
            raise ValueError("deliverable and prerequisite pages must be disjoint")
        if self.kind == "whole_book":
            if self.scope_id is not None or prerequisites:
                raise ValueError(
                    "whole-book acceptance has no subset ID or prerequisites"
                )
            if tuple(deliverables) != tuple(range(self.page_count)):
                raise ValueError("whole-book acceptance must cover every source page")
        elif self.scope_id is None:
            raise ValueError("subset acceptance requires its exact scope ID")
        role_pages = [item.page_index for item in self.page_roles]
        if role_pages != sorted(set(role_pages)):
            raise ValueError("page roles must be unique and in source order")
        selected = tuple(
            item.page_index for item in self.page_roles if item.selected_for_delivery
        )
        if selected != self.ordered_deliverable_pages:
            raise ValueError("selected page roles must equal deliverable coverage")
        roles = list(self.selected_output_roles)
        if roles != list(dict.fromkeys(roles)):
            raise ValueError("selected output roles must be unique")
        if "translated_pdf" not in roles:
            raise ValueError("acceptance must select the translated PDF")
        return self


class AcceptancePageAuditEvidence(StrictModel):
    page_index: Annotated[int, Field(ge=0)]
    page_evidence: AcceptanceArtifact
    proof_artifact: AcceptanceArtifact
    page_audit_sha256: Sha256
    searchability_evidence_sha256: Sha256
    visual_evidence_sha256: Sha256


class AcceptanceAuditEvidence(StrictModel):
    page_audits: Annotated[tuple[AcceptancePageAuditEvidence, ...], Field(min_length=1)]
    final_audit: AcceptanceArtifact
    final_audit_evidence_sha256: Sha256
    searchability_evidence_sha256: Sha256
    visual_evidence_sha256: Sha256

    @model_validator(mode="after")
    def pages_are_ordered(self) -> AcceptanceAuditEvidence:
        pages = [item.page_index for item in self.page_audits]
        if pages != sorted(set(pages)):
            raise ValueError("page audit evidence must be unique and in source order")
        return self


class AcceptanceRepairEvidence(StrictModel):
    session_id: Sha256
    repair_config_sha256: Sha256
    session: AcceptanceArtifact
    state: Literal["complete"]
    terminal_reason: NonEmptyString
    summary_sha256: Sha256
    totals: RepairAccountingTotals
    page_records: tuple[AcceptanceArtifact, ...] = ()


class AcceptanceModelProvenance(StrictModel):
    """Configured model routing inherited from the exact run request artifact."""

    role: NonEmptyString
    requested_model: NonEmptyString
    provider: NonEmptyString
    prompt_version: NonEmptyString
    reasoning: ReasoningConfig | None = None
    zdr: bool
    input_mode: NonEmptyString
    run_request: AcceptanceArtifact
    model_snapshot_sha256: Sha256 | None = None


class AcceptanceSnapshot(StrictModel):
    """Every byte and policy fact reviewed by one human acceptance act."""

    schema_version: Literal[1] = ACCEPTANCE_SCHEMA_VERSION
    document_id: Sha256
    source_sha256: Sha256
    run_request_sha256: Sha256
    document_manifest: AcceptanceArtifact
    run_request: AcceptanceArtifact
    ledger: AcceptanceArtifact
    queue: AcceptanceArtifact
    finalization_result: AcceptanceArtifact
    finalization_manifest: AcceptanceArtifact
    translated_pdf: AcceptanceArtifact
    source_reference_pdf: AcceptanceArtifact
    final_report: AcceptanceArtifact
    output_scope: AcceptanceOutputScopeEvidence
    audit_evidence: AcceptanceAuditEvidence
    repair: AcceptanceRepairEvidence | None = None
    model_provenance: tuple[AcceptanceModelProvenance, ...]
    blocking_p0_p1_findings: Literal[0] = 0
    consumed_artifacts: Annotated[tuple[AcceptanceArtifact, ...], Field(min_length=1)]
    snapshot_sha256: Sha256

    @model_validator(mode="after")
    def identity_is_exact(self) -> AcceptanceSnapshot:
        paths = [item.artifact for item in self.consumed_artifacts]
        if paths != sorted(set(paths)):
            raise ValueError("consumed artifacts must be unique and path-sorted")
        payload = self.model_dump(mode="json", exclude={"snapshot_sha256"})
        if self.snapshot_sha256 != _canonical_sha256(payload):
            raise ValueError("acceptance snapshot SHA-256 is stale")
        return self


class AcceptanceDecision(StrictModel):
    reviewer: NonEmptyString
    decision: Literal["approved"] = "approved"
    comment: NonEmptyString
    selected_output_roles: Annotated[tuple[OutputRole, ...], Field(min_length=1)]
    delivery_destination: NonEmptyString | None = None
    external_destination_acknowledged: bool = False
    decision_sha256: Sha256

    @model_validator(mode="after")
    def decision_is_exact(self) -> AcceptanceDecision:
        if not self.reviewer.strip() or self.reviewer != self.reviewer.strip():
            raise ValueError("reviewer must be nonblank without surrounding whitespace")
        if not self.comment.strip() or self.comment != self.comment.strip():
            raise ValueError("comment must be nonblank without surrounding whitespace")
        if self.delivery_destination is None and self.external_destination_acknowledged:
            raise ValueError("a destination acknowledgement requires a destination")
        payload = self.model_dump(mode="json", exclude={"decision_sha256"})
        if self.decision_sha256 != _canonical_sha256(payload):
            raise ValueError("acceptance decision SHA-256 is stale")
        return self


class AcceptanceTransaction(StrictModel):
    """One immutable, versioned human decision bound to one exact snapshot."""

    schema_version: Literal[1] = ACCEPTANCE_SCHEMA_VERSION
    identity_version: Literal["origami-book-acceptance:v1"] = (
        ACCEPTANCE_IDENTITY_VERSION
    )
    version: Annotated[int, Field(ge=1)]
    transaction_id: Sha256
    accepted_at: datetime
    snapshot: AcceptanceSnapshot
    decision: AcceptanceDecision

    @field_validator("accepted_at")
    @classmethod
    def timestamp_is_aware(cls, value: datetime) -> datetime:
        return _aware(value, "acceptance timestamp")

    @model_validator(mode="after")
    def transaction_identity_is_exact(self) -> AcceptanceTransaction:
        expected = _canonical_sha256(
            {
                "identity_version": self.identity_version,
                "schema_version": self.schema_version,
                "version": self.version,
                "snapshot_sha256": self.snapshot.snapshot_sha256,
                "decision_sha256": self.decision.decision_sha256,
            }
        )
        if self.transaction_id != expected:
            raise ValueError("acceptance transaction ID is stale")
        if self.decision.selected_output_roles != (
            self.snapshot.output_scope.selected_output_roles
        ):
            raise ValueError("decision output roles differ from the reviewed snapshot")
        return self


class AcceptanceIndexEntry(StrictModel):
    version: Annotated[int, Field(ge=1)]
    transaction_id: Sha256
    transaction: Annotated[NonEmptyString, Field(max_length=2048)]
    transaction_sha256: Sha256
    snapshot_sha256: Sha256
    decision_sha256: Sha256
    accepted_at: datetime

    @field_validator("transaction")
    @classmethod
    def transaction_is_relative(cls, value: str) -> str:
        return _normalized_relative(value)

    @field_validator("accepted_at")
    @classmethod
    def timestamp_is_aware(cls, value: datetime) -> datetime:
        return _aware(value, "acceptance index timestamp")


class AcceptanceIndex(StrictModel):
    schema_version: Literal[1] = ACCEPTANCE_SCHEMA_VERSION
    entries: tuple[AcceptanceIndexEntry, ...] = ()

    @model_validator(mode="after")
    def entries_are_contiguous(self) -> AcceptanceIndex:
        versions = [entry.version for entry in self.entries]
        if versions != list(range(1, len(versions) + 1)):
            raise ValueError("acceptance index versions must be contiguous from one")
        ids = [entry.transaction_id for entry in self.entries]
        if len(ids) != len(set(ids)):
            raise ValueError("acceptance transaction IDs must be unique")
        return self


class AcceptanceLatest(StrictModel):
    schema_version: Literal[1] = ACCEPTANCE_SCHEMA_VERSION
    version: Annotated[int, Field(ge=1)]
    transaction_id: Sha256
    transaction: Annotated[NonEmptyString, Field(max_length=2048)]
    transaction_sha256: Sha256
    snapshot_sha256: Sha256
    decision_sha256: Sha256

    @field_validator("transaction")
    @classmethod
    def transaction_is_relative(cls, value: str) -> str:
        return _normalized_relative(value)


class AcceptanceApplicability(StrictModel):
    applicable: bool
    code: AcceptanceRefusalCode | None = None
    detail: NonEmptyString | None = None
    transaction: AcceptanceTransaction | None = None

    @model_validator(mode="after")
    def disposition_is_complete(self) -> AcceptanceApplicability:
        if self.applicable != (self.transaction is not None):
            raise ValueError("only an applicable acceptance returns a transaction")
        if self.applicable != (self.code is None and self.detail is None):
            raise ValueError("only an inapplicable acceptance returns a refusal")
        return self


class AcceptancePreflight(StrictModel):
    """Exact passing snapshot a browser must acknowledge before approval."""

    schema_version: Literal[1] = ACCEPTANCE_SCHEMA_VERSION
    snapshot_sha256: Sha256
    run_request_sha256: Sha256
    queue_sha256: Sha256
    finalization_result_sha256: Sha256
    finalization_manifest_sha256: Sha256
    translated_pdf_sha256: Sha256
    source_reference_pdf_sha256: Sha256
    translated_pdf: AcceptanceArtifact
    source_reference_pdf: AcceptanceArtifact
    audit_sha256: Sha256
    report_sha256: Sha256
    consumed_artifacts_sha256: Sha256
    scope: ScopeKind
    scope_id: Sha256 | None = None
    ordered_deliverable_pages: tuple[Annotated[int, Field(ge=0)], ...]
    selected_output_roles: tuple[OutputRole, ...]


class AcceptanceExportResult(StrictModel):
    """One explicit post-acceptance external copy bound to its transaction."""

    schema_version: Literal[1] = ACCEPTANCE_SCHEMA_VERSION
    transaction_id: Sha256
    acceptance_version: Annotated[int, Field(ge=1)]
    source_pdf_sha256: Sha256
    destination: NonEmptyString
    exported_sha256: Sha256
    result_sidecar: NonEmptyString
    reused: bool = False


def _preflight_from_snapshot(
    root: Path, snapshot: AcceptanceSnapshot
) -> AcceptancePreflight:
    return AcceptancePreflight(
        snapshot_sha256=snapshot.snapshot_sha256,
        run_request_sha256=snapshot.run_request_sha256,
        queue_sha256=snapshot.queue.sha256,
        finalization_result_sha256=snapshot.finalization_result.sha256,
        finalization_manifest_sha256=snapshot.finalization_manifest.sha256,
        translated_pdf_sha256=snapshot.translated_pdf.sha256,
        source_reference_pdf_sha256=snapshot.source_reference_pdf.sha256,
        audit_sha256=snapshot.audit_evidence.final_audit.sha256,
        translated_pdf=snapshot.translated_pdf,
        source_reference_pdf=snapshot.source_reference_pdf,
        report_sha256=snapshot.final_report.sha256,
        consumed_artifacts_sha256=_canonical_sha256(
            [
                artifact.model_dump(mode="json")
                for artifact in snapshot.consumed_artifacts
            ]
        ),
        scope=snapshot.output_scope.kind,
        scope_id=snapshot.output_scope.scope_id,
        ordered_deliverable_pages=(snapshot.output_scope.ordered_deliverable_pages),
        selected_output_roles=snapshot.output_scope.selected_output_roles,
    )


class _ArtifactCollector:
    def __init__(self, root: Path) -> None:
        self.root = root
        self._artifacts: dict[str, AcceptanceArtifact] = {}

    def consume(
        self,
        value: str | Path,
        *,
        expected_sha256: str | None = None,
        label: str,
    ) -> AcceptanceArtifact:
        candidate = Path(value)
        if any(part == ".." for part in candidate.parts):
            _refuse(
                AcceptanceRefusalCode.PATH_ESCAPE, f"{label} contains path traversal"
            )
        if not candidate.is_absolute():
            candidate = self.root.joinpath(*PurePosixPath(candidate.as_posix()).parts)
        try:
            lexical_relative = candidate.relative_to(self.root)
        except ValueError:
            _refuse(AcceptanceRefusalCode.PATH_ESCAPE, f"{label} escapes the run")
        current = self.root
        for part in lexical_relative.parts:
            current = current / part
            try:
                mode = current.lstat().st_mode
            except OSError:
                _refuse(
                    AcceptanceRefusalCode.PREREQUISITE_MISSING,
                    f"{label} is missing: {candidate}",
                )
            if stat.S_ISLNK(mode):
                _refuse(
                    AcceptanceRefusalCode.SYMLINK_ARTIFACT,
                    f"{label} uses symlink {current.relative_to(self.root).as_posix()}",
                )
        try:
            resolved = candidate.resolve(strict=True)
        except OSError:
            _refuse(
                AcceptanceRefusalCode.PREREQUISITE_MISSING,
                f"{label} is missing: {candidate}",
            )
        if not resolved.is_relative_to(self.root):
            _refuse(AcceptanceRefusalCode.PATH_ESCAPE, f"{label} escapes the run")
        relative = resolved.relative_to(self.root)
        if not resolved.is_file():
            _refuse(
                AcceptanceRefusalCode.PREREQUISITE_INVALID, f"{label} is not a file"
            )
        digest = sha256_file(resolved)
        if expected_sha256 is not None and digest != expected_sha256:
            _refuse(
                AcceptanceRefusalCode.ARTIFACT_CHANGED,
                f"{label} no longer matches its recorded SHA-256",
            )
        artifact = AcceptanceArtifact(artifact=relative.as_posix(), sha256=digest)
        prior = self._artifacts.get(artifact.artifact)
        if prior is not None and prior.sha256 != artifact.sha256:
            _refuse(
                AcceptanceRefusalCode.ARTIFACT_CHANGED,
                f"{label} changed during acceptance",
            )
        self._artifacts[artifact.artifact] = artifact
        return artifact

    def verify_all(self) -> None:
        for artifact in tuple(self._artifacts.values()):
            self.consume(
                artifact.artifact,
                expected_sha256=artifact.sha256,
                label=f"consumed artifact {artifact.artifact}",
            )

    @property
    def artifacts(self) -> tuple[AcceptanceArtifact, ...]:
        return tuple(self._artifacts[path] for path in sorted(self._artifacts))


def _read_bounded(path: Path, *, label: str) -> bytes:
    try:
        with path.open("rb") as stream:
            payload = stream.read(MAX_ACCEPTANCE_BYTES + 1)
    except OSError:
        _refuse(AcceptanceRefusalCode.PREREQUISITE_MISSING, f"{label} is unavailable")
    if len(payload) > MAX_ACCEPTANCE_BYTES:
        _refuse(AcceptanceRefusalCode.PREREQUISITE_INVALID, f"{label} is too large")
    return payload


def _regular_acceptance_file(path: Path, *, label: str, required: bool) -> bool:
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        if required:
            _refuse(
                AcceptanceRefusalCode.ACCEPTANCE_HISTORY_INVALID,
                f"{label} is missing",
            )
        return False
    except OSError as error:
        _refuse(
            AcceptanceRefusalCode.ACCEPTANCE_HISTORY_INVALID,
            f"{label} is unavailable: {error}",
        )
    if stat.S_ISLNK(mode) or not stat.S_ISREG(mode):
        _refuse(
            AcceptanceRefusalCode.ACCEPTANCE_HISTORY_INVALID,
            f"{label} must be a regular non-symlink file",
        )
    return True


def _stage_entry(
    ledger: FullBookLedger, page_index: int, stage: BookStage
) -> StageEntry:
    page = ledger.pages[page_index]
    for entry in page.stages:
        if entry.stage is stage:
            return entry
    _refuse(
        AcceptanceRefusalCode.LEDGER_MISMATCH,
        f"page {page_index + 1} lacks configured stage {stage.value}",
    )


_CONSUMED_PREREQUISITE_BLOCKING_CATEGORIES = frozenset(
    {
        ReviewCategory.MISSING_ARTIFACT,
        ReviewCategory.ARTIFACT_INTEGRITY,
        ReviewCategory.ARTIFACT_IDENTITY,
        ReviewCategory.REGION_COVERAGE,
    }
)


def _consumed_prerequisite_stages(
    ledger: FullBookLedger, deliverable_pages: tuple[int, ...]
) -> set[tuple[int, BookStage]]:
    deliverables = set(deliverable_pages)
    return {
        (dependency.prerequisite_page_index, dependency.required_stage)
        for page in ledger.pages
        if page.page_index in deliverables
        for entry in page.stages
        for dependency in entry.consumed_dependencies
    }


def _scope_blocking_queue_items(
    queue: ReviewQueue,
    ledger: FullBookLedger,
    deliverable_pages: tuple[int, ...],
) -> tuple[ReviewQueueItem, ...]:
    deliverables = set(deliverable_pages)
    consumed_prerequisite_stages = _consumed_prerequisite_stages(
        ledger, deliverable_pages
    )
    return tuple(
        item
        for item in queue.items
        if item.priority in {ReviewPriority.P0, ReviewPriority.P1}
        and (
            item.page_index in deliverables
            or (
                item.category in _CONSUMED_PREREQUISITE_BLOCKING_CATEGORIES
                and item.stage is not None
                and (item.page_index, item.stage) in consumed_prerequisite_stages
            )
        )
    )


def _require_passing_check(
    checks: Sequence[AuditCheck],
    name: str,
    *,
    missing_code: AcceptanceRefusalCode,
    failed_code: AcceptanceRefusalCode,
) -> AuditCheck:
    matches = [check for check in checks if check.name == name]
    if len(matches) != 1:
        _refuse(missing_code, f"audit requires exactly one {name} check")
    check = matches[0]
    if check.status is not AuditStatus.PASS or not check.blocking:
        _refuse(failed_code, f"audit check {name} did not strictly pass")
    return check


def _audit_digest(audit: AuditReport) -> str:
    return _canonical_sha256(audit.model_dump(mode="json"))


def _check_digest(check: AuditCheck) -> str:
    return _canonical_sha256(check.model_dump(mode="json"))


def _load_page_audit_evidence(
    root: Path,
    collector: _ArtifactCollector,
    page_index: int,
    proof: SubsetProofArtifact,
) -> AcceptancePageAuditEvidence:
    page_binding = collector.consume(
        proof.page_evidence_path,
        expected_sha256=proof.page_evidence_sha256,
        label=f"page {page_index + 1} evidence",
    )
    evidence = read_book_page_evidence(root / page_binding.artifact)
    if (
        evidence.page_index != page_index
        or evidence.status is not AuditStatus.PASS
        or evidence.result.status is not AuditStatus.PASS
        or evidence.result.audit is None
        or evidence.result.audit.status is not AuditStatus.PASS
    ):
        _refuse(
            AcceptanceRefusalCode.AUDIT_FAILED,
            f"page {page_index + 1} proof/page audit did not pass",
        )
    proof_path = evidence.result.proof_artifact_json
    if proof_path is None:
        _refuse(
            AcceptanceRefusalCode.AUDIT_MISSING,
            f"page {page_index + 1} has no proof audit artifact",
        )
    proof_binding = collector.consume(
        proof_path,
        label=f"page {page_index + 1} proof artifact",
    )
    try:
        proof_artifact = PageProofArtifact.model_validate_json(
            _read_bounded(root / proof_binding.artifact, label="page proof artifact")
        )
    except ValueError as error:
        _refuse(
            AcceptanceRefusalCode.PREREQUISITE_INVALID,
            f"page {page_index + 1} proof artifact is invalid: {error}",
        )
    if (
        proof_artifact.document_id != evidence.document_id
        or proof_artifact.page_index != page_index
        or proof_artifact.output_pdf_sha256 != proof.artifact_sha256
        or proof_artifact.audit != evidence.result.audit
    ):
        _refuse(
            AcceptanceRefusalCode.AUDIT_FAILED,
            f"page {page_index + 1} proof evidence identities disagree",
        )
    searchability = _require_passing_check(
        proof_artifact.audit.checks,
        "extractable_english",
        missing_code=AcceptanceRefusalCode.AUDIT_MISSING,
        failed_code=AcceptanceRefusalCode.SEARCHABILITY_FAILED,
    )
    visual = _require_passing_check(
        proof_artifact.audit.checks,
        "visual_integrity_outside_masks",
        missing_code=AcceptanceRefusalCode.AUDIT_MISSING,
        failed_code=AcceptanceRefusalCode.VISUAL_AUDIT_FAILED,
    )
    for check in proof_artifact.audit.checks:
        if check.blocking and check.status is not AuditStatus.PASS:
            _refuse(
                AcceptanceRefusalCode.AUDIT_FAILED,
                f"page {page_index + 1} blocking audit {check.name} did not pass",
            )
    collector.consume(
        proof.artifact_path,
        expected_sha256=proof.artifact_sha256,
        label=f"page {page_index + 1} translated proof",
    )
    collector.consume(
        proof.source_reference_pdf_path,
        expected_sha256=proof.source_reference_pdf_sha256,
        label=f"page {page_index + 1} source-reference proof",
    )
    for item in evidence.input_artifacts:
        collector.consume(
            item.path,
            expected_sha256=item.sha256,
            label=f"page {page_index + 1} {item.label}",
        )
    if evidence.result.post_clean_ocr_sha256 is not None:
        if evidence.post_clean_ocr_json is None:
            _refuse(
                AcceptanceRefusalCode.AUDIT_MISSING,
                f"page {page_index + 1} lacks post-clean OCR evidence",
            )
        collector.consume(
            evidence.post_clean_ocr_json,
            expected_sha256=evidence.result.post_clean_ocr_sha256,
            label=f"page {page_index + 1} post-clean OCR",
        )
    return AcceptancePageAuditEvidence(
        page_index=page_index,
        page_evidence=page_binding,
        proof_artifact=proof_binding,
        page_audit_sha256=_audit_digest(proof_artifact.audit),
        searchability_evidence_sha256=_check_digest(searchability),
        visual_evidence_sha256=_check_digest(visual),
    )


def _repair_evidence(
    root: Path,
    request: RunRequest,
    queue: AcceptanceArtifact,
    deliverables: tuple[int, ...],
    prerequisites: tuple[int, ...],
    collector: _ArtifactCollector,
) -> AcceptanceRepairEvidence | None:
    config = request.workflow.repair
    if config is None or not config.enabled:
        return None
    path = repair_session_path(root)
    if not path.is_file():
        _refuse(
            AcceptanceRefusalCode.REPAIR_MISSING,
            "repair is enabled but no current repair session exists",
        )
    session_binding = collector.consume(path, label="repair session")
    try:
        session = read_repair_session(root)
    except (OSError, ValueError) as error:
        _refuse(
            AcceptanceRefusalCode.REPAIR_STALE,
            f"repair session is invalid: {error}",
        )
    expected_config = repair_config_sha256(config)
    if (
        session.document_id != request.document_id
        or session.run_request_sha256 != request.request_sha256()
        or session.repair_config_sha256 != expected_config
        or session.latest_queue_sha256 != queue.sha256
        or session.deliverable_pages != deliverables
        or session.prerequisite_pages != prerequisites
        or session.state != "complete"
        or session.terminal_reason is None
    ):
        _refuse(
            AcceptanceRefusalCode.REPAIR_STALE,
            "repair session does not describe the current completed scope and queue",
        )
    page_records: list[AcceptanceArtifact] = []
    for page in session.pages:
        binding = collector.consume(
            page.record.artifact,
            expected_sha256=page.record.sha256,
            label=f"repair page {page.page_index + 1} record",
        )
        try:
            record = read_repair_page(root, page.page_index)
        except (OSError, ValueError) as error:
            _refuse(
                AcceptanceRefusalCode.REPAIR_STALE,
                f"repair page {page.page_index + 1} is invalid: {error}",
            )
        if (
            record.identity.document_id != request.document_id
            or record.identity.run_request_sha256 != request.request_sha256()
            or record.identity.repair_config_sha256 != expected_config
        ):
            _refuse(
                AcceptanceRefusalCode.REPAIR_STALE,
                f"repair page {page.page_index + 1} identity is stale",
            )
        page_records.append(binding)
    summary = {
        "session_id": session.session_id,
        "state": session.state,
        "terminal_reason": session.terminal_reason,
        "pages": [page.model_dump(mode="json") for page in session.pages],
        "totals": session.totals.model_dump(mode="json"),
    }
    return AcceptanceRepairEvidence(
        session_id=session.session_id,
        repair_config_sha256=expected_config,
        session=session_binding,
        state="complete",
        terminal_reason=session.terminal_reason,
        summary_sha256=_canonical_sha256(summary),
        totals=session.totals,
        page_records=tuple(page_records),
    )


def _model_provenance(
    request: RunRequest, request_artifact: AcceptanceArtifact
) -> tuple[AcceptanceModelProvenance, ...]:
    config = request.workflow
    records: list[AcceptanceModelProvenance] = []

    def add(
        role: str,
        model: str | None,
        prompt: str,
        reasoning: ReasoningConfig | None,
        *,
        provider: str = "openrouter",
        zdr: bool = config.zdr,
        input_mode: str = "text",
    ) -> None:
        if model is None:
            return
        snapshot = request.snapshot_for(model)
        records.append(
            AcceptanceModelProvenance(
                role=role,
                requested_model=model,
                provider=provider,
                prompt_version=prompt,
                reasoning=reasoning,
                zdr=zdr,
                input_mode=input_mode,
                run_request=request_artifact,
                model_snapshot_sha256=(
                    None
                    if snapshot is None
                    else _canonical_sha256(snapshot.model_dump(mode="json"))
                ),
            )
        )

    add(
        "translation",
        config.translation_model,
        config.translation_prompt_version,
        config.translation_reasoning,
    )
    add(
        "translation_fallback",
        config.fallback_model,
        config.translation_prompt_version,
        config.translation_reasoning,
    )
    add(
        "semantic_review",
        config.review_model,
        config.review_prompt_version,
        config.review_reasoning,
    )
    if config.vision_corrective is not None:
        vision = config.vision_corrective
        add(
            "vision_corrective",
            vision.candidate.model,
            vision.prompt_version,
            None,
            provider=vision.candidate.provider,
            zdr=vision.zdr,
            input_mode=request.vision_input_mode,
        )
        if vision.fallback_candidate is not None:
            add(
                "vision_corrective_fallback",
                vision.fallback_candidate.model,
                vision.prompt_version,
                None,
                provider=vision.fallback_candidate.provider,
                zdr=vision.zdr,
                input_mode=request.vision_input_mode,
            )
    repair = config.repair
    if repair is not None and repair.enabled:
        add(
            "repair_text",
            repair.text_model,
            repair.text_prompt_version,
            repair.text_reasoning,
        )
        add(
            "repair_text_fallback",
            repair.text_fallback_model,
            repair.text_prompt_version,
            repair.text_reasoning,
        )
        add(
            "repair_vision",
            repair.vision_model,
            repair.vision_prompt_version,
            repair.vision_reasoning,
            input_mode=repair.vision_input_mode,
        )
        add(
            "repair_vision_fallback",
            repair.vision_fallback_model,
            repair.vision_prompt_version,
            repair.vision_reasoning,
            input_mode=repair.vision_input_mode,
        )
    return tuple(records)


def _subset_decision(
    decision: BookDecisionFile, pages: tuple[int, ...]
) -> BookDecisionFile:
    selected = set(pages)
    return BookDecisionFile(
        document_id=decision.document_id,
        reviewer=decision.reviewer,
        reviewed_at=decision.reviewed_at,
        page_indexes=pages,
        layout_revisions=tuple(
            item for item in decision.layout_revisions if item.page_index in selected
        ),
        residue_waivers=tuple(
            item for item in decision.residue_waivers if item.page_index in selected
        ),
        notes=decision.notes,
    )


def _artifact_matches(
    observed: FinalizationArtifact | None,
    expected: AcceptanceArtifact,
    label: str,
) -> None:
    if observed is None or (
        observed.artifact != expected.artifact or observed.sha256 != expected.sha256
    ):
        _refuse(
            AcceptanceRefusalCode.MANIFEST_MISMATCH,
            f"{label} does not match the current finalization result",
        )


def _prepare_snapshot(
    root: Path,
    *,
    selected_pages: Sequence[int] | None,
    selected_output_roles: Sequence[OutputRole],
) -> tuple[AcceptanceSnapshot, Path]:
    collector = _ArtifactCollector(root)
    request_file = run_request_path(root)
    request_binding = collector.consume(request_file, label="run request")
    try:
        request = read_run_request(request_file)
        binding = resolve_run_binding(root, request)
        expected_spec = build_run_spec(request, binding)
    except (OSError, ValueError, RuntimeError) as error:
        _refuse(
            AcceptanceRefusalCode.REQUEST_MISMATCH,
            f"run request cannot bind to this run: {error}",
        )
    source = collector.consume(
        root / "source.pdf",
        expected_sha256=request.source_sha256,
        label="immutable source PDF",
    )
    if source.sha256 != request.document_id:
        _refuse(AcceptanceRefusalCode.SOURCE_CHANGED, "source identity changed")
    document_manifest = collector.consume(
        root / "manifest.json", label="document manifest"
    )
    try:
        manifest = DocumentManifest.model_validate_json(
            _read_bounded(root / document_manifest.artifact, label="document manifest")
        )
    except ValueError as error:
        _refuse(
            AcceptanceRefusalCode.PREREQUISITE_INVALID,
            f"document manifest is invalid: {error}",
        )
    if (
        manifest.document_id != request.document_id
        or manifest.source_sha256 != request.source_sha256
        or manifest.page_count != request.page_count
    ):
        _refuse(
            AcceptanceRefusalCode.REQUEST_MISMATCH,
            "document manifest and run request identities differ",
        )
    decision_binding = collector.consume(
        request.decision_relative_path, label="book decision"
    )
    if (root / request.glossary_relative_path).is_file():
        collector.consume(request.glossary_relative_path, label="accepted glossary")

    ledger_binding = collector.consume(
        root / LEDGER_ARTIFACT_NAME, label="output ledger"
    )
    try:
        ledger = read_ledger(root / ledger_binding.artifact)
    except (OSError, ValueError) as error:
        _refuse(
            AcceptanceRefusalCode.LEDGER_MISMATCH,
            f"output ledger is invalid: {error}",
        )
    if ledger.spec != expected_spec:
        _refuse(
            AcceptanceRefusalCode.LEDGER_MISMATCH,
            "ledger spec differs from the exact current run request",
        )
    deliverables = expected_spec.deliverable_pages
    prerequisites = expected_spec.prerequisite_pages
    expected_deliverables = (
        tuple(range(request.page_count))
        if request.requested_pages is None
        else request.requested_pages
    )
    if deliverables != expected_deliverables:
        _refuse(
            AcceptanceRefusalCode.COVERAGE_INCOMPLETE,
            "ledger deliverables do not cover the exact requested output",
        )
    selected = deliverables if selected_pages is None else tuple(selected_pages)
    if any(page in set(prerequisites) for page in selected):
        _refuse(
            AcceptanceRefusalCode.PREREQUISITE_SELECTED,
            "a context prerequisite was selected as an accepted deliverable",
        )
    if selected != deliverables:
        _refuse(
            AcceptanceRefusalCode.COVERAGE_INCOMPLETE,
            "acceptance must select every ordered deliverable page exactly",
        )
    roles = tuple(selected_output_roles)
    if roles not in {
        ("translated_pdf",),
        ("translated_pdf", "source_reference_pdf"),
    }:
        _refuse(
            AcceptanceRefusalCode.OUTPUT_ROLE_INVALID,
            "output roles must select translated_pdf and may select source_reference_pdf",
        )

    pages_by_index = {page.page_index: page for page in ledger.pages}
    if set(pages_by_index) != set(range(request.page_count)):
        _refuse(
            AcceptanceRefusalCode.LEDGER_MISMATCH,
            "ledger does not cover every source page exactly",
        )
    for page_index in (*deliverables, *prerequisites):
        for stage in expected_spec.required_stages(page_index):
            entry = _stage_entry(ledger, page_index, stage)
            if entry.state is not StageState.COMPLETE:
                _refuse(
                    AcceptanceRefusalCode.COVERAGE_INCOMPLETE,
                    f"page {page_index + 1} stage {stage.value} is not complete",
                )
            artifact, digest = entry.verified_output
            collector.consume(
                artifact,
                expected_sha256=digest,
                label=f"page {page_index + 1} {stage.value} output",
            )
            for dependency in entry.consumed_dependencies:
                collector.consume(
                    dependency.artifact_path,
                    expected_sha256=dependency.artifact_sha256,
                    label=(
                        f"page {page_index + 1} {stage.value} prerequisite "
                        f"page {dependency.prerequisite_page_index + 1}"
                    ),
                )

    dependencies = subset_dependencies_from_ledger(ledger, deliverables)
    dependency_digest = _canonical_sha256(
        [item.model_dump(mode="json") for item in dependencies]
    )
    queue_binding = collector.consume(
        review_queue_path(root), label="canonical review queue"
    )
    try:
        queue = read_review_queue(root / queue_binding.artifact)
    except (OSError, ValueError) as error:
        _refuse(
            AcceptanceRefusalCode.PREREQUISITE_INVALID,
            f"canonical review queue is invalid: {error}",
        )
    if (
        queue.document_id != request.document_id
        or queue.page_count != request.page_count
    ):
        _refuse(
            AcceptanceRefusalCode.REQUEST_MISMATCH,
            "canonical review queue belongs to another run",
        )
    blockers = _scope_blocking_queue_items(queue, ledger, deliverables)
    if blockers:
        _refuse(
            AcceptanceRefusalCode.QUEUE_BLOCKED,
            f"canonical review queue still has {len(blockers)} P0/P1 blocker(s)",
        )
    for source_binding in (queue.ledger, queue.report, queue.decisions):
        if source_binding is not None:
            collector.consume(
                source_binding.artifact,
                expected_sha256=source_binding.sha256,
                label=f"review queue source {source_binding.artifact}",
            )
    decisions_path = review_decisions_path(root)
    if decisions_path.is_file():
        decisions_binding = collector.consume(decisions_path, label="review decisions")
        if queue.decisions is None or (
            queue.decisions.artifact != decisions_binding.artifact
            or queue.decisions.sha256 != decisions_binding.sha256
        ):
            _refuse(
                AcceptanceRefusalCode.FINALIZATION_STALE,
                "review decisions changed after the canonical queue was finalized",
            )
        try:
            decisions = read_review_decisions(decisions_path)
        except (OSError, ValueError) as error:
            _refuse(
                AcceptanceRefusalCode.PREREQUISITE_INVALID,
                f"review decisions are invalid: {error}",
            )
        consumed_prerequisite_stages = _consumed_prerequisite_stages(
            ledger, deliverables
        )
        if any(
            decision.action is ReviewDecisionAction.WAIVED
            and category_priority(decision.category)
            in {ReviewPriority.P0, ReviewPriority.P1}
            and (
                decision.page_index in set(deliverables)
                or (
                    decision.category in _CONSUMED_PREREQUISITE_BLOCKING_CATEGORIES
                    and decision.stage is not None
                    and (decision.page_index, decision.stage)
                    in consumed_prerequisite_stages
                )
            )
            for decision in decisions.decisions
        ):
            _refuse(
                AcceptanceRefusalCode.UNSUPPORTED_WAIVER,
                "queue-only WAIVED decisions cannot enable acceptance",
            )

    try:
        proofs = tuple(
            build_subset_proof_artifact(root, page_index) for page_index in deliverables
        )
    except (OSError, ValueError) as error:
        _refuse(
            AcceptanceRefusalCode.AUDIT_MISSING,
            f"deliverable proof evidence is unusable: {error}",
        )
    page_audits = tuple(
        _load_page_audit_evidence(root, collector, page_index, proof)
        for page_index, proof in zip(deliverables, proofs, strict=True)
    )
    scope_kind: ScopeKind = "whole_book" if request.is_whole_book else "subset"
    subset_scope: SubsetScope | None = None
    exact_scope_id: str | None = None
    if scope_kind == "subset":
        subset_scope = build_subset_scope(
            document_id=request.document_id,
            page_indexes=deliverables,
            finalizer_config_sha256=request.finalizer.config_sha256(),
            proofs=proofs,
            consumed_dependencies=dependencies,
        )
        exact_scope_id = subset_scope_id(subset_scope)
        output_root = subset_artifact_paths(root, subset_scope).root
        evidence_identity: object = subset_scope.model_dump(mode="json")
    else:
        if prerequisites or expected_spec.selected_pages != tuple(
            range(request.page_count)
        ):
            _refuse(
                AcceptanceRefusalCode.SCOPE_MISMATCH,
                "whole-book scope must contain every page and no prerequisites",
            )
        output_root = root / BOOK_ROOT_DIR
        evidence_identity = [proof.model_dump(mode="json") for proof in proofs]

    result_path = output_root / FINALIZATION_RESULT_NAME
    if not result_path.is_file():
        _refuse(
            AcceptanceRefusalCode.FINALIZATION_MISSING,
            "the exact current scope has no finalization result",
        )
    result_binding = collector.consume(result_path, label="finalization result")
    try:
        result = read_finalization_result(result_path)
    except (OSError, ValueError) as error:
        _refuse(
            AcceptanceRefusalCode.PREREQUISITE_INVALID,
            f"finalization result is invalid: {error}",
        )
    if result.status != "pass":
        _refuse(
            AcceptanceRefusalCode.FINALIZATION_NOT_PASSING,
            f"finalization status is {result.status}, not pass",
        )
    if (
        result.scope != scope_kind
        or result.document_id != request.document_id
        or result.request_sha256 != request.request_sha256()
        or result.finalizer_config_sha256 != request.finalizer.config_sha256()
        or result.page_indexes != deliverables
        or result.scope_id != exact_scope_id
    ):
        _refuse(
            AcceptanceRefusalCode.FINALIZATION_STALE,
            "passing finalization identity differs from the current request/scope/config",
        )
    if result.ledger is None or result.queue is None:
        _refuse(
            AcceptanceRefusalCode.FINALIZATION_STALE,
            "passing finalization lacks its ledger or queue binding",
        )
    _artifact_matches(result.ledger, ledger_binding, "finalization ledger")
    _artifact_matches(result.queue, queue_binding, "finalization queue")

    expected_input_sha256 = _canonical_sha256(
        {
            "service_schema_version": 1,
            "scope": scope_kind,
            "document_id": request.document_id,
            "request_sha256": request.request_sha256(),
            "request_artifact_sha256": request_binding.sha256,
            "document_manifest_sha256": document_manifest.sha256,
            "decision_sha256": decision_binding.sha256,
            "ledger_sha256": ledger_binding.sha256,
            "queue_sha256": queue_binding.sha256,
            "finalizer_config_sha256": request.finalizer.config_sha256(),
            "page_indexes": deliverables,
            "evidence": evidence_identity,
            "residue_eligible": [],
        }
    )
    if result.input_sha256 != expected_input_sha256:
        _refuse(
            AcceptanceRefusalCode.FINALIZATION_STALE,
            "finalization input digest does not match current exact evidence",
        )
    if any(
        value is None
        for value in (
            result.pdf,
            result.source_reference_pdf,
            result.manifest,
            result.audit,
            result.report,
        )
    ):
        _refuse(
            AcceptanceRefusalCode.FINALIZATION_NOT_PASSING,
            "passing finalization lacks a translated/reference PDF or evidence artifact",
        )
    assert result.pdf is not None
    assert result.source_reference_pdf is not None
    assert result.manifest is not None
    assert result.audit is not None
    assert result.report is not None
    translated_pdf = collector.consume(
        result.pdf.artifact,
        expected_sha256=result.pdf.sha256,
        label="final translated PDF",
    )
    source_reference_pdf = collector.consume(
        result.source_reference_pdf.artifact,
        expected_sha256=result.source_reference_pdf.sha256,
        label="final source-reference PDF",
    )
    final_manifest_binding = collector.consume(
        result.manifest.artifact,
        expected_sha256=result.manifest.sha256,
        label="finalization manifest",
    )
    final_audit_binding = collector.consume(
        result.audit.artifact,
        expected_sha256=result.audit.sha256,
        label="whole/subset audit",
    )
    final_report = collector.consume(
        result.report.artifact,
        expected_sha256=result.report.sha256,
        label="finalization report",
    )
    try:
        final_audit = read_book_audit_artifact(root / final_audit_binding.artifact)
    except (OSError, ValueError) as error:
        _refuse(
            AcceptanceRefusalCode.AUDIT_MISSING,
            f"whole/subset audit is invalid: {error}",
        )
    if (
        final_audit.document_id != request.document_id
        or final_audit.status is not AuditStatus.PASS
        or final_audit.page_indexes != deliverables
        or final_audit.missing_pages
        or any(page.status is not AuditStatus.PASS for page in final_audit.pages)
    ):
        _refuse(
            AcceptanceRefusalCode.AUDIT_FAILED,
            "whole/subset audit or one deliverable page did not strictly pass",
        )
    for check in final_audit.checks:
        if check.blocking and check.status is not AuditStatus.PASS:
            _refuse(
                AcceptanceRefusalCode.AUDIT_FAILED,
                f"blocking final audit {check.name} did not pass",
            )
    searchability = _require_passing_check(
        final_audit.checks,
        "book_searchability",
        missing_code=AcceptanceRefusalCode.AUDIT_MISSING,
        failed_code=AcceptanceRefusalCode.SEARCHABILITY_FAILED,
    )
    visual = _require_passing_check(
        final_audit.checks,
        "book_visual_integrity",
        missing_code=AcceptanceRefusalCode.AUDIT_MISSING,
        failed_code=AcceptanceRefusalCode.VISUAL_AUDIT_FAILED,
    )
    if (
        final_audit.book_pdf is None
        or final_audit.book_pdf_sha256 is None
        or final_audit.source_reference_pdf is None
        or final_audit.source_reference_pdf_sha256 is None
    ):
        _refuse(
            AcceptanceRefusalCode.AUDIT_MISSING,
            "final audit lacks translated/reference PDF hashes",
        )
    audited_pdf = collector.consume(
        final_audit.book_pdf,
        expected_sha256=final_audit.book_pdf_sha256,
        label="audited translated PDF",
    )
    audited_reference = collector.consume(
        final_audit.source_reference_pdf,
        expected_sha256=final_audit.source_reference_pdf_sha256,
        label="audited source-reference PDF",
    )
    if audited_pdf != translated_pdf or audited_reference != source_reference_pdf:
        _refuse(
            AcceptanceRefusalCode.MANIFEST_MISMATCH,
            "audit PDF hashes differ from finalization output hashes",
        )

    if scope_kind == "whole_book":
        try:
            final_manifest = read_book_finalization_manifest(
                root / final_manifest_binding.artifact
            )
        except (OSError, ValueError) as error:
            _refuse(
                AcceptanceRefusalCode.MANIFEST_MISMATCH,
                f"whole-book finalization manifest is invalid: {error}",
            )
        if (
            final_manifest.status is not AuditStatus.PASS
            or final_manifest.document_id != request.document_id
            or final_manifest.request_sha256 != request.request_sha256()
            or final_manifest.input_sha256 != result.input_sha256
            or final_manifest.finalizer_config_sha256
            != request.finalizer.config_sha256()
            or final_manifest.page_indexes != deliverables
            or final_manifest.translated_pdf != result.pdf
            or final_manifest.source_reference_pdf != result.source_reference_pdf
            or final_manifest.audit != result.audit
            or final_manifest.report != result.report
        ):
            _refuse(
                AcceptanceRefusalCode.MANIFEST_MISMATCH,
                "whole-book manifest differs from the passing finalization",
            )
        expected_decision_sha = decision_binding.sha256
    else:
        assert subset_scope is not None
        try:
            final_manifest = read_subset_manifest(
                root / final_manifest_binding.artifact
            )
            subset_report = read_subset_report(root / final_report.artifact)
        except (OSError, ValueError) as error:
            _refuse(
                AcceptanceRefusalCode.MANIFEST_MISMATCH,
                f"subset manifest/report is invalid: {error}",
            )
        if (
            final_manifest.scope != subset_scope
            or final_manifest.scope_id != exact_scope_id
            or final_manifest.translated_pdf != translated_pdf.artifact
            or final_manifest.translated_pdf_sha256 != translated_pdf.sha256
            or final_manifest.source_reference_pdf != source_reference_pdf.artifact
            or final_manifest.source_reference_pdf_sha256 != source_reference_pdf.sha256
            or final_manifest.audit_json != final_audit_binding.artifact
            or final_manifest.audit_sha256 != final_audit_binding.sha256
            or subset_report.scope_id != exact_scope_id
            or subset_report.status is not AuditStatus.PASS
            or subset_report.page_indexes != deliverables
            or subset_report.manifest_sha256 != final_manifest_binding.sha256
            or subset_report.audit_sha256 != final_audit_binding.sha256
            or subset_report.blocking_checks
        ):
            _refuse(
                AcceptanceRefusalCode.MANIFEST_MISMATCH,
                "subset manifest/report differs from the passing finalization",
            )
        subset_decision = _subset_decision(binding.decision, deliverables)
        expected_decision_sha = hashlib.sha256(
            subset_decision.model_dump_json().encode("utf-8")
        ).hexdigest()
    if final_audit.decision_sha256 != expected_decision_sha:
        _refuse(
            AcceptanceRefusalCode.FINALIZATION_STALE,
            "final audit decision identity is stale",
        )

    repair = _repair_evidence(
        root,
        request,
        queue_binding,
        deliverables,
        prerequisites,
        collector,
    )
    page_roles = tuple(
        AcceptancePageRole(
            page_index=requirement.page_index,
            role=(
                "deliverable"
                if requirement.role is PageRole.DELIVERABLE
                else "context_prerequisite"
            ),
            selected_for_delivery=requirement.role is PageRole.DELIVERABLE,
        )
        for requirement in expected_spec.page_requirements
    )
    output_scope = AcceptanceOutputScopeEvidence(
        kind=scope_kind,
        scope_id=exact_scope_id,
        page_count=request.page_count,
        ordered_deliverable_pages=deliverables,
        prerequisite_pages=prerequisites,
        page_roles=page_roles,
        selected_output_roles=roles,
        run_spec_sha256=_canonical_sha256(expected_spec.model_dump(mode="json")),
        stage_config_sha256=_canonical_sha256(
            [item.model_dump(mode="json") for item in expected_spec.stage_configs]
        ),
        ledger_sha256=ledger_binding.sha256,
        finalizer_config_sha256=request.finalizer.config_sha256(),
        dependency_ledger_sha256=dependency_digest,
        proof_evidence_sha256=_canonical_sha256(
            [proof.model_dump(mode="json") for proof in proofs]
        ),
    )
    audit_evidence = AcceptanceAuditEvidence(
        page_audits=page_audits,
        final_audit=final_audit_binding,
        final_audit_evidence_sha256=_canonical_sha256(
            final_audit.model_dump(mode="json")
        ),
        searchability_evidence_sha256=_check_digest(searchability),
        visual_evidence_sha256=_check_digest(visual),
    )
    collector.verify_all()
    fields = {
        "document_id": request.document_id,
        "source_sha256": request.source_sha256,
        "run_request_sha256": request.request_sha256(),
        "document_manifest": document_manifest,
        "run_request": request_binding,
        "ledger": ledger_binding,
        "queue": queue_binding,
        "finalization_result": result_binding,
        "finalization_manifest": final_manifest_binding,
        "translated_pdf": translated_pdf,
        "source_reference_pdf": source_reference_pdf,
        "final_report": final_report,
        "output_scope": output_scope,
        "audit_evidence": audit_evidence,
        "repair": repair,
        "model_provenance": _model_provenance(request, request_binding),
        "blocking_p0_p1_findings": 0,
        "consumed_artifacts": collector.artifacts,
    }
    payload = {
        "schema_version": ACCEPTANCE_SCHEMA_VERSION,
        **{
            key: (
                value.model_dump(mode="json")
                if hasattr(value, "model_dump")
                else [item.model_dump(mode="json") for item in value]
                if isinstance(value, tuple)
                else value
            )
            for key, value in fields.items()
        },
    }
    snapshot = AcceptanceSnapshot(
        snapshot_sha256=_canonical_sha256(payload),
        **fields,
    )
    return snapshot, output_root


def _decision(
    *,
    reviewer: str,
    comment: str,
    selected_output_roles: tuple[OutputRole, ...],
    delivery_destination: str | None,
    external_destination_acknowledged: bool,
) -> AcceptanceDecision:
    fields = {
        "reviewer": reviewer,
        "decision": "approved",
        "comment": comment,
        "selected_output_roles": selected_output_roles,
        "delivery_destination": delivery_destination,
        "external_destination_acknowledged": external_destination_acknowledged,
    }
    return AcceptanceDecision(**fields, decision_sha256=_canonical_sha256(fields))


def _acceptance_root(output_root: Path) -> Path:
    return output_root / ACCEPTANCE_DIRECTORY_NAME / ACCEPTANCE_VERSION_DIRECTORY


def _transaction_relative_path(
    output_root: Path, transaction: AcceptanceTransaction
) -> Path:
    return (
        _acceptance_root(output_root)
        / ACCEPTANCE_TRANSACTION_DIRECTORY
        / f"v{transaction.version:06d}-{transaction.transaction_id}.json"
    )


def _ensure_acceptance_directory(
    root: Path, output_root: Path, *, create: bool
) -> Path:
    try:
        output_relative = output_root.relative_to(root)
    except ValueError:
        _refuse(
            AcceptanceRefusalCode.ACCEPTANCE_HISTORY_INVALID,
            "acceptance output scope escapes the run",
        )
    current = root
    for part in (
        *output_relative.parts,
        ACCEPTANCE_DIRECTORY_NAME,
        ACCEPTANCE_VERSION_DIRECTORY,
        ACCEPTANCE_TRANSACTION_DIRECTORY,
    ):
        current = current / part
        if current.exists():
            if current.is_symlink() or not current.is_dir():
                _refuse(
                    AcceptanceRefusalCode.ACCEPTANCE_HISTORY_INVALID,
                    "acceptance artifact directory contains a symlink or non-directory",
                )
        elif create:
            current.mkdir()
        else:
            break
    return _acceptance_root(output_root)


def acceptance_transaction_path(
    run_dir: str | Path, transaction: AcceptanceTransaction
) -> Path:
    """Return the canonical path encoded by one transaction's finalization scope."""

    root = resolve_run_dir(run_dir)
    result_path = root / transaction.snapshot.finalization_result.artifact
    return _transaction_relative_path(result_path.parent, transaction)


def read_acceptance_transaction(path: str | Path) -> AcceptanceTransaction:
    """Strictly read one bounded immutable acceptance transaction."""

    artifact = Path(path)
    _regular_acceptance_file(artifact, label="acceptance transaction", required=True)
    payload = _read_bounded(artifact, label="acceptance transaction")
    return AcceptanceTransaction.model_validate_json(payload)


def _transaction_bytes(transaction: AcceptanceTransaction) -> bytes:
    return (
        json.dumps(
            transaction.model_dump(mode="json"),
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def _write_immutable(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_symlink() or not path.is_file() or path.read_bytes() != payload:
            _refuse(
                AcceptanceRefusalCode.ACCEPTANCE_HISTORY_INVALID,
                "an immutable acceptance transaction path already has different bytes",
            )
        return
    temporary = path.parent / f".{path.name}.{os.getpid()}.tmp"
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(temporary, flags, 0o600)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as stream:
            descriptor = -1
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path, follow_symlinks=False)
        except FileExistsError:
            if path.is_symlink() or not path.is_file() or path.read_bytes() != payload:
                _refuse(
                    AcceptanceRefusalCode.ACCEPTANCE_HISTORY_INVALID,
                    "immutable acceptance transaction collision",
                )
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        temporary.unlink(missing_ok=True)


def _entry(
    root: Path, path: Path, transaction: AcceptanceTransaction
) -> AcceptanceIndexEntry:
    return AcceptanceIndexEntry(
        version=transaction.version,
        transaction_id=transaction.transaction_id,
        transaction=path.relative_to(root).as_posix(),
        transaction_sha256=sha256_file(path),
        snapshot_sha256=transaction.snapshot.snapshot_sha256,
        decision_sha256=transaction.decision.decision_sha256,
        accepted_at=transaction.accepted_at,
    )


def _read_index(path: Path) -> AcceptanceIndex:
    return AcceptanceIndex.model_validate_json(
        _read_bounded(path, label="acceptance index")
    )


def _read_latest(path: Path) -> AcceptanceLatest:
    return AcceptanceLatest.model_validate_json(
        _read_bounded(path, label="latest acceptance pointer")
    )


def _history(
    root: Path, output_root: Path
) -> tuple[tuple[AcceptanceTransaction, Path], ...]:
    acceptance_root = _ensure_acceptance_directory(root, output_root, create=False)
    transactions_dir = acceptance_root / ACCEPTANCE_TRANSACTION_DIRECTORY
    index_path = acceptance_root / ACCEPTANCE_INDEX_NAME
    latest_path = acceptance_root / ACCEPTANCE_LATEST_NAME
    index_exists = _regular_acceptance_file(
        index_path, label="acceptance index", required=False
    )
    latest_exists = _regular_acceptance_file(
        latest_path, label="latest acceptance pointer", required=False
    )
    try:
        transactions_mode = transactions_dir.lstat().st_mode
    except FileNotFoundError:
        if index_exists or latest_exists:
            _refuse(
                AcceptanceRefusalCode.ACCEPTANCE_HISTORY_INVALID,
                "acceptance pointer exists without immutable transaction history",
            )
        return ()
    except OSError as error:
        _refuse(
            AcceptanceRefusalCode.ACCEPTANCE_HISTORY_INVALID,
            f"acceptance transaction directory is unavailable: {error}",
        )
    if stat.S_ISLNK(transactions_mode) or not stat.S_ISDIR(transactions_mode):
        _refuse(
            AcceptanceRefusalCode.ACCEPTANCE_HISTORY_INVALID,
            "acceptance transaction directory is not a regular directory",
        )
    history: list[tuple[AcceptanceTransaction, Path]] = []
    for path in sorted(transactions_dir.iterdir()):
        if path.suffix != ".json":
            _refuse(
                AcceptanceRefusalCode.ACCEPTANCE_HISTORY_INVALID,
                "acceptance transaction directory contains an unexpected entry",
            )
        _regular_acceptance_file(
            path, label="acceptance history transaction", required=True
        )
        try:
            transaction = read_acceptance_transaction(path)
        except (OSError, ValueError) as error:
            _refuse(
                AcceptanceRefusalCode.ACCEPTANCE_HISTORY_INVALID,
                f"acceptance transaction is invalid: {error}",
            )
        expected = _transaction_relative_path(output_root, transaction)
        if path != expected:
            _refuse(
                AcceptanceRefusalCode.ACCEPTANCE_HISTORY_INVALID,
                "acceptance transaction filename does not match its identity",
            )
        history.append((transaction, path))
    history.sort(key=lambda item: item[0].version)
    if [item[0].version for item in history] != list(range(1, len(history) + 1)):
        _refuse(
            AcceptanceRefusalCode.ACCEPTANCE_HISTORY_INVALID,
            "acceptance transaction versions are not contiguous",
        )
    if index_exists:
        try:
            index = _read_index(index_path)
        except (OSError, ValueError) as error:
            _refuse(
                AcceptanceRefusalCode.ACCEPTANCE_HISTORY_INVALID,
                f"acceptance index is invalid: {error}",
            )
        expected_entries = tuple(_entry(root, path, tx) for tx, path in history)
        if index.entries != expected_entries:
            _refuse(
                AcceptanceRefusalCode.ACCEPTANCE_HISTORY_INVALID,
                "acceptance index differs from immutable transaction history",
            )
    return tuple(history)


def _latest_for(root: Path, output_root: Path) -> AcceptanceTransaction | None:
    history = _history(root, output_root)
    if not history:
        return None
    transaction, path = history[-1]
    latest_path = _acceptance_root(output_root) / ACCEPTANCE_LATEST_NAME
    _regular_acceptance_file(
        latest_path, label="latest acceptance pointer", required=True
    )
    try:
        latest = _read_latest(latest_path)
    except (OSError, ValueError) as error:
        _refuse(
            AcceptanceRefusalCode.ACCEPTANCE_HISTORY_INVALID,
            f"latest acceptance pointer is invalid: {error}",
        )
    entry = _entry(root, path, transaction)
    expected = AcceptanceLatest(
        version=entry.version,
        transaction_id=entry.transaction_id,
        transaction=entry.transaction,
        transaction_sha256=entry.transaction_sha256,
        snapshot_sha256=entry.snapshot_sha256,
        decision_sha256=entry.decision_sha256,
    )
    if latest != expected:
        _refuse(
            AcceptanceRefusalCode.ACCEPTANCE_HISTORY_INVALID,
            "latest acceptance pointer does not name the newest transaction",
        )
    return transaction


def _destination(
    root: Path,
    value: str | Path | None,
    *,
    acknowledged: bool,
) -> str | None:
    if value is None:
        if acknowledged:
            _refuse(
                AcceptanceRefusalCode.INVALID_DECISION,
                "external destination acknowledgement requires a destination",
            )
        return None
    resolved = Path(value).expanduser().resolve(strict=False)
    external = not resolved.is_relative_to(root)
    if external and not acknowledged:
        _refuse(
            AcceptanceRefusalCode.EXTERNAL_DESTINATION_UNACKNOWLEDGED,
            "an external delivery destination requires explicit acknowledgement",
        )
    return str(resolved) if external else resolved.relative_to(root).as_posix()


def acceptance_preflight(
    run_dir: str | Path,
    *,
    selected_pages: Sequence[int] | None = None,
    selected_output_roles: Sequence[OutputRole] = (
        "translated_pdf",
        "source_reference_pdf",
    ),
) -> AcceptancePreflight:
    """Build one read-only, hash-bound approval snapshot for browser review."""

    try:
        root = resolve_run_dir(run_dir)
        snapshot, _ = _prepare_snapshot(
            root,
            selected_pages=selected_pages,
            selected_output_roles=tuple(selected_output_roles),
        )
        return _preflight_from_snapshot(root, snapshot)
    except AcceptanceRefused:
        raise
    except (OSError, ValueError, RuntimeError) as error:
        _refuse(
            AcceptanceRefusalCode.PREREQUISITE_INVALID,
            f"approval preflight validation failed: {error}",
        )


def approve_run(
    run_dir: str | Path,
    *,
    reviewer: str,
    comment: str,
    selected_pages: Sequence[int] | None = None,
    selected_output_roles: Sequence[OutputRole] = (
        "translated_pdf",
        "source_reference_pdf",
    ),
    delivery_destination: str | Path | None = None,
    acknowledge_external_destination: bool = False,
    expected_preflight: AcceptancePreflight | Mapping[str, object] | None = None,
    clock: Clock = lambda: datetime.now(UTC),
) -> AcceptanceTransaction:
    """Append one acceptance after revalidating a strict passing finalization."""

    try:
        root = resolve_run_dir(run_dir)
    except (OSError, ValueError, RuntimeError) as error:
        _refuse(AcceptanceRefusalCode.RUN_UNAVAILABLE, str(error))
    if not reviewer.strip() or reviewer != reviewer.strip():
        _refuse(AcceptanceRefusalCode.INVALID_DECISION, "reviewer must be nonblank")
    if not comment.strip() or comment != comment.strip():
        _refuse(AcceptanceRefusalCode.INVALID_DECISION, "comment must be nonblank")
    roles = tuple(selected_output_roles)
    destination = _destination(
        root,
        delivery_destination,
        acknowledged=acknowledge_external_destination,
    )
    lock_parent = root.joinpath(*RUN_MUTATION_LOCK_RELATIVE_PATH.parent.parts)
    lock_parent_existed = lock_parent.exists()
    try:
        with run_mutation_lock(root, operation="approve-run"):
            snapshot, output_root = _prepare_snapshot(
                root,
                selected_pages=selected_pages,
                selected_output_roles=roles,
            )
            current_preflight = _preflight_from_snapshot(root, snapshot)
            if expected_preflight is not None:
                expected = (
                    expected_preflight
                    if isinstance(expected_preflight, AcceptancePreflight)
                    else AcceptancePreflight.model_validate(expected_preflight)
                )
                if expected != current_preflight:
                    _refuse(
                        AcceptanceRefusalCode.FINALIZATION_STALE,
                        "current acceptance snapshot differs from the reviewed preflight",
                    )
            decision = _decision(
                reviewer=reviewer,
                comment=comment,
                selected_output_roles=roles,
                delivery_destination=destination,
                external_destination_acknowledged=(
                    delivery_destination is not None
                    and acknowledge_external_destination
                ),
            )
            history = _history(root, output_root)
            if history:
                latest_transaction, latest_path = history[-1]
                if (
                    latest_transaction.snapshot == snapshot
                    and latest_transaction.decision == decision
                ):
                    acceptance_root = _acceptance_root(output_root)
                    entry = _entry(root, latest_path, latest_transaction)
                    index = AcceptanceIndex(
                        entries=tuple(_entry(root, path, tx) for tx, path in history)
                    )
                    atomic_write_json(acceptance_root / ACCEPTANCE_INDEX_NAME, index)
                    atomic_write_json(
                        acceptance_root / ACCEPTANCE_LATEST_NAME,
                        AcceptanceLatest(
                            version=entry.version,
                            transaction_id=entry.transaction_id,
                            transaction=entry.transaction,
                            transaction_sha256=entry.transaction_sha256,
                            snapshot_sha256=entry.snapshot_sha256,
                            decision_sha256=entry.decision_sha256,
                        ),
                    )
                    return latest_transaction
            version = len(history) + 1
            try:
                accepted_at = _aware(clock(), "acceptance timestamp")
            except ValueError as error:
                _refuse(AcceptanceRefusalCode.INVALID_DECISION, str(error))
            transaction_id = _canonical_sha256(
                {
                    "identity_version": ACCEPTANCE_IDENTITY_VERSION,
                    "schema_version": ACCEPTANCE_SCHEMA_VERSION,
                    "version": version,
                    "snapshot_sha256": snapshot.snapshot_sha256,
                    "decision_sha256": decision.decision_sha256,
                }
            )
            transaction = AcceptanceTransaction(
                version=version,
                transaction_id=transaction_id,
                accepted_at=accepted_at,
                snapshot=snapshot,
                decision=decision,
            )
            path = _transaction_relative_path(output_root, transaction)
            _ensure_acceptance_directory(root, output_root, create=True)
            _write_immutable(path, _transaction_bytes(transaction))
            persisted = read_acceptance_transaction(path)
            if persisted != transaction:
                _refuse(
                    AcceptanceRefusalCode.ACCEPTANCE_HISTORY_INVALID,
                    "immutable transaction changed while it was committed",
                )
            complete_history = (*history, (transaction, path))
            entries = tuple(
                _entry(root, item_path, tx) for tx, item_path in complete_history
            )
            acceptance_root = _acceptance_root(output_root)
            atomic_write_json(
                acceptance_root / ACCEPTANCE_INDEX_NAME,
                AcceptanceIndex(entries=entries),
            )
            latest = entries[-1]
            atomic_write_json(
                acceptance_root / ACCEPTANCE_LATEST_NAME,
                AcceptanceLatest(
                    version=latest.version,
                    transaction_id=latest.transaction_id,
                    transaction=latest.transaction,
                    transaction_sha256=latest.transaction_sha256,
                    snapshot_sha256=latest.snapshot_sha256,
                    decision_sha256=latest.decision_sha256,
                ),
            )
            return transaction
    except AcceptanceRefused:
        raise
    except RunMutationLockError as error:
        _refuse(AcceptanceRefusalCode.MUTATION_LOCKED, str(error))
    except (OSError, ValueError, RuntimeError) as error:
        _refuse(
            AcceptanceRefusalCode.PREREQUISITE_INVALID,
            f"acceptance prerequisite validation failed: {error}",
        )
    finally:
        if not lock_parent_existed:
            try:
                lock_parent.rmdir()
            except OSError:
                pass


def read_current_acceptance(run_dir: str | Path) -> AcceptanceTransaction:
    """Return only the latest acceptance for the exact current passing evidence."""

    try:
        root = resolve_run_dir(run_dir)
        snapshot, output_root = _prepare_snapshot(
            root,
            selected_pages=None,
            selected_output_roles=("translated_pdf", "source_reference_pdf"),
        )
        transaction = _latest_for(root, output_root)
        if transaction is not None and (
            transaction.snapshot.output_scope.selected_output_roles
            != snapshot.output_scope.selected_output_roles
        ):
            snapshot, exact_output_root = _prepare_snapshot(
                root,
                selected_pages=None,
                selected_output_roles=(
                    transaction.snapshot.output_scope.selected_output_roles
                ),
            )
            if exact_output_root != output_root:
                _refuse(
                    AcceptanceRefusalCode.ACCEPTANCE_NOT_CURRENT,
                    "latest acceptance resolves to another output scope",
                )
    except AcceptanceRefused:
        raise
    except (OSError, ValueError, RuntimeError) as error:
        _refuse(AcceptanceRefusalCode.ACCEPTANCE_HISTORY_INVALID, str(error))
    if transaction is None:
        _refuse(
            AcceptanceRefusalCode.ACCEPTANCE_NOT_FOUND,
            "the current finalization has no acceptance transaction",
        )
    if transaction.snapshot != snapshot:
        _refuse(
            AcceptanceRefusalCode.ACCEPTANCE_NOT_CURRENT,
            "latest acceptance does not bind the exact current evidence",
        )
    return transaction


def acceptance_applicability(run_dir: str | Path) -> AcceptanceApplicability:
    """Project strict current acceptance truth for a UI or final delivery gate."""

    try:
        return AcceptanceApplicability(
            applicable=True,
            transaction=read_current_acceptance(run_dir),
        )
    except AcceptanceRefused as error:
        return AcceptanceApplicability(
            applicable=False,
            code=error.code,
            detail=error.detail,
        )


def acceptance_summary(
    run_dir: str | Path, transaction: AcceptanceTransaction
) -> dict[str, object]:
    """Return the stable machine-readable CLI/API projection."""

    path = acceptance_transaction_path(run_dir, transaction)
    return {
        "status": "accepted",
        "schema_version": transaction.schema_version,
        "version": transaction.version,
        "transaction_id": transaction.transaction_id,
        "transaction": str(path),
        "transaction_sha256": sha256_file(path),
        "accepted_at": transaction.accepted_at.isoformat(),
        "reviewer": transaction.decision.reviewer,
        "decision": transaction.decision.decision,
        "scope": transaction.snapshot.output_scope.kind,
        "scope_id": transaction.snapshot.output_scope.scope_id,
        "deliverable_pages": [
            page + 1
            for page in transaction.snapshot.output_scope.ordered_deliverable_pages
        ],
        "selected_output_roles": list(
            transaction.snapshot.output_scope.selected_output_roles
        ),
        "snapshot_sha256": transaction.snapshot.snapshot_sha256,
        "translated_pdf": transaction.snapshot.translated_pdf.artifact,
        "translated_pdf_sha256": transaction.snapshot.translated_pdf.sha256,
        "source_reference_pdf": transaction.snapshot.source_reference_pdf.artifact,
        "source_reference_pdf_sha256": transaction.snapshot.source_reference_pdf.sha256,
    }


def export_accepted_pdf(
    run_dir: str | Path,
    *,
    destination: str | Path,
    expected_transaction_id: str,
    expected_pdf_sha256: str,
    acknowledge_external_destination: bool,
) -> AcceptanceExportResult:
    """Atomically copy only the current transaction-bound accepted PDF externally."""

    root = resolve_run_dir(run_dir)
    transaction = read_current_acceptance(root)
    if (
        transaction.transaction_id != expected_transaction_id
        or transaction.snapshot.translated_pdf.sha256 != expected_pdf_sha256
    ):
        _refuse(
            AcceptanceRefusalCode.ACCEPTANCE_NOT_CURRENT,
            "accepted export pins do not match the current immutable transaction",
        )
    if not acknowledge_external_destination:
        _refuse(
            AcceptanceRefusalCode.EXTERNAL_DESTINATION_UNACKNOWLEDGED,
            "external export requires explicit destination acknowledgement",
        )
    source = root / PurePosixPath(transaction.snapshot.translated_pdf.artifact)
    source_resolved = source.resolve(strict=True)
    if (
        not source_resolved.is_relative_to(root)
        or source.is_symlink()
        or not source_resolved.is_file()
        or sha256_file(source_resolved) != expected_pdf_sha256
    ):
        _refuse(
            AcceptanceRefusalCode.ARTIFACT_CHANGED,
            "transaction-bound accepted PDF is missing, linked, or stale",
        )
    target = Path(destination).expanduser()
    if not target.is_absolute():
        _refuse(
            AcceptanceRefusalCode.INVALID_DECISION,
            "external export destination must be an explicit absolute path",
        )
    parent = target.parent.resolve(strict=True)
    if not parent.is_dir() or parent.is_symlink() or parent.is_relative_to(root):
        _refuse(
            AcceptanceRefusalCode.INVALID_DECISION,
            "external export parent must be a real directory outside the run",
        )
    if target.is_symlink():
        _refuse(
            AcceptanceRefusalCode.INVALID_DECISION,
            "external export destination cannot be a symbolic link",
        )
    reused = False
    if target.exists():
        if not target.is_file() or sha256_file(target) != expected_pdf_sha256:
            _refuse(
                AcceptanceRefusalCode.INVALID_DECISION,
                "external export destination already exists with different bytes",
            )
        reused = True
    else:
        descriptor, temporary_name = tempfile.mkstemp(
            dir=parent, prefix=f".{target.name}.", suffix=".tmp"
        )
        temporary = Path(temporary_name)
        try:
            with (
                os.fdopen(descriptor, "wb") as output,
                source_resolved.open("rb") as input_file,
            ):
                while chunk := input_file.read(1024 * 1024):
                    output.write(chunk)
                output.flush()
                os.fsync(output.fileno())
            if sha256_file(temporary) != expected_pdf_sha256:
                _refuse(
                    AcceptanceRefusalCode.ARTIFACT_CHANGED,
                    "external export temporary copy failed hash verification",
                )
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    sidecar = target.with_name(f"{target.name}.acceptance.json")
    sidecar_payload = {
        "schema_version": 1,
        "transaction_id": transaction.transaction_id,
        "acceptance_version": transaction.version,
        "source_pdf_sha256": expected_pdf_sha256,
        "destination": str(target),
        "exported_sha256": sha256_file(target),
        "reused": reused,
    }
    descriptor, temporary_name = tempfile.mkstemp(
        dir=parent, prefix=f".{sidecar.name}.", suffix=".tmp"
    )
    temporary_sidecar = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(
                (
                    json.dumps(
                        sidecar_payload,
                        ensure_ascii=False,
                        indent=2,
                        sort_keys=True,
                    )
                    + "\n"
                ).encode("utf-8")
            )
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_sidecar, sidecar)
    finally:
        temporary_sidecar.unlink(missing_ok=True)
    return AcceptanceExportResult(
        **sidecar_payload,
        result_sidecar=str(sidecar),
    )


__all__ = [
    "ACCEPTANCE_IDENTITY_VERSION",
    "ACCEPTANCE_SCHEMA_VERSION",
    "AcceptanceApplicability",
    "AcceptanceArtifact",
    "AcceptanceAuditEvidence",
    "AcceptanceDecision",
    "AcceptanceExportResult",
    "AcceptanceIndex",
    "AcceptanceIndexEntry",
    "AcceptanceLatest",
    "AcceptanceModelProvenance",
    "AcceptanceOutputScopeEvidence",
    "AcceptancePageAuditEvidence",
    "AcceptancePageRole",
    "AcceptancePreflight",
    "AcceptanceRefusalCode",
    "AcceptanceRefused",
    "AcceptanceRepairEvidence",
    "AcceptanceSnapshot",
    "AcceptanceTransaction",
    "acceptance_applicability",
    "acceptance_preflight",
    "acceptance_summary",
    "acceptance_transaction_path",
    "approve_run",
    "export_accepted_pdf",
    "read_acceptance_transaction",
    "read_current_acceptance",
]
