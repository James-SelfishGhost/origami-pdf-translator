# Final plan: browser-first automated review, repair, and acceptance

## Status

This document supersedes `plan_combined1.md`, `plan_combined2.md`, and
`plan_combined3.md`. It is an implementation plan only.

The accepted M5 Pro run remains complete and immutable. Pages 8, 13, 74, 81,
and 112 are historical Milestone 6.75 regression cases from the clean-room run,
not live defects in the accepted full-book artifact. New verification uses a
fresh run root or a copy of retained evidence; it never rewrites the accepted
run.

This milestone proves one local macOS M5 Pro workflow. It does not select a new
production model or establish Linux, Fedora, AMD, ROCm, broader-book, or
production-quality support.

## Plain-English glossary

- **Official files** (sometimes called *canonical artifacts*): the trusted saved
  JSON, images, and PDFs that the program uses to build and judge the result.
- **Artifact:** any saved output, such as an OCR file, model response, proof
  image, report, or PDF.
- **Hash or digest:** a fingerprint of a file. If one byte changes, its
  fingerprint changes. The program uses this to reject stale or mismatched work.
- **Proposal:** a suggested change from a model. It does nothing until normal
  program code checks and applies it.
- **Audit:** an automatic quality check, such as finding leftover Japanese,
  unreadably small text, damaged diagrams, or changed page sizes.
- **Finalizer:** the code that assembles the deliverable PDF and runs the last
  audits before it can be accepted.
- **Deliverable page:** a page the user asked to receive.
- **Prerequisite page:** an extra page used only to understand or review a
  deliverable page. It is not included in a requested-page PDF.
- **Persisted:** saved to disk so a restart can continue without repeating work.

## 1. Final decisions

| Question | Decision |
|---|---|
| Who may change the official files? | A model may suggest a fix. Normal program code must check that fix before changing any trusted JSON, image, or PDF used to build the deliverable. |
| Can a model waive a finding or accept its own repair? | No. Models cannot author waivers, weaken an audit, or mark output accepted. |
| Can unresolved semantic, proof-fit, residue, or `needs_review` findings be accepted in one broad confirmation? | No. The only accept-time waiver is the existing exact Japanese-residue waiver that the final PDF audit already understands. Semantic errors, proof-fit failures, and incomplete stages must be fixed. |
| How are advisories handled? | P2/P3 advisories may be acknowledged together, but acknowledgement does not change a blocking disposition or audit result. |
| When is an acceptance artifact written? | Only after the exact scoped or whole-book PDF passes its strict finalizer and audit with every in-effect exact waiver. |
| Do partial-page requests weaken whole-book acceptance? | No. Strengthen the whole-book finalizer so it verifies that its pages are exactly every source page. A separate subset finalizer handles requested pages. |
| Do prerequisite pages block a subset? | Only when their missing, changed, or invalid context evidence invalidates a deliverable. Prerequisite-only proof/layout findings do not block the subset because prerequisite-only pages are not proof-rendered. |
| Is price control removed? | No. Keep the current contract: disabled ceilings send no `provider.max_price`; an explicit reviewed ceiling remains supported and enters identity; unknown pricing still requires explicit `allow_unpriced_model` plus a custom policy; no total-dollar execution budget halts a run. |
| May a full source page be sent to a vision model? | Yes. The released product must let the user choose **No vision images**, **Crops only**, or **Crops + full pages** for each document. The current sample is already authorized for the broadest choice. Every other document can use it when its user selects that choice. |
| Does full-page vision replace YomiToku immediately? | No. It first produces benchmark evidence. It may become repair evidence after the evidence gate, and an OCR adapter only after the stronger OCR/layout gate. |

`plan_combined1.md` is the baseline for repair, finalization, and acceptance
semantics. The price-removal and broad exception-acceptance proposals in
`plan_combined2.md` and `plan_combined3.md` are rejected because they conflict
with the current documented contracts and the requirement that accepted PDFs
pass canonical audits.

## 2. Target user flow

1. Import a PDF and choose the whole book or an ordered requested-page subset.
2. Configure translation, meaning-review, repair-text, and repair-vision roles.
3. Choose the document's vision-upload setting:
   - **No vision images**;
   - **Crops only**; or
   - **Crops + full pages**.
4. Choose how an allowed vision model receives images:
   - crops only;
   - adaptive crops followed by a full page when needed; or
   - full pages for the explicit comparison command.
5. Click **Run** once.
6. Run render, OCR, translation, meaning review, optional corrective vision,
   proof, and page checks.
7. If a deliverable problem is repairable, enter a limited, restartable repair
   phase automatically.
8. Rebuild the review list after every finished repair cycle. Re-review changed
   text, rerender changed pages, and rerun unchanged checks.
9. Build the requested subset or whole book only when its official blockers
   clear.
10. Show the exact final PDF, source/final comparisons, costs, advisories, and
    every remaining blocker. A blocked run may show a clearly labelled working
    preview, never an accepted PDF.
11. Enable **Accept this PDF** only for a passing final file. Save an acceptance
    record tied to the file hashes, then expose the accepted download.
12. Keep the existing advanced editor as the fallback after limited repair is
    exhausted.

## 3. Non-negotiable invariants

- Source PDFs and the accepted existing run remain immutable.
- Once a run has an acceptance record, every canonical mutation endpoint refuses
  further edits to that run. Changing accepted work requires a new working run;
  the accepted PDF and its evidence remain byte-for-byte frozen.
- Page order, boxes, orientation, and aspect ratio remain unchanged within the
  chosen output scope.
- No cleanup operation changes pixels outside an approved text mask.
- Step numbers, Latin labels, measurements, arrows, creases, and diagram
  geometry remain protected.
- Every canonical source text region keeps a stable ID, normalized source
  coordinates, and exactly one disposition.
- Searchable English remains vector text.
- Strict schemas reject unknown fields. Malformed model output is never
  recovered with regex parsing.
- Critical text changes require a fresh independent semantic scorecard.
- Layout changes pass the existing 6 pt, contrast, protected-geometry,
  background, residue, and visual-integrity checks without lowered thresholds.
- Every request, response, billed failure, proposal, mutation, rerun, audit,
  waiver, finalizer result, and acceptance is persisted and digest-bound.
- Browser state is a projection only. Persisted run artifacts remain authority.
- Generated run and benchmark artifacts remain outside version control.

## 4. Full-page vision exploration

### 4.1 Vision upload setting

Replace the old crop-only boolean in `PrivacySettings` with one versioned,
per-document choice:

```text
vision_upload_scope: none | crops | crops_and_full_pages = none
```

Browser labels:

- `none` — **No vision images**;
- `crops` — **Crops only**;
- `crops_and_full_pages` — **Crops + full pages**.

Rules:

- Every imported document exposes this choice. Full-page support is a normal
  product feature, not a special build or sample-only option.
- The choice defaults to `none` and never carries to another document.
- Bump the run-request data version and keep a v1 reader. Migrate
  `allow_bounded_crop_uploads=false/true` to `none/crops`. When that field is
  absent, migrate `bounded_crop_upload_acknowledged=false/true` the same way.
  Preserve the current precedence: `allow_bounded_crop_uploads` wins when both
  are present. Remove `non_zdr_route_acknowledged`, `acknowledged_by`, and
  `acknowledged_at` before strict validation.
- V2 writes only `vision_upload_scope` and rejects a request containing both old
  and new permission fields.
- The current 114-page sample may save `crops_and_full_pages` based on the
  user's explicit authorization, including configured non-ZDR routes.
- A user may select `crops_and_full_pages` for any other document they are
  allowed to process.
- No user name or acknowledgement timestamp is stored.
- A full-page request uploads one rendered source page image, never the PDF or a
  multi-page payload.
- Base64 image data and full prompt bodies remain absent from logs.
- Record model, provider, endpoint, ZDR state, page/source identity, original and
  transmitted dimensions, scaling/encoding policy, image SHA-256, request
  identity, tokens, latency, and measured cost.

Add a separate execution setting:

```text
vision_input_mode: crops | adaptive | full_page_benchmark
```

Validation:

- `none` disables every vision image request;
- `crops` permits only crop inputs;
- `crops_and_full_pages` permits crops plus full pages when the selected
  execution mode allows them;
- `crops` stays the normal execution default;
- `adaptive` uses a full page only after a crop is insufficient or diagnosis
  identifies page-scale reading-order, missed-region, or geometry evidence; and
- `full_page_benchmark` is accepted only by the explicit comparison command,
  never by ordinary repair.

### 4.2 Page-image artifact

Add a strict page-image input artifact in `src/origami_pdf/translation/vision.py`
or a small stage-oriented `translation/page_vision.py`:

- `kind = "full_page"`;
- document ID, zero-based page index, and source-image SHA-256;
- source and transmitted pixel dimensions;
- complete-page pixel box and normalized page coordinates;
- deterministic scale and lossless encoding policy;
- image byte size and SHA-256;
- explicit route/privacy/token/cost provenance.

Keep the entire page frame. If the canonical image exceeds configured pixel or
byte bounds, deterministically downscale the whole page while preserving aspect
ratio; never crop it to satisfy the limit. Persist both the source-image and
transmitted-image hashes. A page that cannot meet the configured minimum input
resolution and maximum request size settles as unavailable instead of silently
using a crop.

### 4.3 Strict full-page observation schema

A model returns a `VisionPageObservation`, not canonical OCR:

- page and input-image identity;
- ordered observed regions;
- per-region observation ID;
- transcription and alternatives;
- normalized polygon with at most the existing OCR polygon limit;
- reading order;
- orientation/script classification;
- confidence and concise uncertainty reason;
- detected measurements, Latin labels, and standalone step numbers;
- strict request/model/provider/prompt/schema provenance.

Deterministic code reconciles observations to reviewed truth or canonical OCR by
polygon overlap and text evidence. Model-created observation IDs never replace
stable canonical source-region IDs. Unmatched observations and canonical OCR
regions become explicit benchmark or review findings.

### 4.4 Benchmark packet and outputs

Add an explicit `benchmark-vision-pages` workflow. Use PDF pages
**1, 8, 9, 10, 13, 29, 74, 81, and 112** from the currently authorized sample:

- pages 1/9/10/13/74/81/112 retain the representative-packet coverage;
- page 8 covers the missing `IN` preserve-token case;
- page 29 covers the known real Japanese paper-name OCR error.

Before scoring, write
`benchmarks/vision-pages/truth/manifest.json`. It names the authorized document,
the nine page/image hashes, exact transcriptions, normalized polygons, reading
order, protected tokens, truth schema/scoring versions, reviewer, review time,
and a hash for each page-truth file. Scoring refuses missing, duplicate, stale,
or wrong-image truth. Run every candidate on the identical rendered images and
request schema. Include at least the configured corrective-vision primary and
fallback; comparison never silently selects a winner.

Persist under:

```text
benchmarks/vision-pages/
  truth/manifest.json
  truth/pages/pXXXX.truth.json
  <dpi>dpi/<config-id>/
    manifest.json
    pages/pXXXX/<candidate>.observation.json
    pages/pXXXX/<candidate>.response.json
    pages/pXXXX/<candidate>.failed.json
    report.json
    gate.decision.json
```

`config-id` covers document/page/image identity, ordered candidates, prompts,
schema, privacy, image preparation, truth digests, and scoring policy. Volatile
latency and measured usage stay in results, not identity.

Report per candidate:

- strict-schema completion rate;
- region precision/recall/F1 at recorded polygon-IoU thresholds;
- task-weighted character error rate;
- reading-order accuracy;
- exact preservation of measurements, Latin labels, diagram references, and
  standalone step numbers;
- missed regions, false positives, and unmatched observations;
- page-8 `IN`, page-29 paper name, and page-112 diagram-marker outcomes;
- latency, tokens, measured cost, and cache reuse.

### 4.5 Two decision gates

`gate.decision.json` is the only file that enables later full-page use. It
records the benchmark config, truth, scoring-policy, and report hashes; the
person and timezone-aware time of review; and one result for every exact
candidate identity:

```text
model + provider + endpoint + prompt + response schema
+ image-preparation policy + privacy mode + pricing identity
```

Each result says `repair_evidence: pass | fail` and
`ocr_layout_adapter: pass | fail`, with the measured criteria and evidence
paths. Changing any identity input makes the gate inapplicable.

**Repair-evidence pass** requires that exact candidate to:

- produce schema-valid identity-matching results for all nine pages;
- correctly expose the page-8, page-29, and page-112 hard cases;
- introduce no critical measurement, label, step-number, or fold-direction
  contradiction in independent review;
- retain complete route, privacy, input, and cost records; and
- be approved as supporting evidence, not as self-validating truth.

**OCR/layout-adapter pass** additionally requires that exact candidate to:

- equal or exceed the selected YomiToku profile on task-weighted region recall
  and text accuracy against the same truth;
- lose no reviewed critical token;
- return usable normalized geometry and reading order on every page;
- mark uncertainty instead of silently discarding unreadable text; and
- pass the same OCR artifact, identity, resume, cost, and representative-page
  contracts as local OCR.

`RunRequest` validation and repair request identity must match a
`repair_evidence: pass` candidate exactly before `adaptive` may send a full
page. A primary or fallback that does not match stays crop-only. If only the
first gate passes, full-page vision remains optional repair evidence. If neither
gate passes, keep the benchmark and crop-only path. No result changes the
current OCR default or makes a production-quality claim by itself.

## 5. Output-scope contract

Make scheduled page roles authoritative:

- **Deliverable page:** explicitly requested, or every page for whole-book
  scope. It must complete every configured output stage through proof and page
  audit.
- **Context prerequisite:** added only to supply translation or review context.
  It runs through the last context-producing stage actually required by a
  deliverable and is not proof-rendered or assembled unless separately
  requested.

Persist a versioned per-page requirement map in the full-book run spec. Keep v1
spec readers. For every deliverable, also persist a dependency list containing
the prerequisite page, required stage, consumed artifact path, and SHA-256.
The same context builder that inserts reference or neighboring-page material
into translation/review requests creates this list; request and stage identity
hash every consumed dependency. For the pages-1–10 smoke request, the configured
reference policy explicitly creates prerequisite pages 13, 74, 81, and 112 and
names which deliverable requests consume each one. Changed or missing dependency
evidence invalidates only the affected deliverables.

Add a separate strict subset finalizer. First strengthen the whole-book
finalizer so it compares its ordered page indexes with
`0..source_page_count-1`; move any reusable scoped assembly/audit logic into a
private helper. Do not expose one optional scope argument that can weaken the
whole-book check.

```text
full-book/subsets/<scope-id>/
  subset.translated.pdf
  subset.manifest.json
  subset.audit.json
  subset.report.json
  acceptance.json
```

`scope-id` hashes the document, ordered requested pages, finalizer configuration,
proof paths and SHA-256 values, and every prerequisite artifact digest consumed
by translation, review, vision, or proof. The subset audit applies the same
relevant geometry, order, residue, visual-integrity, readability, searchability,
and reproducibility checks against the selected source pages.

Whole-book output keeps its existing paths and now enforces the all-source-page
requirement inside the finalizer itself.

## 6. Repair configuration and model roles

Add optional `repair: RepairConfig | None` to `BookWorkflowConfig`. Absence keeps
old requests readable and repair disabled.

Persist:

- `enabled`;
- repair-text model and optional fallback;
- repair-vision model and optional fallback;
- `origami-repair-text-v1`, `origami-repair-vision-v1`, and
  `origami-repair-layout-v1` prompt versions;
- separate context, output, timeout, and `ReasoningConfig` controls;
- `vision_input_mode`, bounded-crop settings, and page-image limits;
- `max_attempts_per_finding = 3`;
- `max_page_repair_cycles = 2`, configurable from 1 to 4;
- bounded repair API concurrency;
- repair schema/policy versions.

Extend `RunRequest.stage_models()` and model snapshots with `repair_text` and
`repair_vision`. Record observed text/image modalities without treating catalog
observations as route authority. A selected vision role with observed
`image_input=false` is invalid; unknown capability stays visibly unverified.

Retain the current pricing behavior. Repair calls use the same explicit
price-policy, unknown-price opt-in, measured-cost preference, and optional
reviewed ceiling contracts as other model stages.

## 7. Persisted repair artifacts

Store strict, versioned artifacts under:

```text
full-book/repair/
  session.json
  pages/p0008.repair.json
  proposals/p0008.c01.a01.proposal.json
  calls/<request-sha>.response.json
  calls/<request-sha>.failed.json
  vision/pages/p0008.<request-sha>.observation.json
```

`session.json` records document/request/config identity, initial and latest queue
digests, ordered deliverable/prerequisite pages, per-page record paths/digests,
usage/cost totals, cooperative-stop state, timezone-aware timestamps, and
`pending | running | complete | needs_review | failed`.

Each page record contains page role/identity, exact finding identities, cycle
and attempt history, proposal/call paths and digests, route/privacy/image
provenance, validation result, canonical artifacts changed, rerun record,
resulting audit/queue state, and an exact terminal reason.

Use page records so concurrent pages do not rewrite one large artifact. Update
the session index atomically after each settled transition.

## 8. Strict proposal union

`RepairProposal` contains exactly one action:

1. `translation_revision` — existing `TranslationRevisionEntry` payload.
2. `layout_revision` — existing `PacketLayoutRevision` fragment.
3. `request_vision_review` — named regions/findings and requested crop or
   permissioned full-page evidence; no canonical mutation.
4. `false_positive` — existing no-English `TranslationRevisionEntry` semantics.
5. `escalate` — exact unresolved issue and missing evidence.

Every proposal also records finding ID/priority, input and evidence digests,
normalized source geometry, image paths/digests, alternatives, concise rationale,
confidence, model/provider/prompt/reasoning identity, and
`proposed | applied | rejected_by_validation | superseded | escalated`.

A proposal is inert until deterministic validation succeeds. Models never emit
residue waivers, audit thresholds, acceptance decisions, or direct OCR edits.

Hash every routing- or meaning-relevant request input. Persist successful and
billed-invalid responses before aggregation. Restart never repeats an identical
settled request. A retry after strict-validation failure must have a new identity
because it includes exact validation feedback, a narrower region set, or a
changed fallback route.

## 9. Repair engine

Add `src/origami_pdf/book_repair.py` as one stage-oriented module.

### 9.1 Deterministic diagnosis

| Finding | Repair path |
|---|---|
| Semantic, confidence, ambiguity, preserve-token, or failed-criterion finding | Text proposal, optionally using existing vision evidence |
| OCR disagreement or suspected missed/misboxed text | Crop evidence first; permissioned full-page observation only in eligible adaptive mode; then false-positive/revision/escalation |
| Minimum font size, protected overlap, placement overlap, cleanup geometry | Layout proposal and/or concise-English text proposal |
| Japanese residue | Text, cleanup, or layout proposal; unresolved residue remains blocking unless an existing exact human waiver applies |
| Missing artifact, identity/integrity/coverage error, failed producer stage | Not model-repairable; fix producer |

Only deliverable findings enter blocking repair. A prerequisite is processed only
when it cannot supply valid context required by a deliverable.

### 9.2 Evidence packets

Send only evidence needed for named findings: stable source IDs, OCR and
alternatives, current English, preserve tokens, neighboring instructions,
glossary bindings, scorecard/vision findings, proof diagnostics, protected
polygons, marker windows, cleanup/replacement bounds, prior proposals, and the
smallest permitted image input that satisfies the selected mode.

### 9.3 Deterministic apply and verify

- Translation and false-positive proposals use existing revision validators and
  complete-file writers.
- Layout proposals use existing book-decision and geometry validators.
- All writes are atomic, mutation-locked, and expected-digest checked.
- Rejected proposals never partially mutate canonical artifacts.
- Canonical changes record `repair:<model>@<prompt-version>` plus the repair
  session digest.
- A model never reviews its own accepted correction. Fresh semantic review and
  unchanged audits remain independent gates.

### 9.4 Convergence

Stop a page when it passes, explicitly escalates, repeats a proposal digest,
leaves evidence/canonical output/audit outcome unchanged, reaches attempt/cycle
bounds, observes cooperative stop, or encounters a non-repairable producer
failure. Exhaustion settles as `needs_review` with all evidence and opens the
advanced editor. It never becomes accepted output.

## 10. Rerun v2

Upgrade `ReviewRerunRequest` and `ReviewRerunRecord` to schema version 2 while
retaining v1 readers.

Add:

- page-local `vision_correct`;
- repair-only ordered action sequences;
- `initiator: human | repair_session`;
- repair-session and proposal digests;
- exact crop/full-page observation input and output digests;
- explicit invalidation of superseded downstream artifacts.

Remove the blanket `BookStage.VISION_CORRECT` refusal only after fresh-evidence
semantics and tests exist.

Sequences:

```text
text:   apply_revision -> semantic_review -> optional vision_correct -> proof
layout: apply_book_decision -> proof
vision: vision_correct -> semantic_review -> optional text revision -> proof
```

A review after vision must consume the newly pinned vision evidence. Any upstream
English change invalidates stale vision evidence before proof.

Page reruns still do not finalize a PDF. Finalization is a separate idempotent
service called after queue settlement.

## 11. Finalization and acceptance

Extract whole-book finalization from the run worker into an idempotent service,
then add the separate subset finalizer.

The service:

1. rebuilds the queue;
2. validates scope and every consumed prerequisite digest;
3. requires all deliverable stages complete;
4. refuses open P0 findings and every blocking finding;
5. runs the strict scoped or whole-book finalizer;
6. persists PDF, manifest, audit, report, and digests before projecting success.

The approval surface may show a nonaccepted working preview while blocked.
Acceptance follows this table:

| Current result | Accept button | Can acceptance waive it? | Required action |
|---|---|---|---|
| P0 producer, identity, integrity, or coverage failure | Disabled | No | Fix and rerun the producer |
| Any stage `pending`, `running`, `failed`, or `needs_review` | Disabled | No | Complete or repair the stage |
| Critical semantic or preserve-token finding | Disabled | No | Revise and pass a fresh semantic review |
| Minimum font, overlap, cleanup, or other proof-fit failure | Disabled | No | Apply a valid text/layout repair and pass proof |
| Japanese residue eligible for the existing exact `PacketResidueWaiver` path | Enabled only after the exact evidence is displayed | Yes, only this finalizer-consumed waiver | Record the exact waiver and rerun the final audit |
| Queue-only `ReviewFindingDecision(action=WAIVED)` | Unchanged | No | This can hide a queue item but cannot make a PDF acceptable |
| P2/P3 advisory with every audit passing | Enabled | Acknowledgement only; no audit change | Record acknowledgement |
| All stages and audits pass | Enabled | Not needed | Verify hashes and write acceptance |

Acceptance performs one mutation-locked transaction:

1. verify expected PDF, report, audit, queue, and evidence hashes;
2. apply only an eligible exact `PacketResidueWaiver` and advisory
   acknowledgements;
3. rerun the finalizer;
4. verify the accepted PDF hash equals the displayed final PDF hash;
5. write acceptance only if every check passes;
6. make the acceptance record and referenced PDF immutable to all later repair,
   rerun, editor, finalizer, and acceptance endpoints.

Write whole-book acceptance to `full-book/acceptance.json`; write subset
acceptance inside its scope directory. Record document/request/scope identity,
ordered deliverable pages, PDF/manifest/audit/report/queue hashes, exact residue
waivers and evidence hashes, advisory acknowledgements, repair-session hash,
measured repair cost, optional note, and timezone-aware timestamp. Stale browser
evidence returns `409`. Any later canonical write to an accepted run also
returns `409` and tells the user to create a new working run.

## 12. Coordinator, API, and browser

Add only `repairing` as a saved active job state. There are two normal paths:

```text
no repair:    running -> complete | needs_review | failed
with repair:  running -> repairing -> complete | needs_review | failed
```

After ordinary stages or repair finish:

- a passing finalizer leaves the job `complete` and shows `approval_ready`;
- a normal blocking result leaves it `needs_review`, shows
  `approval_ready_with_exceptions`, and disables acceptance;
- if every remaining blocker is an exact residue finding eligible for
  `PacketResidueWaiver`, the job remains `needs_review` but
  `approval_ready_with_exceptions` enables acceptance after showing the exact
  evidence;
- accepting that residue records the waiver, reruns the finalizer, changes the
  job to `complete` only after it passes, then writes acceptance;
- an audit quality failure not eligible for that residue path leaves it
  `needs_review` with acceptance disabled;
- an I/O, JSON-format, identity, or finalizer service error leaves it `failed`.

`accepted` is shown only when the immutable acceptance file exists; it is not a
second job state. `POST /finalize` is a manual retry/diagnostic action. The
normal one-click Run path does not require it.

Add same-origin loopback routes:

| Method | Route | Behavior |
|---|---|---|
| `POST` | `/api/runs/{id}/repair` | Start/resume repair; `409` busy or accepted, `422` not configured |
| `GET` | `/api/runs/{id}/repair` | Project attempts, operations, terminal reasons, tokens, cache, and cost |
| `POST` | `/api/runs/{id}/finalize` | Manually retry the correct strict finalizer or return exact blockers |
| `GET` | `/api/runs/{id}/approval` | Project scope, final/working preview, blockers, residue-waiver eligibility, advisories, and hashes |
| `PUT` | `/api/runs/{id}/acceptance` | Validate expected hashes, apply only eligible residue waiver/advisories, finalize, and write acceptance |

Workbench changes:

- At `needs_review`, show **Repair** when configured, **Resume** when resumable,
  and **Open advanced review**.
- Show repair page/finding/cycle/attempt/model/operation/cache/token/cost state.
- Add source/final contact sheet and page pager for the exact output scope.
- Link every blocker and advisory to persisted evidence.
- Show full-page upload permission and actual per-call input mode plainly.
- Expose accepted download only when acceptance and passing audit agree on PDF
  digest.
- Keep keyboard access, non-color status, focus visibility, desktop/narrow-width
  layout, path confinement, and browser-state non-authority.

## 13. Ordered implementation slices

### Slice 1 — Permission and full-page benchmark contracts

Files:

- `src/origami_pdf/run_request.py`
- `src/origami_pdf/translation/vision.py`
- optional `src/origami_pdf/translation/page_vision.py`
- `src/origami_pdf/cli.py`
- versioned page-truth, scoring-policy, report, and gate-decision schemas
- targeted run-request and page-vision tests

Deliver:

- versioned product-wide vision-upload choice plus old-request migration;
- page-image, observation, and reviewed-truth schemas;
- deterministic whole-page preparation;
- `benchmark-vision-pages` with identity, cache, receipts, metrics, and report;
- strict `gate.decision.json` listing each exact eligible candidate.

Gate: run the nine-page benchmark and persist both decision outcomes before
ordinary repair can use full pages.

### Slice 2 — Output-scope contract

Files:

- `src/origami_pdf/full_book.py`
- `src/origami_pdf/book_workflow.py`
- `src/origami_pdf/book_service.py`
- `src/origami_pdf/rendering/book.py`
- translation and review context-request builders
- strict dependency/subset schemas and targeted tests

Deliver:

- v1 readers plus a versioned per-page stage-requirement map;
- exact deliverable-to-prerequisite dependency lists and consumed hashes;
- no proof scheduling for prerequisite-only pages;
- pure subset assembly/audit/manifest/report primitives and scope identity;
- an enforced all-source-pages whole-book finalizer boundary.

Gate: the saved pages-1–10 request names exactly how pages 13/74/81/112 are
used; prerequisite page 74/81 proof findings cannot block the subset; changing
one consumed context hash invalidates only dependent deliverables; whole-book
finalization rejects every incomplete or non-exact page set.

### Slice 3 — Repair configuration, roles, and artifacts

Files:

- `src/origami_pdf/book_workflow.py`
- `src/origami_pdf/run_request.py`
- `src/origami_pdf/model_catalog.py`
- new `src/origami_pdf/book_repair.py`
- targeted schema/model/cache tests

Deliver repair configuration, model-role binding, observed image capability,
session/page/proposal schemas, request identity, and success/billed-failure
receipts. Do not wire automatic mutations yet.

Gate: old requests load unchanged; repair requests round-trip; unverified image
capability stays a warning; invalid proposals cannot mutate files; current price
contracts remain intact.

### Slice 4 — Vision-capable rerun v2

File: `src/origami_pdf/review_rerun.py` and its tests.

Deliver v1 readers, v2 records, page-local vision, exact evidence binding,
initiator/session provenance, downstream invalidation, and repair-only sequences.

Gate: a vision-configured copied run can rerun one page with fresh evidence; a
changed vision or upstream digest is rejected; existing human reruns still work.

### Slice 5 — Text repair

Files: `book_repair.py`, translation/review adapters, and targeted tests.

Deliver strict text proposals, exact preserve-token validation feedback,
region-set bisection, configured fallback, revision application, independent
semantic re-review, proof rerun, and convergence.

Gate: the page-8 `IN` regression is automatically corrected and passes fresh
review/proof, or the slice remains open. Repeated invalid output terminates
without duplicate billing or canonical corruption.

### Slice 6 — Vision evidence in repair

Files: `book_repair.py`, corrective vision/page vision adapters, rerun integration,
and tests.

Deliver crop-first diagnosis and, only for an exact candidate listed
`repair_evidence: pass` in the matching gate-decision file, permissioned adaptive
full-page observation. Full-page output remains evidence for semantic review
and OCR reconciliation, not a direct canonical OCR rewrite.

Gate: page-112 diagram-marker evidence produces a validated false-positive
proposal and preserves pixels; stale, unpermitted, or nonmatching candidate
identity falls back to crops and cannot send a full page.

### Slice 7 — Layout repair

Files: `book_repair.py`, existing decision/typesetting/proof paths, and tests.

Deliver strict layout proposals, deterministic candidate validation,
concise-English handoff, proof rerun, and convergence.

Gate: copied page-74/page-81 regression evidence reaches a passing proof without
lowering 6 pt/contrast/protected-geometry floors, or remains a named blocking
escalation rather than false success.

### Slice 8 — Finalization service

Files:

- `src/origami_pdf/book_service.py`
- `src/origami_pdf/rendering/book.py`
- finalizer service tests

Build the idempotent whole-book/subset finalization service before the
controller calls it. Slice 2 supplies the pure scope, dependency, assembly, and
audit functions; this slice owns the saved PDF/manifest/audit/report transaction
and typed pass/block/failure result.

Gate: repeated calls with unchanged inputs reuse the exact result; whole-book
and subset boundaries stay separate; residue-eligible blockers are
distinguished from all other blockers; service failures cannot look like review
findings.

### Slice 9 — Repair orchestration

Files:

- `src/origami_pdf/run_coordinator.py`
- `src/origami_pdf/book_service.py`
- controller/service tests

Deliver automatic chaining, limited per-page work, atomic session updates,
queue rebuilds, cooperative stop, restart reconciliation, mutation locking,
usage/cost display, and the automatic Slice 8 finalizer call after ordinary
stages or repair finish. `POST /finalize` remains a manual retry only.

Gate: stopping and restarting mid-repair repeats no finished billable request;
the no-repair and repair paths both call finalization; pass, normal blocker,
residue-eligible blocker, audit failure, and service error reach the exact
states and button behavior defined in Section 12.

### Slice 10 — Acceptance

Files:

- `src/origami_pdf/book_service.py`
- new `src/origami_pdf/acceptance.py`
- `src/origami_pdf/web_app.py`
- targeted acceptance/API tests

Deliver the acceptance transaction and API, approval view, stale-evidence
checks, the acceptance truth table, exact residue-waiver handling, and the
shared post-acceptance mutation guard.

Gate: P0, `needs_review`, proof-fit, or unresolved meaning findings block
acceptance unless the only blocker is exact finalizer-consumed residue; a
queue-only `WAIVED` decision cannot enable acceptance; successful residue
acceptance reruns finalization before changing the job to `complete`; stale
evidence returns `409`; every mutation endpoint returns `409` after acceptance;
accepted PDFs remain searchable and hash-identical to the displayed final file.

### Slice 11 — Workbench UI

Files:

- `src/origami_pdf/web/app.js`
- `src/origami_pdf/web/index.html`
- existing packaged CSS as needed
- web endpoint/view tests

Deliver the `needs_review` action fix, repair progress, vision permission/input
mode, approval pager/contact sheet, evidence links, acceptance confirmation, and
accepted download.

Gate: desktop and 390 px Chromium workflows are keyboard-usable, have visible
focus and non-color status, show no horizontal overflow, and never enable accept
except for a passing file or the exact residue-only path.

### Slice 12 — Clean-room verification and documentation

Run targeted behavior checks once after integration, then the actual M5 Pro
browser scenarios below. Update `docs/ARCHITECTURE.md`, `docs/RESEARCH.md`,
`docs/ROADMAP.md`, and `docs/PORTABILITY.md` only with observed results.

Documentation must describe the product-wide per-document choice, the
comparison-first full-page policy, and “never upload a whole PDF.” New
documents default to **No vision images**, but every document may enable crops
or crops plus full pages.

## 14. Verification plan

### 14.1 Deterministic contract coverage

Cover:

- old crop-permission requests migrate to `none` or `crops` exactly;
- every document may save any supported upload choice without inheriting another
  document's choice;
- whole-page preparation never crops and records exact scaling/hash provenance;
- strict full-page observations reject wrong page/image identity, malformed
  polygons, missing regions, unknown fields, and oversized evidence;
- truth, scoring, report, and gate-decision identities are deterministic;
- adaptive dispatch matches an exact `repair_evidence: pass` candidate or stays
  crop-only;
- disabled price ceilings send no `provider.max_price`;
- explicit reviewed ceilings still send and enter identity;
- unknown pricing still requires explicit opt-in and custom policy;
- invalid repair proposals cannot change official files;
- preserve-token loss is rejected;
- critical text changes require fresh semantic review;
- stale vision evidence is rejected after upstream English changes;
- proposals cannot lower audit floors or cross protected geometry;
- repeated proposal/evidence/audit outcomes terminate;
- attempts/cycles terminate and preserve inspectable state;
- settled successful and billed-invalid calls are not repeated after restart;
- v1 run specs still load and v2 records exact stage requirements;
- every consumed prerequisite hash enters the dependent request identity;
- prerequisite proof findings do not block a subset;
- changed prerequisite context invalidates only dependent deliverables;
- whole-book finalization rejects a partial or reordered page set;
- finalizer outcomes map exactly to job state and approval projection;
- stale acceptance evidence returns `409`;
- P0 and canonical blocking states cannot be accepted;
- only exact `PacketResidueWaiver` evidence can waive residue at acceptance;
- a queue-only waived finding cannot enable acceptance;
- repair, rerun, editor, finalizer, and acceptance writes are rejected after
  acceptance; and
- accepted subset and whole-book PDFs are selectable/searchable.

### 14.2 Representative M5 Pro smoke

Use the real authorized 114-page sample in a fresh run root:

1. Run the nine-page full-page vision benchmark and save the comparison report.
2. Install the package into a fresh Python 3.12 environment with an empty run
   root.
3. Import the source and request PDF pages 1–10.
4. Confirm pages 13, 74, 81, and 112 are visibly labelled prerequisites.
5. Enable repair and the permitted vision mode selected by the benchmark gate.
6. Start only through browser controls.
7. Confirm page 8 automatically clears its `IN` blocker through a fresh
   scorecard and passing proof. If it does not, the milestone remains open.
8. Confirm prerequisite-only pages 74/81 are not proof-rendered and do not block
   the subset.
9. Preview the actual pages-1–10 subset and compare source/final pages 1, 8, and
   10.
10. Confirm acceptance stays disabled for any unresolved deliverable blocker.
11. Accept the passing subset and download the searchable PDF.
12. Restart the server during a separate repair attempt and verify no settled
    call is repeated.
13. Verify captured request metadata matches the selected crop/full-page mode,
    privacy state, model/provider route, and price policy without exposing image
    payloads.

Then, in copied evidence rather than the immutable accepted run:

- replay page 112 false-positive repair;
- replay page 74/81 layout validation;
- exercise whole-book finalization/acceptance projection against the retained
  passing 114-page artifacts without repeating billable stages.

### 14.3 Real browser verification

Drive Chromium through settings, Run-to-Repair transition, repair progress,
stop/restart/resume, advanced-review handoff, subset finalization, blocked
acceptance, stale acceptance conflict, successful acceptance, and accepted
download. Visually inspect the source/final comparison, full-page permission
warning, evidence links, focus indicators, narrow layout, and exact status text.

Linux CPU, Fedora browser behavior, AMD/ROCm, broader books, and any full-page
vision production-default claim remain later gates.

## 15. Completion criteria

The milestone is complete only when:

- the nine-page full-page vision report exists with explicit repair-evidence and
  OCR/layout decisions;
- one browser **Run** executes translation, review, bounded repair, rerendering,
  re-audit, and strict subset finalization without artifact editing;
- page 8's real preserve-token blocker clears automatically in the fresh-root
  workflow;
- repair survives stop/restart without repeating settled billable work;
- requested-page output excludes prerequisite-only pages and is not blocked by
  their proof work while retaining exact context dependencies;
- every crop or full-page upload is explicitly permitted and fully provenance
  bound;
- every model proposal is deterministically validated and independently
  re-reviewed or re-audited;
- the browser presents the exact scoped or whole-book deliverable and every
  blocker/advisory;
- no broad exception acceptance exists; accepted PDFs are projected only from
  passing persisted audits;
- accepted downloads agree with acceptance and audit digests;
- targeted contracts and real Chromium verification pass on the M5 Pro; and
- documentation records observed evidence and keeps all unpassed platform,
  model, and broader-quality claims open.
