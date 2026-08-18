# Architecture

## 1. Problem

The input is often an image-only Japanese PDF. The output must be an English facsimile, not a reflowed e-book:

- same pages and visual composition;
- diagrams and photographs unchanged;
- source Japanese removed from the visible page;
- English placed close enough to retain diagram meaning;
- searchable text; and
- traceable uncertainty and review.

This is document restoration plus technical translation. OCR, translation, inpainting, and PDF assembly are separate failure domains and must remain separately inspectable.

## 2. Goals

1. Process full-page scanned PDFs and mixed PDFs.
2. Preserve visual instruction semantics.
3. Produce technically faithful, natural English with consistent origami terminology.
4. Resume after interruption without repeating completed local or billable work.
5. Allow OCR and model backends to be compared without changing downstream stages.
6. Make every destructive image edit and every translation reviewable.
7. Prove that unwaived Japanese is absent from the rendered output within the limits of OCR-based auditing.
8. Keep the complete core path portable across macOS Apple Silicon and Linux x86_64, with CPU execution as the compatibility baseline.

## 3. Non-goals

- General desktop publishing or arbitrary PDF editing.
- Publishing/distributing copyrighted translations.
- Fully autonomous acceptance of low-confidence content.
- Reconstructing original fonts exactly.
- Supporting every document language before Japanese-to-English is reliable.
- A multi-user hosted service in the first release.

## 4. System shape

```mermaid
flowchart TD
    S[Immutable source PDF] --> P[Preflight]
    P --> R[Page extraction/render]
    R --> O1[OCR adapter A]
    R --> O2[OCR adapter B, benchmark/fallback]
    O1 --> N[Normalize regions]
    O2 --> N
    N --> G[Reading order and glossary]
    G --> T[Translation]
    T --> V[Semantic review]
    V --> Q{Review required?}
    Q -- yes --> H[Human decision artifact]
    H --> C[Text mask and cleanup]
    Q -- no --> C
    C --> Y[English typesetting]
    Y --> A[PDF assembly]
    A --> J1[Japanese residue audit]
    A --> J2[Visual integrity audit]
    A --> J3[PDF structure/searchability audit]
    J1 --> D{All gates pass?}
    J2 --> D
    J3 --> D
    D -- no --> H
    D -- yes --> E[English PDF + audit report]
```

## 5. Architectural decisions

### 5.1 Runtime portability is a core contract

The runtime is Python 3.12 managed with `uv`. The development profile is macOS Apple Silicon on an M5 Pro with 64 GB unified memory. The deployment profile is Fedora Linux on x86_64 with an AM5 Ryzen CPU and an AMD Radeon RX 9070 XT 16 GiB (`gfx1201`); the exact Fedora release, processor model, kernel, driver, and installed runtime remain unverified.

Every required stage has a CPU path. CUDA is never required. Metal/MPS and ROCm are optional accelerators selected only after a capability probe verifies the adapter, package build, model, runtime, and device together. Failure to verify acceleration must resolve to a documented, configured CPU path or an explicit unavailable-adapter result, never a silently selected wheel.

Environment detection records OS/kernel/architecture, Python and `uv`/lock state, CPU/GPU identity, available memory, requested and selected backend, probe outcome, runtime/package versions, and model-weight identity/checksum. `probe-platform` persists the host-level subset as a strict atomic report and runs `rocminfo` only when ROCm is explicitly requested. Detection observes the host; it does not install drivers, runtimes, optional frameworks, or weights, and a successful runtime probe does not establish adapter support.

See `docs/PORTABILITY.md` for the support matrix and evidence boundaries.

### 5.2 CLI before UI

The hard problems remain page understanding and faithful reconstruction. The CLI owns reproducible stage boundaries and batch execution. The Milestone 6 interactive surface was added only after the full-book review draft, queue, revisions, decisions, and audit contracts stabilized: `serve-run` projects those persisted artifacts into a local editor, and the same strict files remain authoritative. Unsaved browser form state is never accepted work.

### 5.3 Persist an intermediate document model

OCR output must not flow directly into prompts or rendering. Normalize it into versioned JSON. Translation and rendering consume the normalized schema, not backend-specific objects.

Benefits:

- OCR bakeoffs use the same translation/render path.
- Every page is inspectable without loading a model.
- API calls are reproducible and cacheable.
- Manual corrections survive backend changes.

### 5.4 Coordinates are normalized

Persist quadrilaterals and bounding boxes in page-relative coordinates from `0.0` to `1.0`, origin at the top-left. Store the source page pixel size and PDF page box separately. Adapters convert coordinates at boundaries.

This prevents a crop rendered at 300 DPI from silently shifting text in a 400 DPI output.

OCR polygons are normalized by dividing pixel boundaries by the full image
width and height. Raster mask adapters therefore multiply by those same full
dimensions and clamp only the inclusive `1.0` edge; using `width - 1` or
`height - 1` shifts reviewed cleanup pixels outside the approved audit mask.

### 5.5 Extract full-page scans when safe

If a page is a single image with a simple page transform, extract it without recompression and verify that it reproduces the PDF render. Otherwise render with a pinned PDFium version and explicit scale.

The local sample appears to use one full-page image per page, making lossless extraction worth implementing. Never assume all later books share that structure.

### 5.6 OCR is an adapter and a benchmark decision

Initial candidates:

- YomiToku for Japanese-specialized document OCR/layout;
- PaddleOCR/PP-StructureV3 for a permissively licensed broad document stack; and
- manga-ocr only as a crop-level fallback for difficult recognized regions.

The adapter returns text, polygons, confidence, orientation, reading-order hints, backend/runtime versions, effective profile toggles, and a stable post-load cache snapshot with byte-computed model checksums. The snapshot is reproducibility evidence, not a pre-download authenticity guarantee. The 2026-08-15 representative macOS CPU gate selected YomiToku lite as the provisional primary backend for this sample. PaddleOCR remains comparison evidence rather than a full-page fallback because its isolated seven-page run peaked at 42.36 GiB RSS. Candidate status remains platform-specific: neither backend has passed Linux, MPS, ROCm, or AMD GPU verification. Lazy imports and capability probes must preserve the CPU baseline or return an explicit unavailable-backend error.

### 5.7 Translation is page/step contextual

Each text-only prompt includes ordered regions, compact accepted glossary
bindings, and text from genuinely adjacent selected pages. Full glossary review
provenance remains in the local cache key but is not repeated in the provider
payload. The model returns one result per stable region ID; rendering never
relies on model-generated coordinates.

The package ships the 38 accepted entries from the first reviewed translation as
`origami-fukui-v1`. Importing a document writes a document-bound copy to
`glossary/accepted.json`; an existing run-local glossary is never replaced.
Bundled entries carry explicit `bundled_default` provenance and omit source-book
passages, source coordinates, applicability overrides, and unaccepted
candidates. A lower-level `translate-packet` call uses the same bundle when
`--glossary` is omitted. This removes a setup-only missing-glossary block without
turning the template into proof that its terms fit a new book: conflicts and
book-specific terminology remain review items.

Use an explicit OpenRouter model chosen by benchmark. The 2026-08-15 text-only
packet provisionally selected `z-ai/glm-5.2` for this sample; DeepSeek V4 Flash
failed the latency gate and V4 Pro failed the provider-rate gate. Do not use a
moving “auto” route because reproducibility matters. Require ZDR routing where
available and record requested/resolved model and provider.

Use minimal internal reasoning for translation and exclude reasoning text from
the response. Prompt version `origami-translation-v7` adds normalized source-box
and orientation hints to the immediate strict-schema contract so physically
small and vertical labels are translated compactly without dropping meaning.
It still requires short uncertainty reasons, exactly one result per requested
region, and an immediate stop after the final ID. The runtime rejects values
above the 128,000-token maximum advertised for `z-ai/glm-5.2`, but the default
per-request guard is 16,384 tokens for bounded page chunks. Length-limited
structured responses are split into smaller exact-region requests instead of
granting the model a book-scale completion.

Route eligible providers by throughput. An operator-reviewed dated endpoint
price ceiling is optional and enters request/cache identity; only an enabled
ceiling is sent as `provider.max_price`. Pinned model pricing supports
informational estimates and fallback cost accounting without silently becoming
a routing filter. Record the conservative estimate plus measured response cost
for every call. No total dollar ceiling rejects a request or halts a run.

Dense pages are split into source-ordered requests of at most 20 regions. Every
chunk retains the full page, neighboring-page, glossary, and preserve-token
context. A valid billed chunk is written atomically before later chunks run, so
resume never repeats recoverable billable work. The strict page artifact merges
all chunks in original region order and retains per-chunk provenance.

`run-book` uses `openai/gpt-5.6-terra` as a corrective translation fallback
only when the primary chunk returns invalid schema or an explicit
completion-length stop. HTTP, authentication, transport, rate-limit, and other
provider failures keep their normal retry/failure semantics. A successful
fallback retains the primary chunk path, request identity, and region boundary
so existing GLM chunks remain reusable; the chunk evidence records Terra's
actual provenance, usage, and cost. Terra's pinned 2026-08-16 routing ceiling is
$1 input and $6 output per million tokens. Low-level packet commands require an
explicit fallback selection.

`translate-packet` accepts bounded API concurrency from 1 to 128 and defaults
to one request. The 128-worker ceiling can dispatch every page of the 114-page
sample concurrently without allowing an unbounded thread count on larger
inputs. The workflow structurally validates and estimates every cache miss
before opening concurrent workers, persists successful page and chunk artifacts
independently, and leaves the final manifest in source-page order. A later
invocation reuses successful artifacts and dispatches only unresolved work.

#### 5.7.1 Vision uses controlled crops, never full pages

`benchmark-vision-crops` remains the explicit comparison command. It accepts an
OCR artifact, its same-page source image, one-based page number, and explicit
region IDs. The client generates bounded source/diagram crop pairs locally and
rejects full-page substitution. Each candidate pins the requested model,
provider, endpoint tag, UTC pricing snapshot, input/output/reasoning prices,
image-token accounting policy, and output-token parameter.

The optional `vision_correct` full-book stage is enabled by
`run-book --vision-corrective-config CONFIG.json`. The strict config pins its
candidate route, prices, ZDR setting, timeout, completion limit, and prompt
version. The stage queues only semantic-review blockers attributed to OCR
uncertainty, source meaning, or diagram-dependent interpretation. It sends one
confined region crop plus one adjacent-diagram crop, persists strict provenance
and alternatives, and caches successful calls independently. Vision output is
evidence for a second normal semantic review; it cannot directly overwrite a
revision or scorecard, and blocking visual uncertainty remains `needs_review`.

When that second semantic review exhausts the stage's bounded attempts because
the provider's response keeps failing strict validation, the page settles as
`needs_review` instead of failing the run. Its persisted stage evidence stays
bound to the reviewed translation, revision, and scorecard the corrective
attempt started from, and its ledger detail names the spent attempts and the
exact rejection, so the blocker is inspectable and the run's other pages
continue. A rejection is never accepted: nothing malformed reaches a revision,
and persisted-evidence invariants, transport, routing, and provider failures
remain failures.

Both paths estimate every uncached request and record measured response cost,
but no dollar ceiling rejects a request or halts a run. Their identities cover
the crop, prompt/schema, route/prices, privacy setting, and output policy.

ZDR remains the default. The persisted `zdr` toggle is the complete routing
choice: on restricts requests to ZDR endpoints; off allows regular provider
routing. The 2026-08-16 rights-cleared sample
benchmark explicitly used `--no-zdr` for all nine ambiguous crops. Its aggregate
report is
`runs/7d201977239a1e2f7cece383bf507c7b407c0025041c34435ef61c070db745b3/benchmarks/translation/report.json`:
65 unique attempts, 26 successes, 39 failures, and $0.04309195 actual network
cost. Gemini 3.7 Flash returned strict-schema evidence for 9/9 regions; Gemini
3.1 Flash Lite and Gemini 2.5 Flash produced additional usable crop evidence.
Qwen3-VL and GPT-5.6 Luna routes returned OpenRouter HTTP 404, which is
availability evidence only. These results do not establish page-level or
production model quality.

### 5.8 Review verifies, it does not merely rewrite

The review pass receives the source, draft, accepted glossary, and page context.
Its strict scorecard covers all requested region IDs exactly once across source
meaning, fold direction/type, reference points, layers/repetition/symmetry,
measurements/labels, terminology consistency, concise English, and safe region
length. Critical fold, reference, count, or measurement failures cannot be
accepted or revised; they remain `needs_review`. Corrections stay in a separate
request-hash-bound revision artifact with reviewer rationale.
Review prompt `origami-review-v3` applies the same layout hints, minimal excluded
reasoning policy, and immediate-output stop rule. Dense review pages use
source-ordered chunks of at most eight regions because every region returns all
eight criteria. Valid billed chunks are persisted before aggregation and then
merged into one exact page revision, reviewed translation, and scorecard.


The completed seven-page review partitions all 167 source regions exactly once:
130 accepted, 33 revised, 4 graphical `false_positive`, and 0 `needs_review`.
The nine crop-assisted decisions were independently re-audited with no decision
or English changes and no remaining blocker. This is sample-specific completion,
not permission to bypass review on later pages or books.

Escalate when:

- OCR confidence is below the configured threshold;
- OCR engines disagree materially;
- the source and diagram appear inconsistent;
- the reviewer changes fold type, direction, number, measurement, reference edge, layer count, or sequence;
- glossary terms conflict;
- the translation cannot fit safely; or
- Japanese residue remains after rendering.

### 5.9 Cleanup is mask-first and deterministic-first

Persist three artifacts independently:

1. source page;
2. source-text mask; and
3. cleaned page.

Mask glyphs/lines tightly. Select cleanup strategy per region:

1. sampled solid fill for a uniform background;
2. local texture/ruled-line reconstruction;
3. OpenCV-style deterministic inpainting for simple structure; and
4. an optional LaMa/IOPaint adapter only for complex residual regions.

Changes outside the approved mask plus a small feather margin are a failure. Generative inpainting must never be run over a whole diagram panel merely because it contains a label.

A reviewed decision may adjust that mask in exactly one direction at a time. A
cleanup override widens one region's erased mask; a cleanup exclusion preserves
exact source pixels inside the erased mask; a marker cleanup window re-enables
the base polygon mask inside one window of the padding that protects a detected
marker; and a supplemental cleanup box erases a small, nearby source-text
fragment whose English was merged into the named translated region. None
authorizes another or authorizes English text, and each is validated before any
pixel changes. See section 8.7.

LaMa/IOPaint compatibility with the target AMD GPU is unverified. An optional inpainting adapter must not pull a CUDA-only build into the core environment; it must pass a platform capability check, use an explicitly supported CPU path when configured, or report itself unavailable.

### 5.10 English is a vector overlay

The cleaned page is the visual background. English text is drawn as PDF text using embedded fonts, producing natural search/select behavior. Do not flatten accepted English into page pixels unless a viewer-compatibility fallback is explicitly requested.

Typesetting policy:

1. preserve the source anchor and alignment where practical;
2. wrap within a safe region that excludes protected diagram geometry;
3. prefer the glossary’s concise standard term;
4. reduce font size only to a configured readable minimum;
5. expand into verified empty space before shrinking below the minimum;
6. use a leader/callout only as a reviewable fallback; and
7. block the page rather than clip or overlap content.

### 5.11 Quality gates are deliverables

Every completed run emits machine-readable and HTML audit reports. A PDF without its manifest and audit is not a completed run.

### 5.12 The local editor is a persisted-artifact boundary

`dashboard.py` serves the editor and routes, `review_editor.py` builds the live
read/write projection, `review_decisions.py` owns exact finding decisions, and
`review_rerun.py` owns one-page reruns. The UI shows the persisted queue,
source/review-draft/proof panes, source fallback, region and crop evidence,
neighbor text, decision sheets, rerun plans, and refreshed queue counts. The
review draft is always labelled not accepted; when its page is absent, the pane
explicitly shows the canonical source image rather than implying translated
output.

Writes replace complete strict artifacts at fixed run-relative destinations:
`full-book/review/pXXXX.revisions.json`,
`full-book/book.decision.json`, `glossary/accepted.json`, and
`full-book/review-decisions.json`. Each request carries the SHA-256 digest the
editor read (or `null` for an absent destination). A changed digest returns a
conflict instead of overwriting newer work. Successful writes are atomic,
strictly re-read, and remain authoritative after the browser closes; exact
finding decisions also trigger a deterministic queue rebuild.

A finding decision is bound both to its canonical identity
(page/category/region/stage) and to the paths and SHA-256 digests of the evidence
that produced it. `confirmed` and unresolved OCR adjudications stay open.
`rejected`, `waived`, and an OCR adjudication that selects a reading suppress
only the exact matching finding. Changed or unhashed evidence reopens or keeps
the finding open. P0 integrity, identity, coverage, missing-artifact, and stage
failures can only be confirmed and must be fixed at their producer; editor
decisions never rewrite OCR, proof, audit, ledger, progress, source, or final PDF
artifacts.

The supported one-page plans are `apply_revision`, network `review`, `proof`,
`apply_revision+proof`, and `review+proof`. Applying a revision and network
review are mutually exclusive because both settle the reviewed translation.
Every request pins the queue, ledger, and all action inputs before mutation.
Network review is unavailable unless
`full-book/review/text-review.config.json` strictly names the document, review
model/routing identity, prompt, ZDR choice, output/request/concurrency bounds,
and pricing policy; no model, provider, or price policy is inferred. Each
attempt persists
`full-book/rerun/pXXXX.rerun.json` before work starts and records ordered action
transitions, input/output digests, resulting queue digest or rebuild error, and
`complete`, `needs_review`, or `failed` state. A proof-audit failure remains
`needs_review`, and a page rerun never finalizes the book.

The production finalizer remains separate and strict. `run-book` derives the
review queue for diagnosis, but finalization authority belongs to the canonical
full-book stage report: every configured stage for every selected source page
must be `complete`. It then requires every source page and applies the document
geometry, residue, visual-integrity, and searchability audits. A queue item may
explain or prioritize a stage failure, but cannot independently reject a
complete canonical run or substitute for a failed stage. Final audit and report
artifacts are persisted before a failing exit.

The editor is also a diagnostic surface. A reviewer may pause per-finding
adjudication, inspect a recurring pattern, and choose an upstream OCR,
translation, vision, or layout fix instead. That fix must regenerate its
affected persisted artifacts and queue entries normally; an observation in the
browser is not itself a decision or acceptance record.

Book browsing prefers the persisted rendered proof. If strict proof rendering
has no page artifact, the browser may compose a non-authoritative working
preview from the persisted source image, normalized OCR boxes, and best
available English. It must label that preview, distinguish unresolved regions,
and keep it out of every persisted stage, audit, and finalizer input. This
lets the reviewer see the most complete page possible without weakening the
production proof contract.

Corrective semantic review is bounded and convergent. The first pass applies a
structured correction as effective English while retaining `needs_review`; the
corrective stage reviews that effective English up to two more times. If a
`needs_review` outcome proposes exactly the English already present, the stale
error is resolved rather than carried forward forever. Length- or
schema-limited translation and review responses are bisected into smaller
exact-ID requests. Recoverable HTTP/provider failures may move to the configured
fallback model. Cost, usage, and latency are summed; one provider name is
preserved when stable, while a deterministic `mixed[...]` provider set records
routed subrequests that resolved differently.
Per-region review results retain their exact reviewer model. When one revision
file covers regions reviewed by different models, its page-level
`reviewer_model` is an explicit `mixed[...]` aggregate rather than a false
single-model attribution.
Secondary OCR disagreements remain P2 comparison evidence unless an actual
semantic, label, measurement, or diagram ambiguity creates a blocking stage
result.

Proof layout uses a deterministic retry ladder before returning `needs_review`.
Fit height comes from the actual Pillow glyph ink bounds for the registered PDF
font rather than the font's conservative global ascent/descent box. Compact
leading can reach 0.8 em only when each adjacent pair of actual glyph ink boxes
stays disjoint, with another 0.125-point clip guard; the PDF clip and
visual-integrity audit remain the final spill checks. The ladder then tries
baseline geometry, zero-padding fit, compact leading, orientation-aware
background-safe expansion, bounded 75–100% horizontal condensation at the
unchanged 6-point font-size floor, and a nearest
background-safe relocation within 36 points. Relocation is never used for an
exact reviewed replacement box and is recorded as
`placement_strategy: relocated` in proof evidence. Cleanup masks that overlap
are filled as deterministic connected components over the exact authorized
union, and placement collision checks apply to final replacement boxes rather
than rejecting overlapping source OCR boxes prematurely. Explicit marker tokens
retain saturation-first detection with a bounded in-region dark/local-contrast
fallback. Inferred markers keep the stricter original path and only consider
compact saturated components that overlap the source text row, so unrelated
red annotations elsewhere in the OCR box cannot be re-included as marker ink.

## 6. Intermediate data contract

Names are illustrative until implementation, but the semantics are required.

### 6.1 Document manifest

```json
{
  "schema_version": 1,
  "document_id": "sha256-prefix",
  "source_sha256": "...",
  "source_path": "...",
  "page_count": 114,
  "pdf_boxes": [{"page": 1, "width_pt": 595.0, "height_pt": 842.0}],
  "tool_versions": {},
  "config_hash": "...",
  "status": "running"
}
```

### 6.2 OCR region

```json
{
  "region_id": "p001-r0007",
  "page": 1,
  "polygon": [[0.10, 0.20], [0.70, 0.20], [0.70, 0.28], [0.10, 0.28]],
  "source_text": "...",
  "alternatives": [],
  "confidence": 0.97,
  "script": "ja",
  "orientation": "horizontal",
  "reading_order": 7,
  "region_kind": "heading",
  "backend": {"name": "...", "version": "..."},
  "status": "complete"
}
```

Polygons represent the text line/region geometry. If the OCR backend exposes character or word boxes, persist those as children so text masks can be tighter than paragraph boxes.

### 6.3 Translation result

```json
{
  "region_id": "p001-r0007",
  "source_text": "...",
  "english": "...",
  "glossary_terms": ["inside reverse fold"],
  "preserve_tokens": ["A", "B", "32 cm"],
  "confidence": "high",
  "ambiguities": [],
  "needs_review": false,
  "review_reason": null,
  "translator": {"model": "...", "provider": "...", "prompt_version": "..."},
  "review": {"status": "accepted", "model": "...", "findings": []}
}
```

The model response schema must reject missing/extra region IDs and unknown fields. Source text is echoed so the client can detect accidental region misalignment.

### 6.4 Region disposition

Every detected Japanese region ends in exactly one state:

- `translated` — removed and replaced with accepted English;
- `preserved` — intentionally retained with a waiver/reason;
- `false_positive` — reviewed evidence shows the OCR region is not Japanese text;
  preserve its source pixels exactly, generate no cleanup mask, and add no
  English overlay;
- `needs_review` — blocks final success; or
- `removed_without_replacement` — allowed only for a reviewed non-content mark.

There is no implicit “skipped” state.

## 7. Run directory

```text
runs/<document-id>/
  manifest.json
  config.snapshot.toml
  source.pdf
  full_book.ledger.json
  full_book.report.json
  progress.json
  glossary/
    accepted.json
  benchmarks/
    ocr/<dpi>dpi/<config-id>/
    translation/
      report.json
      <model-id>/
        pXXXX.translation.json
        packet.translation-manifest.json
        scorecards/
      vision-review-<benchmark-id>/
        pXXXX/
          crop-manifest.json
          benchmark.json
          crops/
          cache/
  pages/
    pXXXX/
      source.png
      render-reference.png
      ocr/<backend>.json
      regions.json
      crops/
      translation.draft.json
      translation.review.json
      source-text-mask.png
      cleaned.png
      typeset-preview.png
      audit.json
  packet/
    packet.translated.pdf
    packet.source-reference.pdf
    packet.audit.json
    packet.report.html
    progress.json
    pages/
      page-XXXX/
        proof.pdf
        proof.source.pdf
        proof.cleaned.png
        audit.json
  full-book/
    review-queue.json
    review-decisions.json
    book.decision.json
    review/
      text-review.config.json
      pXXXX.revisions.json
      pXXXX.reviewed.json
      pXXXX.scorecard.json
    review-draft/
      book.REVIEW-DRAFT.NOT-ACCEPTED.pdf
      book.REVIEW-DRAFT.NOT-ACCEPTED.manifest.json
    rerun/
      pXXXX.rerun.json
      pXXXX/semantic-review/
    pages/page-XXXX/
      proof.pdf
      audit.json
      page.evidence.json
    book.translated.pdf
    book.source-reference.pdf
    book.audit.json
    book.report.html
  output/
    translated.pdf
    audit.json
    review.html
```

This directory is generated/private and must not be committed.

## 8. Stage contracts

### 8.1 Preflight

Input: PDF path.

Output: immutable hash, page boxes, page structure profile, warnings.

Checks:

- encrypted/damaged PDF;
- page count and dimensions;
- existing text and images;
- likely full-page scans;
- rotation/crop transforms;
- available disk space and estimated image size; and
- execution environment and optional-backend capability probes.

### 8.2 Page extraction/render

Output one canonical source image per page plus a render reference. If direct extraction is used, compare it against a standard render to prove orientation, crop, and scaling are equivalent.

### 8.3 OCR/layout

Run one or more adapters. Persist raw output and normalized regions. Never overwrite one backend’s result with another. Region reconciliation must record provenance and disagreement.

### 8.4 Glossary

Process notation/reference pages and repeated phrases first. Glossary entries contain:

- Japanese term and normalized variants;
- accepted English;
- part of speech/usage;
- source region/page;
- status (`candidate`, `accepted`, `rejected`); and
- notes about diagram context.

Only accepted entries constrain translation. Candidate terms never silently become authoritative.

### 8.5 Translation

The two paths use strict, locally validated responses:

- **text batch:** ordered high-confidence OCR, with no image payload; and
- **controlled multimodal benchmark:** named low-confidence or
  diagram-dependent regions, using generated crop pairs only.

The vision path is not a general translation route and cannot accept a full
page. Cache identity includes every input that can change meaning or routing:
source/crop hash, region and prompt/schema versions, exact candidate endpoint and
dated prices, privacy mode, token policy, and output bound. Successful identical
requests are reused without a network call; failures remain evidence but are not
treated as successful cache entries.

### 8.6 Semantic review

Review all pages initially. Later, evidence may justify sampling high-confidence repeated patterns, but any changed term or low-confidence region remains mandatory.

### 8.7 Cleanup and typesetting

Cleanup consumes accepted region dispositions. Typesetting consumes only accepted English. Both emit previews before PDF assembly.

The proof PDF reuses the one-page source reference as its background. Cleanup is
embedded as a sparse, transparent overlay containing cleaned pixels only inside
approved cleanup masks, followed by searchable vector English.
Unchanged source pixels therefore retain their original compressed PDF streams
instead of being decoded, upscaled to 300 dpi, and losslessly re-encoded. The
full cleaned PNG remains a first-class audit artifact; compact PDF packaging
does not change the approved cleanup mask or audit geometry.

Reviewed geometry decisions are applied in this stage and validated before any
pixel changes:

- A **cleanup override** widens one region's erased mask. It must name a region
  that is actually translated, and an override that never applies is an error
  rather than a silent no-op.
- A **cleanup exclusion** preserves exact source pixels inside that erased mask
  and authorizes no text and no erasure. Each box must intersect the region's
  effective cleanup polygon, may extend past it by at most one antialiasing
  margin so the cleanup feather cannot nibble the protected ink, must not
  overlap another OCR region, and must not overlap another exclusion.
- A **marker cleanup window** re-enables the base polygon mask inside the
  padding that protects a marker inferred from this page's own source pixels,
  and authorizes no text, no wider mask, and no marker pixel. It is checked in
  exact image geometry: it must lie entirely inside the effective cleanup
  polygon, must reach that marker's padding, must restore at least one pixel the
  padding had removed, must never intersect the marker's own component pixels,
  and must never overlap a reviewed exclusion or another window.
- A **supplemental cleanup box** erases exact nearby source pixels whose meaning
  is already represented by the named translated region but whose pixels lie
  outside its OCR polygon. It must name a translated Japanese owner, stay within
  the bounded area and distance limits, and may overlap another OCR region only

  when that region was explicitly adjudicated as a non-standalone false positive.

A marker window therefore cannot reach a pixel the approved polygon did not
already own, and an exclusion cannot erase anything. Supplemental cleanup is
separately disclosed in the blocking correction-provenance audit. Each page
records which region IDs received an override, exclusion, marker window,
supplemental cleanup box, or other layout revision, so every applied change is
attributable to one reviewed reason.

### 8.8 Assembly

Preserve page count and page boxes. Embed fonts. Add document metadata that identifies the file as a private machine-assisted translation and records the source hash without embedding the source path.

### 8.9 Audit

Required audit families:

- **residue:** Unicode scan plus final-page Japanese OCR;
- **coverage:** one disposition per source region;
- **geometry:** clipping, bounds, overlap, minimum font size;
- **visual:** changes outside approved regions;
- **structure:** page count/order/boxes and readable PDF;
- **searchability:** extractable English text; and
- **reproducibility:** source/artifact hashes, Python/`uv` and lock state, OS/architecture/hardware, selected backend and probe result, package/runtime/model versions, config, warnings, fallbacks, and waivers.

For compact proofs, the visual-integrity baseline is the original one-page
source-reference PDF rasterized at the canonical page-image dimensions. This
avoids treating an extra ReportLab decode/re-encode cycle as source truth on
pages whose point dimensions do not map to an integer raster scale.

Post-clean OCR detections confined at least 80% to a source region already
reviewed as `false_positive` are recorded and excluded from residue blocking.
Partial overlaps and detections in every other preserved region remain blocking;
this prevents OCR hallucinations on photographed product labels from defeating
an explicit human-reviewed disposition.

The first visually accepted Milestone 3 sample is PDF page 13:
`runs/7d201977239a1e2f7cece383bf507c7b407c0025041c34435ef61c070db745b3/proofs/page-0013-v3/proof.pdf`
(SHA-256 `733f3fd5e467091a4e7e7e78782ae9f409b91f315c288d6583daebcc9951f503`),
with schema-4 evidence at
`runs/7d201977239a1e2f7cece383bf507c7b407c0025041c34435ef61c070db745b3/proofs/page-0013/audit.json`
(SHA-256 `49cab7b4b3029f40baff1734fb26a9505cc610d2aebd311669b3b0dca6d31aaf`).
All 10 blocking audit families pass. The proof has 22 placements and 38
dispositions, 6–14.5 pt fonts, four safe box expansions, two preserved embedded
markers, minimum contrast 5.1053:1, and no visual/protected overlap. The YomiToku
CPU audit processed 38 OCR regions in 4.675220125 seconds with zero Japanese
residue detections. Crop-specific visual QA judged it presentable.

The same architecture can protect mixed-content marker pixels independently of
the surrounding text mask; page 13 proves that capability for two markers. PDF
page 74 was blocked at that point because its load-bearing valley/mountain
micro-labels had no safe box or connector at the required minimum 6 pt. It was
unblocked only inside the reviewed packet, by three layout revisions that place
its English at exactly 6.0 pt; the minimum is neither waived nor shrunk, and the
accepted risk that a repositioned label reads against the wrong crease is
retained as a nonblocking review finding. Neither result makes every dense page
solvable.

The completed seven-page packet adds one aggregate audit layer above those page
audits. All 15 blocking packet checks pass in
`runs/7d201977239a1e2f7cece383bf507c7b407c0025041c34435ef61c070db745b3/packet/packet.audit.json`
(SHA-256 `2c622c62cbb913e27bf43093f299de4ae03f097da10101c3ed0810f7ca11dfd9`)
for `packet.translated.pdf`
(SHA-256 `3100474e952f29a84380f4defd4a844e0331dd721e3d1aaafbb608010c7592c9`)
and its same-order reference `packet.source-reference.pdf`
(SHA-256 `cbca39ef0c504908a161d80a7cd12f5e128abbb688821bac5a6736ff8836c8a5`).
The checks are: page set, inputs, correction provenance, residue waivers, page
proofs, region coverage, page geometry, visual integrity, raster residue,
readability, page boxes, page order, searchability, Unicode residue, and
reproducibility. They record source pages 1, 9, 10, 13, 74, 81, and 112 in
ascending order; 37 manual corrections covered by revision provenance; no
declared residue waiver; 167 dispositions over 167 detected regions; zero
post-clean raster residue and zero extractable Japanese Unicode; selectable
English on every assembled page; and unchanged hashes for the source, every page
input, and every proof PDF. The static review report is `packet.report.html`
(SHA-256 `4dad27d36dc7ac5678533ebafe0848b48ba618f8a5293bca6371cc93033691be`).

`render-packet` persists `packet/progress.json` atomically before page work,
before each page render, after each page result, and after the final packet
audit/report. The strict progress schema carries ordered page states
(`pending`, `running`, `complete`, `needs_review`, or `failed`), stage text,
timezone-aware timestamps, and only normalized relative artifact paths. It is
operational evidence for monitoring and interrupted-run diagnosis, not an
alternate success gate; `packet.audit.json` remains authoritative.

Milestone 5 adds a separate full-book boundary without weakening
`PacketBuildSpec`. `FullBookRunSpec` covers every zero-based source page, binds
each configured stage to an adapter ID and configuration SHA-256, and may select
a smaller execution subset for smoke runs while the durable ledger retains full
document coverage. Selected terminology/reference pages run as a prerequisite
batch before other selected pages.

`full_book.ledger.json` records each page-stage state, attempts, source/input
identity, configuration identity, output path, and output SHA-256.
`full_book.report.json` provides deterministic failure and review summaries;
root `progress.json` remains the dashboard projection. Resume reuses a completed
stage only when its identities and output bytes still match. Interrupted work is
retry-eligible, while failed work retries only when its worker explicitly marks
the failure transient. Ledger and progress writes are serialized and atomic even
when page workers run concurrently. Production adapters bind render, OCR,
translation, semantic review, bounded crop correction, proof, and the separate
document-finalization boundary. A deterministic persisted review queue blocks
accepted assembly on P0/P1 findings.

`build-review-draft` is a separate non-acceptance boundary. It assembles one
page for every source page, choosing a hash-verified accepted proof only when
the queue has no blocker for that page and otherwise using the immutable
source-render page. Its strict manifest records the selected path/hash,
geometry, blocked region IDs/categories, and `accepted=false`; PDF metadata and
the filename both say `REVIEW DRAFT / NOT ACCEPTED`. This artifact supports
human review without weakening the finalizer or pretending Japanese fallback
pages are translated.

The M5 Pro packet runtime is dominated by deterministic mask dilation, not OCR,
PDF rasterization, assembly, or model inference. A 575.323-second profile
attributed 522.253 seconds to 216 full-frame Pillow maximum filters. The same
Pillow operation over an exact support-bounded region preserves every output
pixel while reducing the accepted seven-page render from 552.06 to 36.78
seconds. GPU-specific code is not part of this stage.
This is aggregate evidence for one macOS CPU sample packet, not full-book or
production acceptance.

## 9. CLI boundaries

Implemented evidence-producing stage commands include:

```text
origami-pdf inspect SOURCE.pdf
origami-pdf benchmark-ocr SOURCE.pdf --pages ...
origami-pdf translate-page OCR.json ...
origami-pdf translate-packet OCR.json... ...
origami-pdf benchmark-vision-crops OCR.json SOURCE.png --page ... --region ... --candidate ... --no-zdr
origami-pdf apply-revisions TRANSLATION.json REVISIONS.json ...
origami-pdf render-page-proof SOURCE.pdf SOURCE.png OCR.json REVIEWED.json ...
origami-pdf render-packet SOURCE.pdf SPEC.json --output-dir ...
origami-pdf serve --run-root runs --port ...
origami-pdf serve-run RUN_DIR --port ...
origami-pdf run-book RUN_DIR ...
origami-pdf review-book RUN_DIR
origami-pdf build-review-draft RUN_DIR
```

`render-packet` is the packet boundary. Its strict spec names 6–10 unique source
pages in ascending document order and, per page, the exact source image, OCR,
reviewed translation, revision, scorecard, and optional post-clean OCR
artifacts; the spec also names one reviewer decision file carrying every layout
revision and residue waiver. The spec, the decision, and the source PDF must
agree on the same document ID, and the decision's page order must equal the
spec's. Output defaults inside the content-addressed run; writing elsewhere
requires `--allow-external-output`, and outputs may never overwrite an input.

Evidence is persisted before failure. The packet artifact and a static,
fully escaped HTML report with relative links to each page's source, cleaned
image, proof PDF, and audit are written on every run — including runs where a
page proof, the assembly, or a blocking check fails — and only then does the
command exit non-zero with the failing checks on stdout. A blocked or failed
packet is therefore as inspectable as a passing one.

`serve-run` is a separate, loopback-only editor over one selected run. It binds
only `127.0.0.1`, serves the dashboard plus defensive live JSON projections,
and exposes confined allow-listed artifacts or bounded in-memory PNG previews;
artifact HTML is never executed. `GET /api/review` and
`GET /api/review/pages/{zero-based-index}` project review state. Strict `PUT`
routes persist a page revision, book decision, glossary, or exact finding
decision; `POST /api/review/pages/{zero-based-index}/rerun` executes one
digest-pinned page plan. Malformed input is rejected, stale writes/reruns return
conflicts, and no decision authority lives in browser storage.

The dashboard refreshes persisted queue state after writes and reruns, but it is
not a second scheduler or finalizer. CLI orchestration retains the same stage
boundaries, content-hash resume behavior, P0/P1 queue gate, complete-page
requirement, and final document audits.

`serve` is the browser-first run-root entry point. It uses the same
`execute_book_run()` service as `run-book`; it is not a second pipeline. A raw,
bounded `application/pdf` upload is staged privately, hashed, imported through
the immutable content-addressed run contract, and given a baseline coverage
decision plus strict `full-book/run.request.json`. Pre-6.5 runs receive the
default-equivalent request once, with a visible warning, so their existing
ledger/report can be projected only when its exact stage spec still matches.
Run discovery also seeds the bundled, document-bound default glossary when
`glossary/accepted.json` is absent; it never replaces an existing run-local
glossary.

`RunRequest` binds document/page identity, `BookWorkflowConfig`,
`ProofRunConfig`, `FinalizerConfig`, per-stage context/output/reasoning
controls, model/pricing observations, and the bounded-crop upload toggle. The
versioned `utf8-byte-envelope-v1` planner bounds the complete canonical
context-bearing request envelope before dispatch. Provider-reported usage
remains measured evidence rather than permission to exceed that bound.

The server's bounded, credential-free OpenRouter catalog refresh is an
observation cache, not authority. It records only provider-reported context,
output, and reasoning fields; project-pinned prices remain authoritative, and
route/ZDR availability stays unknown unless endpoint evidence proves it.
Request saves discard browser-supplied snapshots and bind only selected models
from that server cache. Manual IDs remain usable with an unverified warning.
Catalog failures do not block local work or polling.

Corrective vision remains a separate stage toggle. Enabling it starts from the
configured template: `openai/gpt-5.6-terra` primary,
`google/gemini-3.7-flash` fallback, and `zdr=false`. The fallback is called only
for regions whose primary request fails. This is a user-selected route default,
not a new quality claim. The independent crop-upload toggle is the complete
permission control; no operator name or acknowledgement timestamp is required.

`RunCoordinator` persists document state in `full-book/run.job.json` and retry
decisions in `full-book/run.retry.json`. Request saves, start, and settlement
share the per-run coordinator/mutation boundary; active saves are rejected,
and settlement verifies request hash plus generation before it can replace job
state. Cooperative cancellation reaches both the outer page scheduler and
inner provider dispatch; already-submitted work settles, while no newly
observed work is submitted after stop. An inner cancellation restores the
latest settled entry exactly, including prior billable attempts, identities,
and errors. Restart reconciliation trusts only the request, exact ledger spec,
report, audit, and artifacts on disk. Missing credentials, observed route
unavailability, or a missing reviewed document-bound glossary are explicit
blocked states; permitted local stages remain reusable and network-stage
ledger entries stay pending.
Every start, resume, or explicit retry classifies the persisted ledger and
resets eligible `retryable`, `invalidated_config`, and `invalidated_upstream`
entries inside the same mutation boundary before background dispatch. A
`final_invariant` entry remains failed.

Progress usage is reconstructed only from identity-checked persisted
translation/review evidence. It separates request, prompt/input,
completion/output, reasoning, and total tokens. For each token component,
missing evidence makes that aggregate unknown instead of zero; cache hits and
recorded costs retain their exact manifest values.
While a job is active, elapsed time advances from the current invocation's
persisted start time and an injected clock; settled usage remains reconstructed
from fixed artifact evidence.

The run-root API serves packaged HTML/CSS/JavaScript, strict settings,
ledger-derived progress, bounded source thumbnails/page previews, the existing
run-scoped review routes, and confined artifacts. PDFium cache-miss rendering
is serialized at the adapter boundary so a contact sheet cannot fan out
unsafe concurrent renders; cached preview reads remain concurrent. Review
drafts are offered only with full source fallback, and the accepted PDF link is
projected only from a passing audit whose recorded PDF resolves inside the
content-addressed run. `serve-run` remains the direct single-run recovery
editor.
The workbench projects a prominent run-attention region from the same persisted
state: invocation generation, active stage/page, last update, live elapsed time,
and deduplicated exact page details with the page numbers they affect. Failed
and needs-review pages are both projected, so an invocation that degrades one
page to review rather than failing the job still explains every unsettled page
instead of reducing the run to its generic job message.
Each page projects the most severe outcome it still owes, and corrective vision
supersedes the revise review it was dispatched to settle, so an exhausted
corrective stage is reported with its own exact detail exactly once rather than
behind the milder review that provoked it.

## 10. Configuration

Configuration should separate:

- platform profile, requested execution backend, and CPU-fallback policy;
- environment/capability detection and model-memory ceilings;
- source/render settings;
- OCR adapters and thresholds;
- translation and reviewer models;
- OpenRouter privacy/provider requirements;
- glossary/prompt versions;
- cleanup strategy thresholds;
- font/readability constraints;
- audit thresholds; and
- concurrency bounds.

Secrets come only from environment variables or an OS key store. A config snapshot records secret names, never values.

## 11. Failure and recovery

- Write stage outputs atomically.
- Mark `running` work stale after process loss; never assume it completed.
- Reconcile API results by stable request/region ID, not array order.
- Preserve failed API payload metadata without storing page image bodies.
- A page may be retried independently.
- Changing an upstream artifact invalidates dependent stages by content hash.
- An indivisible translation or semantic-review request that cannot fit its
  configured context fails before dispatch and records the exact safe
  output-token ceiling, or says that the context limit itself must increase.
- Manual edits create a new persisted revision; they do not mutate model output history or imply page/book acceptance.

## 12. Security

PDF parsing and image decoders process untrusted content. Keep dependencies patched, avoid shell interpolation, enforce file-size/page-count limits, and use local temporary directories with restrictive permissions. The editor is intentionally fixed to `127.0.0.1`; run-relative path confinement, an artifact-type allow list, no-store state responses, a restrictive content-security policy, and no-referrer/same-origin headers reduce accidental scan disclosure. This is a private single-user local tool, not an authenticated multi-user service, and it must not be rebound or proxied to a network.

OpenRouter calls should:

- enforce ZDR by default while allowing the persisted per-run toggle to select
  regular routing;
- treat the current 114-page sample as explicitly authorized for relevant
  vision evidence, including non-ZDR routing, because the user has stated that
  the material is not private;
- send the smallest image that supplies the required context; the implemented
  adapters send named source/diagram crop pairs and never a full page or PDF;
- exclude source filenames and local paths;
- avoid plugins/tools;
- use bounded timeouts/retries; and
- redact image payloads and keys from logs.

## 13. Platform verification

The same core contract tests and representative-page smoke scenarios cover both target profiles. CPU-only runs execute with accelerator extras absent and verify source immutability, stable manifests, explicit unavailable/fallback behavior, page geometry, searchable text, audit results, and resume behavior. Optional MPS and ROCm runs are separate performance/capability checks; they do not replace the CPU gate.

Only the macOS M5 Pro/64 GB profile is executable in the current development environment. Linux x86_64 on the Fedora/AM5/RX 9070 XT host is a later hardware acceptance gate. AMD's ROCm 7.14.0 matrix identifies the GPU as `gfx1201`, but its supported OS list for that Radeon group omits Fedora. Before any ROCm claim, record the Fedora release, kernel, exact CPU, GPU, driver/runtime, package build, weights, precision, and measured host/device memory, then run the same representative-page path on-device. Nominal 16 GiB VRAM and a successful `rocminfo` call do not prove that an adapter supports the GPU.

Cross-platform acceptance requires equivalent persisted contracts and audit outcomes, not assumed byte-identical model output. Meaningful OCR, cleanup, or layout differences remain inspectable benchmark evidence.

## 14. Open decisions resolved by benchmark

- Whether Linux CPU retains YomiToku as the default and whether any bounded crop-level fallback improves tiny-label recall enough to justify its cost.
- Whether OCR ensembles improve recall enough to justify complexity.
- Direct page-image extraction versus controlled PDFium render for each input profile.
- Flat fill/OpenCV/LaMa thresholds for colored and ruled backgrounds.
- Default minimum font size and safe region expansion policy.
- Translation/reviewer model pair and whether vision is needed for every page or only escalations.

These are not design omissions. They are empirical decisions with acceptance tests in `docs/ROADMAP.md`.
