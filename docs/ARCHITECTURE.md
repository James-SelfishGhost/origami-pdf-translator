# Architecture

## 1. What the tool must do

The input is usually a scanned Japanese PDF with no selectable text. The output
must look like the same book in English:

- keep the same pages and layout;
- leave diagrams and photographs unchanged;
- remove visible Japanese instructions;
- place English close to the matching diagram;
- make the English selectable and searchable; and
- show anything uncertain instead of hiding it.

OCR, translation, image cleanup, text placement, and PDF creation are separate
steps. Each step saves its own files so a failure can be found and fixed without
guessing.

## 2. Goals

1. Handle scanned PDFs and PDFs that mix scans with real text.
2. Keep the meaning of every diagram and instruction.
3. Write natural English with consistent origami terms.
4. Resume after interruption without repeating finished work or paid requests.
5. Compare OCR tools and models without rebuilding later steps.
6. Make every image edit and translation easy to review.
7. Check the finished pages for Japanese that should have been removed.
8. Run the required path on both Apple Silicon and Linux x86_64 CPUs.

## 3. Not included

- General PDF editing or desktop publishing.
- Publishing copyrighted translations.
- Letting the program accept uncertain content on its own.
- Recreating the exact original fonts.
- Adding more language pairs before Japanese-to-English works reliably.
- Building a hosted multi-user service.

## 4. System shape

```mermaid
flowchart TD
    S[Source PDF: never changed] --> P[Initial checks]
    P --> R[Extract or render pages]
    R --> O1[OCR tool A]
    R --> O2[OCR tool B for comparison]
    O1 --> N[Save text and boxes in one format]
    O2 --> N
    N --> G[Order the text and load origami terms]
    G --> T[Translate]
    T --> V[Check the meaning]
    V --> Q{Does a person need to review it?}
    Q -- yes --> H[Save the person's decision]
    H --> C[Remove Japanese text pixels]
    Q -- no --> C
    C --> Y[Place English text]
    Y --> A[Build the PDF]
    A --> J1[Check for leftover Japanese]
    A --> J2[Check that diagrams were not changed]
    A --> J3[Check page sizes and searchable text]
    J1 --> D{Did every required check pass?}
    J2 --> D
    J3 --> D
    D -- no --> H
    D -- yes --> E[English PDF and report]
```

## 5. Technical choices

### 5.1 Required runtime behavior

The program uses Python 3.12 and `uv`. Development happens on a 64 GB M5 Pro
Mac. The planned Linux computer uses Fedora, an AM5 Ryzen CPU, and a Radeon RX
9070 XT 16 GiB (`gfx1201`). Its exact Fedora version, CPU, kernel, driver, and
runtime have not been checked on the physical computer.

Every required step must run on CPU. CUDA is never required. Metal/MPS and ROCm
are optional. The program may use them only after the exact software, model,
driver, and device work together. If that check fails, use an explicitly
configured CPU path or say the optional component is unavailable. Never install
or select a CUDA package silently.

At the start of a run, save the operating system, Python/`uv` versions, lockfile
hash, CPU/GPU, memory, selected way of running, package versions, and model
weight hashes. `probe-platform` only reads and saves computer details. It does
not install drivers, runtimes, frameworks, or model weights. Seeing a GPU is not
proof that a specific OCR or image tool supports it.

See `docs/PORTABILITY.md` for the exact platform results and open checks.

### 5.2 Command line before browser

The command-line workflow owns the real processing steps. The browser calls the
same code and reads the same saved files; it is not a second pipeline. Unsaved
browser fields are never treated as completed or accepted work.

### 5.3 Save one common page-data format

OCR output is first converted to versioned JSON. Translation and rendering read
that common format instead of private objects from one OCR library.

Benefits:

- OCR bakeoffs use the same translation/render path.
- Every page is inspectable without loading a model.
- API calls are reproducible and cacheable.
- Manual corrections survive engine changes.

### 5.4 Coordinates are normalized

Save quadrilaterals and bounding boxes in page-relative coordinates from `0.0` to `1.0`, origin at the top-left. Store the source page pixel size and PDF page box separately. Integrations convert coordinates at boundaries.

This prevents a crop rendered at 300 DPI from silently shifting text in a 400 DPI output.

OCR polygons are normalized by dividing pixel boundaries by the full image
width and height. Raster mask integrations therefore multiply by those same full
dimensions and clamp only the inclusive `1.0` edge; using `width - 1` or
`height - 1` shifts reviewed cleanup pixels outside the approved audit mask.

### 5.5 Extract full-page scans when safe

If a page is a single image with a simple page transform, extract it without recompression and verify that it reproduces the PDF render. Otherwise render with a pinned PDFium version and explicit scale.

The local sample appears to use one full-page image per page, making lossless extraction worth implementing. Never assume all later books share that structure.

### 5.6 Choose OCR by comparing real pages

Initial candidates:

- YomiToku for Japanese-specialized document OCR/layout;
- PaddleOCR/PP-StructureV3 for a permissively licensed broad document stack; and
- manga-ocr only as a crop-level fallback for difficult recognized regions.

The integration returns text, polygons, confidence, orientation, reading-order hints, engine/runtime versions, effective setup toggles, and a stable post-load cache snapshot with byte-computed model checksums. The snapshot is reproducibility evidence, not a pre-download authenticity guarantee. The 2026-08-15 representative macOS CPU check selected YomiToku lite as the provisional primary engine for this sample. PaddleOCR remains comparison evidence rather than a full-page fallback because its isolated seven-page run peaked at 42.36 GiB RSS. Candidate status remains platform-specific: neither engine has passed Linux, MPS, ROCm, or AMD GPU verification. Lazy imports and compatibility checks must preserve the CPU baseline or return an explicit unavailable-engine error.

### 5.7 Translation is page/step contextual

Each text-only prompt includes ordered regions, compact accepted glossary
bindings, and text from genuinely adjacent selected pages. Full glossary review
source and version details remains in the local cache key but is not repeated in the provider
payload. The model returns one result per stable region ID; rendering never
relies on model-generated coordinates.

The package ships the 38 accepted entries from the first reviewed translation as
`origami-fukui-v1`. Importing a document writes a document-bound copy to
`glossary/accepted.json`; an existing run-local glossary is never replaced.
Bundled entries carry explicit `bundled_default` source and version details and omit source-book
passages, source coordinates, applicability overrides, and unaccepted
candidates. A lower-level `translate-packet` call uses the same bundle when
`--glossary` is omitted. This removes a setup-only missing-glossary block without
turning the template into proof that its terms fit a new book: conflicts and
book-specific terminology remain review items.

Use an explicit OpenRouter model chosen by benchmark. The 2026-08-15 text-only
packet provisionally selected `z-ai/glm-5.2` for this sample; DeepSeek V4 Flash
failed the latency check and V4 Pro failed the provider-rate check. Do not use a
moving “auto” route because reproducibility matters. Require ZDR routing where
available and record requested/resolved model and provider.

Use minimal internal reasoning for translation and exclude reasoning text from
the response. Prompt version `origami-translation-v7` adds normalized source-box
and orientation hints to the required JSON response format. This helps models
translate small and vertical labels compactly without dropping meaning.
It still requires short uncertainty reasons, exactly one result per requested
region, and an immediate stop after the final ID. The runtime rejects values
above the 128,000-token maximum advertised for `z-ai/glm-5.2`, but the default
per-request guard is 16,384 tokens for limited page chunks. Length-limited
structured responses are split into smaller exact-region requests instead of
granting the model a book-scale completion.

Send requests through the fastest eligible provider. The user may optionally
save a dated price ceiling; only an enabled ceiling is sent as
`provider.max_price`. Pinned model pricing supports
informational estimates and fallback cost accounting without silently becoming
a routing filter. Record the conservative estimate plus measured response cost
for every call. No total dollar ceiling rejects a request or halts a run.

Dense pages are split into source-ordered requests of at most 20 regions. Every
chunk retains the full page, neighboring-page, glossary, and preserve-token
context. A valid billed chunk is written atomically before later chunks run, so
resume never repeats recoverable billable work. The strict page file merges
all chunks in original region order and retains per-chunk source and version details.

`run-book` uses `openai/gpt-5.6-terra` as a corrective translation fallback
only when the primary chunk returns invalid JSON format or an explicit
completion-length stop. HTTP, authentication, transport, rate-limit, and other
provider failures keep their normal retry/failure semantics. A successful
fallback retains the primary chunk path, request identity, and region boundary
so existing GLM chunks remain reusable; the chunk evidence records Terra's
actual source and version details, usage, and cost. Terra's pinned 2026-08-16 routing ceiling is
$1 input and $6 output per million tokens. Low-level packet commands require an
explicit fallback selection.

`translate-packet` accepts limited API concurrency from 1 to 128 and defaults
to one request. The 128-worker ceiling can dispatch every page of the 114-page
sample concurrently without allowing an unbounded thread count on larger
inputs. The workflow structurally validates and estimates every cache miss
before opening concurrent workers, saves successful page and chunk files
independently, and leaves the final summary file in source-page order. A later
invocation reuses successful files and dispatches only unresolved work.

#### 5.7.1 Vision image permissions

The current code has one explicit comparison command,
`benchmark-vision-crops`. It takes an OCR file, the matching source-page image,
one page number, and named text regions. It creates a small text crop and a
nearby diagram crop. Each request records the exact model, provider, prices,
image-token rule, output limit, privacy setting, and image hashes.

The current `vision_correct` stage also sends crop pairs. It runs only for
translation questions caused by uncertain OCR, uncertain Japanese, or diagram
context. Vision output is supporting information for another normal translation
review. It cannot directly replace an official translation or mark itself
correct. Invalid output is saved for inspection and the page remains
`needs_review`.

On 2026-08-18, the user explicitly authorized both crops and individual
full-page images from the current 114-page sample on configured vision routes,
including non-ZDR routes. This does not authorize sending the PDF or a
multi-page payload. Existing saved requests still allow crops only because
full-page support has not been implemented.

The released product must offer the same capability for every imported
document. Its saved **Vision uploads** setting has three choices:

- **No vision images** (default);
- **Crops only**; or
- **Crops + full pages**.

The setting belongs to one document and never carries to another. Old
crop-permission requests migrate to **No vision images** or **Crops only**. A
user may select **Crops + full pages** for any document they are allowed to
process.

The planned `benchmark-vision-pages` path is defined in `plan_final.md`. It must:

- check the document's saved vision-upload choice;
- send one rendered source page image, never the PDF;
- keep the full page frame if it must resize the image;
- record the original and transmitted image sizes and hashes;
- compare exact model/provider settings on the same reviewed page truth; and
- save a decision file before any model may use full pages during normal repair.

A full-page result starts as supporting evidence, not official OCR. It may
become an optional OCR/layout engine only after it matches or beats the current
YomiToku setup on the reviewed page set without losing important labels,
measurements, steps, or geometry.

The 2026-08-16 crop benchmark used `--no-zdr` for nine ambiguous regions. Its
report is
`runs/7d201977239a1e2f7cece383bf507c7b407c0025041c34435ef61c070db745b3/benchmarks/translation/report.json`:
65 unique attempts, 26 successes, 39 failures, and $0.04309195 in measured
network cost. Gemini 3.7 Flash returned valid results for all nine regions.
Gemini 3.1 Flash Lite and Gemini 2.5 Flash also produced useful crop evidence.
Qwen3-VL and GPT-5.6 Luna returned HTTP 404. These crop results do not prove
full-page, full-book, or production quality.

### 5.8 Review verifies, it does not merely rewrite

The review pass receives the source, draft, accepted glossary, and page context.
Its strict scorecard covers all requested region IDs exactly once across source
meaning, fold direction/type, reference points, layers/repetition/symmetry,
measurements/labels, terminology consistency, concise English, and safe region
length. Critical fold, reference, count, or measurement failures cannot be
accepted or revised; they remain `needs_review`. Corrections stay in a separate
request-hash-bound revision file with reviewer rationale.
Review prompt `origami-review-v3` applies the same layout hints, minimal excluded
reasoning policy, and immediate-output stop rule. Dense review pages use
source-ordered chunks of at most eight regions because every region returns all
eight criteria. Valid billed chunks are saved before aggregation and then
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

Save three files independently:

1. source page;
2. source-text mask; and
3. cleaned page.

Mask glyphs/lines tightly. Select cleanup strategy per region:

1. sampled solid fill for a uniform background;
2. local texture/ruled-line reconstruction;
3. OpenCV-style deterministic inpainting for simple structure; and
4. an optional LaMa/IOPaint integration only for complex residual regions.

Changes outside the approved mask plus a small feather margin are a failure. Generative inpainting must never be run over a whole diagram panel merely because it contains a label.

A reviewed decision may adjust that mask in exactly one direction at a time. A
cleanup override widens one region's erased mask; a cleanup exclusion preserves
exact source pixels inside the erased mask; a marker cleanup window re-enables
the base polygon mask inside one window of the padding that protects a detected
marker; and a supplemental cleanup box erases a small, nearby source-text
fragment whose English was merged into the named translated region. None
authorizes another or authorizes English text, and each is validated before any
pixel changes. See section 8.7.

LaMa/IOPaint compatibility with the target AMD GPU is unverified. An optional inpainting integration must not pull a CUDA-only build into the core environment; it must pass a platform support check, use an explicitly supported CPU path when configured, or report itself unavailable.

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

### 5.11 Quality checks are deliverables

Every completed run emits machine-readable and HTML audit reports. A PDF without its summary file and audit is not a completed run.

### 5.12 The local editor is a saved-file boundary

`dashboard.py` serves the editor and routes, `review_editor.py` builds the live
read/write view, `review_decisions.py` owns exact finding decisions, and
`review_rerun.py` owns one-page reruns. The UI shows the saved review list,
source/review-draft/proof panes, source fallback, region and crop evidence,
neighbor text, decision sheets, rerun plans, and refreshed review list counts. The
review draft is always labelled not accepted; when its page is absent, the pane
explicitly shows the official source image rather than implying translated
output.

Writes replace complete strict files at fixed run-relative destinations:
`full-book/review/pXXXX.revisions.json`,
`full-book/book.decision.json`, `glossary/accepted.json`, and
`full-book/review-decisions.json`. Each request carries the SHA-256 hash the
editor read (or `null` for an absent destination). A changed hash returns a
conflict instead of overwriting newer work. Successful writes are all-or-nothing,
re-read after writing, and remain the files the program trusts after the browser closes; exact
finding decisions also trigger a deterministic review list rebuild.

A finding decision is bound both to its official identity
(page/category/region/stage) and to the paths and SHA-256 hashes of the evidence
that produced it. `confirmed` and unresolved OCR adjudications stay open.
`rejected`, `waived`, and an OCR adjudication that selects a reading suppress
only the exact matching finding. Changed or unhashed evidence reopens or keeps
the finding open. P0 integrity, identity, coverage, missing-file, and stage
failures can only be confirmed and must be fixed at their producer; editor
decisions never rewrite OCR, proof, audit, ledger, progress, source, or final PDF
files.

The supported one-page plans are `apply_revision`, network `review`, `proof`,
`apply_revision+proof`, and `review+proof`. Applying a revision and network
review are mutually exclusive because both settle the reviewed translation.
Every request pins the review list, ledger, and all action inputs before mutation.
Network review is unavailable unless
`full-book/review/text-review.config.json` strictly names the document, review
model/routing identity, prompt, ZDR choice, output/request/concurrency bounds,
and pricing policy; no model, provider, or price policy is inferred. Each
attempt saves
`full-book/rerun/pXXXX.rerun.json` before work starts and records ordered action
transitions, input/output hashes, resulting review list hash or rebuild error, and
`complete`, `needs_review`, or `failed` state. A proof-audit failure remains
`needs_review`, and a page rerun never finalizes the book.

The production final PDF checker remains separate and strict. `run-book` derives the
review review list for diagnosis, but finalization authority belongs to the official
full-book stage report: every configured stage for every selected source page
must be `complete`. It then requires every source page and applies the document
geometry, residue, visual-integrity, and searchability audits. A review list item may
explain or prioritize a stage failure, but cannot independently reject a
complete official run or substitute for a failed stage. Final audit and report
files are saved before a failing exit.

The editor is also a diagnostic surface. A reviewer may pause per-finding
adjudication, inspect a recurring pattern, and choose an upstream OCR,
translation, vision, or layout fix instead. That fix must regenerate its
affected saved files and review list entries normally; an observation in the
browser is not itself a decision or acceptance record.

Book browsing prefers the saved rendered proof. If strict proof rendering
has no page file, the browser may compose a clearly temporary working
preview from the saved source image, normalized OCR boxes, and best
available English. It must label that preview, distinguish unresolved regions,
and keep it out of every saved stage, audit, and final PDF checker input. This
lets the reviewer see the most complete page possible without weakening the
production proof rule.

Corrective meaning review is limited and convergent. The first pass applies a
structured correction as effective English while retaining `needs_review`; the
corrective stage reviews that effective English up to two more times. If a
`needs_review` outcome proposes exactly the English already present, the stale
error is resolved rather than carried forward forever. Translation or review
responses that are too long or invalid are retried with smaller exact-ID
requests. Recoverable HTTP/provider failures may move to the configured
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
background-safe expansion, limited 75–100% horizontal condensation at the
unchanged 6-point font-size floor, and a nearest
background-safe relocation within 36 points. Relocation is never used for an
exact reviewed replacement box and is recorded as
`placement_strategy: relocated` in proof evidence. Cleanup masks that overlap
are filled as deterministic connected components over the exact authorized
union, and placement collision checks apply to final replacement boxes rather
than rejecting overlapping source OCR boxes prematurely. Explicit marker tokens
retain saturation-first detection with a limited in-region dark/local-contrast
fallback. Inferred markers keep the stricter original path and only consider
compact saturated components that overlap the source text row, so unrelated
red annotations elsewhere in the OCR box cannot be re-included as marker ink.

## 6. Intermediate data rule

Names are illustrative until implementation, but the semantics are required.

### 6.1 Document summary file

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

Polygons represent the text line/region geometry. If the OCR engine exposes character or word boxes, save those as children so text masks can be tighter than paragraph boxes.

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

The model response JSON format must reject missing/extra region IDs and unknown fields. Source text is echoed so the client can detect accidental region misalignment.

### 6.4 Region status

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

## 8. Stage rules

### 8.1 Preflight

Input: PDF path.

Output: immutable hash, page boxes, page structure setup, warnings.

Checks:

- encrypted/damaged PDF;
- page count and dimensions;
- existing text and images;
- likely full-page scans;
- rotation/crop transforms;
- available disk space and estimated image size; and
- execution environment and optional-engine compatibility checks.

### 8.2 Page extraction/render

Output one official source image per page plus a render reference. If direct extraction is used, compare it against a standard render to prove orientation, crop, and scaling are equivalent.

### 8.3 OCR/layout

Run one or more integrations. Save raw output and normalized regions. Never overwrite one engine’s result with another. Region reconciliation must record source and version details and disagreement.

### 8.4 Glossary

Process notation/reference pages and repeated phrases first. Glossary entries contain:

- Japanese term and normalized variants;
- accepted English;
- part of speech/usage;
- source region/page;
- status (`candidate`, `accepted`, `rejected`); and
- notes about diagram context.

Only accepted entries affect translation. Candidate terms never become active silently.

### 8.5 Translation

The current code has two paths:

- **text batch:** ordered high-confidence OCR with no image; and
- **crop-vision comparison:** named uncertain or diagram-dependent regions
  using generated crop pairs.

The current crop-vision path cannot accept a full page. The planned
`benchmark-vision-pages` path is separate and may send one authorized page
image under the permission and comparison rules in section 5.7.1.

The cache key includes every input that can change the answer or provider:
source/image hash, region, prompt and JSON-format versions, exact model/provider,
dated prices, privacy mode, token settings, and output limit. An identical
successful request is reused without another network call. Failed responses are
saved but never treated as successful cache entries.

### 8.6 Meaning review

Review all pages initially. Later, evidence may justify sampling high-confidence repeated patterns, but any changed term or low-confidence region remains mandatory.

### 8.7 Cleanup and typesetting

Cleanup consumes accepted region statuses. Typesetting consumes only accepted English. Both emit previews before PDF assembly.

The proof PDF reuses the one-page source reference as its background. Cleanup is
embedded as a sparse, transparent overlay containing cleaned pixels only inside
approved cleanup masks, followed by searchable vector English.
Unchanged source pixels therefore retain their original compressed PDF streams
instead of being decoded, upscaled to 300 dpi, and losslessly re-encoded. The
full cleaned PNG remains a first-class audit file; compact PDF packaging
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
  the limited area and distance limits, and may overlap another OCR region only

  when that region was explicitly adjudicated as a non-standalone false positive.

A marker window therefore cannot reach a pixel the approved polygon did not
already own, and an exclusion cannot erase anything. Supplemental cleanup is
separately disclosed in the blocking correction-source and version details audit. Each page
records which region IDs received an override, exclusion, marker window,
supplemental cleanup box, or other layout revision, so every applied change is
attributable to one reviewed reason.

### 8.8 Assembly

Preserve page count and page boxes. Embed fonts. Add document metadata that identifies the file as a private machine-assisted translation and records the source hash without embedding the source path.

### 8.9 Audit

Required audit families:

- **residue:** Unicode scan plus final-page Japanese OCR;
- **coverage:** one status per source region;
- **geometry:** clipping, bounds, overlap, minimum font size;
- **visual:** changes outside approved regions;
- **structure:** page count/order/boxes and readable PDF;
- **searchability:** extractable English text; and
- **reproducibility:** source/file hashes, Python/`uv` and lock state, OS/architecture/hardware, selected engine and probe result, package/runtime/model versions, config, warnings, fallbacks, and waivers.

For compact proofs, the visual-integrity baseline is the original one-page
source-reference PDF rasterized at the official page-image dimensions. This
avoids treating an extra ReportLab decode/re-encode cycle as source truth on
pages whose point dimensions do not map to an integer raster scale.

Post-clean OCR detections confined at least 80% to a source region already
reviewed as `false_positive` are recorded and excluded from residue blocking.
Partial overlaps and detections in every other preserved region remain blocking;
this prevents OCR hallucinations on photographed product labels from defeating
an explicit human-reviewed status.

The first visually accepted Milestone 3 sample is PDF page 13:
`runs/7d201977239a1e2f7cece383bf507c7b407c0025041c34435ef61c070db745b3/proofs/page-0013-v3/proof.pdf`
(SHA-256 `733f3fd5e467091a4e7e7e78782ae9f409b91f315c288d6583daebcc9951f503`),
with version-4 evidence at
`runs/7d201977239a1e2f7cece383bf507c7b407c0025041c34435ef61c070db745b3/proofs/page-0013/audit.json`
(SHA-256 `49cab7b4b3029f40baff1734fb26a9505cc610d2aebd311669b3b0dca6d31aaf`).
All 10 blocking audit families pass. The proof has 22 placements and 38
statuses, 6–14.5 pt fonts, four safe box expansions, two preserved embedded
markers, minimum contrast 5.1053:1, and no visual/protected overlap. The YomiToku
CPU audit processed 38 OCR regions in 4.675220125 seconds with zero Japanese
residue detections. Crop-specific visual QA judged it presentable.

The same architecture can protect mixed-content marker pixels independently of
the surrounding text mask; page 13 proves that support for two markers. PDF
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
The checks are: page set, inputs, correction source and version details, residue waivers, page
proofs, region coverage, page geometry, visual integrity, raster residue,
readability, page boxes, page order, searchability, Unicode residue, and
reproducibility. They record source pages 1, 9, 10, 13, 74, 81, and 112 in
ascending order; 37 manual corrections covered by revision source and version details; no
declared residue waiver; 167 statuses over 167 detected regions; zero
post-clean raster residue and zero extractable Japanese Unicode; selectable
English on every assembled page; and unchanged hashes for the source, every page
input, and every proof PDF. The static review report is `packet.report.html`
(SHA-256 `4dad27d36dc7ac5678533ebafe0848b48ba618f8a5293bca6371cc93033691be`).

`render-packet` saves `packet/progress.json` atomically before page work,
before each page render, after each page result, and after the final packet
audit/report. The strict progress JSON format carries ordered page states
(`pending`, `running`, `complete`, `needs_review`, or `failed`), stage text,
timezone-aware timestamps, and only normalized relative file paths. It is
operational evidence for monitoring and interrupted-run diagnosis, not an
alternate success check; `packet.audit.json` remains the file used to decide pass or fail.

Milestone 5 adds a separate full-book boundary without weakening
`PacketBuildSpec`. `FullBookRunSpec` covers every zero-based source page, binds
each configured stage to an integration ID and configuration SHA-256, and may select
a smaller execution subset for smoke runs while the durable ledger retains full
document coverage. Selected terminology/reference pages run as a prerequisite
batch before other selected pages.

`full_book.ledger.json` records each page-stage state, attempts, source/input
identity, configuration identity, output path, and output SHA-256.
`full_book.report.json` provides deterministic failure and review summaries;
root `progress.json` remains the dashboard view. Resume reuses a completed
stage only when its identities and output bytes still match. Interrupted work is
retry-eligible, while failed work retries only when its worker explicitly marks
the failure transient. Ledger and progress writes are serialized and all-or-nothing even
when page workers run concurrently. Production integrations bind render, OCR,
translation, meaning review, limited crop correction, proof, and the separate
document-finalization boundary. A deterministic saved review review list blocks
accepted assembly on P0/P1 findings.

Milestone 6.8 adds a strict repair and acceptance layer above the same ledger.
`RunRequest` version 2 binds an exact whole/subset output scope, dependency
edges, per-document vision-upload scope, and optional `RepairConfig`. Context
prerequisite pages may produce consumed stage evidence but are never deliverable
pages and never satisfy output completeness by themselves.

Repair is proposal-first. Text, crop-vision, and layout calls persist
content-addressed success or billed-failure receipts before canonical mutation.
Every applied proposal revalidates the current document, run request, repair
config, source request, evidence hashes, preserve tokens, geometry, and attempt
identity. Exact reruns follow the supported stage sequence; no-op, unchanged
finding set, repeated proof hash, attempt cap, cycle cap, and cooperative stop
all settle as explicit states. Vision never mutates OCR truth.

`book_repair_coordinator.py` orders context prerequisites before their dependent
deliverables, rebuilds the canonical queue after each settled attempt, and
invokes strict whole/subset finalization only after repair settles.
`book_acceptance.py` then revalidates the exact current finalization, ledger,
queue, PDFs, audits, repair summary, and every consumed hash under the run
mutation lock. Acceptance is immutable and freezes upstream writes. External
delivery is a separate acknowledged, atomic, hash-verified copy of the
transaction-bound PDF.

The 2026-08-18 full-page benchmark saved fail decisions for both tested exact
candidates. Full-page observations therefore cannot enter normal repair.
The production vision route remains crop-only unless a future candidate,
provider, prompt, image preparation, privacy setting, and reviewed truth package
produce a new matching passing gate.

`build-review-draft` is a separate non-acceptance boundary. It assembles one
page for every source page, choosing a hash-verified accepted proof only when
the review list has no blocker for that page and otherwise using the immutable
source-render page. Its strict summary file records the selected path/hash,
geometry, blocked region IDs/categories, and `accepted=false`; PDF metadata and
the filename both say `REVIEW DRAFT / NOT ACCEPTED`. This file supports
human review without weakening the final PDF checker or pretending Japanese fallback
pages are translated.

The M5 Pro packet runtime is dominated by deterministic mask dilation, not OCR,
PDF rasterization, assembly, or model inference. A 575.323-second setup
attributed 522.253 seconds to 216 full-frame Pillow maximum filters. Applying
the same operation only around pixels used by the mask preserves every output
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
origami-pdf benchmark-vision-pages REQUEST.json TRUTH.json --page-image ... --candidate ...
origami-pdf apply-revisions TRANSLATION.json REVISIONS.json ...
origami-pdf render-page-proof SOURCE.pdf SOURCE.png OCR.json REVIEWED.json ...
origami-pdf render-packet SOURCE.pdf SPEC.json --output-dir ...
origami-pdf serve --run-root runs --port ...
origami-pdf serve-run RUN_DIR --port ...
origami-pdf run-book RUN_DIR ...
origami-pdf review-book RUN_DIR
origami-pdf build-review-draft RUN_DIR
origami-pdf approve-run RUN_DIR --reviewer ... --comment ...
```

`render-packet` is the packet boundary. Its strict spec names 6–10 unique source
pages in ascending document order and, per page, the exact source image, OCR,
reviewed translation, revision, scorecard, and optional post-clean OCR
files; the spec also names one reviewer decision file carrying every layout
revision and residue waiver. The spec, the decision, and the source PDF must
agree on the same document ID, and the decision's page order must equal the
spec's. Output defaults inside the organized by source-file hash run; writing elsewhere
requires `--allow-external-output`, and outputs may never overwrite an input.

Evidence is saved before failure. The packet file and a static,
fully escaped HTML report with relative links to each page's source, cleaned
image, proof PDF, and audit are written on every run — including runs where a
page proof, the assembly, or a blocking check fails — and only then does the
command exit non-zero with the failing checks on stdout. A blocked or failed
packet is therefore as inspectable as a passing one.

`serve-run` is a separate, loopback-only editor over one selected run. It binds
only `127.0.0.1`, serves the dashboard plus defensive live JSON views,
and exposes confined allow-listed files or limited in-memory PNG previews;
file HTML is never executed. `GET /api/review` and
`GET /api/review/pages/{zero-based-index}` project review state. Strict `PUT`
routes save a page revision, book decision, glossary, or exact finding
decision; `POST /api/review/pages/{zero-based-index}/rerun` executes one
hash-pinned page plan. Malformed input is rejected, stale writes/reruns return
conflicts, and no decision authority lives in browser storage.

The dashboard refreshes saved review list state after writes and reruns, but it is
not a second scheduler or final PDF checker. CLI workflow control retains the same stage
boundaries, content-hash resume behavior, P0/P1 review list check, complete-page
requirement, and final document audits.

`serve` is the browser-first run-root entry point. It uses the same
`execute_book_run()` service as `run-book`; it is not a second pipeline. A raw,
limited `application/pdf` upload is staged privately, hashed, imported through
the immutable organized by source-file hash run rule, and given a baseline coverage
decision plus strict `full-book/run.request.json`. Pre-6.5 runs receive the
default-equivalent request once, with a visible warning, so their existing
ledger/report can be shown only when its exact stage spec still matches.
Run discovery also seeds the bundled, document-bound default glossary when
`glossary/accepted.json` is absent; it never replaces an existing run-local
glossary.

`RunRequest` records document/page identity, `BookWorkflowConfig`,
`ProofRunConfig`, `FinalizerConfig`, per-stage context/output/reasoning
controls, model and pricing observations, and the three-choice vision-upload
setting. The
versioned `utf8-byte-envelope-v1` planner checks the complete request before
dispatch. Provider-reported usage is recorded, but it cannot justify exceeding
the configured request limit.

The server's limited, credential-free OpenRouter catalog refresh is an
observation cache, not authority. It records only provider-reported context,
output and reasoning fields; project-pinned prices remain the pricing source, and
route/ZDR availability stays unknown unless endpoint evidence proves it.
Request saves discard browser-supplied snapshots and bind only selected models
from that server cache. Manual IDs remain usable with an unverified warning.
Catalog failures do not block local work or polling.

Corrective vision remains a separate stage toggle. Enabling it starts from the
configured template: `openai/gpt-5.6-terra` primary,
`google/gemini-3.7-flash` fallback, and `zdr=false`. The fallback is called only
for regions whose primary request fails. This is a user-selected route default,
not a new quality claim. The saved **Vision uploads** choice is the complete
image-upload permission; no user name or acknowledgement timestamp is required.

`RunCoordinator` saves document state in `full-book/run.job.json` and retry
decisions in `full-book/run.retry.json`. Request saves, start, and completion
share the per-run controller/mutation boundary; active saves are rejected,
and completion verifies request hash plus generation before it can replace job
state. Cooperative cancellation reaches both the outer page scheduler and
inner provider dispatch; already-submitted work finishes, while no newly
observed work is submitted after stop. An inner cancellation restores the
latest finished entry exactly, including prior billable attempts, identities,
and errors. Restart reconciliation trusts only the request, exact ledger spec,
report, audit, and files on disk. Missing credentials, observed route
unavailability, or a missing reviewed document-bound glossary are explicit
blocked states; permitted local stages remain reusable and network-stage
ledger entries stay pending.
Every start, resume, or explicit retry classifies the saved ledger and
resets eligible `retryable`, `invalidated_config`, and `invalidated_upstream`
entries inside the same mutation boundary before background dispatch. A
`final_invariant` entry remains failed.

Progress usage is reconstructed only from identity-checked saved
translation/review evidence. It separates request, prompt/input,
completion/output, reasoning, and total tokens. For each token component,
missing evidence makes that aggregate unknown instead of zero; cache hits and
recorded costs retain their exact summary file values.
While a job is active, elapsed time advances from the current invocation's
saved start time and an injected clock; finished usage remains reconstructed
from fixed file evidence.

The run-root API serves packaged HTML/CSS/JavaScript, strict settings,
ledger-derived progress, limited source thumbnails/page previews, the existing
run-scoped review routes, and confined files. PDFium cache-miss rendering
is serialized at the integration boundary so a contact sheet cannot fan out
unsafe concurrent renders; cached preview reads remain concurrent. Review
drafts are offered only with full source fallback, and the accepted PDF link is
shown only from a passing audit whose recorded PDF resolves inside the
organized by source-file hash run. `serve-run` remains the direct single-run recovery
editor.
The workbench shows a prominent run-attention region from the same saved
state: invocation generation, active stage/page, last update, live elapsed time,
and deduplicated exact page details with the page numbers they affect. Failed
and needs-review pages are both shown, so an invocation that degrades one
page to review rather than failing the job still explains every unfinished page
instead of reducing the run to its generic job message.
Each page shows the most severe outcome it still owes, and corrective vision
supersedes the revise review it was dispatched to settle, so an exhausted
corrective stage is reported with its own exact detail exactly once rather than
behind the milder review that provoked it.
While the owning server process is alive, the view also carries an
ephemeral snapshot of provider calls already awaiting a response: exact stage,
page, chunk, model, region count, and start time. This snapshot explains why a
cooperative stop is still waiting but never replaces the ledger or becomes
resume evidence. OpenRouter response reads have a total wall-clock deadline;
the HTTP client's per-read timeout alone is insufficient because a provider can
keep a response alive indefinitely by trickling body bytes. The settings editor
warns before dispatch when a selected model's output/reasoning values differ
from its tested project setup, while still allowing an explicit override.


## 10. Configuration

Configuration should separate:

- platform setup, requested execution engine, and CPU-fallback policy;
- environment/support detection and model-memory ceilings;
- source/render settings;
- OCR integrations and thresholds;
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
- Changing an upstream file invalidates dependent stages by content hash.
- An indivisible translation or semantic-review request that cannot fit its
  configured context fails before dispatch and records the exact safe
  output-token ceiling, or says that the context limit itself must increase.
- Manual edits create a new saved revision; they do not mutate model output history or imply page/book acceptance.

## 12. Security

PDF parsing and image decoders process untrusted content. Keep dependencies patched, avoid shell interpolation, enforce file-size/page-count limits, and use local temporary directories with restrictive permissions. The editor is intentionally fixed to `127.0.0.1`; run-relative path confinement, an file-type allow list, no-store state responses, a restrictive content-security policy, and no-referrer/same-origin headers reduce accidental scan disclosure. This is a private single-user local tool, not an authenticated multi-user service, and it must not be rebound or proxied to a network.

OpenRouter calls should:

- use ZDR by default, while allowing the saved per-run setting to use regular
  routing;
- expose **No vision images**, **Crops only**, and **Crops + full pages** for
  every imported document;
- default new documents to **No vision images** and never copy the choice from
  another document;
- allow the current sample's saved choice to include full pages and non-ZDR
  routes because the user explicitly authorized both;
- send one page image at a time and never send the PDF or a multi-page payload;
- use a full page in normal repair only when that exact model and setup passed
  the full-page comparison;
- exclude source filenames and local paths;
- avoid plugins/tools;
- use limited timeouts/retries; and
- redact image payloads and keys from logs.

## 13. Platform verification

The same core behavior tests and representative-page smoke scenarios cover both target setups. CPU-only runs execute with accelerator extras absent and verify source immutability, stable summary files, explicit unavailable/fallback behavior, page geometry, searchable text, audit results, and resume behavior. Optional MPS and ROCm runs are separate performance/support checks; they do not replace the CPU check.

Only the macOS M5 Pro/64 GB setup is executable in the current development environment. Linux x86_64 on the Fedora/AM5/RX 9070 XT host is a later hardware required check. AMD's ROCm 7.14.0 matrix identifies the GPU as `gfx1201`, but its supported OS list for that Radeon group omits Fedora. Before any ROCm claim, record the Fedora release, kernel, exact CPU, GPU, driver/runtime, package build, weights, precision, and measured host/device memory, then run the same representative-page path on-device. Nominal 16 GiB VRAM and a successful `rocminfo` call do not prove that an integration supports the GPU.

Cross-platform acceptance requires equivalent saved rules and audit outcomes, not assumed byte-identical model output. Meaningful OCR, cleanup, or layout differences remain inspectable benchmark evidence.

## 14. Open decisions resolved by benchmark

- Whether Linux CPU retains YomiToku as the default and whether any limited crop-level fallback improves tiny-label recall enough to justify its cost.
- Whether OCR ensembles improve recall enough to justify complexity.
- Direct page-image extraction versus controlled PDFium render for each input setup.
- Flat fill/OpenCV/LaMa thresholds for colored and ruled backgrounds.
- Default minimum font size and safe region expansion policy.
- Translation/reviewer model pair and whether vision is needed for every page or only escalations.

These are not design omissions. They are empirical decisions with acceptance tests in `docs/ROADMAP.md`.
