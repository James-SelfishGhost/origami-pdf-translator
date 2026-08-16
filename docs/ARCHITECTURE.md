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

The runtime is Python 3.12 managed with `uv`. The development profile is macOS Apple Silicon on an M5 Pro with 64 GB unified memory. The deployment profile is Linux x86_64 on a Ryzen CPU with an AMD GPU expected to have 12+ GB VRAM; its exact distribution, CPU, GPU, driver, and ROCm compatibility remain unverified.

Every required stage has a CPU path. CUDA is never required. Metal/MPS and ROCm are optional accelerators selected only after a capability probe verifies the adapter, package build, model, runtime, and device together. Failure to verify acceleration must resolve to a documented, configured CPU path or an explicit unavailable-adapter result, never a silently selected wheel.

Environment detection records OS/kernel/architecture, Python and `uv`/lock state, CPU/GPU identity, available memory, requested and selected backend, probe outcome, runtime/package versions, and model-weight identity/checksum. Detection observes the host; it does not install drivers, runtimes, optional frameworks, or weights.

See `docs/PORTABILITY.md` for the support matrix and evidence boundaries.

### 5.2 CLI before UI

The hard problems are page understanding and faithful reconstruction. A CLI gives reproducible stage boundaries and makes batch processing easy. The first review surface should be a generated static HTML report with source/output crops and editable decision files. Add a local interactive UI only after those contracts stabilize.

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

Use an explicit OpenRouter model chosen by benchmark. The 2026-08-15 text-only
packet provisionally selected `z-ai/glm-5.2` for this sample; DeepSeek V4 Flash
failed the latency gate and V4 Pro failed the provider-rate gate. Do not use a
moving “auto” route because reproducibility matters. Require ZDR routing where
available and record requested/resolved model and provider.

Disable hidden reasoning tokens for translation. Route by throughput within
dated maximum endpoint prices, include those prices in cache identity, preflight
the conservative sum of every cache miss, and enforce measured response cost
after each page. Persist a valid response before reporting a missing-cost or
ceiling failure so retry cannot duplicate that billable work.

#### 5.7.1 Vision is a controlled crop benchmark, not a page route

`benchmark-vision-crops` is the only image-bearing workflow. It accepts an OCR
artifact, its same-page source image, one-based page number, and explicit region
IDs. The client generates bounded source/diagram crop pairs locally and rejects
full-page substitution. Each candidate pins the requested model, provider,
endpoint tag, UTC pricing snapshot, input/output/reasoning prices, image-token
accounting policy, and output-token parameter.

The command requires per-request and whole-run estimated/actual ceilings, an
output-token limit, a timeout, and an output directory inside the
content-addressed run unless external output is explicitly acknowledged. It
preflights every uncached request, validates strict response and report schemas,
records crop/request hashes plus requested/resolved model and provider
provenance, retains structured failure evidence, and caches only successful
responses under an identity that covers the crop, prompt/schema, route/prices,
privacy setting, and output policy.

ZDR remains the default. `--no-zdr` is required to acknowledge a retained route;
it is not inferred from a provider choice. The 2026-08-16 rights-cleared sample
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
marker. No one of the three authorizes another, none authorizes English text,
and each is validated against the region's own geometry before any pixel
changes. See section 8.7.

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

A window therefore cannot reach a pixel the approved polygon did not already
own, and an exclusion cannot erase anything. Each page records which region IDs
received an override, an exclusion, a marker window, or any layout revision, so
every applied change is attributable to one reviewed reason.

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
origami-pdf serve-run RUN_DIR --port ...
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

`serve-run` is a separate, loopback-only read surface over one selected run. It
serves a defensive JSON projection and bounded in-memory PNG previews of
confined single-page PDFs; it never executes artifact HTML or writes review
state. The command supports live progress and historical packet fallback. The
Milestone 6 editor remains deferred until the full-book contracts survive and
will write the same revision files consumed by the CLI.

Future orchestration may expose `translate`, `resume`, `review`, `audit`, and
`assemble`, but it must not hide these persisted stage boundaries. Resume reads
content-hash state and performs only actionable incomplete work. Assembly
refuses unresolved review items unless passed an explicit waiver file.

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
- concurrency/cost ceilings.

Secrets come only from environment variables or an OS key store. A config snapshot records secret names, never values.

## 11. Failure and recovery

- Write stage outputs atomically.
- Mark `running` work stale after process loss; never assume it completed.
- Reconcile API results by stable request/region ID, not array order.
- Preserve failed API payload metadata without storing page image bodies.
- A page may be retried independently.
- Changing an upstream artifact invalidates dependent stages by content hash.
- Manual edits create a new accepted revision; they do not mutate model output history.

## 12. Security

PDF parsing and image decoders process untrusted content. Keep dependencies patched, avoid shell interpolation, enforce file-size/page-count limits, and use local temporary directories with restrictive permissions. Do not expose a future review server beyond localhost by default.

OpenRouter calls should:

- enforce ZDR by default; permit non-ZDR image calls only in the controlled
  benchmark after explicit `--no-zdr` acknowledgement;
- send only named source/diagram crop pairs, never a full page;
- exclude source filenames and local paths;
- avoid plugins/tools;
- use bounded timeouts/retries; and
- redact image payloads and keys from logs.

## 13. Platform verification

The same core contract tests and representative-page smoke scenarios cover both target profiles. CPU-only runs execute with accelerator extras absent and verify source immutability, stable manifests, explicit unavailable/fallback behavior, page geometry, searchable text, audit results, and resume behavior. Optional MPS and ROCm runs are separate performance/capability checks; they do not replace the CPU gate.

Only the macOS M5 Pro/64 GB profile is executable in the current development environment. Linux x86_64 on the exact Ryzen/AMD host is a later hardware acceptance gate. Before any ROCm claim, record the distribution, kernel, CPU, GPU, driver/runtime, package build, weights, precision, and measured host/device memory, then run the same representative-page path on-device. Nominal 12+ GB VRAM does not prove a model fits or that an adapter supports the GPU.

Cross-platform acceptance requires equivalent persisted contracts and audit outcomes, not assumed byte-identical model output. Meaningful OCR, cleanup, or layout differences remain inspectable benchmark evidence.

## 14. Open decisions resolved by benchmark

- Whether Linux CPU retains YomiToku as the default and whether any bounded crop-level fallback improves tiny-label recall enough to justify its cost.
- Whether OCR ensembles improve recall enough to justify complexity.
- Direct page-image extraction versus controlled PDFium render for each input profile.
- Flat fill/OpenCV/LaMa thresholds for colored and ruled backgrounds.
- Default minimum font size and safe region expansion policy.
- Translation/reviewer model pair and whether vision is needed for every page or only escalations.

These are not design omissions. They are empirical decisions with acceptance tests in `docs/ROADMAP.md`.
