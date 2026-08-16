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

### 5.8 Review verifies, it does not merely rewrite

The review pass receives the source, draft, accepted glossary, and page context.
Its strict scorecard covers all requested region IDs exactly once across source
meaning, fold direction/type, reference points, layers/repetition/symmetry,
measurements/labels, terminology consistency, concise English, and safe region
length. Critical fold, reference, count, or measurement failures cannot be
accepted or revised; they remain `needs_review`. Corrections stay in a separate
request-hash-bound revision artifact with reviewer rationale.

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
- `false_positive` — not Japanese text, with evidence;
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
    translation/<model-id>/
      pXXXX.translation.json
      packet.translation-manifest.json
      scorecards/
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

Two paths share the same response schema:

- **text batch:** high-confidence OCR, no image dependence;
- **multimodal sync:** low-confidence or diagram-dependent regions.

Cache key includes every input that can change meaning. Do not cache on source text alone: the same short Japanese label can translate differently by context.

### 8.6 Semantic review

Review all pages initially. Later, evidence may justify sampling high-confidence repeated patterns, but any changed term or low-confidence region remains mandatory.

### 8.7 Cleanup and typesetting

Cleanup consumes accepted region dispositions. Typesetting consumes only accepted English. Both emit previews before PDF assembly.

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

## 9. Planned CLI

Names may change during scaffolding; behavior should follow these boundaries:

```text
origami-pdf inspect SOURCE.pdf
origami-pdf benchmark-ocr SOURCE.pdf --pages ...
origami-pdf translate SOURCE.pdf --config project.toml
origami-pdf resume RUN_DIR
origami-pdf review RUN_DIR
origami-pdf audit RUN_DIR
origami-pdf assemble RUN_DIR
```

`translate` orchestrates stages but does not hide them. `resume` reads state and performs only actionable incomplete work. `assemble` refuses unresolved review items unless passed an explicit waiver file.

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

- enforce ZDR where supported;
- send only required pages/crops;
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
