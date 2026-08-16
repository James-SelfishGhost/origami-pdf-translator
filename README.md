# Origami PDF Translator

A personal, local-first project for turning scanned Japanese origami books into page-faithful English PDFs.

## Target outcome

Given a Japanese scan, produce an English PDF that:

- preserves every diagram, photograph, arrow, fold line, step number, page, and visual association;
- replaces visible Japanese with concise, technically correct English;
- contains searchable/selectable English text;
- records uncertain OCR or translation instead of silently guessing; and
- passes automated Japanese-residue and visual-integrity checks.

“Expert-level” is treated as a verification problem, not a model label. The pipeline combines Japanese OCR, an origami terminology glossary, page/step context, a second translation review, and explicit human review for unresolved regions.

## What the sample tells us

The local sample, `test_documents/Real Origami_ Art Paper - Fukui Hisao.pdf`, is a 114-page, roughly 21 MB scan. Built-in PDF text extraction reports incomplete extraction on every page; page 1 contains one raster image and no extractable text.

Representative pages contain:

- dense step diagrams with small Japanese annotations;
- prose and titles on colored bands;
- photographs mixed with line art;
- Latin labels, measurements, symbols, arrows, and step numbers that must not be altered; and
- introductory fold terminology that should seed a document glossary.

This rules out a text-only PDF translator as the primary solution. The project needs image-aware OCR, text removal, constrained English typesetting, and page-level QA.

## Proposed pipeline

```mermaid
flowchart LR
    A[Source PDF] --> B[Preflight and page images]
    B --> C[Japanese OCR and layout]
    C --> D[Region grouping and glossary]
    D --> E[Contextual translation]
    E --> F[Independent fidelity review]
    F --> G[Source-text masks and cleanup]
    G --> H[English typesetting]
    H --> I[PDF assembly]
    I --> J[Japanese residue and visual QA]
    J --> K[Reviewable English PDF]
```

The portable core targets Python 3.12 managed with `uv`. OCR backends sit behind lazy adapters; OpenRouter is behind a structured translation adapter; cleanup is deterministic by default; and English is added as a vector PDF overlay. The representative macOS CPU bakeoff selected YomiToku lite as the provisional primary OCR path for this sample. That does not establish Linux/AMD support or make PaddleOCR an accepted full-page fallback.

## Runtime and portability

Development currently runs on macOS Apple Silicon (M5 Pro, 64 GB). Deployment also targets Linux x86_64 on a Ryzen CPU with an AMD GPU expected to have 12+ GB VRAM. The exact Linux distribution, CPU, GPU, driver, and ROCm support status are not yet verified.

- The core path must work CPU-only on both profiles. CUDA is never required.
- Apple Metal/MPS and AMD ROCm are optional accelerators, not dependencies.
- Optional OCR and inpainting adapters must use an explicitly supported CPU path or report themselves unavailable. They must not silently select incompatible wheels.
- YomiToku, PaddleOCR, and LaMa/IOPaint are candidates, not promises of AMD GPU support.
- Tests and representative-page smoke runs must eventually pass on both profiles. Only the current Mac can be executed now; Linux hardware verification is a later release gate.

See [`docs/PORTABILITY.md`](docs/PORTABILITY.md) for deployment profiles, environment detection, model-memory limits, evidence, and reproducibility requirements.

## Quick start

Install the provisional YomiToku lite OCR extra. Install both extras only to reproduce the comparison:

```bash
uv sync --extra ocr-yomitoku
# or both candidates for the bakeoff (uv sync removes extras it is not given):
uv sync --extra ocr-yomitoku --extra ocr-paddle
```

Installing an extra only makes the package importable. Both backends may download model weights on first real use; the adapter records package/runtime versions, profile toggles, cache-relative model identities, licenses, file sizes, and byte-computed SHA-256 checksums from a stable post-load cache snapshot. YomiToku also records its generated ONNX runtime file. This is reproducibility evidence, not a pre-download authenticity guarantee. The 2026-08-15 macOS CPU bakeoff selected YomiToku lite for this sample; package availability on this Mac is not evidence that either backend works on the untested Linux host.

Create `.env` in the project root. It is ignored by Git:

```dotenv
OPENROUTER_API_KEY=sk-or-v1-your-key-here
```

Inspect and OCR one representative page:

```bash
uv run origami-pdf inspect "test_documents/Real Origami_ Art Paper - Fukui Hisao.pdf"
uv run origami-pdf ocr "test_documents/Real Origami_ Art Paper - Fukui Hisao.pdf" \
  --pages 9 --dpi 300 --backend yomitoku --device cpu --lite
```

Reproduce the unscored seven-page comparison with identical rendered pages:

```bash
uv run origami-pdf benchmark-ocr \
  "test_documents/Real Origami_ Art Paper - Fukui Hisao.pdf" \
  --pages 1,9,10,13,74,81,112 \
  --backends yomitoku,paddle --dpi 300 --device cpu --lite
```

The command persists strict raw outputs, a machine report, a human scorecard, side-by-side overlays, and pairwise disagreement records under a configuration-addressed directory inside the source run. Accuracy fields remain `null` unless `--truth-dir` contains a reviewed `pXXXX.json` for every selected page.

The OCR command prints its normalized JSON path. A reviewed glossary artifact can
drive either one text-only page request or an ordered packet. Keep every output
under the same `runs/<document-id>/` directory:

```bash
uv run origami-pdf translate-page <ocr-json-path> \
  --output <same-run-translation-json-path> \
  --no-zdr

uv run origami-pdf translate-packet <ocr-json-path>... \
  --glossary <same-run-reviewed-glossary-json> \
  --output-dir <same-run-translation-packet-directory> \
  --no-zdr
```

Packet translation supplies context only from genuinely adjacent selected pages,
content-hash caches each page, and conservatively checks the sum of every cache
miss before the first billable call. `z-ai/glm-5.2` is now the provisional
text-only default for this sample: it completed all seven pages for $0.0158245344,
while DeepSeek V4 Flash failed the latency gate and V4 Pro repeatedly hit HTTP
429 before completing the packet. This is representative-packet evidence, not a
production-quality claim.

Translation disables hidden reasoning tokens and requires strict structured
output. Provider routing prefers throughput but is bounded by the maximum
per-token endpoint prices pinned on 2026-08-15. The default conservative ceilings
are $0.10 per request and $0.50 per packet; lower values remain configurable.
The tested route requires the `--no-zdr` acknowledgement shown above. Unknown
model overrides require explicit input and output prices. No page image is
uploaded.

Review corrections are a separate, provenance-bearing JSON artifact. It must partition every source region into either `accepted_region_ids` or `revisions`, and its `source_request_sha256` must match the translation:

```bash
uv run origami-pdf apply-revisions \
  <translation-json-path> <revision-json-path> \
  --output <same-run-reviewed-translation-json-path>
```

The independent semantic scorecard covers every requested region once across
source meaning, fold direction/type, reference points, layer and repetition
counts, measurements and labels, glossary consistency, concise English, and safe
region length. Any critical fold, reference, count, or measurement error forces
`needs_review`; a separate revision artifact is still required before rendering.

Build the first proof. It intentionally exits nonzero after persisting the proof and audit because raster Japanese-residue OCR has not run yet:

```bash
uv run origami-pdf render-page-proof \
  <source-pdf> <source-page-image> <ocr-json-path> \
  <reviewed-translation-json-path>
```

OCR the generated one-page `proof.pdf`, then rerun the same proof command with that normalized OCR artifact:

```bash
uv run origami-pdf ocr <proof-pdf-path> \
  --pages 1 --dpi 300 --backend yomitoku --device cpu --lite

uv run origami-pdf render-page-proof \
  <source-pdf> <source-page-image> <ocr-json-path> \
  <reviewed-translation-json-path> \
  --post-clean-ocr <proof-ocr-json-path>
```

The final command succeeds only when every blocking gate passes. Translation results are content-hash cached, so an identical successful request makes no additional billable call.

Image input is deliberately absent from the CLI and rejected by the adapter
unless an explicit development-only approval flag is set. Before that gate is
opened in a workflow, the project will benchmark current vision models on the
same rights-cleared page set for fidelity, latency, and measured cost; approved
uploads will be limited to ambiguous source crops.

Z.ai now lists GLM 5.3 upstream, but OpenRouter’s live catalog still listed GLM 5.2—not GLM 5.3—on 2026-08-15. Model slugs, capabilities, and prices are rechecked rather than guessed.

## Why not use an existing tool unchanged?

Several strong projects solve adjacent problems:

- PDFMathTranslate and BabelDOC focus on layout-preserving scientific-document translation; scanned OCR remains a constrained path.
- PaddleOCR’s PP-DocTranslation can parse scanned documents and translate structured Markdown, but its documented translated outputs are Markdown/DOCX rather than a cleaned, page-faithful English facsimile.
- manga-image-translator already demonstrates detection, OCR, translation, inpainting, and typesetting, but its manga assumptions and GPL codebase do not directly solve dense instructional pages.
- OCRmyPDF adds a searchable OCR layer but does not remove Japanese or produce translated layout.

The project should reuse proven components and ideas while owning the origami-specific intermediate schema, review workflow, text cleanup, and typesetting policy.

## Documentation

- [`AGENTS.md`](AGENTS.md) — contributor and quality rules
- [`docs/RESEARCH.md`](docs/RESEARCH.md) — source-backed tool comparison and sample findings
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — proposed pipeline and data contracts
- [`docs/PORTABILITY.md`](docs/PORTABILITY.md) — CPU baseline, optional accelerators, and platform verification
- [`docs/ROADMAP.md`](docs/ROADMAP.md) — benchmark-first delivery plan

## Current status

The first executable page-faithful slice and initial OCR bakeoff are complete on macOS CPU. Sample page 9 passed translation, independent review application, deterministic cleanup, vector English typesetting, final-PDF pixel comparison, searchable-text checks, complete dispositions, and post-clean raster OCR with no detected Japanese. Across representative PDFs 1, 9, 10, 13, 74, 81, and 112, YomiToku lite processed 167 regions in 10.81 seconds versus PaddleOCR’s 180 regions in 165.51 seconds. The visually reviewed page-9 truth packet measured YomiToku at 0.0000 CER and PaddleOCR at 0.0522 CER; the YomiToku-seeded truth polygons make polygon metrics on that page non-independent. Isolated seven-page runs peaked at 3.19 GiB RSS for YomiToku and 42.36 GiB for PaddleOCR. YomiToku lite is therefore the provisional sample default. Linux/AMD and broader reviewed-truth gates remain open.

## Privacy and rights

Scans remain local by default. The current budget translation command sends OCR text only and never uploads a page image. OpenRouter Zero Data Retention is configurable; requiring it can exclude low-cost providers such as the current DeepSeek V4 Pro route.

Only process documents you are entitled to use. A translated edition may remain protected by the source work’s copyright; do not publish or redistribute it without permission. This is a project constraint, not legal advice.
