# Origami PDF Translator

A personal, local-first project for turning scanned Japanese origami books into page-faithful English PDFs.

## Target outcome

Given a Japanese scan, produce an English PDF that:

- preserves every diagram, photograph, arrow, fold line, step number, page, and visual association;
- replaces visible Japanese with concise, technically correct English;
- contains searchable/selectable English text;
- records uncertain OCR or translation instead of silently guessing; and
- passes automated Japanese-residue and visual-integrity checks.

Here, “expert-level” means natural, context-aware English that does not read
like a stiff or literal machine translation. It is a quality target, not a
claim that a certified expert approved every sentence. OCR, page/step context,
origami terminology, and review help the translation sound fluent while
preserving what the instructions actually mean.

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

Development currently runs on macOS Apple Silicon (M5 Pro, 64 GB). Deployment
targets Fedora Linux on x86_64 with an AM5 Ryzen CPU and an AMD Radeon RX 9070
XT 16 GiB (`gfx1201`). The exact Fedora release, CPU model, kernel, driver, and
runtime still require an on-device report.

- The core path must work CPU-only on both profiles. CUDA is never required.
- Apple Metal/MPS and AMD ROCm are optional accelerators, not dependencies.
- AMD's current ROCm 7.14.0 matrix lists the RX 9070 XT but does not list Fedora for that Radeon group. GPU support does not establish support for this OS pairing.
- Optional OCR and inpainting adapters must use an explicitly supported CPU path or report themselves unavailable. They must not silently select incompatible wheels.
- YomiToku, PaddleOCR, and LaMa/IOPaint are candidates, not promises of AMD GPU support.
- Tests and representative-page smoke runs must pass on both physical profiles. Linux/Fedora remains a Milestone 7 hardware gate.

See [`docs/PORTABILITY.md`](docs/PORTABILITY.md) for deployment profiles, environment detection, model-memory limits, evidence, and reproducibility requirements.

Before installing optional accelerator packages on a verification host, record
the CPU baseline:

```bash
uv run origami-pdf probe-platform \
  --backend cpu \
  --uv-lock uv.lock \
  --output \"runs/<document-id>/platform/linux-cpu.json\"
```

The command is observational. Explicit `--backend rocm` may run `rocminfo`, but
a successful runtime probe does not prove Fedora or adapter/model support.

## Fedora archive install

For the Fedora x86_64 machine, keep the extracted folder intact and run:

```bash
bash install.sh
./launch.sh
```

`install.sh` uses `sudo` only to install the Fedora packages `uv`,
`fontconfig`, `xdg-utils`, `libglvnd-glx`, and `glib2`. The project-local
environment and run data stay inside the extracted folder:

- a Python 3.12 virtual environment in `.venv/`;
- the exact committed dependency lock;
- YomiToku 0.14.0 with official Linux CPU-only PyTorch wheels;
- a CPU platform report in `.origami-pdf/platform.cpu.json`;
- private source snapshots and generated artifacts under `runs/`.

The managed Python installation, package download cache, and model cache use
`uv`/YomiToku's normal per-user data and cache locations outside the archive.

The installer rejects CUDA packages and does not install ROCm. It optionally
asks for the OpenRouter key without echoing it and stores it in the ignored,
user-readable-only `.env` file. Press Enter to configure the key later. Model
weights are not bundled; YomiToku downloads them when OCR first needs them.

`launch.sh` opens the loopback-only browser workspace and keeps all run data in
the extracted folder. Stop it with Ctrl-C. Do not delete `runs/` unless the
source snapshots and generated documents are no longer needed. To update,
replace the project files with a newer complete archive while retaining
`.env`, `.origami-pdf/`, and `runs/`, then run `bash install.sh` again.

## Developer setup

### Manual environment setup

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

Launch the local browser workspace:

```bash
uv run origami-pdf serve --run-root runs
```

It binds only to `127.0.0.1`. Upload or reopen a PDF, inspect source previews,
save Common/Advanced settings, and start/stop/resume the same persisted
full-book workflow used by the CLI. Without an API key, import, previews,
configuration, rendering, and OCR remain available; the run stops with an
actionable credential block before the first provider request. A fresh book
also pauses before translation until its document-bound glossary is reviewed.

The refresh control updates a bounded OpenRouter capability cache for selected
model context/output/reasoning controls. It does not replace pinned pricing or
infer route/ZDR support; failed refreshes leave manual IDs usable and marked
unverified.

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
content-hash caches each page, and structurally validates every cache miss
before the first billable call. `z-ai/glm-5.2` is now the provisional
text-only default for this sample: it completed all seven pages for $0.0158245344,
while DeepSeek V4 Flash failed the latency gate and V4 Pro repeatedly hit HTTP
429 before completing the packet. This is representative-packet evidence, not a
production-quality claim.

Translation disables hidden reasoning tokens and requires strict structured
output. Provider routing prefers throughput but is bounded by the maximum
per-token endpoint prices pinned on 2026-08-15. Estimated and actual costs are
recorded per page and per packet, but no dollar ceiling rejects or halts a run.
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

Build a one-page proof, OCR the generated PDF, and rerun with that normalized
post-clean OCR artifact. The final invocation succeeds only when every blocking
gate passes:

```bash
uv run origami-pdf render-page-proof \
  <source-pdf> <source-page-image> <ocr-json-path> \
  <reviewed-translation-json-path>

uv run origami-pdf ocr <proof-pdf-path> \
  --pages 1 --dpi 300 --backend yomitoku --device cpu --lite

uv run origami-pdf render-page-proof \
  <source-pdf> <source-page-image> <ocr-json-path> \
  <reviewed-translation-json-path> \
  --post-clean-ocr <proof-ocr-json-path>
```

The current Milestone 3 sample is PDF page 13. Its final proof is
`runs/7d201977239a1e2f7cece383bf507c7b407c0025041c34435ef61c070db745b3/proofs/page-0013-v3/proof.pdf`
(SHA-256 `733f3fd5e467091a4e7e7e78782ae9f409b91f315c288d6583daebcc9951f503`);
the schema-4 audit is
`runs/7d201977239a1e2f7cece383bf507c7b407c0025041c34435ef61c070db745b3/proofs/page-0013/audit.json`
(SHA-256 `49cab7b4b3029f40baff1734fb26a9505cc610d2aebd311669b3b0dca6d31aaf`).
All 10 blocking checks pass: 22 placements cover 38 dispositions; fonts are
6–14.5 pt; four boxes expand safely; two embedded markers are preserved and
protected; minimum contrast is 5.1053:1; and no replacement overlaps
visual/protected content. The YomiToku CPU audit processed 38 OCR regions in
4.675220125 seconds and found zero Japanese residue. Crop-specific visual QA
judged the page presentable. This is one accepted sample proof, not production or
full-book evidence.

Vision review starts with the controlled crop-only benchmark and remains limited
to exact source/diagram crop pairs from named OCR regions. The optional
full-book corrective stage uses the same confinement and never uploads a full
page:

```bash
uv run origami-pdf benchmark-vision-crops \
  <ocr-json-path> <same-page-source-image> \
  --page 13 --region p0012-r0003 \
  --candidate "google/gemini-3.7-flash,google-ai-studio,google-ai-studio:gemini-3.7-flash,2026-08-16T04:50:19Z,0.75,3.75,3.75,gemini3_fixed" \
  --output-dir <same-run-vision-benchmark-directory> \
  --max-output-tokens 1024 --timeout 30 \
  --no-zdr
```

`--no-zdr` is an explicit acknowledgement that the tested route may retain
source crop pixels; every retained crop report records `zdr=false`. The command
requires explicit route, endpoint tag, dated prices, image-token policy, output
bound, and timeout. Estimated and actual costs are recorded for every candidate
request, but no dollar ceiling rejects a request or halts a run. It validates
strict responses and local report invariants, persists crop/request hashes and
requested/resolved provenance, and content-hash caches successful responses so
identical requests make no new network call.

Resume the production full-book workflow, rebuild its deterministic review
queue, or assemble an explicitly non-accepted review draft:

```bash
uv run origami-pdf run-book <run-directory> [options]
uv run origami-pdf review-book <run-directory>
uv run origami-pdf build-review-draft <run-directory>
```

`build-review-draft` uses a hash-verified proof only for pages without blocking
queue items and falls back to the immutable source render everywhere else. Its
filename, PDF metadata, and strict manifest say `REVIEW DRAFT / NOT ACCEPTED`.
It never bypasses the production finalizer.

The aggregate report at
`runs/7d201977239a1e2f7cece383bf507c7b407c0025041c34435ef61c070db745b3/benchmarks/translation/report.json`
records 65 unique attempts: 26 successes, 39 failures, and $0.04309195 actual
network cost. Gemini 3.7 Flash produced strict-schema results for all 9 reviewed
regions; Gemini 3.1 Flash Lite and Gemini 2.5 Flash also supplied usable
crop-specific evidence. Qwen3-VL and GPT-5.6 Luna attempts returned OpenRouter
HTTP 404 and therefore establish route availability only, not model quality.
No vision route is a production default.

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

Milestones 1–6 are complete on the M5 Pro CPU profile. The accepted seven-page
packet remains the representative baseline, and the 114-page sample now has its
first human-accepted full-book English PDF.

The Milestone 6 review pass resolved or explicitly waived every blocking
translation, cleanup, marker-protection, text-fit, and residue finding. The
deterministic queue now has zero unresolved P0 or P1 items; 218 P2 advisory
findings remain visible as nonblocking evidence. Six exact residue-detector
false positives are human-waived because their crops contain protected
photographic content, arrow/leader geometry, or a step-number stroke rather
than Japanese text.

The strict production finalizer passes all 15 checks across all 114 source
pages, including correction provenance, page proofs, region coverage, geometry,
visual integrity, raster and Unicode residue, readability, page order,
searchability, and reproducibility. Chromium, macOS Quick Look, and Preview
opened the accepted artifact:

`runs/7d201977239a1e2f7cece383bf507c7b407c0025041c34435ef61c070db745b3/full-book/book.translated.pdf`

SHA-256:
`c5392ae506a002a47d94191610c4241828bf23766dbda3f6dc47261fbd53180f`.

The historical `REVIEW DRAFT / NOT ACCEPTED` PDF remains non-accepted evidence;
it is not the artifact above. Linux x86_64, AMD/ROCm, and cross-platform
portability remain open Milestone 7 gates.

## Privacy and rights

Scans remain local by default. For this 114-page sample, the user explicitly
states that the material is not private and authorizes relevant image evidence
to be sent to vision models, including recorded non-ZDR routes. The current
vision adapters still send bounded source/diagram crop pairs rather than full
pages or PDFs; future experiments should use the smallest image that supplies
the needed context and retain model, provider, privacy, and artifact provenance.
This sample-specific permission is not a default for other runs.

Only process documents you are entitled to use. A translated edition may remain protected by the source work’s copyright; do not publish or redistribute it without permission. This is a project constraint, not legal advice.
