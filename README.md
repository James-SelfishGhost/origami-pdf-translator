# Origami PDF Translator

A local-first Python tool for converting scanned Japanese origami books into
page-faithful, searchable English PDFs.

The pipeline keeps the scan as the visual ground truth. It separates OCR,
translation, review, text cleanup, typesetting, assembly, and audits so that a
bad model response or unsafe image edit remains visible instead of silently
changing the document.

> [!IMPORTANT]
> This is an **alpha research tool**, not a one-click production translator.
> Every new book requires glossary and output review. Only process documents you
> are entitled to use, and do not redistribute translated books without the
> necessary permission.

## What it does

- snapshots the source PDF without modifying it;
- preserves page count, order, dimensions, orientation, diagrams, photographs,
  arrows, fold lines, step numbers, measurements, and Latin labels;
- runs Japanese OCR through replaceable, lazily loaded adapters;
- translates ordered regions with page context and a reviewed origami glossary;
- keeps ambiguous OCR and translation as explicit review items;
- removes source text only inside reviewable masks;
- adds English as searchable vector text rather than flattening it into pixels;
- resumes content-addressed runs without repeating completed or billable work;
- audits Japanese residue, geometry, readability, searchability, and unintended
  raster changes; and
- provides a loopback-only browser workspace for setup, progress, and review.

## Current evidence boundary

The complete workflow has passed on one 114-page book and a seven-page
representative packet on macOS Apple Silicon using the CPU path. That evidence
covers one book and one machine; it does **not** establish general OCR or
translation quality.

| Profile | State |
|---|---|
| macOS Apple Silicon, CPU | Core workflow and the local browser workflow verified on the development machine |
| Linux x86_64, CPU | Dependency resolution checked in a Fedora container; physical-host OCR and browser verification remain open |
| Metal/MPS | Not a supported execution claim |
| AMD/ROCm | Not verified; never selected implicitly |
| CUDA | Not required by the project |

See [`docs/PORTABILITY.md`](docs/PORTABILITY.md) for the exact support contract.

## Requirements

- Python 3.12
- [`uv`](https://docs.astral.sh/uv/)
- enough disk space for immutable source snapshots, rendered pages, OCR models,
  and review artifacts
- an OpenRouter API key for translation and semantic review

PDF inspection, rendering, deterministic cleanup, assembly, and most audits are
local. Translation sends extracted text to the configured OpenRouter route.
Optional vision correction sends only bounded source/diagram crops after an
explicit configuration decision; it never sends an entire PDF or full page.
This project is therefore **local-first, not fully offline**.

## Important OCR license notice

The project code is Apache-2.0, but optional OCR packages and model weights keep
their own licenses.

The provisional OCR backend, **YomiToku**, is separate software published under
CC BY-NC-SA 4.0 with an upstream commercial-use guideline. Its terms restrict
commercial use, some third-party delivery of outputs, and competing-model work.
Installing `ocr-yomitoku` does not grant broader rights. Read the
[YomiToku usage guideline](https://github.com/kotaro-kinoshita/yomitoku/blob/main/docs/commercial_use_guideline.en.md)
before using that extra.

PaddleOCR is available as a comparison extra, not as the selected portable
full-page fallback. Model-weight terms can differ from repository code licenses;
each real run records the resolved weight provenance when available.

## Quick start

### 1. Install the locked environment

From a clone of this repository:

```bash
uv sync --frozen
```

Install the provisional local OCR backend only after reviewing its separate
license terms:

```bash
uv sync --frozen --extra ocr-yomitoku
```

Both OCR stacks are large and may download model weights on first use. To
reproduce OCR comparisons, install both extras explicitly:

```bash
uv sync --frozen --extra ocr-yomitoku --extra ocr-paddle
```

### 2. Configure translation credentials

Create an ignored `.env` file in the repository root:

```dotenv
OPENROUTER_API_KEY=your-key-here
```

The application can import, inspect, render, and OCR without this key. It blocks
before the first provider request when translation credentials are unavailable.

### 3. Start the local workspace

```bash
uv run origami-pdf serve --run-root runs
```

Open the loopback URL printed by the command. The server binds to `127.0.0.1`,
not to the LAN. Import a PDF, inspect source previews, save the run settings, and
start the workflow. A new book pauses for document-bound glossary review before
translation.

All source snapshots and generated artifacts stay under the ignored `runs/`
directory.

## Fedora archive install

For Fedora x86_64, the repository also includes a local archive-style setup:

```bash
bash install.sh
./launch.sh
```

`install.sh` installs minimal Fedora packages, a managed Python 3.12 runtime,
the locked core, and YomiToku with official CPU-only PyTorch wheels. It rejects
CUDA/NVIDIA packages, records a CPU platform report, and does not install or
probe ROCm. Container installation success is packaging evidence only; Fedora
on physical AMD hardware remains unverified.

## CLI examples

List every command:

```bash
uv run origami-pdf --help
```

Inspect a source without changing it:

```bash
uv run origami-pdf inspect /path/to/book.pdf
```

Run OCR on selected one-based PDF pages:

```bash
uv run origami-pdf ocr /path/to/book.pdf \
  --pages 1,9,10 --dpi 300 --backend yomitoku --device cpu --lite
```

Compare at least two OCR backends over identical rendered pages:

```bash
uv run origami-pdf benchmark-ocr /path/to/book.pdf \
  --pages 1,9,10 --backends yomitoku,paddle \
  --dpi 300 --device cpu --lite
```

Resume an already initialized full-book run:

```bash
uv run origami-pdf run-book runs/<document-sha256>
```

Rebuild its review queue or create a clearly marked, non-accepted review draft:

```bash
uv run origami-pdf review-book runs/<document-sha256>
uv run origami-pdf build-review-draft runs/<document-sha256>
```

The browser workspace is the recommended entry point for a new user. The
lower-level commands exist for reproducible stage work, benchmarks, and manual
recovery.

## Run data and Git safety

A run is addressed by the source PDF SHA-256 and contains an immutable
`source.pdf` snapshot plus stage artifacts. Do not delete `runs/` unless those
private inputs and generated documents are no longer needed.

The repository ignore policy default-denies:

- `.env` files and common private-key formats;
- source scans and page-image formats;
- `runs/`, `output/`, and generated proof/translation artifacts;
- downloaded model-weight formats; and
- Python, editor, coverage, and build caches.

`.gitignore` only protects untracked files. Before publishing a fork, check
`git status` and the complete Git history; ignoring a file does not erase a file
that was already committed.

No source scan, model weight, generated translation, API-response cache, or
accepted translated book is part of this repository.

## Quality and review model

A run is not accepted merely because it produced a PDF. The finalizer requires
all blocking checks to pass or every exception to be explicitly reviewed:

1. Source and output page geometry and order match.
2. Every source OCR region has exactly one disposition.
3. No unwaived Japanese residue is found in pixels or extractable text.
4. English is selectable, readable, unclipped, and outside protected diagrams.
5. Changes outside approved cleanup and replacement regions stay below the
   configured threshold.
6. Step numbers, arrows, crease lines, measurements, and Latin labels remain
   intact.
7. The run manifest records input, configuration, model, cost, and artifact
   provenance.

Human review remains required. Fluent English is not evidence that a fold
instruction is correct.

## Development

Install the locked core and development dependencies, then run the same checks
as CI:

```bash
uv sync --frozen
uv run ruff check .
uv run pyright
uv run pytest -q
uv build
```

The normal test suite does not require source scans, OCR model downloads, an API
key, or network access. Real OCR/rendering behavior still requires a
representative-page smoke run on authorized local material.

Generated pipeline artifacts stay out of version control. If a small test
fixture is ever needed, it must be rights-cleared, reviewed, and intentionally
force-added against the default-deny media rules.

## Documentation

- [`AGENTS.md`](AGENTS.md) — product invariants and contributor rules
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — pipeline and persisted data contracts
- [`docs/RESEARCH.md`](docs/RESEARCH.md) — source-backed tool and model research
- [`docs/ROADMAP.md`](docs/ROADMAP.md) — benchmark gates and current milestone evidence
- [`docs/PORTABILITY.md`](docs/PORTABILITY.md) — CPU baseline and platform claims

The documentation references local evidence paths and hashes. Those private or
copyright-sensitive artifacts are intentionally excluded from the public
repository.

## License

Original project code and documentation are licensed under the
[Apache License 2.0](LICENSE).

That license does not cover third-party packages, downloaded model weights,
source PDFs, translated outputs, or provider services. Their respective terms
still apply.

## Privacy and rights

- Treat every scan and generated translation as private user data.
- Upload the smallest sufficient text or crop; never upload a whole PDF when a
  page or crop is enough.
- Zero Data Retention is the default where the configured provider supports it;
  non-ZDR routing requires explicit acknowledgement and is recorded.
- Never commit API keys, scans, generated pages, OCR artifacts, translated
  books, or provider-response caches.
- Only process documents you are entitled to use.
- A translated edition may remain protected by the source work's copyright.
  Do not publish or redistribute it without permission.

This section records project constraints, not legal advice.
