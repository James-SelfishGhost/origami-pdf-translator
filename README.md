# Origami PDF Translator

A local-first Python tool for converting scanned Japanese origami books into
page-faithful, searchable English PDFs.

The pipeline keeps the scan as the visual ground truth. It separates OCR,
translation, review, text cleanup, typesetting, assembly, and audits so that a
bad model response or unsafe image edit remains visible instead of silently
changing the document.

> [!IMPORTANT]
> This is an **alpha research tool**, not a one-click production translator.
> Every new book requires output review. Runs start with the reviewed bundled
> origami glossary, but book-specific terminology and glossary conflicts still
> require review. Only process documents you are entitled to use, and do not
> redistribute translated books without the necessary permission.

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
- provides a loopback-only browser workspace for setup, progress, strict repair
  review, finalization, and immutable acceptance.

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

- macOS on Apple Silicon, or Fedora Linux on x86_64
- Bash, `curl`, and an internet connection for installation
- `sudo` access for Fedora system packages
- enough disk space for Python, OCR model weights, immutable source snapshots,
  rendered pages, and review artifacts
- an OpenRouter API key when translation or semantic review is used

The installer manages Python 3.12, `uv`, the locked environment, and the
platform-appropriate non-CUDA PyTorch wheel. It does not install GPU drivers,
Metal/MPS support, ROCm, or CUDA.

PDF inspection, rendering, deterministic cleanup, assembly, and most audits are
local. Translation sends extracted text to the configured OpenRouter route.
Optional vision correction sends bounded source/diagram crops only after an
explicit document setting. A single-page upload path exists behind both that
permission and an exact passing benchmark gate; no current full-page candidate
passed, so normal repair remains crop-only. The tool never sends an entire PDF
or a multi-page image payload. This project is therefore **local-first, not
fully offline**.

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

## One-command installation

Review the separate YomiToku terms above before installing. Then run:

```bash
curl -fsSL https://raw.githubusercontent.com/James-SelfishGhost/origami-pdf-translator/main/install.sh | bash
```

The bootstrap resolves GitHub's latest stable release, downloads that tagged
source archive, installs it under your user account, records a CPU platform
report, and creates three commands in `~/.local/bin`:

| Command | Purpose |
|---|---|
| `origami-pdf-translator` | Start the loopback-only browser workspace |
| `origami-pdf` | Use the lower-level CLI |
| `origami-pdf-update` | Check for or install stable GitHub releases |

If `~/.local/bin` is not already on `PATH`, restart your terminal after adding:

```bash
export PATH="$HOME/.local/bin:$PATH"
```

Start the application:

```bash
origami-pdf-translator
```

The browser binds to `127.0.0.1`, not to the LAN. Import a PDF, inspect source
previews, save the run settings, and start the workflow. Each new run receives a
document-bound copy of the 38 accepted terms from the first reviewed translation
at `glossary/accepted.json`, so no separate glossary file is required to start.
The bundled file excludes source-book passages and unaccepted candidate terms.
Review or edit that run-local copy when a book uses different terminology.
When the workbench opens an older run with no glossary, it creates the same
document-bound default automatically. An existing run-local glossary is never
overwritten.

The **Run attention** panel shows the active invocation, current stage and page,
live elapsed time, and deduplicated persisted failure and needs-review details
with the human page numbers each one affects. Restarting after a settings change
resets only work classified as retryable or invalidated before dispatch, so old
failures do not remain presented as current work.
Context-fit failures name the exact output-token ceiling that can fit the
configured model window.

The **Evidence workbench** shows the canonical finding queue, synchronized
source/proof evidence, inert repair proposals, exact reruns, provider receipts,
and measured costs. Text or layout changes are written only through the strict
review services. A PDF is labelled accepted and downloadable only after a
current finalization pass and an immutable human acceptance transaction.
Accepted runs reject every upstream mutation. An external copy is a separate,
explicitly acknowledged, hash-verified export of that accepted PDF.
When the final checks pass, the top of the workspace shows only three decision
controls: **Open final PDF**, **Retry**, and **Looks good**. **Looks good**
records the local OS account, accepts the exact displayed snapshot, and locks
the run. It does not require a separate reviewer-name or comment form.

### Configure OpenRouter

The application can import, inspect, render, and OCR without an API key.
Translation remains blocked until this private file exists:

```bash
mkdir -p "$HOME/.config/origami-pdf-translator"
umask 077
printf 'OPENROUTER_API_KEY=replace-me\n' \
  > "$HOME/.config/origami-pdf-translator/.env"
```

Replace `replace-me` locally. The installer never logs or sends the key.
OpenRouter requests do not send an endpoint-price filter by default. The
workbench exposes optional reviewed USD-per-million ceilings under **Advanced
settings → Optional OpenRouter price ceilings**; enabling one sends
`provider.max_price`, while disabling it leaves provider selection unfiltered.
Pinned pricing still supports informational estimates, and measured response
cost is recorded when OpenRouter reports it.

### Updates

Update checks are **explicit**. Starting the application does not silently
contact GitHub.

```bash
# Check without changing the installation
origami-pdf-update --check

# Check and install the latest stable release
origami-pdf-update
```

Each release is installed in a versioned directory before the `current`
symlink changes. Existing releases, configuration, source snapshots, and runs
are not deleted by an update.

### Managed installation locations

| Data | Default location |
|---|---|
| Versioned application files | `~/.local/share/origami-pdf-translator/versions/` |
| Current-version link and release marker | `~/.local/share/origami-pdf-translator/` |
| Private runs and source snapshots | `~/.local/share/origami-pdf-translator/data/runs/` |
| OpenRouter configuration | `~/.config/origami-pdf-translator/.env` |
| Launch, CLI, and update commands | `~/.local/bin/` |

### Installer platform boundary

- **Fedora Linux x86_64:** the only accepted Linux distribution. The installer
  uses `dnf` for `uv`, `curl`, `tar`, font/browser runtime libraries, and the
  locked CPU environment. Fedora container installation is checked; the target
  physical AMD host and ROCm remain unverified.
- **macOS Apple Silicon:** the installer uses an existing `uv` or installs the
  pinned official standalone build, then resolves the locked native wheels.
  The project workflow is verified on the M5 Pro development profile, but this
  does not establish broader Mac hardware or document-quality support.
- Other Linux distributions, Intel Macs, and Windows are rejected before
  package installation.

No installer path silently installs or selects CUDA, MPS, or ROCm.

### Inspect before running

To inspect the bootstrap instead of piping it directly to Bash:

```bash
curl -fsSL \
  https://raw.githubusercontent.com/James-SelfishGhost/origami-pdf-translator/main/install.sh \
  -o install.sh
less install.sh
bash install.sh
```

Running `bash install.sh` from a complete cloned or extracted repository keeps
the developer-style in-place install and starts it with `./launch.sh`.

## CLI examples

List every command:

```bash
origami-pdf --help
```

Inspect a source without changing it:

```bash
origami-pdf inspect /path/to/book.pdf
```

Run OCR on selected one-based PDF pages:

```bash
origami-pdf ocr /path/to/book.pdf \
  --pages 1,9,10 --dpi 300 --backend yomitoku --device cpu --lite
```

Compare at least two OCR backends over identical rendered pages:

```bash
origami-pdf benchmark-ocr /path/to/book.pdf \
  --pages 1,9,10 --backends yomitoku,paddle \
  --dpi 300 --device cpu --lite
```

Resume an already initialized full-book run:

```bash
origami-pdf run-book /path/to/runs/<document-sha256>
```

`translate-packet` also uses the bundled glossary when `--glossary` is omitted.
Pass `--glossary PATH` to override it with a reviewed document-specific artifact.

Rebuild its review queue or create a clearly marked, non-accepted review draft:

```bash
origami-pdf review-book /path/to/runs/<document-sha256>
origami-pdf build-review-draft /path/to/runs/<document-sha256>
```

The browser workspace is the recommended entry point for a new user. The
lower-level commands exist for reproducible stage work, benchmarks, and manual
recovery.

## Run data and Git safety

A run is addressed by the source PDF SHA-256 and contains an immutable
`source.pdf` snapshot plus stage artifacts. Managed installs keep these under
`~/.local/share/origami-pdf-translator/data/runs/`; source checkouts default to
`runs/`. Do not delete either run root unless those private inputs and generated
documents are no longer needed.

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
