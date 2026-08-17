# Project Agent Instructions

## Mission

Build a local-first Python tool that converts Japanese scanned origami PDFs into page-faithful, searchable English PDFs.

The finished document must preserve the diagrams, photographs, page order, page dimensions, step numbers, arrows, fold lines, and the relationship between each instruction and its diagram. Visible Japanese should remain only when removal is technically unsafe and the exception is recorded for review.

## Current status

The first executable slice is being implemented. Do not claim OCR quality, select a production model, or describe a platform/backend combination as supported before its representative-page and hardware gates in `docs/ROADMAP.md` pass.

Read these before implementation:

1. `docs/ARCHITECTURE.md`
2. `docs/RESEARCH.md`
3. `docs/ROADMAP.md`
4. `docs/PORTABILITY.md`

## Product invariants

- Keep every source PDF immutable.
- Preserve the input page count, order, crop box, orientation, and aspect ratio unless the user explicitly requests otherwise.
- Never remove or redraw diagram geometry outside an approved text mask.
- Preserve step numbers, Latin labels, measurements, symbols, and proper names unless a reviewed translation changes them intentionally.
- Every translated block must retain a stable source-region ID and source coordinates.
- Never silently discard unreadable text. Mark it `needs_review` with the source crop and OCR alternatives.
- Translation must use page and neighboring-step context. Do not translate isolated lines when context is available.
- Apply the project glossary consistently. A glossary conflict is a review item, not permission to improvise.
- The deliverable is monolingual English. A bilingual PDF may be emitted only as an optional debugging artifact.
- Generated PDFs must contain searchable English text, not only rasterized English pixels.
- A run is not successful until the Japanese-residue audit and visual-integrity audit pass or every exception is explicitly waived.

## Default technical direction

- Python 3.12 managed with `uv`.
- The target profiles are macOS Apple Silicon (currently M5 Pro with 64 GB) and Linux x86_64 (Ryzen CPU with an AMD GPU expected to have 12+ GB VRAM). The exact Linux hardware and software stack remain unverified.
- The portable core and every required stage must run CPU-only. CUDA is never required; Metal/MPS and ROCm are optional accelerators.
- Optional OCR/inpainting dependencies must be lazily imported. Select an accelerated path only after a capability probe; otherwise use an explicitly configured, documented CPU path or report the adapter unavailable.
- Never silently resolve an incompatible accelerator wheel. Do not claim YomiToku, PaddleOCR, LaMa/IOPaint, or another adapter supports the target AMD GPU until that exact combination passes on-device verification.
- Record OS, architecture, Python/`uv` and lock state, CPU/GPU identity, selected backend, probe result, package/runtime versions, model-weight checksums, configuration, and artifact hashes.
- CLI first. Add a local review UI only after the page pipeline is reliable.
- Treat OCR, translation, source cleanup, and rendering as replaceable adapters. The intermediate document schema is the stable boundary.
- Use normalized page coordinates (`0.0` to `1.0`) in persisted data. Convert to pixels or PDF points only at adapter boundaries.
- Persist stage artifacts under a content-addressed run directory. Every stage must be restartable without repeating successful API calls.
- Cache translation by source text, context hash, glossary version, prompt version, model, and provider settings.
- Validate all LLM responses against a strict schema. Never recover malformed model output with ad hoc regex parsing.
- Record the requested model, resolved model/provider, prompt version, usage, cost, latency, and retry history.
- Prefer deterministic image operations before generative inpainting. Use inpainting only where flat/texture reconstruction cannot preserve the page.
- Keep page images at source resolution when the PDF contains a single full-page scan. Rasterize only when lossless extraction cannot reproduce the rendered page.

## Translation quality rules

- Optimize for executable origami instructions, not literal word order.
- Preserve the action, fold direction, reference points, layer count, symmetry, repetition count, and temporal order.
- Use established English origami terminology such as “valley fold,” “mountain fold,” “inside reverse fold,” and “outside reverse fold” only when supported by the Japanese source and diagram.
- Keep concise diagram labels concise. Do not squeeze paragraph-length prose into a callout.
- Retain uncertainty. Store alternatives and a reason when OCR or meaning is ambiguous.
- A second review pass must compare the English against the source crop, page context, and glossary. Fluent English alone is not evidence of fidelity.
- Treat “expert-level” as natural, context-aware English that does not read like a stiff or literal machine translation, not as a claim of professional certification. A strong model alone still does not establish fidelity; use terminology, page context, and review to catch real errors without turning the side project into a formal accreditation process.

## Source handling, privacy, and rights

- Treat scans and generated translations as private user data.
- Do not upload a whole PDF when a page or crop is sufficient.
- OpenRouter requests should enforce Zero Data Retention where available and must not enable unrelated plugins or web tools.
- Never log API keys, base64 image payloads, or full prompt bodies containing page images.
- Do not commit source scans, generated page images, OCR artifacts, translated books, or API-response caches. Keep only small, rights-cleared fixtures if the user explicitly approves them.
- The user is responsible for having the right to process a document. Do not publish or redistribute translated books without permission.
- YomiToku is governed by CC BY-NC-SA plus its non-commercial guideline. It is an optional backend with separate terms; the project's Apache-2.0 license does not grant commercial use or delivery rights for YomiToku or its outputs.
- Check both code and model-weight licenses before adding an OCR or inpainting backend. A repository license does not automatically cover downloaded weights.

## Implementation conventions

- Keep modules small and stage-oriented: ingest, render, OCR, layout, translate, clean, typeset, assemble, audit.
- Use typed data models at stage boundaries. Reject unknown fields in persisted schemas.
- Use `pathlib.Path`; avoid ambient working-directory assumptions.
- Inject clocks, network clients, and model adapters where deterministic tests need control.
- Use bounded concurrency and retry only transient failures. A retry must not create duplicate billable work when a result can be recovered.
- Prefer explicit state transitions (`pending`, `running`, `complete`, `needs_review`, `failed`) over booleans.
- Avoid framework-heavy abstractions. One adapter protocol per genuinely variable boundary is enough.
- Never hide a source-changing image operation inside a renderer. Cleaning masks and cleaned page images are first-class review artifacts.

## Verification gates

For every behavioral change, exercise the affected stage on a representative page from the local sample PDF.

The verification matrix covers both platform profiles:

- Run core contract tests and representative-page smoke scenarios CPU-only on macOS Apple Silicon and Linux x86_64.
- Exercise optional MPS or ROCm separately; acceleration success is never required for CPU compatibility.
- Verify explicit unavailable-backend and configured CPU-fallback behavior with accelerator packages absent.
- Compare persisted schemas, page geometry, dispositions, searchability, and audit outcomes across profiles; do not assume byte-identical model output.
- The current development environment can execute only the M5 Pro profile. Linux CPU and any AMD/ROCm claims remain a later gate on the exact target hardware.

Before a translated PDF is accepted, verify:

1. Page count, order, dimensions, and orientation match the source.
2. Every accepted source text region has exactly one disposition: translated, intentionally preserved, or review-blocked.
3. Re-OCR of the rendered output finds no unwaived Japanese script.
4. No text is clipped, outside the page, illegibly small, or overlapping protected diagram regions.
5. Pixel changes outside approved source-text and replacement-text regions remain below the configured threshold.
6. English text can be selected and copied from the PDF.
7. Step numbers, arrows, crease lines, and Latin labels remain visually intact on the representative pages.
8. A run manifest records tool/model versions, configuration, hashes, warnings, and waivers.

A unit test is useful only when it protects one of these observable contracts. For OCR or rendering work, a real-page smoke test and saved review artifact are required in addition to unit tests.
