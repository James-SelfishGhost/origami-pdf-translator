# Roadmap

This plan compares real output before adding more automation. A small accurate
proof is more useful than a complete pipeline that produces wrong instructions.

## Done for the whole project means

For a Japanese origami PDF the user is allowed to process, the tool produces:

- one English PDF with the same pages, order, sizes, and orientation;
- unchanged diagrams, photographs, arrows, step numbers, measurements, labels,
  and fold lines;
- selectable and searchable English;
- consistent origami terms checked by review;
- no Japanese left unless the exact exception was reviewed and recorded;
- no clipped text, unsafe overlap, or unexplained image change;
- a run folder that can resume and shows where every OCR, translation, mask,
  image, and model result came from;
- one report listing every warning, exception, and unresolved question; and
- the required CPU checks pass on both the M5 Pro Mac and the actual Linux
  computer, with the computer and software versions saved.

The tool may flag a decorative mark, logo, unreadable pixel, or text whose
removal would damage a picture. It may not silently leave normal Japanese
instructions.

## Representative sample set

The initial seven-page packet uses one-based PDF indices, not printed folios:

1. **PDF 1 — cover:** Japanese over photographs and colored panels.
2. **PDF 9 — prose/reference:** paragraph OCR, reading order, date, author name, and a Memo inset.
3. **PDF 10 — fold notation:** small labels, glossary terms, colored crease lines, and arrow symbols.
4. **PDF 13 — photo-assisted instructions:** a prose column plus a 14-image caption grid.
5. **PDF 74 — dense diagram instructions:** tiny annotations around arrows, crease lines, Latin landmarks, and a vertical title tab.
6. **PDF 81 — colored model introduction:** knockout text, tinted body prose, measurements, and diagram labels.
7. **PDF 112 — late-book dense instructions:** two numbering systems, repeated terminology, sparse labels, and a vertical title tab.

The printed folio is one less than the PDF index from PDF 10 onward. The scan is approximately 125–144 native dpi (mean 135.4 dpi); the 300 dpi benchmark raster is an intentional upsample for model input consistency, not new source detail.

Use this packet for the bakeoff, not the whole book. Keep the complete book for the later full-run milestone.

## Platform checks

Python 3.12 and `uv` are required. CPU is the minimum supported path; CUDA is
never required. Metal/MPS and ROCm are optional speedups with their own checks.

The project must be tested on two physical computers:

1. **Current development setup:** macOS Apple Silicon, M5 Pro, 64 GB unified memory. Run core tests and representative-page smoke scenarios CPU-only first. Exercise MPS only for an integration/package/model combination that documents and passes that path.
2. **Deployment setup:** Fedora Linux on x86_64, AM5 Ryzen CPU (exact model pending), AMD Radeon RX 9070 XT 16 GiB (`gfx1201`). The exact Fedora release, kernel, CPU model, driver, and installed runtime remain unknown. Repeat the same CPU suite on that host. AMD's current ROCm 7.14.0 matrix lists the GPU but not Fedora for this Radeon group, so any ROCm path remains a separate, exact-stack experimental check.

Tests must be setup-neutral and cover optional dependencies being absent, explicit unavailable-engine errors, configured CPU fallback, immutable source bytes, saved data rules, cleanup/typesetting/audit behavior, and resume. Cross-platform acceptance requires equivalent rules and audit outcomes, not assumed byte-identical OCR/model output.

Only the current Mac can be executed during the initial milestones. Linux CPU and any AMD/ROCm claim remain a later hardware check in Milestone 7; passing the Mac setup does not waive or imply that result. See `docs/PORTABILITY.md`.

## Milestone 0 — Project scaffold and preflight

### Work

- Create a Python 3.12 `uv` project and package layout.
- Make CPU-only execution the dependency and behavior baseline; keep OCR/inpainting frameworks optional and lazily imported.
- Record OS/kernel/architecture, Python/`uv` and lock state, CPU/GPU identity, requested/selected engine, probe result, package/runtime versions, and model/weight checksums in run source and version details.
- Add typed configuration and versioned summary file models.
- Add immutable source hashing and PDF preflight.
- Detect image-only versus mixed pages.
- Implement official page extraction/render with page-box metadata.
- Add organized by source-file hash run directories and all-or-nothing stage writes.
- Add a generated private-file ignore policy.

### Done when

- Inspecting the sample reports 114 pages and detects the absence of usable text.
- Official images for the representative set match the browser-rendered pages in orientation, crop, and aspect ratio.
- Re-running preflight does not duplicate files.
- The source PDF hash and bytes never change.
- On the current M5 Pro, the CPU-only core tests and inspect/render smoke path pass without accelerator packages, with the computer and software versions saved.
- The equivalent Linux x86_64 smoke remains an explicit Milestone 7 hardware check, not a claim made by local completion.

## Milestone 1 — Japanese OCR bakeoff

### Work

- Implement one OCR integration rule.
- Add YomiToku and PaddleOCR/PP-StructureV3 integrations.
- Optionally run manga-ocr only on difficult, already-detected crops.
- Normalize polygons, reading order, confidence, script, and source and version details.
- Build a small manually reviewed transcription set for representative regions.
- Generate side-by-side OCR visualizations and disagreement reports.

### Metrics

- Character error rate on reviewed regions.
- Text-region recall: how many real Japanese regions were detected.
- False-region rate on diagrams/blank areas.
- Reading-order accuracy.
- Polygon quality for glyph masking and typesetting anchors.
- Runtime and peak host memory on the Apple M5 Pro CPU path; repeat the same measurements on Linux x86_64 CPU at the hardware check. Record device memory separately for any verified accelerator.

### Done when

- Every obvious instruction/label on the representative set is detected or explicitly listed as a miss.
- The selected default has the best task-weighted result, not merely the lowest paragraph character error.
- Tiny-label failures and hallucinations are understood well enough to define fallback rules.
- Raw and normalized results are reproducible from pinned versions/configuration.
- Missing or incompatible optional dependencies produce an explicit unavailable result or a configured, documented CPU fallback; they never trigger silent accelerator-wheel selection.
- Results identify the exact tested platform/engine. No MPS, ROCm, or AMD GPU support is inferred from a CPU result.

### Status — macOS CPU check passed provisionally on 2026-08-15

The seven-page packet completed with pinned package/model source and version details, strict normalized outputs, deterministic overlays, and 109 inspectable disagreements. YomiToku lite was about 15 times faster than PaddleOCR and used 3.19 GiB rather than 42.36 GiB isolated maximum RSS. The reviewed page-9 text scored 0.0000 versus 0.0522 CER. YomiToku lite is the provisional sample default; PaddleOCR is not an acceptable full-page portable fallback at its measured memory footprint. Extend independently drawn truth beyond page 9 and run the same check on Linux before treating this as a production OCR selection.

## Milestone 2 — Contextual translation and glossary

### Status — macOS text/review check and controlled crop evidence passed provisionally on 2026-08-16

- Reviewed glossary: 38 entries with exact OCR source and version details; 31 accepted, 2
  candidate, and 5 rejected.
- `z-ai/glm-5.2` completed the seven-page, 167-region text packet in 147.15
  seconds for $0.0158245344 with no image uploads. After independent review and
  the nine-region crop-evidence resolution, the packet contains 130 accepted,
  33 revised, 4 graphical `false_positive`, and 0 `needs_review`; no critical
  error was accepted. A `false_positive` preserves its source pixels, receives
  no cleanup mask, and receives no English.
- The controlled `benchmark-vision-crops` workflow uploaded only nine named,
  rights-cleared crop pairs. All calls explicitly used `--no-zdr`, strict
  JSON formats, pinned route/pricing source and version details, recorded cost estimates, and
  content-hash caching. Gemini 3.7 Flash confirmed 9/9 decisions with strict
  results; Gemini 3.1 Flash Lite and Gemini 2.5 Flash supplied usable
  corroboration. Qwen3-VL and GPT-5.6 Luna routes returned HTTP 404, which is
  availability evidence rather than a quality result.
- The aggregate at
  `runs/7d201977239a1e2f7cece383bf507c7b407c0025041c34435ef61c070db745b3/benchmarks/translation/report.json`
  records 65 unique attempts, 26 successes, 39 failures, and $0.04309195 actual
  network cost.
- DeepSeek V4 Flash completed only 4 pages before failing the latency check.
  DeepSeek V4 Pro repeatedly returned HTTP 429 and completed only one page.
  Neither incomplete text route was scored as a packet.
- **Open:** no crop-vision route is a production default. ZDR production
  approval, broader books, full-page/full-book quality, and Linux/AMD remain
  separate checks.

The later full-book glossary retains 38 accepted terms. Those accepted bindings
now ship as the `origami-fukui-v1` default for new runs and lower-level packet
translation. The bundle omits the source-book evidence passages and unaccepted
candidates; each run receives its own document-bound copy, and terminology
conflicts remain review items.

### Work

- Define the strict translation and semantic-review JSON formats.
- Extract candidate terminology from the fold-reference pages and repeated phrases.
- Create an accepted glossary with source-page source and version details.
- Add an OpenRouter integration with explicit model configuration, configurable retention policy, usage/cost capture, output bounds, and JSON-format check.
- Implement text-only batch translation for high-confidence OCR. Prefer benchmarked budget models.
- Add synchronous vision translation/review only for regions where text-only processing cannot resolve the source or diagram context.
- Add content-hash caching and prompt/model versioning.
- Benchmark current text models on the same reviewed page packet for fidelity, latency, and measured cost.
- The 2026-08-16 comparison used the same rights-cleared crop packet for every
  vision model. On 2026-08-18, the user also authorized individual full-page
  images from the current sample. The final product exposes **No vision
  images**, **Crops only**, and **Crops + full pages** for every document. The
  next comparison uses the same nine reviewed pages for each route before
  full pages may enter normal repair.

### Translation scorecard

Reviewers score each region for:

- source meaning preserved;
- fold type and direction;
- reference point/edge;
- layer/repetition/symmetry information;
- measurements and labels preserved;
- terminology consistency;
- natural, concise English; and
- safe length for the available region.

Any error in fold direction, count, measurement, or reference point is critical even when the prose sounds fluent.

### Done when

- One result maps to every requested region ID with no missing/extra IDs.
- Reviewed glossary terms are consistent across the packet.
- No source numbers, Latin labels, or measurements disappear.
- Critical meaning errors are zero in the accepted representative packet.
- All unresolved ambiguities are blocked as `needs_review`.
- Re-running with unchanged inputs makes no new billable request.
- Record the conservative per-request estimate and the measured per-page and per-packet cost; costs are reported, never capped.
- No vision route becomes the default without a dated benchmark report containing exact model/provider slugs, output quality, latency, and actual OpenRouter cost.

## Milestone 3 — One-page cleanup and typesetting proof

### Status — page-13 sample check passed; dense page 74 stayed blocked until Milestone 4

The accepted file is
`runs/7d201977239a1e2f7cece383bf507c7b407c0025041c34435ef61c070db745b3/proofs/page-0013-v3/proof.pdf`
(SHA-256 `733f3fd5e467091a4e7e7e78782ae9f409b91f315c288d6583daebcc9951f503`),
with version-4 audit evidence at
`runs/7d201977239a1e2f7cece383bf507c7b407c0025041c34435ef61c070db745b3/proofs/page-0013/audit.json`
(SHA-256 `49cab7b4b3029f40baff1734fb26a9505cc610d2aebd311669b3b0dca6d31aaf`).
All 10 blocking checks pass. The page has 22 placements over 38 statuses,
6–14.5 pt fonts, four safe box expansions, two preserved embedded markers,
minimum contrast 5.1053:1, no visual/protected overlap, and searchable English.
The YomiToku CPU audit processed 38 OCR regions in 4.675220125 seconds with zero
Japanese residue. Crop-specific visual QA judged it presentable.

This closed only the page-13 Milestone 3 sample check. At this point PDF page 74
was still blocked and not waived: its load-bearing valley/mountain micro-labels
had no safe box or connector at the 6 pt minimum. That blocker was cleared only
in Milestone 4, and only through three reviewed layout revisions on that page
whose English lands at exactly 6.0 pt minimum type; no threshold was lowered.
The residual risk those revisions accepted — that a reader may associate a
repositioned valley/mountain label with the wrong crease — survives as a
recorded nonblocking Milestone 4 review finding, not as a removed constraint.
The full book, production quality, and Linux/AMD checks remain open.

### Work

- Generate source glyph masks from character/word geometry.
- Implement uniform-background reconstruction.
- Implement line/texture-aware deterministic cleanup.
- Keep optional LaMa/IOPaint escalation behind a lazy integration with explicit CPU, verified-accelerator, and unavailable states; do not assume AMD/ROCm compatibility.
- Detect protected diagram regions and safe text expansion areas.
- Implement vector English overlay with embedded fonts, wrapping, fitting, and minimum-size enforcement.
- Assemble one output page with its original PDF dimensions.

### Done when

- Japanese is visibly removed from the selected dense page.
- Arrows, crease lines, step numbers, and diagram edges remain intact.
- English is searchable/selectable.
- No English is clipped, below the minimum readable size, or overlapping protected content.
- Pixel differences outside approved mask/replacement regions stay below the selected threshold.
- A generated review sheet shows source, masks, cleaned page, translated page, and audit findings.

## Milestone 4 — Representative packet end to end

### Status — macOS representative-packet check passed on 2026-08-16

The accepted packet is
`runs/7d201977239a1e2f7cece383bf507c7b407c0025041c34435ef61c070db745b3/packet/packet.translated.pdf`
(SHA-256 `3100474e952f29a84380f4defd4a844e0331dd721e3d1aaafbb608010c7592c9`),
assembled against the same-order reference
`packet.source-reference.pdf`
(SHA-256 `cbca39ef0c504908a161d80a7cd12f5e128abbb688821bac5a6736ff8836c8a5`)
in that directory. Its machine-readable evidence is `packet.audit.json`
(SHA-256 `2c622c62cbb913e27bf43093f299de4ae03f097da10101c3ed0810f7ca11dfd9`)
and its static review report is `packet.report.html`
(SHA-256 `4dad27d36dc7ac5678533ebafe0848b48ba618f8a5293bca6371cc93033691be`).

- All 15 blocking packet checks pass; the recorded packet status is `pass`.
- Seven ordered source pages — 1, 9, 10, 13, 74, 81, and 112 — assemble in
  ascending document order, one page each.
- 167 detected source regions carry 167 explicit statuses, exactly one per
  region: 92 `translated`, 71 `preserved`, 4 `false_positive`, and 0
  `needs_review`.
- Zero Japanese residue. Post-clean re-OCR found none on any page, and the
  assembled PDF exposes no extractable Japanese Unicode range.
- Zero residue waivers were declared, so no page passed on an exception.
- 37 manual corrections and 17 reviewed layout revisions are bound to the exact
  packet spec (SHA-256
  `41d7c11d0264eabe127601bdc2d9a18085e30bed1d689a50e119d219e1ae875a`) and
  reviewer decision (SHA-256
  `c9523adfe1d11dda400724464a01e26a4695dd57d720d39f4d4176ea27543392`) hashes,
  with per-region source and version details for every correction.
- Every assembled page is pixel-identical at 300 dpi to the page proof that was
  audited, so assembly introduced no visual change of its own.
- The assembled PDF keeps source page boxes and packet order, yields selectable
  English, and carries private metadata that records the source hash and no
  source path.
- `uv run ruff check .`, `uv run pyright`, and `uv run pytest -q` (309 tests)
  pass on the M5 Pro.
- A full packet render originally took 552.06 seconds. A `cProfile` run accounted
  for 522.253 of 575.323 seconds in 216 full-page Pillow
  `ImageFilter.MaxFilter` calls. Running the same operation only around mask
  pixels reduced the clean render to 36.78 seconds (15.0 times faster) without
  changing any accepted output bytes. All 15 checks still pass, so GPU work is
  not justified for this step.
- `render-packet` now writes all-or-nothing `progress.json` state before and after each
  page. `origami-pdf serve-run RUN_DIR` exposes that state through a loopback-only,
  read-only dashboard with ordered page status and source/proof comparison. This
  observability surface is not the Milestone 6 review editor: it cannot revise,
  accept, reject, or waive anything.

An independent, technically informed review followed the translated packet
without consulting the Japanese source and accepted its usability and crops. It
recorded three nonblocking risks: a possible mis-association of a repositioned
valley/mountain label on page 74; a flat cleanup strip on page 81; and five
sub-legibility pixels inside marker padding on page 10. None of the three is
detected Japanese residue, and none was waived.

**Open:** this is one reviewed seven-page sample on macOS Apple Silicon CPU. It
is not production readiness, not full-book coverage, not broader-book or general
OCR/translation quality, and not any Linux x86_64 or AMD/ROCm result. Those stay
the Milestone 5, 7, and 8 checks.

### Work

- Run all 6–10 representative pages through the complete pipeline.
- Add Japanese Unicode and final-page re-OCR residue audits.
- Add geometry, coverage, visual-diff, page-structure, and searchability audits.
- Add revision/waiver files for human decisions.
- Generate a static HTML report and a packet PDF.

### Done when

- Every detected Japanese region has one explicit status.
- No unwaived Japanese is found by the final-page audit.
- All page dimensions/order match their source pages.
- The packet passes visual-integrity and searchability checks.
- A technically informed reviewer can follow the translated packet without referring to Japanese text.
- Every manual correction is preserved as an explicit revision with source and version details.

## Milestone 5 — Full-book run

**Status (2026-08-16): engineering-complete; quality acceptance moved to
Milestone 6.** The production workflow control path completed the 114-page M5 Pro
run through render, OCR, translation, meaning review, corrective crop vision,
revision, and proof attempts. Translation and meaning review cover all 114
pages with resumable model/provider/token/cost evidence. Thirteen limited
non-ZDR crop pairs were explicitly authorized for diagram ambiguity; no full
page or PDF was uploaded.

The run retains 46 unresolved translation regions across 33 pages. Proof audit
passes on 15 pages, blocks 66, and leaves 33 translation-blocked pages pending.
The deterministic review review list contains 472 findings for Milestone 6. A
114-page `REVIEW DRAFT / NOT ACCEPTED` PDF was assembled with 12 translated
proof pages and 102 immutable source-render fallbacks; its summary file enumerates
every substitution and preserves the production final PDF checker's refusal to emit an
accepted PDF. Review-draft SHA-256:
`d19381045b3c1bec44f7251fbb012a27f0dd42270e54080d8fccba82c06d74a1`.

If the main translation model returns invalid or cut-off JSON, GPT-5.6 Terra may
retry the same chunk. Both calls and their costs stay recorded. Optional
`vision_correct` sends small crops for eligible questions and feeds the result
through the normal meaning review. Milestone 6 covers human decisions, layout
tuning, per-page rerendering, and final quality approval.

### Work

- Add limited page/API concurrency and robust resume.
- Add progress, cost reporting, failure summary, and independent page retry.
- Process terminology/reference pages first, then the full book.
- Review only after automated checks have produced a prioritized review list.
- Assemble the complete PDF and final audit package.

### Done when

- All 114 pages reached an explicit stage status; none was silently
  skipped.
- Interrupted translation/review resumed without repeating accepted API work.
- The non-accepted review draft preserves source page count, order, dimensions,
  orientation, and per-page source/proof source and version details.
- Every unresolved semantic, OCR, residue, layout, and file finding remains
  visible in the deterministic Milestone 6 review list.
- Production finalization requires the official full-book stage report to be
  complete and still applies all document geometry, residue, visual-integrity,
  and searchability audits. The derived review list is diagnostic, not a second
  source of finalization truth; the review draft remains non-accepted.

## Milestone 6 — Local review UI

Build from the saved full-book review draft and review list. This milestone owns
human quality acceptance; it must not hide or auto-waive Milestone 5 blockers.

### Status — accepted on the M5 Pro setup (2026-08-17)

- [x] `serve-run` provides the fixed-loopback review editor and live, no-store
  views for the saved review list, source fallback, regions, evidence,
  editable decision sheets, and review list refresh.
- [x] The browser labels working previews as temporary, writes complete
  strict review files atomically, rejects stale evidence, and reruns only
  the affected page stages.
- [x] Corrective review and page-level proof reruns finished every blocking
  translation, cleanup, marker-protection, text-fit, and residue finding
  without lowering a production threshold.
- [x] The rebuilt review list has zero unresolved P0 or P1 findings. It retains 218
  nonblocking P2 advisory findings for source and version details and future inspection.
- [x] The strict production final PDF checker passes all 15 book checks across all 114
  pages: inputs, correction source and version details, residue waivers, page proofs, region
  coverage, geometry, visual integrity, raster and Unicode residue,
  readability, page boxes, order, searchability, and reproducibility.
- [x] Six exact detector false positives are human-waived with crop-bound
  evidence: photographed product lettering on page 14; a turn-over arrow on
  page 79; a dotted leader bead on page 96; two directional-arrow dots on page
  98; and the crossbar of step number 11 on page 100. Masking any of them would
  damage preserved photographic content, diagram geometry, or a step label.
- [x] Chromium rendered pages 1, 103, and 114 correctly; macOS Quick Look
  independently rendered the accepted PDF; Preview opened the same file.
  Matthew explicitly accepted the candidate and the six exact residue waivers.

The first accepted full-book English PDF is:

`runs/7d201977239a1e2f7cece383bf507c7b407c0025041c34435ef61c070db745b3/full-book/book.translated.pdf`

SHA-256:
`c5392ae506a002a47d94191610c4241828bf23766dbda3f6dc47261fbd53180f`.

This acceptance is specific to the 114-page sample on macOS Apple Silicon.
Milestone 7 still owns Linux x86_64, AMD/ROCm, and cross-platform portability
claims.

### Minimum UI

- separate book-page navigation from the raw finding list;
- compare the source with the best available English page;
- prefer a saved translated proof, but show a labeled browser-only working
  overlay when strict proof rendering is blocked;
- keep working previews temporary and out of saved stages, audits,
  and final PDF checker inputs;
- show region highlights only when a reviewer selects an issue or OCR region;
- keep detailed evidence and mutation controls collapsed during ordinary book
  browsing;
- show OCR alternatives, engine disagreement, confidence, source/neighbor
  text, and limited vision evidence where present;
- edit draft/reviewed English, glossary applicability, cleanup geometry,
  residue decisions, and evidence-bound finding decisions through strict
  server files;
- rerun valid one-page stage combinations without finalizing the book; and
- update live review list counts without letting browser state decide the result.

### Done when — complete on the M5 Pro

- [x] Resolved, corrected, or explicitly waived every blocking translation and
  proof finding with exact evidence.
- [x] Rebuilt the live review list with zero unresolved P0/P1 items and passed every
  document audit; confirmed or stale decisions did not count as resolution.
- [x] Ran the strict production final PDF checker for all 114 source pages and completed
  PDF QA for source geometry, page order, selectable English, and unwaived
  Japanese residue.
- [x] Opened the resulting candidate with independent PDF viewer engines and
  recorded explicit human acceptance.

## Milestone 6.5 — Browser-first local workflow

**Status: implemented and verified on the current M5 Pro setup
(2026-08-17).** The web app is now the normal entry point after the local
server starts. The browser may start, observe, stop, resume, and review work,
but the program trusts the saved run files. The CLI remains available
for automation and recovery; this milestone does not fork the pipeline into a
second browser-only implementation.

### Product flow

1. Start `origami-pdf serve`, which binds only to `127.0.0.1` and opens a
   run-library page. Keep `serve-run RUN_DIR` as a direct recovery/debugging
   entry point.
2. Drop or choose a PDF. The server streams it into a private temporary file,
   hashes it, creates or reopens the organized by source-file hash run, preserves the
   immutable `source.pdf`, and runs preflight.
3. Show the cover quickly, then fill a page contact sheet as limited preview
   images become available. Selecting a page opens a larger source preview.
4. Configure the run. Common controls stay visible; every supported
   user-facing run setting remains available under Advanced.
5. Start translation. The same full-book stage worker runs in the background
   while the browser shows exact saved stage/page progress, current work,
   retries, cache reuse, token usage, and recorded cost.
6. When automated work finishes, move directly into the existing review
   workspace. Findings may produce a review draft without killing the run.
   Only the accepted final PDF remains subject to the existing audit checks.

### Settings

Save a versioned `full-book/run.request.json` before execution. This file
controls the run and contains:

- `BookWorkflowConfig` for rendering, OCR, model, routing, chunking, reference,
  scheduling, and retry choices;
- a new strict `ProofRunConfig` containing `CleanupConfig`, `TypesetConfig`,
  post-clean OCR, and proof-render settings; and
- a new strict `FinalizerConfig` containing only supported audit tolerances,
  with the fixed acceptance floors enforced by its JSON format.

The request also binds the source document, requested and prerequisite pages,
model support and pricing snapshots, and the three-choice vision-upload
setting. The proof stage hashes the complete `ProofRunConfig`; the final PDF
checks hash the complete
`FinalizerConfig`. Unsaved browser state is never runnable configuration.

The main setup surface exposes:

- ZDR on/off, with ZDR on by default and a plain explanation of what changes;
- translation, semantic-review, and corrective-fallback models;
- maximum request context, maximum output tokens, and reasoning control;
- OCR setup/device, raster DPI, and optional limited crop correction;
- API concurrency, local page workers, and limited attempts; and
- the selected page range, with the whole book as the default.

Advanced settings expose every remaining supported run control:

- translation/review prompt versions and reference pages;
- translation and review region chunk sizes;
- separate model limits when translation and review should differ;
- reasoning disabled, model-supported effort, or a direct thinking-token
  budget;
- optional reviewed input/output price ceilings for every OpenRouter-backed
  stage; disabled ceilings send no `provider.max_price`;
- corrective-vision route, output-token, timeout, and crop settings;
- cleanup and typesetting controls with validated ranges: font choice,
  font-size/scale, leading/padding, expansion/relocation, feathering, and
  background/ink sampling;
- configurable audit tolerances, without allowing any value below the fixed
  geometry, 6 pt readability, residue, or visual-integrity acceptance floors;
  and
- informational review-review list inclusion.

A partial page selection automatically includes every configured reference page
needed by translation. The UI labels these as prerequisites and separates them
from the pages the user requested; it may reuse already-finished reference
files, but it may not silently omit an unfinished prerequisite.

The model picker reads and caches OpenRouter model metadata. It shows context
length, pricing snapshot, reasoning controls, and route availability for the
selected privacy mode. Manual model IDs remain possible. The app records an
unverified support warning instead of inventing support.

`request_context_limit_tokens` is a per-model-stage planning limit, not a
post-hoc prompt truncation switch. Each request records
`input_token_estimator_version = "utf8-byte-envelope-v1"`. For text stages,
the deterministic planning bound counts one token per UTF-8 byte of the entire
official context-bearing complete request: message roles/content, the system
prompt, inserted glossary/page context, and strict response JSON format. It then
adds a fixed 4,096-token provider chat-template reserve plus 256 tokens per
message for separators or model-specific wrappers not visible in the request.
For vision, add the existing versioned model-specific image-token estimate
rather than counting base64 bytes. Authentication and routing headers are
outside model context and are excluded.

The request builder chunks regions before a network call so this bound plus
`max_output_tokens` fits the selected context window. Provider-reported prompt
tokens are saved as measured usage but never used retroactively to justify
an oversized request. If an eligible provider still rejects the exact request
for context length before producing a generation, rechunk it more narrowly
without truncating content; a one-region rejection becomes an inspectable
configuration block. A future native tokenizer or changed complete request reserve
must use a new estimator version that enters configuration/cache identity.
`max_output_tokens` maps to OpenRouter `max_tokens` and covers both reasoning
and the visible strict-JSON response.

Each model stage saves one `ReasoningConfig`:

- a non-reasoning model omits the `reasoning` object;
- optional reasoning disabled sends `effort: "none"` with `exclude: true`;
- effort mode sends the exact supported effort with `exclude: true`;
- budget mode sends `max_tokens: N` with `exclude: true`; and
- a model whose metadata says reasoning is mandatory cannot select disabled.

A direct reasoning budget must fit inside the output ceiling and still leave
enough room for the required JSON response. The saved response includes
reasoning-token usage when the provider supplies it; otherwise that value stays
unknown. Measured provider cost is preferred over estimates.
Model, context, output, reasoning, routing, and prompt choices enter
stage/cache identity.

Secrets still come only from `OPENROUTER_API_KEY` or a later OS-key-store
integration. The UI reports whether credentials are available but never reads a
secret back into browser state, saves it, or includes it in logs.

### What the browser shows while running

- Add a run-root server API for listing runs, accepting one local upload,
  reading/writing the run request, starting/stopping/resuming one run, and
  projecting progress. Every route remains same-origin, loopback-only, limited,
  and path-confined.
- Stream uploads instead of reading a PDF into memory. Enforce local
  file-size/page-count limits, atomically adopt the hashed source snapshot, and
  reopen an identical prior run rather than duplicate or overwrite it.
- Call the workflow control library directly from a background controller; do
  not shell out to the CLI. Reuse the per-run mutation lock so review edits,
  page reruns, and whole-book execution cannot race.
- Save the submitted request and job state before starting work. On server
  restart, recover from the full-book ledger, progress files, request
  hashes, and cache; browser memory never decides whether work completed.
- Before dispatching any network-backed stage, probe credential and selected
  route availability. If unavailable, save the document job as
  `blocked_credentials` or `blocked_route` and leave its next page-stage ledger
  entries pending; do not invoke the worker and do not turn configuration
  absence into a final page failure. Resume repeats the probe after the
  environment or request changes.
- Project plain stages in pipeline order. Render, Read Japanese, Translate,
  Review, Correct, and Build pages map respectively to the ledger's `render`,
  `ocr`, `translate`, `revise`, optional `vision_correct`, and `proof` entries;
  each shows exact page counts by ledger state. Correct shows `Not configured`
  when absent. Prepare, Audit, and Finish are document-level states from the
  saved job/preflight, aggregate audit, and final PDF checker files; they show
  one state rather than invented page counts.
- Show a page contact sheet with per-page state. The selected page shows its
  source immediately and the best available English proof or labeled working
  overlay as soon as one exists.
- Show elapsed time, current page/stage, retries, cache hits, request/token
  counts, and measured cost from saved summary files. Do not promise an ETA
  until enough completed work exists to calculate one honestly.
- `Stop after current work` is cooperative. Save `stopping`, propagate one
  cancellation signal through the outer page scheduler and the inner
  translation/review dispatchers, let already-submitted calls/page writes
  settle, and check the signal before either layer dequeues or submits more
  work. The stopped job records the exact cutoff and remains resumable. The live
  view names any submitted provider call still blocking completion, and
  a total response deadline bounds that wait even when response bytes continue
  arriving within the HTTP client's per-read timeout.
- `Retry eligible failures` writes an all-or-nothing retry decision naming each exact
  failed stage entry, prior attempt count, input/config identities, reviewer
  reason, and a fresh limited attempt allowance. Only failures classified
  retryable, or entries invalidated by a changed upstream file/config, are
  reset. Final rule failures remain review items and cannot be replayed by
  repeatedly clicking retry. Accepted API work remains reusable.
- Keep no-store polling for the first implementation. Server-sent events or a
  frontend build system add no required behavior here.

### User experience

- Use a quiet paper-workbench layout: run library, page contact sheet, large
  page preview, and a fold-line stage list. The source pages are the dominant
  visual material; cards and decorative dashboard chrome are not.
- Keep Common and Advanced settings on one page with short labels and inline
  consequences. Do not create a multi-step approval wizard.
- Warnings do not block upload, preview, configuration, or review. Hard stops
  are limited to conditions where execution cannot be correct: invalid PDF,
  unsafe/unwritable storage, impossible token limits, missing credentials when
  a network stage starts, unsupported selected engine, or a concurrent
  official mutation.
- Translation/review/proof findings settle as `needs_review` and lead to an
  inspectable review draft. They do not abort unrelated pages. Existing
  geometry, residue, searchability, and visual-integrity checks still check the
  label “accepted”; the UI must not weaken or hide them.
- Keep text short, controls keyboard accessible, focus visible, and status
  distinguishable without color. Use precise actions such as `Start
  translation`, `Stop after current work`, `Resume`, `Review findings`, and
  `Download accepted PDF`.

### Build order

1. **Saved settings:** add the versioned run request, job, and retry files;
   `ProofRunConfig`; `FinalizerConfig`; and each stage's context, output, and
   reasoning settings. Use these exact values for OpenRouter requests, request
   size checks, proof/final-PDF settings, version records, and cache keys.
2. **Run library and upload:** add `serve`, the run list, streamed local
   import/deduplication, preflight, and progressive source previews.
3. **Settings:** add model metadata/support view, Common/Advanced
   forms, strict server validation, and all-or-nothing request persistence.
4. **Runner:** add the in-process background controller, cancellation checks
   in both scheduler layers, explicit retry-reset decisions, prerequisite-page
   expansion, and ledger-derived progress/cost APIs.
5. **Review and finish:** route finished runs into the Milestone 6 editor,
   preserve working-preview labels, enforce source-fallback coverage for a
   complete review draft, expose audit state, and offer the accepted file
   only when the existing final PDF checker passes.
6. **Interface and documentation cleanup:** move the growing inline
   HTML/CSS/JavaScript out of the Python module into packaged static resources
   without adding a Node build chain; apply the paper-workbench layout and
   responsive/accessible behavior; then update `ARCHITECTURE.md` and
   `PORTABILITY.md` to describe the run-root controller and its verified
   platform boundary.

### Not included

- No hosted service, remote binding, accounts, authentication system, or
  multi-user scheduler.
- No browser-owned database, service worker, IndexedDB authority, or hidden
  configuration defaults that differ from the saved request.
- No automatic production-model selection and no new OCR, translation, or
  inpainting quality claim.
- No API-key storage in run files and no whole-PDF upload to OpenRouter.
  Milestone 6.5 used limited crops only. The later 2026-08-18 permission for
  individual full-page images is a separate planned benchmark and does not
  change what this completed milestone actually sent.
- No UI controls for internal JSON format caps or safety constants that are not
  genuine supported run choices.

### Done when

- Starting `origami-pdf serve` opens the run library, and restarting the server
  reconstructs every visible run state from disk.
- Uploading the 114-page sample through the real browser creates/reopens the
  expected organized by source-file hash run, reports 114 pages, preserves the exact source
  hash and read-only snapshot, and renders correct previews for PDF pages 1,
  74, and 114.
- Common and Advanced settings round-trip through
  `full-book/run.request.json`. `BookWorkflowConfig`, `ProofRunConfig`, and
  `FinalizerConfig` reproduce the same stage/final PDF checker identities as the
  equivalent library/CLI configuration; model request settings reproduce the
  same outbound payload and cache identity.
- The UI derives valid reasoning controls from selected-model metadata and
  serializes disabled, effort, budget, and mandatory reasoning exactly as
  specified above. It rejects only impossible combinations, such as a reasoning
  budget outside the model's range, too little room for the required JSON
  response, or an output reservation that leaves no input context.
- On a fresh run, selecting one non-reference page visibly adds the configured
  reference prerequisites, executes or reuses them before the requested page,
  and does not misreport them as user-selected work.
- With no API key, upload, preflight, previews, and configuration still work.
  At the first network stage the controller records `blocked_credentials`,
  leaves translation ledger entries pending, and shows one actionable message.
  Adding the key and choosing Resume continues without a retry reset.
- A browser-started seven-page representative run exercises the actual M5 Pro
  CPU pipeline. Page-scoped rail counts agree with the saved ledger,
  optional Correct shows `Not configured`, document-level states agree with
  their preflight/audit/final PDF checker files, and retries, cache hits, tokens,
  measured cost, and source/proof previews agree with saved evidence.
- Terminating the server during that representative run and then resuming does
  not repeat completed local stages or saved accepted billable requests.
  Cooperative stop lets already-submitted work settle, then both scheduler
  layers dispatch nothing after observing the stop signal and leave no false
  `complete` state. Retry tests prove eligible exhausted failures receive only
  the newly recorded allowance and final rule failures remain finished.
- A page failure or `needs_review` result remains visible, does not discard
  sibling-page evidence, and opens in the existing review editor. A full-book
  run may offer a warning-labeled review draft only after every source page has
  a official source-render fallback. A page subset offers its page files
  but clearly reports that no complete-book draft exists. An accepted PDF is
  not offered until the unchanged production final PDF checker passes.
- The existing accepted 114-page run opens without migration loss, its review
  files remain editable through the strict Milestone 6 routes, and its
  accepted PDF remains downloadable with the recorded SHA-256.
- Browser verification covers the real upload, settings, run, reconnect,
  stop/resume, review handoff, and download surfaces in Chromium at desktop and
  narrow widths, including keyboard navigation, visible focus, and non-color
  status text.
- Targeted behavior tests cover upload confinement/deduplication, request and
  proof/final PDF checker configuration identity, model-support mapping, the
  versioned text/image token bound and usage accounting, credential/route
  pre-dispatch blocking, prerequisite expansion, two-layer stop propagation,
  retry classification/reset, mutation exclusion, recovery, source-fallback
  coverage, and page/document progress view. The representative-page
  smoke files remain the behavioral proof; tests alone do not close the
  milestone.

### What was tested

- Chromium imported the real 114-page sample, preserved the expected
  source-file hash and read-only source copy, and rendered source pages 1, 74,
  and 114 through limited page/thumbnail caches.
- A seven-page request round-tripped reference prerequisites, context/output
  bounds, explicit reasoning budget, the ZDR routing toggle, and the complete
  strict request. The browser-started M5 Pro CPU run stopped
  cooperatively, survived a server restart, resumed without replaying
  completed local work, completed OCR for all seven selected pages, and
  finished at the expected reviewed-glossary check before any translation call.
- A controlled OpenRouter catalog refresh observed GLM 5.2's live context,
  output ceiling, supported reasoning efforts, and pricing snapshot. The saved
  request contains only server-cached observations for selected models;
  route/ZDR availability stays unknown when the catalog does not prove it.
  Failed refreshes retain the explicit unverified manual-ID path.
- The strict review editor opened from that blocked state. The existing
  audited 114-page run reopened in the run library as accepted; confined HEAD
  requests returned the recorded review draft and accepted PDF without
  downloading either large file into browser memory.
- Desktop and 390-pixel Chromium checks found no horizontal overflow, kept
  source/status/action text non-color-dependent, and exposed a visible
  three-pixel keyboard focus outline.
- `uv run pytest` passes all 754 tests. `ruff check`, `ruff format --check`,
  `pyright`, and `node --check src/origami_pdf/web/app.js` pass. Focused
  rules include active request/save exclusion, generation-safe completion,
  exact retry-attempt preservation, route-unavailable local-only execution,
  strict configured contrast, reasoning-token aggregation, usage view,
  trusted model snapshots, and response-path confinement.
- This closes the macOS M5 Pro browser/controller slice only. Linux x86_64,
  AMD/ROCm, additional browsers, and broader translation-quality claims remain
  later checks.

## Milestone 6.75 — Clean-room browser workflow hardening

**Status: complete on the current M5 Pro setup (2026-08-18).**

Prove that the packaged application works for a new local user without CLI
pipeline commands, manual run-file repair, or settings inherited from a
development checkout. This milestone hardens the Milestone 6.5 browser workflow
against the failures exposed by a real ten-page translation run; it does not
change the production-model or cross-platform claims.

### How to test it

- Build and install the application into a temporary environment with an empty
  run root. Copy the OpenRouter environment from the currently installed
  application, not from the development checkout; never expose, save, or log
  the API key.
- Drive import, configuration, execution, stop/resume, failure inspection,
  review handoff, and file access only through the real Chromium UI. Server
  startup and diagnostic inspection may use development tools, but no CLI
  pipeline command or manual file edit may advance the run.
- Import `Real Origami_ Art Paper - Fukui Hisao.pdf`, request PDF pages 1–10
  inclusive, and use the packaged default glossary without supplying a custom
  glossary file.
- Use `deepseek/deepseek-v4-flash-0731` for the configured text stages, disable
  ZDR routing, and enable the existing crop-image vision route. Do not send
  `provider.max_price` or enforce a guessed total budget; save and show measured
  OpenRouter usage and cost after each response.
- If one completed OpenRouter request costs more than $0.20, cooperatively stop
  further dispatch, preserve accepted work, investigate the request shape and
  routing evidence, fix the cause, and resume without replaying reusable paid
  results.
- Reproduce the first failure before changing its implementation. Apply
  source-level fixes, reinstall into another empty temporary environment, and
  repeat the complete browser workflow until it passes.

### Done when

- A fresh packaged install opens the run library, imports the real sample,
  reports 114 source pages, and saves a request for PDF pages 1–10 plus any
  visibly identified prerequisites.
- The saved request automatically binds the packaged default glossary. No
  copied glossary path, development-tree asset, prior run file, or manual
  record repair is required.
- Browser-visible defaults form a runnable request after the user supplies only
  the API key and source PDF. The selected model, ZDR state, crop-image
  permission, reasoning/output limits, and provider settings reach OpenRouter
  exactly as shown in the UI.
- Pages 1–10 advance through render, OCR, translation, meaning review, and
  available proof generation. A review-blocked page remains inspectable and
  does not turn unrelated pages into opaque failures.
- Every failed or blocked stage shows its exact page, stage, retry status,
  and actionable provider or local error in the workbench. A stage list count
  without the underlying reason is not sufficient.
- Refresh, server restart, cooperative stop, and resume reconstruct state from
  disk and reuse completed local stages and accepted billable responses.
- The workbench reports request counts, token usage, measured cost, cache reuse,
  and downloadable or reviewable page-subset files that agree with the
  saved summary files.
- A second clean installation repeats the pages 1–10 workflow without manual
  intervention. Chromium evidence and the generated run files are the
  acceptance proof; unit tests alone do not close this milestone.

### What was tested — 2026-08-18

- The final wheel was installed into a new Python 3.12 environment with an
  empty run root. Chromium imported the real 114-page sample and saved PDF pages
  1–10 plus visible prerequisites 13, 74, 81, and 112. The request used the
  packaged `glossary/accepted.json`; no custom glossary or prior run file
  was supplied.
- The saved request used `deepseek/deepseek-v4-flash-0731` for translation
  and meaning review, disabled ZDR, allowed limited crop uploads, enabled the
  reviewed OpenAI/Google corrective-vision route, and kept all three
  `workflow.*_price_policy` values null. No `provider.max_price` was sent.
- The clean run terminated as `needs_review`, not `failed`. Render, OCR, and
  translation completed for all 14 selected and prerequisite pages. Nine of ten
  requested pages produced saved page proofs; page 8 retained its working
  preview and exact corrective-review blocker after three limited invalid model
  responses. Pages 1–7 and 9–10 completed despite that blocker.
- The workbench reported every remaining review page with its exact stage and
  saved reason: corrective review on pages 8, 13, and 112, and minimum
  6-point/protected-geometry proof-fit blockers on prerequisite pages 74 and 81.
  No stage remained failed or running.
- OpenRouter evidence records 121 requests across 107 saved response
  receipts, including 22 billed responses rejected by strict validation.
  Measured spend was `$0.422566201`; the largest single response was
  `$0.01328668`, below the `$0.20` stop threshold. The workbench also reported
  744,582 total tokens, six limited retries, and two cache hits.
- Chromium visual checks compared source and English surfaces for pages 1, 8,
  and 10. Diagram geometry remained aligned; page 8 showed the source and
  working English preview side by side with dashed review boxes. The review
  report exposed nine rendered proofs and the blocked-page handoff.
- The clean run used only browser controls for import, request editing, save,
  start, progress/cost inspection, review navigation, and file inspection.
  No CLI pipeline command or manual run-file edit advanced it. This closes
  the clean-room macOS M5 Pro slice; Linux/AMD, broader document quality, and
  production-model claims remain later checks.

## Milestone 6.8 — Automatic repair, full-page vision comparison, and final approval

**Status (2026-08-18): engineering implementation complete; sample quality
acceptance remains open.**

This Mac milestone has four visible goals:

1. Compare full-page vision models on the same nine reviewed pages. The user has
   authorized single full-page images from the current sample, including on
   non-ZDR routes. Never send the PDF or more than one page per image request.
2. Add the product-wide per-document setting: **No vision images**, **Crops
   only**, or **Crops + full pages**.
3. Let models suggest translation and layout fixes, but let normal code check
   every suggestion before changing the official run files.
4. Finish a requested-page PDF in the browser, show the exact file, and allow
   acceptance only after the existing final checks pass.

The comparison uses PDF pages 1, 8, 9, 10, 13, 29, 74, 81, and 112. New
documents default to **No vision images**, but the full product allows its user
to select crops or crops plus full pages for any document they may process. A
saved pass/fail decision names the exact model, provider, prompt, image
preparation, privacy setting, and reviewed truth. Only a matching passing setup
may use full pages during normal repair. Full-page output begins as supporting
information; it does not replace YomiToku automatically.

Requested pages and extra context pages become different jobs. A context-only
page supplies translation or review information but is not typeset or included
in the requested-page PDF. The whole-book final PDF checker still requires all 114
pages.

Models may suggest a text change, layout change, another vision check, a
false-positive OCR decision, or escalation to the person reviewing the book.
The program checks preserve tokens, geometry, minimum 6 pt type, contrast,
residue, diagram protection, and file hashes before applying anything. Changed
text receives another independent meaning review.

The browser automatically enters limited repair, resumes after restart without
repeating saved paid calls, runs the correct final PDF checker, and shows a working
preview when blocked. Acceptance cannot hide meaning or layout failures. The
only accept-time waiver is the existing exact Japanese-residue waiver already
understood by the final PDF check. Accepted runs are frozen.

### Engineering result — 2026-08-18

The implementation now has strict versioned contracts for output scope and
context prerequisites, per-document vision permission, repair configuration,
proposal and receipt identity, convergent text/crop-vision/layout repair,
repair-session coordination, whole/subset finalization, immutable acceptance,
and post-acceptance export. The existing Workbench exposes canonical queue
evidence, inert proposals, exact reruns, measured costs, finalization state, and
pass-only acceptance. Accepted runs block every upstream mutation through the
shared run lock.

The nine-page full-page comparison ran on pages 1, 8, 9, 10, 13, 29, 74, 81,
and 112. Its final config ID is
`7525d63ce70474fb1c74db5afb36bd5827126ac54f292c87db5bd6ce3fc2ddcb`.
`openai/gpt-5.6-terra` through the pinned OpenAI route completed 0/9 requests
because OpenRouter returned no available endpoint. `google/gemini-3.7-flash`
through Google AI Studio produced 6/9 strict observations, cost
`$0.1849635`, and failed all three required hard cases. Its task-weighted CER
was `0.5660079882`, polygon F1 was `0.3777089783`, and strict completion was
`0.6666666667`. Both exact candidate identities therefore have saved
`repair_evidence=fail` and `ocr_layout_adapter=fail` decisions. Full-page
repair remains disabled; crop-only repair is the available vision path.

All persisted full-page report attempts total `$0.31847625` in measured network
cost; this includes the final run and an earlier strict-schema calibration run.
One successful manual schema probe preceded receipt persistence, so its exact
cost and generation ID are not recoverable with the non-management API key.
That exception is recorded as `needs_review` under
`benchmarks/vision-pages/terra-gemini-2026-08-18/diagnostics/` rather than being
silently included in or omitted from the final report.

An isolated pages-1–10 run now proves the quality boundary without modifying
the existing accepted 114-page artifacts. Pages 74 and 81 are recorded as
context-only OCR dependencies and are absent from the deliverable PDF. The
repair session settled `complete/resolved` with zero provider calls because the
current canonical queue had no P0/P1 blocker on those 12 scheduled pages. Page
8's reviewed, searchable text already contains the exact `IN` label, so no
model proposal was needed or fabricated.

Strict subset finalization passes all blocking checks for scope
`baecc2760485bc05951745e78c9b3e155b45dedb3e52cb0769ada26544c6b8a3`.
The 10-page translated PDF SHA-256 is
`c9058ee746792df92f4166855944e9b0afe16f3e8d22a6509df28ad0bce3bbb3`;
the source-reference PDF SHA-256 is
`73dcb7f6d77fb619c3a75e759e99ec57bac588d0c1d93165b3d1de67175868a6`;
and the passing audit SHA-256 is
`1bdc91f87a521a4218604c9e84a65fceb82a5d5cfd909bdd41cd2d165cb51d2d`.
The Workbench puts **Open final PDF**, **Retry**, and **Looks good** directly
below the run title. **Looks good** records the local OS account, accepts the
exact hash-bound snapshot, and locks the run; it has no separate reviewer or
comment form. Human acceptance remains deliberately pending because
implementation cannot click that decision for the user.

### Verification evidence — 2026-08-18

- `ruff check` and `pyright` pass with zero diagnostics.
- The repository suite passes: 988 tests.
- A wheel built from the final tree was installed into a new Python 3.12
  environment under `/tmp`; 137 core run-request, repair, coordinator,
  acceptance, manifest, and Workbench tests passed while importing only that
  installed wheel.
- The installed CLI inspected the real 114-page sample and reproduced its
  document SHA-256 and page geometry.
- Chromium exercised the packaged Workbench against the real run at 1600×1000
  and 1024×900. It had no horizontal overflow, labelled the current artifact
  `finalized` rather than `accepted`, hid acceptance/download controls without a
  current transaction, and exposed the stale review evidence as a named error
  instead of enabling mutation.
- The isolated pages-1–10 PDF contains 10 translated pages and 10 matching
  source-reference pages. Strict extraction on page 8 includes `IN Hannya Mask
  ▶p.102`; acceptance preflight snapshot
  `deeb3aa4b9d909c64a124374da05cd57fa4b65f9e954db0d9b3e96e13682c967`
  binds the exact PDF, queue, ledger, report, manifest, and audit hashes.
- Linux x86_64/AMD execution remains a Milestone 7 hardware gate.

### Done when

- the nine-page full-page comparison and pass/fail decision are saved;
- page 8's missing `IN` case is repaired automatically and passes review/proof;
- pages 74 and 81 do not block a pages-1–10 PDF when they are context-only;
- stop/restart repeats no finished paid request;
- the browser shows and accepts the exact searchable pages-1–10 PDF;
- blocked, stale, or already accepted work cannot be accepted or overwritten;
  and
- real Chromium checks pass on the M5 Pro.


## Milestone 7 — Linux x86_64 hardware portability check

### Status — host identification started on 2026-08-17; on-device check pending

The target is Fedora Linux on x86_64 with an AM5 Ryzen CPU and an AMD Radeon
RX 9070 XT 16 GiB. The exact Fedora release, CPU model, kernel, host memory,
driver, and runtime still require the physical machine. AMD's current ROCm
7.14.0 documentation identifies the GPU as RDNA 4 / `gfx1201`, but supports
that Radeon group only on named Ubuntu and RHEL releases; Fedora is not listed.
This does not block the required CPU path. It prevents an inferred ROCm support
claim.

`origami-pdf probe-platform` now writes a complete host report in one operation.
CPU mode records the distribution, kernel, Python/`uv` and lock state, CPU,
memory, DRM GPU IDs, VRAM, and driver without running or installing ROCm.
Explicit ROCm mode may run `rocminfo`, but seeing the GPU is not proof that a
specific integration or model works. No SSH target is available from the
development workstation, so the physical check remains pending.

The distributable Fedora workflow is now two archive-root scripts:
`bash install.sh` installs minimal system packages, a managed Python 3.12
environment, the locked core, the CPU host report, and YomiToku; `./launch.sh`
opens the browser workspace against the archive-local run root. The Linux lock
selects official `torch==2.9.1+cpu` and `torchvision==0.24.1+cpu` wheels and
contains no CUDA/NVIDIA distributions.

The complete installer passed in a clean Fedora 44 x86_64 Docker container:
Fedora `uv` 0.11.32 installed managed CPython 3.12.13, the locked core, the
strict CPU report, YomiToku 0.14.0, and CPU-only PyTorch/torchvision; package
imports and the CLI smoke passed. Script behavior also has local regression
coverage. This validates archive/package resolution, not the physical AM5/RX
9070 XT host, model-weight loading, representative-page OCR, or browser
interaction on Fedora.

### Work

- On the target, run the archive-root `bash install.sh`. It creates the locked core first and saves `.origami-pdf/platform.cpu.json` before installing the OCR extra.
- Inspect the report and installer CPU-only checks; retain the exact Fedora, CPU, memory, GPU, driver, Python, `uv`, and lock evidence.
- Run the same core behavior tests used on the M5 Pro.
- Smoke inspect/render and the representative-page cleanup, vector-typesetting, assembly, audit, and resume paths on Linux CPU.
- Run representative-page OCR only through a engine whose CPU dependency set is verified on that host; record unavailable candidates rather than substituting a fixture or incompatible wheel.
- Retain AMD's compatibility evidence: RX 9070 XT is listed as `gfx1201`, while Fedora is absent from the supported OS list for that Radeon group. Host driver/runtime provisioning remains outside the portable core environment.
- If ROCm is intentionally provisioned on Fedora, treat it as an exact-stack experiment. Probe candidate integrations individually and measure representative-page runtime, OCR/cleanup quality, peak host memory, and peak device memory before making any project support claim.
- Repeat the relevant M5 Pro CPU smoke with the same locked revision and compare saved rules and audit outcomes.

### Done when

- Core behavior tests and CPU smoke scenarios pass on both the M5 Pro/macOS setup and the exact Linux x86_64/Ryzen setup.
- Source bytes remain unchanged, and both summary files record source/file hashes, environment, resolved packages, engine decisions, fallbacks, and unavailable integrations.
- Linux output preserves page geometry, searchable text, region statuses, and audit semantics relative to the Mac setup; meaningful differences are retained as inspectable benchmark evidence.
- Optional ROCm support is claimed only for an integration/package/model combination that passes on-device support, memory, and representative-page checks. If none passes, the supported deployment remains CPU-only.
- No required path installs or depends on CUDA.

## Milestone 8 — Generalize to additional books

### Work

- Add input setups for full-page scans, mixed PDFs, vertical text, and degraded scans.
- Build rights-cleared regression fixtures for each setup.
- Tune layout/cleanup policies without hard-coding the first book.
- Validate overlap-based reconciliation of reviewed OCR false positives on a
  second book before treating it as a general residue-audit policy.
- Reassess dependency/model licenses before any broader distribution.

### Done when

- A second book runs without code changes.
- Book-specific terminology lives in glossary/config data, not source conditionals.
- Quality thresholds remain meaningful across document setups.

## Risks and what reduces them

| Risk | Consequence | Mitigation |
|---|---|---|
| Tiny Japanese labels are missed | Instructions remain untranslated | Two OCR candidates, lower-threshold detector pass, final-page residue OCR, human review list |
| OCR returns plausible wrong text | Fluent but incorrect translation | OCR disagreement, visual context, meaning reviewer, source crop in review report |
| English expands beyond source box | Covered diagrams or illegible type | concise glossary, safe-region expansion, minimum size, block instead of clip |
| Text mask erases arrows/fold lines | Instruction becomes wrong | character-level masks, protected geometry, outside-mask pixel audit |
| Inpainting invents structure | Diagram corruption | deterministic cleanup first, narrow masks, review file, generative engine only as escalation |
| Model choice changes over time | A result cannot be reproduced | Save the exact model and provider; use discovery only for comparison work |
| API sends a scan without permission | Privacy or rights problem | Every document has a saved No images / Crops / Crops + full pages choice; the default is no images; never send a PDF, use plugins, or log image bodies |
| OCR dependency license blocks future use | Rework/compliance risk | integration boundary, PaddleOCR fallback, record code/weight licenses |
| Whole-book cost or failure is large | Wasted spend and time | representative packet, text batch path, content-hash cache, recorded per-page cost, resume |
| Apple-only behavior reaches the core | Linux deployment fails | CPU-first rules, lazy optional integrations, setup-neutral tests, Linux hardware check |
| RX 9070 XT support or 16 GiB VRAM is treated as Fedora/integration compatibility | Unsupported ROCm packages or out-of-memory failures | retain the exact OS/driver/runtime boundary, probe each integration/model, and measure memory on-device |
| Optional engine silently selects a CUDA wheel | Broken or irreproducible environment | explicit engine states, no CUDA requirement, locked core environment, actionable unavailable errors |

## Immediate next action

Keep full-page repair disabled: neither exact candidate passed the saved
nine-page gate. The pages-1–10 subset is finalized and available in the
Workbench as an explicitly unaccepted final preview. The next action is the
user's visual review and immutable acceptance decision for that exact snapshot;
only that human act can create the acceptance transaction and unlock the
accepted download/export controls.

Keep the accepted M5 Pro run unchanged. The Fedora CPU and optional ROCm work in
Milestone 7 remains open for the physical Linux computer after this Mac work.
