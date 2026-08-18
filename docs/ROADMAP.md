# Roadmap

The roadmap is benchmark-first. A complete but inaccurate pipeline is worse than a small proof that exposes where accuracy is lost.

## Definition of done for the project

For an authorized Japanese scanned origami PDF, the tool produces:

- a monolingual English PDF with the same page count, order, dimensions, and orientation;
- preserved diagrams, photographs, arrows, step numbers, measurements, labels, and fold lines;
- searchable/selectable English text;
- consistent, reviewed origami terminology;
- no unwaived Japanese detected by final-page OCR and Unicode audits;
- no clipping, unsafe overlaps, or changes outside approved text regions;
- a resumable run directory with source/translation/mask/render provenance;
- an audit/review report that identifies every waiver and unresolved uncertainty; and
- the CPU-only core contract tests and representative-page smoke path pass on both macOS Apple Silicon and Linux x86_64, with environment/backend provenance recorded.

“Within reason” means the pipeline may flag decorative marks, publisher logos, illegible pixels, or text whose safe removal would damage an illustration. It does not mean silently leaving ordinary Japanese instructions.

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

## Platform verification strategy

The runtime target is Python 3.12 managed with `uv`. CPU behavior is the compatibility baseline; CUDA is never required. Metal/MPS on Apple Silicon and ROCm on AMD hardware are optional backend accelerators and have separate capability gates.

The verification matrix has two physical profiles:

1. **Current development profile:** macOS Apple Silicon, M5 Pro, 64 GB unified memory. Run core tests and representative-page smoke scenarios CPU-only first. Exercise MPS only for an adapter/package/model combination that documents and passes that path.
2. **Deployment profile:** Fedora Linux on x86_64, AM5 Ryzen CPU (exact model pending), AMD Radeon RX 9070 XT 16 GiB (`gfx1201`). The exact Fedora release, kernel, CPU model, driver, and installed runtime remain unknown. Repeat the same CPU suite on that host. AMD's current ROCm 7.14.0 matrix lists the GPU but not Fedora for this Radeon group, so any ROCm path remains a separate, exact-stack experimental gate.

Tests must be profile-neutral and cover optional dependencies being absent, explicit unavailable-backend errors, configured CPU fallback, immutable source bytes, persisted data contracts, cleanup/typesetting/audit behavior, and resume. Cross-platform acceptance requires equivalent contracts and audit outcomes, not assumed byte-identical OCR/model output.

Only the current Mac can be executed during the initial milestones. Linux CPU and any AMD/ROCm claim remain a later hardware gate in Milestone 7; passing the Mac profile does not waive or imply that result. See `docs/PORTABILITY.md`.

## Milestone 0 — Project scaffold and preflight

### Work

- Create a Python 3.12 `uv` project and package layout.
- Make CPU-only execution the dependency and behavior baseline; keep OCR/inpainting frameworks optional and lazily imported.
- Record OS/kernel/architecture, Python/`uv` and lock state, CPU/GPU identity, requested/selected backend, probe result, package/runtime versions, and model/weight checksums in run provenance.
- Add typed configuration and versioned manifest models.
- Add immutable source hashing and PDF preflight.
- Detect image-only versus mixed pages.
- Implement canonical page extraction/render with page-box metadata.
- Add content-addressed run directories and atomic stage writes.
- Add a generated private-artifact ignore policy.

### Acceptance

- Inspecting the sample reports 114 pages and detects the absence of usable text.
- Canonical images for the representative set match the browser-rendered pages in orientation, crop, and aspect ratio.
- Re-running preflight does not duplicate artifacts.
- The source PDF hash and bytes never change.
- On the current M5 Pro, the CPU-only core tests and inspect/render smoke path pass with accelerator extras absent and environment provenance recorded.
- The equivalent Linux x86_64 smoke remains an explicit Milestone 7 hardware gate, not a claim made by local completion.

## Milestone 1 — Japanese OCR bakeoff

### Work

- Implement one OCR adapter contract.
- Add YomiToku and PaddleOCR/PP-StructureV3 adapters.
- Optionally run manga-ocr only on difficult, already-detected crops.
- Normalize polygons, reading order, confidence, script, and provenance.
- Build a small manually reviewed transcription set for representative regions.
- Generate side-by-side OCR visualizations and disagreement reports.

### Metrics

- Character error rate on reviewed regions.
- Text-region recall: how many real Japanese regions were detected.
- False-region rate on diagrams/blank areas.
- Reading-order accuracy.
- Polygon quality for glyph masking and typesetting anchors.
- Runtime and peak host memory on the Apple M5 Pro CPU path; repeat the same measurements on Linux x86_64 CPU at the hardware gate. Record device memory separately for any verified accelerator.

### Acceptance

- Every obvious instruction/label on the representative set is detected or explicitly listed as a miss.
- The selected default has the best task-weighted result, not merely the lowest paragraph character error.
- Tiny-label failures and hallucinations are understood well enough to define fallback rules.
- Raw and normalized results are reproducible from pinned versions/configuration.
- Missing or incompatible optional dependencies produce an explicit unavailable result or a configured, documented CPU fallback; they never trigger silent accelerator-wheel selection.
- Results identify the exact tested platform/backend. No MPS, ROCm, or AMD GPU support is inferred from a CPU result.

### Status — macOS CPU gate passed provisionally on 2026-08-15

The seven-page packet completed with pinned package/model provenance, strict normalized outputs, deterministic overlays, and 109 inspectable disagreements. YomiToku lite was about 15 times faster than PaddleOCR and used 3.19 GiB rather than 42.36 GiB isolated maximum RSS. The reviewed page-9 text scored 0.0000 versus 0.0522 CER. YomiToku lite is the provisional sample default; PaddleOCR is not an acceptable full-page portable fallback at its measured memory footprint. Extend independently drawn truth beyond page 9 and run the same gate on Linux before treating this as a production OCR selection.

## Milestone 2 — Contextual translation and glossary

### Status — macOS text/review gate and controlled crop evidence passed provisionally on 2026-08-16

- Reviewed glossary: 38 entries with exact OCR provenance; 31 accepted, 2
  candidate, and 5 rejected.
- `z-ai/glm-5.2` completed the seven-page, 167-region text packet in 147.15
  seconds for $0.0158245344 with no image uploads. After independent review and
  the nine-region crop-evidence resolution, the packet contains 130 accepted,
  33 revised, 4 graphical `false_positive`, and 0 `needs_review`; no critical
  error was accepted. A `false_positive` preserves its source pixels, receives
  no cleanup mask, and receives no English.
- The controlled `benchmark-vision-crops` workflow uploaded only nine named,
  rights-cleared crop pairs. All calls explicitly used `--no-zdr`, strict
  schemas, pinned route/pricing provenance, recorded cost estimates, and
  content-hash caching. Gemini 3.7 Flash confirmed 9/9 decisions with strict
  results; Gemini 3.1 Flash Lite and Gemini 2.5 Flash supplied usable
  corroboration. Qwen3-VL and GPT-5.6 Luna routes returned HTTP 404, which is
  availability evidence rather than a quality result.
- The aggregate at
  `runs/7d201977239a1e2f7cece383bf507c7b407c0025041c34435ef61c070db745b3/benchmarks/translation/report.json`
  records 65 unique attempts, 26 successes, 39 failures, and $0.04309195 actual
  network cost.
- DeepSeek V4 Flash completed only 4 pages before failing the latency gate.
  DeepSeek V4 Pro repeatedly returned HTTP 429 and completed only one page.
  Neither incomplete text route was scored as a packet.
- **Open:** no crop-vision route is a production default. ZDR production
  approval, broader books, full-page/full-book quality, and Linux/AMD remain
  separate gates.

The later full-book glossary retains 38 accepted terms. Those accepted bindings
now ship as the `origami-fukui-v1` default for new runs and lower-level packet
translation. The bundle omits the source-book evidence passages and unaccepted
candidates; each run receives its own document-bound copy, and terminology
conflicts remain review items.

### Work

- Define the strict translation and semantic-review schemas.
- Extract candidate terminology from the fold-reference pages and repeated phrases.
- Create an accepted glossary with source-page provenance.
- Add an OpenRouter adapter with explicit model configuration, configurable retention policy, usage/cost capture, output bounds, and schema validation.
- Implement text-only batch translation for high-confidence OCR. Prefer benchmarked budget models.
- Add synchronous vision translation/review only for regions where text-only processing cannot resolve the source or diagram context.
- Add content-hash caching and prompt/model versioning.
- Benchmark current text models on the same reviewed page packet for fidelity, latency, and measured cost.
- Before uploading any crop, benchmark current leading budget and premium vision
  models—including available OpenAI, Google Flash, Anthropic, and strong
  open-model routes—on the same rights-cleared crop packet. Premium models are
  comparison ceilings, not automatic defaults; full-page uploads are out of
  scope.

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

### Acceptance

- One result maps to every requested region ID with no missing/extra IDs.
- Reviewed glossary terms are consistent across the packet.
- No source numbers, Latin labels, or measurements disappear.
- Critical semantic errors are zero in the accepted representative packet.
- All unresolved ambiguities are blocked as `needs_review`.
- Re-running with unchanged inputs makes no new billable request.
- Record the conservative per-request estimate and the measured per-page and per-packet cost; costs are reported, never capped.
- No vision route becomes the default without a dated benchmark report containing exact model/provider slugs, output quality, latency, and actual OpenRouter cost.

## Milestone 3 — One-page cleanup and typesetting proof

### Status — page-13 sample gate passed; dense page 74 stayed blocked until Milestone 4

The accepted artifact is
`runs/7d201977239a1e2f7cece383bf507c7b407c0025041c34435ef61c070db745b3/proofs/page-0013-v3/proof.pdf`
(SHA-256 `733f3fd5e467091a4e7e7e78782ae9f409b91f315c288d6583daebcc9951f503`),
with schema-4 audit evidence at
`runs/7d201977239a1e2f7cece383bf507c7b407c0025041c34435ef61c070db745b3/proofs/page-0013/audit.json`
(SHA-256 `49cab7b4b3029f40baff1734fb26a9505cc610d2aebd311669b3b0dca6d31aaf`).
All 10 blocking checks pass. The page has 22 placements over 38 dispositions,
6–14.5 pt fonts, four safe box expansions, two preserved embedded markers,
minimum contrast 5.1053:1, no visual/protected overlap, and searchable English.
The YomiToku CPU audit processed 38 OCR regions in 4.675220125 seconds with zero
Japanese residue. Crop-specific visual QA judged it presentable.

This closed only the page-13 Milestone 3 sample gate. At this point PDF page 74
was still blocked and not waived: its load-bearing valley/mountain micro-labels
had no safe box or connector at the 6 pt minimum. That blocker was cleared only
in Milestone 4, and only through three reviewed layout revisions on that page
whose English lands at exactly 6.0 pt minimum type; no threshold was lowered.
The residual risk those revisions accepted — that a reader may associate a
repositioned valley/mountain label with the wrong crease — survives as a
recorded nonblocking Milestone 4 review finding, not as a removed constraint.
The full book, production quality, and Linux/AMD gates remain open.

### Work

- Generate source glyph masks from character/word geometry.
- Implement uniform-background reconstruction.
- Implement line/texture-aware deterministic cleanup.
- Keep optional LaMa/IOPaint escalation behind a lazy adapter with explicit CPU, verified-accelerator, and unavailable states; do not assume AMD/ROCm compatibility.
- Detect protected diagram regions and safe text expansion areas.
- Implement vector English overlay with embedded fonts, wrapping, fitting, and minimum-size enforcement.
- Assemble one output page with its original PDF dimensions.

### Acceptance

- Japanese is visibly removed from the selected dense page.
- Arrows, crease lines, step numbers, and diagram edges remain intact.
- English is searchable/selectable.
- No English is clipped, below the minimum readable size, or overlapping protected content.
- Pixel differences outside approved mask/replacement regions stay below the selected threshold.
- A generated review sheet shows source, masks, cleaned page, translated page, and audit findings.

## Milestone 4 — Representative packet end to end

### Status — macOS representative-packet gate passed on 2026-08-16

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
- 167 detected source regions carry 167 explicit dispositions, exactly one per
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
  with per-region provenance for every correction.
- Every assembled page is pixel-identical at 300 dpi to the page proof that was
  audited, so assembly introduced no visual change of its own.
- The assembled PDF keeps source page boxes and packet order, yields selectable
  English, and carries private metadata that records the source hash and no
  source path.
- `uv run ruff check .`, `uv run pyright`, and `uv run pytest -q` (309 tests)
  pass on the M5 Pro.
- A full packet render originally took 552.06 seconds. A `cProfile` run accounted
  for 522.253 of 575.323 profiled seconds in 216 full-page Pillow
  `ImageFilter.MaxFilter` calls used for mask dilation. Exact support-bounded
  dilation reduced the same clean render to 36.78 seconds (15.0 times faster
  than the original observed run) on the M5 Pro. All 15 checks still pass and
  the translated PDF, reference PDF, audit JSON, and report HTML retain the
  accepted hashes above. GPU offload is therefore not justified for this path.
- `render-packet` now writes atomic `progress.json` state before and after each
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
the Milestone 5, 7, and 8 gates.

### Work

- Run all 6–10 representative pages through the complete pipeline.
- Add Japanese Unicode and final-page re-OCR residue audits.
- Add geometry, coverage, visual-diff, page-structure, and searchability audits.
- Add revision/waiver files for human decisions.
- Generate a static HTML report and a packet PDF.

### Acceptance

- Every detected Japanese region has one explicit disposition.
- No unwaived Japanese is found by the final-page audit.
- All page dimensions/order match their source pages.
- The packet passes visual-integrity and searchability checks.
- A technically informed reviewer can follow the translated packet without referring to Japanese text.
- Every manual correction is preserved as an explicit revision with provenance.

## Milestone 5 — Full-book run

**Status (2026-08-16): engineering-complete; quality acceptance moved to
Milestone 6.** The production orchestration path completed the 114-page M5 Pro
run through render, OCR, translation, semantic review, corrective crop vision,
revision, and proof attempts. Translation and semantic review cover all 114
pages with resumable model/provider/token/cost evidence. Thirteen bounded
non-ZDR crop pairs were explicitly authorized for diagram ambiguity; no full
page or PDF was uploaded.

The run retains 46 unresolved translation regions across 33 pages. Proof audit
passes on 15 pages, blocks 66, and leaves 33 translation-blocked pages pending.
The deterministic review queue contains 472 findings for Milestone 6. A
114-page `REVIEW DRAFT / NOT ACCEPTED` PDF was assembled with 12 translated
proof pages and 102 immutable source-render fallbacks; its manifest enumerates
every substitution and preserves the production finalizer's refusal to emit an
accepted PDF. Review-draft SHA-256:
`d19381045b3c1bec44f7251fbb012a27f0dd42270e54080d8fccba82c06d74a1`.

Malformed or length-limited primary translation chunks have a
provenance-preserving GPT-5.6 Terra fallback. Optional `vision_correct` submits
only bounded crops for eligible ambiguity and feeds evidence through the normal
semantic scorecard. Milestone 6 now owns human adjudication, layout tuning,
per-page re-render, and final quality acceptance.

### Work

- Add bounded page/API concurrency and robust resume.
- Add progress, cost reporting, failure summary, and independent page retry.
- Process terminology/reference pages first, then the full book.
- Review only after automated gates have produced a prioritized queue.
- Assemble the complete PDF and final audit package.

### Acceptance

- All 114 pages reached an explicit stage disposition; none was silently
  skipped.
- Interrupted translation/review resumed without repeating accepted API work.
- The non-accepted review draft preserves source page count, order, dimensions,
  orientation, and per-page source/proof provenance.
- Every unresolved semantic, OCR, residue, layout, and artifact finding remains
  visible in the deterministic Milestone 6 queue.
- Production finalization requires the canonical full-book stage report to be
  complete and still applies all document geometry, residue, visual-integrity,
  and searchability audits. The derived queue is diagnostic, not a second
  source of finalization truth; the review draft remains non-accepted.

## Milestone 6 — Local review UI

Build from the persisted full-book review draft and queue. This milestone owns
human quality acceptance; it must not hide or auto-waive Milestone 5 blockers.

### Status — accepted on the M5 Pro profile (2026-08-17)

- [x] `serve-run` provides the fixed-loopback review editor and live, no-store
  projections for the persisted queue, source fallback, regions, evidence,
  editable decision sheets, and queue refresh.
- [x] The browser keeps working previews non-authoritative, writes complete
  strict review artifacts atomically, rejects stale evidence, and reruns only
  the affected page stages.
- [x] Corrective review and page-level proof reruns settled every blocking
  translation, cleanup, marker-protection, text-fit, and residue finding
  without lowering a production threshold.
- [x] The rebuilt queue has zero unresolved P0 or P1 findings. It retains 218
  nonblocking P2 advisory findings for provenance and future inspection.
- [x] The strict production finalizer passes all 15 book checks across all 114
  pages: inputs, correction provenance, residue waivers, page proofs, region
  coverage, geometry, visual integrity, raster and Unicode residue,
  readability, page boxes, order, searchability, and reproducibility.
- [x] Six exact detector false positives are human-waived with crop-bound
  evidence: photographed product lettering on page 14; a turn-over arrow on
  page 79; a dotted leader bead on page 96; two directional-arrow dots on page
  98; and the crossbar of step number 11 on page 100. Masking any of them would
  damage preserved photographic content, diagram geometry, or a step label.
- [x] Chromium rendered pages 1, 103, and 114 correctly; macOS Quick Look
  independently rendered the accepted PDF; Preview opened the same artifact.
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
- prefer a persisted translated proof, but show a labeled browser-only working
  overlay when strict proof rendering is blocked;
- keep working previews non-authoritative and out of persisted stages, audits,
  and finalizer inputs;
- show region highlights only when a reviewer selects an issue or OCR region;
- keep detailed evidence and mutation controls collapsed during ordinary book
  browsing;
- show OCR alternatives, backend disagreement, confidence, source/neighbor
  text, and bounded vision evidence where present;
- edit draft/reviewed English, glossary applicability, cleanup geometry,
  residue decisions, and evidence-bound finding decisions through strict
  server artifacts;
- rerun valid one-page stage combinations without finalizing the book; and
- update live queue counts without making browser state authoritative.

### Acceptance — complete on the M5 Pro profile

- [x] Resolved, corrected, or explicitly waived every blocking translation and
  proof finding with exact evidence.
- [x] Rebuilt the live queue with zero unresolved P0/P1 items and passed every
  document audit; confirmed or stale decisions did not count as resolution.
- [x] Ran the strict production finalizer for all 114 source pages and completed
  PDF QA for source geometry, page order, selectable English, and unwaived
  Japanese residue.
- [x] Opened the resulting candidate with independent PDF viewer engines and
  recorded explicit human acceptance.

## Milestone 6.5 — Browser-first local workflow

**Status: implemented and verified on the current M5 Pro profile
(2026-08-17).** The web app is now the normal entry point after the local
server starts. The browser may start, observe, stop, resume, and review work,
but persisted run artifacts remain authoritative. The CLI remains available
for automation and recovery; this milestone does not fork the pipeline into a
second browser-only implementation.

### Product flow

1. Start `origami-pdf serve`, which binds only to `127.0.0.1` and opens a
   run-library page. Keep `serve-run RUN_DIR` as a direct recovery/debugging
   entry point.
2. Drop or choose a PDF. The server streams it into a private temporary file,
   hashes it, creates or reopens the content-addressed run, preserves the
   immutable `source.pdf`, and runs preflight.
3. Show the cover quickly, then fill a page contact sheet as bounded preview
   images become available. Selecting a page opens a larger source preview.
4. Configure the run. Common controls stay visible; every supported
   user-facing run setting remains available under Advanced.
5. Start translation. The same full-book stage worker runs in the background
   while the browser shows exact persisted stage/page progress, current work,
   retries, cache reuse, token usage, and recorded cost.
6. When automated work settles, move directly into the existing review
   workspace. Findings may produce a review draft without killing the run.
   Only the accepted final PDF remains subject to the existing audit gates.

### Settings

Persist a strict, versioned `full-book/run.request.json` before execution. It
is the authoritative configuration artifact and contains:

- `BookWorkflowConfig` for rendering, OCR, model, routing, chunking, reference,
  scheduling, and retry choices;
- a new strict `ProofRunConfig` containing `CleanupConfig`, `TypesetConfig`,
  post-clean OCR, and proof-render settings; and
- a new strict `FinalizerConfig` containing only supported audit tolerances,
  with the fixed acceptance floors enforced by its schema.

The request also binds the source document, requested and prerequisite pages,
model capability/pricing snapshots, and the bounded-crop upload toggle. The
proof stage hashes the complete `ProofRunConfig`; final audit/finalizer
provenance hashes the complete `FinalizerConfig`. Unsaved browser state is
never runnable configuration.

The main setup surface exposes:

- ZDR on/off, with ZDR on by default and a plain explanation of what changes;
- translation, semantic-review, and corrective-fallback models;
- maximum request context, maximum output tokens, and reasoning control;
- OCR profile/device, raster DPI, and optional bounded crop correction;
- API concurrency, local page workers, and bounded attempts; and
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
- informational review-queue inclusion.

A partial page selection automatically includes every configured reference page
needed by translation. The UI labels these as prerequisites and separates them
from the pages the user requested; it may reuse already-settled reference
artifacts, but it may not silently omit an unsettled prerequisite.

The model picker reads and caches OpenRouter model metadata. It shows context
length, pricing snapshot, reasoning controls, and route availability for the
selected privacy mode. Manual model IDs remain possible. The app records an
unverified capability warning instead of inventing support.

`request_context_limit_tokens` is a per-model-stage planning limit, not a
post-hoc prompt truncation switch. Each request records
`input_token_estimator_version = "utf8-byte-envelope-v1"`. For text stages,
the deterministic planning bound counts one token per UTF-8 byte of the entire
canonical context-bearing request envelope: message roles/content, the system
prompt, inserted glossary/page context, and strict response schema. It then
adds a fixed 4,096-token provider chat-template reserve plus 256 tokens per
message for separators or model-specific wrappers not visible in the request.
For vision, add the existing versioned model-specific image-token estimate
rather than counting base64 bytes. Authentication and routing headers are
outside model context and are excluded.

The request builder chunks regions before a network call so this bound plus
`max_output_tokens` fits the selected context window. Provider-reported prompt
tokens are persisted as measured usage but never used retroactively to justify
an oversized request. If an eligible provider still rejects the exact request
for context length before producing a generation, rechunk it more narrowly
without truncating content; a one-region rejection becomes an inspectable
configuration block. A future native tokenizer or changed envelope reserve
must use a new estimator version that enters configuration/cache identity.
`max_output_tokens` maps to OpenRouter `max_tokens` and covers both reasoning
and the visible strict-JSON response.

Each model stage persists one `ReasoningConfig`:

- a non-reasoning model omits the `reasoning` object;
- optional reasoning disabled sends `effort: "none"` with `exclude: true`;
- effort mode sends the exact supported effort with `exclude: true`;
- budget mode sends `max_tokens: N` with `exclude: true`; and
- a model whose metadata says reasoning is mandatory cannot select disabled.

A direct reasoning budget must fit inside the output ceiling and leave the
schema-output reserve calculated for the requested regions. The response
records reported reasoning tokens when the provider supplies them; otherwise
that field remains unknown rather than estimated. Measured provider cost wins;
fallback estimation prices the complete completion-token count as output.
Model, context, output, reasoning, routing, and prompt choices enter
stage/cache identity.

Secrets still come only from `OPENROUTER_API_KEY` or a later OS-key-store
adapter. The UI reports whether credentials are available but never reads a
secret back into browser state, persists it, or includes it in logs.

### Execution and progress

- Add a run-root server API for listing runs, accepting one local upload,
  reading/writing the run request, starting/stopping/resuming one run, and
  projecting progress. Every route remains same-origin, loopback-only, bounded,
  and path-confined.
- Stream uploads instead of reading a PDF into memory. Enforce local
  file-size/page-count limits, atomically adopt the hashed source snapshot, and
  reopen an identical prior run rather than duplicate or overwrite it.
- Call the orchestration library directly from a background coordinator; do
  not shell out to the CLI. Reuse the per-run mutation lock so review edits,
  page reruns, and whole-book execution cannot race.
- Persist the submitted request and job state before starting work. On server
  restart, recover from the full-book ledger, progress artifacts, request
  hashes, and cache; browser memory never decides whether work completed.
- Before dispatching any network-backed stage, probe credential and selected
  route availability. If unavailable, persist the document job as
  `blocked_credentials` or `blocked_route` and leave its next page-stage ledger
  entries pending; do not invoke the worker and do not turn configuration
  absence into a final page failure. Resume repeats the probe after the
  environment or request changes.
- Project plain stages in pipeline order. Render, Read Japanese, Translate,
  Review, Correct, and Build pages map respectively to the ledger's `render`,
  `ocr`, `translate`, `revise`, optional `vision_correct`, and `proof` entries;
  each shows exact page counts by ledger state. Correct shows `Not configured`
  when absent. Prepare, Audit, and Finish are document-level states from the
  persisted job/preflight, aggregate audit, and finalizer artifacts; they show
  one state rather than invented page counts.
- Show a page contact sheet with per-page state. The selected page shows its
  source immediately and the best available English proof or labeled working
  overlay as soon as one exists.
- Show elapsed time, current page/stage, retries, cache hits, request/token
  counts, and measured cost from persisted manifests. Do not promise an ETA
  until enough completed work exists to calculate one honestly.
- `Stop after current work` is cooperative. Persist `stopping`, propagate one
  cancellation signal through the outer page scheduler and the inner
  translation/review dispatchers, let already-submitted calls/page writes
  settle, and check the signal before either layer dequeues or submits more
  work. The stopped job records the exact cutoff and remains resumable.
- `Retry eligible failures` writes an atomic retry decision naming each exact
  failed stage entry, prior attempt count, input/config identities, reviewer
  reason, and a fresh bounded attempt allowance. Only failures classified
  retryable, or entries invalidated by a changed upstream artifact/config, are
  reset. Final invariant failures remain review items and cannot be replayed by
  repeatedly clicking retry. Accepted API work remains reusable.
- Keep no-store polling for the first implementation. Server-sent events or a
  frontend build system add no required behavior here.

### User experience

- Use a quiet paper-workbench layout: run library, page contact sheet, large
  page preview, and a fold-line stage rail. The source pages are the dominant
  visual material; cards and decorative dashboard chrome are not.
- Keep Common and Advanced settings on one page with short labels and inline
  consequences. Do not create a multi-step approval wizard.
- Warnings do not block upload, preview, configuration, or review. Hard stops
  are limited to conditions where execution cannot be correct: invalid PDF,
  unsafe/unwritable storage, impossible token limits, missing credentials when
  a network stage starts, unsupported selected backend, or a concurrent
  canonical mutation.
- Translation/review/proof findings settle as `needs_review` and lead to an
  inspectable review draft. They do not abort unrelated pages. Existing
  geometry, residue, searchability, and visual-integrity checks still gate the
  label “accepted”; the UI must not weaken or hide them.
- Keep text short, controls keyboard accessible, focus visible, and status
  distinguishable without color. Use precise actions such as `Start
  translation`, `Stop after current work`, `Resume`, `Review findings`, and
  `Download accepted PDF`.

### Implementation slices

1. **Contracts:** add the versioned run-request/job/retry models,
   `ProofRunConfig`, `FinalizerConfig`, and per-stage context/output/reasoning
   settings; feed the complete values into OpenRouter payloads, request
   planning, proof/finalizer configuration hashes, provenance, and cache
   identity.
2. **Run library and upload:** add `serve`, the run list, streamed local
   import/deduplication, preflight, and progressive source previews.
3. **Settings:** add model metadata/capability projection, Common/Advanced
   forms, strict server validation, and atomic request persistence.
4. **Runner:** add the in-process background coordinator, cancellation checks
   in both scheduler layers, explicit retry-reset decisions, prerequisite-page
   expansion, and ledger-derived progress/cost APIs.
5. **Review and finish:** route settled runs into the Milestone 6 editor,
   preserve working-preview labels, enforce source-fallback coverage for a
   complete review draft, expose audit state, and offer the accepted artifact
   only when the existing finalizer passes.
6. **Interface and documentation cleanup:** move the growing inline
   HTML/CSS/JavaScript out of the Python module into packaged static resources
   without adding a Node build chain; apply the paper-workbench layout and
   responsive/accessible behavior; then update `ARCHITECTURE.md` and
   `PORTABILITY.md` to describe the run-root coordinator and its verified
   platform boundary.

### Non-goals

- No hosted service, remote binding, accounts, authentication system, or
  multi-user scheduler.
- No browser-owned database, service worker, IndexedDB authority, or hidden
  configuration defaults that differ from the persisted request.
- No automatic production-model selection and no new OCR, translation, or
  inpainting quality claim.
- No API-key storage in run artifacts and no whole-PDF upload to OpenRouter.
  Optional vision correction continues to send only explicitly enabled,
  bounded crops.
- No UI controls for internal schema caps or safety constants that are not
  genuine supported run choices.

### Acceptance

- Starting `origami-pdf serve` opens the run library, and restarting the server
  reconstructs every visible run state from disk.
- Uploading the 114-page sample through the real browser creates/reopens the
  expected content-addressed run, reports 114 pages, preserves the exact source
  hash and read-only snapshot, and renders correct previews for PDF pages 1,
  74, and 114.
- Common and Advanced settings round-trip through
  `full-book/run.request.json`. `BookWorkflowConfig`, `ProofRunConfig`, and
  `FinalizerConfig` reproduce the same stage/finalizer identities as the
  equivalent library/CLI configuration; model request settings reproduce the
  same outbound payload and cache identity.
- The UI derives valid reasoning controls from selected-model metadata and
  serializes disabled, effort, budget, and mandatory reasoning exactly as
  specified above. It rejects only impossible combinations, such as a budget
  outside the model-supported range, a budget that leaves no schema-response
  reserve, or an output reservation that leaves no input context.
- On a fresh run, selecting one non-reference page visibly adds the configured
  reference prerequisites, executes or reuses them before the requested page,
  and does not misreport them as user-selected work.
- With no API key, upload, preflight, previews, and configuration still work.
  At the first network stage the coordinator records `blocked_credentials`,
  leaves translation ledger entries pending, and shows one actionable message.
  Adding the key and choosing Resume continues without a retry reset.
- A browser-started seven-page representative run exercises the actual M5 Pro
  CPU pipeline. Page-scoped rail counts agree with the persisted ledger,
  optional Correct shows `Not configured`, document-level states agree with
  their preflight/audit/finalizer artifacts, and retries, cache hits, tokens,
  measured cost, and source/proof previews agree with persisted evidence.
- Terminating the server during that representative run and then resuming does
  not repeat completed local stages or persisted accepted billable requests.
  Cooperative stop lets already-submitted work settle, then both scheduler
  layers dispatch nothing after observing the stop signal and leave no false
  `complete` state. Retry tests prove eligible exhausted failures receive only
  the newly recorded allowance and final invariant failures remain settled.
- A page failure or `needs_review` result remains visible, does not discard
  sibling-page evidence, and opens in the existing review editor. A full-book
  run may offer a warning-labeled review draft only after every source page has
  a canonical source-render fallback. A page subset offers its page artifacts
  but clearly reports that no complete-book draft exists. An accepted PDF is
  not offered until the unchanged production finalizer passes.
- The existing accepted 114-page run opens without migration loss, its review
  artifacts remain editable through the strict Milestone 6 routes, and its
  accepted PDF remains downloadable with the recorded SHA-256.
- Browser verification covers the real upload, settings, run, reconnect,
  stop/resume, review handoff, and download surfaces in Chromium at desktop and
  narrow widths, including keyboard navigation, visible focus, and non-color
  status text.
- Targeted contract tests cover upload confinement/deduplication, request and
  proof/finalizer configuration identity, model-capability mapping, the
  versioned text/image token bound and usage accounting, credential/route
  pre-dispatch blocking, prerequisite expansion, two-layer stop propagation,
  retry classification/reset, mutation exclusion, recovery, source-fallback
  coverage, and page/document progress projection. The representative-page
  smoke artifacts remain the behavioral proof; tests alone do not close the
  milestone.

### Verification record

- Chromium imported the real 114-page sample, preserved the expected
  content-addressed identity and read-only snapshot, and rendered source pages
  1, 74, and 114 through bounded page/thumbnail caches.
- A seven-page request round-tripped reference prerequisites, context/output
  bounds, explicit reasoning budget, the ZDR routing toggle, and the complete
  strict request. The browser-started M5 Pro CPU run stopped
  cooperatively, survived a server restart, resumed without replaying
  completed local work, completed OCR for all seven selected pages, and
  settled at the expected reviewed-glossary gate before any translation call.
- A controlled OpenRouter catalog refresh observed GLM 5.2's live context,
  output ceiling, supported reasoning efforts, and pricing snapshot. The saved
  request contains only server-cached observations for selected models;
  route/ZDR availability stays unknown when the catalog does not prove it.
  Failed refreshes retain the explicit unverified manual-ID path.
- The strict review editor opened from that blocked state. The existing
  audited 114-page run reopened in the run library as accepted; confined HEAD
  requests returned the recorded review draft and accepted PDF without
  downloading either large artifact into browser memory.
- Desktop and 390-pixel Chromium checks found no horizontal overflow, kept
  source/status/action text non-color-dependent, and exposed a visible
  three-pixel keyboard focus outline.
- `uv run pytest` passes all 754 tests. `ruff check`, `ruff format --check`,
  `pyright`, and `node --check src/origami_pdf/web/app.js` pass. Focused
  contracts include active request/save exclusion, generation-safe settlement,
  exact retry-attempt preservation, route-unavailable local-only execution,
  strict configured contrast, reasoning-token aggregation, usage projection,
  trusted model snapshots, and response-path confinement.
- This closes the macOS M5 Pro browser/coordinator slice only. Linux x86_64,
  AMD/ROCm, additional browsers, and broader translation-quality claims remain
  later gates.

## Milestone 6.75 — Clean-room browser workflow hardening

**Status: complete on the current M5 Pro profile (2026-08-18).**

Prove that the packaged application works for a new local user without CLI
pipeline commands, manual run-artifact repair, or settings inherited from a
development checkout. This milestone hardens the Milestone 6.5 browser workflow
against the failures exposed by a real ten-page translation run; it does not
change the production-model or cross-platform claims.

### Verification protocol

- Build and install the application into a temporary environment with an empty
  run root. Copy the OpenRouter environment from the currently installed
  application, not from the development checkout; never expose, persist, or log
  the API key.
- Drive import, configuration, execution, stop/resume, failure inspection,
  review handoff, and artifact access only through the real Chromium UI. Server
  startup and diagnostic inspection may use development tools, but no CLI
  pipeline command or manual artifact edit may advance the run.
- Import `Real Origami_ Art Paper - Fukui Hisao.pdf`, request PDF pages 1–10
  inclusive, and use the packaged default glossary without supplying a custom
  glossary file.
- Use `deepseek/deepseek-v4-flash-0731` for the configured text stages, disable
  ZDR routing, and enable the existing bounded-crop vision route. Do not send
  `provider.max_price` or enforce a speculative total budget; persist and show
  measured OpenRouter usage and cost after each response.
- If one completed OpenRouter request costs more than $0.20, cooperatively stop
  further dispatch, preserve accepted work, investigate the request shape and
  routing evidence, fix the cause, and resume without replaying reusable paid
  results.
- Reproduce the first failure before changing its implementation. Apply
  source-level fixes, reinstall into another empty temporary environment, and
  repeat the complete browser workflow until it passes.

### Acceptance

- A fresh packaged install opens the run library, imports the real sample,
  reports 114 source pages, and saves a request for PDF pages 1–10 plus any
  visibly identified prerequisites.
- The saved request automatically binds the packaged default glossary. No
  copied glossary path, development-tree asset, prior run artifact, or manual
  record repair is required.
- Browser-visible defaults form a runnable request after the operator supplies
  only the API key and source PDF. The selected model, ZDR state, bounded-crop
  permission, reasoning/output limits, and routing settings reach OpenRouter
  exactly as shown in the UI.
- Pages 1–10 advance through render, OCR, translation, semantic review, and
  available proof generation. A review-blocked page remains inspectable and
  does not turn unrelated pages into opaque failures.
- Every failed or blocked stage shows its exact page, stage, retry disposition,
  and actionable provider or local error in the workbench. A stage rail count
  without the underlying reason is not sufficient.
- Refresh, server restart, cooperative stop, and resume reconstruct state from
  disk and reuse completed local stages and accepted billable responses.
- The workbench reports request counts, token usage, measured cost, cache reuse,
  and downloadable or reviewable page-subset artifacts that agree with the
  persisted manifests.
- A second clean installation repeats the pages 1–10 workflow without manual
  intervention. Chromium evidence and the generated run artifacts are the
  acceptance proof; unit tests alone do not close this milestone.

### Verification record — 2026-08-18

- The final wheel was installed into a new Python 3.12 environment with an
  empty run root. Chromium imported the real 114-page sample and saved PDF pages
  1–10 plus visible prerequisites 13, 74, 81, and 112. The request used the
  packaged `glossary/accepted.json`; no custom glossary or prior run artifact
  was supplied.
- The persisted request used `deepseek/deepseek-v4-flash-0731` for translation
  and semantic review, disabled ZDR, allowed bounded crop uploads, enabled the
  reviewed OpenAI/Google corrective-vision route, and kept all three
  `workflow.*_price_policy` values null. No `provider.max_price` was sent.
- The clean run terminated as `needs_review`, not `failed`. Render, OCR, and
  translation completed for all 14 selected and prerequisite pages. Nine of ten
  requested pages produced persisted page proofs; page 8 retained its working
  preview and exact corrective-review blocker after three bounded invalid model
  responses. Pages 1–7 and 9–10 completed despite that blocker.
- The workbench reported every remaining review page with its exact stage and
  persisted reason: corrective review on pages 8, 13, and 112, and minimum
  6-point/protected-geometry proof-fit blockers on prerequisite pages 74 and 81.
  No stage remained failed or running.
- OpenRouter evidence records 121 requests across 107 persisted response
  receipts, including 22 billed responses rejected by strict validation.
  Measured spend was `$0.422566201`; the largest single response was
  `$0.01328668`, below the `$0.20` stop threshold. The workbench also reported
  744,582 total tokens, six bounded retries, and two cache hits.
- Chromium visual checks compared source and English surfaces for pages 1, 8,
  and 10. Diagram geometry remained aligned; page 8 showed the source and
  working English preview side by side with dashed review boxes. The review
  report exposed nine rendered proofs and the blocked-page handoff.
- The clean run used only browser controls for import, request editing, save,
  start, progress/cost inspection, review navigation, and artifact inspection.
  No CLI pipeline command or manual run-artifact edit advanced it. This closes
  the clean-room macOS M5 Pro slice; Linux/AMD, broader document quality, and
  production-model claims remain later gates.

## Milestone 7 — Linux x86_64 hardware portability gate

### Status — host identification started on 2026-08-17; on-device gate pending

The target is Fedora Linux on x86_64 with an AM5 Ryzen CPU and an AMD Radeon
RX 9070 XT 16 GiB. The exact Fedora release, CPU model, kernel, host memory,
driver, and runtime still require the physical machine. AMD's current ROCm
7.14.0 documentation identifies the GPU as RDNA 4 / `gfx1201`, but supports
that Radeon group only on named Ubuntu and RHEL releases; Fedora is not listed.
This does not block the required CPU path. It prevents an inferred ROCm support
claim.

`origami-pdf probe-platform` now produces a strict atomic host report. CPU mode
records the distribution, kernel, Python/`uv` and lock state, CPU, memory, DRM
GPU IDs, VRAM, and driver without executing or installing ROCm. Explicit ROCm
mode may run `rocminfo`, but its success is only runtime visibility evidence.
No SSH target is available from the development workstation, so the physical
gate remains pending.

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

- On the target, run the archive-root `bash install.sh`. It creates the locked core first and persists `.origami-pdf/platform.cpu.json` before installing the OCR extra.
- Inspect the report and installer CPU-only checks; retain the exact Fedora, CPU, memory, GPU, driver, Python, `uv`, and lock evidence.
- Run the same core contract tests used on the M5 Pro.
- Smoke inspect/render and the representative-page cleanup, vector-typesetting, assembly, audit, and resume paths on Linux CPU.
- Run representative-page OCR only through a backend whose CPU dependency set is verified on that host; record unavailable candidates rather than substituting a fixture or incompatible wheel.
- Retain AMD's compatibility evidence: RX 9070 XT is listed as `gfx1201`, while Fedora is absent from the supported OS list for that Radeon group. Host driver/runtime provisioning remains outside the portable core environment.
- If ROCm is intentionally provisioned on Fedora, treat it as an exact-stack experiment. Probe candidate adapters individually and measure representative-page runtime, OCR/cleanup quality, peak host memory, and peak device memory before making any project support claim.
- Repeat the relevant M5 Pro CPU smoke with the same locked revision and compare persisted contracts and audit outcomes.

### Acceptance

- Core contract tests and CPU smoke scenarios pass on both the M5 Pro/macOS profile and the exact Linux x86_64/Ryzen profile.
- Source bytes remain unchanged, and both manifests record source/artifact hashes, environment, resolved packages, backend decisions, fallbacks, and unavailable adapters.
- Linux output preserves page geometry, searchable text, region dispositions, and audit semantics relative to the Mac profile; meaningful differences are retained as inspectable benchmark evidence.
- Optional ROCm support is claimed only for an adapter/package/model combination that passes on-device capability, memory, and representative-page checks. If none passes, the supported deployment remains CPU-only.
- No required path installs or depends on CUDA.

## Milestone 8 — Generalize to additional books

### Work

- Add input profiles for full-page scans, mixed PDFs, vertical text, and degraded scans.
- Build rights-cleared regression fixtures for each profile.
- Tune layout/cleanup policies without hard-coding the first book.
- Validate overlap-based reconciliation of reviewed OCR false positives on a
  second book before treating it as a general residue-audit policy.
- Reassess dependency/model licenses before any broader distribution.

### Acceptance

- A second book runs without code changes.
- Book-specific terminology lives in glossary/config data, not source conditionals.
- Quality thresholds remain meaningful across document profiles.

## Risks and mitigations

| Risk | Consequence | Mitigation |
|---|---|---|
| Tiny Japanese labels are missed | Instructions remain untranslated | Two OCR candidates, lower-threshold detector pass, final-page residue OCR, human queue |
| OCR returns plausible wrong text | Fluent but incorrect translation | OCR disagreement, visual context, semantic reviewer, source crop in review report |
| English expands beyond source box | Covered diagrams or illegible type | concise glossary, safe-region expansion, minimum size, block instead of clip |
| Text mask erases arrows/fold lines | Instruction becomes wrong | character-level masks, protected geometry, outside-mask pixel audit |
| Inpainting invents structure | Diagram corruption | deterministic cleanup first, narrow masks, review artifact, generative backend only as escalation |
| Model choice changes over time | Non-reproducible quality | explicit slugs/providers, model discovery only for benchmark, record resolved endpoint |
| API sends private/copyrighted scans | Privacy/rights exposure | local OCR, named crop pairs only, ZDR by default, explicit persisted routing choice, no plugins/logged payloads |
| OCR dependency license blocks future use | Rework/compliance risk | adapter boundary, PaddleOCR fallback, record code/weight licenses |
| Whole-book cost or failure is large | Wasted spend and time | representative packet, text batch path, content-hash cache, recorded per-page cost, resume |
| Apple-only behavior reaches the core | Linux deployment fails | CPU-first contracts, lazy optional adapters, profile-neutral tests, Linux hardware gate |
| RX 9070 XT support or 16 GiB VRAM is treated as Fedora/adapter compatibility | Unsupported ROCm packages or out-of-memory failures | retain the exact OS/driver/runtime boundary, probe each adapter/model, and measure memory on-device |
| Optional backend silently selects a CUDA wheel | Broken or irreproducible environment | explicit backend states, no CUDA requirement, locked core environment, actionable unavailable errors |

## Immediate next action

Preserve the accepted M5 Pro artifact and its complete run evidence without
replaying billable work. On the physical Fedora host, first persist the CPU
`probe-platform` report and record the exact AM5 CPU, release, kernel, memory,
driver, and lock state. Then run the CPU-only representative-page and contract
gates. Treat RX 9070 XT / `gfx1201` ROCm work as a separate exact-stack
experiment because AMD's current supported Radeon OS list omits Fedora; do not
infer adapter support from the GPU listing or a successful `rocminfo` call.
