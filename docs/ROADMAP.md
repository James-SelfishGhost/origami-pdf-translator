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
2. **Deployment profile:** Linux x86_64, Ryzen CPU, AMD GPU expected to have 12+ GB VRAM. The exact distribution, kernel, CPU, GPU, driver, and ROCm support status remain unknown. Repeat the same CPU suite on that host, then evaluate ROCm separately only after the hardware appears in AMD's compatibility guidance and each adapter passes an on-device probe.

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
  schemas, pinned route/pricing provenance, request/run budgets, and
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
- Enforce a configured per-request and per-run cost ceiling before scaling beyond the representative packet.
- No vision route becomes the default without a dated benchmark report containing exact model/provider slugs, output quality, latency, and actual OpenRouter cost.

## Milestone 3 — One-page cleanup and typesetting proof

### Status — first sample gate passed on PDF page 13; dense page 74 remains open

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

This closes only the page-13 Milestone 3 sample gate. PDF page 74 is not waived:
its load-bearing valley/mountain micro-labels have no safe box or connector at
the 6 pt minimum. The complete representative packet, full book, production
quality, and Linux/AMD gates remain open.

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

### Work

- Add bounded page/API concurrency and robust resume.
- Add progress, cost ceiling, failure summary, and independent page retry.
- Process terminology/reference pages first, then the full book.
- Review only after automated gates have produced a prioritized queue.
- Assemble the complete PDF and final audit package.

### Acceptance

- All 114 sample pages complete or are explicitly review-blocked; no silent skips.
- A stopped run resumes without repeating accepted OCR/translation/API work.
- Page count, order, and dimensions match the source.
- No unwaived Japanese remains.
- All audit failures are resolved or documented in a signed-off waiver file.
- The final PDF opens in at least two independent viewers and its English text can be copied.

## Milestone 6 — Local review UI

Build only after the JSON/revision contracts survive the representative packet and full-book run.

### Minimum UI

- page list sorted by severity;
- source and output page panes with synchronized zoom;
- region boxes and crop comparison;
- OCR alternatives and confidence;
- draft/reviewed English editor;
- glossary lookup and proposed term change;
- source-mask editor;
- accept/reject/waive actions with reasons; and
- re-run cleanup/typesetting/audit for one page.

### Acceptance

- UI decisions write the same revision files the CLI consumes.
- No state exists only in a browser database.
- The UI binds to localhost by default and does not expose scans externally.

## Milestone 7 — Linux x86_64 hardware portability gate

This milestone requires access to the actual deployment host. Until then, its hardware identity and all AMD acceleration results remain unverified.

### Work

- Record the exact Linux distribution, kernel, Ryzen CPU, AMD GPU/device identifier, available host memory/VRAM, driver, and any ROCm runtime.
- Recreate the Python 3.12 environment from the committed `uv` lock state without optional accelerator packages.
- Run the same core contract tests used on the M5 Pro.
- Smoke inspect/render and the representative-page cleanup, vector-typesetting, assembly, audit, and resume paths on Linux CPU.
- Run representative-page OCR only through a backend whose CPU dependency set is verified on that host; record unavailable candidates rather than substituting a fixture or incompatible wheel.
- Consult AMD's compatibility matrix for the exact GPU and distribution before any ROCm setup. Host driver/runtime provisioning remains outside the portable core environment.
- If ROCm is supported, probe candidate adapters individually and measure representative-page runtime, OCR/cleanup quality, peak host memory, and peak device memory. Do not prescribe a package combination before this evidence exists.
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
| API sends private/copyrighted scans | Privacy/rights exposure | local OCR, named crop pairs only, ZDR by default, explicit non-ZDR benchmark acknowledgement, no plugins/logged payloads |
| OCR dependency license blocks future use | Rework/compliance risk | adapter boundary, PaddleOCR fallback, record code/weight licenses |
| Whole-book cost or failure is large | Wasted spend and time | representative packet, text batch path, content-hash cache, budget ceiling, resume |
| Apple-only behavior reaches the core | Linux deployment fails | CPU-first contracts, lazy optional adapters, profile-neutral tests, Linux hardware gate |
| Unknown AMD device or 12+ GB estimate is treated as compatible | Unsupported ROCm packages or out-of-memory failures | record exact hardware, consult the current compatibility matrix, probe each adapter/model, measure peak memory |
| Optional backend silently selects a CUDA wheel | Broken or irreproducible environment | explicit backend states, no CUDA requirement, locked core environment, actionable unavailable errors |

## Immediate next action

Complete the remaining representative-page proofs without weakening the accepted
page-13 thresholds. PDF page 74 stays review-blocked until its load-bearing
valley/mountain micro-labels have a safe at-least-6-pt placement or connector.
Then assemble and audit the full representative packet. Keep the web UI,
114-page run, production claims, and Linux/AMD support blocked until their
separate quality, privacy, scale, and hardware gates pass.
