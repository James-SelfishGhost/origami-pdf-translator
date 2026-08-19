# Research: Japanese Scan-to-English PDF Translation

**Research date:** 2026-08-15

**Scope:** Japanese scanned origami books, English output, page fidelity, local Python implementation, optional OpenRouter models

## Short answer

No reviewed project already does everything this tool needs for the sample.

The safest approach is a clear sequence:

1. extract or render each page without losing quality;
2. compare Japanese OCR tools on the same pages;
3. translate text in reading order with nearby steps and origami terms;
4. have a separate review check the meaning;
5. remove only the Japanese text pixels, not nearby diagram lines;
6. place searchable English in the available space; and
7. scan the finished pages again and compare them with the source.

Start with a command-line tool that saves every page result. Add the browser on
top of those files. A browser cannot fix weak OCR, damaged diagrams, or a
translation whose source cannot be traced.

## Local sample findings

File: `test_documents/Real Origami_ Art Paper - Fukui Hisao.pdf`

Observed facts:

- 114 pages.
- 21,969,431 bytes (about 21 MB).
- Metadata contains only an empty producer value.
- The repository reader reports incomplete text extraction on all 114 pages.
- Page 1 has one raster image and zero extractable characters.
- Visual inspection covered the cover and representative early, middle, and late instruction pages.

Representative content includes:

- a cover made from photographs and Japanese title text;
- fold-notation reference pages with many small labels;
- model introductions with white text on colored bands and paragraph prose;
- dense numbered diagrams with nearby Japanese action labels;
- photographs embedded among vector-like line drawings;
- pre-existing Latin letters, measurements, page numbers, arrows, dotted crease lines, and symbols.

The sample is not a born-digital text PDF. A translator that only replaces PDF text objects will have nothing useful to replace.

### Consequences

- OCR recall for tiny annotations matters as much as paragraph accuracy.
- Region coordinates and reading order are essential. Plain extracted text is insufficient.
- Text removal must distinguish glyphs from arrows and fold lines.
- English labels often need concise domain terminology to fit without covering diagrams.
- The early fold-reference pages are valuable glossary material and should be processed before model chapters.
- Final QA must examine the rendered page, not only the translation JSON.

## Candidate tools

| Tool | What it provides | Fit for this project | Important limits / license | Decision |
|---|---|---|---|---|
| **YomiToku** | Japanese-specific OCR, layout analysis, reading-order estimation, tables, JSON/Markdown/searchable-PDF output; supports vertical text and 7,000+ Japanese characters | Strong primary OCR candidate for printed Japanese instructional pages; lightweight CPU mode is relevant on Apple Silicon | Software/models are governed by CC BY-NC-SA plus a restrictive commercial-use guideline. Downstream users must review those separate terms; this engine is not a commercial default | Benchmark as a non-commercial primary OCR candidate |
| **PaddleOCR / PP-StructureV3** | Apache-2.0 OCR and document layout stack; Japanese support; fine-grained coordinates; broad PDF/image parsing | Strong secondary OCR/layout candidate and commercially permissive fallback | Larger and more complex stack. General document benchmarks do not establish accuracy on this specific book | Benchmark against YomiToku |
| **PP-DocTranslation** | PP-StructureV3 parsing plus LLM translation; glossary/few-shot hooks; accepts OpenAI-compatible model services | Useful baseline for OCR, reading order, and terminology-aware translation; OpenRouter may fit through its configurable OpenAI-compatible base URL | Documented translation result is structured Markdown, with optional DOCX export—not a repaired page-faithful English scan. It does not solve glyph removal or diagram-safe typesetting | Evaluate as a baseline/component, not final renderer |
| **manga-ocr** | Apache-2.0 Japanese recognizer robust to vertical/horizontal text, furigana, image backgrounds, fonts, and low-quality scans | Useful fallback recognizer for difficult cropped labels | It is a recognizer, not a detector/layout engine, and its own documentation warns it may hallucinate text on blank images | Optional crop-level fallback only |
| **OCRmyPDF / Tesseract** | Mature scanned-PDF handling, repair, deskew, and searchable OCR layer | Good ingest/preflight baseline and possible output packaging aid | Tesseract may misorder complex layouts and does not infer paragraphs/headings; it does not translate or remove source text | Keep as a diagnostic/baseline, not core OCR |
| **PDFMathTranslate / BabelDOC** | Layout-preserving PDF translation, many model engines, CLI/UI, document intermediate representation | Useful architectural reference for separation of parsing, translation, and rendering | Scientific-document focus; the project paper identifies weak scanned-PDF OCR, while BabelDOC’s OCR workaround is described as suitable only for black text on white backgrounds. Both codebases are AGPL-3.0 | Do not fork as the initial foundation |
| **manga-image-translator** | End-to-end image text detection, OCR, translation, LaMa-style inpainting, rendering, glossary, CLI/web modes | Closest open-source reference for the complete image replacement flow | Manga-specific detectors/renderers and a large configuration surface; GPL-3.0. Dense instructional pages differ from speech balloons | Study algorithms and behavior; do not copy code casually |
| **IOPaint** | Apache-2.0 batch image inpainting with LaMa and Apple Silicon support | Practical optional engine where flat/texture reconstruction cannot erase glyphs cleanly | Model weights may have separate licenses; generative inpainting can damage fold lines and must be masked/audited tightly | Optional escalation engine |

## Existing project analysis

### PDFMathTranslate and BabelDOC

PDFMathTranslate is a strong solution for scientific PDFs with native text. Its architecture—layout parsing, translation middleware, caching, and re-rendering—is relevant. Its paper also states that the then-current version could not handle scanned PDFs without adequate OCR. The paper’s comparison notes OCR in a community fork, and current repositories continue to evolve, so this is not a claim that all later versions lack OCR.

BabelDOC now detects heavily scanned files and has an OCR workaround. Its own option description limits that workaround to black text on white backgrounds and covers original text with white rectangles. The sample has colored title bands, small text next to diagrams, and mixed photographic/line-art regions, so a rectangle-based workaround cannot be the main strategy.

### PaddleOCR PP-DocTranslation

PP-DocTranslation is the most relevant newly available baseline. It:

- uses PP-StructureV3 for page parsing;
- includes Japanese/vertical-document layout models;
- returns page structure, coordinates, OCR, Markdown, and images;
- accepts custom translation instructions, output rules, and glossary examples; and
- supports a configurable OpenAI-compatible LLM service.

However, the documented translated file is Markdown; the visual parse endpoint can export DOCX. Neither output replaces source Japanese within the scanned page while preserving the original diagram composition. It may substantially reduce the amount of parsing and translation code needed, but it does not remove the custom cleanup/typesetting requirement.

### Japanese OCR choice

YomiToku is purpose-trained for Japanese documents and exposes document layout plus OCR. This is a better task match than manga-only recognition or generic Tesseract. PaddleOCR is still essential as a comparison because:

- it is Apache-2.0;
- current models explicitly support Japanese and vertical text;
- PP-StructureV3 exposes detailed coordinates; and
- the best result may be an ensemble or per-region fallback.

Do not select by project popularity or published aggregate benchmark. Score the representative pages in `docs/ROADMAP.md` for character error, missed regions, reading order, and box quality.

Both candidates are installable as optional extras: `uv sync --extra ocr-yomitoku` and `uv sync --extra ocr-paddle` (pinned to `paddlepaddle==3.3.1` plus `paddleocr[doc-parser]==3.7.0`, current Python 3.12–compatible releases per public PyPI metadata). Installation only establishes package availability; both stacks may download model weights on first real use. The integrations now record the resolved packages, setup toggles, model cache identities, licenses, sizes, and SHA-256 checksums.

### Representative OCR bakeoff — 2026-08-15

The first macOS Apple Silicon CPU comparison used one-based PDFs 1, 9, 10, 13, 74, 81, and 112 at 300 dpi. Both engines used the same rendered page files. YomiToku used its lite setup; PaddleOCR used an OCR-only Japanese server-model setup with document orientation, unwarping, formula, table, chart, seal, region, and textline-orientation models disabled.

| Engine | Regions | OCR runtime | Isolated wall time | Isolated max RSS |
|---|---:|---:|---:|---:|
| YomiToku 0.14.0 lite | 167 | 10.81 s | 17.06 s | 3.19 GiB |
| PaddleOCR 3.7.0 / PaddlePaddle 3.3.1 | 180 | 165.51 s | 175.38 s | 42.36 GiB |

The manually reviewed page-9 transcription contained ten regions. YomiToku scored 0.0000 CER, 1.0000 region recall, 0.0000 false-region rate, and 1.0000 reading-order accuracy. PaddleOCR scored 0.0522 CER, 0.8000 recall, 0.1111 false-region rate, and 1.0000 reading-order accuracy. The truth polygons were seeded from YomiToku and accepted by visual review, so YomiToku’s 1.0000 polygon IoU and PaddleOCR’s 0.7553 polygon IoU are not an independent geometry comparison.

The seven-page disagreement file contains 109 records: 70 overlapping regions
with different text and 39 regions found by only one OCR engine. PaddleOCR found
some useful tiny labels and step numbers, especially on PDFs 10 and 74.
YomiToku grouped paragraphs and instruction blocks more naturally. Both missed
or disagreed on tiny labels. PaddleOCR was about 15 times slower and used too
much memory to serve as the normal CPU fallback.

**Decision:** use YomiToku lite as the temporary OCR default for this sample on
the Mac. Keep PaddleOCR for comparisons. Test it on small crops only after a
memory-limited crop comparison. Add independently reviewed truth beyond page 9
before claiming production OCR quality. Linux CPU and AMD/ROCm remain untested.

## OpenRouter findings

OpenRouter’s current documentation supports the project’s needed model operations:

- Python SDK and direct `/api/v1/chat/completions` access;
- local image input as base64 data URLs for vision-capable models;
- multiple images in one request, subject to model/provider limits;
- strict JSON-JSON format response formats on compatible endpoints;
- programmatic model discovery instead of hard-coded “best model” assumptions;
- per-request Zero Data Retention routing with `provider.zdr: true`; and
- a text-only asynchronous Batch API with a 24-hour window and typically 50% token pricing.

Recommended routing:

- use text-only batches for high-confidence OCR regions after a model has been benchmarked;
- use synchronous multimodal calls for low-confidence OCR, ambiguous labels, or diagram-dependent instructions;
- require structured-output-capable endpoints and validate again locally;
- pin an explicit model slug and record the resolved provider for reproducibility;
- select the production model from project evaluations, not a dated recommendation in documentation; and
- enable ZDR and avoid unrelated plugins/tools for copyrighted/private scans.

The Batch API currently rejects images and files, so page-aware vision review cannot be moved into that cheaper path unchanged.

### Text-model packet benchmark — 2026-08-15

The seven-page YomiToku packet contains 167 regions. All routes received the same
accepted glossary, neighboring-page policy, strict response JSON format, 8,192-token
output allowance, and no images or hidden reasoning tokens.

- `z-ai/glm-5.2` through StreamLake completed in 147.15 seconds. It used 18,204
  prompt and 13,788 completion tokens and cost $0.0158245344. The initial
  text-only independent review accepted 130 regions, revised 28, and blocked 9
  OCR-corrupted or diagram-dependent regions before the crop-evidence phase
  below.
- `deepseek/deepseek-v4-flash-0731` completed 4/7 pages and 82/167 regions for
  $0.004746213 in retained files. One recorded page took 275.66 seconds.
  Blocking the initially observed 4-token/s provider did not make the full packet
  pass the latency check.
- `deepseek/deepseek-v4-pro-0813` repeatedly returned HTTP 429 and completed only
  the 3-region cover page. The retained page cost $0.00985248 and took 57.10
  seconds. It was not editorially scored as a packet.

Endpoint prices differ materially within one model slug. On 2026-08-15 the
maximum listed input/output prices per million tokens were $0.28/$0.56 for Flash,
$1.32/$3.96 for V4 Pro, and $2.31/$7.26 for GLM 5.2. Those pinned observations
drive conservative per-request estimates and fallback cost accounting.

Version 0.1.4 also sent those maxima as `provider.max_price`. The Milestone 6.75
clean-room browser run showed that materializing a disabled policy during a
read-only view could invalidate the saved request/job pair, while the endpoint
filter itself could reject an otherwise usable route. The default now omits
`provider.max_price` and lets OpenRouter sort eligible providers by throughput.
The user may still save and send a reviewed explicit ceiling. Measured
OpenRouter cost wins over every estimate.

### Controlled crop-vision benchmark — 2026-08-16

`benchmark-vision-crops` was used only for the nine text-review regions that
needed diagram or source-image evidence. For each named OCR region, it generated
a limited source/diagram crop pair locally; no full page was uploaded. Every
candidate pinned an exact model, provider, endpoint tag, UTC pricing snapshot,
input/output/reasoning prices, image-token accounting rule, and output-token
parameter. The workflow required a timeout, strict response JSON format, local report
validation, and content-hash caching. Every candidate request is estimated and
every billed cost recorded, but no dollar ceiling rejects a request.
Cache identity includes crop/request content, prompt/JSON format,
route/prices, privacy mode, and output policy; an identical successful request
does not make another network call.

All runs explicitly used `--no-zdr` and record `zdr=false`. This is an
acknowledged non-ZDR benchmark on rights-cleared crops, not a production privacy
decision. The official aggregate is
`runs/7d201977239a1e2f7cece383bf507c7b407c0025041c34435ef61c070db745b3/benchmarks/translation/report.json`.
It deduplicates one repeated request SHA-256 and records 65 unique attempts, 26
successes, 39 failures, and $0.04309195 actual network cost.

On 2026-08-18, the user confirmed that the current 114-page sample is not
private and authorized both relevant crops and individual full-page images on
configured vision endpoints, including non-ZDR routes. This did not authorize
the PDF or a multi-page upload. The product now persists **No vision images**,
**Crops only**, or **Crops + full pages** per document; new documents default
to no images and the choice never carries to another document.

The full-page route was implemented behind an exact saved benchmark gate and
tested on pages 1, 8, 9, 10, 13, 29, 74, 81, and 112. No candidate passed:

| Exact candidate route | Strict pages | Measured cost | Key result |
|---|---:|---:|---|
| `openai/gpt-5.6-terra` / OpenAI | 0/9 | $0 | OpenRouter returned HTTP 404/no available endpoint for every page |
| `google/gemini-3.7-flash` / Google AI Studio | 6/9 | $0.1849635 | Task-weighted CER 0.5660, polygon F1 0.3777, all three hard cases failed |

The final config ID is
`7525d63ce70474fb1c74db5afb36bd5827126ac54f292c87db5bd6ce3fc2ddcb`.
Gemini used 58,462 total tokens over 107.465 seconds. Its three failed pages
were one provider 503 and two strict content/geometry rejections; failures were
persisted rather than repaired or clamped. Both exact identities have saved
fail decisions for repair evidence and OCR/layout use. Normal repair therefore
remains crop-only.

The persisted full-page reports total `$0.31847625` in measured network cost
across calibration and final runs. One successful manual schema probe preceded
receipt persistence; its exact cost and generation ID could not be recovered
because OpenRouter's account-activity endpoint requires a management key. A
`needs_review` exception artifact records that accounting gap. The final report
cost in the table is therefore exact for that config, not a claim about the
complete account charge.

| Route | Crop result | Actual cost | Interpretation |
|---|---:|---:|---|
| `google/gemini-3.7-flash` / `google-ai-studio` | 9/9 valid JSON responses | $0.03016425 | Confirmed all nine final decisions |
| `google/gemini-3.1-flash-lite` / `google-ai-studio` | 9/9 usable responses in v2 | $0.0073145 | Corroborating crop evidence; v1 also retained six provider-pin and three invalid-JSON responses |
| `google/gemini-2.5-flash` / `google-ai-studio` | 8 valid responses; 1 invalid-JSON response safely rejected | $0.0056132 | Usable corroboration with one correctly rejected response |
| `qwen/qwen3-vl-30b-a3b-instruct` / tested Alibaba, Novita, and Novita BF16 routes | 0/19; HTTP 404 | $0 | Availability evidence only |
| `openai/gpt-5.6-luna` / tested OpenAI and Azure routes | 0/10; HTTP 404 | $0 | Availability evidence only |

On 2026-08-17 the user selected `openai/gpt-5.6-terra` as the default
corrective-vision primary with `google/gemini-3.7-flash` as fallback. The
fallback retains its 9/9 sample evidence above; the primary selection is a
configuration decision, not representative-page quality evidence for Terra.

The final independent re-audit changed neither a decision nor English text and
left no blocker. Across the seven pages, all 167 regions are now partitioned as
130 accepted, 33 revised, 4 graphical `false_positive`, and 0 `needs_review`;
no critical error was accepted. `false_positive` means the reviewed crop is a
diagram mark rather than Japanese: its source pixels remain untouched, no mask
is generated, and no English is placed. These findings are specific to the nine
crops and do not establish full-page, full-book, or production quality for any
vision model.

## Translation quality strategy

A single Japanese-to-English call per text box will produce fluent but inconsistent instructions. The translation unit should be an ordered page or logical step group.

Each request should include:

- stable region IDs and source OCR;
- OCR alternatives/confidence;
- preceding/following instructions;
- the current origami glossary;
- page title/model name;
- visual evidence allowed by the selected path: named source/diagram crop pairs
  now, or one authorized full-page image after that path is built and passes its
  required comparison;
- explicit rules to preserve numbers, measurements, labels, and fold direction; and
- a strict response JSON format with uncertainty and review fields.

A second pass should verify semantic fidelity, not rewrite for style. It should specifically compare:

- fold direction and fold type;
- reference point or edge;
- layer count;
- repeat/symmetry instructions;
- ordering words such as “then,” “open,” “return,” and “turn over”; and
- the translation’s fit with the diagram.

Model agreement is not proof, but disagreement alone is not a defect either.
Raw secondary-OCR comparison evidence should stay advisory until exact crop
adjudication or downstream semantic evidence shows that meaning, a proper name,
measurement, label, or diagram reference is at risk.

### Full-book blocker review

The 2026-08-16 manual cross-section found four distinct populations:

- secondary PaddleOCR output was generally weaker than the selected YomiToku
  primary on the sampled pages; 96 raw disagreements were comparison evidence,
  not 96 proven OCR defects;
- meaning review found real problems such as `ロ.70` versus `p.70`, a missing
  arrow, a wrong pinch-fold term, and omitted instruction text, but also carried
  already-applied structured corrections forward as permanent blockers;
- 66 proof failures reduced to 47 minimum-font text-fit failures, 7 cleanup-mask
  overlaps, 8 marker-preservation failures, and 4 residue audits; and
- three residue audits were isolated `・` punctuation OCR, while page 29
  visibly retained the Japanese paper name `格紙`/likely `楮紙` and remains a
  real OCR/translation correction.

The automation consequence is to preserve the strict geometry, residue,
searchability, and visual-integrity checks while making meaning review
convergent: apply structured corrections, rereview the effective English,
escalate exact OCR/diagram crops to vision, and retry text fit with concise
layout-aware English or deterministic region grouping.

## Rendering findings

The source page must remain the visual ground truth. The safest output strategy is:

1. extract the full-page image losslessly when possible;
2. otherwise render at a controlled resolution and preserve the original separately;
3. create glyph-level or line-level masks from OCR geometry;
4. reconstruct simple flat/ruled backgrounds deterministically;
5. use constrained inpainting only for complex regions;
6. render English as vector text over the cleaned background; and
7. assemble pages without changing page boxes.

Do not cover every OCR paragraph with an opaque rectangle. That would erase arrows, leader lines, fold geometry, or background texture on many sample pages.

## QA findings

“No Japanese left” needs two complementary checks:

1. scan all accepted translation strings and extracted PDF text for Hiragana, Katakana, half-width Katakana, and CJK ideographs; and
2. re-render and re-OCR every output page, then report Japanese-script detections with coordinates and crops.

The second check catches Japanese that remains in page pixels. It will still have false negatives, so a page contact sheet and targeted human review remain required.

Visual integrity should compare source and output outside the union of approved source-text masks and English replacement regions. Changes to step numbers, arrows, or fold lines outside those regions are failures.

### First accepted cleanup/typesetting proof — PDF page 13

The final sample proof is
`runs/7d201977239a1e2f7cece383bf507c7b407c0025041c34435ef61c070db745b3/proofs/page-0013-v3/proof.pdf`
(SHA-256 `733f3fd5e467091a4e7e7e78782ae9f409b91f315c288d6583daebcc9951f503`).
Its version-4 record is
`runs/7d201977239a1e2f7cece383bf507c7b407c0025041c34435ef61c070db745b3/proofs/page-0013/audit.json`
(SHA-256 `49cab7b4b3029f40baff1734fb26a9505cc610d2aebd311669b3b0dca6d31aaf`).
All 10 blocking audits pass: readability and page boxes; extractable English;
Unicode and raster residue; exact region statuses; minimum font size;
contrast; protected-region overlap; and visual integrity outside masks.

The proof has 22 placements over 38 statuses. Fonts range from 6 to 14.5 pt;
four replacement boxes expand safely; two embedded markers are preserved and
protected separately from their surrounding text; minimum measured contrast is
5.1053:1; and there is no English/visual/protected overlap. The YomiToku CPU
audit processed 38 OCR regions in 4.675220125 seconds and found zero Japanese
residue. Crop-specific visual QA judged the result presentable. This demonstrates
mixed-marker protection on one M5 Pro sample page, not general
production readiness.

PDF page 74 was an explicit negative result at this stage: its load-bearing
valley/mountain micro-labels had no safe box or connector that could hold
English at or above 6 pt without damaging diagram associations. It was unblocked
only in the Milestone 4 packet, by three reviewed layout revisions whose English
lands at exactly 6.0 pt. The minimum-size and visual-integrity checks were not
waived, and the accepted risk that a repositioned label reads against the wrong
crease is retained as a nonblocking review finding.

## Deterministic rendering performance — 2026-08-16

The accepted seven-page `render-packet` run initially took 552.06 seconds on the
M5 Pro. This command consumes existing OCR, reviewed translations, scorecards,
and post-clean OCR; it does not run YomiToku or an LLM. A full `cProfile` run
took 575.323 seconds and attributed 522.253 seconds (90.8%) to 216 Pillow
`ImageFilter.MaxFilter` calls over full 300 dpi page masks:

| Caller | Calls | Cumulative time |
|---|---:|---:|
| cleanup background sampling | 92 | 227.968 s |
| typesetting source-color sampling | 92 | 228.277 s |
| reviewed replacement safety | 15 | 36.450 s |
| verified horizontal expansion | 12 | 29.950 s |
| visual-integrity fringe | 5 | 0.347 s |

PDFium rasterization took 9.932 seconds, proof PDF assembly took 5.168 seconds,
and whole-packet assembly took 0.611 seconds in that setup. OCR inference,
network translation, and model startup were absent.

The fix preserves Pillow's exact maximum-filter semantics but applies it only to
the nonzero mask support plus the required kernel halo, with full-frame fallback
where an exact crop is unavailable. Differential tests cover grayscale and
binary masks, empty and one-pixel images, every page edge and corner, disjoint
components, oversized kernels, and production cleanup polygons. The clean
seven-page rerender then took 36.78 seconds, 15.0 times faster than the original
observed run. It passed all 15 packet checks, and the translated PDF, source
reference PDF, audit JSON, and report HTML remained byte-identical at their
accepted hashes.

**Decision:** keep this stage on the portable Pillow/NumPy CPU path. Metal/MPS
or ROCm offload would not address a remaining measured bottleneck large enough
to justify a second implementation. Evaluate limited page concurrency only
after the full-book scheduler exists and a new setup shows useful headroom.

## Clean-room browser workflow evidence — 2026-08-18

The Milestone 6.75 acceptance run installed the final wheel into a new Python
3.12 environment with an empty run root, then used Chromium for the complete
pages 1–10 workflow. Four reference prerequisites were derived automatically,
so 14 pages entered render, OCR, translation, meaning review, corrective
vision, and available proof generation.

The saved text route was `deepseek/deepseek-v4-flash-0731` with ZDR off and
no explicit price policy. OpenRouter reported 121 requests represented by 107
saved response receipts. Twenty-two billed responses failed strict output
validation and were retained as failed receipts. Total measured spend was
`$0.422566201`; the largest single response was `$0.01328668`. The run recorded
744,582 total tokens, six limited retries, and two cache hits. These numbers are
one document/configuration observation, not a future price, latency, or quality
guarantee.

The terminal state was `needs_review` with no failed stage. Nine of ten requested
pages produced page proofs. Page 8 exhausted three corrective semantic-review
attempts because the model omitted the protected token `IN`; the stage retained
the prior semantic evidence and became an inspectable review blocker instead of
failing the run. Pages 1–7 and 9–10 still completed. Chromium comparison of
pages 1, 8, and 10 showed aligned source/English surfaces and an explicit
working-preview handoff for page 8.

**Decision:** cheap routing is acceptable for this limited browser proof only
when strict validation, failed-response accounting, page-local review
statuses, and exact workbench details remain mandatory. The response count
and rejected-response cost are evidence against treating a low per-token price
as sufficient production-model selection evidence.

## Legal and license constraints

- Process only private, authorized material unless rights are separately resolved.
- Do not assume possession of a scan permits distribution of a translation.
- YomiToku’s stated non-commercial terms affect both the software and delivery/use of outputs; reassess before any commercial or third-party workflow.
- AGPL/GPL shows can be executed as external tools, but copying or tightly integrating their code changes distribution obligations. Review before reuse.
- Model weights can carry terms different from their host repository. Record the exact weight source and license.

This section identifies engineering constraints and is not legal advice.

## Sources

Primary sources reviewed:

1. [YomiToku repository and English documentation](https://github.com/kotaro-kinoshita/yomitoku)
2. [YomiToku commercial-use guideline](https://github.com/kotaro-kinoshita/yomitoku/blob/main/docs/commercial_use_guideline.en.md)
3. [PaddleOCR repository](https://github.com/PaddlePaddle/PaddleOCR)
4. [PP-DocTranslation documentation](https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/PP-DocTranslation.html)
5. [manga-ocr repository](https://github.com/kha-white/manga-ocr)
6. [OCRmyPDF introduction and limitations](https://ocrmypdf.readthedocs.io/en/latest/introduction.html)
7. [PDFMathTranslate repository](https://github.com/PDFMathTranslate/PDFMathTranslate)
8. [PDFMathTranslate paper](https://arxiv.org/html/2507.03009v2)
9. [BabelDOC repository](https://github.com/funstory-ai/BabelDOC)
10. [manga-image-translator repository](https://github.com/zyddnys/manga-image-translator)
11. [IOPaint repository](https://github.com/Sanster/IOPaint)
12. [OpenRouter quickstart](https://openrouter.ai/docs/quickstart)
13. [OpenRouter image-input documentation](https://openrouter.ai/docs/guides/overview/multimodal/image-understanding)
14. [OpenRouter structured-output documentation](https://openrouter.ai/docs/guides/features/structured-outputs)
15. [OpenRouter Batch API](https://openrouter.ai/docs/batch-quickstart)
16. [OpenRouter Zero Data Retention](https://openrouter.ai/docs/guides/features/zdr)

All web claims above are limited to the documentation reviewed on the research date. APIs, models, and licenses must be rechecked before implementation or release.
