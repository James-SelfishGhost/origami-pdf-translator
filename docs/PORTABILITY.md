# Portability

## Support contract

Origami PDF Translator targets **Python 3.12 managed by `uv`** on two platform families:

| Profile | Architecture | Hardware | Current verification state |
|---|---|---|---|
| Development | macOS on Apple Silicon | Apple M5 Pro, 64 GB unified memory | CPU OCR/accepted seven-page packet, one audited full-book artifact, and local review/run-root browser mechanics verified; broader-book human quality and production gates remain open |
| Deployment | Linux on x86_64 | Ryzen CPU and an AMD GPU expected to have 12+ GB VRAM | Exact CPU, GPU, distribution, driver, runtime, and every project workflow remain unverified on the target host |

The portable core is CPU-first. PDF inspection, page rendering, manifests, deterministic cleanup, vector typesetting, assembly, and audits must work without CUDA, Metal/MPS, ROCm, or an accelerator-specific Python wheel. CUDA is never a project requirement.

Apple Metal/MPS and AMD ROCm are optional acceleration paths, not compatibility baselines. An accelerated run is acceptable only after the selected adapter, package build, model weights, operating system, driver, and device have been verified together.

## Backend behavior

Optional OCR and inpainting integrations are adapters with lazy imports. Each adapter must report one of these outcomes explicitly:

- **CPU:** run the documented CPU path;
- **accelerated:** run a backend that passed a capability probe for this environment;
- **CPU fallback:** use CPU only when that fallback is documented and explicitly allowed by configuration; or
- **unavailable:** stop that adapter with an actionable error while leaving other compatible adapters usable.

An adapter must not infer compatibility from the operating system or GPU vendor alone. It must not silently install or select CUDA wheels, reuse an Apple-only path on Linux, or treat a failed ROCm/MPS probe as proof that an incompatible package will work on CPU.

YomiToku lite is the provisional OCR default for the current sample on macOS CPU; PaddleOCR and LaMa/IOPaint remain benchmark candidates. Their compatibility with the eventual AMD GPU and ROCm stack is **unverified**. The project makes no claim that any of them supports that device until the exact hardware and package combination passes a representative-page smoke run. A deterministic fixture backend is for tests only and is not a production fallback.

YomiToku's official README documents Linux, macOS, and Windows; a CPU-oriented lite mode (including an ONNX detector option); and CUDA 11.8 or newer for its documented GPU path. It does not document MPS, ROCm, or AMD GPU support. This is evidence for evaluating a portable CPU candidate, not evidence that the project adapter or the target AMD host has passed verification.

Both OCR candidates install as pinned optional extras (`uv sync --extra ocr-yomitoku`, `uv sync --extra ocr-paddle`). PyPI publishes `paddlepaddle==3.3.1` CPython 3.12 wheels for macOS arm64 and manylinux x86_64, and `paddleocr[doc-parser]==3.7.0` is pure Python. On the seven-page M5 Pro CPU packet, YomiToku lite completed OCR in 10.81 seconds and peaked at 3.19 GiB isolated RSS; PaddleOCR took 165.51 seconds and peaked at 42.36 GiB. This selects YomiToku only for the current Mac/sample gate. A resolvable Linux wheel does not prove practical memory use, OCR quality, or AMD/ROCm compatibility. Every real run records effective profile toggles, runtime package versions, and byte-computed checksums from a stable post-load model-cache snapshot. These are reproducibility records, not a pre-download authenticity guarantee.

The controlled `benchmark-vision-crops` path adds no local vision-model
accelerator claim. On the M5 Pro, local CPU work generated bounded crop pairs,
validated strict schemas and provenance, estimated every candidate request, and
maintained the content-hash cache; inference ran remotely through OpenRouter.
All retained sample reports explicitly record non-ZDR routing. The aggregate
`runs/7d201977239a1e2f7cece383bf507c7b407c0025041c34435ef61c070db745b3/benchmarks/translation/report.json`
contains 65 unique attempts, 26 successes, 39 failures, and $0.04309195 actual
network cost. This is M5 workflow evidence only; it says nothing about Linux,
ROCm, an AMD GPU, or local vision inference.

## Environment detection

At run start, record enough information to explain backend selection and reproduce failures:

- operating system, release, kernel, and machine architecture;
- Python and `uv` versions plus the resolved lockfile state;
- CPU model and available memory;
- GPU/device identity and reported memory, when discoverable;
- selected execution backend (`cpu`, `mps`, or `rocm`) and capability-probe result;
- accelerator runtime, driver, and adapter/package versions when acceleration is enabled; and
- model or weight identifier, source, license, version, and checksum.

Detection is observational. It must not modify drivers, install system runtimes, download weights, or convert an unavailable accelerator into an implicit dependency-resolution attempt. Logs and manifests must distinguish “not requested,” “not detected,” “unsupported,” and “probe failed.”

## Local browser workflow portability

The Milestone 6 editor and Milestone 6.5 run-root workbench are browser- and
operating-system-neutral by design. Their servers use Python's standard-library
HTTP stack; their clients use packaged HTML, CSS, DOM, and `fetch` APIs with no
Node build/runtime dependency. Review and execution authority remains in strict
JSON/PDF artifacts under the content-addressed run, not IndexedDB, local
storage, a browser profile, an OS keychain, or a platform-specific desktop
integration.

On 2026-08-17 the run-root workbench was exercised in Chromium on the M5 Pro at
desktop and narrow widths. The browser imported the real 114-page sample,
reported the content-addressed run, rendered source pages 1, 74, and 114,
round-tripped a seven-page selection plus context/output/reasoning-budget
settings, started the CPU render/OCR path, stopped cooperatively, reconstructed
the stopped state after a server restart, resumed without replaying completed
local work, and settled with all seven OCR pages complete at the intentional
missing-glossary block. The same loopback server opened the strict review
editor and exposed HEAD-verified review-draft and accepted-PDF routes for the
existing audited full-book run. This is browser/orchestration evidence, not a
new OCR, translation, or human-quality claim.

Linux x86_64, Windows, and additional browser profiles remain unverified until
the same import, preview, settings, coordinator restart, artifact confinement,
review, and download surfaces are exercised there. Browser-neutral source code
is not a platform verification result.

Live model-capability refresh is optional, credential-free OpenRouter metadata
I/O with a short byte/time bound. The cached observation never replaces pinned
pricing or invents route/ZDR support, and a timeout or schema change leaves the
manual model ID explicitly unverified rather than blocking local stages. This
network observation adds no platform-support claim.

Both servers remain fixed to `127.0.0.1`, confine artifact paths to one run,
serve only allow-listed data types, never execute artifact HTML, and apply
same-origin/no-referrer/content-security headers. Those privacy constraints are
part of the local design, not evidence that either server is suitable as a
hosted or multi-user service.

Local `apply_revision` and `proof` reruns do not choose a remote model.
Semantic `review` reruns remain separately gated by the persisted
`full-book/review/text-review.config.json`, accepted glossary, provider
credentials/routing, configured model availability, privacy mode, and price
policy. Missing or invalid configuration is an explicit unavailable result,
not an inferred provider fallback. These model, provider, network, and target
platform gates remain open for any new or changed run; an existing accepted
artifact does not waive them or establish broader human-quality acceptance.

## Deployment profiles

### macOS Apple Silicon: M5 Pro, 64 GB

This is the current development and executable verification profile.

- Run the compatibility suite and representative-page smoke path on CPU first.
- Probe Metal/MPS only for adapters that document an Apple backend and have a verified package/model combination.
- Compare accelerated output with the CPU result for contract-level equivalence; do not accept speed as evidence of OCR or rendering quality.
- Record unified-memory pressure and peak process memory for model-backed stages. Available system memory is not equivalent to dedicated model memory.

A component that lacks a verified MPS path remains valid only if its CPU path works or the component reports itself unavailable and another configured adapter can satisfy the stage.

Recorded M5 CPU evidence now covers the complete seven-page representative
packet rather than a single page. The accepted packet is
`runs/7d201977239a1e2f7cece383bf507c7b407c0025041c34435ef61c070db745b3/packet/packet.translated.pdf`
(SHA-256 `3100474e952f29a84380f4defd4a844e0331dd721e3d1aaafbb608010c7592c9`),
assembled against the same-order reference `packet.source-reference.pdf`
(SHA-256 `cbca39ef0c504908a161d80a7cd12f5e128abbb688821bac5a6736ff8836c8a5`).
Its evidence is `packet.audit.json`
(SHA-256 `2c622c62cbb913e27bf43093f299de4ae03f097da10101c3ed0810f7ca11dfd9`)
and its static report `packet.report.html`
(SHA-256 `4dad27d36dc7ac5678533ebafe0848b48ba618f8a5293bca6371cc93033691be`).

All 15 blocking packet checks pass over source pages 1, 9, 10, 13, 74, 81, and
112: 167 explicit dispositions across 167 detected regions; 37 manual
corrections and 17 layout revisions bound to the recorded spec and decision
hashes; zero post-clean Japanese OCR residue and zero extractable Japanese
Unicode; zero residue waivers; matching page boxes and packet order; selectable
English on every assembled page; and every assembled page pixel-identical at 300
dpi to the proof that was audited. Each page keeps its own proof, cleaned image,
and audit under `packet/pages/page-XXXX/`; the first accepted page remains PDF
page 13, whose earlier standalone proof is `proofs/page-0013-v3/proof.pdf`
(SHA-256 `733f3fd5e467091a4e7e7e78782ae9f409b91f315c288d6583daebcc9951f503`).

An independent, technically informed review accepted the packet's usability and
crops and recorded three nonblocking risks: label association on page 74, a flat
cleanup strip on page 81, and five sub-legibility pixels inside marker padding on
page 10. None of the three is detected Japanese residue.

This proves those contracts on the macOS M5 Pro CPU profile for one seven-page
sample. It is not full-book coverage, not production quality, and not evidence
about Linux x86_64, an AMD GPU, or ROCm.

The 2026-08-16 rendering profile also removed the apparent need for a
platform-specific cleanup/typesetting accelerator. Full-frame Pillow mask
dilation accounted for 522.253 of 575.323 profiled seconds. Exact
support-bounded dilation kept the accepted packet artifacts byte-identical and
reduced the clean render from 552.06 to 36.78 seconds on the M5 Pro. This is a
portable Pillow/NumPy CPU optimization with differential pixel-equivalence
tests, so it does not introduce Metal, MPS, ROCm, OpenCL, or Vulkan as a
dependency. Linux CPU execution still requires its own on-device gate.

### Linux x86_64: Ryzen CPU and AMD GPU with 12+ GB VRAM

This is the deployment target and a later physical-hardware verification gate. The exact processor, GPU model, Linux distribution, kernel, AMD driver, ROCm version, and device support status are not yet known.

- Verify the complete portable core on CPU with accelerator extras absent.
- Establish the exact hardware and operating-system identifiers before selecting any ROCm packages.
- Treat ROCm enablement as host provisioning outside the core Python environment. Use AMD's compatibility matrix for the identified distribution and GPU; the project does not prescribe an unverified driver/runtime or OCR-wheel installation command.
- Enable an adapter's ROCm path only after its own dependency stack and model pass capability, memory, and representative-page checks on that host.
- If no candidate supports the device, retain CPU execution or mark the optional adapter unavailable. Never substitute a CUDA build.

The Linux profile is not considered verified merely because Linux unit tests pass in a generic CI runner. It requires the named CPU smoke path on the target architecture and, separately, an on-device probe for any claimed AMD acceleration.

## Model-memory boundaries

“12+ GB VRAM” is a planning estimate, not proof that a model fits. Weights, precision, activations, temporary workspaces, image dimensions, batch size, and runtime reservations all contribute to peak memory. Unified memory on Apple Silicon and dedicated VRAM on an AMD GPU are not directly interchangeable.

For every model-backed adapter:

1. record the exact weights and precision;
2. begin with bounded page/crop sizes and concurrency;
3. measure peak host and device memory on representative pages;
4. fail clearly on unsupported or out-of-memory configurations; and
5. use CPU fallback only when that behavior is configured and produces the same persisted data contract.

Do not select a model solely from its published parameter count or a nominal VRAM figure.

## Reproducibility requirements

A result is reproducible only when its run manifest captures:

- source and stage-artifact hashes;
- the committed `uv.lock` state and Python version;
- configuration and schema versions;
- operating-system, architecture, and hardware identity;
- package, OCR/runtime, model-weight, and font versions/checksums;
- requested and actually selected execution backend;
- capability-probe results, warnings, fallbacks, and unavailable adapters; and
- deterministic settings or seeds where the selected library exposes them.

Cross-platform results need contract equivalence rather than assumed byte identity: the same source regions, dispositions, page geometry, searchable text, and audit outcomes must be preserved. Any meaningful OCR, cleanup, or layout difference is benchmark evidence and must remain inspectable.

## Verification matrix

The same core contract tests and smoke scenarios must cover both profiles:

1. CPU-only inspection and rendering with optional accelerator packages absent;
2. immutable source bytes and stable manifests/artifact hashes;
3. explicit unavailable-backend and configured CPU-fallback behavior;
4. representative-page OCR through a backend actually verified for the profile;
5. deterministic cleanup, searchable vector typesetting, assembly, and audit;
6. restart/resume without repeating completed work; and
7. fixed-loopback editor reads, confined previews, strict optimistic writes,
   exact decision/queue refresh, and digest-pinned one-page reruns.

Only the macOS M5 Pro profile can be executed in the current development
environment. Its recorded evidence is limited to the cited OCR packet, the
crop-benchmark control path, the seven-page cleanup/typesetting/assembly/audit
packet, and the local editor foundation. No human review or accepted PDF is
included in that editor evidence. Linux x86_64 CPU behavior, the editor on the
deployment host, provider-backed model reruns there, and any AMD/ROCm
acceleration remain acceptance gates to run on the eventual target hardware;
none has been executed, and nothing in the macOS evidence bears on them. Until
those runs are recorded, documentation and release notes must label
Linux/ROCm/editor support as unverified rather than inferred.

## Evidence boundary

- [YomiToku official README](https://github.com/kotaro-kinoshita/yomitoku) — documented operating systems, CUDA requirement for its GPU path, and CPU lite/ONNX options.
- [AMD ROCm compatibility matrix](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html) — device and operating-system compatibility must be checked for the exact deployment host.

No cited source establishes that YomiToku, PaddleOCR, LaMa/IOPaint, or this project currently accelerates on the unknown target AMD GPU. That remains a hardware-gated benchmark question.
