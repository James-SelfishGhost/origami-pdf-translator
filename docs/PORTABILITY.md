# Portability

## What platforms are supported

The tool uses **Python 3.12 managed by `uv`**.

| Computer | Hardware | What has actually been checked |
|---|---|---|
| Development Mac | Apple M5 Pro, 64 GB | CPU OCR, seven-page packet, 114-page sample, and local browser workflow |
| Planned Linux computer | Fedora, AM5 Ryzen CPU, Radeon RX 9070 XT 16 GiB | Package installation in a Fedora container only; the physical computer and its browser/OCR runs are still untested |

All required PDF reading, page rendering, image cleanup, English placement, PDF
building, and final checks must work on CPU. CUDA is never required.

Metal/MPS and ROCm are optional speedups. They may be used only after the exact
operating system, driver, package, model, and device work together.

## How optional components behave

Optional OCR and image-repair features load only when enabled. Each one must
report one clear result:

- **CPU:** it ran on CPU;
- **accelerated:** it ran on a tested MPS or ROCm path;
- **CPU fallback:** the settings explicitly allowed it to switch to CPU; or
- **unavailable:** it cannot run here, with a useful reason.

Never guess support from the operating system or GPU name. Never install a CUDA
package silently. A failed MPS or ROCm check does not prove that the same package
will work on CPU.

YomiToku lite is the temporary OCR default for this sample on the Mac CPU.
PaddleOCR and LaMa/IOPaint are still comparison options. None has been proven on
the Fedora/Radeon computer. A fake OCR component is used only by tests and is
not a real fallback.

YomiToku documents CPU and CUDA use, but not MPS, ROCm, or AMD GPU support. That
makes its CPU version worth testing on Linux; it does not prove the test passed.

The lock now forks the YomiToku dependency graph by platform: Linux resolves
`torch==2.9.1+cpu` and the matching CPU `torchvision` from PyTorch's explicit
CPU index, while macOS retains its native wheel. The locked Linux graph contains
no `nvidia-*` or CUDA runtime packages. This prevents a nominal CPU install from
silently downloading PyPI's CUDA-enabled Linux torch stack; it is dependency
evidence, not yet a Fedora execution result.

The completed `benchmark-vision-crops` work used the M5 Pro only to prepare and
check small image pairs; remote models ran through OpenRouter. Its saved report
records non-ZDR routing, 65 unique attempts, 26 successes, 39 failures, and
$0.04309195 in measured network cost. This says nothing about local vision
inference, Linux, ROCm, or the AMD GPU.

On 2026-08-18, the user also authorized individual full-page images from the
current sample. The product now persists **No vision images**, **Crops only**,
or **Crops + full pages** per document. The nine-page comparison ran inference
remotely, so it adds no local accelerator claim. Both tested exact candidates
failed their saved gates; normal repair remains crop-only. Every attempted
request records image preparation, model/provider, privacy, cost, and failure
or success receipts.

## Environment detection

At run start, record enough information to explain engine selection and reproduce failures:

- operating system, release, kernel, and machine architecture;
- Python and `uv` versions plus the resolved lockfile state;
- CPU model and available memory;
- GPU/device identity and reported memory, when discoverable;
- selected execution engine (`cpu`, `mps`, or `rocm`) and compatibility-check result;
- accelerator runtime, driver, and integration/package versions when acceleration is enabled; and
- model or weight identifier, source, license, version, and checksum.

Detection is observational. It must not modify drivers, install system runtimes, download weights, or convert an unavailable accelerator into an implicit dependency-resolution attempt. Logs and summary files must distinguish “not requested,” “not detected,” “unsupported,” and “probe failed.”

## Browser workflow on each platform

The Milestone 6 editor and Milestone 6.5 run-root workbench are browser- and
operating-system-neutral by design. Their servers use Python's standard-library
HTTP stack; their clients use packaged HTML, CSS, DOM, and `fetch` APIs with no
Node build/runtime dependency. Review and execution authority remains in strict
JSON/PDF files under the organized by source-file hash run, not IndexedDB, local
storage, a browser setup, an OS keychain, or a platform-specific desktop
integration.

On 2026-08-17 the run-root workbench was exercised in Chromium on the M5 Pro at
desktop and narrow widths. The browser imported the real 114-page sample,
reported the organized by source-file hash run, rendered source pages 1, 74, and 114,
round-tripped a seven-page selection plus context/output/reasoning-budget
settings, started the CPU render/OCR path, stopped cooperatively, reconstructed
the stopped state after a server restart, resumed without replaying completed
local work, and finished with all seven OCR pages complete at the intentional
missing-glossary block. The same loopback server opened the strict review
editor and exposed HEAD-verified review-draft and accepted-PDF routes for the
existing audited full-book run. This is browser/workflow control evidence, not a
new OCR, translation, or human-quality claim.

On 2026-08-18 the Milestone 6.8 Workbench was exercised again in Chromium at
1600×1000, 1024×900, and 768×900 with the real sample run. The final build had
no horizontal overflow and distinguished finalized from accepted output. The
current finalization now exposes **Open final PDF**, **Retry**, and **Looks
good** directly below the run title; the accepted download stays hidden until
the user clicks **Looks good**. A final wheel was also installed into a new
Python 3.12 environment: 137 core contract tests passed from the installed
package, and the installed CLI inspected all 114 sample pages. This is macOS
packaging/browser evidence only.

Linux x86_64, Windows, and additional browser setups remain unverified until
the same import, preview, settings, controller restart, file confinement,
review, and download surfaces are exercised there. Browser-neutral source code
is not a platform verification result.

Live model-support refresh is optional, credential-free OpenRouter metadata
I/O with a short byte/time bound. The cached observation never replaces pinned
pricing or invents route/ZDR support, and a timeout or JSON format change leaves the
manual model ID explicitly unverified rather than blocking local stages. This
network observation adds no platform-support claim.

Both servers remain fixed to `127.0.0.1`, confine file paths to one run,
serve only allow-listed data types, never execute file HTML, and apply
same-origin/no-referrer/content-security headers. Those privacy constraints are
part of the local design, not evidence that either server is suitable as a
hosted or multi-user service.

Local `apply_revision` and `proof` reruns do not choose a remote model.
Semantic `review` reruns remain separately gated by the saved
`full-book/review/text-review.config.json`, accepted glossary, provider
credentials/routing, configured model availability, privacy mode, and price
policy. Missing or invalid configuration is an explicit unavailable result,
not an inferred provider fallback. These model, provider, network, and target
platform checks remain open for any new or changed run; an existing accepted
file does not waive them or establish broader human-quality acceptance.

## Supported computers

### macOS Apple Silicon: M5 Pro, 64 GB

This is the current development and executable verification setup.

- Run the compatibility suite and representative-page smoke path on CPU first.
- Probe Metal/MPS only for integrations that document an Apple engine and have a verified package/model combination.
- Compare accelerated output with the CPU result for rule-level equivalence; do not accept speed as evidence of OCR or rendering quality.
- Record unified-memory pressure and peak process memory for model-backed stages. Available system memory is not equivalent to dedicated model memory.

A component that lacks a verified MPS path remains valid only if its CPU path works or the component reports itself unavailable and another configured integration can satisfy the stage.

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
112: 167 explicit statuses across 167 detected regions; 37 manual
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

This proves those rules on the macOS M5 Pro CPU setup for one seven-page
sample. It is not full-book coverage, not production quality, and not evidence
about Linux x86_64, an AMD GPU, or ROCm.

The 2026-08-16 rendering work also removed the need for a platform-specific
cleanup accelerator. Full-page Pillow mask dilation used 522.253 of 575.323
profiled seconds. Running the same operation only around mask pixels kept every
accepted packet byte unchanged and reduced the clean render from 552.06 to
36.78 seconds on the M5 Pro. This portable Pillow/NumPy CPU change adds no
Metal, MPS, ROCm, OpenCL, or Vulkan dependency. Linux CPU execution still needs
its own check on the physical computer.

### Linux x86_64: Fedora, AM5 Ryzen, Radeon RX 9070 XT 16 GiB

The deployment target is now limited to Fedora Linux, an AM5 Ryzen CPU, and an
AMD Radeon RX 9070 XT with 16 GiB VRAM. The exact Fedora release, processor
model, kernel, host memory, AMD driver, and installed runtime remain unknown
until the physical host is probed.

AMD's ROCm 7.14.0 system-requirements table lists the RX 9070 XT as supported
RDNA 4 hardware with LLVM target `gfx1201`. For that Radeon group, however, AMD
lists only Ubuntu 24.04.4, Ubuntu 22.04.5, RHEL 10.1, and RHEL 9.7. Fedora is
absent. Hardware support therefore does not establish an officially supported
RX 9070 XT/Fedora pairing. Fedora remains the deployment target, but the
portable CPU path is the compatibility baseline and any ROCm work there is an
unverified experiment until the exact host and integration pass.

The archive-root `install.sh` is the normal Fedora setup path. It installs only
minimal Fedora libraries plus `uv`, creates the locked core first, writes
`.origami-pdf/platform.cpu.json`, and only then installs the pinned YomiToku
extra. Installation fails if the resulting Python environment contains an
`nvidia-*` distribution or reports a CUDA-enabled PyTorch build. `launch.sh`
then serves the browser workbench against the archive-local `runs/` directory.
Neither script installs or probes ROCm.

This exact archive install completed in a clean Fedora 44 x86_64 Docker
container using Fedora `uv` 0.11.32 and managed CPython 3.12.13. The core,
platform report, YomiToku 0.14.0, `torch==2.9.1+cpu`, and
`torchvision==0.24.1+cpu` installed; imports and the CLI smoke passed with no
CUDA/NVIDIA distributions. Container success verifies packaging and dependency
resolution only. It does not pass the physical AM5/RX 9070 XT, model-weight,
real-page OCR, desktop-browser, or output-equivalence checks.

Run the observational probe before installing optional accelerator packages:

```bash
uv run origami-pdf probe-platform \
  --backend cpu \
  --uv-lock uv.lock \
  --output runs/<document-id>/platform/linux-cpu.json
```

The strict report records the distribution, kernel, architecture, Python and
`uv` versions, lock hash, CPU and memory, Linux DRM GPU identifiers, VRAM,
driver, and the requested accelerator-probe outcome. It changes no package,
driver, runtime, or model. A later `--backend rocm` report may run `rocminfo`,
but success establishes only that the runtime sees an architecture; it does not
establish Fedora support or integration/model compatibility.

- Verify the complete portable core on CPU with accelerator extras absent.
- Use the report to establish the exact host identifiers before selecting any ROCm packages.
- Treat ROCm enablement as host provisioning outside the core Python environment. Do not prescribe an unverified driver/runtime or OCR wheel for Fedora.
- Enable an integration's ROCm path only after its own dependency stack and model pass support, memory, and representative-page checks on that host.
- If no candidate supports the device, retain CPU execution or mark the optional integration unavailable. Never substitute a CUDA build.

The Linux setup is not considered verified merely because Linux unit tests
pass in a generic CI runner or because `rocminfo` reports `gfx1201`. It requires
the named CPU smoke path on the target architecture and, separately, an
on-device integration probe for any claimed AMD acceleration.

## Model memory limits

“16 GiB VRAM” is a hardware fact, not proof that a model fits or an integration supports the target stack. Weights, precision, activations, temporary workspaces, image dimensions, batch size, and runtime reservations all contribute to peak memory. Unified memory on Apple Silicon and dedicated VRAM on an AMD GPU are not directly interchangeable.

For every model-backed integration:

1. record the exact weights and precision;
2. begin with limited page/crop sizes and concurrency;
3. measure peak host and device memory on representative pages;
4. fail clearly on unsupported or out-of-memory configurations; and
5. use CPU fallback only when that behavior is configured and produces the same saved data rule.

Do not select a model solely from its published parameter count or a nominal VRAM figure.

## What each run must record

A result is reproducible only when its run summary file captures:

- source and stage-file hashes;
- the committed `uv.lock` state and Python version;
- configuration and JSON format versions;
- operating-system, architecture, and hardware identity;
- package, OCR/runtime, model-weight, and font versions/checksums;
- requested and actually selected execution engine;
- compatibility-check results, warnings, fallbacks, and unavailable integrations; and
- deterministic settings or seeds where the selected library exposes them.

Cross-platform results need rule equivalence rather than assumed byte identity: the same source regions, statuses, page geometry, searchable text, and audit outcomes must be preserved. Any meaningful OCR, cleanup, or layout difference is benchmark evidence and must remain inspectable.

## Checks on each platform

The same core behavior tests and smoke scenarios must cover both setups:

1. CPU-only inspection and rendering with optional accelerator packages absent;
2. immutable source bytes and stable summary files/file hashes;
3. explicit unavailable-engine and configured CPU-fallback behavior;
4. representative-page OCR through a engine actually verified for the setup;
5. deterministic cleanup, searchable vector typesetting, assembly, and audit;
6. restart/resume without repeating completed work; and
7. fixed-loopback editor reads, confined previews, strict optimistic writes,
   exact decision/review list refresh, and hash-pinned one-page reruns.

Only the macOS M5 Pro setup can be executed in the current development
environment. Its recorded evidence includes the accepted seven-page packet,
the accepted 114-page full-book PDF, and the local review/run-root browser
workflow. Linux x86_64 CPU behavior, the editor on Fedora, provider-backed model
reruns there, and any AMD/ROCm acceleration remain required checks to run on
the physical deployment host; none has been executed, and nothing in the macOS
evidence bears on them. Until those runs are recorded, documentation and
release notes must label Linux/Fedora/ROCm support as unverified rather than
inferred.

## What this proves and does not prove

- [YomiToku official README](https://github.com/kotaro-kinoshita/yomitoku) — documented operating systems, CUDA requirement for its GPU path, and CPU lite/ONNX options.
- [AMD ROCm 7.14.0 compatibility matrix](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html) — identifies the RX 9070 XT as `gfx1201` hardware.
- [AMD ROCm Linux system requirements](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html) — limits the RX 9070 XT Radeon group to named Ubuntu and RHEL releases; Fedora is not listed.

AMD's matrix establishes current GPU support, not support for the target Fedora
pairing or for a project integration. No cited source establishes that YomiToku,
PaddleOCR, LaMa/IOPaint, or this project currently accelerates on the RX 9070
XT under Fedora. That remains a hardware-gated benchmark question.
