# torch-legacy-gpu

[![Automation checks](https://github.com/artempavlov/torch-legacy-gpu/actions/workflows/check.yml/badge.svg)](https://github.com/artempavlov/torch-legacy-gpu/actions/workflows/check.yml)
[![CUDA builds](https://github.com/artempavlov/torch-legacy-gpu/actions/workflows/build.yml/badge.svg)](https://github.com/artempavlov/torch-legacy-gpu/actions/workflows/build.yml)

Unofficial **torch, torchvision and torchaudio** wheels for older NVIDIA GPUs.
GitHub Actions checks upstream stable releases every six hours and builds on
GitHub-hosted Linux x86_64, Linux ARM64 and Windows x86_64 runners.

**Bootstrap status: build recipes, not a promise of working binaries.** A lane is
only available when its complete release appears in [Releases](https://github.com/artempavlov/torch-legacy-gpu/releases).
Compiler support, successful imports and actual GPU execution are different things.
Hosted runners have no NVIDIA GPU; the latter requires testing on your hardware.

## Compatibility policy

| Lane | Compute capabilities | CUDA | PyTorch | Platforms |
| --- | --- | --- | --- | --- |
| kepler30 | 3.0 | 10.2 | 1.6.0 candidate baseline | Linux/Windows x86_64 |
| kepler | 3.5, 3.7 | 11.8 | 2.7.1 candidate baseline | Linux/Windows x86_64 |
| maxwell | 5.0, 5.2 | 12.6 | New upstream releases | Linux/Windows x86_64 |
| pascal | 6.0, 6.1 | 12.6 | New upstream releases | Linux/Windows x86_64 |
| volta | 7.0 | 12.6 | New upstream releases | Linux/Windows x86_64; Linux ARM64 SBSA |
| modern75 / modern80 / modern86 / modern89 / modern90 / modern100 / modern120 | One target per lane: 7.5 / 8.0 / 8.6 / 8.9 / 9.0 / 10.0 / 12.0 + PTX | 13.2 | New upstream releases | Linux/Windows x86_64 |
| modern80 / modern90 / modern100 / modern110 / modern120 | One target per lane: 8.0 / 9.0 / 10.0 / 11.0 / 12.0 + PTX | 13.2 | New upstream releases | Linux ARM64 SBSA |

All CPython minors in the upstream release compatibility row are planned,
including free-threaded Python from 3.13 where upstream lists support. Frozen
lanes retain their historical Python versions (3.6–3.8 and 3.9–3.13/3.13t).
Companion versions are selected from their actual PyPI `Requires-Dist: torch`
version constraints, **not** guessed from matching minor version numbers.
Unversioned `torch` requirements are not accepted as compatibility evidence;
the oldest unversioned packages use explicit historical pins (vision 0.7.0,
audio 0.6.0 for torch 1.6.0).

CUDA 13 wheels are split by compute capability: choose the `modernNN` lane
matching your GPU, not a universal `modern` wheel. This retains all listed
targets while limiting per-job compiler memory and time. Upstream may also
compile architecture-specific variants (such as sm_90a) for selected kernels.
These lanes replace the combined `modern` build recipe; already published
historical lanes are unchanged.

Kepler cannot be restored to modern CUDA by an architecture flag: CUDA 11
removed sm_30, CUDA 12 removed sm_35/sm_37, and CUDA 13 removed compilation for
architectures older than 7.5. The old baselines are conservative candidates,
not a proven claim that no newer source can possibly build. Successful old
releases remain available when new ones fail. Future source incompatibility
fails visibly and requires updating the compatibility policy; it is not hidden
by silently substituting an older PyTorch under a new version number.

**Not covered:** Fermi, 32-bit ARM, Jetson/JetPack (sm_32, sm_53, sm_62, sm_72,
sm_87 and their platform-specific CUDA libraries), macOS, ROCm, libtorch archives,
and arbitrary future architectures unknown to the pinned toolkits. SBSA wheels
are not Jetson wheels. PTX provides a forward-compatibility fallback, not a
promise that every newer GPU is supported.

## Install

1. Find your GPU's compute capability in [NVIDIA's legacy GPU list](https://developer.nvidia.com/cuda-legacy-gpus).
2. Open the matching lane release. Download **all three wheels** for the same
   Python ABI, OS, CPU architecture and local version suffix.
3. In an isolated environment, install the downloaded files together:

   ```sh
   python -m pip install ./torch-*.whl ./torchvision-*.whl ./torchaudio-*.whl
   python -m pip check
   ```

Use explicit filenames in PowerShell (it does not expand native-command globs
the same way as a POSIX shell). Do not mix lanes or substitute official torch
wheels. Manifests record SHA-256 hashes, exact upstream commits, compiled target
flags, disabled features, and verification results. Version suffixes identify
the toolkit, architecture family and Python ABI; package names stay unchanged.

An NVIDIA driver compatible with the chosen toolkit **and** your GPU is still
required. Wheels bundle redistributable runtime dependencies, never the driver.
Linux repair explicitly targets the build image's glibc baseline: 2.27 for
Ubuntu 18.04, 2.35 for 22.04 and 2.39 for 24.04. Auditwheel checks symbols and
can add older compatible tags; these builds do not promise manylinux2014 support.

## What is reused from upstream?

No upstream workflow is copied here. The official PyTorch reusable workflow
assumes PyTorch's own checkout, internal runner labels, packaging images and
release infrastructure; it does not expose the source/architecture overrides
needed by this repository. Calling it unchanged would build the wrong checkout
or leave jobs queued for unavailable runners.

The small local workflow instead checks out official release tags recursively
and invokes **their own build backends**: `pip wheel` for modern PEP 517 PyTorch,
or the original `setup.py bdist_wheel` for older versions and companion libraries.
PyTorch 1.6.0 gets a checked, one-line sm_30 extension allowlist addition.
On Windows it also gets the SDK compatibility define from upstream
[409efeb](https://github.com/pytorch/pytorch/commit/409efebab8718a7bfc714ab3787e5a8689289697)
to fix the newer SDK's `INFINITY` macro with old NVCC. Both edits are recorded
in the bundle manifest. CUDA API/compiler checks and kernels are not patched away.
Windows/free-threaded torchaudio 2.7 also gets a checked CMake correction:
require the free-threaded Python import library and define `Py_GIL_DISABLED`.
The original `ANY` ABI search can select `python313.lib` instead of
`python313t.lib` and crash during import. This edit is recorded in its manifest.
CUDA 13 on Windows uses MSVC's conforming preprocessor, including NVCC host
compilation, as required by CCCL.

For legacy coverage and hosted-runner resource limits these are **reduced-feature
builds**, not replacements for every feature of official PyTorch wheels.
cuDNN, distributed/NCCL, FlashAttention, memory-efficient attention, cuSPARSELt,
cuFile, Kineto, MKLDNN, NNPACK, FFmpeg, SoX, Kaldi and NVJPEG are disabled.
Image codecs depend on the platform's available development libraries. The
old audio 0.6 Linux extension still requires system SoX (bundled by repair);
`BUILD_SOX=0` disables building its vendored SoX, not that old API dependency.

## Automation and recovery

- `config.json` defines lanes. Discovery starts at PyTorch 2.15.0; historical
  Kepler baselines are also built once. Prereleases/drafts are ignored.
- Scheduled runs and pushes to build automation discover pending bundles.
  Manual dispatch accepts a stable `torch` version and/or exact `only` bundle ID.
  Download the `plan` artifact to find IDs and the full intended matrix.
- The six-hour schedule discovers releases and recovers stopped queues. While
  eligible work remains, each batch immediately dispatches the next one using
  `GITHUB_TOKEN` (`actions: write`); no PAT or six-hour pause is needed. Chains
  stop after 24 continuations, on a focused `only` request, or when all remaining
  work is cooling down. Newer code takes over instead of extending an old chain.
- Torch compilation/repair and companion compilation/full smoke verification run
  in **separate jobs**, each with its own time budget. A verified torch wheel,
  source commits and SHA-256 checkpoint are saved to the draft release. A
  companion retry restores that exact checkpoint instead of recompiling torch.
  The final publisher reuses an already uploaded, hash-matching torch asset.
  Large wheels do not consume Actions artifact storage; only small plans,
  measurements and queue state are stored there.
  A torch-only checkpoint is never a complete bundle or a public release.
- `optimization.json` controls operational limits without changing wheel IDs.
  The planner groups related ABIs, then fills unused capacity from other groups.
  Parallelism starts at four and can grow to six based on measured cache sizes,
  reserving at most 8 GiB for the active compiler-cache working set. Compilation
  inside each runner retains the memory-safe limits below.
- Compiler caches can seed another Python ABI only within the same source,
  CUDA, platform and GPU architecture family. ccache still checks actual compiler
  flags and header contents: Python-dependent objects are rebuilt when needed.
  No header checks are disabled to manufacture cache hits. Linux and Windows
  compiler caches survive controlled timeouts where possible.
- Hard failures defer that bundle for 6–24 hours instead of blocking the queue.
  Timeouts get three immediate warm-cache retries before a cooldown. A code
  change resets the cooldown. Run summaries list deferred bundles and retry times;
  stage artifacts record duration, cache size and failure/timeout classification.
- Compilation uses one concurrent compiler process for CUDA 13, at most two
  for older toolkits. CUDA 13 targets have separate wheels to reduce compiler
   memory and wheel size. Cache retention is not guaranteed.
  Modern PyTorch uses its declared PEP 517 requirements in the target venv,
  without temporary build isolation, to keep compiler/include paths stable.
- Successful bundles upload three repaired wheels followed by a JSON commit
  marker to a draft release. Only a complete lane/platform/Python group is
  published. Failures remain visible; drafts are not advertised as releases.
  Completion requires all four assets to be nonempty and fully uploaded;
  an open/starter asset from an interrupted upload does not count.
- Reruns skip complete bundles and retry unfinished ones. Published assets are
  immutable; bump `revision` to change a published recipe. Old releases are not deleted.
- GitHub's six-hour job limit, queue quotas, disk/RAM, cache eviction and the
  2 GiB asset limit can prevent large builds. There is no claim that every
  upstream release fits free hosted runners. Such jobs fail rather than publish
  CPU-only or incomplete wheels. A compatible paid/self-hosted runner may be
  necessary in the future; none is configured or charged by this project.

The planner needs `contents: write` **to read draft releases**: GitHub hides
drafts from read-only tokens, which otherwise causes completed bundles to be
rebuilt. It does not modify releases. The write token is never passed to source
builds. No personal access token, external storage or PyPI credentials
are needed. Pull requests run checks only, not privileged release builds.

## Develop

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/plan.py --offline
```

`--offline` uses representative synthetic fixture data, not real built wheels.
`actionlint` checks all workflows, including local reusable stage orchestration.
The native cache test compiles and executes C++ code to verify both cross-ABI
reuse and invalidation of changed Python headers. Build scripts retain Python 3.6 syntax for
the oldest lane; discovery/publication use Python 3.13.

## Sources and licenses

- [PyTorch release compatibility matrix](https://github.com/pytorch/pytorch/blob/main/RELEASE.md)
- [Official reusable Linux workflow](https://github.com/pytorch/pytorch/blob/main/.github/workflows/_binary-build-linux.yml)
- [CUDA 12 release notes](https://docs.nvidia.com/cuda/archive/12.0.0/cuda-toolkit-release-notes/index.html)
- [NVIDIA architecture support policy](https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers/)
- [GitHub Actions limits](https://docs.github.com/en/actions/reference/limits)

Repository automation: MIT. PyTorch, companion libraries, third-party code and
CUDA redistributables retain their upstream licenses. Their wheel license files
are not removed; this repository does not relicense NVIDIA components.
