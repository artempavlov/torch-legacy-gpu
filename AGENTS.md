# torch-legacy-gpu

CI-only project. No application, web service, system deployment, or private
development submodules. Control-plane Python >=3.11; build.py and smoke.py must
also parse and run on Python 3.6. Runtime dependency: packaging (requirements.txt).

- `config.json`: compatibility lanes and immutable release revision.
- `scripts/plan.py`: upstream discovery, Python/companion compatibility, matrix.
  Read Python only from the compatibility table in tagged `RELEASE.md`. If its
  row is missing, read the literal `FULL_PYTHON_VERSIONS` from the same tag's
  official binary matrix. Roadmap dates are not compatibility data.
  Retrieve both files via the authenticated GitHub Contents API; anonymous
  raw.githubusercontent.com requests repeatedly returned HTTP 429 in Actions.
  Verified Python targets for released tags are recorded in `config.json` so
  subsequent runs can plan them even when GitHub throttles file reads. New
  tags still use discovery; never carry over an older tag's list by default.
- `scripts/build.py`, `linux.sh`: upstream source builds, repair and smoke tests.
- `scripts/publish.py`: three-wheel validation, manifest-last draft publication.
- `scripts/scheduler.py`, `optimization.json`: immediate bounded chaining,
  measured cache budgets, trusted checkpoints, retry cooldowns and stage metrics.
- `.github/workflows/build.yml`: discovery/queue/finalization; `build-bundle.yml`
  and `build-stage.yml`: local reusable native torch/companion jobs.

Checks: `python -m unittest discover -s tests -v`,
`python scripts/plan.py --offline`, `actionlint`.
Use `.tmp/` for temporary files. Do not vendor upstream workflows. Do not claim
hardware support from successful compilation alone. Never publish an incomplete
bundle, silently downgrade a source version, or replace an official NVIDIA driver.
Changes to wheel contents/configuration require a revision bump after publication.

Windows CUDA 13 builds also need resumable compiler caching: install the pinned
official ccache archive, enable all CMake language launchers, and save the cache
after `windows_deadline.py` stops only its child process tree at 300 minutes.
Do not rely on the 360-minute job timeout: it prevents safe cache persistence.
CI checks real MSVC cache hits and Windows tree termination; manual CUDA CI also
checks a real NVCC cache hit. Linux cold-cache timeouts are not warm-cache proof.
For torch, defer a timeout without a same-ABI seed only if Actions
confirms the saved retry cache exists. Report code 124 to the scheduler and
require an explicit published-core output before companions may run.
Retry Git transport only for explicit transient HTTP errors; never retry a
missing upstream tag as though it were a network failure.
Never set MSVC `CL`/`_CL_` when using ccache: it rejects those variables.
Pass CUDA 13's `/Zc:preprocessor` through CFLAGS/CXXFLAGS and NVCC_APPEND_FLAGS.
Native tests must configure, link and execute a CMake try_run, not just compile
one object: compile-only probes missed this incompatibility.

Bootstrap regressions: keep `core.longpaths=true` on both source clone and
recursive submodule commands (Windows FlashAttention paths); install `libxml2`
before running the CUDA 10.2 installer. Prefer compatible binary dependencies,
do not install CFFI for modern torch (it rejects Python 3.13t), and respect
PyTorch 2.7's `setuptools<=75.8.2` limit.
Old Python installed via Conda must be used as the base of an isolated venv;
do not mix pip upgrades with Conda's distutils-owned packages (notably certifi).
Always pass an explicit build-host glibc platform to auditwheel repair. Older
auditwheel defaults to manylinux_2_5 and rejects the Ubuntu-built wheels.
Install pip's patchelf>=0.14.5 alongside auditwheel; Ubuntu 18.04's system
patchelf 0.9 and Ubuntu 22.04's 0.14.3 are too old for current auditwheel.
Upgrade pip inside the fresh smoke-test venv before installing repaired wheels.
Python 3.6 seeds pip 18.1; PEP 600 manylinux tags require pip 20.3 or later.
Before Linux torchaudio repair, unpack the wheel, add $ORIGIN to each bundled
ELF's RPATH, then repack with wheel to regenerate RECORD. Upstream CMake strips
the install RPATH; without this, auditwheel cannot resolve sibling libraries
such as libtorchaudio.so. Never exclude these bundled libraries from repair.
Release uploads retry transient HTTP/transport errors with bounded backoff.
Before retrying, delete only the exact filename's incomplete starter/open asset,
or accept an already uploaded asset only after matching its SHA-256 and size.
Keep the bundle manifest last; never mark a partially uploaded bundle complete.
Windows torch 1.6 backports upstream 409efeb's _UCRT_LEGACY_INFINITY define
inside the MSVC CMake block. This fixes SDK >=25131/NVCC INFINITY parsing;
keep it Windows-only, fail closed on changed source, and record the backport
alongside the sm_30 allowlist in the bundle manifest.
Keep PYTORCH_VERSION_GE as a public version without a +local label: PEP 440
allows local labels only in ==/!= requirements. PYTORCH_VERSION and the runtime
constraints must still pin the exact locally built torch wheel.
Windows delvewheel repair needs both --ignore-existing and --analyze-existing:
resolve bundled DLLs in-wheel without renaming them, while checking their
transitive dependencies. Companion wheels exclude the DLLs supplied by the
matching installed torch, not their own bundled audio/vision libraries.
CUDA 10.2/Windows torch builds may retry the same incremental build at most
five times for NVCC's known Thrust C2993/__formal bug (NVIDIA/thrust#1090).
Keep the exact toolkit/header/error signature gate; other failures fail normally.
The oldest Windows lane installs/selects MSVC v141 (14.16) and SDK 19041
inside VS 2019. Do not let it silently use latest v142: CUDA 10.2's template
expansion bug also affects Eigen, and retrying did not complete a real build.
Check VCToolsVersion/WindowsSDKVersion before compiling; newer lanes stay unchanged.
Verify SDK headers/import libraries on disk before activating MSVC. The VS 2019
installation did not supply SDK 18362 despite returning success; use its recommended
19041 component instead, and fail early if installation is incomplete.
Preserve the control-plane Python as WHEEL_REPAIR_PYTHON before selecting the
Windows target interpreter. Install/run delvewheel>=1.13.2 with that executable:
Python 3.6 otherwise resolves an obsolete CLI without the required repair flags.
Companion DLL exclusions still come from the target interpreter's installed torch.
Windows repair also searches NVTOOLSEXT_PATH/bin/x64 (default ProgramFiles/
NVIDIA Corporation/NvToolsExt/bin/x64). CUDA 10.2 installs its NVTX DLL outside
CUDA/bin; vendor that runtime, never exclude it as if it were a system driver.
Anchor output paths to the absolute project root before resolve()/mkdir().
Python 3.6/Windows can leave a missing relative path unchanged, which breaks
the smoke report after changing cwd to work/ even though imports and ops pass.
For Python >=3.9, setuptools must be >=70.1 for torchvision's direct
setuptools.command.bdist_wheel import. Preserve the Kepler <=75.8.2 and modern
<82 ceilings; an upper bound alone accepts hosted Windows' obsolete 65.5.
Linux aarch64 builds set upstream's BUILD_IGNORE_SVE_UNAVAILABLE=1 to allow
FindARM.cmake's non-SVE fallback when its optional SVE/BF16 compiler probe fails.
Do not require SVE on the build host or change CUDA architecture selection.
Keep modern PEP 517 builds verbose: pip's default hides compiler progress until
completion, preventing diagnosis when the hosted time budget expires. Smoke
tests enable faulthandler and flush phase markers before imports/CPU operations
so native crashes (including Windows access violations) identify the last phase.
CUDA 13 uses one modernNN lane per base compute capability and build_jobs=1.
Do not merge them back into a multi-architecture wheel: RowwiseScaledMM.cu's
NVCC process was killed with code 137 on ARM, and combined x86 builds timed out.
Preserve the union of targets/platforms and immutable older lane fingerprints.
Upstream adds specialized variants (90a/100a/etc.); do not patch kernels away.
Planning requires contents:write: GitHub hides draft completion markers from
read-only tokens. Never restore read-only planning without a different verified
completion store. Budget batches by measured cache sizes (8 GiB active set,
at most six bundles); a giant matrix evicts its own caches before retries.
Modern torch installs its own pyproject build-system.requires and builds without
temporary PEP 517 isolation, keeping target tools/include paths cacheable.
Windows CUDA 13 uses /Zc:preprocessor via CFLAGS/CXXFLAGS and NVCC_APPEND_FLAGS; preserve
existing flags and do not apply the new toolchain option to CUDA 10.2.
Windows/free-threaded audio 2.7 must select Python3_FIND_ABI's gil_disabled=ON
and define Py_GIL_DISABLED=1. ANY selects python313.lib instead of python313t.lib;
Windows pyconfig.h also does not define the object ABI automatically. Record
this narrow source patch. The Windows CI probe compiles/imports a native module
using these exact CMake settings; a mocked command alone is not ABI evidence.
Linux's controlled timeout runs inside the container and stops the compiler
process group before cache archiving. Keep the outer Docker cleanup trap and
--init as well: killing only the CLI can leave compilers running in the container.
Do not use GitHub cache for CUDA installers: reserve it for compiler objects.
The manual Check automation dispatch also compiles a Windows/CUDA 13 CCCL probe;
normal push checks run the faster native Windows/free-threaded Python ABI probe.
Planning, publication and finalization share bundle_complete: require a nonempty
uploaded marker plus three nonempty uploaded wheels with the exact local build
label. An open/starter marker left by a failed POST is not a completed bundle.

Torch and companions have separate hosted-job budgets. Draft core checkpoints
are named with bundle ID AND immutable fingerprint, checked for wheel identity,
SHA-256/size and torch-only smoke success before reuse. Do not store GB-sized
wheels in Actions artifacts. Scheduler state artifacts must originate from this
repository's main-branch build.yml, never PRs/forks. Keep the full
three-package fresh-venv smoke gate before release publication. A missing
checkpoint falls back to rebuilding; never mark a core as a bundle.
Only control-plane steps receive tokens; signed archive redirects are anonymous.
Publication treats build outputs as read-only: Docker owns Linux dist directories.
Generate checkpoint upload markers in a host-owned .tmp temporary directory, never
inside dist; keep wheel-before-marker ordering and do not chmod/chown source outputs.
Cross-Python cache restore is a seed, NOT an ABI compatibility assertion. Keep
compiler/header/flag hashing enabled; never ignore Python.h or use sloppiness.
Always upload stage result metrics after controlled failure; finish saves state
before dispatching the next batch. Dispatch requires actions:write. Bound chains,
cool down hard failures, and stop stale-commit or focused continuations. Preserve
all config.json recipe fingerprints and existing published releases.
