"""Run official source build backends, then repair and test the resulting wheels.

Kept Python 3.6 compatible for the oldest lane. No GitHub credentials are needed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
import zipfile


def run(*args, **kwargs):
    print("+", " ".join(str(a) for a in args), flush=True)
    return subprocess.check_call([str(a) for a in args], **kwargs)


def pip(*args, **kwargs):
    return run(sys.executable, "-m", "pip", *args, **kwargs)


def run_cuda102_windows_build(*args, **kwargs):
    # NVIDIA/thrust#1090: NVCC 10.2 intermittently corrupts template expansion
    # before handing it to MSVC. Resume the same incremental build, at most
    # five times, only when its specific Thrust C2993 signature was observed.
    command = [str(a) for a in args]
    for attempt in range(5):
        print("+", " ".join(command), flush=True)
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   universal_newlines=True, encoding="utf-8", errors="replace", **kwargs)
        known_failure = False
        for line in process.stdout:
            print(line, end="", flush=True)
            normalized = line.lower().replace("\\", "/")
            if all(s in normalized for s in ("v10.2/", "/thrust/", "error c2993:", "__formal")):
                known_failure = True
        process.stdout.close()
        code = process.wait()
        if code == 0:
            return
        if not known_failure or attempt == 4:
            raise subprocess.CalledProcessError(code, command)
        print("Retrying incremental CUDA 10.2 build after known Thrust C2993 failure", flush=True)


def run_git(*args, **kwargs):
    command = ["git", "-c", "core.longpaths=true"] + [str(arg) for arg in args]
    delays = (60, 120, 0)
    for delay in delays:
        print("+", " ".join(command), flush=True)
        result = subprocess.run(command, stderr=subprocess.PIPE, **kwargs)
        errors = result.stderr.decode("utf-8", errors="replace")
        print(errors, file=sys.stderr, end="", flush=True)
        if result.returncode == 0:
            return
        if not delay or not re.search(r"The requested URL returned error: (?:429|50[0234])\b", errors):
            result.check_returncode()
        print("Transient Git HTTP error; retrying in {} seconds".format(delay), flush=True)
        time.sleep(delay)


def checkout(repository, version, destination):
    # -c is inherited by recursive Git processes, unlike a parent repo's local
    # config. FlashAttention's nested paths exceed Windows' default 260 chars.
    run_git("clone", "--depth", "1", "--branch", "v" + version, "https://github.com/pytorch/" + repository + ".git", destination)
    run_git("submodule", "update", "--init", "--recursive", "--depth", "1", cwd=str(destination))
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(destination)).decode().strip()


def patch_sm30(source):
    # Upstream 1.6's extension allowlist excludes 3.0 even though CUDA 10.2
    # accepts it. Change only this allowlist, not kernels or CUDA API checks.
    path = source / "torch/utils/cpp_extension.py"
    text = path.read_text()
    old = "supported_arches = ['3.5'"
    if text.count(old) != 1:
        raise RuntimeError("sm_30 allowlist patch no longer applies cleanly")
    path.write_text(text.replace(old, "supported_arches = ['3.0', '3.5'"))


def patch_windows_sdk(source):
    # Backport upstream 409efebab8718a7bfc714ab3787e5a8689289697 (#85408).
    # SDK >=25131 changed INFINITY in a way old NVCC cannot parse (#83820).
    path = source / "cmake/Dependencies.cmake"
    text = path.read_text()
    old = "if(MSVC)\n  foreach(flag_var "
    if text.count(old) != 1:
        raise RuntimeError("Windows SDK compatibility patch no longer applies cleanly")
    path.write_text(text.replace(old, "if(MSVC)\n  add_definitions(-D_UCRT_LEGACY_INFINITY)\n  foreach(flag_var "))


def patch_audio_free_threaded(source):
    # Audio 2.7 asks FindPython3 for ANY GIL ABI and, on Windows, links
    # python313.lib even when running python313t. That loads a second Python
    # runtime and crashes in PyInit__torchaudio. Require the actual target ABI.
    path = source / "cmake/TorchAudioHelper.cmake"
    text = path.read_text()
    old = 'set (Python3_FIND_ABI "ANY" "ANY" "ANY" "ANY")'
    if text.count(old) != 1:
        raise RuntimeError("Free-threaded audio ABI patch no longer applies cleanly")
    # Windows pyconfig.h does not define Py_GIL_DISABLED automatically.
    # Match the free-threaded object layout as well as the import library.
    path.write_text(text.replace(old, 'set (Python3_FIND_ABI "ANY" "ANY" "ANY" "ON")\n'
                                 '    add_compile_definitions(Py_GIL_DISABLED=1)'))


def compiler_cache_environment():
    if not shutil.which("ccache"):
        return {}
    return {"CMAKE_" + language + "_COMPILER_LAUNCHER": "ccache"
            for language in ("C", "CXX", "CUDA")}


def windows_compiler_environment(spec):
    if sys.platform != "win32" or int(spec["cuda"].split(".")[0]) < 13:
        return {}
    # ccache rejects CL/_CL_. CMake consumes CFLAGS/CXXFLAGS explicitly instead;
    # NVCC also needs the host flag for setuptools CUDAExtension in torchaudio.
    # Never silently discard inherited implicit compiler arguments.
    if any(os.environ.get(key) for key in ("CL", "_CL_")):
        raise RuntimeError("Move CL/_CL_ compiler arguments to explicit CFLAGS/CXXFLAGS before cached builds")
    return {"CFLAGS": (os.environ.get("CFLAGS", "") + " /Zc:preprocessor").strip(),
            "CXXFLAGS": (os.environ.get("CXXFLAGS", "") + " /Zc:preprocessor").strip(),
            "NVCC_APPEND_FLAGS": (os.environ.get("NVCC_APPEND_FLAGS", "") +
                                   " -Xcompiler=/Zc:preprocessor").strip()}


def modern_torch_wheel(source, raw, env):
    # Use the upstream declared backend requirements in this target venv.
    # Temporary PEP 517 environments change include/tool paths between retries,
    # defeating compiler-cache reuse; their Python also cannot run the target
    # venv's Python-based cmake launcher reliably.
    import tomllib  # Modern torch requires >=3.11; old lanes never enter here.
    requirements = tomllib.loads((source / "pyproject.toml").read_text())["build-system"]["requires"]
    pip("install", "--prefer-binary", *requirements)
    pip("wheel", "--verbose", "--no-build-isolation", "--no-deps", "--wheel-dir", raw, source, env=env)


def metadata(path):
    with zipfile.ZipFile(str(path)) as archive:
        name = next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
        return archive.read(name).decode()


def manylinux_platform():
    # Python 3.6's platform.libc_ver scans the interpreter executable, which
    # reports Conda's build baseline rather than this container's running libc.
    try:
        libc, version = os.confstr("CS_GNU_LIBC_VERSION").split()
    except (AttributeError, OSError, ValueError):
        raise RuntimeError("Cannot determine the build host's glibc ABI")
    parts = version.split(".")
    if libc != "glibc" or len(parts) < 2 or not all(p.isdigit() for p in parts[:2]):
        raise RuntimeError("Cannot determine the build host's glibc ABI")
    return "manylinux_" + "_".join(parts[:2]) + "_" + platform.machine()


def prepare_audio_wheel(wheel, scratch):
    # Upstream CMake removes the install RPATH. Its sibling DSOs then look
    # external to auditwheel, even though they are already inside this wheel.
    unpacked = scratch / "unpacked"
    packed = scratch / "packed"
    unpacked.mkdir(parents=True)
    packed.mkdir()
    run(sys.executable, "-m", "wheel", "unpack", "--dest", unpacked, wheel)
    package = next(unpacked.iterdir())
    for path in package.rglob("*"):
        if path.is_file():
            with path.open("rb") as stream:
                is_elf = stream.read(4) == b"\x7fELF"
            if is_elf:
                run("patchelf", "--add-rpath", "$ORIGIN", path)
    # Rebuild RECORD after changing the ELF files; do not edit a zip in place.
    run(sys.executable, "-m", "wheel", "pack", "--dest-dir", packed, package)
    return next(packed.glob("*.whl"))


def repair(wheel, out, cuda):
    if sys.platform == "win32":
        # Don't vendor NVIDIA's driver: it belongs to the user's system.
        exclude = ["nvcuda.dll"]
        search_paths = [str(cuda / "bin")]
        # Old CUDA installs NVTX outside the toolkit. Match upstream torch's
        # NVTOOLSEXT_PATH/default lookup and vendor the redistributable DLL.
        program_files = Path(os.environ.get("ProgramFiles", "C:/Program Files"))
        nvtx = Path(os.environ.get("NVTOOLSEXT_PATH", str(program_files / "NVIDIA Corporation/NvToolsExt"))) / "bin/x64"
        if nvtx.is_dir():
            search_paths.append(str(nvtx))
        if not wheel.name.startswith("torch-"):
            # torch is installed before its companions and loads its own DLLs.
            # Do not duplicate or rename those shared libraries in each wheel.
            libraries = Path(sysconfig.get_path("platlib")) / "torch/lib"
            exclude.extend(sorted(p.name for p in libraries.glob("*")
                                  if p.is_file() and p.suffix.lower() == ".dll"))
        # Upstream already bundles torch/lib (and audio's sibling DLLs).
        # Resolve these in-wheel, preserve their names, but still audit their
        # transitive dependencies and vendor missing CUDA runtime libraries.
        run(os.environ.get("WHEEL_REPAIR_PYTHON", sys.executable), "-m", "delvewheel", "repair", "--add-path", os.pathsep.join(search_paths),
            "--ignore-existing", "--analyze-existing",
            "--exclude", ";".join(exclude), "--wheel-dir", out, wheel)
    else:
        # CUDA libraries are redistributable runtime dependencies. libcuda is
        # deliberately excluded (driver). Older auditwheel defaults to glibc
        # 2.5, which rejects wheels built on Ubuntu 18.04 and later. Request the
        # build host's conservative baseline; auditwheel still checks symbols
        # and may additionally report an older ABI when the wheel supports it.
        exclude = ["--exclude", "libcuda.so.1"]
        if not wheel.name.startswith("torch-"):
            # These are supplied by the matching torch wheel, not by Linux.
            for library in ("libtorch.so", "libtorch_cpu.so", "libtorch_cuda.so", "libtorch_python.so", "libc10.so", "libc10_cuda.so"):
                exclude.extend(["--exclude", library])
        command = [sys.executable, "-m", "auditwheel", "repair", "--plat", manylinux_platform()] + exclude + ["--wheel-dir", out]
        if wheel.name.startswith("torchaudio-"):
            with tempfile.TemporaryDirectory(dir=str(out)) as scratch:
                prepared = prepare_audio_wheel(wheel, Path(scratch))
                run(*command, prepared)
        else:
            run(*command, wheel)


def create_smoke_environment(directory):
    run(sys.executable, "-m", "venv", directory)
    python = directory / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    # Python 3.6 seeds pip 18.1, which cannot install PEP 600 manylinux tags.
    # pip selects the newest release compatible with the interpreter.
    run(python, "-m", "pip", "install", "--upgrade", "pip")
    return python


def install_windows_repair_tool():
    # Modern delvewheel runs independently of the target wheel's Python ABI.
    # Installing it into Python 3.6 silently selects an obsolete CLI instead.
    run(os.environ.get("WHEEL_REPAIR_PYTHON", sys.executable), "-m", "pip", "install", "delvewheel>=1.13.2")


def torch_version_environment(spec):
    version = spec["torch"] + "+" + spec["local"]
    major, minor, _ = spec["torch"].split(".")
    return {"PYTORCH_BUILD_VERSION": version, "PYTORCH_BUILD_NUMBER": "1",
            "PYTORCH_VERSION": version,
            # PEP 440 forbids local labels in >= bounds. The runtime
            # constraints file below still pins the exact local torch wheel.
            "PYTORCH_VERSION_GE": spec["torch"],
            "PYTORCH_VERSION_LT": major + "." + str(int(minor) + 1)}


def cpu_build_environment():
    # Upstream FindARM.cmake provides a baseline fallback when its SVE/BF16
    # compiler probe fails. Hosted ARM builders need not provide optional SVE.
    if sys.platform == "linux" and platform.machine() == "aarch64":
        return {"BUILD_IGNORE_SVE_UNAVAILABLE": "1"}
    return {}


def compiler_parallelism(spec):
    jobs = str(spec.get("build_jobs", 2))
    if jobs not in ("1", "2"):
        raise ValueError("Hosted build_jobs must be 1 or 2")
    return {"MAX_JOBS": jobs, "CMAKE_BUILD_PARALLEL_LEVEL": jobs}


def wheel_record(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return {"name": path.name, "sha256": digest.hexdigest(), "size": path.stat().st_size}


def load_core(spec, directory):
    checkpoint = json.loads((directory / "core.json").read_text())
    if checkpoint["fingerprint"] != spec["fingerprint"]:
        raise ValueError("Core checkpoint belongs to a different build")
    record = checkpoint["wheel"]
    name = record["name"]
    if Path(name).name != name or not name.startswith("torch-" + spec["torch"] + "+" + spec["local"] + "-") or not name.endswith(".whl"):
        raise ValueError("Unsafe or incompatible core checkpoint wheel")
    wheel = directory / name
    if record["size"] <= 0 or wheel_record(wheel) != record or not checkpoint["verification"].get("cpu_ops"):
        raise ValueError("Core checkpoint hash/verification mismatch")
    return wheel, checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True)
    parser.add_argument("--output", default="dist")
    parser.add_argument("--stage", choices=("all", "torch", "companions"), default="all")
    parser.add_argument("--core", default="core", help="Verified torch checkpoint from the core job")
    args = parser.parse_args()
    spec = json.loads(Path(args.spec).read_text())
    root = Path.cwd().resolve()
    work = root / "work"
    # Python 3.6/Windows resolve() can leave a missing relative path unchanged.
    # Anchor it before creating dist or changing cwd for the fresh smoke test.
    out = (root / args.output).resolve()
    work.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    cuda = Path(os.environ.get("CUDA_PATH", "/usr/local/cuda"))
    env = os.environ.copy()
    env.update(cpu_build_environment())
    env.update(compiler_parallelism(spec))
    env.update(windows_compiler_environment(spec))
    env.update(compiler_cache_environment())
    env.update({"CUDA_HOME": str(cuda), "CUDA_PATH": str(cuda),
                # Also applies to pip's isolated PEP 517 build environment.
                "PIP_PREFER_BINARY": "1",
                "TORCH_CUDA_ARCH_LIST": ";".join(spec["architectures"]),
                "CMAKE_GENERATOR": "Ninja",
                "USE_CUDA": "1", "FORCE_CUDA": "1", "BUILD_TEST": "0",
                "USE_DISTRIBUTED": "0", "USE_NCCL": "0", "USE_CUDNN": "0",
                "USE_FLASH_ATTENTION": "0", "USE_MEM_EFF_ATTENTION": "0",
                "USE_CUSPARSELT": "0", "USE_CUFILE": "0", "USE_KINETO": "0",
                "USE_ITT": "0", "USE_MKLDNN": "0", "USE_NNPACK": "0",
                "BUILD_SOX": "0", "BUILD_KALDI": "0", "USE_FFMPEG": "0",
                "TORCHVISION_USE_NVJPEG": "0", "CMAKE_POLICY_VERSION_MINIMUM": "3.5"})
    if sys.platform == "win32":
        env["DISTUTILS_USE_SDK"] = "1"
    if spec["name"] == "kepler30":
        env.update({"USE_FBGEMM": "0", "USE_QNNPACK": "0", "USE_PYTORCH_QNNPACK": "0", "USE_XNNPACK": "0", "USE_NUMPY": "1"})
    if sys.platform != "win32":
        env["LD_LIBRARY_PATH"] = str(cuda / "lib64") + ":" + env.get("LD_LIBRARY_PATH", "")
    pyminor = sys.version_info.minor
    if pyminor <= 8:
        pip("install", "--prefer-binary", "setuptools<60", "wheel<0.38", "cmake<3.20", "ninja", "numpy<1.20", "pyyaml<6", "typing_extensions", "cffi", "future", "six", "requests", "pillow<10")
    else:
        # Newest sdists can drop an experimental ABI before older wheels do.
        # CFFI is only needed by the 1.6 lane and rejects CPython 3.13t entirely.
        # 2.7's requirements.txt explicitly caps setuptools on Windows.
        # torchvision imports setuptools.command.bdist_wheel (added in 70.1).
        # An upper bound alone leaves hosted Windows' setuptools 65.5 in place.
        setuptools = "setuptools>=70.1,<=75.8.2" if spec["name"] == "kepler" else "setuptools>=70.1,<82"
        pip("install", "--prefer-binary", setuptools, "wheel", "cmake>=3.27,<4", "ninja", "numpy<3", "pyyaml", "typing_extensions", "packaging", "six", "requests", "pillow", "filelock", "sympy", "networkx", "jinja2", "fsspec", "psutil", "astunparse", "optree>=0.13.0")
    if sys.platform == "win32":
        install_windows_repair_tool()
    else:
        # Ubuntu ships older patchelf than current auditwheel accepts.
        pip("install", "auditwheel", "patchelf>=0.14.5")
    sources = {}
    source_patches = []
    wheels = []
    env.update(torch_version_environment(spec))
    torch_version = env["PYTORCH_BUILD_VERSION"]
    if args.stage == "companions":
        core_wheel, checkpoint = load_core(spec, root / args.core)
        sources.update(checkpoint["sources"])
        source_patches.extend(checkpoint["source_patches"])
        pip("install", "--prefer-binary", core_wheel)
        shutil.copy2(str(core_wheel), str(out / core_wheel.name))
        wheels.append(out / core_wheel.name)
    for repository, package, version in (("pytorch", "torch", spec["torch"]), ("vision", "torchvision", spec["vision"]), ("audio", "torchaudio", spec["audio"])):
        if (args.stage == "torch" and package != "torch") or (args.stage == "companions" and package == "torch"):
            continue
        source = work / repository
        sources[repository] = checkout(repository, version, source)
        if package == "torch" and spec["name"] == "kepler30":
            patch_sm30(source)
            source_patches.append("cpp_extension sm_30 allowlist")
            if sys.platform == "win32":
                patch_windows_sdk(source)
                source_patches.append("upstream 409efeb Windows SDK compatibility")
        if package == "torchaudio" and spec["name"] == "kepler" and sys.platform == "win32" and sysconfig.get_config_var("Py_GIL_DISABLED"):
            patch_audio_free_threaded(source)
            source_patches.append("torchaudio FindPython3 requires free-threaded ABI")
        env["BUILD_VERSION"] = version + "+" + spec["local"]
        raw = work / (package + "-wheels")
        raw.mkdir(exist_ok=True)
        # New torch uses scikit-build-core; old versions use their original
        # setup.py. No upstream workflow or build implementation is vendored.
        project = source / "pyproject.toml"
        modern_backend = package == "torch" and project.exists() and "scikit_build_core.build" in project.read_text()
        if modern_backend:
            # Otherwise pip hides the compiler's progress until completion,
            # leaving only "still running" if the hosted job times out.
            modern_torch_wheel(source, raw, env)
        else:
            legacy_windows = package == "torch" and spec["name"] == "kepler30" and sys.platform == "win32"
            build_command = run_cuda102_windows_build if legacy_windows else run
            build_command(sys.executable, "setup.py", "bdist_wheel", "--dist-dir", raw, cwd=str(source), env=env)
        built = list(raw.glob("*.whl"))
        if len(built) != 1:
            raise RuntimeError("Expected exactly one upstream wheel for " + package)
        repaired = work / (package + "-repaired")
        repaired.mkdir(exist_ok=True)
        # auditwheel must see the toolkit and the already installed torch libs.
        os.environ.update({k: env[k] for k in ("LD_LIBRARY_PATH",) if k in env})
        repair(built[0], repaired, cuda)
        repaired_wheels = list(repaired.glob("*.whl"))
        if len(repaired_wheels) != 1:
            raise RuntimeError("Wheel repair produced an unexpected result")
        wheel = repaired_wheels[0]
        pip("install", "--no-deps", "--force-reinstall", wheel)
        shutil.copy2(str(wheel), str(out / wheel.name))
        wheels.append(out / wheel.name)
    # Resolve runtime dependencies without letting pip replace the local torch.
    constraints = work / "constraints.txt"
    constraints.write_text("torch==" + torch_version + "\n")
    pip("install", "--prefer-binary", "--constraint", constraints, *wheels)
    # Verify in a fresh environment, without the toolkit on the loader path.
    # Otherwise a broken wheel could pass by finding unbundled build libraries.
    fresh = work / "smoke-env"
    fresh_python = create_smoke_environment(fresh)
    run(fresh_python, "-m", "pip", "install", "--prefer-binary", "--constraint", constraints, *wheels)
    clean = env.copy()
    clean.pop("LD_LIBRARY_PATH", None)
    clean.pop("PYTHONPATH", None)
    clean["PATH"] = os.pathsep.join(p for p in clean.get("PATH", "").split(os.pathsep) if str(cuda).lower() not in p.lower())
    smoke = root / "scripts/smoke.py"
    smoke_command = [fresh_python, smoke, "--spec", str(Path(args.spec).resolve()), "--report", str(out / "smoke.json")]
    if args.stage == "torch":
        smoke_command.append("--torch-only")
    run(*smoke_command, cwd=str(work), env=clean)
    if args.stage == "torch":
        checkpoint = {"fingerprint": spec["fingerprint"], "sources": sources,
                      "source_patches": source_patches, "wheel": wheel_record(wheels[0]),
                      "verification": json.loads((out / "smoke.json").read_text())}
        (out / "core.json").write_text(json.dumps(checkpoint, indent=2) + "\n")
        (out / "smoke.json").unlink()
        return
    manifest = dict(spec, sources=sources, verification=json.loads((out / "smoke.json").read_text()),
                    wheels=[wheel_record(w) for w in wheels],
                    disabled_features=["cuDNN", "distributed/NCCL", "FlashAttention", "memory-efficient attention", "cuSPARSELt", "cuFile", "Kineto", "MKLDNN", "NNPACK", "FFmpeg", "SoX", "Kaldi", "NVJPEG"],
                     source_patch="; ".join(source_patches) or None)
    (out / "smoke.json").unlink()
    (out / (spec["id"] + ".json")).write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
