import ast
import copy
import hashlib
import json
import os
import http.client
import io
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest
from urllib.error import HTTPError
import zipfile
from unittest.mock import Mock, patch
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build import patch_sm30
import build
from plan import binary_python_versions, compatible_domain, matrix_rows, python_versions, release_tag, stable_releases, upstream_file
from publish import finalize, publish_bundle, validate_bundle
from github_api import GitHub


class GitHubReadTests(unittest.TestCase):
    def test_rate_limited_read_waits_for_retry_after(self):
        error = HTTPError("https://api.github.com/test", 429, "Too Many Requests",
                          {"Retry-After": "75"}, None)
        with patch("github_api.urllib.request.urlopen", side_effect=[error, io.BytesIO(b'{"ok":true}')]), \
             patch("github_api.time.sleep") as sleep:
            self.assertEqual(GitHub("test/repo").request("/test"), {"ok": True})
        sleep.assert_called_once_with(75)

    def test_read_does_not_retry_before_a_long_rate_limit_resets(self):
        error = HTTPError("https://api.github.com/test", 403, "Forbidden",
                          {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "2000"}, None)
        with patch("github_api.urllib.request.urlopen", side_effect=error) as request, \
             patch("github_api.time.time", return_value=1000), patch("github_api.time.sleep") as sleep:
            with self.assertRaises(HTTPError):
                GitHub("test/repo").request("/test")
        request.assert_called_once()
        sleep.assert_not_called()


class UploadTests(unittest.TestCase):
    def setUp(self):
        (ROOT / ".tmp").mkdir(exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=ROOT / ".tmp")
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "test+cuda.whl"
        self.path.write_bytes(b"complete wheel contents")
        self.gh = GitHub("test/repo")
        self.release = {"id": 1, "upload_url": "https://uploads.github.com/repos/test/repo/releases/1/assets{?name,label}"}

    def connection(self, status):
        connection = Mock()
        connection.getresponse.return_value.status = status
        connection.getresponse.return_value.read.return_value = b'{"id": 5}'
        return connection

    def test_server_failure_retries_full_body_and_removes_only_its_starter(self):
        first, second = self.connection(500), self.connection(201)
        with patch("github_api.http.client.HTTPSConnection", side_effect=[first, second]), patch("github_api.time.sleep") as sleep, patch.object(self.gh, "assets", return_value=[{"id": 9, "name": self.path.name, "state": "starter"}, {"id": 10, "name": "other.whl", "state": "starter"}]), patch.object(self.gh, "request") as request:
            self.assertEqual(self.gh.upload(self.release, self.path), {"id": 5})
        request.assert_called_once_with("/repos/test/repo/releases/assets/9", "DELETE")
        sleep.assert_called_once_with(2)
        for connection in (first, second):
            connection.send.assert_called_once_with(self.path.read_bytes())
            connection.close.assert_called_once()

    def test_lost_response_recognizes_an_already_committed_matching_upload(self):
        connection = self.connection(201)
        connection.getresponse.side_effect = http.client.RemoteDisconnected("lost response")
        asset = {"id": 9, "name": self.path.name, "state": "uploaded", "size": self.path.stat().st_size, "digest": "sha256:" + hashlib.sha256(self.path.read_bytes()).hexdigest()}
        with patch("github_api.http.client.HTTPSConnection", return_value=connection) as factory, patch("github_api.time.sleep"), patch.object(self.gh, "assets", return_value=[asset]), patch.object(self.gh, "request") as request:
            self.assertEqual(self.gh.upload(self.release, self.path), asset)
        factory.assert_called_once()
        request.assert_not_called()

    def test_completed_asset_with_wrong_digest_is_not_deleted_or_accepted(self):
        with patch("github_api.http.client.HTTPSConnection", return_value=self.connection(502)), patch("github_api.time.sleep"), patch.object(self.gh, "assets", return_value=[{"id": 9, "name": self.path.name, "state": "uploaded", "size": self.path.stat().st_size, "digest": "sha256:wrong"}]), patch.object(self.gh, "request") as request:
            with self.assertRaisesRegex(RuntimeError, "verify"):
                self.gh.upload(self.release, self.path)
        request.assert_not_called()

    def test_permanent_http_error_is_not_retried(self):
        with patch("github_api.http.client.HTTPSConnection", return_value=self.connection(401)) as factory, patch("github_api.time.sleep") as sleep:
            with self.assertRaisesRegex(RuntimeError, "HTTP 401"):
                self.gh.upload(self.release, self.path)
        factory.assert_called_once()
        sleep.assert_not_called()

    def test_transient_http_retries_are_bounded(self):
        with patch("github_api.http.client.HTTPSConnection", side_effect=[self.connection(503) for _ in range(4)]) as factory, patch("github_api.time.sleep") as sleep, patch.object(self.gh, "assets", return_value=[]):
            with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
                self.gh.upload(self.release, self.path)
        self.assertEqual(factory.call_count, 4)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [2, 4, 8])


class PlanningTests(unittest.TestCase):
    def test_release_filter_and_semver_sort(self):
        releases = [{"tag_name": tag, "draft": draft, "prerelease": pre} for tag, draft, pre in
                    [("v2.9.0", False, False), ("v2.10.0", False, False), ("v2.11.0", True, False),
                     ("v2.12.0rc1", False, True), ("nightly", False, False)]]
        self.assertEqual(stable_releases(releases, "2.9.0"), ["2.9.0", "2.10.0"])

    def test_python_and_free_threaded(self):
        fixture = json.loads((ROOT / "tests/fixtures.json").read_text())
        self.assertEqual(python_versions(fixture["document"], "2.15.0"),
                         ["3.11", "3.12", "3.13", "3.14", "3.15", "3.13t", "3.14t", "3.15t"])

    def test_legacy_python_row(self):
        self.assertEqual(python_versions("| PyTorch version | Python | C++ |\n"
                                         "| 2.7 | >=3.9, <=3.13, (3.13t experimental) | C++17 |", "2.7.1"),
                         ["3.9", "3.10", "3.11", "3.12", "3.13", "3.13t"])

    def test_unknown_python_fails_closed(self):
        with self.assertRaises(ValueError):
            python_versions("", "2.16.0")
        with self.assertRaises(ValueError):
            python_versions("| PyTorch version | Python |\n| 2.16 | unknown |", "2.16.0",
                            fallback=Mock(side_effect=AssertionError("invalid compatibility row was ignored")))

    def test_release_roadmap_is_not_a_python_compatibility_row(self):
        document = ("| PyTorch version | Python | C++ |\n"
                    "| 2.15 | >=3.11, <=(3.15, 3.15t experimental) | C++20 |\n\n"
                    "| Version | Branch cut | Release |\n"
                    "| 2.16 | 30 Nov 2026 | 22 Dec 2026 |\n")
        expected = ["3.11", "3.12", "3.13", "3.14", "3.14t", "3.15", "3.15t"]
        gh = Mock()
        with patch("plan.upstream_file", return_value="FULL_PYTHON_VERSIONS = " + repr(expected)) as fetch:
            self.assertEqual(python_versions(document, "2.16.0", lambda version: binary_python_versions(gh, version)), expected)
        fetch.assert_called_once_with(gh, "2.16.0", ".github/scripts/generate_binary_build_matrix.py")

    def test_upstream_binary_matrix_must_declare_literal_versions(self):
        with patch("plan.upstream_file", return_value='FULL_PYTHON_VERSIONS = ["3.11", "unknown"]'):
            with self.assertRaisesRegex(ValueError, "upstream binary Python"):
                binary_python_versions(Mock(), "2.16.0")

    def test_upstream_file_reads_tagged_contents_without_following_raw_url(self):
        gh = Mock()
        gh.request.return_value = {"type": "file", "encoding": "base64", "content": "dG9y\nY2gK",
                                   "download_url": "https://raw.githubusercontent.com/unused"}
        self.assertEqual(upstream_file(gh, "2.16.0", "RELEASE.md"), "torch\n")
        gh.request.assert_called_once_with("/repos/pytorch/pytorch/contents/RELEASE.md?ref=v2.16.0")

    def test_known_release_metadata_can_be_planned_without_accessing_upstream_files(self):
        config = json.loads((ROOT / "config.json").read_text())
        config["lanes"] = [next(lane for lane in config["lanes"] if lane["name"] == "maxwell")]
        versions = ["2.15.0", "2.16.0"]
        domains = {(name, version): "1.0.0" for name in ("torchvision", "torchaudio") for version in versions}
        fallback = Mock(side_effect=AssertionError("known tag must not fetch upstream metadata"))
        rows = matrix_rows(config, versions, {}, domains, fallback)
        self.assertEqual(len(rows), 30)
        self.assertIn("maxwell-2.15.0-linux-x86_64-cp313t-r1", {row["id"] for row in rows})
        self.assertNotIn("maxwell-2.16.0-linux-x86_64-cp313t-r1", {row["id"] for row in rows})

    def test_domain_actual_requirements_not_minor_arithmetic(self):
        self.assertTrue(compatible_domain({"requires_dist": ["torch>=2.14", "numpy"]}, "2.15.0"))
        self.assertFalse(compatible_domain({"requires_dist": ["torch==2.7.1"]}, "2.15.0"))
        self.assertTrue(compatible_domain({"requires_dist": ["torch==2.7.1"]}, "2.7.1"))
        self.assertFalse(compatible_domain({}, "2.15.0"))
        self.assertFalse(compatible_domain({"requires_dist": ["torch"]}, "1.6.0"))

    def rows(self):
        fixture = json.loads((ROOT / "tests/fixtures.json").read_text())
        config = json.loads((ROOT / "config.json").read_text())
        domains = {(name, v): fixture[name] for name in ("torchvision", "torchaudio") for v in ("1.6.0", "2.7.1", "2.15.0")}
        return matrix_rows(config, fixture["versions"], {"2.15.0": fixture["document"]}, domains)

    def test_unique_jobs_and_versions(self):
        rows = self.rows()
        self.assertLessEqual(len(rows), 256)
        self.assertEqual(len({r["id"] for r in rows}), len(rows))
        for row in rows:
            self.assertEqual(len(row["fingerprint"]), 64)
            self.assertIn(row["python"].replace(".", ""), row["local"])

    def test_old_lanes_are_not_rebuilt_as_latest(self):
        for row in self.rows():
            if row["name"] == "kepler":
                self.assertEqual(row["torch"], "2.7.1")
                self.assertEqual(row["architectures"], ["3.5", "3.7"])
            if row["name"] == "kepler30":
                self.assertEqual(row["torch"], "1.6.0")

    def test_arm_is_native_and_not_jetson(self):
        for row in self.rows():
            if row["platform"] == "linux-aarch64":
                self.assertEqual(row["runner"], "ubuntu-24.04-arm")
                self.assertNotIn(row["name"], ("kepler", "kepler30", "maxwell", "pascal"))
                self.assertNotIn("5.3", row["architectures"])

    def test_cuda13_splits_targets_without_losing_gpu_or_python_coverage(self):
        rows = [r for r in self.rows() if r["cuda"].startswith("13.")]
        fixture = json.loads((ROOT / "tests/fixtures.json").read_text())
        pythons = set(python_versions(fixture["document"], "2.15.0"))
        expected = {"linux-x86_64": {"7.5", "8.0", "8.6", "8.9", "9.0", "10.0", "12.0+PTX"},
                    "windows-x86_64": {"7.5", "8.0", "8.6", "8.9", "9.0", "10.0", "12.0+PTX"},
                    "linux-aarch64": {"8.0", "9.0", "10.0", "11.0", "12.0+PTX"}}
        for row in rows:
            self.assertEqual(len(row["architectures"]), 1)
            self.assertEqual(row["build_jobs"], 1)
        for platform, architectures in expected.items():
            selected = [r for r in rows if r["platform"] == platform]
            self.assertEqual({r["python"] for r in selected}, pythons)
            for python in pythons:
                targets = [r["architectures"][0] for r in selected if r["python"] == python]
                self.assertEqual(set(targets), architectures)
                self.assertEqual(len(targets), len(architectures))

    def test_revision_separates_immutable_releases(self):
        self.assertNotEqual(release_tag("2.15.0", "maxwell", 1), release_tag("2.15.0", "maxwell", 2))


class PublicationTests(unittest.TestCase):
    def setUp(self):
        base = ROOT / ".tmp"
        base.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.spec = {"id": "test-bundle", "fingerprint": "abc", "tag": "test-tag", "local": "test"}
        wheels = []
        for package in ("torch", "torchvision", "torchaudio"):
            path = self.directory / (package + "-1.0+test-py3-none-any.whl")
            path.write_bytes(package.encode())
            wheels.append({"name": path.name, "size": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        self.manifest = dict(self.spec, wheels=wheels, verification={"imports": True, "cpu_ops": True})
        self.save()

    def save(self):
        (self.directory / "test-bundle.json").write_text(json.dumps(self.manifest))

    def uploaded_assets(self):
        return [{"name": w["name"], "state": "uploaded", "size": w["size"]} for w in self.manifest["wheels"]] + [
            {"name": "test-bundle.json", "state": "uploaded", "size": 500}]

    def test_complete_bundle(self):
        files, manifest = validate_bundle(self.spec, self.directory)
        self.assertEqual(len(files), 3)
        self.assertEqual(manifest.name, "test-bundle.json")

    def test_missing_domain_prevents_publication(self):
        self.manifest["wheels"].pop()
        self.save()
        with self.assertRaises(ValueError):
            validate_bundle(self.spec, self.directory)

    def test_tampering_prevents_publication(self):
        (self.directory / self.manifest["wheels"][0]["name"]).write_bytes(b"tampered")
        with self.assertRaises(ValueError):
            validate_bundle(self.spec, self.directory)

    def test_bad_smoke_prevents_publication(self):
        self.manifest["verification"]["imports"] = False
        self.save()
        with self.assertRaises(ValueError):
            validate_bundle(self.spec, self.directory)

    def test_wrong_fingerprint_prevents_publication(self):
        self.manifest["fingerprint"] = "different"
        self.save()
        with self.assertRaises(ValueError):
            validate_bundle(self.spec, self.directory)

    def test_manifest_is_uploaded_last(self):
        gh = Mock(repository="test/repo")
        gh.release.return_value = {"id": 1, "draft": True}
        gh.assets.return_value = []
        publish_bundle(gh, self.spec, self.directory)
        self.assertEqual(gh.upload.call_args_list[-1].args[1].name, "test-bundle.json")

    def test_completed_bundle_is_not_overwritten(self):
        gh = Mock(repository="test/repo")
        gh.release.return_value = {"id": 1, "draft": False}
        gh.assets.return_value = self.uploaded_assets()
        publish_bundle(gh, self.spec, self.directory)
        gh.upload.assert_not_called()

    def test_incomplete_release_stays_draft(self):
        gh = Mock(repository="test/repo")
        gh.release.return_value = {"id": 1, "draft": True}
        gh.assets.return_value = []
        finalize(gh, [self.spec])
        gh.request.assert_not_called()

    def test_complete_release_is_published(self):
        gh = Mock(repository="test/repo")
        gh.release.return_value = {"id": 1, "draft": True}
        gh.assets.return_value = self.uploaded_assets()
        finalize(gh, [self.spec])
        self.assertEqual(gh.request.call_args.args[1], "PATCH")
        self.assertFalse(gh.request.call_args.args[2]["draft"])

    def test_open_commit_marker_cannot_publish_a_release(self):
        gh = Mock(repository="test/repo")
        gh.release.return_value = {"id": 1, "draft": True}
        assets = self.uploaded_assets()
        assets[-1]["state"] = "open"
        gh.assets.return_value = assets
        finalize(gh, [self.spec])
        gh.request.assert_not_called()

    def test_uploaded_marker_without_all_wheels_cannot_publish_a_release(self):
        gh = Mock(repository="test/repo")
        gh.release.return_value = {"id": 1, "draft": True}
        gh.assets.return_value = self.uploaded_assets()[1:]
        finalize(gh, [self.spec])
        gh.request.assert_not_called()


class BuildCompatibilityTests(unittest.TestCase):
    def test_output_is_absolute_even_when_python36_resolve_leaves_missing_paths_unchanged(self):
        (ROOT / ".tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as directory:
            root = Path(directory)
            spec = root / "spec.json"
            spec.write_text(json.dumps({"name": "kepler30", "architectures": ["3.0"]}))
            with patch("build.Path.cwd", return_value=root), patch("build.Path.resolve", lambda p: p), patch("build.Path.mkdir", autospec=True) as mkdir, patch("build.sys.argv", ["build.py", "--spec", str(spec), "--output", "dist"]), patch("build.pip", side_effect=RuntimeError("stop before compilation")):
                with self.assertRaisesRegex(RuntimeError, "stop before compilation"):
                    build.main()
            self.assertIn(root / "dist", [c.args[0] for c in mkdir.call_args_list])

    def test_windows_repair_searches_separately_installed_nvtx_runtime(self):
        (ROOT / ".tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as directory:
            nvtx = Path(directory) / "NvToolsExt"
            (nvtx / "bin/x64").mkdir(parents=True)
            with patch.dict(os.environ, {"NVTOOLSEXT_PATH": str(nvtx)}), patch("build.sys.platform", "win32"), patch("build.run") as run:
                build.repair(Path("torch-test.whl"), Path("out"), Path("cuda"))
            args = run.call_args.args
            self.assertIn(str(nvtx / "bin/x64"), args[args.index("--add-path") + 1].split(os.pathsep))
            self.assertEqual(args[args.index("--exclude") + 1], "nvcuda.dll")

    def test_windows_repair_uses_modern_control_python_for_old_target_wheels(self):
        with patch.dict(os.environ, {"WHEEL_REPAIR_PYTHON": "control/python.exe"}), patch("build.sys.platform", "win32"), patch("build.run") as run:
            build.repair(Path("torch-1.6-cp36-cp36m-win_amd64.whl"), Path("out"), Path("cuda"))
        self.assertEqual(run.call_args.args[:4], ("control/python.exe", "-m", "delvewheel", "repair"))

    def test_windows_repair_tool_is_installed_with_modern_python(self):
        with patch.dict(os.environ, {"WHEEL_REPAIR_PYTHON": "control/python.exe"}), patch("build.run") as run:
            build.install_windows_repair_tool()
        self.assertEqual(run.call_args.args, ("control/python.exe", "-m", "pip", "install", "delvewheel>=1.13.2"))

    def test_cuda102_windows_pins_supported_v141_toolset_and_period_sdk(self):
        workflow = (ROOT / ".github/workflows/build-stage.yml").read_text()
        self.assertIn("Microsoft.VisualStudio.Component.VC.v141.x86.x64", workflow)
        self.assertIn("Microsoft.VisualStudio.Component.Windows10SDK.19041", workflow)
        self.assertIn("toolset: ${{ matrix.name == 'kepler30' && '14.16' || '' }}", workflow)
        self.assertIn("sdk: ${{ matrix.name == 'kepler30' && '10.0.19041.0' || '' }}", workflow)
        self.assertIn("Test-Path", workflow)
        self.assertIn("include\\10.0.19041.0\\um\\Windows.h", workflow)
        self.assertIn("$env:VCToolsVersion -notlike '14.16.*'", workflow)

    def test_cuda102_thrust_retry_resumes_the_same_build_after_known_compiler_failure(self):
        error = "C:/CUDA/v10.2/include/thrust/detail/type_traits/is_metafunction_defined.h(28): error C2993: 'T': invalid type for non-type template parameter '__formal'\n"
        first = Mock(stdout=io.StringIO(error))
        first.wait.return_value = 1
        second = Mock(stdout=io.StringIO("build succeeded\n"))
        second.wait.return_value = 0
        with patch("build.subprocess.Popen", side_effect=[first, second]) as popen:
            build.run_cuda102_windows_build("compiler", "same-build", cwd="source", env={})
        self.assertEqual(popen.call_count, 2)
        self.assertEqual(popen.call_args_list[0], popen.call_args_list[1])

    def test_cuda102_thrust_retry_does_not_retry_other_build_errors(self):
        process = Mock(stdout=io.StringIO("source.cpp(1): error C2993: invalid template '__formal'\n"))
        process.wait.return_value = 1
        with patch("build.subprocess.Popen", return_value=process) as popen:
            with self.assertRaises(subprocess.CalledProcessError):
                build.run_cuda102_windows_build("compiler")
        self.assertEqual(popen.call_count, 1)

    def test_cuda102_thrust_retry_is_bounded(self):
        error = "C:/CUDA/v10.2/include/thrust/detail/type_traits/is_metafunction_defined.h(28): error C2993: 'T': non-type template parameter '__formal'\n"
        def failed(*args, **kwargs):
            process = Mock(stdout=io.StringIO(error))
            process.wait.return_value = 1
            return process
        with patch("build.subprocess.Popen", side_effect=failed) as popen:
            with self.assertRaises(subprocess.CalledProcessError):
                build.run_cuda102_windows_build("compiler")
        self.assertEqual(popen.call_count, 5)

    def test_companion_version_bounds_exclude_local_labels_but_accept_local_torch(self):
        spec = {"torch": "2.15.0", "local": "cu126.maxwell.cp314"}
        env = build.torch_version_environment(spec)
        requirement = Requirement("torch>=" + env["PYTORCH_VERSION_GE"] + ",<" + env["PYTORCH_VERSION_LT"])
        self.assertIn("2.15.0+cu126.maxwell.cp314", requirement.specifier)
        self.assertNotIn("2.16.0", requirement.specifier)
        self.assertEqual(env["PYTORCH_VERSION"], "2.15.0+cu126.maxwell.cp314")
        self.assertEqual(env["PYTORCH_BUILD_VERSION"], env["PYTORCH_VERSION"])

    def test_windows_sdk_backport_is_narrow_and_fails_closed(self):
        (ROOT / ".tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as directory:
            source = Path(directory)
            target = source / "cmake/Dependencies.cmake"
            target.parent.mkdir()
            target.write_text("if(MSVC)\n  foreach(flag_var \n    CMAKE_C_FLAGS)\n  endforeach()\nendif()\n")
            build.patch_windows_sdk(source)
            self.assertIn("if(MSVC)\n  add_definitions(-D_UCRT_LEGACY_INFINITY)\n  foreach(flag_var ", target.read_text())
            self.assertEqual(target.read_text().count("-D_UCRT_LEGACY_INFINITY"), 1)
            with self.assertRaises(RuntimeError):
                build.patch_windows_sdk(source)

    def test_linux_audio_repair_audits_the_prepared_wheel_without_excluding_its_libraries(self):
        (ROOT / ".tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as directory:
            root = Path(directory)
            prepared = root / "prepared.whl"
            with patch("build.sys.platform", "linux"), patch("build.prepare_audio_wheel", return_value=prepared) as prepare, patch("build.run") as run:
                build.repair(Path("torchaudio-1.0.whl"), root, Path("cuda"))
            prepare.assert_called_once()
            self.assertEqual(run.call_args.args[-1], prepared)
            self.assertNotIn("libtorchaudio.so", run.call_args.args)

    def test_audio_repair_adds_origin_to_bundled_elf_libraries_before_auditwheel(self):
        (ROOT / ".tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as directory:
            root = Path(directory)
            wheel = root / "torchaudio-1.0-py3-none-linux_x86_64.whl"
            with zipfile.ZipFile(wheel, "w") as archive:
                archive.writestr("torchaudio/lib/libtorchaudio.so", b"\x7fELFtest")
                archive.writestr("torchaudio/lib/_torchaudio.so", b"\x7fELFtest")
                archive.writestr("torchaudio/__init__.py", b"pass")
            def commands(*args, **kwargs):
                if args[2:4] == ("wheel", "unpack"):
                    with zipfile.ZipFile(str(args[-1])) as archive:
                        archive.extractall(str(Path(args[5]) / "torchaudio-1.0"))
                elif args[2:4] == ("wheel", "pack"):
                    (Path(args[5]) / wheel.name).touch()
            with patch("build.run", side_effect=commands) as run:
                build.prepare_audio_wheel(wheel, root / "scratch")
            patches = [c.args for c in run.call_args_list if c.args[0] == "patchelf"]
            self.assertEqual(len(patches), 2)
            self.assertTrue(all(c[1:3] == ("--add-rpath", "$ORIGIN") for c in patches))
            self.assertIn("pack", run.call_args_list[-1].args)

    def test_fresh_smoke_environment_upgrades_pip_before_wheel_installation(self):
        with patch("build.sys.platform", "linux"), patch("build.run") as run:
            python = build.create_smoke_environment(Path("smoke-env"))
        self.assertEqual(python, Path("smoke-env/bin/python"))
        self.assertEqual(run.call_args_list[0].args, (sys.executable, "-m", "venv", Path("smoke-env")))
        self.assertEqual(run.call_args_list[1].args, (python, "-m", "pip", "install", "--upgrade", "pip"))

    def test_linux_repair_explicitly_targets_build_host_glibc(self):
        for version, machine in (("2.27", "x86_64"), ("2.35", "x86_64"), ("2.39", "aarch64")):
            with self.subTest(version=version, machine=machine), patch("build.sys.platform", "linux"), patch("build.os.confstr", return_value="glibc " + version), patch("platform.libc_ver", return_value=("glibc", "2.17")), patch("platform.machine", return_value=machine), patch("build.run") as run:
                build.repair(Path("torch-test.whl"), Path("out"), Path("cuda"))
                args = run.call_args.args
                self.assertIn("--plat", args)
                self.assertEqual(args[args.index("--plat") + 1], "manylinux_" + version.replace(".", "_") + "_" + machine)
                self.assertIn("libcuda.so.1", args)

    def test_linux_repair_does_not_guess_when_libc_is_unknown(self):
        with patch("build.sys.platform", "linux"), patch("build.os.confstr", return_value=""), patch("build.run") as run:
            with self.assertRaisesRegex(RuntimeError, "glibc"):
                build.repair(Path("torch-test.whl"), Path("out"), Path("cuda"))
            run.assert_not_called()

    def test_windows_repair_does_not_use_a_manylinux_tag(self):
        with patch("build.sys.platform", "win32"), patch("build.os.confstr") as libc, patch("build.run") as run:
            build.repair(Path("torch-test.whl"), Path("out"), Path("cuda"))
            self.assertIn("delvewheel", run.call_args.args)
            self.assertNotIn("--plat", run.call_args.args)
            libc.assert_not_called()

    def test_windows_repair_resolves_and_analyzes_dlls_already_in_the_wheel(self):
        with patch("build.sys.platform", "win32"), patch("build.run") as run:
            build.repair(Path("torch-test.whl"), Path("out"), Path("cuda"))
        self.assertIn("--ignore-existing", run.call_args.args)
        self.assertIn("--analyze-existing", run.call_args.args)
        self.assertEqual(run.call_args.args[run.call_args.args.index("--exclude") + 1], "nvcuda.dll")

    def test_windows_companions_use_dlls_from_the_matching_installed_torch(self):
        (ROOT / ".tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as directory:
            root = Path(directory)
            libraries = root / "torch/lib"
            libraries.mkdir(parents=True)
            (libraries / "torch_python.dll").touch()
            (libraries / "c10.DLL").touch()
            (libraries / "torch.lib").touch()
            with patch("build.sys.platform", "win32"), patch("build.sysconfig.get_path", return_value=str(root)), patch("build.run") as run:
                build.repair(Path("torchvision-test.whl"), root, Path("cuda"))
            excluded = run.call_args.args[run.call_args.args.index("--exclude") + 1].split(";")
            self.assertEqual(set(excluded), {"nvcuda.dll", "torch_python.dll", "c10.DLL"})

    def test_checkout_enables_long_paths_for_clone_and_recursive_submodules(self):
        success = subprocess.CompletedProcess([], 0, stderr=b"")
        with patch("build.subprocess.run", return_value=success) as run, patch("build.subprocess.check_output", return_value=b"sha\n"):
            build.checkout("pytorch", "2.7.1", Path("source"))
        self.assertEqual(run.call_count, 2)
        for call in run.call_args_list:
            self.assertEqual(call.args[0][:3], ["git", "-c", "core.longpaths=true"])

    def test_git_retries_rate_limited_checkout_but_not_a_bad_tag(self):
        rate_limited = subprocess.CompletedProcess([], 128, stderr=b"The requested URL returned error: 429\n")
        success = subprocess.CompletedProcess([], 0, stderr=b"")
        bad_tag = subprocess.CompletedProcess([], 128, stderr=b"Remote branch v0.0.0 not found\n")
        with patch("build.subprocess.run", side_effect=[rate_limited, success, bad_tag]) as run, \
             patch("build.time.sleep") as sleep:
            build.run_git("clone", "repository", "source")
            self.assertEqual(run.call_args_list[0], run.call_args_list[1])
            with self.assertRaises(subprocess.CalledProcessError):
                build.run_git("clone", "--branch", "v0.0.0", "repository", "source")
        self.assertEqual(run.call_count, 3)
        sleep.assert_called_once_with(60)

    def bootstrap_command(self, minor, index=0, lane="kepler"):
        (ROOT / ".tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as directory:
            root = Path(directory)
            spec = root / "spec.json"
            spec.write_text(json.dumps({"name": lane, "architectures": ["3.5", "3.7"],
                                        "torch": "2.7.1", "vision": "0.22.1", "audio": "2.7.1", "local": "test"}))
            with patch("build.Path.cwd", return_value=root), patch("build.sys.argv", ["build.py", "--spec", str(spec), "--output", str(root / "dist")]), patch("build.sys.version_info", Mock(minor=minor)), patch("build.pip") as pip, patch("build.checkout", side_effect=RuntimeError("stop before compilation")), patch.dict(os.environ):
                with self.assertRaisesRegex(RuntimeError, "stop before compilation"):
                    build.main()
            return pip.call_args_list[index].args

    def test_linux_repair_installs_patchelf_new_enough_for_auditwheel(self):
        with patch("build.sys.platform", "linux"):
            self.assertIn("patchelf>=0.14.5", self.bootstrap_command(7, 1))

    def test_modern_bootstrap_does_not_require_cffi_on_python313t(self):
        self.assertNotIn("cffi", self.bootstrap_command(13))

    def test_linux_arm_build_can_fall_back_when_optional_sve_is_unavailable(self):
        for system, machine in (("linux", "aarch64"), ("linux", "x86_64"), ("win32", "AMD64")):
            with self.subTest(system=system, machine=machine), patch("build.sys.platform", system), patch("build.platform.machine", return_value=machine):
                expected = {"BUILD_IGNORE_SVE_UNAVAILABLE": "1"} if machine == "aarch64" else {}
                self.assertEqual(build.cpu_build_environment(), expected)

    def test_bootstrap_applies_cpu_build_environment(self):
        with patch("build.cpu_build_environment", return_value={}) as environment:
            self.bootstrap_command(11, lane="volta")
        environment.assert_called_once_with()

    def test_compiler_parallelism_respects_lane_memory_budget(self):
        for jobs in (1, 2):
            self.assertEqual(build.compiler_parallelism({"build_jobs": jobs}),
                             {"MAX_JOBS": str(jobs), "CMAKE_BUILD_PARALLEL_LEVEL": str(jobs)})
        self.assertEqual(build.compiler_parallelism({})["MAX_JOBS"], "2")
        with self.assertRaises(ValueError):
            build.compiler_parallelism({"build_jobs": 0})

    def test_bootstrap_applies_lane_compiler_parallelism(self):
        with patch("build.compiler_parallelism", return_value={}) as limits:
            self.bootstrap_command(11, lane="modern80")
        limits.assert_called_once()

    def test_bootstrap_prefers_compatible_wheels_over_newer_sdists(self):
        self.assertIn("--prefer-binary", self.bootstrap_command(13))

    def test_kepler_setuptools_respects_upstream_windows_limit(self):
        self.assertIn("setuptools>=70.1,<=75.8.2", self.bootstrap_command(13))

    def test_modern_bootstrap_upgrades_hosted_setuptools_to_provide_bdist_wheel(self):
        command = self.bootstrap_command(13, lane="maxwell")
        requirement = next(Requirement(a) for a in command if a.startswith("setuptools"))
        self.assertNotIn("65.5.0", requirement.specifier)
        self.assertIn("70.1.0", requirement.specifier)

    def test_cuda102_installer_has_libxml2_before_it_runs(self):
        script = (ROOT / "scripts/linux.sh").read_text()
        apt = script.split("apt-get install", 1)[1].split("git config", 1)[0]
        self.assertIn("libxml2", apt.split())

    def test_conda_python_is_only_a_base_for_an_isolated_build_venv(self):
        script = (ROOT / "scripts/linux.sh").read_text()
        self.assertIn('-p /opt/python-base "python=$PYTHON_VERSION"', script)
        self.assertIn('/opt/python-base/bin/python -m venv /opt/python', script)
        self.assertNotIn('--system-site-packages', script)

    def test_build_scripts_parse_on_python36(self):
        for name in ("build.py", "smoke.py"):
            ast.parse((ROOT / "scripts" / name).read_text(), feature_version=(3, 6))

    def test_modern_torch_build_exposes_compiler_progress(self):
        tree = ast.parse((ROOT / "scripts/build.py").read_text())
        commands = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name) and node.func.id == "pip"
                    and node.args and isinstance(node.args[0], ast.Constant)
                    and node.args[0].value == "wheel"]
        self.assertTrue(commands)
        for command in commands:
            self.assertIn("--verbose", [a.value for a in command.args if isinstance(a, ast.Constant)])

    @unittest.skipUnless(sys.platform == "linux", "POSIX native-crash diagnostic probe")
    def test_smoke_native_crash_records_phase_and_trace_without_a_report(self):
        (ROOT / ".tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as directory:
            root = Path(directory)
            spec, report = root / "spec.json", root / "smoke.json"
            spec.write_text("{}")
            (root / "torch.py").write_text(
                "import resource, ctypes\n"
                "resource.setrlimit(resource.RLIMIT_CORE, (0, 0))\n"
                "ctypes.string_at(0)\n")
            result = subprocess.run([sys.executable, str(ROOT / "scripts/smoke.py"),
                                     "--spec", str(spec), "--report", str(report)],
                                    cwd=root, env=dict(os.environ, PYTHONPATH=str(root)),
                                    capture_output=True, text=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("[smoke] import torch", result.stdout)
            self.assertIn("Fatal Python error", result.stderr)
            self.assertIn("torch.py", result.stderr)
            self.assertFalse(report.exists())

    def test_sm30_patch_is_narrow_and_fails_closed(self):
        base = ROOT / ".tmp"
        base.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as directory:
            source = Path(directory)
            target = source / "torch/utils/cpp_extension.py"
            target.parent.mkdir(parents=True)
            target.write_text("supported_arches = ['3.5', '3.7']\n")
            patch_sm30(source)
            self.assertEqual(target.read_text(), "supported_arches = ['3.0', '3.5', '3.7']\n")
            with self.assertRaises(RuntimeError):
                patch_sm30(source)


if __name__ == "__main__":
    unittest.main()
