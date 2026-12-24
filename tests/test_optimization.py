import json
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build
import scheduler
import publish
from github_api import core_marker, core_complete
from github_api import GitHub


def spec(index=0, **changes):
    result = dict(id="test-" + str(index), fingerprint="fp" + str(index), name="modern80",
                  torch="2.15.0", vision="0.29.2", audio="2.11.1", local="cu132.modern80.cp311",
                  cuda="13.2.0", image="13.2.0-devel-ubuntu24.04", platform="linux-x86_64",
                  architectures=["8.0"], build_jobs=1, python="3.11")
    result.update(changes)
    return result


class OptimizationTests(unittest.TestCase):
    def setUp(self):
        (ROOT / ".tmp").mkdir(exist_ok=True)
        self.settings = scheduler.policy()
        self.state = {"schema": 1, "bundles": {}}

    def test_shared_cache_keeps_platform_toolkit_architecture_and_source_boundaries(self):
        a = spec()
        self.assertEqual(scheduler.cache_prefix(a), scheduler.cache_prefix(spec(python="3.15t", local="other")))
        for key, value in (("platform", "windows-x86_64"), ("torch", "2.15.1"), ("cuda", "12.6.3"),
                           ("architectures", ["9.0"]), ("image", "different")):
            self.assertNotEqual(scheduler.cache_prefix(a), scheduler.cache_prefix(spec(**{key: value})))

    def test_cold_batch_preserves_cache_budget_and_groups_related_abis(self):
        rows = [spec(i) for i in range(12)]
        selected, workers = scheduler.select_batch(rows, self.state, self.settings, 10)
        self.assertEqual(selected, rows[:4])
        self.assertEqual(workers, 4)
        mixed = [rows[0], spec(99, platform="windows-x86_64")] + rows[1:]
        self.assertNotIn(mixed[1], scheduler.select_batch(mixed, self.state, self.settings, 10)[0])

    def test_measured_small_cache_increases_parallelism_without_exceeding_cap(self):
        self.state["bundles"]["old"] = {"cache_prefix": scheduler.cache_prefix(spec()), "cache_bytes": 250 * 1024 ** 2}
        selected, workers = scheduler.select_batch([spec(i) for i in range(20)], self.state, self.settings, 10)
        self.assertEqual(workers, 6)
        self.assertEqual(len(selected), 6)

    def test_small_family_does_not_leave_other_capacity_idle(self):
        rows = [spec()] + [spec(i, platform="windows-x86_64") for i in range(1, 10)]
        selected, workers = scheduler.select_batch(rows, self.state, self.settings, 10)
        self.assertEqual(selected, rows[:4])
        self.assertEqual(workers, 4)

    def test_mixed_measured_families_stay_inside_combined_cache_budget(self):
        rows = [spec()] + [spec(i, platform="windows-x86_64") for i in range(1, 10)]
        self.state["bundles"]["linux"] = {"cache_prefix": scheduler.cache_prefix(spec()), "cache_bytes": 250 * 1024 ** 2}
        selected, workers = scheduler.select_batch(rows, self.state, self.settings, 10)
        self.assertEqual(workers, 4)  # five Windows caches would exceed 8 GiB
        self.assertEqual(selected, rows[:4])

    def test_hard_failure_cools_down_without_blocking_healthy_rows(self):
        a, b = spec(), spec(1)
        report = scheduler.record_result(a, "failure", "torch", 1, 100, 500)
        scheduler.update_state(self.state, [report], self.settings, 1000, "sha")
        with patch.dict(os.environ, {"GITHUB_SHA": "sha"}):
            self.assertEqual(scheduler.select_batch([a, b], self.state, self.settings, 1001)[0], [b])
            self.assertTrue(scheduler.eligible(a, self.state, 1000 + 6 * 3600))
        with patch.dict(os.environ, {"GITHUB_SHA": "fixed"}):
            self.assertTrue(scheduler.eligible(a, self.state, 1001))

    def test_timeouts_get_bounded_immediate_warm_cache_retries(self):
        a = spec()
        for attempt in range(4):
            scheduler.update_state(self.state, [scheduler.record_result(a, "failure", "torch", 124, 300, 100)], self.settings, 100, "sha")
        with patch.dict(os.environ, {"GITHUB_SHA": "sha"}):
            self.assertFalse(scheduler.eligible(a, self.state, 101))
        self.assertEqual(self.state["bundles"][a["id"]]["timeouts"], 4)

    def test_success_resets_failure_state(self):
        a = spec()
        for outcome in ("failure", "success"):
            scheduler.update_state(self.state, [scheduler.record_result(a, outcome, "companions", 1, 100, 0)], self.settings, 100, "sha")
        self.assertEqual(self.state["bundles"][a["id"]]["failures"], 0)
        self.assertEqual(self.state["bundles"][a["id"]]["retry_at"], 0)

    def test_next_batch_is_immediate_but_empty_focused_and_long_chains_stop(self):
        gh = Mock(repository="owner/repo")
        gh.request.return_value = {"sha": "current"}
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as directory, patch("scheduler.Path", wraps=Path):
            old = Path.cwd()
            try:
                os.chdir(directory)
                Path("continuation.json").write_text(json.dumps({"ready": 5, "sha": "current"}))
                self.assertTrue(scheduler.dispatch_next(gh, self.settings, 0, "2.15.0", ""))
                self.assertEqual(gh.request.call_args.args[1], "POST")
                self.assertEqual(gh.request.call_args.args[2]["inputs"], {"torch": "2.15.0", "chain": "1"})
                self.assertFalse(scheduler.dispatch_next(gh, self.settings, 24, "", ""))
                self.assertFalse(scheduler.dispatch_next(gh, self.settings, 0, "", "one"))
                Path("continuation.json").write_text(json.dumps({"ready": 0, "sha": "current"}))
                self.assertFalse(scheduler.dispatch_next(gh, self.settings, 0, "", ""))
            finally:
                os.chdir(old)

    def test_old_revision_cannot_spawn_a_new_pipeline(self):
        gh = Mock(repository="owner/repo")
        gh.request.return_value = {"sha": "new"}
        with patch("scheduler.Path.read_text", return_value=json.dumps({"ready": 4, "sha": "old"})):
            self.assertFalse(scheduler.dispatch_next(gh, self.settings, 0, "", ""))
        self.assertEqual(gh.request.call_count, 1)

    def test_finalizer_state_excludes_completed_bundles_and_defers_a_missing_runner(self):
        a, b, c = [spec(i, tag="group") for i in range(3)]
        assets = [{"name": a["id"] + ".json", "state": "uploaded", "size": 10}]
        assets += [{"name": package + "-2.15.0+" + a["local"] + "-py3-none-any.whl",
                    "state": "uploaded", "size": 10} for package in ("torch", "torchvision", "torchaudio")]
        gh = Mock(repository="owner/repo")
        gh.release.return_value = {"id": 1}
        gh.assets.return_value = assets
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as directory:
            old = Path.cwd()
            try:
                os.chdir(directory)
                Path("plan.json").write_text(json.dumps({"include": [a, b]}))
                Path("catalog.json").write_text(json.dumps({"include": [a, b, c]}))
                Path("metrics").mkdir()
                report = scheduler.record_result(a, "success", "companions", 0, 10, 0)
                Path("metrics/result.json").write_text(json.dumps(report))
                with patch.object(scheduler, "load_state", return_value=self.state), patch.dict(os.environ, {"GITHUB_SHA": "current"}):
                    scheduler.finish(gh, Path("metrics"), self.settings)
                continuation = json.loads(Path("continuation.json").read_text())
                self.assertEqual(continuation["pending"], 2)
                self.assertEqual(continuation["ready"], 1)
                state = json.loads(Path("scheduler-state.json").read_text())
                self.assertEqual(state["bundles"][b["id"]]["status"], "failure")
                self.assertEqual(state["bundles"][a["id"]]["status"], "success")
            finally:
                os.chdir(old)

    def test_artifacts_from_pull_requests_and_forks_are_not_trusted(self):
        artifact = {"expired": False, "workflow_run": {"id": 1}}
        gh = Mock(repository="owner/repo")
        run = {"head_repository": {"full_name": "owner/repo"}, "head_branch": "main",
               "event": "pull_request", "path": ".github/workflows/build.yml"}
        gh.request.side_effect = [{"artifacts": [artifact]}, run]
        self.assertIsNone(scheduler.find_artifact(gh, "core-test"))
        run = dict(run, event="push", head_repository={"full_name": "fork/repo"})
        gh.request.side_effect = [{"artifacts": [artifact]}, run]
        self.assertIsNone(scheduler.find_artifact(gh, "core-test"))

    def test_deferred_job_still_reports_timeout_to_scheduler(self):
        result = scheduler.record_result(spec(), "success", "torch", 124, 18000, 1024)
        self.assertEqual(result["status"], "timeout")

    def test_actions_archives_use_json_accept_not_release_asset_octet_stream(self):
        gh = Mock()
        gh.download_asset.side_effect = lambda asset, target, **kwargs: target.write_bytes(b"zip")
        self.assertEqual(scheduler.artifact_bytes(gh, {"archive_download_url": "https://api.github.com/archive"}), b"zip")
        self.assertEqual(gh.download_asset.call_args.kwargs["accept"], "application/vnd.github+json")

    def test_core_checkpoint_requires_exact_identity_hash_and_successful_smoke(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as directory:
            root = Path(directory)
            a = spec()
            wheel = root / ("torch-2.15.0+" + a["local"] + "-cp311-cp311-linux_x86_64.whl")
            wheel.write_bytes(b"wheel-content")
            checkpoint = {"fingerprint": a["fingerprint"], "sources": {"pytorch": "sha"}, "source_patches": [],
                          "verification": {"cpu_ops": True}, "wheel": build.wheel_record(wheel)}
            (root / "core.json").write_text(json.dumps(checkpoint))
            self.assertEqual(build.load_core(a, root)[0], wheel)
            with self.assertRaisesRegex(ValueError, "different build"):
                build.load_core(spec(fingerprint="new"), root)
            wheel.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "hash"):
                build.load_core(a, root)

    def test_core_roundtrip_uses_draft_assets_and_never_commits_a_full_bundle(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            a = spec(tag="torch-v2.15.0-modern80-r1")
            wheel = source / ("torch-2.15.0+" + a["local"] + "-cp311-cp311-linux_x86_64.whl")
            wheel.write_bytes(b"verified torch")
            checkpoint = {"fingerprint": a["fingerprint"], "sources": {"pytorch": "commit"},
                          "source_patches": [], "verification": {"imports": True, "cpu_ops": True},
                          "wheel": build.wheel_record(wheel)}
            (source / "core.json").write_text(json.dumps(checkpoint))
            gh = Mock(repository="owner/repo")
            gh.release.return_value = {"id": 1, "draft": True}
            gh.assets.return_value = []
            stored = {}
            gh.upload.side_effect = lambda release, path: stored.update({path.name: path.read_bytes()})
            original_files = set(source.iterdir())
            if os.name != "nt":
                source.chmod(0o555)  # Docker outputs may be readable but not host-writable.
            try:
                publish.publish_core(gh, a, source)
            finally:
                if os.name != "nt":
                    source.chmod(0o755)
            self.assertEqual(set(source.iterdir()), original_files)
            self.assertEqual(list(stored), [wheel.name, core_marker(a)])  # marker last
            assets = [{"name": name, "state": "uploaded", "size": len(data)} for name, data in stored.items()]
            self.assertTrue(core_complete(a, assets))
            self.assertFalse(publish.bundle_complete(a, assets))
            gh.assets.return_value = assets
            gh.download_asset.side_effect = lambda asset, path: path.write_bytes(stored[asset["name"]])
            publish.fetch_core(gh, a, root / "restored")
            self.assertEqual(build.load_core(a, root / "restored")[1], checkpoint)
            gh.release.return_value = {"id": 1, "draft": False}
            with self.assertRaisesRegex(ValueError, "published"):
                publish.publish_core(gh, a, source)

    def test_publication_does_not_upload_a_hash_matching_core_wheel_twice(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as directory:
            path = Path(directory) / "torch.whl"
            path.write_bytes(b"verified")
            record = build.wheel_record(path)
            existing = {path.name: {"id": 1, "state": "uploaded", "size": record["size"], "digest": "sha256:" + record["sha256"]}}
            gh = Mock(repository="owner/repo")
            publish.store(gh, {"id": 1}, path, existing)
            gh.upload.assert_not_called()
            gh.request.assert_not_called()

    def test_signed_asset_redirect_does_not_receive_the_repository_token(self):
        gh = GitHub("owner/repo")
        gh.token = "test-token"
        redirect = urllib.error.HTTPError("https://api.github.com/asset", 302, "Found",
                                          {"Location": "https://storage.example/signed"}, None)
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as directory, \
             patch("github_api.urllib.request.build_opener") as opener, \
             patch("github_api.urllib.request.urlopen", return_value=io.BytesIO(b"asset")) as anonymous:
            opener.return_value.open.side_effect = redirect
            target = Path(directory) / "asset"
            gh.download_asset({"url": "https://api.github.com/asset"}, target)
            anonymous.assert_called_once_with("https://storage.example/signed", timeout=120)
            self.assertEqual(target.read_bytes(), b"asset")

    def test_partial_asset_download_retries_from_the_beginning(self):
        gh = GitHub("owner/repo")
        error = urllib.error.HTTPError("https://api.github.com/asset", 503, "Unavailable", {}, None)
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as directory, \
             patch("github_api.urllib.request.build_opener") as opener, patch("github_api.time.sleep"):
            opener.return_value.open.side_effect = [error, io.BytesIO(b"complete")]
            target = Path(directory) / "asset"
            target.write_bytes(b"old-partial-content")
            gh.download_asset({"url": "https://api.github.com/asset"}, target)
            self.assertEqual(target.read_bytes(), b"complete")

    def test_core_and_companions_are_independent_and_do_not_recompile_torch(self):
        a = spec()
        checkouts = []
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as directory:
            root = Path(directory)
            old = Path.cwd()
            def checkout(repository, version, source):
                checkouts.append(repository)
                source.mkdir(exist_ok=True)
                return "upstream-" + repository
            def run(*args, **kwargs):
                args = [str(v) for v in args]
                if "bdist_wheel" in args:
                    package = {"pytorch": "torch", "vision": "torchvision", "audio": "torchaudio"}[Path(kwargs["cwd"]).name]
                    version = a[{"torch": "torch", "torchvision": "vision", "torchaudio": "audio"}[package]]
                    (Path(args[-1]) / (package + "-" + version + "+" + a["local"] + "-py3-none-any.whl")).write_bytes(package.encode())
                elif "--report" in args:
                    Path(args[args.index("--report") + 1]).write_text(json.dumps({"imports": True, "cpu_ops": True}))
            def repair(wheel, out, cuda):
                shutil.copy2(wheel, out / wheel.name)
            try:
                os.chdir(root)
                Path("spec.json").write_text(json.dumps(a))
                with patch.object(build, "checkout", side_effect=checkout), patch.object(build, "run", side_effect=run), \
                     patch.object(build, "pip"), patch.object(build, "repair", side_effect=repair), \
                     patch.object(build, "create_smoke_environment", return_value=Path(sys.executable)):
                    with patch.object(sys, "argv", ["build", "--spec", "spec.json", "--stage", "torch"]):
                        build.main()
                    self.assertEqual(checkouts, ["pytorch"])
                    self.assertTrue(Path("dist/core.json").exists())
                    self.assertFalse(Path("dist/" + a["id"] + ".json").exists())
                    Path("dist").rename("core")
                    with patch.object(sys, "argv", ["build", "--spec", "spec.json", "--stage", "companions"]):
                        build.main()
                    self.assertEqual(checkouts, ["pytorch", "vision", "audio"])
                    manifest = json.loads(Path("dist/" + a["id"] + ".json").read_text())
                    self.assertEqual(len(manifest["wheels"]), 3)
                    self.assertEqual(manifest["sources"]["pytorch"], "upstream-pytorch")
            finally:
                os.chdir(old)

    @unittest.skipUnless(shutil.which("ccache") and shutil.which("g++"), "native compiler/cache probe")
    def test_native_shared_cache_reuses_common_code_but_invalidates_changed_python_headers(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as directory:
            root = Path(directory)
            env = dict(os.environ, CCACHE_DIR=str(root / "cache"), CCACHE_COMPILERCHECK="content")
            (root / "common.cpp").write_text("int common() { return 7; }\n")
            (root / "dependent.cpp").write_text('#include "Python.h"\nint main() { return ABI_MARK == 2 ? 0 : 1; }\n')
            for abi in (1, 2):
                include = root / ("python-abi-" + str(abi))
                include.mkdir()
                (include / "Python.h").write_text("#define ABI_MARK " + str(abi) + "\n")
                for name in ("common", "dependent"):
                    subprocess.run(["ccache", "g++", "-I" + str(include), "-c", name + ".cpp", "-o", name + ".o"], cwd=root, env=env, check=True)
                    (root / (name + ".o")).unlink()
            stats = dict(line.split() for line in subprocess.check_output(["ccache", "--print-stats"], env=env, text=True).splitlines())
            hits = sum(int(stats.get(k, 0)) for k in ("direct_cache_hit", "preprocessed_cache_hit"))
            self.assertEqual(hits, 1, stats)
            self.assertEqual(int(stats["cache_miss"]), 3)
            subprocess.run(["ccache", "g++", "-I" + str(root / "python-abi-2"), "dependent.cpp", "-o", "probe"], cwd=root, env=env, check=True)
            subprocess.run([str(root / "probe")], check=True)


if __name__ == "__main__":
    unittest.main()
