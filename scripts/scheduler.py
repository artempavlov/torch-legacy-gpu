"""Bounded, observable backlog draining; operational state never changes wheel identity."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import time
import tempfile
import zipfile

from github_api import GitHub, bundle_complete, core_complete


def policy():
    settings = json.loads(Path("optimization.json").read_text())
    if (not 1 <= settings["max_parallel"] <= 6 or not 1 <= settings["cache_budget_gib"] <= 8
            or not 0 <= settings["max_chain"] <= 24 or not 0 <= settings["timeout_retries"] <= 3
            or not 1 <= settings["failure_cooldown_hours"] <= 24):
        raise ValueError("Optimization settings exceed the validated hosted-runner budget")
    return settings


def cache_prefix(spec):
    # Python is deliberately absent. ccache still hashes the actual compiler,
    # flags and header contents: changed Python headers MUST cause cache misses.
    identity = {k: spec.get(k) for k in ("name", "torch", "platform", "cuda", "image", "architectures", "build_jobs")}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    return "ccache-v2-" + digest + "-"


def eligible(spec, state, now):
    entry = state.get("bundles", {}).get(spec["id"], {})
    return (entry.get("fingerprint") != spec["fingerprint"]
            or entry.get("sha") != os.environ.get("GITHUB_SHA", entry.get("sha"))
            or entry.get("retry_at", 0) <= now)


def select_batch(rows, state, settings, now):
    available = [r for r in rows if eligible(r, state, now)]
    if not available:
        return [], 0
    # Keep related ABIs together; a later ABI can seed from the previous ABI's
    # compiler cache instead of restoring unrelated toolchains or architectures.
    family = cache_prefix(available[0])
    ordered = ([r for r in available if cache_prefix(r) == family]
               + [r for r in available if cache_prefix(r) != family])
    selected, reserved = [], 0
    for row in ordered:
        samples = [v["cache_bytes"] for v in state.get("bundles", {}).values()
                   if v.get("cache_prefix") == cache_prefix(row) and v.get("cache_bytes", 0) > 0]
        estimate = max(samples) if samples else 2 * 1024 ** 3
        if reserved + estimate <= settings["cache_budget_gib"] * 1024 ** 3 or not selected:
            selected.append(row)
            reserved += estimate
        if len(selected) >= settings["max_parallel"]:
            break
    return selected, len(selected)


def artifact_bytes(gh, artifact):
    # Reuse the same bounded, credential-stripping downloader as core wheels.
    Path(".tmp").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=".tmp") as directory:
        target = Path(directory) / "artifact.zip"
        gh.download_asset({"url": artifact["archive_download_url"]}, target, accept="application/vnd.github+json")
        return target.read_bytes()


def find_artifact(gh, name):
    from urllib.parse import quote
    artifacts = gh.request(f"/repos/{gh.repository}/actions/artifacts?name={quote(name)}&per_page=20")["artifacts"]
    for artifact in artifacts:
        if artifact["expired"]:
            continue
        run = gh.request(f"/repos/{gh.repository}/actions/runs/{artifact['workflow_run']['id']}")
        if (run["head_repository"]["full_name"] == gh.repository and run["head_branch"] == "main"
                and run["event"] in ("push", "schedule", "workflow_dispatch")
                and run["path"] == ".github/workflows/build.yml"):
            return artifact
    return None


def load_state(gh):
    artifact = find_artifact(gh, "scheduler-state")
    if not artifact:
        return {"schema": 1, "bundles": {}}
    with zipfile.ZipFile(io.BytesIO(artifact_bytes(gh, artifact))) as archive:
        state = json.loads(archive.read("scheduler-state.json"))
    if state.get("schema") != 1 or not isinstance(state.get("bundles"), dict):
        raise ValueError("Invalid scheduler state")
    return state


def enrich(spec, assets):
    result = dict(spec)
    result["_execution"] = {"cache_prefix": cache_prefix(spec),
                            "core_ready": core_complete(spec, assets)}
    return result


def record_result(spec, outcome, stage, exit_code, elapsed, cache_bytes):
    status = "success" if outcome == "success" else "timeout" if exit_code == 124 else "failure"
    return {"id": spec["id"], "fingerprint": spec["fingerprint"], "stage": stage,
            "status": status, "seconds": elapsed, "cache_bytes": cache_bytes,
            "cache_prefix": cache_prefix(spec), "sha": os.environ.get("GITHUB_SHA", ""),
            "run_id": os.environ.get("GITHUB_RUN_ID", "")}


def update_state(state, reports, settings, now, sha):
    for report in reports:
        old = state["bundles"].get(report["id"], {})
        if old.get("fingerprint") != report["fingerprint"] or old.get("sha") != sha:
            old = {}
        entry = dict(old, fingerprint=report["fingerprint"], sha=sha,
                     cache_prefix=report["cache_prefix"], status=report["status"],
                     seconds=report["seconds"], updated_at=now, run_id=report.get("run_id", ""))
        entry[report["stage"] + "_seconds"] = report["seconds"]
        entry["cache_bytes"] = max(old.get("cache_bytes", 0), report.get("cache_bytes", 0))
        if report["status"] == "success":
            entry.update(failures=0, timeouts=0, retry_at=0)
        elif report["status"] == "timeout":
            entry["timeouts"] = old.get("timeouts", 0) + 1
            entry["retry_at"] = now + settings["failure_cooldown_hours"] * 3600 if entry["timeouts"] > settings["timeout_retries"] else 0
        else:
            entry["failures"] = old.get("failures", 0) + 1
            entry["retry_at"] = now + min(24, settings["failure_cooldown_hours"] * 2 ** min(entry["failures"] - 1, 2)) * 3600
        state["bundles"][report["id"]] = entry
    return state


def finish(gh, directory, settings):
    plan = json.loads(Path("plan.json").read_text())
    state = load_state(gh)
    reports = [json.loads(p.read_text()) for p in sorted(directory.glob("*.json"))]
    # Core success followed by companion failure must leave a failure, not be
    # accidentally reset by filesystem ordering of the two reports.
    reports.sort(key=lambda r: r["stage"] == "companions")
    sha = os.environ["GITHUB_SHA"]
    update_state(state, reports, settings, time.time(), sha)
    rows = json.loads(Path("catalog.json").read_text())["include"]
    releases = {}
    pending = []
    for row in rows:
        if row["tag"] not in releases:
            release = gh.release(row["tag"])
            releases[row["tag"]] = gh.assets(release) if release else []
        if not bundle_complete(row, releases[row["tag"]]):
            pending.append(row)
    # A disappeared runner may produce no report. Cool down that exact bundle
    # rather than allowing it to monopolize every immediate continuation.
    reported = {r["id"] for r in reports}
    missing = [record_result(r, "failure", "torch", 1, 0, 0) for r in plan["include"]
               if r["id"] not in reported and any(p["id"] == r["id"] for p in pending)]
    update_state(state, missing, settings, time.time(), sha)
    ready = [r for r in pending if eligible(r, state, time.time())]
    Path("scheduler-state.json").write_text(json.dumps(state, indent=2) + "\n")
    Path("continuation.json").write_text(json.dumps({"ready": len(ready), "pending": len(pending), "sha": sha}))
    summary = f"Complete {len(rows) - len(pending)}/{len(rows)}; pending {len(pending)}; eligible now {len(ready)}; cooling down {len(pending) - len(ready)}.\n"
    blocked = [r for r in pending if not eligible(r, state, time.time())]
    if blocked:
        summary += "\n| Deferred bundle | Result | Retry after (UTC) |\n|---|---|---|\n"
        for row in blocked:
            entry = state["bundles"][row["id"]]
            retry = time.strftime("%Y-%m-%d %H:%M", time.gmtime(entry["retry_at"]))
            summary += f"| {row['id']} | {entry['status']} | {retry} |\n"
    print(summary)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as output:
            output.write(summary)


def dispatch_next(gh, settings, chain, torch, only):
    continuation = json.loads(Path("continuation.json").read_text())
    if not continuation["ready"] or only or chain >= settings["max_chain"]:
        print("Continuation stopped: empty/cooling-down backlog, focused request, or chain limit")
        return False
    if gh.request(f"/repos/{gh.repository}/commits/main")["sha"] != continuation["sha"]:
        print("Newer code exists; its own pipeline takes over")
        return False
    gh.request(f"/repos/{gh.repository}/actions/workflows/build.yml/dispatches", "POST",
               {"ref": "main", "inputs": {"torch": torch, "chain": str(chain + 1)}})
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("start", "report", "finish", "dispatch"))
    parser.add_argument("--spec", default="spec.json")
    parser.add_argument("--stage", choices=("torch", "companions"))
    parser.add_argument("--outcome", default="failure")
    parser.add_argument("--chain", type=int, default=0)
    parser.add_argument("--torch", default="")
    parser.add_argument("--only", default="")
    args = parser.parse_args()
    if args.command == "start":
        Path(".tmp").mkdir(exist_ok=True)
        Path(".tmp/stage-start.json").write_text(json.dumps({"time": time.time()}))
    elif args.command == "report":
        start = json.loads(Path(".tmp/stage-start.json").read_text())["time"]
        code = json.loads(Path(".tmp/build-exit.json").read_text())["code"] if Path(".tmp/build-exit.json").exists() else 1
        size = sum(p.stat().st_size for p in Path(".tmp/ccache").rglob("*") if p.is_file())
        spec = json.loads(Path(args.spec).read_text())
        result = record_result(spec, args.outcome, args.stage, code, time.time() - start, size)
        Path("metrics").mkdir(exist_ok=True)
        Path("metrics/" + spec["id"] + "." + args.stage + ".json").write_text(json.dumps(result))
    elif args.command == "finish":
        finish(GitHub(), Path("metrics"), policy())
    else:
        dispatch_next(GitHub(), policy(), args.chain, args.torch, args.only)


if __name__ == "__main__":
    main()
