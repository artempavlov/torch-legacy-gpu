"""Draft-first publication. A bundle's manifest is its final commit marker."""
import argparse
import json
from pathlib import Path
import tempfile
import urllib.error

from github_api import GitHub, bundle_complete, core_complete, core_marker
from build import load_core, wheel_record


def store(gh, release, path, existing):
    asset = existing.get(path.name)
    if asset:
        digest = wheel_record(path)
        if (asset.get("state") == "uploaded" and asset.get("size") == digest["size"]
                and asset.get("digest") == "sha256:" + digest["sha256"]):
            return
        gh.request(f"/repos/{gh.repository}/releases/assets/{asset['id']}", "DELETE")
    gh.upload(release, path)


def publish_core(gh, spec, directory):
    wheel, checkpoint = load_core(spec, directory)
    release = ensure_release(gh, spec)
    if not release["draft"]:
        raise ValueError("Refusing to change a published release")
    existing = {a["name"]: a for a in gh.assets(release)}
    # Docker may own the output directory. Publication must only read it.
    scratch = Path(".tmp")
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="publish-core-", dir=scratch) as temporary:
        marker = Path(temporary) / core_marker(spec)
        marker.write_text(json.dumps(checkpoint, indent=2) + "\n")
        if marker.name in existing:
            gh.request(f"/repos/{gh.repository}/releases/assets/{existing.pop(marker.name)['id']}", "DELETE")
        # Like final bundles, a core checkpoint is committed last. It does not
        # satisfy bundle_complete and can never publish an incomplete group.
        store(gh, release, wheel, existing)
        store(gh, release, marker, existing)


def fetch_core(gh, spec, directory):
    release = gh.release(spec["tag"])
    assets = gh.assets(release) if release else []
    if not core_complete(spec, assets):
        raise ValueError("Verified torch checkpoint is missing")
    directory.mkdir(parents=True, exist_ok=True)
    indexed = {a["name"]: a for a in assets}
    gh.download_asset(indexed[core_marker(spec)], directory / "core.json")
    checkpoint = json.loads((directory / "core.json").read_text())
    name = checkpoint["wheel"]["name"]
    if (checkpoint["fingerprint"] != spec["fingerprint"] or Path(name).name != name
            or not name.startswith("torch-" + spec["torch"] + "+" + spec["local"] + "-") or name not in indexed):
        raise ValueError("Incompatible torch checkpoint")
    gh.download_asset(indexed[name], directory / name)
    load_core(spec, directory)


def validate_bundle(spec, directory):
    path = directory / (spec["id"] + ".json")
    manifest = json.loads(path.read_text())
    if manifest["fingerprint"] != spec["fingerprint"]:
        raise ValueError("Manifest does not match this build plan")
    wheels = manifest["wheels"]
    if len(wheels) != 3 or {w["name"].split("-")[0] for w in wheels} != {"torch", "torchvision", "torchaudio"}:
        raise ValueError("All three wheels are required")
    files = []
    for wheel in wheels:
        if Path(wheel["name"]).name != wheel["name"]:
            raise ValueError("Unsafe asset name")
        asset = directory / wheel["name"]
        if wheel_record(asset) != wheel:
            raise ValueError("Wheel hash/size mismatch: " + asset.name)
        files.append(asset)
    verification = manifest["verification"]
    if not verification["imports"] or not verification["cpu_ops"]:
        raise ValueError("Smoke checks did not pass")
    return files, path


def ensure_release(gh, spec):
    release = gh.release(spec["tag"])
    if release:
        return release
    try:
        return gh.request(f"/repos/{gh.repository}/releases", "POST", {
            "tag_name": spec["tag"], "target_commitish": "main", "draft": True,
            "name": "PyTorch " + spec["torch"] + " / " + spec["name"],
            "body": "Unofficial source builds. See README for installation, disabled features and platform limits.\n\n"
                    "Each bundle has torch, torchvision, torchaudio and a JSON manifest with source commits, SHA-256 hashes and verification results. "
                    "GPU execution is not tested on hosted runners. Incomplete groups remain drafts.\n"})
    except urllib.error.HTTPError as error:
        if error.code != 422:
            raise
        release = gh.release(spec["tag"])
        if not release:
            raise
        return release


def publish_bundle(gh, spec, directory):
    files, manifest = validate_bundle(spec, directory)
    release = ensure_release(gh, spec)
    existing = {a["name"]: a for a in gh.assets(release)}
    if bundle_complete(spec, existing.values()):
        return
    if not release["draft"]:
        raise ValueError("Refusing to change an already published release; bump revision")
    # Invalidate an old marker before repairing any missing/partial wheel. A
    # crash must not make an old manifest appear to commit freshly replaced data.
    if manifest.name in existing:
        gh.request(f"/repos/{gh.repository}/releases/assets/{existing.pop(manifest.name)['id']}", "DELETE")
    # A previous interrupted attempt may have left some wheels but no manifest.
    # Only this exact ABI/platform bundle's asset names may be replaced.
    for asset in files + [manifest]:
        store(gh, release, asset, existing)


def finalize(gh, rows):
    groups = {}
    for spec in rows:
        groups.setdefault(spec["tag"], []).append(spec)
    for tag, specs in groups.items():
        release = gh.release(tag)
        if not release or not release["draft"]:
            continue
        assets = gh.assets(release)
        missing = [s["id"] for s in specs if not bundle_complete(s, assets)]
        if not missing:
            gh.request(f"/repos/{gh.repository}/releases/{release['id']}", "PATCH", {"draft": False, "make_latest": "false"})
            print("Published", tag)
        else:
            print("Still draft:", tag, "missing", len(missing), "bundles")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec")
    parser.add_argument("--directory", default="dist")
    parser.add_argument("--finalize", help="Full catalog JSON, not the pending matrix")
    parser.add_argument("--core", action="store_true", help="Commit only the verified torch checkpoint to a draft")
    parser.add_argument("--fetch-core", action="store_true")
    args = parser.parse_args()
    gh = GitHub()
    if args.finalize:
        finalize(gh, json.loads(Path(args.finalize).read_text())["include"])
    elif args.core:
        publish_core(gh, json.loads(Path(args.spec).read_text()), Path(args.directory))
    elif args.fetch_core:
        fetch_core(gh, json.loads(Path(args.spec).read_text()), Path(args.directory))
    else:
        publish_bundle(gh, json.loads(Path(args.spec).read_text()), Path(args.directory))


if __name__ == "__main__":
    main()
