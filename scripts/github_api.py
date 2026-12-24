"""Small GitHub API client; the build process never receives the write token."""
import json
from email.utils import parsedate_to_datetime
import hashlib
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import http.client
import shutil


def read_retry_delay(error, attempt):
    retry_after = error.headers.get("Retry-After")
    if retry_after:
        if retry_after.isdecimal():
            return int(retry_after)
        try:
            return max(0, parsedate_to_datetime(retry_after).timestamp() - time.time())
        except (ValueError, TypeError, OverflowError):
            pass
    reset = error.headers.get("X-RateLimit-Reset", "")
    if error.headers.get("X-RateLimit-Remaining") == "0" and reset.isdecimal():
        return max(1, int(reset) - time.time())
    return 60 * 2 ** attempt if error.code in (403, 429) else 2 ** (attempt + 1)


def core_marker(spec):
    return spec["id"] + "." + spec["fingerprint"] + ".core"


def core_complete(spec, assets):
    names = {a["name"] for a in assets if a.get("state") == "uploaded" and a.get("size", 0) > 0}
    return core_marker(spec) in names and any(n.startswith("torch-" + spec["torch"] + "+" + spec["local"] + "-") and n.endswith(".whl") for n in names)


class AnonymousRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def bundle_complete(spec, assets):
    # A failed final POST can leave an empty/open marker. Its filename alone
    # is not a commit. Also refuse completion if a wheel was removed or its
    # upload never finished. Never let a partial bundle become a public release.
    names = {a["name"] for a in assets if a.get("state") == "uploaded" and a.get("size", 0) > 0}
    if spec["id"] + ".json" not in names:
        return False
    local = "+" + spec["local"] + "-"
    return all(any(n.startswith(package + "-") and local in n and n.endswith(".whl") for n in names)
               for package in ("torch", "torchvision", "torchaudio"))


class GitHub:
    def __init__(self, repository=None):
        self.repository = repository or os.environ.get("GITHUB_REPOSITORY")
        self.token = os.environ.get("GH_TOKEN", "")

    def request(self, path, method="GET", data=None, content_type="application/json"):
        url = path if path.startswith("https://") else "https://api.github.com" + path
        headers = {"Accept": "application/vnd.github+json", "User-Agent": "torch-legacy-gpu"}
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        if data is not None:
            headers["Content-Type"] = content_type
            if not isinstance(data, bytes):
                data = json.dumps(data).encode()
        for attempt in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, data, headers, method=method), timeout=120) as response:
                    body = response.read()
                    return json.loads(body) if body else None
            except urllib.error.HTTPError as error:
                rate_limited_read = method == "GET" and error.code == 403 and (
                    error.headers.get("Retry-After") or error.headers.get("X-RateLimit-Remaining") == "0")
                if attempt == 3 or (not rate_limited_read and error.code not in (429, 500, 502, 503, 504)):
                    raise
                delay = read_retry_delay(error, attempt) if method == "GET" else 2 ** (attempt + 1)
                if delay > 180:
                    raise
                time.sleep(delay)

    def release(self, tag):
        try:
            return self.request(f"/repos/{self.repository}/releases/tags/{tag}")
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            # Draft releases are not always returned by the tags endpoint.
            return next((release for release in self.releases() if release["tag_name"] == tag), None)

    def releases(self):
        for page in range(1, 11):
            batch = self.request(f"/repos/{self.repository}/releases?per_page=100&page={page}")
            yield from batch
            if len(batch) < 100:
                return
        raise RuntimeError("Release pagination limit reached")

    def assets(self, release):
        result = []
        for page in range(1, 11):
            batch = self.request(f"/repos/{self.repository}/releases/{release['id']}/assets?per_page=100&page={page}")
            result.extend(batch)
            if len(batch) < 100:
                return result
        raise RuntimeError("Asset pagination limit reached")

    def download_asset(self, asset, destination, accept="application/octet-stream"):
        for attempt in range(4):
            try:
                request = urllib.request.Request(asset["url"], headers={"Authorization": "Bearer " + self.token,
                                                                         "Accept": accept})
                try:
                    response = urllib.request.build_opener(AnonymousRedirect).open(request, timeout=120)
                except urllib.error.HTTPError as error:
                    if error.code != 302:
                        raise
                    # Never forward the repository token to signed blob storage.
                    response = urllib.request.urlopen(error.headers["Location"], timeout=120)
                with response, destination.open("wb") as output:
                    shutil.copyfileobj(response, output, 1024 * 1024)
                return
            except (OSError, http.client.HTTPException) as error:
                if isinstance(error, urllib.error.HTTPError) and error.code not in (429, 500, 502, 503, 504):
                    raise
                if attempt == 3:
                    raise
                time.sleep(2 ** (attempt + 1))

    def upload(self, release, path):
        if path.stat().st_size >= 2 * 1024 ** 3:
            raise RuntimeError(f"GitHub's 2 GiB asset limit exceeded: {path.name}")
        name = urllib.parse.quote(path.name)
        url = release["upload_url"].split("{")[0] + "?name=" + name
        parsed = urllib.parse.urlsplit(url)
        for attempt in range(4):
            if attempt:
                # An interrupted POST can leave either an empty starter or a
                # completed upload whose response was lost. Reconcile only our
                # exact filename; never touch another bundle's assets.
                for asset in self.assets(release):
                    if asset["name"] != path.name:
                        continue
                    if asset["state"] == "uploaded":
                        digest = hashlib.sha256()
                        with path.open("rb") as source:
                            while block := source.read(1024 * 1024):
                                digest.update(block)
                        if asset["size"] == path.stat().st_size and asset.get("digest") == "sha256:" + digest.hexdigest():
                            return asset
                        raise RuntimeError(f"Cannot verify existing upload: {path.name}")
                    if asset["state"] not in ("starter", "open"):
                        raise RuntimeError(f"Unexpected upload state for {path.name}: {asset['state']}")
                    self.request(f"/repos/{self.repository}/releases/assets/{asset['id']}", "DELETE")
            connection = http.client.HTTPSConnection(parsed.hostname, timeout=600)
            try:
                connection.putrequest("POST", parsed.path + "?" + parsed.query)
                connection.putheader("Authorization", "Bearer " + self.token)
                connection.putheader("User-Agent", "torch-legacy-gpu")
                connection.putheader("Content-Type", "application/octet-stream")
                connection.putheader("Content-Length", str(path.stat().st_size))
                connection.endheaders()
                with path.open("rb") as source:
                    while block := source.read(1024 * 1024):
                        connection.send(block)
                response = connection.getresponse()
                body = response.read()
                if response.status == 201:
                    return json.loads(body)
                message = f"Upload {path.name}: HTTP {response.status}: {body[:500]!r}"
                retry = response.status in (429, 500, 502, 503, 504) or (attempt > 0 and response.status == 422)
            except (OSError, http.client.HTTPException) as error:
                message = f"Upload {path.name}: {type(error).__name__}: {error}"
                retry = True
            finally:
                connection.close()
            if not retry or attempt == 3:
                raise RuntimeError(message)
            time.sleep(2 ** (attempt + 1))
