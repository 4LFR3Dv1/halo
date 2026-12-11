"""Collect public, commit-pinned GitHub evidence and license snapshots."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha1, sha256
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen

from moderator.corpus import canonical, write_new

EXCLUDED = {"pallets/flask", "pypa/packaging", "openai/codex"}
LICENSES = {"Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "MIT"}


def cached(path, fetch):
    if not path.is_file():
        write_new(path, fetch())
    return path.read_bytes()


def get(url):
    request = Request(url, headers={"User-Agent": "SNE-Moderator-E01", "Accept": "application/vnd.github+json"})
    with urlopen(request, timeout=30) as response:
        raw = response.read(4_000_001)
        if len(raw) > 4_000_000:
            raise ValueError(f"GitHub response too large: {url}")
        return raw


def sha(raw):
    return sha256(raw).hexdigest()


def git_blob(raw):
    return sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()


def collect_repository(root, repo, paths, pinned_commit=None):
    if repo.lower() in EXCLUDED or not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise ValueError(f"Repository excluded: {repo}")
    folder = root / repo
    endpoint = f"https://api.github.com/repos/{repo}"
    if pinned_commit and not re.fullmatch(r"[0-9a-f]{40}", pinned_commit):
        raise ValueError(f"Invalid commit pin: {repo}")
    head_url = endpoint + "/commits/" + (pinned_commit or "HEAD")
    head = json.loads(cached(folder / "_head.json", lambda: get(head_url)))
    commit = head["sha"]
    if pinned_commit and commit != pinned_commit:
        raise ValueError(f"Cached commit differs from pin: {repo}")
    license_url = endpoint + f"/license?ref={commit}"
    license_file = json.loads(cached(folder / "_license.json", lambda: get(license_url)))
    license_text = base64.b64decode(license_file["content"])
    spdx = license_file["license"]["spdx_id"]
    if spdx not in LICENSES or git_blob(license_text) != license_file["sha"]:
        raise ValueError(f"Unverified license {spdx}: {repo}")
    observed = datetime.fromtimestamp((folder / "_head.json").stat().st_mtime, timezone.utc).isoformat()
    result = {}
    for name in paths:
        if not re.fullmatch(r"[\w./-]+", name) or ".." in Path(name).parts or name.startswith("/"):
            raise ValueError(f"Invalid source path: {name}")
        raw_url = f"https://raw.githubusercontent.com/{repo}/{commit}/{name}"
        try:
            raw = cached(folder / "files" / name, lambda: get(raw_url))
        except OSError as exc:
            print(f"{repo}/{name}: {exc}", flush=True)
            continue
        result[name] = dict(
            repository=repo, commit=commit, path=name, observed_at=observed,
            url=f"https://github.com/{repo}/blob/{commit}/{name}", raw_url=raw_url,
            head_api=head_url, file_sha256=sha(raw), blob_sha=git_blob(raw),
            license=dict(spdx=spdx, api=license_url, sha256=sha(license_text),
                         url=f"https://github.com/{repo}/blob/{commit}/{license_file['path']}",
                         text=license_text.decode("utf-8-sig")))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path)
    parser.add_argument("--pins", type=Path, help="JSON map of repositories to full commit SHAs.")
    parser.add_argument("--root", type=Path, default=Path("runs/e01/sources"))
    args = parser.parse_args()
    paths = json.loads(args.paths.read_bytes())
    pins = json.loads(args.pins.read_bytes()) if args.pins else {}
    if pins and set(paths) != set(pins):
        parser.error("The pin map must cover the entire source path map.")
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = {repo: pool.submit(collect_repository, args.root, repo, files, pins.get(repo))
                for repo, files in paths.items()}
        records = {}
        for repo, job in jobs.items():
            try:
                records[repo] = job.result()
                print(repo, len(records[repo]), flush=True)
            except (OSError, ValueError) as exc:
                print(repo, str(exc), flush=True)
    raw = canonical(records) + b"\n"
    inventory = args.root / "inventory.json"
    if not inventory.exists():
        write_new(inventory, raw)
    elif inventory.read_bytes() != raw:
        raise SystemExit("The existing inventory differs from this collection.")
    if any(set(records.get(repo, {})) != set(files) for repo, files in paths.items()):
        raise SystemExit("Some source files could not be collected.")


if __name__ == "__main__":
    main()
