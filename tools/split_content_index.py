#!/usr/bin/env python3
"""Split Quartz ``contentIndex.json`` into versioned per-directory shards.

Quartz's ContentIndex emitter writes a single ``public/static/contentIndex.json``.
On large vaults this file is many megabytes and is downloaded in full on every
page load via the inline ``fetchData = fetch("static/contentIndex.json")``.

This tool leaves that full file in place (compatibility / fallback) and adds:

    public/static/ci/manifest.json
    public/static/ci/<version>/<n>.json

``manifest.json`` is tiny and lists every shard. Shards live under a directory
named after the content-version hash, so their URL changes only when their
content changes -- allowing long ``immutable`` cache headers. The frontend
loader reads the manifest first, reuses a sessionStorage copy when the version
matches, otherwise fetches shards concurrently and merges them.

Usage::

    python3 tools/split_content_index.py public/static/contentIndex.json

Options::

    --max-shard-bytes N   Soft target for packing small top-level dirs together
                          into one shard (default: 524288 = 512 KiB raw).
    --quiet               Suppress the summary line.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict


def _canonical_bytes(obj: object) -> bytes:
    return json.dumps(
        obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")


def _version_of(data: dict) -> str:
    # Hash keys and values in a stable way. Content-addressed so an unchanged
    # vault keeps the same URL -> browsers keep the cached shards.
    return hashlib.sha256(_canonical_bytes(data)).hexdigest()[:12]


def split(data: dict, max_shard_bytes: int):
    """Return (version, shards) where shards is a list of (name, entries-dict)."""
    groups: dict[str, dict] = defaultdict(dict)
    for key, value in data.items():
        top = key.split("/", 1)[0] if "/" in key else "(root)"
        groups[top][key] = value

    # Big directories (>= max_shard_bytes) get their own shard. Small ones are
    # packed together into a shared "misc" shard so we don't emit hundreds of
    # tiny HTTP requests.
    big, small = [], []
    for name in sorted(groups):
        size = len(_canonical_bytes(groups[name]))
        (big if size >= max_shard_bytes else small).append((name, size))

    shards: list[tuple[str, dict]] = []
    for name, _ in big:
        shards.append((name, groups[name]))

    misc: dict = {}
    for name, _ in small:
        misc.update(groups[name])
    if misc:
        shards.append(("misc", misc))

    return shards


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("index", help="Path to public/static/contentIndex.json")
    ap.add_argument("--max-shard-bytes", type=int, default=512 * 1024)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    src = args.index
    if not os.path.isfile(src):
        print(f"[split-ci] ERROR: not found: {src}", file=sys.stderr)
        return 2

    public_dir = os.path.dirname(os.path.dirname(src))  # .../public
    ci_dir = os.path.join(public_dir, "static", "ci")
    with open(src, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        print("[split-ci] ERROR: contentIndex.json is not an object", file=sys.stderr)
        return 2

    version = _version_of(data)
    shards = split(data, args.max_shard_bytes)
    out_dir = os.path.join(ci_dir, version)
    os.makedirs(out_dir, exist_ok=True)

    manifest_shards = []
    for idx, (name, entries) in enumerate(shards):
        fname = f"{idx}.json"
        fpath = os.path.join(out_dir, fname)
        with open(fpath, "w", encoding="utf-8") as fh:
            json.dump(entries, fh, ensure_ascii=False, separators=(",", ":"))
        manifest_shards.append(
            {"name": name, "file": f"{version}/{fname}", "count": len(entries)}
        )

    manifest = {
        "version": version,
        "count": len(data),
        "shards": manifest_shards,
    }
    mpath = os.path.join(ci_dir, "manifest.json")
    with open(mpath, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, separators=(",", ":"))

    if not args.quiet:
        print(
            f"[split-ci] version={version} entries={len(data)} "
            f"shards={len(manifest_shards)} -> {ci_dir}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
