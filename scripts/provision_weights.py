#!/usr/bin/env python3
"""
CricLens model-weight provisioning (stdlib only; works before torch/ultralytics are installed).

    python scripts/provision_weights.py --check            # report status, exit 1 if a required weight is missing/invalid
    python scripts/provision_weights.py                    # download any missing weights that have a URL
    python scripts/provision_weights.py --import NAME=PATH # copy a weight obtained out-of-band (e.g. from a teammate)

Rules:
  * Never fabricates or substitutes weights. Entries without a URL need manual provisioning.
  * If a sha256 is pinned in ai/weights_manifest.json, a mismatch is a hard failure (file is removed on download).
  * If no sha256 is pinned, the computed hash is printed so the team can pin it (status UNPINNED).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import ssl
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "ai" / "weights_manifest.json"


def _ssl_context() -> ssl.SSLContext:
    """Verified TLS context. python.org builds ship without a CA store, so prefer certifi when present."""
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def status(entry: dict) -> tuple[str, str | None]:
    dest = ROOT / entry["dest"]
    if not dest.exists():
        return "MISSING", None
    if dest.stat().st_size == 0:
        return "INVALID", None
    digest = sha256_of(dest)
    pinned = entry.get("sha256")
    if pinned is None:
        return "UNPINNED", digest
    return ("OK" if digest == pinned else "HASH_MISMATCH"), digest


def download(entry: dict) -> bool:
    dest = ROOT / entry["dest"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False, suffix=".part") as tmp:
        tmp_path = Path(tmp.name)
    try:
        print(f"  downloading {entry['url']}")
        with urllib.request.urlopen(entry["url"], context=_ssl_context(), timeout=60) as resp, tmp_path.open("wb") as out:  # noqa: S310
            shutil.copyfileobj(resp, out)
        size = tmp_path.stat().st_size
        if entry.get("size_bytes") and size != entry["size_bytes"]:
            print(f"  ERROR size {size} != expected {entry['size_bytes']}")
            return False
        digest = sha256_of(tmp_path)
        if entry.get("sha256") and digest != entry["sha256"]:
            print(f"  ERROR sha256 mismatch: {digest} != {entry['sha256']}")
            return False
        tmp_path.replace(dest)
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"  ERROR download failed: {exc!r}")
        return False
    finally:
        tmp_path.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only report status")
    ap.add_argument("--import", dest="imports", action="append", default=[], metavar="NAME=PATH")
    args = ap.parse_args()

    entries = {e["name"]: e for e in json.loads(MANIFEST.read_text())["weights"]}

    for spec in args.imports:
        name, _, src = spec.partition("=")
        if name not in entries or not src or not Path(src).is_file():
            print(f"ERROR bad --import '{spec}' (known: {sorted(entries)})")
            return 2
        dest = ROOT / entries[name]["dest"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        print(f"imported {name} -> {dest.relative_to(ROOT)} sha256={sha256_of(dest)}")

    failed = False
    for e in entries.values():
        st, digest = status(e)
        if st == "MISSING" and not args.check and e.get("url"):
            print(f"[{e['name']}] missing - provisioning")
            if download(e):
                st, digest = status(e)
        print(f"[{e['name']}] {st}  {e['dest']}" + (f"  sha256={digest}" if digest else ""))
        if st == "MISSING" and not e.get("url"):
            print(f"  MANUAL ACTION REQUIRED: {e.get('manual_instructions')}")
        if st in ("MISSING", "INVALID", "HASH_MISMATCH") and e.get("required"):
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
