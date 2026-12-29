#!/usr/bin/env python3
"""Fetch & MD5-verify lightweight external Zenodo bundles (HP_ML 36.6 MB + HpGP BGC 0.19 MB).

Designed for GitHub Actions / cloud runners so large external zips are never committed to git.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EXT_DIR = REPO_ROOT / "data/raw/external"

RECORDS = [
    ("17085927", "hpml"),
    ("17238226", "hpgp_bgc"),
]


def md5_bytes(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _open_with_retry(url: str, *, timeout: int = 90, attempts: int = 4) -> bytes:
    last_err = None
    for i in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "hpgp-foundation-ci/0.1"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            wait = 3 * (i + 1)
            print(f"[WARN] Fetch failed ({exc}); retrying in {wait}s ({i + 1}/{attempts}) ...")
            time.sleep(wait)
    raise RuntimeError(f"Failed to fetch {url} after {attempts} attempts: {last_err}")


def fetch_record(rec_id: str, subdir: str) -> None:
    target_dir = EXT_DIR / subdir
    target_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads(_open_with_retry(f"https://zenodo.org/api/records/{rec_id}"))
    for f in meta.get("files", []):
        fname = Path(f["key"]).name
        expected_md5 = f.get("checksum", "").replace("md5:", "")
        dest = target_dir / fname
        if not dest.exists():
            print(f"[FETCH] Zenodo {rec_id}: {fname} ({f['size'] / 1e6:.2f} MB)")
            data = _open_with_retry(f["links"]["self"], timeout=180, attempts=4)
            dest.write_bytes(data)
        actual_md5 = md5_bytes(dest)
        if expected_md5 and actual_md5 != expected_md5:
            raise RuntimeError(f"MD5 mismatch for {dest}: expected={expected_md5} actual={actual_md5}")
        print(f"[OK] {fname} verified (md5={actual_md5})")
        if fname.endswith(".zip"):
            extract_dir = target_dir / "extracted"
            if not extract_dir.exists():
                with zipfile.ZipFile(dest) as zf:
                    zf.extractall(extract_dir)
                print(f"[OK] Extracted -> {extract_dir}")


def main() -> None:
    for rec_id, subdir in RECORDS:
        fetch_record(rec_id, subdir)


if __name__ == "__main__":
    main()
