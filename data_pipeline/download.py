"""Download IoT-SFC v8 from its official public source (Mendeley Data, CC BY 4.0).

    python -m data_pipeline.download            # list files, download, verify, extract
    python -m data_pipeline.download --check    # only report what is present locally

No credentials are needed. If the host is unreachable (offline, firewalled, or
blocked by a proxy policy) the script exits with status 2 and prints the manual
procedure; it never substitutes another dataset.

NOTE: the Mendeley public-API response layout used below follows its documented
shape but could not be exercised end-to-end in the original development
environment (host blocked). Treat the first real run as the verification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from .constants import DATASET, RAW_DIR

MANUAL = f"""
MANUAL DOWNLOAD PROCEDURE
 1. Open {DATASET['url']} in a browser (no account required).
 2. Click "Download All" (1.63 GB), or download individually: iot_dataset_v7.zip (741 MB),
    data_dictionary_v7.csv, all_attacks_logs.json, attack_windows_merged.json.
    zeek_backups.zip (953 MB) is not needed.
 3. Unzip so that the CSV sits under:   {RAW_DIR}/
    e.g. {RAW_DIR}/iot_dataset_v7.csv
 4. Run:  python -m data_pipeline.inspect_schema {RAW_DIR}/iot_dataset_v7.csv
 5. Run:  python -m data_pipeline.preprocess --raw {RAW_DIR}/iot_dataset_v7.csv
Licence: {DATASET['license']}. Cite DOI {DATASET['doi']}.
"""


AUX_CSV = ("data_dictionary",)          # documentation CSVs that are NOT traffic data


def local_csvs(raw_dir: Path = RAW_DIR):
    """Traffic CSVs only (the data dictionary is a CSV too but must never be preprocessed as data)."""
    return sorted(p for p in raw_dir.glob("**/*.csv") if not any(a in p.name.lower() for a in AUX_CSV))


def _get_json(url: str, timeout: int = 60):
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.mendeley-public-dataset.1+json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def list_remote_files():
    items = _get_json(DATASET["api_files"])
    files = []
    for it in items:
        cd = it.get("content_details", {}) or {}
        files.append({"name": it.get("filename"), "size": cd.get("size") or it.get("size"),
                      "url": cd.get("download_url"), "sha256": cd.get("sha256_hash")})
    return files


def sha256_of(path: Path, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, expected_size: int | None = None) -> None:
    """Resumable streamed download."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    have = dest.stat().st_size if dest.exists() else 0
    if expected_size and have == expected_size:
        print(f"  already complete: {dest.name}")
        return
    headers = {"Range": f"bytes={have}-"} if have else {}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "ab" if have and r_ok(r) else "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)


def r_ok(resp) -> bool:
    return getattr(resp, "status", 200) == 206


def safe_extract(zip_path: Path, out_dir: Path) -> None:
    out_dir = out_dir.resolve()
    with zipfile.ZipFile(zip_path) as z:
        for m in z.infolist():
            target = (out_dir / m.filename).resolve()
            if out_dir not in target.parents and target != out_dir:
                raise RuntimeError(f"unsafe path in archive: {m.filename}")
        z.extractall(out_dir)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only report local files")
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    ap.add_argument("--all", action="store_true", help="also download zeek_backups.zip (953 MB, not used by the pipeline)")
    a = ap.parse_args(argv)

    present = local_csvs(a.raw_dir)
    if a.check or present:
        print(f"Local CSV files in {a.raw_dir}: {[p.name for p in present] or 'none'}")
        if a.check or present:
            return 0 if present else 1

    try:
        files = list_remote_files()
    except (urllib.error.URLError, OSError, ValueError) as e:
        print(f"ERROR: cannot reach the official source ({e}).", file=sys.stderr)
        print(MANUAL, file=sys.stderr)
        return 2

    print(f"Remote files: {[(f['name'], f['size']) for f in files]}")
    for f in files:
        if f.get("name") and Path(f["name"]).name == "zeek_backups.zip" and not a.all:
            print("  skipping zeek_backups.zip (raw Zeek logs, unused; pass --all to fetch)")
            continue
        if not f["url"] or not f["name"]:
            print(f"  skipping entry without download URL: {f}")
            continue
        dest = a.raw_dir / Path(f["name"]).name          # strip any directory components
        print(f"Downloading {f['name']} ...")
        try:
            download(f["url"], dest, f["size"])
        except (urllib.error.URLError, OSError) as e:
            print(f"ERROR downloading {f['name']}: {e}", file=sys.stderr)
            print(MANUAL, file=sys.stderr)
            return 2
        if f["sha256"]:
            got = sha256_of(dest)
            if got.lower() != f["sha256"].lower():
                print(f"ERROR: checksum mismatch for {dest.name}", file=sys.stderr)
                return 3
            print("  sha256 verified")
        if dest.suffix == ".zip" and dest.name != "zeek_backups.zip":      # extract only the labeled-data zip
            safe_extract(dest, a.raw_dir)
    print("Done:", [p.name for p in local_csvs(a.raw_dir)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
