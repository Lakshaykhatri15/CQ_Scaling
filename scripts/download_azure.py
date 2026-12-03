#!/usr/bin/env python3
"""
Download Azure Functions Trace 2019 invocation-count files.

Source: Shahrad et al., "Serverless in the Wild", USENIX ATC 2020.
Data license: CC-BY-4.0.

The dataset is a single tar.xz archive on GitHub Releases containing
14 daily CSV files (invocations_per_function_md.anon.d01..d14.csv).

Usage:
    uv run python scripts/download_azure.py

Re-running is safe: files whose SHA-256 matches the manifest are skipped.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ARCHIVE_URL = (
    "https://github.com/Azure/AzurePublicDataset/releases/download/"
    "dataset-functions-2019/"
    "azurefunctions_dataset2019_azurefunctions-dataset2019.tar.xz"
)

RAW_DIR = Path("data/raw")
MANIFEST_PATH = Path("scripts/azure_checksums.json")

EXPECTED_FILES = [
    f"invocations_per_function_md.anon.d{d:02d}.csv" for d in range(1, 15)
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest() -> dict[str, str]:
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text())
    return {}


def save_manifest(manifest: dict[str, str]) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def all_files_valid(manifest: dict[str, str]) -> bool:
    for name in EXPECTED_FILES:
        path = RAW_DIR / name
        if not path.exists():
            return False
        expected = manifest.get(name)
        if expected is None:
            return False
        if sha256_file(path) != expected:
            return False
    return True


def download_and_extract() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        archive_path = Path(tmpdir) / "azure_functions.tar.xz"

        print("Downloading archive from GitHub Releases...")
        result = subprocess.run(
            ["curl", "-L", "-o", str(archive_path), "--progress-bar", ARCHIVE_URL],
            check=False,
        )
        if result.returncode != 0:
            print("ERROR: download failed", file=sys.stderr)
            sys.exit(1)

        print("Extracting invocation files...")
        with tarfile.open(archive_path, "r:xz") as tar:
            members = tar.getmembers()
            invocation_members = []
            for m in members:
                basename = Path(m.name).name
                if basename in EXPECTED_FILES:
                    invocation_members.append(m)

            if len(invocation_members) != 14:
                print(
                    f"WARNING: expected 14 invocation files, found {len(invocation_members)}",
                    file=sys.stderr,
                )

            for m in invocation_members:
                basename = Path(m.name).name
                m.name = basename
                tar.extract(m, path=RAW_DIR, filter="data")
                print(f"  extracted {basename}")


def verify_and_update_manifest() -> dict[str, str]:
    manifest = load_manifest()
    updated = False

    for name in EXPECTED_FILES:
        path = RAW_DIR / name
        if not path.exists():
            print(f"ERROR: missing file {name}", file=sys.stderr)
            sys.exit(1)
        actual = sha256_file(path)
        expected = manifest.get(name)
        if expected is None:
            manifest[name] = actual
            updated = True
            print(f"  {name}: recorded checksum")
        elif actual != expected:
            print(
                f"ERROR: checksum mismatch for {name}\n"
                f"  expected {expected}\n  got      {actual}",
                file=sys.stderr,
            )
            sys.exit(1)
        else:
            print(f"  {name}: checksum OK")

    if updated:
        save_manifest(manifest)
        print(f"Manifest written to {MANIFEST_PATH}")

    return manifest


def main() -> None:
    manifest = load_manifest()

    if manifest and all_files_valid(manifest):
        print("All files present and checksums valid. Nothing to download.")
        return

    missing = [
        name for name in EXPECTED_FILES
        if not (RAW_DIR / name).exists()
        or manifest.get(name) is None
        or sha256_file(RAW_DIR / name) != manifest.get(name, "")
    ]

    if missing:
        print(f"{len(missing)} file(s) need downloading.")
        download_and_extract()

    print("\nVerifying checksums...")
    verify_and_update_manifest()
    print("\nDone. Raw data is in data/raw/")


if __name__ == "__main__":
    main()
