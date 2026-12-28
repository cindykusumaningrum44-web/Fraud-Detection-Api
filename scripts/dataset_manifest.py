"""Write models/dataset_manifest.json: sha256 + row count of the CSVs actually used.

The datasets stay out of git (346 MB), so this manifest is the only record of which
exact file produced models/metrics.json. DVC would also do it, but a sha256 file is
enough here and adds no dependency.

Usage:
    python scripts/dataset_manifest.py
"""

import hashlib
import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ("data/fraudTrain.csv", "data/fraudTest.csv")
OUT = os.path.join(BASE_DIR, "models", "dataset_manifest.json")


def sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    manifest = {}
    for rel in FILES:
        path = os.path.join(BASE_DIR, rel)
        if not os.path.exists(path):
            print(f"skip (missing): {rel}")
            continue
        with open(path, "rb") as f:
            rows = sum(1 for _ in f) - 1
        manifest[rel] = {
            "sha256": sha256(path),
            "bytes": os.path.getsize(path),
            "rows": rows,
        }
        print(f"{rel}: {rows:,} rows, sha256 {manifest[rel]['sha256'][:12]}...")

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"wrote {os.path.relpath(OUT, BASE_DIR)}")


if __name__ == "__main__":
    main()
