"""Register the current model artefacts as a versioned entry in models/registry/.

Usage:
    python scripts/register_model.py --version 2026-12-28

Copies the artefacts of models/ into models/registry/<version>/ and writes a
manifest.json that records the git commit, the size and sha256 of every file, and
the metrics that were measured for exactly these files. models/registry/ is
gitignored: the artefacts are 33 MB, only index.json + manifest.json matter.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
REGISTRY_DIR = os.path.join(MODELS_DIR, "registry")

ARTEFACTS = (
    "ensemble.joblib",
    "preprocessor.joblib",
    "calibrator.joblib",
    "thresholds.json",
)
METRIC_KEYS = ("auc_roc", "pr_auc", "pr_auc_baseline", "brier_raw", "brier_calibrated")


def sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=BASE_DIR, text=True
        ).strip()
    except Exception:
        return "unknown"


def read_index(registry_dir: str = REGISTRY_DIR) -> dict:
    path = os.path.join(registry_dir, "index.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {"current": None, "versions": []}


def write_index(index: dict, registry_dir: str = REGISTRY_DIR) -> None:
    os.makedirs(registry_dir, exist_ok=True)
    with open(os.path.join(registry_dir, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2)


def register(version: str, source: str = MODELS_DIR, registry_dir: str = REGISTRY_DIR) -> dict:
    dest = os.path.join(registry_dir, version)
    os.makedirs(dest, exist_ok=True)

    for name in ARTEFACTS:
        src = os.path.join(source, name)
        if not os.path.exists(src):
            raise SystemExit(f"missing artefact: {src}")
        shutil.copy2(src, os.path.join(dest, name))

    with open(os.path.join(source, "metrics.json"), encoding="utf-8") as f:
        metrics = json.load(f)

    manifest = {
        "version": version,
        "registered_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "source_dir": os.path.relpath(source, BASE_DIR),
        "metrics": {k: metrics.get(k) for k in METRIC_KEYS},
        "thresholds": metrics.get("thresholds"),
        "decisions": metrics.get("decisions"),
        "artefacts": {
            name: {
                "sha256": sha256(os.path.join(dest, name)),
                "bytes": os.path.getsize(os.path.join(dest, name)),
            }
            for name in ARTEFACTS
        },
    }

    with open(os.path.join(dest, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    index = read_index(registry_dir)
    if version not in index["versions"]:
        index["versions"].append(version)
    write_index(index, registry_dir)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True, help="label, e.g. 2026-12-28")
    parser.add_argument("--source", default=MODELS_DIR)
    args = parser.parse_args()

    manifest = register(args.version, args.source)
    dest = os.path.relpath(os.path.join(REGISTRY_DIR, args.version), BASE_DIR)
    print(f"registered {args.version} -> {dest}")
    print(f"  PR-AUC {manifest['metrics']['pr_auc']} | AUC {manifest['metrics']['auc_roc']}")


if __name__ == "__main__":
    main()
