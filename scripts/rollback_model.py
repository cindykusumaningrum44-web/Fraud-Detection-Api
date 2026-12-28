"""Put an earlier registered version back into production.

Usage:
    python scripts/rollback_model.py                    # previous version
    python scripts/rollback_model.py --to 2026-12-28
"""

import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.promote_model import (  # noqa: E402
    ARTEFACTS,
    MODELS_DIR,
    REGISTRY_DIR,
    load_index,
)


def rollback(
    to: str = None,
    registry_dir: str = REGISTRY_DIR,
    models_dir: str = MODELS_DIR,
) -> str:
    index = load_index(registry_dir)
    versions = index["versions"]
    current = index.get("current")

    if to is None:
        older = [v for v in versions if v != current]
        if not older:
            raise SystemExit("nothing to roll back to: only one version registered")
        to = older[-1]

    if to not in versions:
        raise SystemExit(f"unknown version: {to}")

    for name in ARTEFACTS:
        shutil.copy2(
            os.path.join(registry_dir, to, name),
            os.path.join(models_dir, name),
        )
    shutil.copy2(
        os.path.join(registry_dir, to, "manifest.json"),
        os.path.join(models_dir, "active_manifest.json"),
    )

    index["current"] = to
    with open(os.path.join(registry_dir, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2)

    return to


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--to", help="version to restore (default: the previous one)")
    args = parser.parse_args()
    print(f"rolled back to {rollback(args.to)}")


if __name__ == "__main__":
    main()
