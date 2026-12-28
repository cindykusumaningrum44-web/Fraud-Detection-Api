"""Promote a registered model version to production, or refuse it.

The gate is evaluated on the held-out test metrics stored in the manifest:
  * PR-AUC may not drop more than PR_AUC_TOLERANCE below the incumbent
  * AUC-ROC may not drop at all
  * calibrated Brier may not get worse than BRIER_REL_TOLERANCE (relative)

Usage:
    python scripts/promote_model.py --version 2026-12-28
    python scripts/promote_model.py --version 2026-12-28 --force   # skip the gate
"""

import argparse
import json
import os
import shutil

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
REGISTRY_DIR = os.path.join(MODELS_DIR, "registry")

PR_AUC_TOLERANCE = 0.005
BRIER_REL_TOLERANCE = 0.05

ARTEFACTS = (
    "ensemble.joblib",
    "preprocessor.joblib",
    "calibrator.joblib",
    "thresholds.json",
)


def load_manifest(version: str, registry_dir: str = REGISTRY_DIR) -> dict:
    path = os.path.join(registry_dir, version, "manifest.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_index(registry_dir: str = REGISTRY_DIR) -> dict:
    path = os.path.join(registry_dir, "index.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def check_gate(candidate: dict, incumbent: dict) -> list:
    """Reasons why the candidate must be rejected. Empty list means it may be promoted."""
    reasons = []
    cand, inc = candidate["metrics"], incumbent["metrics"]

    if inc.get("pr_auc") is not None and cand.get("pr_auc") is not None:
        if cand["pr_auc"] < inc["pr_auc"] - PR_AUC_TOLERANCE:
            reasons.append(
                f"PR-AUC {cand['pr_auc']:.4f} < {inc['pr_auc']:.4f} - {PR_AUC_TOLERANCE}"
            )

    if inc.get("auc_roc") is not None and cand.get("auc_roc") is not None:
        if cand["auc_roc"] < inc["auc_roc"]:
            reasons.append(f"AUC-ROC {cand['auc_roc']:.4f} < {inc['auc_roc']:.4f}")

    if inc.get("brier_calibrated") and cand.get("brier_calibrated"):
        limit = inc["brier_calibrated"] * (1 + BRIER_REL_TOLERANCE)
        if cand["brier_calibrated"] > limit:
            reasons.append(
                f"calibrated Brier {cand['brier_calibrated']:.6f} > {limit:.6f}"
            )

    return reasons


def promote(
    version: str,
    registry_dir: str = REGISTRY_DIR,
    models_dir: str = MODELS_DIR,
    force: bool = False,
) -> dict:
    index = load_index(registry_dir)
    candidate = load_manifest(version, registry_dir)

    current = index.get("current")
    if current and current != version and not force:
        reasons = check_gate(candidate, load_manifest(current, registry_dir))
        if reasons:
            raise SystemExit("promotion refused:\n  - " + "\n  - ".join(reasons))

    for name in ARTEFACTS:
        shutil.copy2(
            os.path.join(registry_dir, version, name),
            os.path.join(models_dir, name),
        )

    # The manifest of the live model, so it is always clear which version is serving.
    shutil.copy2(
        os.path.join(registry_dir, version, "manifest.json"),
        os.path.join(models_dir, "active_manifest.json"),
    )

    index["current"] = version
    with open(os.path.join(registry_dir, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2)

    return candidate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True)
    parser.add_argument("--force", action="store_true", help="skip the gate")
    args = parser.parse_args()

    try:
        manifest = promote(args.version, force=args.force)
    except FileNotFoundError as e:
        raise SystemExit(f"not registered: {e}")

    print(f"promoted {args.version}")
    print(f"  PR-AUC {manifest['metrics']['pr_auc']} | AUC {manifest['metrics']['auc_roc']}")


if __name__ == "__main__":
    main()
