import json

import pytest

from scripts.promote_model import ARTEFACTS, check_gate, load_index, promote
from scripts.rollback_model import rollback


def manifest(version: str, pr_auc: float = 0.41, auc: float = 0.977, brier: float = 0.00287):
    return {
        "version": version,
        "metrics": {
            "pr_auc": pr_auc,
            "auc_roc": auc,
            "brier_calibrated": brier,
        },
    }


def make_registry(tmp_path, versions):
    """versions: list of (name, kwargs)"""
    registry = tmp_path / "registry"
    models = tmp_path / "models"
    models.mkdir()

    for name, kwargs in versions:
        folder = registry / name
        folder.mkdir(parents=True)
        (folder / "manifest.json").write_text(
            json.dumps(manifest(name, **kwargs)), encoding="utf-8"
        )
        for artefact in ARTEFACTS:
            (folder / artefact).write_text(f"{name}:{artefact}", encoding="utf-8")

    (registry / "index.json").write_text(
        json.dumps({"current": versions[0][0], "versions": [v[0] for v in versions]}),
        encoding="utf-8",
    )
    return registry, models


def test_gate_rejects_worse_pr_auc():
    reasons = check_gate(manifest("new", pr_auc=0.30), manifest("old"))
    assert any("PR-AUC" in r for r in reasons)


def test_gate_rejects_lower_auc():
    reasons = check_gate(manifest("new", auc=0.90), manifest("old"))
    assert any("AUC-ROC" in r for r in reasons)


def test_gate_rejects_worse_brier():
    reasons = check_gate(manifest("new", brier=0.01), manifest("old"))
    assert any("Brier" in r for r in reasons)


def test_gate_accepts_better_or_equal():
    assert check_gate(manifest("new", pr_auc=0.42), manifest("old")) == []
    assert check_gate(manifest("new"), manifest("old")) == []


def test_promote_refuses_a_worse_candidate(tmp_path):
    registry, models = make_registry(tmp_path, [("v1", {"pr_auc": 0.42}), ("v2", {"pr_auc": 0.30})])

    with pytest.raises(SystemExit) as exc:
        promote("v2", registry_dir=str(registry), models_dir=str(models))

    assert "PR-AUC" in str(exc.value)
    assert load_index(str(registry))["current"] == "v1"


def test_promote_and_rollback_swap_the_files(tmp_path):
    registry, models = make_registry(tmp_path, [("v1", {"pr_auc": 0.40}), ("v2", {"pr_auc": 0.45})])

    promote("v2", registry_dir=str(registry), models_dir=str(models))
    assert (models / "ensemble.joblib").read_text(encoding="utf-8") == "v2:ensemble.joblib"
    assert load_index(str(registry))["current"] == "v2"

    rollback("v1", registry_dir=str(registry), models_dir=str(models))
    assert (models / "ensemble.joblib").read_text(encoding="utf-8") == "v1:ensemble.joblib"
    assert load_index(str(registry))["current"] == "v1"
