"""
The single place where prediction logic lives, used by Flask (`app.py`) and by
the Streamlit direct mode.

Both call it so the thresholds and the response shape can never drift apart:

    FraudPredictor.from_default_paths().predict({"location": ..., "amount": ...})
"""

import json
import os
import time
from typing import Any, Dict, Optional

import joblib

from features.explainer import RiskExplainer
from features.feature_builder import build_features

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "models", "ensemble.joblib")
DEFAULT_PREPROCESSOR_PATH = os.path.join(BASE_DIR, "models", "preprocessor.joblib")
THRESHOLDS_PATH = os.path.join(BASE_DIR, "models", "thresholds.json")


def _file_threshold(key: str, default: float) -> float:
    """Threshold written by scripts/train.py from the validation window."""
    try:
        with open(THRESHOLDS_PATH, encoding="utf-8") as f:
            return float(json.load(f)[key])
    except Exception:
        return default

def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


# Thresholds are picked on the validation window (models/thresholds.json, written
# by scripts/train.py) and can still be overridden from the env, e.g.
# FRAUD_BLOCK_THRESHOLD=0.75. The cost curve behind them is in models/metrics.json.
THRESHOLD = _env_float("FRAUD_REVIEW_THRESHOLD", _file_threshold("review", 0.40))
HIGH_RISK = _env_float("FRAUD_BLOCK_THRESHOLD", _file_threshold("block", 0.95))


def decide(fraud_prob: float) -> str:
    if fraud_prob >= HIGH_RISK:
        return "BLOCK"
    if fraud_prob >= THRESHOLD:
        return "REVIEW"
    return "ALLOW"


class FraudPredictor:
    def __init__(self, model_path: str = None, preprocessor_path: str = None):
        model_path = model_path or DEFAULT_MODEL_PATH
        preprocessor_path = preprocessor_path or DEFAULT_PREPROCESSOR_PATH

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        if not os.path.exists(preprocessor_path):
            raise FileNotFoundError(f"Preprocessor not found: {preprocessor_path}")

        self.model = joblib.load(model_path)
        self.preprocessor = joblib.load(preprocessor_path)

        # Optional isotonic calibrator, fitted on the validation window (newer than
        # train, never the test file). Without it the probabilities read far too
        # high: training used RUS+SMOTE to balance the classes 50/50 while the real
        # fraud rate is 0.39%.
        self.calibrator = None
        calib_path = os.path.join(
            os.path.dirname(model_path), "calibrator.joblib"
        )
        if os.path.exists(calib_path):
            try:
                self.calibrator = joblib.load(calib_path)
            except Exception:
                self.calibrator = None

        try:
            self.explainer: Optional[RiskExplainer] = RiskExplainer(
                self.preprocessor, self.model
            )
        except Exception:  # the explanation is optional, never kill the server for it
            self.explainer = None

    @classmethod
    def from_default_paths(cls) -> "FraudPredictor":
        return cls()

    @property
    def threshold(self) -> float:
        return THRESHOLD

    def predict(self, data: Dict[str, Any], top_k: int = 5) -> Dict[str, Any]:
        start = time.time()

        X_df = build_features(data)
        X = self.preprocessor.transform(X_df)
        fraud_prob = float(self.model.predict_proba(X)[0][1])

        decision = decide(fraud_prob)
        latency_ms = round((time.time() - start) * 1000, 2)

        # Calibrated probability, the one that can be read as a real likelihood.
        calibrated = None
        if self.calibrator is not None:
            try:
                calibrated = float(self.calibrator.predict([fraud_prob])[0])
            except Exception:
                calibrated = None

        result: Dict[str, Any] = {
            # raw model score (0-1), this is what the decision is based on
            "fraud_probability": round(fraud_prob, 4),
            "is_fraud": fraud_prob >= THRESHOLD,
            "decision": decision,
            "threshold": THRESHOLD,
            "latency_ms": latency_ms,
        }
        if calibrated is not None:
            result["calibrated_probability"] = round(calibrated, 6)

        if self.explainer is not None:
            try:
                exp = self.explainer.explain(
                    X, X_df.iloc[0].to_dict(), top_k=top_k
                )
                result["top_factors"] = exp["top_factors"]
                result["explanation_method"] = exp["method"]
                result["explanation_note"] = exp["note"]
            except Exception:
                pass

        return result
