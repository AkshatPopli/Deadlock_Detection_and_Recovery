"""
Utilities for loading and using the trained ML model for deadlock prediction.

The RandomForest model in `ml_based deadlock detection/deadlock_rf_model.pkl`
expects 55 features generated from:
    - 25 allocation entries (5 processes × 5 resources)
    - 25 outstanding request entries (5 processes × 5 resources)
    - 5 available resource counts

The simulator in this project may expose fewer than five resources. We therefore
pack the live simulator state into the expected shape by:
    - copying the first `sim.n_proc` processes (padding or truncating to 5)
    - copying the first `sim.n_res` resources (padding missing columns with 0)
    - using the current `need` matrix as a proxy for outstanding requests
      because it captures how many more instances each process still requires.

If the model cannot be loaded (missing file / sklearn not installed) the helper
will mark itself as unavailable so the CLI can degrade gracefully.
"""

from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

try:
    # scikit-learn is required only to unpickle the RandomForest model class.
    from sklearn.base import BaseEstimator  # noqa: F401
except ImportError:  # pragma: no cover - handled gracefully for runtime
    BaseEstimator = object  # type: ignore


NUM_PROCESSES = 5
NUM_RESOURCES = 5


ALLOC_FEATURES = [f"Alloc_P{p}_R{r}" for p in range(1, NUM_PROCESSES + 1) for r in range(1, NUM_RESOURCES + 1)]
REQ_FEATURES = [f"Req_P{p}_R{r}" for p in range(1, NUM_PROCESSES + 1) for r in range(1, NUM_RESOURCES + 1)]
AVAIL_FEATURES = [f"Avail_R{r}" for r in range(1, NUM_RESOURCES + 1)]

FEATURE_COLUMNS = ALLOC_FEATURES + REQ_FEATURES + AVAIL_FEATURES


class MLPredictorUnavailable(RuntimeError):
    """Raised when the ML model cannot be loaded or used."""


@dataclass
class MLPrediction:
    label: int
    probability: Optional[float]

    @property
    def is_deadlock(self) -> bool:
        return self.label == 1


class DeadlockMLPredictor:
    """
    Thin wrapper around the RandomForest model providing
    a simulator-friendly prediction API with caching.
    """

    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path
        self._model = None
        self._load_error: Optional[Exception] = None

    # ------------------------------------------------------------------
    # Model handling
    # ------------------------------------------------------------------
    def _resolve_model_path(self) -> str:
        candidates = [
            self.model_path,
            os.path.join("ml_based deadlock detection", "deadlock_rf_model.pkl"),
            "deadlock_rf_model.pkl",
        ]
        for candidate in candidates:
            if candidate and os.path.exists(candidate):
                return candidate
        raise FileNotFoundError("deadlock_rf_model.pkl not found in expected locations.")

    def _ensure_model(self):
        if self._model is not None:
            return
        if self._load_error is not None:
            raise MLPredictorUnavailable(str(self._load_error)) from self._load_error

        try:
            path = self._resolve_model_path()
            with open(path, "rb") as fh:
                self._model = pickle.load(fh)
        except Exception as exc:  # pragma: no cover - defensive
            self._load_error = exc
            raise MLPredictorUnavailable(str(exc)) from exc

    @property
    def available(self) -> bool:
        """
        Returns True if the model could be loaded successfully.
        """
        try:
            self._ensure_model()
            return True
        except MLPredictorUnavailable:
            return False

    # ------------------------------------------------------------------
    # Feature engineering
    # ------------------------------------------------------------------
    def _extract_features(self, sim) -> np.ndarray:
        """
        Convert simulator state into the 55-feature vector expected by the model.
        """
        alloc = np.zeros((NUM_PROCESSES, NUM_RESOURCES), dtype=int)
        req = np.zeros((NUM_PROCESSES, NUM_RESOURCES), dtype=int)
        avail = np.zeros(NUM_RESOURCES, dtype=int)

        max_proc = min(sim.n_proc, NUM_PROCESSES)
        max_res = min(sim.n_res, NUM_RESOURCES)

        alloc[:max_proc, :max_res] = sim.allocation[:max_proc, :max_res]

        # Use outstanding need as proxy for resource requests.
        if hasattr(sim, "need"):
            need_matrix = np.asarray(sim.need, dtype=int)
            req[:max_proc, :max_res] = np.clip(need_matrix[:max_proc, :max_res], a_min=0, a_max=None)

        avail[:max_res] = sim.available[:max_res]

        feature_vector = np.concatenate(
            [
                alloc.flatten(order="C"),
                req.flatten(order="C"),
                avail,
            ]
        )
        return feature_vector.reshape(1, -1)

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def predict(self, sim) -> MLPrediction:
        """
        Predict whether the current simulator state is deadlocked.
        """
        self._ensure_model()
        features = self._extract_features(sim)

        model = self._model
        if model is None:  # pragma: no cover - sanity guard
            raise MLPredictorUnavailable("Model failed to load.")

        label = int(model.predict(features)[0])
        proba = None
        if hasattr(model, "predict_proba"):
            try:
                proba = float(model.predict_proba(features)[0][1])
            except Exception:  # pragma: no cover - optional
                proba = None

        return MLPrediction(label=label, probability=proba)

    def debug_features(self, sim) -> Tuple[np.ndarray, list]:
        """
        Helper to inspect the feature vector alongside column ordering.
        """
        return self._extract_features(sim), FEATURE_COLUMNS


# Convenience singleton for modules that just need a quick prediction
_GLOBAL_PREDICTOR: Optional[DeadlockMLPredictor] = None


def get_global_predictor() -> DeadlockMLPredictor:
    global _GLOBAL_PREDICTOR
    if _GLOBAL_PREDICTOR is None:
        _GLOBAL_PREDICTOR = DeadlockMLPredictor()
    return _GLOBAL_PREDICTOR


def predict_with_global_model(sim) -> MLPrediction:
    return get_global_predictor().predict(sim)




