"""Readmission model: logistic regression trained three ways.

The classifier is a plain L2-regularised logistic regression implemented in numpy
so the training and aggregation steps stay explicit:

* local     - one independent model per hospital node;
* centralized - one model on the pooled data (reference upper bound);
* federated - FedAvg across the three nodes: each round every node starts from the
  shared global weights, takes a few local gradient steps on its own rows, and the
  server averages the resulting weights by node sample count. Raw rows never leave a
  node; only weight vectors are exchanged.

An optional differential-privacy mode (DP-FedAvg) clips each node's weight update to
an L2 norm bound and adds Gaussian noise to the aggregate; `rdp_epsilon` reports the
client-level (epsilon, delta) guarantee via Renyi DP accounting. This protects the
influence of a whole node, not an individual record. See privacy_summary.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.baseline import extract_clinical_data

# Fixed feature schema (order defines the weight vector). Structured admin features
# plus a compact set of clinical-severity features read from the note.
FEATURE_NAMES = [
    "age_years",
    "prior_admissions_12m",
    "length_of_stay_days",
    "emergency_admission",
    "sex_male",
    "n_diagnoses",
    "has_heart_failure",
    "has_chronic_kidney_disease",
    "has_acute_coronary_syndrome",
    "creatinine_mg_dl",
    "hemoglobin_g_dl",
    "lvef_percent",
]
# Numeric features that are standardised and median-imputed; the rest are 0/1.
_NUMERIC = {"age_years", "prior_admissions_12m", "length_of_stay_days",
            "n_diagnoses", "creatinine_mg_dl", "hemoglobin_g_dl", "lvef_percent"}


def featurize(record: dict[str, Any]) -> dict[str, float]:
    sf = record.get("structured_features", {}) or {}
    clinical = extract_clinical_data(record["note_text"])
    diagnoses = clinical["diagnoses"]
    feats = {
        "age_years": _num(sf.get("age_years")),
        "prior_admissions_12m": _num(sf.get("prior_admissions_12m")),
        "length_of_stay_days": _num(sf.get("length_of_stay_days")),
        "emergency_admission": 1.0 if sf.get("emergency_admission") else 0.0,
        "sex_male": 1.0 if str(sf.get("sex", "")).lower() == "male" else 0.0,
        "n_diagnoses": float(len(diagnoses)),
        "has_heart_failure": 1.0 if "heart_failure" in diagnoses else 0.0,
        "has_chronic_kidney_disease": 1.0 if "chronic_kidney_disease" in diagnoses else 0.0,
        "has_acute_coronary_syndrome": 1.0 if "acute_coronary_syndrome" in diagnoses else 0.0,
        "creatinine_mg_dl": clinical["creatinine_mg_dl"],
        "hemoglobin_g_dl": clinical["hemoglobin_g_dl"],
        "lvef_percent": clinical["lvef_percent"],
    }
    return feats


def _num(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return float(value) if isinstance(value, bool) else None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class Standardizer:
    """Median imputation for missing numerics, then zero-mean/unit-variance scaling.

    Means, variances and medians are simple sums, so in a real deployment they can be
    obtained by secure aggregation across nodes; here they are fit on the training pool.
    """

    def __init__(self) -> None:
        self.median: dict[str, float] = {}
        self.mean = np.zeros(len(FEATURE_NAMES))
        self.std = np.ones(len(FEATURE_NAMES))

    def fit(self, rows: list[dict[str, float]]) -> "Standardizer":
        for name in FEATURE_NAMES:
            if name in _NUMERIC:
                present = [r[name] for r in rows if r[name] is not None]
                self.median[name] = float(np.median(present)) if present else 0.0
        X = self._impute(rows)
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0)
        self.std[self.std < 1e-8] = 1.0
        return self

    def _impute(self, rows: list[dict[str, float]]) -> np.ndarray:
        out = np.zeros((len(rows), len(FEATURE_NAMES)))
        for i, r in enumerate(rows):
            for j, name in enumerate(FEATURE_NAMES):
                v = r[name]
                if v is None:
                    v = self.median.get(name, 0.0)
                out[i, j] = v
        return out

    def transform(self, rows: list[dict[str, float]]) -> np.ndarray:
        return (self._impute(rows) - self.mean) / self.std


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)),
                    np.exp(z) / (1.0 + np.exp(z)))


class LogReg:
    """L2-regularised logistic regression; weights are a plain vector for FedAvg."""

    def __init__(self, dim: int) -> None:
        self.w = np.zeros(dim)
        self.b = 0.0

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _sigmoid(X @ self.w + self.b)

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int, lr: float, l2: float) -> "LogReg":
        n = len(y)
        for _ in range(epochs):
            p = self.predict_proba(X)
            grad_w = X.T @ (p - y) / n + l2 * self.w
            grad_b = float(np.mean(p - y))
            self.w -= lr * grad_w
            self.b -= lr * grad_b
        return self

    def copy(self) -> "LogReg":
        m = LogReg(len(self.w))
        m.w = self.w.copy()
        m.b = self.b
        return m


def train_centralized(X: np.ndarray, y: np.ndarray, epochs=400, lr=0.3, l2=1e-2) -> LogReg:
    return LogReg(X.shape[1]).fit(X, y, epochs, lr, l2)


def train_local(sites: dict[str, tuple[np.ndarray, np.ndarray]], **kw) -> dict[str, LogReg]:
    return {name: train_centralized(X, y, **kw) for name, (X, y) in sites.items()}


def train_federated(sites: dict[str, tuple[np.ndarray, np.ndarray]], dim: int,
                     rounds=40, local_epochs=10, lr=0.3, l2=1e-2,
                     dp: dict | None = None, seed: int = 7):
    """FedAvg. Returns (global_model, history). dp: {clip, noise_multiplier}.

    Without dp the server averages node updates weighted by node sample count.
    With dp this is client-level DP-FedAvg: each node's update (weights and bias
    together) is clipped to L2 norm C, the clipped updates are summed, Gaussian
    noise N(0, (zC)^2) is added to the sum, and the result is divided by the number
    of nodes K. With this uniform scheme the sum has L2 sensitivity C under
    add/remove-one-node adjacency (one node's clipped update has norm at most C), so
    the noise multiplier is exactly z and rdp_epsilon(rounds, z) is a correct
    client-level guarantee.
    """
    rng = np.random.default_rng(seed)
    glob = LogReg(dim)
    sizes = {k: len(y) for k, (X, y) in sites.items()}
    total = sum(sizes.values())
    n_clients = len(sites)
    history = []
    for _ in range(rounds):
        updates, weights = [], []
        for name, (X, y) in sites.items():
            local = glob.copy().fit(X, y, local_epochs, lr, l2)
            update = np.concatenate([local.w - glob.w, [local.b - glob.b]])
            if dp is not None:                      # clip this node's whole update to C
                norm = np.linalg.norm(update)
                update = update * min(1.0, dp["clip"] / (norm + 1e-12))
            updates.append(update)
            weights.append(sizes[name] / total)
        updates = np.array(updates)
        if dp is not None:                          # client-level: sum, add noise, /K
            sigma = dp["noise_multiplier"] * dp["clip"]
            agg = (updates.sum(axis=0) + rng.normal(0, sigma, size=updates.shape[1])) / n_clients
        else:                                       # sample-count weighted average
            agg = np.average(updates, axis=0, weights=np.array(weights))
        glob.w = glob.w + agg[:-1]
        glob.b = glob.b + float(agg[-1])
        history.append(float(np.linalg.norm(agg[:-1])))
    return glob, history


def rdp_epsilon(rounds: int, noise_multiplier: float, delta: float = 1e-5) -> float:
    """(epsilon) for `rounds` Gaussian releases via Renyi DP, minimised over order."""
    if noise_multiplier <= 0:
        return float("inf")
    orders = [1 + x / 10.0 for x in range(1, 100)] + list(range(2, 129))
    best = float("inf")
    for a in orders:
        rdp = rounds * a / (2.0 * noise_multiplier ** 2)   # Gaussian mechanism RDP
        eps = rdp + math.log(1.0 / delta) / (a - 1.0)
        best = min(best, eps)
    return best
