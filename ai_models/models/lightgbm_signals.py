"""LightGBM trend-signal heads (one 3-class model per horizon) + probability calibration. Used by training AND serving."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ai_models.common import HORIZONS, N_CLASSES


def lgb_params(cfg_sig: dict, seed: int, n_jobs: int) -> dict:
    return {"objective": "multiclass", "num_class": N_CLASSES, "metric": "multi_logloss",
            "learning_rate": cfg_sig["learning_rate"], "num_leaves": cfg_sig["num_leaves"], "max_depth": cfg_sig["max_depth"],
            "feature_fraction": cfg_sig["feature_fraction"], "bagging_fraction": 0.8, "bagging_freq": 1,
            "min_data_in_leaf": 100, "lambda_l2": 1.0, "verbose": -1, "num_threads": n_jobs, "seed": seed,
            "deterministic": True, "force_row_wise": True}          # no class weights: they distort probabilities


def fit_vector_scaling(p: np.ndarray, y: np.ndarray, with_bias: bool = False) -> dict:
    """Calibrate with temperature scaling (Platt-style for multiclass): p' = softmax(a * log p [+ b]). One parameter by default
    (class biases are off: base rates drift between short blocks, and isotonic/bias fits over-fitted there). Minimises logloss."""
    from scipy.optimize import minimize
    lp = np.log(np.clip(p, 1e-9, 1.0))
    Y = np.eye(N_CLASSES)[y]

    def nll(th):
        z = th[0] * lp + th[1:4]
        z = z - z.max(1, keepdims=True)
        lse = np.log(np.exp(z).sum(1, keepdims=True))
        return float(-(Y * (z - lse)).sum(1).mean())

    if with_bias:
        r = minimize(nll, np.array([1.0, 0, 0, 0]), method="L-BFGS-B")
        return {"method": "vector_scaling", "a": float(r.x[0]), "b": [float(v) for v in r.x[1:]]}
    r = minimize(lambda t: nll(np.array([t[0], 0.0, 0.0, 0.0])), np.array([1.0]), bounds=[(0.01, 5.0)], method="L-BFGS-B")
    return {"method": "temperature", "a": float(r.x[0]), "b": [0.0, 0.0, 0.0]}


def apply_calibrator(cal: dict, p: np.ndarray) -> np.ndarray:
    lp = np.log(np.clip(np.asarray(p, dtype=np.float64), 1e-9, 1.0))
    z = cal["a"] * lp + np.asarray(cal["b"])
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def ece_top_label(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    conf, pred = p.max(1), p.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


class SignalModel:
    """Loads lgbm_H*.txt + calib.json from a directory. predict_raw(X_raw (n,F)) -> (n, 12) calibrated probabilities."""

    def __init__(self, directory: Path, horizons: list[int] | None = None, n_jobs: int = 1):
        from ai_models.common import import_lightgbm
        lgb = import_lightgbm()
        d = Path(directory)
        self.horizons = horizons or HORIZONS
        self.boosters = [lgb.Booster(model_file=str(d / f"lgbm_H{h}.txt")) for h in self.horizons]
        for b in self.boosters:
            b.params["num_threads"] = n_jobs
        cp = d / "calib.json"
        self.calib = json.loads(cp.read_text()) if cp.exists() else None
        self.prior = json.loads((d / "prior.json").read_text()) if (d / "prior.json").exists() else None

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=np.float32))
        outs = []
        for j, b in enumerate(self.boosters):
            p = np.asarray(b.predict(X, num_threads=1))
            if self.calib is not None:
                p = apply_calibrator(self.calib[str(self.horizons[j])], p)
            outs.append(p)
        return np.concatenate(outs, axis=1)
