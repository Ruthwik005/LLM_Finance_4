"""ModelQuoter: state dict -> quote parameters (API_CONTRACT 'Quoter / model serving interface').

state (floats): mid, spread_bp, imbalance, micro_minus_mid_bp, ret_10s_bp, ret_1m_bp, ret_5m_bp, vol_1m_bp, flow_imbalance_10s,
  inventory_norm in [-1,1], cash_norm (ignored: the policy trains with ample cash), has_news, news_score,
  news_count_30m, news_mins_since_last, news_max_abs (RAW 5-d news vector, same formulas as train/score_news.py: decayed score (30 min
  half-life, unbounded), headlines in last 30 min, minutes since last headline (cap 240), has_news, max |score| in last 30 min;
  headlines visible from published+60 s), optional "news_on" (0 => feed zeros, like training with news off). States carrying
  only the old two keys (news_score, has_news) still work (the other three are derived approximately). Optional "window" (list of the last feature vectors) + "feature_names" (names for the window columns).
returns {"degraded","feature_schema_hash","center_bp","half_spread_bp","bid_split","ask_split","signals":{"10s":{up,flat,down},...}, "bid_enabled","ask_enabled","warnings"}.
Features not supplied (the scalar state carries only 8 of F) are filled with the TRAIN mean and the result is flagged "degraded": true with a warning naming how many; a window whose names do not cover FEATURE_NAMES is flagged the same way. The schema hash of FEATURE_NAMES must match the model or loading raises ValueError (pass strict=True to also raise on any degraded call). Without a `window` an internal rolling history of the last L calls is used
(call reset() when the replay restarts). Deterministic: same call sequence -> same outputs. Bad numeric input is sanitised and
reported in "warnings"; a non-dict state raises ValueError (the backend then uses its rule quoter).
"""
from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path

import numpy as np

from ai_models.common import F, FEATURE_NAMES, HORIZON_NAMES, stable_hash
from ai_models.env.quote_builder import decode

SCALAR_TO_FEATURE = {"spread_bp": "spread_bp", "imbalance": "imbalance", "micro_minus_mid_bp": "micro_minus_mid_bp",
                     "ret_10s_bp": "ret_20_bp", "ret_1m_bp": "ret_120_bp", "ret_5m_bp": "ret_600_bp", "vol_1m_bp": "rvol_120_bp",
                     "flow_imbalance_10s": "flow_imb_20"}
# contract state names -> training feature units. The contract's vol_1m_bp is the 1-minute volatility
# (std of 500 ms returns over 120 steps * sqrt(120)); the training feature rvol_120_bp is the PER-STEP std.
FEATURE_SCALE = {"vol_1m_bp": 1.0 / math.sqrt(120.0)}
BOUNDS = {"spread_bp": (0, 500), "imbalance": (-1, 1), "micro_minus_mid_bp": (-100, 100), "ret_10s_bp": (-500, 500),
          "ret_1m_bp": (-1000, 1000), "ret_5m_bp": (-2000, 2000), "vol_1m_bp": (0, 500), "flow_imbalance_10s": (-1, 1),
          "inventory_norm": (-1, 1)}


def schema_hash(names) -> str:
    return stable_hash(list(names))


def _f(x, default=0.0):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


class ModelQuoter:
    def __init__(self, model_dir, torch_threads: int = 1, strict: bool = False):
        self.strict = strict
        import torch
        self._torch = torch
        d = Path(model_dir)
        self.dir = d
        self.card = json.loads((d / "model_card.json").read_text())
        self.cfg = json.loads((d / "serving_config.json").read_text())
        self.name, self.version = self.card["name"], str(self.card["version"])
        if torch_threads:
            torch.set_num_threads(torch_threads)
        sc = self.cfg["scaler"]
        self.mean, self.std = np.asarray(sc["mean"], np.float64), np.asarray(sc["std"], np.float64)
        self.clip = float(sc["clip"])
        if len(self.mean) != len(FEATURE_NAMES) or len(self.std) != len(FEATURE_NAMES):
            raise ValueError(f"scaler length {len(self.mean)} != F={len(FEATURE_NAMES)}")
        if sc.get("feature_names") is not None and list(sc["feature_names"]) != list(FEATURE_NAMES):
            raise ValueError("scaler feature_names != FEATURE_NAMES")
        self.L = int(self.cfg["encoder"]["seq_len"])
        self.env = self.cfg["env"]
        self.tick = float(self.cfg["tick_size"])
        self.use_signals, self.use_news = bool(self.cfg["use_signals"]), bool(self.cfg["use_news"])
        self.model_feature_names = self.cfg["feature_names"]
        self.schema_hash = schema_hash(FEATURE_NAMES)
        model_hash = self.cfg.get("feature_schema_hash") or schema_hash(self.model_feature_names)
        if self.model_feature_names != list(FEATURE_NAMES) or model_hash != self.schema_hash:
            raise ValueError(f"feature schema mismatch: model {model_hash} ({len(self.model_feature_names)} features) vs code {self.schema_hash} "
                             f"({len(FEATURE_NAMES)} features); retrain/re-export the model with the current FEATURE_NAMES")
        from ai_models.models.lightgbm_signals import SignalModel
        self.signals = SignalModel(d, n_jobs=1) if (d / "lgbm_H20.txt").exists() else None
        self.encoder = self.actor = None
        self.expert = json.loads((d / "expert.json").read_text()) if (d / "expert.json").exists() else None
        if (d / "policy.pt").exists():
            from ai_models.models.encoder import build_encoder
            from ai_models.models.policy_io import load_actor
            ck = torch.load(d / "encoder.pt", map_location="cpu", weights_only=False)
            self.encoder = build_encoder(ck["encoder_cfg"])
            self.encoder.load_state_dict(ck["state"])
            self.encoder.eval()
            self.actor, pck = load_actor(d / "policy.pt")
            self.algo = pck["arch"]["algo"]
        elif self.expert is None:
            raise ValueError("model dir has neither policy.pt nor expert.json")
        self.news_scaler = self.cfg.get("news_scaler")
        self.reset()

    def reset(self) -> None:
        self._hist: deque = deque(maxlen=self.L)
        self._priv = np.zeros(4, np.float32)
        self._prev_act = np.zeros(2, np.float32)

    # ------------------------------------------------------------------ helpers
    def _sanitise(self, state: dict) -> tuple[dict, list[str]]:
        warns, s = [], {}
        mid = _f(state.get("mid"))
        if mid is None or mid <= 0:
            warns.append("mid invalid, using 1.0"); mid = 1.0
        s["mid"] = mid
        for k, (lo, hi) in BOUNDS.items():
            v = _f(state.get(k))
            if v is None:
                if k in state:
                    warns.append(f"{k} not finite, using default")
                v = float("nan") if k in SCALAR_TO_FEATURE else 0.0
            elif not (lo <= v <= hi):
                warns.append(f"{k}={v:g} clamped to [{lo},{hi}]"); v = min(max(v, lo), hi)
            s[k] = v
        s["has_news"] = 1.0 if (_f(state.get("has_news")) or 0.0) > 0.5 else 0.0
        return s, warns

    def _row_from_state(self, s: dict, state: dict, warns: list[str]) -> np.ndarray:
        row = self.mean.copy()                     # unknown features -> train mean (FLAGGED as degraded, see predict)
        given = set()
        for k, fname in SCALAR_TO_FEATURE.items():
            if np.isfinite(s[k]):
                row[FEATURE_NAMES.index(fname)] = s[k] * FEATURE_SCALE.get(k, 1.0)
                given.add(fname)
        self._missing = [n for n in FEATURE_NAMES if n not in given]
        return row

    def _window(self, state: dict, last_row: np.ndarray, warns: list[str]) -> np.ndarray:
        w, names = state.get("window"), state.get("feature_names")
        if isinstance(w, (list, tuple, np.ndarray)) and len(w) > 0 and isinstance(names, (list, tuple)):
            try:
                arr = np.asarray(w, dtype=np.float64)
                if arr.ndim == 2 and arr.shape[1] == len(names):
                    out = np.tile(self.mean, (arr.shape[0], 1))
                    mapped = {SCALAR_TO_FEATURE.get(n, n) for n in names}
                    self._missing = [n for n in FEATURE_NAMES if n not in mapped]
                    for j, n in enumerate(names):
                        fn = SCALAR_TO_FEATURE.get(n, n)          # accept contract names (ret_10s_bp ...) and training names
                        if fn in FEATURE_NAMES:
                            out[:, FEATURE_NAMES.index(fn)] = arr[:, j] * FEATURE_SCALE.get(n, 1.0)
                    out = np.where(np.isfinite(out), out, self.mean)
                    if len(out) < self.L:
                        out = np.vstack([np.tile(out[0], (self.L - len(out), 1)), out])
                    return out[-self.L:]
                warns.append("window shape does not match feature_names, ignored")
            except (TypeError, ValueError):
                warns.append("window not numeric, ignored")
        self._hist.append(last_row)
        h = np.asarray(self._hist)
        if len(h) < self.L:
            h = np.vstack([np.tile(h[0], (self.L - len(h), 1)), h])
        return h

    def _news_vec(self, s: dict, state: dict) -> np.ndarray:
        if not self.use_news or self.news_scaler is None or _f(state.get("news_on", 1)) == 0.0:
            return np.zeros(5, np.float32)
        sc, has = _f(state.get("news_score")) or 0.0, s["has_news"]
        cnt, mins, mx = (_f(state.get(k)) for k in ("news_count_30m", "news_mins_since_last", "news_max_abs"))
        if cnt is None or mins is None or mx is None:        # legacy 2-key state
            raw = np.array([sc * has, has, 0.0 if has else 240.0, has, abs(sc) * has])
        else:
            raw = np.array([sc, cnt, min(max(mins, 0.0), 240.0), has, abs(mx)])
        return ((raw - np.asarray(self.news_scaler["mean"])) / np.asarray(self.news_scaler["std"])).astype(np.float32)

    # ------------------------------------------------------------------ main API
    def predict(self, state: dict) -> dict:
        if not isinstance(state, dict):
            raise ValueError("state must be a dict")
        torch = self._torch
        s, warns = self._sanitise(state)
        self._missing = []
        row = self._row_from_state(s, state, warns)
        window = self._window(state, row, warns)
        degraded = bool(self._missing)
        if degraded:
            msg = (f"degraded: {len(self._missing)} of {F} features not supplied and filled with the train mean "
                   f"(first: {', '.join(self._missing[:5])}); supply a full window carrying FEATURE_NAMES for undegraded output")
            if self.strict:
                raise ValueError(msg)
            warns.append(msg)
        raw_last = window[-1]
        sig = None
        if self.signals is not None:
            sig = self.signals.predict_raw(raw_last[None, :].astype(np.float32))[0]
        out_signals = None
        if sig is not None:
            out_signals = {HORIZON_NAMES[j]: {"down": float(sig[3 * j]), "flat": float(sig[3 * j + 1]), "up": float(sig[3 * j + 2])} for j in range(4)}
        z = float(np.clip(s["inventory_norm"], -1, 1))
        if self.actor is None:                                  # rule_ltiic kind: tuned LTIIC on calibrated signals
            from ai_models.models.experts import ltiic_actions
            raw = {"mid": np.array([s["mid"]]), "z_norm": np.array([z]), "p_up_1m": np.array([sig[5] if sig is not None else 0.0]),
                   "p_down_1m": np.array([sig[3] if sig is not None else 0.0])}
            act = ltiic_actions(raw, self.expert["ltiic"], self.env, self.tick)
        else:
            with torch.inference_mode():
                xs = np.clip((window - self.mean) / self.std, -self.clip, self.clip).astype(np.float32)
                emb, _ = self.encoder(torch.from_numpy(xs[None]))
            obs = np.zeros((1, self.actor.fusion.obs_dim), np.float32)
            E = self.actor.fusion.E
            obs[0, :E] = emb[0].numpy()
            if self.use_signals and sig is not None:
                obs[0, E:E + 12] = sig
            obs[0, E + 12:E + 17] = self._news_vec(s, state)
            k = E + 17
            obs[0, k], obs[0, k + 1] = z, 1.0
            obs[0, k + 2:k + 6] = self._priv
            obs[0, k + 6:k + 8] = self._prev_act
            from ai_models.models.policy_io import deterministic_action
            act = deterministic_action(self.actor, self.algo, obs)
        q = decode(act, np.array([s["mid"]]), np.array([z * self.env["max_inventory"]]), self.env, self.tick)
        self._prev_act = np.clip(np.asarray(act, np.float32).reshape(-1)[:2], -1.0, 1.0)
        vol = self.env["volume_per_side_frac"] * self.env["max_inventory"]
        self._priv = (np.array([q["sb1"][0], q["sb2"][0], q["sa1"][0], q["sa2"][0]]) / vol).astype(np.float32)
        res = {"center_bp": float(q["center_bp"][0]), "half_spread_bp": float(q["half_spread_bp"][0]),
               "bid_split": float(q["bid_split"][0]), "ask_split": float(q["ask_split"][0]),
               "bid_enabled": bool(q["bid_enabled"][0]), "ask_enabled": bool(q["ask_enabled"][0])}
        res["degraded"] = degraded
        res["feature_schema_hash"] = self.schema_hash
        if out_signals is not None:
            res["signals"] = out_signals
        if warns:
            res["warnings"] = warns
        return res
