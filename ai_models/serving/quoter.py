"""Strict, stateless serving of exported Quoteo models."""
from __future__ import annotations

import json
import math
from ai_models.quoteo_train import feature_hash, file_sha256
from pathlib import Path

import numpy as np

from ai_models.quoteo_train import F, FEATURE_NAMES, HORIZON_NAMES, stable_hash, decode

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
        if (not self.version or self.cfg.get("version") != self.version
                or self.card["feature_names"] != list(FEATURE_NAMES)
                or self.card["data"]["feature_hash"] != feature_hash()
                or self.cfg["horizons"] != list(HORIZON_NAMES)):
            raise ValueError("model version/schema mismatch, re-export with current exporter")
        expected = {f.name for f in d.iterdir() if f.is_file() and f.name != "model_card.json"
                    and (f.suffix in (".pt", ".txt") or f.name in ("expert.json", "calib.json", "serving_config.json"))}
        if set(self.card["files"]) != expected or set(self.card["sha256"]) != expected:
            raise ValueError("export manifest mismatch")
        for filename in self.card["files"]:
            if file_sha256(d / filename) != self.card["sha256"][filename]:
                raise ValueError("model file mismatch: " + filename)
        if torch_threads:
            torch.set_num_threads(torch_threads)
        sc = self.cfg["scaler"]
        self.mean, self.std = np.asarray(sc["mean"], np.float64), np.asarray(sc["std"], np.float64)
        self.clip = float(sc["clip"])
        if (self.mean.shape != (F,) or self.std.shape != (F,) or not np.isfinite([self.mean, self.std]).all()
                or np.any(self.std <= 0) or not 0 < self.clip < math.inf):
            raise ValueError(f"scaler length {len(self.mean)} != F={len(FEATURE_NAMES)}")
        if sc.get("feature_names") is not None and list(sc["feature_names"]) != list(FEATURE_NAMES):
            raise ValueError("scaler feature_names != FEATURE_NAMES")
        self.L = int(self.cfg["encoder"]["seq_len"])
        if not 1 <= self.L <= 512:
            raise ValueError("invalid sequence length")
        self.env = self.cfg["env"]
        self.tick = float(self.cfg["tick_size"])
        self.use_signals, self.use_news = bool(self.cfg["use_signals"]), bool(self.cfg["use_news"])
        self.model_feature_names = self.cfg["feature_names"]
        self.schema_hash = schema_hash(FEATURE_NAMES)
        model_hash = self.cfg["feature_schema_hash"]
        if self.model_feature_names != list(FEATURE_NAMES) or model_hash != self.schema_hash:
            raise ValueError(f"feature schema mismatch: model {model_hash} ({len(self.model_feature_names)} features) vs code {self.schema_hash} "
                             f"({len(FEATURE_NAMES)} features); retrain/re-export the model with the current FEATURE_NAMES")
        from ai_models.quoteo_train import SignalModel
        self.signals = SignalModel(d, n_jobs=1) if (d / "lgbm_H20.txt").exists() else None
        self.encoder = self.actor = None
        self.expert = json.loads((d / "expert.json").read_text()) if (d / "expert.json").exists() else None
        if (d / "policy.pt").exists():
            from ai_models.quoteo_train import build_encoder, load_actor
            ck = torch.load(d / "encoder.pt", map_location="cpu", weights_only=False)
            if ck["encoder_cfg"]["seq_len"] != self.L:
                raise ValueError("encoder sequence mismatch")
            self.encoder = build_encoder(ck["encoder_cfg"])
            self.encoder.load_state_dict(ck["state"])
            self.encoder.eval()
            self.actor, pck = load_actor(d / "policy.pt")
            self.algo = pck["arch"]["algo"]
            if (self.algo != self.cfg["algo"] or pck["arch"]["sig_off"] == self.use_signals
                    or pck["arch"]["news_off"] == self.use_news):
                raise ValueError("actor architecture mismatch")
        elif self.expert is None:
            raise ValueError("model dir has neither policy.pt nor expert.json")
        self.news_scaler = self.cfg.get("news_scaler")
        if self.signals is None and (self.use_signals or self.actor is None):
            raise ValueError("missing signal models")
        if self.actor is not None and self.use_news:
            for key in ("mean", "std"):
                a = np.asarray(self.news_scaler[key])
                if a.shape != (5,) or not np.isfinite(a).all() or (key == "std" and np.any(a <= 0)):
                    raise ValueError("invalid news scaler")

    def reset(self):
        """Private state is supplied by the writer, so discarded calls have no side effects."""

    def _window(self, state):
        x = np.asarray(state.get("window"), dtype=np.float64)
        ts = np.asarray(state.get("window_ts_ms"))
        if (state.get("feature_names") != list(FEATURE_NAMES) or x.shape != (self.L, F)
                or not np.isfinite(x).all() or state.get("degraded")):
            raise ValueError("invalid market window or feature order")
        if (ts.shape != (self.L,) or ts.dtype.kind != "i" or ts[0] <= 0 or ts[0] % 500
                or np.any(np.diff(ts) != 500) or ts[-1] != state.get("ts_ms")):
            raise ValueError("invalid market timestamps")
        return x

    def _news_vec(self, state):
        if not self.use_news or state["news_on"] == 0:
            return np.zeros(5, np.float32)
        raw = np.array([state[k] for k in ("news_score", "news_count_30m", "news_mins_since_last",
                                           "has_news", "news_max_abs")], dtype=float)
        if raw.shape != (5,) or not np.isfinite(raw).all() or state["news_on"] != 1:
            raise ValueError("invalid news features")
        return ((raw - self.news_scaler["mean"]) / self.news_scaler["std"]).astype(np.float32)

    def predict(self, state: dict) -> dict:
        if not isinstance(state, dict):
            raise ValueError("state must be a dict")
        torch = self._torch
        window = self._window(state)
        s = state
        if (_f(s.get("mid")) is None or s["mid"] <= 0 or _f(s.get("inventory_norm")) is None
                or abs(s["inventory_norm"]) > 1 or _f(s.get("cash_norm")) is None):
            raise ValueError("invalid private state or mid")
        raw_last = window[-1]
        sig = None
        if self.signals is not None:
            sig = self.signals.predict_raw(raw_last[None, :].astype(np.float32))[0]
        out_signals = None
        if sig is not None:
            if (sig.shape != (12,) or not np.isfinite(sig).all() or (sig < 0).any()
                    or not np.allclose(sig.reshape(4, 3).sum(1), 1, atol=1e-5)):
                raise ValueError("invalid calibrated signals")
            out_signals = {HORIZON_NAMES[j]: {"down": float(sig[3 * j]), "flat": float(sig[3 * j + 1]), "up": float(sig[3 * j + 2])} for j in range(4)}
        z = float(np.clip(s["inventory_norm"], -1, 1))
        if self.actor is None:                                  # rule_ltiic kind: tuned LTIIC on calibrated signals
            from ai_models.quoteo_train import ltiic_actions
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
            obs[0, E + 12:E + 17] = self._news_vec(state)
            k = E + 17
            obs[0, k], obs[0, k + 1] = z, 1.0
            private = np.asarray(state["previous_quote"], dtype=float)
            if private.shape != (6,) or not np.isfinite(private).all() or np.any(abs(private) > 1):
                raise ValueError("invalid previous quote")
            obs[0, k + 2:k + 8] = private
            if not np.isfinite(obs).all():
                raise ValueError("invalid actor observation")
            from ai_models.quoteo_train import deterministic_action
            act = deterministic_action(self.actor, self.algo, obs)
        q = decode(act, np.array([s["mid"]]), np.array([z * self.env["max_inventory"]]), self.env, self.tick)
        prev_act = np.clip(np.asarray(act, np.float32).reshape(-1)[:2], -1.0, 1.0)
        vol = self.env["volume_per_side_frac"] * self.env["max_inventory"]
        priv = (np.array([q["sb1"][0], q["sb2"][0], q["sa1"][0], q["sa2"][0]]) / vol).astype(np.float32)
        res = {"center_bp": float(q["center_bp"][0]), "half_spread_bp": float(q["half_spread_bp"][0]),
               "bid_split": float(q["bid_split"][0]), "ask_split": float(q["ask_split"][0]),
               "bid_enabled": bool(q["bid_enabled"][0]), "ask_enabled": bool(q["ask_enabled"][0])}
        res["degraded"] = False
        res["private"] = [*priv.tolist(), *prev_act.tolist()]
        res["feature_schema_hash"] = self.schema_hash
        if out_signals is not None:
            res["signals"] = out_signals
        return res
