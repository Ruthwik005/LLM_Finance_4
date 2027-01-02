"""Shared constants, config loading, paths, seeding, hashing. No heavy imports at module level."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any

PKG_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PKG_ROOT.parent
STORAGE = Path(os.environ.get("AI_MODELS_STORAGE", PKG_ROOT / "storage"))

STEP_MS = 500
HORIZONS = [20, 120, 240, 600]            # steps = 10 s, 1 min, 2 min, 5 min
HORIZON_NAMES = ["10s", "1m", "2m", "5m"]
N_CLASSES = 3                              # 0 = down, 1 = flat, 2 = up

N_LEVELS = 5                               # order-book levels stored per side (Bybit ob500 -> top 5 at bucket end)
DEPTH_BANDS_BP = [0.5, 1, 2, 5]            # cumulative depth bands around mid (full 500-level book)

# Fixed Bybit 5-level book + trades feature schema. Order matters and is append-only: the names are hashed into the
# scaler, every checkpoint and the serving window (feature_hash), so an old model fails loudly on a schema change.
# First 25 = original L1 + trades features (unchanged); last 20 = depth / order-flow features.
FEATURE_NAMES = [
    "spread_bp",
    "ret_1_bp", "ret_5_bp", "ret_20_bp", "ret_120_bp", "ret_600_bp", "ret_1200_bp",
    "micro_minus_mid_bp", "imbalance",
    "flow_imb_5", "flow_imb_20", "flow_imb_120",
    "log_vol_5", "log_vol_20", "log_vol_120",
    "rvol_20_bp", "rvol_120_bp", "rvol_600_bp", "rvol_1200_bp",
    "tod_sin", "tod_cos",
    "log_quote_upd_20", "log_trade_n_20", "last_minus_mid_bp", "spread_bp_mean_120",
    # --- depth features (5 levels + full-book bands + order-flow imbalance) ---
    "imb_l2", "imb_l3", "imb_l4", "imb_l5", "cum_imb_3", "cum_imb_5",
    "wmid_minus_mid_bp", "bid_slope", "ask_slope",
    "dep_imb_05bp", "dep_imb_1bp", "dep_imb_2bp", "dep_imb_5bp",
    "ofi_l1_5", "ofi_l1_20", "ofi_l5_5", "ofi_l5_20",
    "bid_dist_l5_bp", "ask_dist_l5_bp", "log_dep_2bp_total",
]
F = len(FEATURE_NAMES)

OBS_MARKET = 64      # encoder embedding
OBS_SIGNALS = 12     # 4 horizons x 3 classes
OBS_NEWS = 5
OBS_PRIVATE = 8
OBS_DIM = OBS_MARKET + OBS_SIGNALS + OBS_NEWS + OBS_PRIVATE  # 89

_LVL = range(2, N_LEVELS + 1)
DEPTH_COLUMNS = [f"{s}_dep_{b}" for s in ("bid", "ask") for b in ("05bp", "1bp", "2bp", "5bp")]
# bid_px/bid_qty/ask_px/ask_qty are LEVEL 1 (env, rules, backend rely on that); levels 2..5 and depth/OFI are appended.
REPLAY_COLUMNS = [
    "ts_ms", "bid_px", "bid_qty", "ask_px", "ask_qty", "mid", "spread", "microprice", "stale_ms",
    "n_quote_updates", "trade_n", "trade_vol", "trade_buy_vol", "trade_sell_vol", "last_px", "vwap",
    "gap_flag", "trade_min_px", "trade_max_px",
    *[f"bid_px{i}" for i in _LVL], *[f"bid_qty{i}" for i in _LVL],
    *[f"ask_px{i}" for i in _LVL], *[f"ask_qty{i}" for i in _LVL],
    *DEPTH_COLUMNS, "ofi_l1", "ofi_l5",
]


def deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _resolve_cfg_path(p: str) -> Path:
    q = Path(p)
    if q.exists():
        return q
    for cand in (PKG_ROOT / "configs" / p, PKG_ROOT / "configs" / (p + ".yaml"), REPO_ROOT / p):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"config not found: {p}")


def load_config(files: list[str] | None = None, overrides: list[str] | None = None) -> dict:
    """Deep-merge btc_bybit_default.yaml <- files... <- key=value overrides (dotted keys, YAML-parsed values)."""
    import yaml
    cfg: dict = {}
    for f in ["btc_bybit_default.yaml"] + list(files or []):
        p = _resolve_cfg_path(f)
        if p.name == "btc_bybit_default.yaml" and cfg:
            continue
        with open(p) as fh:
            cfg = deep_merge(cfg, yaml.safe_load(fh) or {})
    for ov in overrides or []:
        key, _, val = ov.partition("=")
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(val)
    return cfg


def add_common_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--config", nargs="*", default=[], help="YAML files merged over btc_bybit_default.yaml")
    ap.add_argument("--set", dest="overrides", action="append", default=[], help="dotted override, e.g. policy.steps=5000")
    ap.add_argument("--run-dir", default=None, help="run directory (default storage/runs/<run_name>)")


def config_from_args(args) -> dict:
    cfg = load_config(args.config, args.overrides)
    if getattr(args, "run_dir", None):
        cfg["_run_dir"] = str(Path(args.run_dir).resolve())
    return cfg


def run_dir(cfg: dict, *sub: str, create: bool = True) -> Path:
    base = Path(cfg.get("_run_dir") or (STORAGE / "runs" / cfg["run_name"]))
    p = base.joinpath(*sub)
    if create:
        p.mkdir(parents=True, exist_ok=True)
    return p


def storage_path(rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else STORAGE / rel


def seed_everything(seed: int) -> None:
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def n_threads(cfg: dict | None = None) -> int:
    n = int((cfg or {}).get("threads", 0) or 0)
    return n if n > 0 else max(1, min(8, (os.cpu_count() or 2)))


def set_threads(cfg: dict | None = None, n: int | None = None) -> int:
    n = n or n_threads(cfg)
    os.environ.setdefault("OMP_NUM_THREADS", str(n))
    try:
        import torch
        torch.set_num_threads(n)
    except ImportError:
        pass
    return n


def stable_hash(obj: Any, n: int = 12) -> str:
    s = json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha256(s.encode()).hexdigest()[:n]


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def check_scaler(fdir) -> dict:
    """Load <fdir>/scaler.json and assert it matches the current FEATURE_NAMES / F (stale features fail loudly)."""
    sc = read_json(Path(fdir) / "scaler.json")
    assert sc["feature_names"] == list(FEATURE_NAMES), "scaler feature_names != FEATURE_NAMES: rebuild features"
    assert len(sc["mean"]) == len(sc["std"]) == len(FEATURE_NAMES), "scaler length != F: rebuild features"
    return sc


def feature_hash() -> str:
    return stable_hash({"names": FEATURE_NAMES, "horizons": HORIZONS})


def write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    with open(path) as fh:
        return json.load(fh)


def get_device(cfg: dict | None = None):
    import torch
    want = (cfg or {}).get("device", "auto")
    if want == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(want)


def import_lightgbm():
    """Import lightgbm. On macOS the wheel needs libomp (`brew install libomp`); if missing, fall back to the copy shipped with torch."""
    try:
        import lightgbm
        return lightgbm
    except OSError as e:
        if "libomp" not in str(e):
            raise
        import ctypes
        import importlib.util
        spec = importlib.util.find_spec("torch")
        if spec and spec.submodule_search_locations:
            p = Path(list(spec.submodule_search_locations)[0]) / "lib" / "libomp.dylib"
            if p.exists():
                ctypes.CDLL(str(p), mode=ctypes.RTLD_GLOBAL)
                import lightgbm
                return lightgbm
        raise OSError("LightGBM needs OpenMP: run `brew install libomp` (macOS) or `apt-get install libgomp1` (Linux)") from e
