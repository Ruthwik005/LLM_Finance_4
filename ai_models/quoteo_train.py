#!/usr/bin/env python3
"""quoteo_train.py - ALL model-training code of Quoteo in ONE resumable file.

WHAT IT IS
  Data download/conversion (Bybit BTCUSDT order book + trades), feature/label building, LightGBM trend signals, the market encoder
  (TCN + multi-head attention), FinBERT news scoring, the SAC+BC / TD3+BC market-making policies, the experiment ladder, the fee sweep
  and the evaluation/gate code. Every stage can be stopped at ANY time and started again with the SAME command: it continues from the
  last saved checkpoint (atomic writes: .tmp then rename; the last 2 checkpoints + the best one are kept).
  NOT in this file (they stay separate): export-to-app (ai_models/export) and serving (ai_models/serving). This file only WRITES the layout those
  read: <run>/features/scaler.json, <run>/signals/{lgbm_H*.txt,calib.json,prior.json}, <run>/encoder/encoder.pt, <run>/policy_*/policy.pt,
  policy_meta.json, eval/expert_params.json, news/news_meta.json ... (same keys and hashes as the old per-module scripts).
  Serving/backend can import the light API without torch:  from ai_models.quoteo_train import compute_features, FEATURE_NAMES, F,
  feature_schema_hash, OBS_DIM, REPLAY_COLUMNS, HORIZONS, decode, ltiic_actions, SignalModel, build_encoder, load_actor, deterministic_action
  (numpy + pandas only at import time; torch / lightgbm / transformers / requests / orjson are imported inside the functions that need them).

WHICH MODELS ARE TRAINED (pretrained vs scratch)
  * FinBERT (ProsusAI/finbert, CC BY-NC-SA 4.0): the ONLY pretrained model. Used FROZEN (inference only) to score headlines.
  * LightGBM x4 horizons (10 s, 1 min, 2 min, 5 min), market encoder (TCN+MHA, 64-d embedding + 4 aux heads), SAC+BC and TD3+BC policies
    (fusion MLP 256-128 + heads): all trained FROM SCRATCH on your data (random init).
  * `policy --mode finetune` = continue training a policy.pt (default: the scratch policy; lr x0.3, half the BC weight, half the steps).
    `--mode pretrained` = load a policy.pt, validate, evaluate, re-save (no training). `encoder --init-from enc.pt` fine-tunes an encoder.

HOW TO RUN IN GOOGLE COLAB (one notebook, one cell each; CPU runtime is fine, the networks are tiny - try GPU with --set policy.device=cuda)
  Cell 1 - mount Drive (checkpoints survive a disconnect) and get the code:
      from google.colab import drive; drive.mount('/content/drive')
      !git clone <YOUR_REPO_URL> /content/superdev-41        # or upload ai_models/quoteo_train.py to /content
  Cell 2 - dependencies (torch is preinstalled on Colab):
      !pip -q install pandas pyarrow scikit-learn lightgbm scipy pyyaml requests orjson transformers huggingface_hub
  Cell 3 - Hugging Face token for the gated news dataset (add a Colab Secret named HF_TOKEN, enable notebook access, accept the dataset
           terms once at https://huggingface.co/datasets/Brianferrell787/financial-news-multisource):
      import os; from google.colab import userdata; os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
  Cell 4 - smoke test first (synthetic data, ~2-3 min on a laptop CPU; Colab not measured):
      !python /content/superdev-41/ai_models/quoteo_train.py smoke --storage /content/storage_smoke --ckpt-dir /content/drive/MyDrive/quoteo/ckpt_smoke
  Cell 5 - the real run (everything; default preset bybit_3day = BTCUSDT 2023-06-01..2023-06-22):
      !python /content/superdev-41/ai_models/quoteo_train.py all \
          --storage /content/storage --ckpt-dir /content/drive/MyDrive/quoteo/ckpt --ladder E1,E2,E2p,E3,E4,E5 --ladder-seeds 0,1,2 \
          --ladder-multiseed E1,E4,E5 --fees 0,1,2
  or stage by stage:  ... quoteo_train.py data --delete-raw | news-download | features | audit | signals | news-score | encoder | policy ...
  Cell 6 - status at any time:  !python .../quoteo_train.py status --storage /content/storage --ckpt-dir /content/drive/MyDrive/quoteo/ckpt
  Storage note: /content/storage (local disk) is erased when Colab disconnects, the checkpoints on Drive are not. After a disconnect re-run
  cells 1-3 and the SAME cell-5 command: finished stages whose outputs are gone are cheap to rebuild (features ~seconds, signals ~1 min from
  the saved units), the converted replay days are re-downloaded only if missing; an interrupted encoder/policy continues from its Drive
  checkpoint. To keep the big arrays too, point --storage at Drive as well (slower I/O, several GB).
  Checkpoint size: the policy checkpoint holds the replay buffer (roughly 100-200 MB x2 on Drive); add --no-save-buffer to keep it small
  (on resume the buffer is refilled with expert rollouts, so the continuation is then not bit-identical).

HOW TO RUN ON A LAPTOP
      pip install numpy pandas pyarrow scikit-learn lightgbm torch scipy pyyaml requests orjson transformers huggingface_hub
      export HF_TOKEN=...            # or huggingface-cli login (your terminal only; never paste a token into a chat)
      python ai_models/quoteo_train.py smoke                       # synthetic end-to-end plumbing check
      python ai_models/quoteo_train.py all                         # real data, default preset, into ai_models/storage
      python -m ai_models.quoteo_train status                      # from the repo root the module form works too
  macOS: if `import lightgbm` fails with a libomp error run `brew install libomp` (the file also tries the copy shipped with torch).

STOP AND RESUME
  Stop with Ctrl-C / the Colab stop button / kill: the policy loop catches SIGINT/SIGTERM, writes a checkpoint at the next safe point and
  exits (code 130); a hard kill (SIGKILL, Colab disconnect) loses at most the work since the last checkpoint. Start the SAME command again:
      encoder   writes a checkpoint after EVERY epoch (model, AdamW, cosine scheduler, epoch, best val, patience counter, history, all RNG
                states) -> log line "resuming encoder from epoch 3/6"; early-stop state is preserved.
      policy    every policy.ckpt_every (default 5000, --ckpt-every) env-steps: actor, critics, targets, optimisers, log_alpha, step, best val,
                eval history, RNG + env state and the replay buffer (np.savez) -> "resuming policy 'policy_scratch' from step 30000/150000".
                scratch and finetune modes both resume.
      signals   PER UNIT, not mid-boosting: each (horizon, final-model) and each (horizon, OOF-fold) result is saved when finished and skipped on
                re-run (boosting is not chunked with init_model because that changes the bagging/early-stopping numerics; a unit is seconds
                to about a minute).
      features  per split; news-score per 20000-headline chunk (score cache); data per day (download .part + HTTP Range, converted days skipped);
      ladder    per (experiment, seed) result JSON; fee-sweep per fee; tune per grid point; embeddings per split.
  --fresh       ignore and delete the checkpoints/units/done-markers of the stage(s) you run and start over.
  Safety        every checkpoint stores a config hash and the feature-schema hash (+ the hash of the upstream features/scaler). If you changed the
                config/preset/--set values or rebuilt features, resuming is REFUSED with a message saying what differs - never a silent mix.
                Fix: restore the old config, or run that stage with --fresh.
  `status`      prints which stages are done and the checkpoint epoch/step of each stage (no torch needed).

STAGES  (python quoteo_train.py <stage> [flags]; common flags: --preset --config --set a.b=v --storage --ckpt-dir --run-dir --fresh --symbol --start --end)
  news-download  HF yahoo_finance_felixdrinkall shards -> storage/news/news.parquet (+ verify >= 20 headlines/day). Needs HF_TOKEN.  (--source synthetic)
  data           download (resumable) + convert Bybit ob500 + trades to the 500 ms replay store; --delete-raw, --backend-out DIR, --jobs N, --check
  synthetic      SYNTHETIC replay days + headlines for smoke runs                    audit     leakage / schema / coverage checks (exit 1 on errors)
  features       45 causal features, labels @ 10 s/1 m/2 m/5 m, train-only scaler   signals   4 LightGBM heads + out-of-fold signals + calibration
  news-score     FinBERT (frozen) score once, leak-free per-step news features + placebo     encoder   market encoder + embeddings
  tune           tune the LTIIC rule expert on VAL (the behaviour-cloning teacher)   policy    SAC+BC | TD3+BC; --algo sac|td3 --mode scratch|finetune
  evaluate       E0 rule experts + policies on TEST, both fill modes                 ladder    E1..E5 + E2p placebo, seeds (LADDER dict in this file)
  fee-sweep      re-evaluate at several maker fees                                   signal-report / gate   honesty report / dealer go-no-go
  all            every stage above in order, skipping finished ones (+ --ladder IDS, --fees LIST)      smoke   synthetic end to end
  status         what is done / which checkpoint exists
  Time per stage - measured on a LAPTOP CPU (Colab T4 NOT measured), preset bybit_3day (12/1/3/1/5 days):
      features ~5 s | signals ~1 min | encoder ~30 min (6 epochs x 150k windows) | each SAC policy, 150k env-steps ~4 min | ladder ~12 policy runs
      (plus one encoder per kind) | fee-sweep = evaluation only, minutes (not timed separately) | data: ~15 s/day to convert + ~100 MB book zip per day
      (README figures) | news-score: FinBERT on CPU depends on the number of headlines (not timed here) | smoke ~2-3 min.

DATA SIZE GUIDE  (what to take; how to change it: --start/--end and --set splits.train_days=.. splits.val_days=.. splits.test_days=.. splits.gap_days=..)
  * DEFAULT  BTCUSDT 2023-06-01..2023-06-22 = 12 train / 1 gap / 3 val / 1 gap / 5 test days = 22 days, about 2.07M train rows at 500 ms
    (12 x 172,800). One calm window: results are regime-dependent.
  * MINIMUM sensible: 7 days = 4 train / 0-1 gap / 1 val / 2 test  (`--preset bybit_sanity`: signals only, no news) - a smoke-level sanity pass, not a model.
  * More days improve stability of the scaler/thresholds/OOF signals and make val/test less noisy, with diminishing returns; it also scales the
    run time and the disk use. Use several regimes (calm + volatile) before believing any number; keep >= 5 test days for a daily Sharpe.
  * Measured with this code on real Bybit BTCUSDT (22 days), test split: signal balanced accuracy 10 s ~0.59 (inflated by the 0 bp 'flat'
    class), 1 min ~0.41, 2 min ~0.35, 5 min ~0.35 against 0.33 chance; the encoder gave no gain over a linear probe (val macro-F1 0.467 vs 0.463);
    the learned policy did not beat the tuned LTIIC rule, and all quoters lost money even at zero fees (fill rate 0.6-1%).

HONEST ACCURACY NOTE  (read this before training)
  "90% accuracy" is NOT a realistic target here. The labels are 3-class PRICE DIRECTION (down / flat / up) on noisy crypto, with thresholds fit on
  train; even the best published microstructure models are barely above chance at 1-5 minutes. More days or tuning may help modestly, but no amount
  of data will give 90%. A high score on the 'flat' class is not useful (at 10 s 'flat' is mostly a 0 bp move). Judge the models by
  log-loss vs the class prior (must be below it), balanced accuracy / macro-F1 vs the prior, directional AUC with block-bootstrap CI (stage
  signal-report), mark-outs (1 m / 5 m), adverse-selection ratio and EPnL vs the tuned LTIIC rule (stage evaluate), and the fee sweep. A result
  that looks too good (smooth equity, big win over the rules) is a leakage suspect, not a success.
  Fees: env.fee_bp defaults to 0 (maker-rebate assumption). Bybit linear-perp VIP0 is 2 bp maker / 5.5 bp taker - UNVERIFIED, check the current
  schedule; the fee-sweep stage evaluates at 0, 1, 2 bp.

CONFIG
  DEFAULT_CONFIG (= old btc_bybit_default.yaml + bybit_3day.yaml) and presets fast_smoke, bybit_3day (default), bybit_sanity, synthetic_skill are
  embedded below (PRESETS / LADDER); no other config file is needed. `--preset NAME`, `--config file.yaml` (deep-merge), `--set a.b=value`.
  Locations: --storage DIR (env QUOTEO_STORAGE; the old AI_MODELS_STORAGE is still read) holds replay/news/features/run outputs; --ckpt-dir DIR
  (env QUOTEO_CKPT_DIR, default <storage>/ckpt) holds the checkpoints, e.g. /content/drive/MyDrive/quoteo/ckpt on Colab.
  Threads: config `threads: 0` = min(8, cpus) (2 on a Colab CPU); `--jobs` (data conversion) defaults to min(cpus, 2); `policy.device` =
  inherit | auto | cpu | cuda (inherit = top-level `device`, auto = cuda if available).

OUTPUT LAYOUT  (<storage>/runs/<run_name>/ ; checkpoints in <ckpt-dir>/<run_name>/<stage-or-out-name>/)
  features/{features.json,scaler.json,<split>/...}  signals/{lgbm_H20|120|240|600.txt,calib.json,prior.json,signals_*.npy,signals_report.json}
  news/{news_*.npy,news_placebo_*.npy,news_meta.json}  encoder/{encoder.pt,encoder_report.json,embeddings_*.npy}  policy_scratch|finetune|pretrained/{policy.pt,
  policy_meta.json,train_log.csv}  eval/{expert_params.json,results.json,report.md,ladder_units/,signal_report.json,dealer_gate.json}  eval_fee<X>/  .done/
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import math
import os
import random
import shutil
import signal
import sys
import time
import warnings
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

__version__ = "1.0.0"

# =====================================================================================================================
# 1. CONSTANTS (import-light: numpy + pandas only; the backend imports these)
# =====================================================================================================================
PKG_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PKG_ROOT.parent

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
DAY_MS = 86_400_000
SIG_DIM, NEWS_DIM = 12, 5

STAGES = ["news-download", "data", "synthetic", "audit", "features", "signals", "news-score", "encoder", "tune", "policy",
          "evaluate", "ladder", "fee-sweep", "signal-report", "gate", "all", "smoke", "status"]


# =====================================================================================================================
# 2. LOCATIONS (storage + checkpoints), JSON / hashing helpers
# =====================================================================================================================
def _default_storage() -> Path:
    return Path(os.environ.get("QUOTEO_STORAGE") or os.environ.get("AI_MODELS_STORAGE") or (PKG_ROOT / "storage"))


STORAGE: Path = _default_storage()
CKPT_DIR: Path | None = Path(os.environ["QUOTEO_CKPT_DIR"]) if os.environ.get("QUOTEO_CKPT_DIR") else None


def set_locations(storage: str | Path | None = None, ckpt_dir: str | Path | None = None) -> None:
    """--storage DIR (env QUOTEO_STORAGE, old name AI_MODELS_STORAGE) and --ckpt-dir DIR (env QUOTEO_CKPT_DIR, default <storage>/ckpt)."""
    global STORAGE, CKPT_DIR
    if storage:
        STORAGE = Path(storage).expanduser()
    if ckpt_dir:
        CKPT_DIR = Path(ckpt_dir).expanduser()


def ckpt_root() -> Path:
    return CKPT_DIR if CKPT_DIR is not None else STORAGE / "ckpt"


def run_dir(cfg: dict, *sub: str, create: bool = True) -> Path:
    base = Path(cfg.get("_run_dir") or (STORAGE / "runs" / cfg["run_name"]))
    p = base.joinpath(*sub)
    if create:
        p.mkdir(parents=True, exist_ok=True)
    return p


def ckpt_path(cfg: dict, *sub: str, create: bool = False) -> Path:
    p = ckpt_root().joinpath(cfg["run_name"], *sub)
    if create:
        p.mkdir(parents=True, exist_ok=True)
    return p


def storage_path(rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else STORAGE / rel


def deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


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


def feature_hash() -> str:
    """Hash of the feature names AND horizons (written into scaler.json, encoder.pt, policy meta)."""
    return stable_hash({"names": FEATURE_NAMES, "horizons": HORIZONS})


def feature_schema_hash() -> str:
    """Hash of the feature names only: this is serving_config.json["feature_schema_hash"] / serving.quoter.schema_hash()."""
    return stable_hash(list(FEATURE_NAMES))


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


def check_scaler(fdir) -> dict:
    """Load <fdir>/scaler.json and assert it matches the current FEATURE_NAMES / F (stale features fail loudly)."""
    sc = read_json(Path(fdir) / "scaler.json")
    assert sc["feature_names"] == list(FEATURE_NAMES), "scaler feature_names != FEATURE_NAMES: rebuild features"
    assert len(sc["mean"]) == len(sc["std"]) == len(FEATURE_NAMES), "scaler length != F: rebuild features"
    return sc


def seed_everything(seed: int) -> None:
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


def log(msg: str) -> None:
    print(msg, flush=True)


# =====================================================================================================================
# 3. CONFIG: DEFAULT_CONFIG (= btc_bybit_default.yaml merged with bybit_3day.yaml) + named presets
# =====================================================================================================================
# BASE_CONFIG is the old btc_bybit_default.yaml. Every preset is merged OVER it (deep merge), exactly like the old YAML files were.
BASE_CONFIG: dict = {
    "run_name": "btc_bybit",
    "seed": 0,
    "threads": 0,                 # 0 = auto (min(8, cpus))
    "device": "auto",             # auto | cpu | cuda
    "data": {
        "symbol": "BTCUSDT", "instrument": "BTC", "tick_size": 0.1, "start": "2023-06-01", "end": "2023-07-30",
        "venue": "bybit", "levels": 5, "book_topic": "ob500",
        "raw_dir": "raw/bybit/linear",      # (informational; the data stage downloads to <storage>/raw/bybit unless --raw is given)
        "replay_dir": "replay",             # real data. Synthetic data uses replay_synthetic (never mixed)
        "synthetic": False,
        "synthetic_gen": {"hours_per_day": 24, "base_price": 27000.0, "seed": 0},
    },
    "splits": {"train_days": 35, "val_days": 10, "test_days": 13, "gap_days": 1},     # chronological with gap days between blocks
    "features": {"warmup_steps": 1200, "clip": 5.0},    # warm-up: 10-min vol needs 1200 rows; scaled features clipped to +-5
    "labels": {"flat_quantile": 0.3333},                # tau_H = train quantile of |r| so about 1/3 of train rows are "flat"
    "signals": {                                        # LightGBM, one model per horizon
        "n_estimators": 500, "learning_rate": 0.05, "num_leaves": 63, "max_depth": 6, "feature_fraction": 0.8,
        "early_stopping_rounds": 50, "train_stride": 4,     # every 4th step (rows are highly autocorrelated)
        "oof_folds": 5, "embargo_steps": 172800,            # 1 day purge/embargo around each OOF block
        "val_embargo_steps": 1200, "n_jobs": 0,             # 0 = auto
    },
    "encoder": {                                        # market encoder
        "kind": "tcn_mha",                              # tcn | tcn_mha | transformer
        "seq_len": 64, "d_model": 64, "tcn_channels": 64, "tcn_layers": 4, "heads": 4, "dropout": 0.1, "embed_dim": 64,
        "epochs": 15, "batch_size": 256, "lr": 0.001, "weight_decay": 0.01, "patience": 4, "grad_clip": 1.0,
        "train_stride": 4, "max_train_windows": 400000,     # cap per epoch (random subset of rows each epoch)
        "max_val_windows": 100000,
        "train_frac_of_train": 0.6,                     # encoder trains on first 60% of train rows; the policy on the last 40% (leakage guard)
        "embargo_steps": 1200,
    },
    "news": {
        "enabled": True,                    # REQUIRED branch: HF yahoo_finance_felixdrinkall, MARKET-WIDE stock sentiment (NOT ticker-matched to crypto)
        "scope": "market_wide", "matched": False,
        "source": "hf:Brianferrell787/financial-news-multisource/yahoo_finance_felixdrinkall",
        "path": "news/news.parquet",        # relative to storage/; written by the news-download stage
        "placebo_seed": 0,                  # seed of the score-shuffle placebo (news_placebo_*.npy)
        "backend": "finbert",               # finbert | lexicon (lexicon = tiny stub for smoke runs, NOT FinBERT)
        "delay_s": 60, "decay_halflife_min": 30, "batch_size": 32, "max_tokens": 64,
    },
    "env": {                                # market-making env, all prices in bp of mid
        "episode_steps": 3600,              # 30 min
        "warmup_steps": 1500,
        "latency_steps": 1,                 # quotes go live 1 step (500 ms) after the decision
        "fill_mode": "snapshot_approx",     # snapshot_approx | conservative | dealer_flow | queue_aware (HEURISTIC queue model; no order ids exist)
        "queue_cancel_frac": 0.3,           # queue_aware only: assumed share of displayed size ahead of us that cancels; sweep (0, 0.3, 0.6)
        "max_inventory": 4.0,               # Zmax in base units (BTC)
        "inv_threshold_frac": 0.4,          # Z_thr = 0.4 Zmax: one-sided quoting beyond this
        "volume_per_side_frac": 0.2,        # total quoted size per side = 0.2 Zmax
        "n_ref": 100000.0,                  # reference notional for bp rewards
        "max_offset_bp": 2.0, "max_spread_bp": 10.0,
        "min_spread_bp": 0.5,               # also at least 1 tick
        "level2_gap_bp": 0.5,               # level 2 is max(1 tick, 0.5 bp) further than level 1
        # fee_bp: charged on filled notional, bp. Bybit linear perp VIP0 maker 2.0, taker 5.5 (UNVERIFIED, check the current fee schedule);
        # 0 assumes a maker-rebate programme. Always run a fee sensitivity at 0, 1, 2 bp (stage fee-sweep).
        "fee_bp": 0.0,
        "reward_mode": "mtm",               # mtm = delta mark-to-market - fees - penalties | markout = fills revalued at mid(t+markout_steps)
        "markout_steps": 20,
        "inv_penalty_bp": 0.05,             # eta: bp of N_ref per step when |z| > Z_thr, scaled by |z|/Zmax
        "churn_penalty": 0.002,             # kappa: per bp of quote movement between steps
        "conservative_fill_share": 0.5,
        "dealer_flow": {                    # synthetic user-flow simulator: informed users use the future BY CONSTRUCTION
            "arrival_per_step": 0.6, "size_lognormal_mu": -1.6, "size_lognormal_sigma": 1.0, "informed_frac": 0.3,
            "informed_accuracy": 0.55, "price_sensitivity_bp": 5.0,
        },
    },
    "policy": {
        "device": "inherit",                # inherit (= top-level device) | auto | cpu | cuda. Colab: try cpu vs cuda, the MLPs are tiny
        "algo": "sac",                      # sac | td3
        "steps": 200000, "n_envs": 16, "batch_size": 256, "buffer_size": 200000, "learning_starts": 5000,
        "lr": 0.0003, "gamma": 0.99, "tau": 0.005,
        "hidden": [256, 128],               # fusion MLP (obs -> 256 -> 128) then heads
        "utd": 1.0,                         # gradient updates per environment transition
        "target_entropy": -4.0,
        "init_alpha": 0.1,                  # SAC initial entropy coefficient (alpha = 1 swamps bp-scale rewards)
        "reward_scale": "auto",             # auto = 1/std(reward) measured on the expert warm-up rollouts; applied to buffer rewards only
        "grad_clip": 5.0,
        "policy_noise": 0.2, "noise_clip": 0.5, "policy_delay": 2, "explore_noise": 0.1,     # TD3
        "bc": {"lambda0": 2.5,              # TD3+BC-style normalised weight
               "decay_frac": 0.3,           # decays linearly to 0 at 30% of steps
               "expert_buffer_frac": 0.1,   # share of each batch drawn from expert rollouts
               "expert_steps": 20000},
        "mask_prob": 0.1,                   # modality masking of signals / news blocks during training
        "use_signals": True,
        "use_news": True,                   # news is part of the main model (market-wide sentiment); E2p is its placebo
        "eval_every": 10000, "eval_episodes": 16,
        "checkpoint_every": 10000,          # (old key, unused by quoteo_train)
        "ckpt_every": 5000,                 # RESUME checkpoint cadence in env-steps (actor/critics/optimisers/replay buffer/RNG)
        "expert": {"a": 1.0, "b": -1.5, "c": 0.5, "d": 0.4, "signal_threshold": 0.55},   # LTIIC expert; tuned by the `tune` stage then frozen
    },
    "evaluate": {
        "episodes": 32, "seeds": 3, "dealer_gate_seeds": 10,
        "tune_grid": {"a": [0.5, 1.0, 1.5, 2.0, 3.0], "b": [-4.0, -2.0, -1.0, 0.0], "c": [0.0, 0.5, 1.0, 2.0], "d": [0.4, 0.7]},
    },
}

PRESETS: dict[str, dict] = {
    # BTCUSDT 2023-06-01..2023-06-22 = 12 train / 1 gap / 3 val / 1 gap / 5 test days (one calm window: regime-dependence warning)
    "bybit_3day": {
        "run_name": "bybit_3day",
        "data": {"symbol": "BTCUSDT", "start": "2023-06-01", "end": "2023-06-22"},
        "splits": {"train_days": 12, "val_days": 3, "test_days": 5, "gap_days": 1},
        "signals": {"train_stride": 4, "oof_folds": 3, "embargo_steps": 172800},
        "encoder": {"max_train_windows": 150000, "max_val_windows": 50000, "epochs": 6, "patience": 2},
        "policy": {"steps": 150000, "utd": 0.25, "buffer_size": 150000, "eval_every": 25000, "checkpoint_every": 25000},
    },
    # Seconds-to-minutes SMOKE run on SYNTHETIC data. Produces a clearly labelled "smoke" model, never a real one.
    "fast_smoke": {
        "run_name": "smoke",
        "data": {"symbol": "BTCUSDT", "start": "2023-06-01", "end": "2023-06-12", "replay_dir": "replay_synthetic", "synthetic": True,
                 "synthetic_gen": {"hours_per_day": 3, "base_price": 27000.0, "seed": 0}},
        "splits": {"train_days": 6, "val_days": 3, "test_days": 1, "gap_days": 1},
        "signals": {"n_estimators": 120, "num_leaves": 31, "early_stopping_rounds": 20, "train_stride": 3, "oof_folds": 3,
                    "embargo_steps": 1200, "val_embargo_steps": 700},
        "encoder": {"seq_len": 32, "tcn_channels": 32, "d_model": 32, "tcn_layers": 3, "epochs": 3, "batch_size": 256,
                    "train_stride": 4, "max_train_windows": 40000, "max_val_windows": 15000, "embargo_steps": 700},
        "news": {"enabled": True, "scope": "market_wide", "matched": False, "backend": "lexicon", "source": "synthetic",
                 "path": "news/synthetic_news.parquet"},    # SYNTHETIC headlines + lexicon STUB (not FinBERT)
        "env": {"episode_steps": 400, "warmup_steps": 1500},
        "policy": {"use_news": True, "steps": 3000, "n_envs": 8, "buffer_size": 50000, "learning_starts": 600, "batch_size": 128,
                   "eval_every": 1000, "eval_episodes": 8, "checkpoint_every": 1000, "ckpt_every": 1000, "bc": {"expert_steps": 1500}},
        "evaluate": {"episodes": 8, "seeds": 2, "dealer_gate_seeds": 3},
    },
    # Bybit sanity pass (not a training recipe): 5 consecutive real days, LightGBM signals only, no news.
    "bybit_sanity": {
        "run_name": "bybit_sanity",
        "data": {"symbol": "BTCUSDT", "instrument": "BTC", "tick_size": 0.1, "start": "2023-06-01", "end": "2023-06-07",
                 "replay_dir": "replay", "synthetic": False},
        "splits": {"train_days": 4, "val_days": 1, "test_days": 2, "gap_days": 0},
        "signals": {"n_estimators": 300, "num_leaves": 31, "max_depth": 6, "early_stopping_rounds": 30, "train_stride": 4,
                    "oof_folds": 3, "embargo_steps": 1200, "val_embargo_steps": 1200},
        "news": {"enabled": False, "scope": "none"},
        "policy": {"use_news": False},
    },
    # SYNTHETIC "does a correct pipeline learn?" run (about 15-25 min on a laptop CPU). Says NOTHING about real markets.
    "synthetic_skill": {
        "run_name": "synth_skill",
        "data": {"symbol": "BTCUSDT", "start": "2023-06-01", "end": "2023-06-24", "replay_dir": "replay_synthetic_skill", "synthetic": True,
                 "synthetic_gen": {"hours_per_day": 6, "base_price": 27000.0, "seed": 1}},
        "splits": {"train_days": 14, "val_days": 4, "test_days": 4, "gap_days": 1},
        "signals": {"n_estimators": 200, "num_leaves": 31, "early_stopping_rounds": 20, "train_stride": 4, "oof_folds": 4,
                    "embargo_steps": 1200, "val_embargo_steps": 700},
        "encoder": {"seq_len": 32, "tcn_channels": 32, "d_model": 32, "tcn_layers": 3, "epochs": 5, "batch_size": 256,
                    "train_stride": 4, "max_train_windows": 60000, "max_val_windows": 20000, "embargo_steps": 700},
        "news": {"enabled": False},
        "env": {"episode_steps": 600, "warmup_steps": 1500, "fee_bp": 0.2},
        "policy": {"use_news": False, "steps": 300000, "n_envs": 16, "buffer_size": 300000, "gamma": 0.95, "learning_starts": 2000,
                   "batch_size": 256, "utd": 0.25, "eval_every": 20000, "eval_episodes": 32, "checkpoint_every": 20000,
                   "bc": {"expert_steps": 6000, "floor_frac": 0.1}},
        "evaluate": {"episodes": 48, "seeds": 2, "dealer_gate_seeds": 4},
    },
}
DEFAULT_PRESET = "bybit_3day"
DEFAULT_CONFIG: dict = deep_merge(BASE_CONFIG, PRESETS[DEFAULT_PRESET])

# Experiment ladder E1..E5 + placebo (each entry = overrides over the config in use; E0 = rule experts, no training).
LADDER: dict[str, dict] = {
    "E1": {"desc": "IMM-lite: TD3+BC, LightGBM signals, TCN encoder (no attention)", "encoder": {"kind": "tcn"}, "policy": {"algo": "td3", "use_signals": True, "use_news": False}},
    "E1a": {"desc": "E1 without BC (RL only, no expert data)", "encoder": {"kind": "tcn"}, "policy": {"algo": "td3", "use_signals": True, "use_news": False, "bc": {"lambda0": 0.0, "expert_buffer_frac": 0.0}}},
    "E1b": {"desc": "E1 without signals", "encoder": {"kind": "tcn"}, "policy": {"algo": "td3", "use_signals": False, "use_news": False}},
    "E2": {"desc": "E1 + MARKET-WIDE news (real; the benefit claim is tested against E2p)", "encoder": {"kind": "tcn"}, "policy": {"algo": "td3", "use_signals": True, "use_news": True}},
    "E2p": {"desc": "E2 with news signs randomised (placebo: same arrival times, no information)", "encoder": {"kind": "tcn"}, "policy": {"algo": "td3", "use_signals": True, "use_news": True, "news_placebo": True}},
    "E3": {"desc": "E1 + feature-axis MHA encoder", "encoder": {"kind": "tcn_mha"}, "policy": {"algo": "td3", "use_signals": True, "use_news": False}},
    "E3b": {"desc": "E1 with Transformer time-pooled encoder", "encoder": {"kind": "transformer"}, "policy": {"algo": "td3", "use_signals": True, "use_news": False}},
    "SAC": {"desc": "SAC without demonstrations", "encoder": {"kind": "tcn"},
            "policy": {"algo": "sac", "use_signals": True, "use_news": False,
                       "bc": {"lambda0": 0., "expert_buffer_frac": 0.}}},
    "E4": {"desc": "E1 with SAC+BC instead of TD3+BC", "encoder": {"kind": "tcn"}, "policy": {"algo": "sac", "use_signals": True, "use_news": False}},
    "E5": {"desc": "E3 + E4 + market-wide news (final stack)", "encoder": {"kind": "tcn_mha"}, "policy": {"algo": "sac", "use_signals": True, "use_news": True}},
}


def _parse_value(s: str) -> Any:
    """YAML-style scalar/list parsing for --set values (PyYAML if installed, else json / literal_eval / plain string)."""
    try:
        import yaml
        return yaml.safe_load(s)
    except ImportError:
        pass
    for fn in (json.loads, ast.literal_eval):
        try:
            return fn(s)
        except Exception:  # noqa: BLE001
            continue
    return s


def _load_config_file(p: str) -> dict:
    q = Path(p)
    if not q.exists():
        name = q.name.removesuffix(".yaml").removesuffix(".yml")
        if name in PRESETS:                       # `--config fast_smoke.yaml` style still works: named presets
            return copy.deepcopy(PRESETS[name])
        raise FileNotFoundError(f"config file not found: {p}")
    txt = q.read_text()
    if q.suffix == ".json":
        return json.loads(txt)
    import yaml
    return yaml.safe_load(txt) or {}


def build_config(preset: str = DEFAULT_PRESET, files: list[str] | None = None, overrides: list[str] | None = None) -> dict:
    """BASE_CONFIG <- PRESETS[preset] <- --config files... <- --set a.b=value overrides (dotted keys, YAML-parsed values)."""
    if preset not in PRESETS:
        raise SystemExit(f"unknown preset {preset!r}; choose one of {sorted(PRESETS)}")
    cfg = deep_merge(BASE_CONFIG, PRESETS[preset])
    for f in files or []:
        cfg = deep_merge(cfg, _load_config_file(f))
    for ov in overrides or []:
        key, _, val = ov.partition("=")
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = _parse_value(val)
    return cfg

# =====================================================================================================================
# 4. RESUME INFRASTRUCTURE: atomic writes, rotating checkpoints (last 2 + best), RNG capture, stage-done markers, --fresh
# =====================================================================================================================
FRESH = False                      # --fresh: ignore (and delete) the checkpoints / unit results / done-markers of the stages that run
_FRESHENED: set[str] = set()


def _tmp(path: Path) -> Path:
    return path.with_name(path.name + ".tmp")


def atomic_torch_save(obj: Any, path: Path) -> None:
    """torch.save to <path>.tmp, fsync, then rename: a kill during the write never leaves a truncated checkpoint."""
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp(path)
    torch.save(obj, tmp)
    with open(tmp, "rb") as fh:
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def atomic_save_npz(path: Path, **arrays) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp(path)
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, path)


def atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp(path)
    with open(tmp, "wb") as fh:
        np.save(fh, arr)
    os.replace(tmp, path)


def clean_tmp(d: Path) -> None:
    """Remove half-written *.tmp files left by a killed run."""
    if d.exists():
        for p in d.rglob("*.tmp"):
            try:
                p.unlink()
            except OSError:
                pass


def require_match(meta: dict, expect: dict, where: Path, what: str) -> None:
    """A checkpoint / unit result must come from the same config + feature schema; never resume silently into a mismatch."""
    for k, v in expect.items():
        if k in meta and meta[k] != v:
            raise SystemExit(
                f"\nRESUME REFUSED: {what} at {where} was written with a different {k}\n"
                f"  checkpoint: {meta[k]}\n  this run  : {v}\n"
                f"  The config (or the feature schema / upstream data) changed since it was saved, so continuing would silently mix two runs.\n"
                f"  Either restore the original config/preset, or re-run with --fresh to discard this stage's checkpoints and start over.")


class CkptStore:
    """Rotating checkpoints in one directory.  ckpt_<idx>.pt (+ optional ckpt_<idx>.buf.npz) and a ckpt_<idx>.json sidecar.

    The sidecar is written LAST and is the commit marker: a file set without it (killed mid-write) is ignored and the previous
    checkpoint is used. Only after a new checkpoint is fully committed are older ones deleted (keep=2). `best.pt` is separate.
    The sidecars hold small metadata (epoch/step, config hash, schema hash) so `status` works without torch."""

    def __init__(self, d: Path, keep: int = 2):
        self.d, self.keep = Path(d), keep

    def indices(self) -> list[int]:
        if not self.d.exists():
            return []
        out = []
        for p in self.d.glob("ckpt_*.json"):
            try:
                i = int(p.stem.split("_")[1])
            except (IndexError, ValueError):
                continue
            if (self.d / f"ckpt_{i:09d}.pt").exists():
                out.append(i)
        return sorted(out)

    def path(self, idx: int, suffix: str = ".pt") -> Path:
        return self.d / f"ckpt_{idx:09d}{suffix}"

    def save(self, idx: int, payload: dict, meta: dict, buffer: dict | None = None) -> None:
        self.d.mkdir(parents=True, exist_ok=True)
        if buffer is not None:
            atomic_save_npz(self.path(idx, ".buf.npz"), **buffer)
        atomic_torch_save(payload, self.path(idx))
        write_json(self.path(idx, ".json"), {"idx": idx, "time": time.time(), "has_buffer": buffer is not None, **meta})
        for old in self.indices()[:-self.keep]:
            for p in self.d.glob(f"ckpt_{old:09d}.*"):
                p.unlink(missing_ok=True)

    def latest_meta(self) -> dict | None:
        ix = self.indices()
        if not ix:
            return None
        try:
            return read_json(self.path(ix[-1], ".json"))
        except Exception:  # noqa: BLE001
            return None

    def load_latest(self, expect: dict, what: str):
        """-> (payload, meta, idx) of the newest readable checkpoint, or None. Raises SystemExit on a config/schema mismatch."""
        import torch
        for i in reversed(self.indices()):
            try:
                meta = read_json(self.path(i, ".json"))
            except Exception:  # noqa: BLE001
                continue
            require_match(meta, expect, self.path(i), what)
            try:
                payload = torch.load(self.path(i), map_location="cpu", weights_only=False)
            except Exception as e:  # noqa: BLE001
                log(f"  WARNING: {self.path(i).name} is unreadable ({type(e).__name__}); trying the previous checkpoint")
                continue
            return payload, meta, i
        return None

    @property
    def best(self) -> Path:
        return self.d / "best.pt"

    def wipe(self) -> None:
        if self.d.exists():
            shutil.rmtree(self.d, ignore_errors=True)


def rng_capture(**gens: np.random.Generator) -> dict:
    """Python / numpy-global / torch(+cuda) RNG states plus the named numpy Generators (so a resumed run continues the same random stream)."""
    st: dict = {"py": random.getstate(), "np": np.random.get_state(), "gens": {k: g.bit_generator.state for k, g in gens.items()}}
    try:
        import torch
        st["torch"] = torch.get_rng_state()
        st["cuda"] = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    except ImportError:
        pass
    return st


def rng_restore(st: dict, **gens: np.random.Generator) -> None:
    random.setstate(st["py"])
    np.random.set_state(st["np"])
    for k, g in gens.items():
        if k in st["gens"]:
            g.bit_generator.state = st["gens"][k]
    if "torch" in st:
        import torch
        torch.set_rng_state(st["torch"].cpu())
        if st.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in st["cuda"]])


def done_file(cfg: dict, key: str) -> Path:
    return run_dir(cfg, ".done", create=False) / f"{key}.json"


def mark_done(cfg: dict, key: str, chash: str, info: dict | None = None) -> None:
    write_json(done_file(cfg, key), {"stage": key, "config_hash": chash, "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"), **(info or {})})


def is_done(cfg: dict, key: str, chash: str) -> bool:
    p = done_file(cfg, key)
    if not p.exists():
        return False
    try:
        return read_json(p).get("config_hash") == chash
    except Exception:  # noqa: BLE001
        return False


def fresh_stage(cfg: dict, key: str, ckpt_subdirs: list[str] | None = None, paths: list[Path] | None = None) -> None:
    """--fresh: once per process and stage key, delete the done-marker, the checkpoint directories and the named output paths."""
    if not FRESH or key in _FRESHENED:
        return
    _FRESHENED.add(key)
    done_file(cfg, key).unlink(missing_ok=True)
    for s in ckpt_subdirs or []:
        d = ckpt_path(cfg, s)
        if d.exists():
            log(f"--fresh: discarding checkpoints in {d}")
            shutil.rmtree(d, ignore_errors=True)
    for p in paths or []:
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        else:
            p.unlink(missing_ok=True)


class GracefulStop:
    """SIGINT/SIGTERM handler for the policy loop: sets a flag so the loop can write a checkpoint at a safe point and exit (second signal = hard exit)."""

    def __init__(self):
        self.flag = False
        self._old: dict = {}

    def _handler(self, signum, frame):
        if self.flag:
            raise KeyboardInterrupt
        self.flag = True
        log(f"\n[signal {signum}] stop requested: saving a checkpoint at the next safe point (send again to abort immediately)")

    def __enter__(self):
        try:
            for s in (signal.SIGINT, signal.SIGTERM):
                self._old[s] = signal.signal(s, self._handler)
        except ValueError:                                  # not the main thread
            pass
        return self

    def __exit__(self, *exc):
        for s, h in self._old.items():
            signal.signal(s, h)
        return False


def upstream_id(cfg: dict) -> dict:
    """Identity of the built features (config hash + scaler hash): every downstream stage hashes this into its own checkpoints."""
    p = run_dir(cfg, "features", create=False) / "features.json"
    if not p.exists():
        raise SystemExit(f"features not built ({p} missing). Run: python quoteo_train.py features")
    m = read_json(p)
    return {"features_config_hash": m["config_hash"], "scaler_hash": m["scaler_hash"], "feature_hash": m["feature_hash"]}


# =====================================================================================================================
# 5. REPLAY STORE HELPERS (500 ms parquet: <store>/<SYM>/<date>.parquet, ts_ms = bucket END, UTC)
# =====================================================================================================================
def date_range(start: str, end: str) -> list[str]:
    d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    return [(d0 + timedelta(days=i)).isoformat() for i in range((d1 - d0).days + 1)]


def day_start_ms(d: str) -> int:
    return int(datetime.fromisoformat(d).replace(tzinfo=timezone.utc).timestamp() * 1000)


def finalize_replay_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived columns + enforce dtypes/column order. `df` must hold ts_ms, bid/ask px/qty (level 1), levels 2..5,
    depth bands, ofi_l1/ofi_l5, n_quote_updates, trade_*, last_px, vwap, trade_min_px, trade_max_px, stale_ms, gap_flag
    (mid/spread/microprice are derived here from level 1)."""
    missing = [c for c in REPLAY_COLUMNS if c not in df.columns and c not in ("mid", "spread", "microprice")]
    if missing:
        raise KeyError(f"replay frame is missing columns: {missing}")
    df = df.copy()
    df["mid"] = (df["bid_px"] + df["ask_px"]) / 2.0
    df["spread"] = df["ask_px"] - df["bid_px"]
    tot = (df["bid_qty"] + df["ask_qty"]).replace(0, np.nan)
    df["microprice"] = ((df["bid_px"] * df["ask_qty"] + df["ask_px"] * df["bid_qty"]) / tot).fillna(df["mid"])
    df["last_px"] = df["last_px"].astype(float).ffill().fillna(df["mid"])
    df["vwap"] = df["vwap"].astype(float).fillna(df["last_px"])
    df = df[REPLAY_COLUMNS]
    df = df.astype({"ts_ms": "int64", "stale_ms": "int32", "n_quote_updates": "int16", "trade_n": "int32",
                    "gap_flag": "bool"})
    return df.reset_index(drop=True)


def write_day(df: pd.DataFrame, out_dir: Path, symbol: str, d: str, meta: dict | None = None) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq
    p = Path(out_dir) / symbol / f"{d}.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    md = dict(table.schema.metadata or {})
    md[b"quoteo_meta"] = json.dumps(meta or {}).encode()
    table = table.replace_schema_metadata(md)
    pq.write_table(table, p.with_suffix(".tmp"), compression="zstd")
    p.with_suffix(".tmp").replace(p)
    return p


def read_manifest(replay_dir: Path, symbol: str) -> dict:
    m = Path(replay_dir) / symbol / "MANIFEST.json"
    return json.loads(m.read_text()) if m.exists() else {}


def read_day_meta(path: Path) -> dict:
    import pyarrow.parquet as pq
    md = pq.read_schema(path).metadata or {}
    return json.loads(md.get(b"quoteo_meta", b"{}"))


def load_days(replay_dir: Path, symbol: str, dates: list[str], columns: list[str] | None = None) -> pd.DataFrame:
    frames = []
    for d in dates:
        p = Path(replay_dir) / symbol / f"{d}.parquet"
        if not p.exists():
            continue
        f = pd.read_parquet(p, columns=columns)
        f["day"] = d
        frames.append(f)
    if not frames:
        raise FileNotFoundError(f"no replay files for {symbol} in {replay_dir} ({dates[0]}..{dates[-1]})")
    return pd.concat(frames, ignore_index=True)


def is_synthetic_dir(replay_dir: Path, symbol: str) -> bool:
    m = Path(replay_dir) / symbol / "MANIFEST.json"
    if m.exists():
        return bool(json.loads(m.read_text()).get("synthetic", False))
    return False


# =====================================================================================================================
# 6. FEATURES: vectorised Bybit 5-level book + trades feature builder (F = len(FEATURE_NAMES)); strictly causal
# =====================================================================================================================
LEVEL_COLS = [f"{side}_{kind}{i}" for i in range(2, 6) for side in ("bid", "ask") for kind in ("px", "qty")]
DEPTH_COLS = LEVEL_COLS + [f"{side}_dep_{b}" for side in ("bid", "ask") for b in ("05bp", "1bp", "2bp", "5bp")] + ["ofi_l1", "ofi_l5"]
CONTEXT_ROWS = 1300   # history needed to continue features across files (max window is 1200)


def _rs(x: np.ndarray, w: int) -> np.ndarray:
    """Rolling sum over the last w rows (including t). Rows t < w-1 use the partial window."""
    bad = ~np.isfinite(x)
    if bad.any():                                      # one NaN would poison every later cumsum value
        warnings.warn(f"_rs: {int(bad.sum())} non-finite input value(s) set to 0 before the rolling cumsum", RuntimeWarning, stacklevel=2)
        x = np.where(bad, 0.0, x)
    c = np.cumsum(x, dtype=np.float64)
    out = c.copy()
    out[w:] = c[w:] - c[:-w]
    return out


def _lag(x: np.ndarray, k: int) -> np.ndarray:
    out = np.empty_like(x)
    out[:k] = x[0]
    out[k:] = x[:-k]
    return out


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a - b) / np.maximum(a + b, 1e-12)


def _depth_features(df: pd.DataFrame, mid: np.ndarray, bq1: np.ndarray, aq1: np.ndarray) -> dict[str, np.ndarray]:
    """The 20 Bybit depth features (levels 2-5, bp-band depth, OFI). Fails loudly when the replay lacks the columns (never zero-fills)."""
    miss = [c for c in DEPTH_COLS if c not in df.columns]
    if miss:
        raise KeyError(f"replay frame lacks depth columns {miss[:4]}... (regenerate replay with the Bybit converter / synthetic generator)")
    g = lambda c: df[c].to_numpy(np.float64)  # noqa: E731
    bp = {i: (g("bid_px") if i == 1 else g(f"bid_px{i}")) for i in range(1, 6)}
    ap = {i: (g("ask_px") if i == 1 else g(f"ask_px{i}")) for i in range(1, 6)}
    bq = {i: (bq1 if i == 1 else g(f"bid_qty{i}")) for i in range(1, 6)}
    aq = {i: (aq1 if i == 1 else g(f"ask_qty{i}")) for i in range(1, 6)}
    f: dict[str, np.ndarray] = {}
    for i in (2, 3, 4, 5):
        f[f"imb_l{i}"] = _ratio(bq[i], aq[i])
    for k in (3, 5):
        f[f"cum_imb_{k}"] = _ratio(sum(bq[i] for i in range(1, k + 1)), sum(aq[i] for i in range(1, k + 1)))
    tb, ta = sum(bq.values()), sum(aq.values())
    wmid = (sum(bp[i] * aq[i] for i in bp) + sum(ap[i] * bq[i] for i in ap)) / np.maximum(tb + ta, 1e-12)   # 5-level generalised microprice
    f["wmid_minus_mid_bp"] = (wmid - mid) / mid * 1e4

    def slope(px: dict, q: dict) -> np.ndarray:
        d = np.stack([np.abs(px[i] - mid) / mid * 1e4 for i in range(1, 6)], 1)
        y = np.log(np.maximum(np.cumsum(np.stack([q[i] for i in range(1, 6)], 1), axis=1), 1e-12))
        dc, yc = d - d.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
        var = (dc * dc).sum(1)
        sl = np.where(var > 1e-12, (dc * yc).sum(1) / np.maximum(var, 1e-12), 0.0)
        spacing = np.maximum(d[:, 4] - d[:, 0], 1e-6) / 4.0        # mean level spacing in bp (~ a few ticks): slope per LEVEL, not per bp
        return sl * spacing
    f["bid_slope"], f["ask_slope"] = slope(bp, bq), slope(ap, aq)
    for b in ("05bp", "1bp", "2bp", "5bp"):
        f[f"dep_imb_{b}"] = _ratio(g(f"bid_dep_{b}"), g(f"ask_dep_{b}"))
    d1 = _rs(bq1 + aq1, 120) / np.minimum(np.arange(len(mid)) + 1, 120)
    d5 = _rs(tb + ta, 120) / np.minimum(np.arange(len(mid)) + 1, 120)
    for w in (5, 20):
        f[f"ofi_l1_{w}"] = _rs(g("ofi_l1"), w) / np.maximum(d1, 1e-12)
        f[f"ofi_l5_{w}"] = _rs(g("ofi_l5"), w) / np.maximum(d5, 1e-12)
    f["bid_dist_l5_bp"] = (mid - bp[5]) / mid * 1e4
    f["ask_dist_l5_bp"] = (ap[5] - mid) / mid * 1e4
    f["log_dep_2bp_total"] = np.log1p(np.maximum(g("bid_dep_2bp") + g("ask_dep_2bp"), 0.0))
    return f


def compute_features(df: pd.DataFrame, warmup: int) -> tuple[np.ndarray, np.ndarray]:
    """ONE contiguous 500 ms segment (consecutive ts) -> (X float32 (N,F), valid bool (N,)). Row t uses data with ts <= t only.
    Used by training AND by the backend (feature parity)."""
    n = len(df)
    mid = df["mid"].to_numpy(np.float64)
    spread_bp = df["spread"].to_numpy(np.float64) / mid * 1e4
    bq, aq = df["bid_qty"].to_numpy(np.float64), df["ask_qty"].to_numpy(np.float64)
    imb = (bq - aq) / np.maximum(bq + aq, 1e-12)
    micro_bp = (df["microprice"].to_numpy(np.float64) - mid) / mid * 1e4
    buy, sell = df["trade_buy_vol"].to_numpy(np.float64), df["trade_sell_vol"].to_numpy(np.float64)
    tvol = df["trade_vol"].to_numpy(np.float64)
    r1 = np.zeros(n)
    r1[1:] = (mid[1:] / mid[:-1] - 1.0) * 1e4
    f: dict[str, np.ndarray] = {"spread_bp": spread_bp}
    for k in (1, 5, 20, 120, 600, 1200):
        f[f"ret_{k}_bp"] = (mid / _lag(mid, k) - 1.0) * 1e4
    f["micro_minus_mid_bp"] = micro_bp
    f["imbalance"] = imb
    for w in (5, 20, 120):
        b, s = _rs(buy, w), _rs(sell, w)
        f[f"flow_imb_{w}"] = (b - s) / np.maximum(b + s, 1e-12)
        f[f"log_vol_{w}"] = np.log1p(_rs(tvol, w))
    for w in (20, 120, 600, 1200):
        m1, m2 = _rs(r1, w) / w, _rs(r1 * r1, w) / w
        f[f"rvol_{w}_bp"] = np.sqrt(np.maximum(m2 - m1 * m1, 0.0))
    frac = (df["ts_ms"].to_numpy(np.int64) % 86_400_000) / 86_400_000.0
    f["tod_sin"], f["tod_cos"] = np.sin(2 * np.pi * frac), np.cos(2 * np.pi * frac)
    f["log_quote_upd_20"] = np.log1p(_rs(df["n_quote_updates"].to_numpy(np.float64), 20))
    f["log_trade_n_20"] = np.log1p(_rs(df["trade_n"].to_numpy(np.float64), 20))
    f["last_minus_mid_bp"] = (df["last_px"].to_numpy(np.float64) - mid) / mid * 1e4
    f["spread_bp_mean_120"] = _rs(spread_bp, 120) / 120.0
    f.update(_depth_features(df, mid, bq, aq))
    X = np.stack([f[name] for name in FEATURE_NAMES], axis=1).astype(np.float32)
    if not np.isfinite(X).all():
        raise ValueError("non-finite engineered features")
    valid = np.arange(n) >= warmup
    return X, valid


# ---- labels (direction at several horizons, purged) and splits
def forward_returns(mid: np.ndarray, seg: np.ndarray, gap: np.ndarray, horizons: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """returns r_bp (N,H) float32 (nan where invalid) and ok (N,H) bool. Rows whose [t, t+H] crosses a segment, a gap or the split end are invalid."""
    n = len(mid)
    gcum = np.cumsum(gap.astype(np.int64))
    r = np.full((n, len(horizons)), np.nan, dtype=np.float32)
    ok = np.zeros((n, len(horizons)), dtype=bool)
    for j, h in enumerate(horizons):
        if h >= n:
            continue
        t = np.arange(n - h)
        good = (seg[t] == seg[t + h]) & (gcum[t + h] - gcum[t] == 0) & (~gap[t])
        r[t[good], j] = ((mid[t + h][good] / mid[t][good] - 1.0) * 1e4).astype(np.float32)
        ok[t, j] = good
    return r, ok


def fit_tau(r_bp: np.ndarray, ok: np.ndarray, usable: np.ndarray, flat_quantile: float) -> list[float]:
    taus = []
    for j in range(r_bp.shape[1]):
        m = ok[:, j] & usable
        taus.append(float(np.quantile(np.abs(r_bp[m, j]), flat_quantile)) if m.any() else 0.0)
    return taus


def to_classes(r_bp: np.ndarray, ok: np.ndarray, taus: list[float]) -> np.ndarray:
    """Classes: 0 down, 1 flat, 2 up; tau_H = TRAIN quantile of |r| (about 1/3 flat)."""
    y = np.full(r_bp.shape, -1, dtype=np.int8)
    for j, tau in enumerate(taus):
        r = r_bp[:, j]
        cls = np.where(r > tau, 2, np.where(r < -tau, 0, 1)).astype(np.int8)
        y[ok[:, j], j] = cls[ok[:, j]]
    return y


def make_splits(dates: list[str], train_days: int, val_days: int, test_days: int, gap_days: int) -> dict[str, list[str]]:
    """Chronological date splits with gap days: train | gap | val | gap | test."""
    dates = sorted(dates)
    need = train_days + val_days + test_days + 2 * gap_days
    if len(dates) < need:
        raise ValueError(f"need {need} consecutive days for the split, have {len(dates)}")
    i = 0
    train = dates[i:i + train_days]; i += train_days + gap_days
    val = dates[i:i + val_days]; i += val_days + gap_days
    test = dates[i:i + test_days]
    return {"train": train, "val": val, "test": test}


MARKET_COLS = ["mid", "bid_px", "ask_px", "bid_qty", "ask_qty", "trade_min_px", "trade_max_px", "trade_buy_vol", "trade_sell_vol", "last_px"]
NEED_COLS = ["ts_ms", "mid", "spread", "microprice", "bid_qty", "ask_qty", "bid_px", "ask_px", "trade_buy_vol", "trade_sell_vol",
             "trade_vol", "trade_n", "n_quote_updates", "last_px", "gap_flag", "trade_min_px", "trade_max_px"] + DEPTH_COLS
# level-2..5 prices/sizes and the 5 bp depth band are also kept as market arrays (used by the optional queue_aware fill heuristic)
ENV_DEPTH_ARRAYS = [c for c in DEPTH_COLS if c[:3] in ("bid", "ask") and "dep_" not in c] + ["bid_dep_5bp", "ask_dep_5bp"]


def _git_sha() -> str:
    import subprocess
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, cwd=Path(__file__).parent).decode().strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _carry_tail(df: pd.DataFrame) -> pd.DataFrame | None:
    """History to continue rolling features into the next day: the last CONTEXT_ROWS rows, but never spanning a gap_flag break."""
    tail = df.iloc[-CONTEXT_ROWS:]
    g = np.flatnonzero(tail.gap_flag.to_numpy())
    if len(g):
        tail = tail.iloc[g[-1] + 1:]
    return tail if len(tail) else None


def build_split(cfg: dict, dates: list[str], out: Path, rdir: Path, sym: str, day_offset: int, all_dates: list[str]) -> dict:
    """Streams day files (with CONTEXT_ROWS carry-over so rolling windows continue across midnight)."""
    import pyarrow.parquet as pq
    out.mkdir(parents=True, exist_ok=True)
    (out / "arrays").mkdir(exist_ok=True)
    warm = cfg["features"]["warmup_steps"]
    first = all_dates.index(dates[0])
    ctx_dates = all_dates[max(0, first - 1):first]          # previous day (gap day) supplies warm-up context if it exists
    rows = [pq.ParquetFile(rdir / sym / f"{d}.parquet").metadata.num_rows for d in dates]
    n = int(sum(rows))
    Xr = np.lib.format.open_memmap(out / "X_raw.npy", mode="w+", dtype=np.float32, shape=(n, F))
    arrs = {k: np.lib.format.open_memmap(out / "arrays" / f"{k}.npy", mode="w+", dtype=np.float64, shape=(n,)) for k in MARKET_COLS + ENV_DEPTH_ARRAYS}
    ts_all = np.empty(n, np.int64); gap_all = np.zeros(n, bool); valid_all = np.zeros(n, bool)
    seg_all = np.zeros(n, np.int32); day_all = np.zeros(n, np.int16)
    carry, seg_id, seg_rows = None, 0, 0
    for d in ctx_dates:                                     # prime carry from the day before the split (history only)
        p = rdir / sym / f"{d}.parquet"
        if p.exists():
            carry = _carry_tail(pd.read_parquet(p, columns=NEED_COLS))
            seg_rows = 0 if carry is None else len(carry)
    pos = 0
    for di, d in enumerate(dates):
        df = pd.read_parquet(rdir / sym / f"{d}.parquet", columns=NEED_COLS)
        if carry is not None and len(carry) and df.ts_ms.iloc[0] - carry.ts_ms.iloc[-1] == STEP_MS:
            ctx = carry
            seg_rows = len(carry)
        else:
            ctx = None
            if carry is not None or di > 0 or pos > 0:
                seg_id += 1
            seg_rows = 0
        # a contiguous day may itself contain irregular steps: split into segments
        brk = np.flatnonzero(np.diff(df.ts_ms.to_numpy()) != STEP_MS) + 1
        edges = [0, *brk.tolist(), len(df)]
        for si in range(len(edges) - 1):
            part = df.iloc[edges[si]:edges[si + 1]]
            if si > 0:
                seg_id += 1; ctx = None; seg_rows = 0
            full = pd.concat([ctx, part]) if ctx is not None else part
            X, _ = compute_features(full, warm)
            X = X[len(full) - len(part):]
            m = len(part)
            idx = seg_rows + np.arange(m)
            sl = slice(pos, pos + m)
            Xr[sl] = X
            valid_all[sl] = idx >= warm
            seg_all[sl] = seg_id
            for k in MARKET_COLS + ENV_DEPTH_ARRAYS:
                arrs[k][sl] = part[k].to_numpy(np.float64)
            ts_all[sl] = part.ts_ms.to_numpy(); gap_all[sl] = part.gap_flag.to_numpy(); day_all[sl] = day_offset + di
            pos += m; seg_rows += m
        carry = _carry_tail(df)
    # No encoder history or rolling feature may include a gap.
    last_gap = np.maximum.accumulate(np.where(gap_all, np.arange(n), -n-warm))
    valid_all &= np.arange(n) - last_gap > warm
    Xr.flush()
    for a in arrs.values():
        a.flush()
    np.savez(out / "meta.npz", ts_ms=ts_all, seg=seg_all, gap=gap_all, valid=valid_all, day_idx=day_all)
    return {"n": n}


def stage_features(cfg: dict, a=None) -> None:
    """Build features + labels + train-only scaler for the train/val/test splits (memory-mapped .npy).
    Output (<run>/features/): features.json, scaler.json, <split>/X_raw.npy, X.npy (scaled), labels.npy (N,4 int8, -1 invalid),
    meta.npz (ts_ms, seg, gap, valid, day_idx), arrays/<name>.npy (market arrays used by the env).
    RESUME: each split build is a unit (marker <split>/.built.json); finished splits are skipped, the (cheap) scaling/labels step always reruns."""
    d = cfg["data"]
    rdir, sym = storage_path(d["replay_dir"]), d["symbol"]
    all_dates = date_range(d["start"], d["end"])
    if not any((rdir / sym / f"{x}.parquet").exists() for x in all_dates):
        raise SystemExit(f"no replay data in {rdir}/{sym}. Run: `synthetic` (smoke) or `data` (download + convert Bybit) first")
    sp = cfg["splits"]
    splits = make_splits(all_dates, sp["train_days"], sp["val_days"], sp["test_days"], sp["gap_days"])
    missing = [x for dates in splits.values() for x in dates if not (rdir / sym / f"{x}.parquet").exists()]
    if missing:
        raise SystemExit(f"configured split day file(s) missing in {rdir}/{sym}: {missing} (refusing to shift the splits silently)")
    fdir = run_dir(cfg, "features")
    chash = stable_hash(["gap-v2", {k: cfg[k] for k in ("data", "splits", "features", "labels")}])
    fresh_stage(cfg, "features", paths=[fdir])
    fdir = run_dir(cfg, "features")
    meta_p = fdir / "features.json"
    if meta_p.exists() and read_json(meta_p).get("config_hash") == chash and read_json(meta_p).get("feature_hash") == feature_hash():
        log(f"features up to date ({meta_p}); use --fresh to rebuild")
        return
    info = {}
    for name, dates in splits.items():
        mk = fdir / name / ".built.json"
        if mk.exists() and read_json(mk).get("config_hash") == chash and (fdir / name / "meta.npz").exists():
            info[name] = {"n": read_json(mk)["n"]}
            log(f"{name}: already built ({info[name]['n']} rows), skipping")
            continue
        info[name] = build_split(cfg, dates, fdir / name, rdir, sym, all_dates.index(dates[0]), all_dates)
        write_json(mk, {"config_hash": chash, "n": info[name]["n"]})
        log(f"{name}: {len(dates)} days ({dates[0]}..{dates[-1]}), rows={info[name]['n']}")
    # ---- train-only scaler
    Xtr = np.load(fdir / "train" / "X_raw.npy", mmap_mode="r")
    mtr = np.load(fdir / "train" / "meta.npz")
    sel = np.flatnonzero(mtr["valid"])[::5]
    sample = np.asarray(Xtr[sel], dtype=np.float64)
    mean, std = sample.mean(0), sample.std(0)
    std = np.where(std < 1e-8, 1.0, std)
    scaler = {"mean": mean.tolist(), "std": std.tolist(), "fit_split": "train", "clip": cfg["features"]["clip"],
              "n_fit_rows": int(len(sel)), "feature_names": FEATURE_NAMES, "feature_hash": feature_hash()}
    scaler["hash"] = stable_hash({"mean": scaler["mean"], "std": scaler["std"]})
    write_json(fdir / "scaler.json", scaler)
    clip = float(cfg["features"]["clip"])
    # ---- scale + labels
    horizons = HORIZONS
    taus = None
    for name in ("train", "val", "test"):
        sd = fdir / name
        Xr = np.load(sd / "X_raw.npy", mmap_mode="r")
        Xs = np.lib.format.open_memmap(sd / "X.npy", mode="w+", dtype=np.float32, shape=Xr.shape)
        for i in range(0, len(Xr), 500_000):
            Xs[i:i + 500_000] = np.clip((np.asarray(Xr[i:i + 500_000], np.float64) - mean) / std, -clip, clip)
        Xs.flush()
        m = np.load(sd / "meta.npz")
        mid = np.load(sd / "arrays" / "mid.npy", mmap_mode="r")
        r, ok = forward_returns(np.asarray(mid), m["seg"], m["gap"], horizons)
        if name == "train":
            taus = fit_tau(r, ok, m["valid"], cfg["labels"]["flat_quantile"])
        y = to_classes(r, ok, taus)
        np.save(sd / "labels.npy", y)
        frac = [(float(((y[:, j] == 1)[m["valid"]]).sum() / max(1, ((y[:, j] >= 0)[m["valid"]]).sum()))) for j in range(len(horizons))]
        log(f"  {name}: label-valid share {[round(float((y[:, j] >= 0).mean()), 3) for j in range(len(horizons))]}, flat share {[round(x, 3) for x in frac]}")
    meta = {"feature_names": FEATURE_NAMES, "feature_hash": feature_hash(), "horizons": horizons, "taus_bp": taus,
            "splits": splits, "rows": {k: v["n"] for k, v in info.items()}, "scaler_hash": scaler["hash"],
            "symbol": sym, "instrument": d["instrument"], "tick_size": d["tick_size"], "synthetic": is_synthetic_dir(rdir, sym),
            "warmup_steps": cfg["features"]["warmup_steps"], "git_sha": _git_sha(), "config_hash": chash}
    write_json(meta_p, meta)
    log(f"features -> {fdir} | taus (bp): {[round(t, 3) for t in taus]}")


# =====================================================================================================================
# 7. SYNTHETIC replay generator (smoke runs and demos). NOT REAL MARKET DATA.
# =====================================================================================================================
def _cont_ofi(px: np.ndarray, qty: np.ndarray, bid: bool) -> np.ndarray:
    """Cont et al. per-level OFI between consecutive steps (0 on the first step)."""
    po, qo, pn, qn = px[:-1], qty[:-1], px[1:], qty[1:]
    e = (np.where(pn >= po, qn, 0.0) - np.where(pn <= po, qo, 0.0)) if bid else (np.where(pn >= po, qo, 0.0) - np.where(pn <= po, qn, 0.0))
    return np.r_[0.0, e]


def _synth_depth(rng, bid, ask, bq1, aq1, tick, logimb) -> dict:
    """SYNTHETIC levels 2..5 (tick-spaced with random gaps, thicker away from the touch), cumulative depth bands (levels 1-5 then the
    level-5 size repeated per tick beyond it) and Cont OFI from the synthetic levels. Not real depth."""
    n = len(bid)
    out: dict = {}
    px = {"bid": [bid], "ask": [ask]}
    qt = {"bid": [bq1], "ask": [aq1]}
    for k in range(1, N_LEVELS):
        step = tick * (1 + rng.poisson(0.6, n))
        px["bid"].append(px["bid"][-1] - step)
        px["ask"].append(px["ask"][-1] + step)
        grow = 1.0 + 0.25 * k
        sign = 0.5 * logimb
        qt["bid"].append(np.round(bq1 * grow * np.exp(0.35 * rng.standard_normal(n) + 0.3 * sign), 3))
        qt["ask"].append(np.round(aq1 * grow * np.exp(0.35 * rng.standard_normal(n) - 0.3 * sign), 3))
    for sd in ("bid", "ask"):
        for k in range(2, N_LEVELS + 1):
            out[f"{sd}_px{k}"] = px[sd][k - 1]
            out[f"{sd}_qty{k}"] = qt[sd][k - 1]
    mid = (bid + ask) / 2.0
    for sd in ("bid", "ask"):
        dist = [np.abs(px[sd][k] - mid) / mid * 1e4 for k in range(N_LEVELS)]
        for x, name in zip(DEPTH_BANDS_BP, ("05bp", "1bp", "2bp", "5bp")):
            tot = sum(np.where(dist[k] <= x, qt[sd][k], 0.0) for k in range(N_LEVELS))
            extra = np.maximum(np.floor((x - dist[-1]) * mid / 1e4 / tick), 0.0)        # unseen levels beyond level 5
            out[f"{sd}_dep_{name}"] = tot + extra * qt[sd][-1] * (dist[-1] <= x)
    ob = [_cont_ofi(px["bid"][k], qt["bid"][k], True) + _cont_ofi(px["ask"][k], qt["ask"][k], False) for k in range(N_LEVELS)]
    out["ofi_l1"] = ob[0]
    out["ofi_l5"] = sum(ob)
    return out


def gen_day(d: str, start_price: float, hours: float, tick: float, seed: int) -> tuple[pd.DataFrame, float]:
    """One SYNTHETIC day with a learnable but honest structure (all constants in bp per 500 ms step):
      * stochastic-volatility clusters:       sigma_t = 0.35 * exp(0.35 * lv_t), lv slow AR(1)
      * slow hidden alpha (tau ~ 200 steps):  drift = 0.02 * alpha_t  (about 2.4 bp per minute at |alpha| = 1, noise per minute 3.8 bp)
      * informed + herding order flow:        buy share = sigmoid(1.2 alpha + 0.8 herd), herd is an AR(1) (phi = 0.95)
      * permanent price impact of signed flow (0.04 bp per unit)  -> sells coincide with price drops (adverse selection for passive quotes)
      * mean-reverting microstructure noise:  mid = p* (1 + u), u AR(1) with phi = 0.7, std 0.45 bp (bid-ask bounce / temporary impact)
      * book imbalance carries alpha and -u (bid-heavy when the mid is below fair value)
      * trade prints are path-aware (range of the touch over the bucket + a few ticks) so a quote is only hit when the market traded through it
    A correct pipeline can exploit (i) the signal heads, (ii) the short-horizon bounce, (iii) inventory risk; none of this is real market data."""
    import zlib
    from scipy.signal import lfilter
    rng = np.random.default_rng((seed * 1_000_003 + zlib.crc32(d.encode())) % (2**32))
    n = int(hours * 3600 * 1000 / STEP_MS)
    alpha = lfilter([1.0], [1.0, -0.995], rng.standard_normal(n)) * np.sqrt(1 - 0.995**2)
    lv = lfilter([1.0], [1.0, -0.999], rng.standard_normal(n)) * 0.045
    vol = np.exp(0.35 * lv)
    herd = lfilter([1.0], [1.0, -0.95], rng.standard_normal(n)) * np.sqrt(1 - 0.95**2)
    p_buy = 1 / (1 + np.exp(-(1.2 * alpha + 0.8 * herd)))
    lam = 2.5 * vol * np.exp(0.2 * rng.standard_normal(n))
    cnt = rng.poisson(lam)
    buys = rng.binomial(cnt, p_buy)
    sells = cnt - buys
    qflow = (buys - sells) / np.sqrt(np.maximum(lam, 0.5))
    r_eff = 0.02 * alpha + 0.04 * qflow + 0.35 * vol * rng.standard_normal(n)       # efficient-price return, bp / step
    pstar = start_price * np.exp(np.cumsum(r_eff) / 1e4)
    u_sd = 0.45
    u = lfilter([1.0], [1.0, -0.7], rng.standard_normal(n)) * np.sqrt(1 - 0.7**2) * u_sd
    mid = pstar * (1.0 + u / 1e4)
    spread_ticks = 1 + rng.poisson(0.08 * vol**2, n)
    bid = np.floor((mid - 0.5 * spread_ticks * tick) / tick) * tick
    ask = bid + spread_ticks * tick
    logimb = 0.5 * alpha - 0.4 * (u / u_sd) + 0.5 * rng.standard_normal(n)
    base = np.exp(0.6 * rng.standard_normal(n))
    bid_qty = np.round(2.0 * base * np.exp(0.5 * logimb), 3)
    ask_qty = np.round(2.0 * base * np.exp(-0.5 * logimb), 3)
    lvl = _synth_depth(rng, bid, ask, bid_qty, ask_qty, tick, logimb)
    mean_sz = 0.15
    buy_vol = np.where(buys > 0, rng.gamma(np.maximum(buys, 1) * 1.0, mean_sz), 0.0)
    sell_vol = np.where(sells > 0, rng.gamma(np.maximum(sells, 1) * 1.0, mean_sz), 0.0)
    extra_b = np.floor(rng.exponential(0.5 * vol * (1 + buy_vol), n))
    extra_s = np.floor(rng.exponential(0.5 * vol * (1 + sell_vol), n))
    ask_prev = np.r_[ask[0], ask[:-1]]
    bid_prev = np.r_[bid[0], bid[:-1]]
    tmax = np.where(buys > 0, np.maximum(ask, ask_prev) + extra_b * tick, np.nan)     # path-aware: also the previous touch
    tmin = np.where(sells > 0, np.minimum(bid, bid_prev) - extra_s * tick, np.nan)
    tot = buy_vol + sell_vol
    vw = np.where(tot > 0, (np.nan_to_num(tmax) * buy_vol + np.nan_to_num(tmin) * sell_vol) / np.where(tot > 0, tot, 1), np.nan)
    last_buy = rng.random(n) < np.where(cnt > 0, buys / np.maximum(cnt, 1), 0.5)
    last_px = np.where(cnt > 0, np.where(last_buy & (buys > 0) | (sells == 0), np.nan_to_num(tmax, nan=0), np.nan_to_num(tmin, nan=0)), np.nan)
    last_px = np.where(last_px == 0, np.nan, last_px)
    t0 = day_start_ms(d)
    ts = t0 + STEP_MS * np.arange(1, n + 1, dtype=np.int64)
    df = pd.DataFrame({
        "ts_ms": ts, "bid_px": bid, "bid_qty": bid_qty, "ask_px": ask, "ask_qty": ask_qty,
        "n_quote_updates": np.clip(rng.poisson(9 * vol), 1, 30), "trade_n": cnt,
        "trade_vol": tot, "trade_buy_vol": buy_vol, "trade_sell_vol": sell_vol,
        "last_px": last_px, "vwap": vw, "stale_ms": np.zeros(n, dtype=np.int32),
        "gap_flag": np.zeros(n, dtype=bool), "trade_min_px": tmin, "trade_max_px": tmax,
        **lvl,
    })
    return finalize_replay_frame(df), float(pstar[-1])


def generate_synthetic(out_dir: Path, symbol: str, start: str, end: str, hours: float, base_price: float, tick: float, seed: int) -> list[Path]:
    """Writes one parquet per day + MANIFEST.json (synthetic=true). Deterministic in (seed, day); days already present are regenerated
    (the price chain depends on the previous day, and generation takes seconds), so this unit is simply idempotent."""
    out_dir = Path(out_dir)
    paths, price = [], base_price
    for d in date_range(start, end):
        df, price = gen_day(d, price, hours, tick, seed)
        paths.append(write_day(df, out_dir, symbol, d, {"synthetic": True, "venue": "synthetic", "levels": N_LEVELS, "generator": "quoteo_train.synthetic", "seed": seed}))
    man = out_dir / symbol / "MANIFEST.json"
    man.write_text(json.dumps({"synthetic": True, "WARNING": "SYNTHETIC DATA - not a real market", "symbol": symbol, "start": start,
                               "end": end, "levels": N_LEVELS, "hours_per_day": hours, "seed": seed, "tick": tick}, indent=2))
    return paths


# =====================================================================================================================
# 8. DATA AUDIT with leakage checks (writes <run>/data_audit.json)
# =====================================================================================================================
def audit_replay(cfg: dict) -> dict:
    d = cfg["data"]
    rdir = storage_path(d["replay_dir"])
    sym = d["symbol"]
    errors, warnings_, days = [], [], []
    for day in date_range(d["start"], d["end"]):
        p = rdir / sym / f"{day}.parquet"
        if not p.exists():
            warnings_.append(f"{day}: no file"); continue
        df = pd.read_parquet(p)
        info = {"day": day, "rows": int(len(df))}
        if list(df.columns) != REPLAY_COLUMNS:
            errors.append(f"{day}: schema mismatch {list(df.columns)}")
        info["crossed"] = int((df.ask_px <= df.bid_px).sum())
        info["nonpositive"] = int(((df[["bid_px", "ask_px", "bid_qty", "ask_qty"]] <= 0).any(axis=1)).sum())
        info["non_monotonic_ts"] = int((np.diff(df.ts_ms.to_numpy()) <= 0).sum())
        info["step_irregular"] = int((np.diff(df.ts_ms.to_numpy()) != STEP_MS).sum())
        spr_bp = (df.spread / df.mid * 1e4)
        info["spread_outliers"] = int(((spr_bp <= 0) | (spr_bp > 50)).sum())
        if list(df.columns) == REPLAY_COLUMNS:
            bp = [df["bid_px"]] + [df[f"bid_px{i}"] for i in range(2, N_LEVELS + 1)]
            ap = [df["ask_px"]] + [df[f"ask_px{i}"] for i in range(2, N_LEVELS + 1)]
            info["level_order_bad"] = int(sum((bp[i] <= bp[i + 1]).sum() + (ap[i] >= ap[i + 1]).sum() for i in range(N_LEVELS - 1)))
            qcols = ["bid_qty", "ask_qty"] + [f"{s}_qty{i}" for s in ("bid", "ask") for i in range(2, N_LEVELS + 1)]
            info["nonpositive_level_qty"] = int((df[qcols] <= 0).any(axis=1).sum())
            bad_dep = 0
            for s_ in ("bid", "ask"):
                d_ = df[[f"{s_}_dep_{b}" for b in ("05bp", "1bp", "2bp", "5bp")]].to_numpy()
                bad_dep += int((np.diff(d_, axis=1) < -1e-9).any(axis=1).sum() + (d_ < 0).any(axis=1).sum())
            info["depth_band_bad"] = bad_dep
            info["ofi_nonfinite"] = int((~np.isfinite(df[["ofi_l1", "ofi_l5"]].to_numpy())).sum())
            info["nan_depth"] = int(df[DEPTH_COLUMNS].isna().sum().sum())
            for k in ("level_order_bad", "nonpositive_level_qty", "depth_band_bad", "ofi_nonfinite", "nan_depth"):
                if info[k]:
                    errors.append(f"{day}: {k}={info[k]}")
            meta = read_day_meta(p)
            if not meta.get("synthetic", False) and (meta.get("venue") != "bybit" or meta.get("levels") != N_LEVELS):
                errors.append(f"{day}: parquet metadata is not a Bybit {N_LEVELS}-level day: {meta.get('venue')}/{meta.get('levels')}")
        info["gap_share"] = float(df.gap_flag.mean())
        info["nan_core"] = int(df[["bid_px", "ask_px", "mid"]].isna().sum().sum())
        info["ts_off_grid"] = int((df.ts_ms.to_numpy() % STEP_MS != 0).sum())
        info["zero_trade_volume"] = bool(float(df.trade_vol.sum()) == 0.0)
        if info["zero_trade_volume"]:
            warnings_.append(f"{day}: zero trade volume all day (trades file missing?)")
        for k in ("crossed", "nonpositive", "non_monotonic_ts", "step_irregular", "ts_off_grid", "spread_outliers", "nan_core"):
            if info[k]:
                errors.append(f"{day}: {k}={info[k]}")
        if info["gap_share"] > 0.2:
            warnings_.append(f"{day}: gap_flag share {info['gap_share']:.2%}")
        days.append(info)
    if days:
        med = float(np.median([x["rows"] for x in days]))
        for x in days:
            if x["rows"] < 0.5 * med:
                errors.append(f"{x['day']}: coverage {x['rows']} < 50% of median {med:.0f}")
    man = read_manifest(rdir, sym)
    if man and not man.get("synthetic", False) and (man.get("levels") != N_LEVELS or man.get("venue") != "bybit"):
        errors.append(f"MANIFEST.json is not a Bybit {N_LEVELS}-level store (venue={man.get('venue')}, levels={man.get('levels')}): stale L1/Binance data?")
    return {"symbol": sym, "replay_dir": str(rdir), "synthetic": is_synthetic_dir(rdir, sym), "n_days": len(days),
            "days": days, "errors": errors, "warnings": warnings_}


def _causality_check(cfg: dict) -> dict:
    """Recompute features on a TRUNCATED series; row t must be identical to the full-series row t (no look-ahead)."""
    d = cfg["data"]
    rdir, sym = storage_path(d["replay_dir"]), d["symbol"]
    p = next(iter(sorted((rdir / sym).glob("*.parquet"))), None)
    if p is None:
        return {"ok": True, "detail": "no data"}
    df = pd.read_parquet(p).iloc[:6000]
    full, _ = compute_features(df, cfg["features"]["warmup_steps"])
    cut = min(4000, len(df) * 2 // 3)
    part, _ = compute_features(df.iloc[:cut + 1], cfg["features"]["warmup_steps"])
    a, b = full[cut], part[cut]
    ok = bool(np.allclose(a, b, rtol=1e-5, atol=1e-5, equal_nan=True))
    return {"ok": ok, "detail": "" if ok else f"max abs diff {np.nanmax(np.abs(a - b)):.3g}"}


def audit_features(cfg: dict) -> dict:
    fdir = run_dir(cfg, "features", create=False)
    meta_p = fdir / "features.json"
    if not meta_p.exists():
        return {"built": False, "errors": [], "warnings": ["features not built yet; skipped feature/split checks"]}
    m = read_json(meta_p)
    errors = []
    if m["feature_names"] != FEATURE_NAMES or len(m["feature_names"]) != F:
        errors.append(f"feature schema does not match FEATURE_NAMES (F={F})")
    sp = m["splits"]
    gap = cfg["splits"]["gap_days"]
    dd = date.fromisoformat
    if not (dd(max(sp["train"])) < dd(min(sp["val"])) - timedelta(days=gap - 1)):
        errors.append("split leakage: train/val gap too small")
    if not (dd(max(sp["val"])) < dd(min(sp["test"])) - timedelta(days=gap - 1)):
        errors.append("split leakage: val/test gap too small")
    if (dd(min(sp["val"])) - dd(max(sp["train"]))).days <= gap or (dd(min(sp["test"])) - dd(max(sp["val"]))).days <= gap:
        errors.append(f"gap of {gap} day(s) not respected between blocks")
    # scaler fit on train only
    sc = read_json(fdir / "scaler.json")
    X = np.load(fdir / "train" / "X_raw.npy", mmap_mode="r")
    valid = np.load(fdir / "train" / "meta.npz")["valid"]
    mean = np.asarray(X[valid][::7].mean(axis=0), dtype=np.float64)
    if not np.allclose(mean, sc["mean"], rtol=0.05, atol=0.05 * (np.abs(sc["std"]) + 1e-9)):
        errors.append("scaler mean does not match train-only mean (possible leakage from val/test)")
    if sc.get("fit_split") != "train":
        errors.append("scaler not fit on train")
    # label horizon / no look-back leakage: features at t may use only <= t (checked by the construction test below)
    chk = _causality_check(cfg)
    if not chk["ok"]:
        errors.append("feature causality check failed: " + chk["detail"])
    return {"built": True, "errors": errors, "warnings": [], "causality": chk, "scaler_hash": sc.get("hash"), "splits": {k: [min(v), max(v), len(v)] for k, v in sp.items()}}


def stage_audit(cfg: dict, a=None) -> bool:
    """crossed/locked book, non-positive price/qty, monotonic ts, spread sanity, gap share, daily coverage vs median, duplicate timestamps,
    replay schema, 5-level ordering, cumulative depth bands monotone, finite OFI, Bybit manifest/parquet metadata; after features exist:
    split leakage (max(train) < min(val) - gap), scaler fit on train only, feature schema, causality. Returns False on any ERROR."""
    rep = {"replay": audit_replay(cfg), "features": audit_features(cfg)}
    errs = rep["replay"]["errors"] + rep["features"]["errors"]
    rep["ok"] = not errs
    write_json(run_dir(cfg) / "data_audit.json", rep)
    log(f"audit: replay days={rep['replay']['n_days']} synthetic={rep['replay']['synthetic']} features_built={rep['features']['built']}")
    for w in rep["replay"]["warnings"] + rep["features"]["warnings"]:
        log(f"  WARN  {w}")
    for e in errs:
        log(f"  ERROR {e}")
    log(f"audit {'PASSED' if rep['ok'] else 'FAILED'} -> {run_dir(cfg) / 'data_audit.json'}")
    return rep["ok"]


# =====================================================================================================================
# 9. BYBIT DOWNLOAD (resumable: HTTP Range on a .part file; verified days are skipped) + CONVERSION to the 500 ms replay store
# =====================================================================================================================
BOOK_URL = "https://quote-saver.bycsi.com/orderbook/linear/{sym}/{d}_{sym}_ob500.data.zip"
TRADE_URL = "https://public.bybit.com/trading/{sym}/{sym}{d}.csv.gz"
SPREAD_MAX_BP = 50.0
STALE_GAP_MS = 5000
N_BUCKETS = DAY_MS // STEP_MS
NB = len(DEPTH_BANDS_BP)


def default_raw_dir() -> Path:
    return STORAGE / "raw" / "bybit"


def book_path(raw: Path, sym: str, d: str) -> Path:
    return Path(raw) / "book" / sym / f"{d}_{sym}_ob500.data.zip"


def trade_path(raw: Path, sym: str, d: str) -> Path:
    return Path(raw) / "trades" / sym / f"{sym}{d}.csv.gz"


def _hash_file(p: Path) -> tuple[str, str]:
    s, m = hashlib.sha256(), hashlib.md5()  # noqa: S324 - integrity only, compared to the S3 ETag
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            s.update(b)
            m.update(b)
    return s.hexdigest(), m.hexdigest()


def _crc_test(p: Path, kind: str) -> str | None:
    """Returns an error string or None. zip: testzip() (CRC of every member); gzip: read to EOF (CRC + length trailer)."""
    import gzip
    import zipfile
    try:
        if kind == "book":
            with zipfile.ZipFile(p) as z:
                bad = z.testzip()
                if bad:
                    return f"zip CRC failure in {bad}"
        else:
            with gzip.open(p, "rb") as fh:
                while fh.read(1 << 22):
                    pass
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"
    return None


def _plain_md5(etag: str | None) -> str | None:
    import re
    e = (etag or "").strip('"')
    return e.lower() if re.fullmatch(r"[0-9a-fA-F]{32}", e) else None


def _sidecar(p: Path) -> Path:
    return p.with_suffix(p.suffix + ".ok")


def verify_local(p: Path, kind: str, size: int | None = None, etag: str | None = None) -> tuple[bool, str]:
    """Full local verification (size if known, CRC, MD5 vs plain ETag). Writes the .ok sidecar on success."""
    if not p.exists():
        return False, "missing"
    if size is not None and p.stat().st_size != size:
        return False, f"size {p.stat().st_size} != Content-Length {size}"
    err = _crc_test(p, kind)
    if err:
        return False, err
    sha, md5 = _hash_file(p)
    want = _plain_md5(etag)
    if want and want != md5:
        return False, f"md5 {md5} != ETag {want}"
    _sidecar(p).write_text(json.dumps({"size": p.stat().st_size, "sha256": sha, "etag": etag, "md5_verified": bool(want)}))
    return True, "ok"


def is_verified(p: Path) -> bool:
    """Cheap check used by --check/skip: sidecar exists and the size still matches."""
    sc = _sidecar(p)
    if not (p.exists() and sc.exists()):
        return False
    try:
        return json.loads(sc.read_text())["size"] == p.stat().st_size
    except Exception:  # noqa: BLE001
        return False


def http_head(url: str, s) -> tuple[int, int | None, str | None]:
    r = s.head(url, timeout=30, allow_redirects=True)
    cl = r.headers.get("Content-Length")
    return r.status_code, int(cl) if cl else None, r.headers.get("ETag")


def download_file(url: str, dest: Path, kind: str, s, retries: int = 5) -> str:
    """Returns 'ok' | 'cached' | 'missing' | 'failed'. Resumable (.part + Range)."""
    import requests
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        code, size, etag = http_head(url, s)
    except requests.RequestException as e:
        print(f"  HEAD failed for {dest.name}: {e}", file=sys.stderr)
        code, size, etag = 0, None, None
    if code == 404:
        return "missing"
    if is_verified(dest) and (size is None or dest.stat().st_size == size):
        return "cached"
    if dest.exists() and not is_verified(dest):
        ok, _ = verify_local(dest, kind, size, etag)        # complete file from an earlier interrupted run
        if ok:
            return "cached"
        dest.unlink()
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            pos = part.stat().st_size if part.exists() else 0
            if size is not None and pos > size:
                part.unlink(); pos = 0
            if size is not None and pos == size:
                pass                                        # fully downloaded, only verification left
            else:
                headers = {"Range": f"bytes={pos}-"} if pos else {}
                with s.get(url, stream=True, headers=headers, timeout=60) as r:
                    if r.status_code == 404:
                        return "missing"
                    if r.status_code == 416:
                        part.unlink(missing_ok=True); raise RuntimeError("416, restarting")
                    if r.status_code not in (200, 206):
                        raise RuntimeError(f"HTTP {r.status_code}")
                    if r.status_code == 200 and pos:        # server ignored Range -> restart
                        pos = 0
                    with open(part, "ab" if pos else "wb") as fh:
                        for chunk in r.iter_content(1 << 20):
                            fh.write(chunk)
            ok, why = verify_local(part, kind, size, etag)
            if not ok:
                part.unlink(missing_ok=True)
                raise RuntimeError(f"integrity check failed: {why}")
            sc = _sidecar(part)
            part.replace(dest)
            sc.replace(_sidecar(dest))
            return "ok"
        except Exception as e:  # noqa: BLE001
            print(f"  retry {attempt + 1}/{retries} for {dest.name}: {e}", file=sys.stderr)
            time.sleep(min(30, 2 ** attempt))
    return "failed"


def download_bybit(symbols: list[str], start: str, end: str, kinds: list[str], out: Path, check: bool = False) -> int:
    """Book: quote-saver.bycsi.com ob500 zips (2023-01-18 .. 2025-08-20; ob200 does NOT exist in 2023); trades: public.bybit.com csv.gz.
    No checksums are published, so integrity is: Content-Length equality, zip/gzip CRC test, MD5 vs ETag when it is a plain 32-hex MD5,
    and a `<file>.ok` sidecar. Missing days (HTTP 404) are logged to missing.log and are not an error. Returns the number of failures."""
    import requests
    s = requests.Session()
    failed = n_missing = 0
    total = 0
    for sym in symbols:
        for d in date_range(start, end):
            for kind in kinds:
                url = (BOOK_URL if kind == "book" else TRADE_URL).format(sym=sym, d=d)
                dest = (book_path if kind == "book" else trade_path)(out, sym, d)
                if check:
                    code, size, etag = http_head(url, s)
                    loc = "verified-local" if is_verified(dest) else ("partial-local" if dest.exists() or dest.with_suffix(dest.suffix + ".part").exists() else "not-local")
                    log(f"{kind:6s} {sym} {d}: HTTP {code} size={(size or 0) / 1e6:.1f}MB etag={etag} {loc}")
                    total += size or 0
                    n_missing += code == 404
                    failed += code not in (200, 404)
                    continue
                res = download_file(url, dest, kind, s)
                log(f"{kind:6s} {sym} {d}: {res}")
                if res == "missing":
                    n_missing += 1
                    out.mkdir(parents=True, exist_ok=True)
                    with open(out / "missing.log", "a") as fh:
                        fh.write(f"MISSING {sym} {kind} {d}\n")
                elif res == "failed":
                    failed += 1
    if check:
        log(f"check: total {total / 1e9:.2f} GB, missing={n_missing}, errors={failed}")
    return failed


# ---- converter (ob500 stream + trades -> 500 ms buckets, 5 levels + depth bands + OFI)
def _loads(line):
    try:
        import orjson
        return orjson.loads(line)
    except ImportError:                                   # slower fallback
        return json.loads(line)


def _ofi_side(old: list, new: list, n: int, bid: bool) -> tuple[float, float]:
    """Cont OFI per level, returns (level1, sum over first n levels). old/new = [(price, qty)] best-first."""
    tot = l1 = 0.0
    for i in range(min(n, len(old), len(new))):
        po, qo = old[i]
        pn, qn = new[i]
        if bid:
            e = (qn if pn >= po else 0.0) - (qo if pn <= po else 0.0)
        else:
            e = (qo if pn >= po else 0.0) - (qn if pn <= po else 0.0)
        if i == 0:
            l1 = e
        tot += e
    return l1, tot


def _bands(book: dict, mid: float, bid: bool) -> list[float]:
    """Cumulative qty with price within X bp of mid for each DEPTH_BANDS_BP (full book)."""
    if not book:
        return [0.0] * NB
    px = np.fromiter(book.keys(), float, len(book))
    q = np.fromiter(book.values(), float, len(book))
    dist = (mid - px if bid else px - mid) / mid * 1e4
    return [float(q[dist <= x + 1e-9].sum()) for x in DEPTH_BANDS_BP]


def rebuild_book(book_zip: Path, t0: int, stats: dict):
    """Stream the ob500 file and return per-bucket lists for bucket ends t0+500 .. t0+86.4M.
    Each message is `snapshot` or `delta` (JSON lines, qty "0" deletes a level); the FULL 500-level dict per side is kept; a snapshot CLEARS
    both sides; CAUSAL buckets: the state emitted for bucket end t contains ONLY messages with ts <= t; top-5 levels are read only at bucket
    end; depth bands = cumulative qty within 0.5/1/2/5 bp of the bucket-end mid; ofi_l1/ofi_l5 = Cont et al. OFI accumulated over the bucket."""
    import heapq
    import zipfile
    bids: dict[float, float] = {}
    asks: dict[float, float] = {}
    tb: list = []                                     # top-5 caches, best first
    ta: list = []
    L = N_LEVELS
    bk_rows: list = [None] * N_BUCKETS                # per bucket: tuple of 5*4 level values + 8 bands (None = no valid book yet)
    ofi1 = np.zeros(N_BUCKETS)
    ofi5 = np.zeros(N_BUCKETS)
    nmsg = np.zeros(N_BUCKETS, dtype=np.int32)
    flag = np.zeros(N_BUCKETS, dtype=bool)
    nb = 1                                            # next bucket index (1-based) to emit; its end = t0 + nb*STEP_MS
    cur_bk = None                                     # last VALID emitted book tuple
    cached = None                                     # (tuple|None valid?) for the current un-dirty state
    dirty = True
    b_ofi1 = b_ofi5 = 0.0
    b_n = 0
    b_flag = False
    suspect = False                                   # u-gap seen, cleared by the next snapshot
    last_u = None
    last_ts = None
    n_live = False

    def make_row():
        """Compute the bucket-end row from current state, or None if the book is not usable."""
        if len(tb) < L or len(ta) < L:
            return None
        b1, a1 = tb[0][0], ta[0][0]
        if not (b1 > 0 and a1 > b1):
            return None
        mid = (b1 + a1) / 2.0
        if (a1 - b1) / mid * 1e4 > SPREAD_MAX_BP:
            return None
        if any(q <= 0 for _, q in tb) or any(q <= 0 for _, q in ta):
            return None
        return (tuple(p for p, _ in tb) + tuple(q for _, q in tb) + tuple(p for p, _ in ta) + tuple(q for _, q in ta)
                + tuple(_bands(bids, mid, True)) + tuple(_bands(asks, mid, False)))

    def emit_until(ts_limit: int):
        """Emit every bucket whose end is < ts_limit (i.e. bucket end t with ts_limit > t: messages at ts == t are already applied)."""
        nonlocal nb, dirty, cached, cur_bk, b_ofi1, b_ofi5, b_n, b_flag
        while nb <= N_BUCKETS and t0 + nb * STEP_MS < ts_limit:
            i = nb - 1
            if dirty:
                cached = make_row()
                dirty = False
            bad = cached is None and n_live
            if cached is not None:
                cur_bk = cached
            if bad:
                stats["invalid_book_buckets"] += 1
                if cur_bk is not None and (len(tb) and len(ta) and tb[0][0] >= ta[0][0]):
                    stats["crossed_buckets"] += 1
            bk_rows[i] = cur_bk if (cached is not None or (bad and cur_bk is not None)) else None
            ofi1[i], ofi5[i], nmsg[i] = b_ofi1, b_ofi5, b_n
            flag[i] = b_flag or bad or suspect
            b_ofi1 = b_ofi5 = 0.0
            b_n = 0
            b_flag = False
            nb += 1

    opener = zipfile.ZipFile(book_zip)
    with opener.open(opener.namelist()[0]) as fh:
        for line in fh:
            m = _loads(line)
            ts = m["ts"]
            stats["messages"] += 1
            if last_ts is not None and ts < last_ts:
                stats["ts_back"] += 1
                ts = last_ts
                b_flag = True
            last_ts = ts
            if ts > t0 + DAY_MS:
                emit_until(t0 + DAY_MS + 1)           # finalise the whole day with the state as of the day end
                break
            emit_until(ts)
            d = m["data"]
            u = d["u"]
            if m["type"] == "snapshot":
                stats["snapshots"] += 1
                if n_live:
                    stats["resyncs"] += 1
                    b_flag = True
                    if u == 1:
                        stats["u_restarts"] += 1
                bids = {float(p): float(q) for p, q in d["b"] if float(q) > 0}
                asks = {float(p): float(q) for p, q in d["a"] if float(q) > 0}
                tb = heapq.nlargest(L, bids.items())
                ta = heapq.nsmallest(L, asks.items())
                suspect = False
                n_live = True
                dirty = True
                last_u = u
                b_n += 1
                continue
            if not n_live:
                continue                              # delta before any snapshot: unusable
            if last_u is not None and u != last_u + 1:
                stats["u_gaps"] += 1
                suspect = True
                b_flag = True
            last_u = u
            b_n += 1
            dirty = True
            # ---- bids ----
            thr = tb[L - 1][0] if len(tb) >= L else -1.0
            hit = False
            dele = False
            upd: dict[float, float] = {}
            for p, q in d["b"]:
                pf = float(p); qf = float(q)
                if pf >= thr:
                    hit = True
                    upd[pf] = qf
                    if qf == 0:
                        dele = True
                if qf == 0:
                    bids.pop(pf, None)
                else:
                    bids[pf] = qf
            if hit:
                if dele or len(tb) < L:
                    new = heapq.nlargest(L, bids.items())
                else:
                    mm = dict(tb); mm.update(upd)
                    new = sorted(mm.items(), reverse=True)[:L]
                o1, o5 = _ofi_side(tb, new, L, True)
                b_ofi1 += o1; b_ofi5 += o5
                tb = new
            # ---- asks ----
            thr = ta[L - 1][0] if len(ta) >= L else float("inf")
            hit = False
            dele = False
            upd = {}
            for p, q in d["a"]:
                pf = float(p); qf = float(q)
                if pf <= thr:
                    hit = True
                    upd[pf] = qf
                    if qf == 0:
                        dele = True
                if qf == 0:
                    asks.pop(pf, None)
                else:
                    asks[pf] = qf
            if hit:
                if dele or len(ta) < L:
                    new = heapq.nsmallest(L, asks.items())
                else:
                    mm = dict(ta); mm.update(upd)
                    new = sorted(mm.items())[:L]
                o1, o5 = _ofi_side(ta, new, L, False)
                b_ofi1 += o1; b_ofi5 += o5
                ta = new
        else:
            emit_until(t0 + DAY_MS + 1)               # file ended early: carry the last state to the day end
    opener.close()
    return bk_rows, ofi1, ofi5, nmsg, flag


def read_trades(trade_gz: Path, t0: int) -> pd.DataFrame:
    """Trades as (ms, side_buy, price, size), integer ms via ceil (strictly causal), deduped, time-sorted."""
    df = pd.read_csv(trade_gz, usecols=["timestamp", "side", "size", "price", "trdMatchID"],
                     dtype={"timestamp": "float64", "side": "category", "trdMatchID": "string"})
    df = df.drop_duplicates()
    ms = np.ceil(df["timestamp"].to_numpy() * 1000 - 1e-4).astype(np.int64)     # ceil (tiny float-noise tolerance): never moves a print earlier
    out = pd.DataFrame({"ms": ms, "buy": (df["side"].astype(str).to_numpy() == "Buy"),
                        "price": df["price"].to_numpy(float), "size": df["size"].to_numpy(float)})
    out = out[(out.ms > t0 - STEP_MS) & (out.ms <= t0 + DAY_MS) & (out.price > 0) & (out.size > 0)]
    return out.sort_values("ms", kind="stable").reset_index(drop=True)


def convert_day(book_zip: Path, trade_gz: Path | None, d: str):
    """gap_flag is set for: > 5 s without a book message, a `u` gap (book suspect until the next snapshot), out-of-order ts, a re-sync
    snapshot mid-day, and a crossed/locked/empty/<5-level or >50 bp-spread book (that bucket repeats the previous valid book state, flagged).
    Trades (epoch SECONDS float -> integer ms via ceil): side Buy = taker buy; exact duplicate rows dropped."""
    t0 = day_start_ms(d)
    stats = {k: 0 for k in ("messages", "snapshots", "resyncs", "u_restarts", "u_gaps", "ts_back", "invalid_book_buckets",
                            "crossed_buckets", "trades", "trades_dropped", "trades_file_missing")}
    t_start = time.time()
    bk_rows, ofi1, ofi5, nmsg, flag = rebuild_book(book_zip, t0, stats)
    valid = np.array([r is not None for r in bk_rows])
    if not valid.any():
        raise ValueError(f"no usable book for {d}")
    first = int(np.argmax(valid))
    idx = np.arange(first, N_BUCKETS)
    BK = np.array([bk_rows[i] for i in idx], dtype=np.float64)
    nm = nmsg[first:]
    pos = np.arange(len(nm))
    last_upd = np.maximum.accumulate(np.where(nm > 0, pos, -1))
    stale_ms = ((pos - last_upd) * STEP_MS).astype(np.int32)
    stale = stale_ms > STALE_GAP_MS
    gap = stale | (np.r_[False, stale[:-1]] & (nm > 0)) | flag[first:]      # causal: gap[t] depends on buckets <= t only
    L = N_LEVELS
    cols = {"ts_ms": t0 + (idx + 1).astype(np.int64) * STEP_MS}
    for k in range(L):
        sfx = "" if k == 0 else str(k + 1)
        cols[f"bid_px{sfx}"] = BK[:, k]
        cols[f"bid_qty{sfx}"] = BK[:, L + k]
        cols[f"ask_px{sfx}"] = BK[:, 2 * L + k]
        cols[f"ask_qty{sfx}"] = BK[:, 3 * L + k]
    for j, x in enumerate(["05bp", "1bp", "2bp", "5bp"]):
        cols[f"bid_dep_{x}"] = BK[:, 4 * L + j]
        cols[f"ask_dep_{x}"] = BK[:, 4 * L + NB + j]
    cols["ofi_l1"], cols["ofi_l5"] = ofi1[first:], ofi5[first:]
    cols["n_quote_updates"] = np.clip(nm, 0, 32000)
    cols["stale_ms"] = stale_ms
    cols["gap_flag"] = gap
    out = pd.DataFrame(cols)
    # ---- trades in (t-500, t] ----
    n = len(out)
    tcols = {k: np.zeros(n) for k in ["trade_n", "trade_vol", "trade_buy_vol", "trade_sell_vol"]}
    last_px = np.full(n, np.nan); vwap = np.full(n, np.nan); tmin = np.full(n, np.nan); tmax = np.full(n, np.nan)
    tr = None
    if trade_gz is not None and Path(trade_gz).exists():
        tr = read_trades(Path(trade_gz), t0)
        stats["trades"] = int(len(tr))
        b = (-(-(tr.ms.to_numpy() - t0) // STEP_MS)).astype(np.int64)        # ceil -> 1-based bucket index
        ok = (b >= first + 1) & (b <= N_BUCKETS)
        stats["trades_dropped"] = int((~ok).sum())
        f = pd.DataFrame({"b": b[ok] - (first + 1), "p": tr.price.to_numpy()[ok], "q": tr["size"].to_numpy()[ok],
                          "buy": np.where(tr.buy.to_numpy()[ok], tr["size"].to_numpy()[ok], 0.0),
                          "sell": np.where(~tr.buy.to_numpy()[ok], tr["size"].to_numpy()[ok], 0.0)})
        f["pq"] = f.p * f.q
        g = f.groupby("b")
        t = pd.DataFrame({"n": g.size(), "q": g.q.sum(), "pq": g.pq.sum(), "buy": g.buy.sum(), "sell": g.sell.sum(),
                          "pmin": g.p.min(), "pmax": g.p.max(), "plast": g.p.last()})
        p_ = t.index.to_numpy()
        tcols["trade_n"][p_] = t.n.to_numpy(); tcols["trade_vol"][p_] = t.q.to_numpy()
        tcols["trade_buy_vol"][p_] = t.buy.to_numpy(); tcols["trade_sell_vol"][p_] = t.sell.to_numpy()
        last_px[p_] = t.plast.to_numpy(); vwap[p_] = (t.pq / t.q).to_numpy()
        tmin[p_] = t.pmin.to_numpy(); tmax[p_] = t.pmax.to_numpy()
    for k, v in tcols.items():
        out[k] = v
    out["last_px"], out["vwap"], out["trade_min_px"], out["trade_max_px"] = last_px, vwap, tmin, tmax
    stats["trades_file_missing"] = int(tr is None)
    if tr is None:
        print(f"WARNING {d}: trades file missing, trade features are all zero and the day is flagged", flush=True)
        out["gap_flag"] = True
        gap = np.ones(n, dtype=bool)
    stats["rows"] = int(n)
    stats["gap_buckets"] = int(gap.sum())
    stats["first_bucket_ms"] = int(out.ts_ms.iloc[0])
    stats["seconds"] = round(time.time() - t_start, 1)
    return finalize_replay_frame(out), tr, stats


def backend_frames(df: pd.DataFrame, tr: pd.DataFrame | None):
    """Backend store pair. Book: ts_ms,bid,ask,bid_qty,ask_qty (+ all other replay columns, level 1 keeps the backend names).
    Trades: ts_ms,price,qty,side('buy'|'sell'); ts_ms is shifted by +499 ms so the store's floor((ts-t0)/500) grid index equals the
    row of the bucket (t-500, t] the print belongs to (the store treats row i as [t0+i*500, +500))."""
    book = df.rename(columns={"bid_px": "bid", "ask_px": "ask"})
    book = book[["ts_ms", "bid", "ask", "bid_qty", "ask_qty"] + [c for c in REPLAY_COLUMNS
                if c not in ("ts_ms", "bid_px", "ask_px", "bid_qty", "ask_qty")]]
    prints = None
    if tr is not None and len(tr):
        t0 = int(df.ts_ms.iloc[0]) - STEP_MS
        b_end = t0 + (-(-(tr.ms.to_numpy() - t0) // STEP_MS)) * STEP_MS
        keep = b_end >= int(df.ts_ms.iloc[0])
        prints = pd.DataFrame({"ts_ms": (tr.ms.to_numpy() + STEP_MS - 1)[keep].astype(np.int64),
                               "price": tr.price.to_numpy()[keep], "qty": tr["size"].to_numpy()[keep],
                               "side": np.where(tr.buy.to_numpy()[keep], "buy", "sell")})
    return book, prints


def _num_rows(path: Path) -> int:
    try:
        import pyarrow.parquet as pq
        return int(pq.ParquetFile(path).metadata.num_rows)
    except Exception:  # noqa: BLE001
        return 0


def _atomic_parquet(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def _convert_worker(args):
    """One day (runs in a worker process). RESUME unit: a day whose parquet already exists with Bybit/5-level metadata is skipped."""
    sym, d, raw, out, backend_out, overwrite = args
    try:
        dest = Path(out) / sym / f"{d}.parquet"
        short = sym.removesuffix("USDT")
        bfile = Path(backend_out) / f"{short}_{d}.parquet" if backend_out else None
        if dest.exists() and not overwrite and (bfile is None or bfile.exists()):
            meta = read_day_meta(dest)
            if meta.get("venue") == "bybit" and meta.get("levels") == N_LEVELS and not meta.get("synthetic", False):
                return d, "skip", None
        bz = book_path(Path(raw), sym, d)
        tz = trade_path(Path(raw), sym, d)
        if not bz.exists():
            return d, "missing-book", None
        df, tr, st = convert_day(bz, tz if tz.exists() else None, d)
        meta = {"synthetic": False, "venue": "bybit", "levels": N_LEVELS, "source_depth": "ob500", "symbol": sym, **st}
        write_day(df, Path(out), sym, d, meta)
        if backend_out:
            book, prints = backend_frames(df, tr)
            bo = Path(backend_out)
            bo.mkdir(parents=True, exist_ok=True)
            _atomic_parquet(book, bfile)
            if prints is not None:
                _atomic_parquet(prints, bo / f"{short}_{d}_trades.parquet")
        return d, "ok", st
    except Exception as e:  # noqa: BLE001 - one bad day must not abort the run
        import traceback
        traceback.print_exc()
        return d, f"error: {type(e).__name__}: {e}", None


def _report_day(d: str, status: str, st: dict | None) -> None:
    if st:
        log(f"{d}: {st['rows']} rows, gaps={st['gap_buckets']}, msgs={st['messages']} snaps={st['snapshots']} resync={st['resyncs']} "
            f"u_gaps={st['u_gaps']} crossed={st['crossed_buckets']} invalid={st['invalid_book_buckets']} trades={st['trades']} "
            f"({st['seconds']}s)")
    else:
        log(f"{d}: {status}")


def convert_bybit(symbols: list[str], start: str, end: str, raw: Path, out: Path, backend_out: str | None, jobs: int,
                  delete_raw: bool, overwrite: bool) -> list[str]:
    """Output <out>/<SYM>/<YYYY-MM-DD>.parquet (ts_ms = bucket END, UTC; bucket k covers (k*500-500, k*500]) + MANIFEST.json.
    `backend_out` also writes the backend store pair (BTC_<date>.parquet book + BTC_<date>_trades.parquet prints). Returns failed days."""
    from concurrent.futures import ProcessPoolExecutor
    failed = []
    for sym in symbols:
        days = date_range(start, end)
        tasks = [(sym, d, str(raw), str(out), backend_out, overwrite) for d in days]
        results = {}
        if jobs > 1:
            with ProcessPoolExecutor(jobs) as ex:
                for d, status, st in ex.map(_convert_worker, tasks):
                    results[d] = (status, st)
                    _report_day(d, status, st)
        else:
            for t in tasks:
                d, status, st = _convert_worker(t)
                results[d] = (status, st)
                _report_day(d, status, st)
        mp = Path(out) / sym / "MANIFEST.json"
        man = json.loads(mp.read_text()) if mp.exists() else {}
        man.update({"synthetic": False, "venue": "bybit", "source": "bybit_linear_ob500", "levels": N_LEVELS,
                    "source_depth": "ob500", "symbol": sym})
        man.setdefault("days", {})
        for d, (status, st) in results.items():
            if status == "ok":
                man["days"][d] = {k: st[k] for k in ("rows", "messages", "snapshots", "resyncs", "u_gaps", "u_restarts", "ts_back",
                                                    "invalid_book_buckets", "crossed_buckets", "gap_buckets", "trades", "trades_dropped", "trades_file_missing")}
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(man, indent=2))
        if backend_out:
            written = [d for d, (s_, _) in results.items() if s_ in ("ok", "skip")]
            if written:
                bm = Path(backend_out) / "manifest.json"
                bman = json.loads(bm.read_text()) if bm.exists() else {}
                ents = [e for e in bman.get("files", []) if isinstance(e, dict)]
                if bman.get("synthetic", True) or "SYNTHETIC" in str(bman.get("note", "")) or any(e.get("synthetic") for e in ents):
                    ents = [e for e in ents if not e.get("synthetic")]   # stale synthetic demo store: drop its files from the listing
                short = sym.removesuffix("USDT")
                have = {(e.get("symbol"), e.get("date")): e for e in ents}
                for d in written:
                    if (Path(backend_out) / f"{short}_{d}.parquet").exists():
                        have[(short, d)] = {"symbol": short, "date": d, "synthetic": False, "venue": "bybit",
                                            "rows": int((results[d][1] or {}).get("rows") or _num_rows(Path(out) / sym / f"{d}.parquet"))}
                bman.pop("note", None)
                bman.update({"synthetic": False, "source": "bybit_linear_ob500", "levels": N_LEVELS,
                             "files": sorted(have.values(), key=lambda e: (e["symbol"], e["date"]))})
                bm.write_text(json.dumps(bman, indent=2))
        failed += [f"{sym} {d}: {st_}" for d, (st_, _) in results.items() if st_.startswith("error") or st_ == "missing-book"]
        if delete_raw:
            for d, (status, _) in results.items():
                if status == "ok":
                    book_path(Path(raw), sym, d).unlink(missing_ok=True)
                    trade_path(Path(raw), sym, d).unlink(missing_ok=True)
    return failed


def stage_data(cfg: dict, a) -> None:
    """download (resumable) + convert (per-day skip) Bybit days for cfg data.symbol / data.start..data.end."""
    d = cfg["data"]
    syms = [s for s in (a.symbol or d["symbol"]).split(",") if s]
    raw = Path(a.raw) if a.raw else default_raw_dir()
    out = Path(a.out) if a.out else storage_path(d["replay_dir"])
    if d.get("synthetic") and not a.force_real:
        raise SystemExit("this config has data.synthetic=true (synthetic replay_dir); use the `synthetic` stage, or pass --force-real")
    if a.check:
        n = download_bybit(syms, d["start"], d["end"], a.kinds.split(","), raw, check=True)
        sys.exit(1 if n else 0)
    if not a.no_download:
        n = download_bybit(syms, d["start"], d["end"], a.kinds.split(","), raw)
        if n:
            log(f"WARNING: {n} download(s) failed (re-run the same command to resume them)")
    if not a.no_convert:
        failed = convert_bybit(syms, d["start"], d["end"], raw, out, a.backend_out, a.jobs, a.delete_raw, a.overwrite)
        if failed:
            raise SystemExit("FAILED days:\n  " + "\n  ".join(failed) + "\n(re-run the same command: finished days are skipped)")


def replay_complete(cfg: dict) -> bool:
    d = cfg["data"]
    rdir = storage_path(d["replay_dir"]) / d["symbol"]
    return all((rdir / f"{x}.parquet").exists() for x in date_range(d["start"], d["end"]))


# =====================================================================================================================
# 10. NEWS: HF download/prepare/verify (market-wide stock headlines), synthetic headlines, FinBERT scoring, leak-free step features
# =====================================================================================================================
# Required dataset: Brianferrell787/financial-news-multisource, folder data/yahoo_finance_felixdrinkall/ (card: minute-level, 2017-2023,
# gated with AUTOMATIC approval, research use only). HONEST SCOPE: this is STOCK news used as MARKET-WIDE SENTIMENT (aggregated over all
# tickers, never matched to the traded crypto). Experiment E2 (and its placebo E2p) measures whether it helps; no news-alpha claim is made.
HF_REPO = "Brianferrell787/financial-news-multisource"
NEWS_SUBSET = "yahoo_finance_felixdrinkall"
MIN_NEWS_PER_DAY = 20
POS = ["surges", "beats", "record", "upgrade", "gains", "strong growth", "profit rises", "bullish rally", "approves"]
NEG = ["plunges", "misses", "downgrade", "losses", "lawsuit", "weak demand", "profit falls", "bearish selloff", "probe"]
NEU = ["announces", "schedules", "files report", "appoints", "reiterates", "holds meeting", "updates guidance format"]
POS_WORDS = {"surges", "beats", "record", "upgrade", "gains", "growth", "rises", "rally", "approves", "bullish"}
NEG_WORDS = {"plunges", "misses", "downgrade", "losses", "lawsuit", "weak", "falls", "selloff", "probe", "bearish"}


def news_raw_dir() -> Path:
    return STORAGE / "raw" / "news" / "hf"


def news_parquet() -> Path:
    return STORAGE / "news" / "news.parquet"


def synthetic_news(start: str, end: str, per_day: int, seed: int, out: Path) -> Path:
    rng = np.random.default_rng(seed)
    rows = []
    for d in date_range(start, end):
        t0 = day_start_ms(d)
        for ms in np.sort(rng.integers(0, 24 * 3600 * 1000, per_day)):
            kind = rng.choice(3, p=[0.3, 0.3, 0.4])
            word = rng.choice([POS, NEG, NEU][kind])
            h = f"ILLUSTRATIVE: Company {rng.integers(1, 99)} {word} (synthetic headline, unrelated to the instrument)"
            rows.append((hashlib.md5(f"{d}{ms}{h}".encode()).hexdigest()[:16], pd.Timestamp(t0 + int(ms), unit="ms", tz="UTC"), h))
    df = pd.DataFrame(rows, columns=["news_id", "published_at_utc", "headline"])
    df["tickers"] = [["SYNTH"]] * len(df)
    df["source"] = "synthetic"      # labelled: never real news
    df["raw_tz_assumed"] = "UTC"
    df["time_precision"] = "ms"
    df["news_matched"] = False
    df["news_scope"] = "market_wide"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return out


def _friendly_hf_error(e: Exception) -> str:
    return ("Could not download the Hugging Face dataset.\n"
            f"  reason: {type(e).__name__}: {str(e)[:200]}\n"
            "  1) Create a free account and a READ token at https://huggingface.co/settings/tokens\n"
            "  2) Colab: add it as a Secret named HF_TOKEN and run  os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')\n"
            "     Laptop: run  huggingface-cli login  in YOUR terminal (never paste a token into a chat) or export HF_TOKEN=...\n"
            f"  3) Open https://huggingface.co/datasets/{HF_REPO} while logged in and accept the terms (gated, automatic approval).\n"
            "  4) Re-run this command.")


def download_hf(subset: str) -> Path:
    """Download ONLY data/<subset>/*.parquet into <storage>/raw/news/hf (snapshot_download resumes / skips files that are complete)."""
    try:
        from huggingface_hub import HfApi, get_token, snapshot_download
    except ImportError:
        raise SystemExit("huggingface_hub missing: pip install huggingface_hub")
    raw = news_raw_dir()
    if not get_token():
        raise SystemExit("Not logged in to Hugging Face (no HF_TOKEN / cached login found).\n" + _friendly_hf_error(RuntimeError("no token found")))
    try:
        HfApi().whoami()
        raw.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=HF_REPO, repo_type="dataset", allow_patterns=[f"data/{subset}/*.parquet"], local_dir=str(raw))
    except Exception as e:                                   # gated / 401 / 403 / network
        raise SystemExit(_friendly_hf_error(e))
    shards = sorted((raw / "data" / subset).glob("*.parquet"))
    if not shards:
        raise SystemExit(f"no parquet shards found under {raw / 'data' / subset} (terms not accepted, or the subset name is wrong)")
    log(f"downloaded {len(shards)} shard(s), {sum(p.stat().st_size for p in shards) / 1e6:.1f} MB -> {raw / 'data' / subset}")
    return raw / "data" / subset


def _parse_extra(x) -> dict:
    if isinstance(x, dict):
        return x
    try:
        return json.loads(x) if isinstance(x, str) and x else {}
    except Exception:  # noqa: BLE001
        return {}


def _tickers(v) -> list[str]:
    if v is None:
        return []
    if isinstance(v, str):
        v = [t for t in v.replace(";", ",").split(",")]
    try:
        return [str(t).strip().upper() for t in v if str(t).strip()]
    except TypeError:
        return []


def prepare_hf(subset: str, out: Path, start: str | None, end: str | None, keep_day_level: bool = False, dedupe_min: int = 10) -> Path:
    """Shards -> news.parquet (prepared schema: news_id, published_at_utc, headline, tickers, source, raw_tz_assumed, time_precision,
    news_matched, news_scope). Day-level rows are EXCLUDED by default (they have no intraday time)."""
    shards = sorted((news_raw_dir() / "data" / subset).glob("*.parquet"))
    if not shards:
        raise SystemExit(f"no shards in {news_raw_dir() / 'data' / subset}; run the news-download stage first")
    df = pd.concat([pd.read_parquet(p, columns=["date", "text", "extra_fields"]) for p in shards], ignore_index=True)
    n0 = len(df)
    ts = pd.to_datetime(df["date"], errors="coerce", utc=True)
    df = df.assign(ts=ts).dropna(subset=["ts"])
    if start:
        df = df[df.ts >= pd.Timestamp(start, tz="UTC")]
    if end:
        df = df[df.ts < pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)]
    ex = df["extra_fields"].map(_parse_extra)
    prec = ex.map(lambda d: str(d.get("time_precision", "unknown")).lower())
    is_day = prec.str.contains("day|date", regex=True) | prec.isin(["d"])
    log(f"rows read {n0}, in window {len(df)}, time_precision values: {prec.value_counts().head(8).to_dict()}")
    df = df.assign(time_precision=prec.where(~is_day, "day"), tickers=ex.map(lambda d: _tickers(d.get("stocks", d.get("tickers")))),
                   source=ex.map(lambda d: str(d.get("publisher") or "yahoo_finance")))
    if not keep_day_level:
        log(f"excluding {int(is_day.sum())} day-level rows (no intraday time)")
        df = df[df.time_precision != "day"]
    head = df["text"].astype(str).str.strip().str.slice(0, 400)
    df = df.assign(headline=head).sort_values("ts")
    key = df.headline.str.lower().str.replace(r"\W+", " ", regex=True)
    prev = df.groupby(key)["ts"].diff()
    dup = prev.notna() & (prev < pd.Timedelta(minutes=dedupe_min))
    log(f"dropping {int(dup.sum())} duplicate headlines (same text within {dedupe_min} min)")
    df = df[~dup]
    res = pd.DataFrame({
        "news_id": [hashlib.md5(f"{t}{h}".encode()).hexdigest()[:16] for t, h in zip(df.ts.astype(str), df.headline)],
        "published_at_utc": df.ts.to_numpy(), "headline": df.headline.to_numpy(), "tickers": df.tickers.to_numpy(),
        "source": "yahoo_finance_felixdrinkall", "raw_tz_assumed": "UTC", "time_precision": df.time_precision.to_numpy(),
        "news_matched": False, "news_scope": "market_wide"})
    res["published_at_utc"] = pd.to_datetime(res["published_at_utc"], utc=True)
    res = res.drop_duplicates("news_id")
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_parquet(out, index=False)
    log(f"wrote {len(res)} rows ({res.published_at_utc.min()} .. {res.published_at_utc.max()}) -> {out}")
    log("REMINDER: stock news, market-wide sentiment only (not ticker-matched to the crypto). Run verify to check the window.")
    return out


def verify_news(path: Path, start: str, end: str, min_per_day: int) -> int:
    """Per-day headline counts + hour-of-day histogram for [start, end]; returns 1 if any day has < min_per_day headlines."""
    if not path.exists():
        log(f"{path} not found; run the news-download stage first")
        return 2
    df = pd.read_parquet(path, columns=["published_at_utc", "time_precision"])
    ts = pd.to_datetime(df.published_at_utc, utc=True)
    days = date_range(start, end)
    per_day = ts.dt.strftime("%Y-%m-%d").value_counts()
    bad = []
    log(f"headlines per day, window {start}..{end} (need >= {min_per_day}/day):")
    for d in days:
        c = int(per_day.get(d, 0))
        flag = "" if c >= min_per_day else "   <-- TOO FEW"
        if c < min_per_day:
            bad.append(d)
        log(f"  {d}  {c:6d}{flag}")
    w = ts[(ts >= pd.Timestamp(start, tz="UTC")) & (ts < pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1))]
    log("hour-of-day (UTC) histogram in window:")
    h = w.dt.hour.value_counts().reindex(range(24), fill_value=0)
    mx = max(int(h.max()), 1)
    for hr, c in h.items():
        log(f"  {hr:02d}h {int(c):7d} {'#' * int(40 * c / mx)}")
    if bad:
        log(f"\nFAIL: {len(bad)} of {len(days)} days below {min_per_day} headlines (first: {bad[:5]}). The subset does NOT cover this window; "
            "shorten data.start/data.end or set news.enabled=false.")
        return 1
    log(f"\nOK: all {len(days)} days have >= {min_per_day} headlines.")
    return 0


def stage_news_download(cfg: dict, a) -> None:
    """Required news data. RESUME: shards already on disk are not re-downloaded; news.parquet is only re-prepared if the window changed."""
    d = cfg["data"]
    start, end = d["start"], d["end"]
    if a.source == "synthetic":
        out = Path(a.out) if a.out else STORAGE / "news" / "synthetic_news.parquet"
        log(f"[SYNTHETIC] wrote {synthetic_news(start, end, a.per_day, a.news_seed, out)}")
        return
    out = Path(a.out) if a.out else news_parquet()
    shards = sorted((news_raw_dir() / "data" / a.subset).glob("*.parquet"))
    mk = out.with_suffix(".prepared.json")
    want = {"subset": a.subset, "start": start, "end": end, "keep_day_level": bool(a.keep_day_level)}
    if not a.verify_only:
        if shards and not FRESH:
            log(f"news shards already downloaded ({len(shards)} file(s)), skipping the download")
        else:
            download_hf(a.subset)
        if out.exists() and mk.exists() and read_json(mk) == want and not FRESH:
            log(f"{out} already prepared for {start}..{end}, skipping")
        else:
            prepare_hf(a.subset, out, start, end, a.keep_day_level)
            write_json(mk, want)
    rc = verify_news(out, start, end, a.min_per_day)
    if rc:
        raise SystemExit(rc)


def lexicon_scores(texts: list[str]) -> np.ndarray:
    out = np.zeros((len(texts), 3), np.float32)        # (pos, neg, neu) like FinBERT order
    for i, t in enumerate(texts):
        w = {x.strip("(),.:").lower() for x in t.split()}
        p, n = len(w & POS_WORDS), len(w & NEG_WORDS)
        tot = p + n + 1.0
        out[i] = (p / tot * 0.9, n / tot * 0.9, 1 - 0.9 * (p + n) / tot)
    return out


def finbert_scores(texts: list[str], batch_size: int = 32, max_tokens: int = 64, device: str | None = None) -> np.ndarray:
    """ProsusAI/finbert (CC BY-NC-SA 4.0), FROZEN (inference only): the only pretrained model in this project.
    Output columns: positive, negative, neutral (ProsusAI label order)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("ProsusAI/finbert")
    mdl = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert").eval()
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    mdl.to(dev)
    order = np.argsort([len(t) for t in texts])           # length-sorted batches = much faster
    out = np.zeros((len(texts), 3), np.float32)
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            ids = order[i:i + batch_size]
            enc = tok([texts[k] for k in ids], padding=True, truncation=True, max_length=max_tokens, return_tensors="pt").to(dev)
            out[ids] = torch.softmax(mdl(**enc).logits, -1).cpu().numpy()
    return out


def score_texts(texts: list[str], backend: str, **kw) -> np.ndarray:
    return lexicon_scores(texts) if backend == "lexicon" else finbert_scores(texts, **kw)


def news_step_features(ts_ms: np.ndarray, avail_ms: np.ndarray, score: np.ndarray, half_life_min: float = 30.0) -> np.ndarray:
    """ts_ms: step times (ascending); avail_ms: publication + delay, score in [-1, 1]. Fully vectorised over steps.
    5-d vector: decayed_score (30 min half-life), count_30m, minutes_since_last (cap 240), has_news, max_abs_score_30m.
    Leak-free: at step t only items with published_at + delay <= t are visible."""
    n = len(ts_ms)
    out = np.zeros((n, 5), np.float32)
    out[:, 2] = 240.0
    if len(avail_ms) == 0:
        return out
    o = np.argsort(avail_ms, kind="stable")
    a, s = avail_ms[o].astype(np.int64), score[o].astype(np.float64)
    lam = np.log(2) / (half_life_min * 60_000.0)
    # decayed sum right after each event (recursive over events only: far fewer than steps)
    D = np.empty(len(a))
    acc, last = 0.0, a[0]
    for i in range(len(a)):
        acc = acc * np.exp(-lam * (a[i] - last)) + s[i]
        D[i], last = acc, a[i]
    hi = np.searchsorted(a, ts_ms, side="right")           # number of events visible at t (avail <= t)
    lo = np.searchsorted(a, ts_ms - 30 * 60_000, side="right")
    has = hi > 0
    k = np.maximum(hi - 1, 0)
    dt = (ts_ms - a[k]).astype(np.float64)
    out[:, 0] = np.where(has, D[k] * np.exp(-lam * dt), 0.0)
    out[:, 1] = hi - lo
    out[:, 2] = np.where(has, np.minimum(dt / 60_000.0, 240.0), 240.0)
    out[:, 3] = (hi - lo > 0).astype(np.float32)
    # windowed max |score| via sparse table
    absr = np.abs(s)
    levels = [absr]
    j = 1
    while (1 << j) <= len(absr):
        prev = levels[-1]
        levels.append(np.maximum(prev[:-(1 << (j - 1))], prev[(1 << (j - 1)):]))
        j += 1
    cnt = hi - lo
    mx = np.zeros(n)
    m = cnt > 0
    if m.any():
        lg = np.floor(np.log2(cnt[m])).astype(int)
        l_, h_ = lo[m], hi[m]
        vals = np.empty(m.sum())
        for lev in np.unique(lg):
            sel = lg == lev
            tab = levels[lev]
            vals[sel] = np.maximum(tab[l_[sel]], tab[h_[sel] - (1 << lev)])
        mx[m] = vals
    out[:, 4] = mx
    return out


def stage_news_score(cfg: dict, a) -> None:
    """Score news headlines ONCE (cached by news_id) and build the per-step 5-d news features for each split.
    MARKET-WIDE sentiment: every headline feeds one score stream; at step t only headlines with published + 60 s <= t are used.
    Outputs: <storage>/news/news_scores.parquet (cache: news_id, pos, neg, neu, score, backend), <run>/news/news_{split}.npy (N,5 scaled)
    and the PLACEBO news_placebo_{split}.npy (same arrival times, scores shuffled across headlines) used by ladder run E2p.
    RESUME: the score cache is flushed every --chunk headlines (an interrupted FinBERT run continues with the unscored rest; note batches are
    length-sorted per chunk, so padding differs from a single-pass run only at float-noise level); a finished stage is skipped."""
    nc = cfg["news"]
    backend = a.backend or nc["backend"]
    news_path = a.news or str(storage_path(nc["path"]))
    ndir = run_dir(cfg, "news")
    up = upstream_id(cfg)
    chash = stable_hash({"news": nc, "backend": backend, "start": cfg["data"]["start"], "end": cfg["data"]["end"], "seed": cfg["seed"],
                         "path": news_path, "limit": a.limit, "shift": a.time_shift_days, **up})
    fresh_stage(cfg, "news-score", paths=[ndir])
    ndir = run_dir(cfg, "news")
    if is_done(cfg, "news-score", chash) and (ndir / "news_meta.json").exists():
        log("news-score already done for this config (use --fresh to redo)")
        return
    if not Path(news_path).exists():
        raise SystemExit(f"{news_path} not found. Real news: run the news-download stage (needs HF_TOKEN). Or use --set news.enabled=false --set policy.use_news=false.")
    news = pd.read_parquet(news_path)
    if nc.get("matched") or nc.get("scope") == "matched":
        if not nc["matched"] or nc["scope"] != "matched" or cfg["data"]["symbol"] != "BTCUSDT":
            raise ValueError("BTC matching requires both news.matched=true and news.scope=matched")
        news = news[news.headline.str.contains(r"(?i)\b(?:bitcoin|btc(?:usdt|usd)?)\b", na=False)]
    if "time_precision" in news:
        news = news[~news.time_precision.isin(["day", "date"])]
    if a.time_shift_days < 0 or nc["delay_s"] < 0:
        raise ValueError("negative news delay would expose future information")
    t_lo = pd.Timestamp(cfg["data"]["start"], tz="UTC") - pd.Timedelta(days=1)       # only headlines that can matter for this window
    t_hi = pd.Timestamp(cfg["data"]["end"], tz="UTC") + pd.Timedelta(days=2)
    news = news[(news.published_at_utc >= t_lo) & (news.published_at_utc < t_hi)]
    if news.empty:
        raise SystemExit(f"no headlines inside the configured window {cfg['data']['start']}..{cfg['data']['end']}; run news-download (verify)")
    if a.limit and len(news) > a.limit:
        news = news.sample(a.limit, random_state=cfg["seed"]).sort_values("published_at_utc")
    cache_p = STORAGE / "news/news_scores.parquet"
    cols = ["news_id", "pos", "neg", "neu", "score", "backend"]
    cache = pd.read_parquet(cache_p) if cache_p.exists() else pd.DataFrame(columns=cols)
    cache = cache[cache.backend == backend]
    todo = news[~news.news_id.isin(cache.news_id)]
    t0 = time.time()
    chunk = max(1, int(a.chunk))
    for c0 in range(0, len(todo), chunk):
        part = todo.iloc[c0:c0 + chunk]
        sc = score_texts(part.headline.tolist(), backend, batch_size=nc["batch_size"], max_tokens=nc["max_tokens"]) if backend == "finbert" \
            else score_texts(part.headline.tolist(), backend)
        new = pd.DataFrame({"news_id": part.news_id.to_numpy(), "pos": sc[:, 0], "neg": sc[:, 1], "neu": sc[:, 2],
                            "score": sc[:, 0] - sc[:, 1], "backend": backend})
        old_all = pd.read_parquet(cache_p) if cache_p.exists() else new.iloc[:0]
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_p.with_name(cache_p.name + ".tmp")
        pd.concat([old_all, new]).drop_duplicates(["news_id", "backend"]).to_parquet(tmp, index=False)
        os.replace(tmp, cache_p)                                 # atomic: a kill never corrupts the score cache
        cache = pd.concat([cache, new])
        log(f"  scored {min(c0 + chunk, len(todo))}/{len(todo)} new headlines ({time.time() - t0:.0f}s)")
    log(f"scored {len(todo)} new / {len(news)} headlines with backend={backend} in {time.time() - t0:.1f}s (rest from cache)")
    j = news.merge(cache[["news_id", "score"]], on="news_id")
    avail = pd.to_datetime(j.published_at_utc, utc=True).dt.as_unit("ms").astype("int64").to_numpy() + int(nc["delay_s"] * 1000) \
        + int(a.time_shift_days * 86_400_000)
    if not np.isfinite(j.score).all() or (j.score.abs()>1).any() or j.published_at_utc.isna().any():
        raise ValueError("invalid news timeline")
    if backend == "finbert" and nc.get("matched"):
        timeline = j[["headline", "score", "published_at_utc"]].copy()
        timeline["available_ms"] = avail
        timeline["symbol"] = "BTCUSDT"
        _atomic_parquet(timeline, ndir / "btc_finbert.parquet")
    fdir = run_dir(cfg, "features", create=False)
    train_stats = None
    rng = np.random.default_rng(int(nc.get("placebo_seed", 0)))
    plc_score = rng.choice([-1., 1.], len(j)) * j.score.to_numpy()             # PLACEBO: randomise signs without using future scores
    for name in ("train", "val", "test"):
        ts = np.load(fdir / name / "meta.npz")["ts_ms"]
        feats = news_step_features(ts, avail, j.score.to_numpy(), nc["decay_halflife_min"])
        if name == "train":                              # standardise on TRAIN only
            mu, sd = feats.mean(0), feats.std(0)
            sd[sd < 1e-6] = 1.0
            train_stats = {"mean": mu.tolist(), "std": sd.tolist()}
        np.save(ndir / f"news_{name}.npy", ((feats - np.asarray(train_stats["mean"])) / np.asarray(train_stats["std"])).astype(np.float32))
        pf = news_step_features(ts, avail, plc_score, nc["decay_halflife_min"])
        np.save(ndir / f"news_placebo_{name}.npy", ((pf - np.asarray(train_stats["mean"])) / np.asarray(train_stats["std"])).astype(np.float32))
        log(f"  {name}: share of steps with news in last 30 min = {float((feats[:, 3] > 0).mean()):.3f}")
    write_json(ndir / "news_meta.json", {"backend": backend, "scaler": train_stats, "delay_s": nc["delay_s"], "n_headlines": int(len(j)),
                                         "matched": bool(nc["matched"]), "scope": nc.get("scope", "market_wide"), "source": nc.get("source", news_path), "path": news_path,
                                         "note": "lexicon backend is a smoke stub, not FinBERT" if backend == "lexicon" else "ProsusAI/finbert (CC BY-NC-SA 4.0)"})
    mark_done(cfg, "news-score", chash)


# =====================================================================================================================
# 11. QUOTE BUILDER + RULE EXPERTS (numpy only; the SAME code runs in the training env and in serving)
# =====================================================================================================================
def s_min_bp(mid: np.ndarray, env: dict, tick: float) -> np.ndarray:
    return np.maximum(env["min_spread_bp"], tick / mid * 1e4)


def decode(actions: np.ndarray, mid: np.ndarray, z: np.ndarray, env: dict, tick: float) -> dict:
    """Decode a policy action in [-1,1]^4 into a 2+2-level quote in basis points of mid and apply the risk layer.
    action = [center offset, full spread, bid L1 share, ask L1 share]
      offset_bp  = a0 * max_offset_bp                                  (in [-2, +2] bp)
      spread_bp  = s_min + (a1+1)/2 * (max_spread_bp - s_min)          (s_min = max(min_spread_bp, 1 tick), up to 10 bp)
      L1 share   = (a+1)/2 of the per-side volume goes to level 1, the rest to level 2 (level 2 is max(1 tick, level2_gap_bp) further)
    Risk layer: |z| >= Z_thr = inv_threshold_frac * Zmax  ->  quote only the inventory-reducing side (size 0 on the other side)."""
    a = np.clip(np.asarray(actions, dtype=np.float64), -1.0, 1.0)
    mid = np.asarray(mid, dtype=np.float64)
    off = a[:, 0] * env["max_offset_bp"]
    smin = s_min_bp(mid, env, tick)
    spread = smin + (a[:, 1] + 1.0) / 2.0 * np.maximum(env["max_spread_bp"] - smin, 0.0)
    half = spread / 2.0
    gap = np.ceil(np.maximum(env["level2_gap_bp"], tick / mid * 1e4) * mid / 1e4 / tick) * tick
    bid1 = np.floor(mid * (1 + (off - half) / 1e4) / tick) * tick
    ask1 = np.ceil(mid * (1 + (off + half) / 1e4) / tick) * tick
    ask1 = np.maximum(ask1, bid1 + tick)
    zmax = env["max_inventory"]
    vol = env["volume_per_side_frac"] * zmax
    sb, sa = (a[:, 2] + 1.0) / 2.0, (a[:, 3] + 1.0) / 2.0
    zthr = env["inv_threshold_frac"] * zmax
    bid_on = (z < zthr).astype(np.float64)       # long beyond threshold: stop buying
    ask_on = (z > -zthr).astype(np.float64)
    return {"bid1": bid1, "bid2": bid1 - gap, "ask1": ask1, "ask2": ask1 + gap,
            "sb1": vol * sb * bid_on, "sb2": vol * (1 - sb) * bid_on, "sa1": vol * sa * ask_on, "sa2": vol * (1 - sa) * ask_on,
            "center_bp": off, "half_spread_bp": half, "bid_split": sb, "ask_split": sa,
            "bid_enabled": bid_on > 0, "ask_enabled": ask_on > 0}


def encode(center_bp, half_bp, bid_split, ask_split, mid, env: dict, tick: float) -> np.ndarray:
    """Inverse of decode (used to turn rule-expert quotes into actions). Inputs broadcastable arrays; returns (n,4)."""
    mid = np.asarray(mid, dtype=np.float64)
    smin = s_min_bp(mid, env, tick)
    a0 = np.clip(np.asarray(center_bp) / env["max_offset_bp"], -1, 1)
    a1 = np.clip(2 * (2 * np.asarray(half_bp) - smin) / np.maximum(env["max_spread_bp"] - smin, 1e-9) - 1, -1, 1)
    a2 = np.clip(2 * np.asarray(bid_split) - 1, -1, 1)
    a3 = np.clip(2 * np.asarray(ask_split) - 1, -1, 1)
    return np.stack(np.broadcast_arrays(a0, a1, a2, a3), axis=1).astype(np.float32)


# ---- rule experts FOIC / LIIC / LTIIC. z is normalised inventory z/Zmax; a, b*z, c are in bp of mid.
def y_hat(p_up: np.ndarray, p_down: np.ndarray, thr: float) -> np.ndarray:
    return np.where(p_up > thr, 1.0, np.where(p_down > thr, -1.0, 0.0))


def _splits(zn: np.ndarray):
    """Favour (70% on level 1) the side that reduces inventory; 50/50 when flat."""
    ask_fav = np.where(zn > 0.05, 0.7, 0.5)
    bid_fav = np.where(zn < -0.05, 0.7, 0.5)
    return bid_fav, ask_fav


def ltiic_actions(raw: dict, params: dict, env_cfg: dict, tick: float, c_override: float | None = None) -> np.ndarray:
    """LTIIC: ask = m + a + b*z + c*y_hat, bid = m - a + b*z + c*y_hat, y_hat in {-1,0,1} from the 1-minute signal (threshold 0.55)."""
    a, b = params["a"], params["b"]
    c = params["c"] if c_override is None else c_override
    y = y_hat(raw["p_up_1m"], raw["p_down_1m"], params.get("signal_threshold", 0.55))
    zn = raw["z_norm"]
    center = b * zn + c * y
    bs, as_ = _splits(zn)
    return encode(center, np.full_like(zn, a), bs, as_, raw["mid"], env_cfg, tick)


def liic_actions(raw, params, env_cfg, tick):
    """LIIC: LTIIC with c = 0 (inventory-only skew)."""
    return ltiic_actions(raw, params, env_cfg, tick, c_override=0.0)


def foic_actions(raw: dict, params: dict, env_cfg: dict, tick: float) -> np.ndarray:
    """FOIC(d): quote at the current best bid / best ask; one-sided beyond |z| > d (enforced by the env risk layer with Z_thr = d)."""
    mid = raw["mid"]
    half = (raw["ask"] - raw["bid"]) / mid * 1e4 / 2.0
    center = ((raw["ask"] + raw["bid"]) / 2.0 - mid) / mid * 1e4
    zn = raw["z_norm"]
    bs, as_ = _splits(zn)
    return encode(center, half, bs, as_, mid, env_cfg, tick)


EXPERTS = {"foic": foic_actions, "liic": liic_actions, "ltiic": ltiic_actions}


# =====================================================================================================================
# 12. LightGBM signal heads: params, calibration, metrics, SignalModel (used by training AND serving)
# =====================================================================================================================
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


# =====================================================================================================================
# 13. NEURAL NETWORKS (torch is imported lazily: classes are built once by _nn() so `import quoteo_train` needs only numpy + pandas)
# =====================================================================================================================
@lru_cache(maxsize=None)
def _nn() -> SimpleNamespace:
    """Builds and caches the torch modules: MarketEncoder (TCN / TCN+feature-axis MHA / Transformer), FusionMLP, SAC+BC, TD3+BC."""
    import torch
    from torch import nn

    LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0
    SIG, NEWS, PRIV = 12, 5, 8

    class CausalConv1d(nn.Module):
        def __init__(self, cin, cout, k, dilation):
            super().__init__()
            self.pad = (k - 1) * dilation
            self.conv = nn.Conv1d(cin, cout, k, dilation=dilation)

        def forward(self, x):
            return self.conv(nn.functional.pad(x, (self.pad, 0)))

    class TCNBlock(nn.Module):
        def __init__(self, cin, cout, dilation, dropout):
            super().__init__()
            self.c1, self.c2 = CausalConv1d(cin, cout, 3, dilation), CausalConv1d(cout, cout, 3, dilation)
            self.act, self.drop = nn.GELU(), nn.Dropout(dropout)
            self.res = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

        def forward(self, x):
            h = self.drop(self.act(self.c1(x)))
            h = self.drop(self.act(self.c2(h)))
            return self.act(h + self.res(x))

    class TCN(nn.Module):
        def __init__(self, cin, channels, layers, dropout):
            super().__init__()
            self.blocks = nn.Sequential(*[TCNBlock(cin if i == 0 else channels, channels, 2 ** i, dropout) for i in range(layers)])

        def forward(self, x):          # (B, C, L)
            return self.blocks(x)

    class MarketEncoder(nn.Module):
        """Window (B, L, F) of scaled features -> embedding (B, embed_dim) + 4 horizon heads (B, 4, 3).
        kinds: tcn (E1, IMM-lite: causal dilated TCN), tcn_mha (E3: TCN then MULTI-HEAD attention over the FEATURE axis, tokens = the F
        features each embedded from its L-step history, residual H' = attn(H_hat) + x, then FC), transformer (E3b: time Transformer, mean pooling)."""

        def __init__(self, kind: str = "tcn_mha", n_features: int = F, seq_len: int = 64, channels: int = 64, layers: int = 4,
                     d_model: int = 64, heads: int = 4, dropout: float = 0.1, embed_dim: int = 64):
            super().__init__()
            self.kind, self.n_features, self.seq_len, self.embed_dim = kind, n_features, seq_len, embed_dim
            if kind in ("tcn", "tcn_mha"):
                self.tcn = TCN(n_features, channels, layers, dropout)
            if kind == "tcn":
                self.out = nn.Sequential(nn.Linear(2 * channels, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim), nn.LayerNorm(embed_dim))
            elif kind == "tcn_mha":
                self.back = nn.Conv1d(channels, n_features, 1)                  # H_hat in R^{F x L}
                self.tok_h = nn.Linear(seq_len, d_model)
                self.tok_x = nn.Linear(seq_len, d_model)                        # embeds the raw history x (residual branch)
                self.feat_emb = nn.Parameter(torch.zeros(n_features, d_model))
                nn.init.normal_(self.feat_emb, std=0.02)
                self.mha = nn.MultiheadAttention(d_model, heads, dropout=dropout, batch_first=True)
                self.norm = nn.LayerNorm(d_model)
                self.out = nn.Sequential(nn.Flatten(), nn.Linear(n_features * d_model, embed_dim), nn.GELU(), nn.LayerNorm(embed_dim))
            elif kind == "transformer":
                self.inp = nn.Linear(n_features, d_model)
                self.pos = nn.Parameter(torch.zeros(seq_len, d_model))
                nn.init.normal_(self.pos, std=0.02)
                layer = nn.TransformerEncoderLayer(d_model, heads, 2 * d_model, dropout, batch_first=True, norm_first=True, activation="gelu")
                self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
                self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, embed_dim), nn.LayerNorm(embed_dim))
            else:
                raise ValueError(f"unknown encoder kind {kind}")
            self.heads = nn.ModuleList([nn.Linear(embed_dim, N_CLASSES) for _ in HORIZONS])

        def embed(self, x: torch.Tensor) -> torch.Tensor:      # x: (B, L, F)
            if self.kind == "tcn":
                h = self.tcn(x.transpose(1, 2))
                return self.out(torch.cat([h[:, :, -1], h.mean(-1)], dim=1))
            if self.kind == "tcn_mha":
                xt = x.transpose(1, 2)                          # (B, F, L)
                h_hat = self.back(self.tcn(xt))
                q = self.tok_h(h_hat) + self.feat_emb
                a, _ = self.mha(q, q, q, need_weights=False)
                return self.out(self.norm(a + self.tok_x(xt)))   # H' = attn + x
            z = self.enc(self.inp(x) + self.pos[: x.shape[1]])
            return self.out(z.mean(1))

        def forward(self, x):
            e = self.embed(x)
            return e, torch.stack([h(e) for h in self.heads], dim=1)   # (B, E), (B, 4, 3)

    class FusionMLP(nn.Module):
        """Fusion network (obs -> 256 -> 128, LayerNorm + GELU) with modality masking. Observation = concat(s_m [embed_dim],
        s_s [12 signal probs], s_n [5 news], s_p [8 private]). The signals / news blocks are replaced by a LEARNED mask token (+ a mask-flag
        input) with probability p during training, and permanently when a block is disabled (ablations, no-news twins)."""

        def __init__(self, embed_dim: int, hidden: tuple = (256, 128), sig_off: bool = False, news_off: bool = False):
            super().__init__()
            self.E, self.sig_off, self.news_off = embed_dim, sig_off, news_off
            self.obs_dim = embed_dim + SIG + NEWS + PRIV
            self.tok_sig = nn.Parameter(torch.zeros(SIG))
            self.tok_news = nn.Parameter(torch.zeros(NEWS))
            self.net = nn.Sequential(nn.Linear(self.obs_dim + 2, hidden[0]), nn.LayerNorm(hidden[0]), nn.GELU(),
                                     nn.Linear(hidden[0], hidden[1]), nn.LayerNorm(hidden[1]), nn.GELU())
            self.out_dim = hidden[1]

        def forward(self, obs: torch.Tensor, p_mask: float = 0.0) -> torch.Tensor:
            E = self.E
            m, s, n, p = obs[:, :E], obs[:, E:E + SIG], obs[:, E + SIG:E + SIG + NEWS], obs[:, E + SIG + NEWS:]
            B = obs.shape[0]
            ms = torch.full((B, 1), 1.0 if self.sig_off else 0.0, device=obs.device)
            mn = torch.full((B, 1), 1.0 if self.news_off else 0.0, device=obs.device)
            if p_mask > 0:
                ms = torch.maximum(ms, (torch.rand(B, 1, device=obs.device) < p_mask).float())
                mn = torch.maximum(mn, (torch.rand(B, 1, device=obs.device) < p_mask).float())
            s = torch.where(ms > 0, self.tok_sig.expand(B, -1), s)
            n = torch.where(mn > 0, self.tok_news.expand(B, -1), n)
            return self.net(torch.cat([m, s, n, p, ms, mn], dim=1))

    def soft_update(target, source, tau: float) -> None:
        """Polyak averaging theta_t <- (1-tau) theta_t + tau theta with fused foreach ops (about 3x faster than a Python loop)."""
        with torch.no_grad():
            tp, sp = list(target.parameters()), list(source.parameters())
            torch._foreach_mul_(tp, 1.0 - tau)
            torch._foreach_add_(tp, sp, alpha=tau)

    class SACActor(nn.Module):
        def __init__(self, embed_dim, hidden, sig_off, news_off):
            super().__init__()
            self.fusion = FusionMLP(embed_dim, tuple(hidden), sig_off, news_off)
            self.head = nn.Linear(self.fusion.out_dim, 8)

        def dist(self, obs, p_mask=0.0):
            mu, ls = self.head(self.fusion(obs, p_mask)).chunk(2, dim=-1)
            return mu, ls.clamp(LOG_STD_MIN, LOG_STD_MAX)

        def sample(self, obs, p_mask=0.0):
            mu, ls = self.dist(obs, p_mask)
            std = ls.exp()
            u = mu + std * torch.randn_like(mu)
            a = torch.tanh(u)
            logp = (-0.5 * ((u - mu) / std) ** 2 - ls - 0.5 * np.log(2 * np.pi)).sum(-1) - (2 * (np.log(2) - u - nn.functional.softplus(-2 * u))).sum(-1)
            return a, logp, torch.tanh(mu)

        @torch.no_grad()
        def act(self, obs: np.ndarray, deterministic: bool, device) -> np.ndarray:
            o = torch.from_numpy(np.asarray(obs, np.float32)).to(device)
            a, _, mean = self.sample(o)
            return (mean if deterministic else a).cpu().numpy()

    class QNet(nn.Module):
        def __init__(self, embed_dim, hidden, sig_off, news_off, act_dim=4):
            super().__init__()
            self.fusion = FusionMLP(embed_dim, tuple(hidden), sig_off, news_off)
            self.q = nn.Sequential(nn.Linear(self.fusion.out_dim + act_dim, hidden[1]), nn.GELU(), nn.Linear(hidden[1], 1))

        def forward(self, obs, act, p_mask=0.0):
            return self.q(torch.cat([self.fusion(obs, p_mask), act], dim=-1)).squeeze(-1)

    class SACBC:
        """Custom SAC with a fading behaviour-cloning term (our own loop: SB3's actor loss is not exposed).
        actor loss = (alpha * logp - Q(s, pi(s))) / mean|Q|  +  lambda_t * || tanh(mu(s)) - a_E(s) ||^2; lambda_t decays linearly from lambda0
        to 0 over `decay_frac` of the steps. Dividing by mean|Q| (TD3+BC normalisation) makes lambda independent of the reward units.
        Twin critics (each with its OWN fusion trunk), automatic entropy tuning, grad clipping."""
        algo = "sac"

        def __init__(self, embed_dim: int, pc: dict, device, sig_off: bool = False, news_off: bool = True, lr_scale: float = 1.0):
            self.pc, self.device = pc, device
            h = pc["hidden"]
            self.actor = SACActor(embed_dim, h, sig_off, news_off).to(device)
            self.q1, self.q2 = QNet(embed_dim, h, sig_off, news_off).to(device), QNet(embed_dim, h, sig_off, news_off).to(device)
            self.q1t, self.q2t = QNet(embed_dim, h, sig_off, news_off).to(device), QNet(embed_dim, h, sig_off, news_off).to(device)
            self.q1t.load_state_dict(self.q1.state_dict()); self.q2t.load_state_dict(self.q2.state_dict())
            self.log_alpha = torch.full((1,), float(np.log(pc.get("init_alpha", 0.1))), device=device, requires_grad=True)
            lr = pc["lr"] * lr_scale
            self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=lr)
            self.opt_q = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr)
            self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=lr)
            self.updates = 0

        def act(self, obs, deterministic=False, noise=0.0):
            return self.actor.act(obs, deterministic, self.device)

        def update(self, batch, bc_lambda: float) -> dict:
            pc = self.pc
            obs, act, rew, nobs, done, exp = batch
            alpha = self.log_alpha.exp().detach()
            with torch.no_grad():
                na, nlogp, _ = self.actor.sample(nobs)
                qt = torch.min(self.q1t(nobs, na), self.q2t(nobs, na)) - alpha * nlogp
                y = rew + pc["gamma"] * (1 - done) * qt
            pm = pc["mask_prob"]
            lq = nn.functional.mse_loss(self.q1(obs, act, pm), y) + nn.functional.mse_loss(self.q2(obs, act, pm), y)
            self.opt_q.zero_grad(set_to_none=True); lq.backward()
            nn.utils.clip_grad_norm_(list(self.q1.parameters()) + list(self.q2.parameters()), pc["grad_clip"]); self.opt_q.step()
            a_pi, logp, mean_a = self.actor.sample(obs, pm)
            q_pi = torch.min(self.q1(obs, a_pi), self.q2(obs, a_pi))
            qscale = q_pi.abs().mean().detach().clamp(min=1e-2)
            bc = ((mean_a - exp) ** 2).mean()
            la = (alpha * logp - q_pi).mean() / qscale + bc_lambda * bc
            self.opt_a.zero_grad(set_to_none=True); la.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), pc["grad_clip"]); self.opt_a.step()
            lal = -(self.log_alpha * (logp.detach() + pc["target_entropy"]).mean())
            self.opt_alpha.zero_grad(set_to_none=True); lal.backward(); self.opt_alpha.step()
            soft_update(self.q1t, self.q1, pc["tau"]); soft_update(self.q2t, self.q2, pc["tau"])
            self.updates += 1
            # detached 0-d tensors: converted to floats only when logged (no per-update host sync)
            return {"critic_loss": lq.detach(), "actor_loss": la.detach(), "bc_loss": bc.detach(), "alpha": alpha, "q_mean": q_pi.detach().mean()}

        def freeze_fusion(self):
            for m in (self.actor, self.q1, self.q2):
                for p in m.fusion.parameters():
                    p.requires_grad_(False)

        def state(self) -> dict:
            return {"actor": self.actor.state_dict(), "q1": self.q1.state_dict(), "q2": self.q2.state_dict(), "q1t": self.q1t.state_dict(),
                    "q2t": self.q2t.state_dict(), "log_alpha": self.log_alpha.detach().cpu(), "opt_a": self.opt_a.state_dict(),
                    "opt_q": self.opt_q.state_dict(), "opt_alpha": self.opt_alpha.state_dict(), "updates": self.updates}

        def load(self, st: dict, optimizers: bool = True, critics: bool = True):
            self.actor.load_state_dict(st["actor"])
            if critics:
                for k in ("q1", "q2", "q1t", "q2t"):
                    getattr(self, k).load_state_dict(st[k])
                self.log_alpha.data.copy_(st["log_alpha"].to(self.device))
            if optimizers and critics:
                for k in ("opt_a", "opt_q", "opt_alpha"):
                    getattr(self, k).load_state_dict(st[k])
                self.updates = st.get("updates", 0)

        def extra_state(self) -> dict:
            return {}

        def load_extra_state(self, st: dict) -> None:
            pass

    class TD3Actor(nn.Module):
        def __init__(self, embed_dim, hidden, sig_off, news_off):
            super().__init__()
            self.fusion = FusionMLP(embed_dim, tuple(hidden), sig_off, news_off)
            self.head = nn.Linear(self.fusion.out_dim, 4)

        def forward(self, obs, p_mask=0.0):
            return torch.tanh(self.head(self.fusion(obs, p_mask)))

    class TD3BC:
        """TD3 + behaviour cloning ("IMM-lite" baseline E1). Same fusion nets/buffer as SAC+BC, deterministic tanh actor.
        actor loss = -Q1(s, pi(s)) / mean|Q| + lambda_t * || pi(s) - a_E(s) ||^2   (updated every `policy_delay` critic updates)."""
        algo = "td3"

        def __init__(self, embed_dim: int, pc: dict, device, sig_off: bool = False, news_off: bool = True, lr_scale: float = 1.0):
            self.pc, self.device = pc, device
            h = pc["hidden"]
            self.actor, self.actor_t = TD3Actor(embed_dim, h, sig_off, news_off).to(device), TD3Actor(embed_dim, h, sig_off, news_off).to(device)
            self.q1, self.q2 = QNet(embed_dim, h, sig_off, news_off).to(device), QNet(embed_dim, h, sig_off, news_off).to(device)
            self.q1t, self.q2t = QNet(embed_dim, h, sig_off, news_off).to(device), QNet(embed_dim, h, sig_off, news_off).to(device)
            self.actor_t.load_state_dict(self.actor.state_dict())
            self.q1t.load_state_dict(self.q1.state_dict()); self.q2t.load_state_dict(self.q2.state_dict())
            lr = pc["lr"] * lr_scale
            self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=lr)
            self.opt_q = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr)
            self.updates = 0
            self._last = {"actor_loss": 0.0, "bc_loss": 0.0}

        @torch.no_grad()
        def act(self, obs, deterministic=False, noise=None):
            a = self.actor(torch.from_numpy(np.asarray(obs, np.float32)).to(self.device)).cpu().numpy()
            if not deterministic:
                a = np.clip(a + (self.pc["explore_noise"] if noise is None else noise) * np.random.standard_normal(a.shape), -1, 1)
            return a

        def update(self, batch, bc_lambda: float) -> dict:
            pc = self.pc
            obs, act, rew, nobs, done, exp = batch
            with torch.no_grad():
                eps = (torch.randn_like(act) * pc["policy_noise"]).clamp(-pc["noise_clip"], pc["noise_clip"])
                na = (self.actor_t(nobs) + eps).clamp(-1, 1)
                y = rew + pc["gamma"] * (1 - done) * torch.min(self.q1t(nobs, na), self.q2t(nobs, na))
            pm = pc["mask_prob"]
            lq = nn.functional.mse_loss(self.q1(obs, act, pm), y) + nn.functional.mse_loss(self.q2(obs, act, pm), y)
            self.opt_q.zero_grad(set_to_none=True); lq.backward()
            nn.utils.clip_grad_norm_(list(self.q1.parameters()) + list(self.q2.parameters()), pc["grad_clip"]); self.opt_q.step()
            self.updates += 1
            if self.updates % pc["policy_delay"] == 0:
                a_pi = self.actor(obs, pm)
                q_pi = self.q1(obs, a_pi)
                qscale = q_pi.abs().mean().detach().clamp(min=1e-2)
                bc = ((a_pi - exp) ** 2).mean()
                la = -q_pi.mean() / qscale + bc_lambda * bc
                self.opt_a.zero_grad(set_to_none=True); la.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), pc["grad_clip"]); self.opt_a.step()
                for t, s in ((self.actor_t, self.actor), (self.q1t, self.q1), (self.q2t, self.q2)):
                    soft_update(t, s, pc["tau"])
                self._last = {"actor_loss": la.detach(), "bc_loss": bc.detach(), "q_mean": q_pi.detach().mean()}
            return {"critic_loss": lq.detach(), "alpha": 0.0, **self._last}

        def freeze_fusion(self):
            for m in (self.actor, self.q1, self.q2):
                for p in m.fusion.parameters():
                    p.requires_grad_(False)

        def state(self) -> dict:
            return {"actor": self.actor.state_dict(), "actor_t": self.actor_t.state_dict(), "q1": self.q1.state_dict(), "q2": self.q2.state_dict(),
                    "q1t": self.q1t.state_dict(), "q2t": self.q2t.state_dict(), "opt_a": self.opt_a.state_dict(),
                    "opt_q": self.opt_q.state_dict(), "updates": self.updates}

        def load(self, st: dict, optimizers: bool = True, critics: bool = True):
            self.actor.load_state_dict(st["actor"])
            if "actor_t" in st:
                self.actor_t.load_state_dict(st["actor_t"])
            if critics:
                for k in ("q1", "q2", "q1t", "q2t"):
                    getattr(self, k).load_state_dict(st[k])
            if optimizers and critics:
                self.opt_a.load_state_dict(st["opt_a"]); self.opt_q.load_state_dict(st["opt_q"]); self.updates = st.get("updates", 0)

        def extra_state(self) -> dict:            # the last delayed-actor stats (logged every step) belong to a resumable run
            return {"last": {k: float(v) for k, v in self._last.items()}}

        def load_extra_state(self, st: dict) -> None:
            if "last" in st:
                self._last = dict(st["last"])

    def build_encoder(cfg_enc: dict) -> MarketEncoder:
        return MarketEncoder(cfg_enc["kind"], F, cfg_enc["seq_len"], cfg_enc["tcn_channels"], cfg_enc["tcn_layers"], cfg_enc["d_model"],
                             cfg_enc["heads"], cfg_enc["dropout"], cfg_enc["embed_dim"])

    def load_actor(path, device="cpu"):
        """Load a trained actor (SAC or TD3) from a policy.pt checkpoint for evaluation and serving (no critics needed)."""
        p = Path(path)
        if p.is_dir():
            p = p / "policy.pt"
        ck = torch.load(p, map_location=device, weights_only=False)
        a = ck["arch"]
        cls = SACActor if a["algo"] == "sac" else TD3Actor
        actor = cls(a["embed_dim"], a["hidden"], a["sig_off"], a["news_off"]).to(device)
        actor.load_state_dict(ck["agent"]["actor"])
        actor.eval()
        return actor, ck

    @torch.no_grad()
    def deterministic_action(actor, algo: str, obs: np.ndarray, device="cpu") -> np.ndarray:
        o = torch.from_numpy(np.atleast_2d(np.asarray(obs, np.float32))).to(device)
        if algo == "sac":
            mu, _ = actor.dist(o)
            return torch.tanh(mu).cpu().numpy()
        return actor(o).cpu().numpy()

    return SimpleNamespace(torch=torch, nn=nn, CausalConv1d=CausalConv1d, TCNBlock=TCNBlock, TCN=TCN, MarketEncoder=MarketEncoder,
                           FusionMLP=FusionMLP, SACActor=SACActor, QNet=QNet, SACBC=SACBC, TD3Actor=TD3Actor, TD3BC=TD3BC,
                           soft_update=soft_update, build_encoder=build_encoder, load_actor=load_actor,
                           deterministic_action=deterministic_action)


# ---- serving-facing API (same names as the old ai_models.models.* modules); torch is only imported when they are CALLED
def build_encoder(cfg_enc: dict):
    return _nn().build_encoder(cfg_enc)


def load_actor(path, device="cpu"):
    return _nn().load_actor(path, device)


def deterministic_action(actor, algo: str, obs: np.ndarray, device="cpu") -> np.ndarray:
    return _nn().deterministic_action(actor, algo, obs, device)


_NN_EXPORTS = {"MarketEncoder", "FusionMLP", "SACActor", "QNet", "SACBC", "TD3Actor", "TD3BC", "TCN", "TCNBlock", "CausalConv1d", "soft_update"}


def __getattr__(name: str):                      # PEP 562: `from quoteo_train import MarketEncoder` works, torch loads on first access
    if name in _NN_EXPORTS:
        return getattr(_nn(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# =====================================================================================================================
# 14. MARKET-MAKING ENVIRONMENT (vectorised numpy; n_envs episodes stepped together) + replay buffer + metrics
# =====================================================================================================================
class EnvData:
    """Memory-mapped features/signals/embeddings/news for one split + valid episode starts."""

    def __init__(self, cfg: dict, split: str, enc_name: str = "encoder", rl_start_row: int = 0, episode_steps: int | None = None,
                 news_placebo: bool = False):
        fdir = run_dir(cfg, "features", create=False) / split
        edir = run_dir(cfg, enc_name, create=False)
        self.split = split
        a = fdir / "arrays"
        ld = lambda k: np.asarray(np.load(a / f"{k}.npy"))  # noqa: E731
        self.mid, self.bid_px, self.ask_px = ld("mid"), ld("bid_px"), ld("ask_px")
        self.tmin, self.tmax = ld("trade_min_px"), ld("trade_max_px")
        self.buy_vol, self.sell_vol = ld("trade_buy_vol"), ld("trade_sell_vol")
        self._arrays_dir = a
        self.lvl = None                                         # optional 5-level book arrays, only for the queue_aware fill heuristic
        if cfg["env"].get("fill_mode") == "queue_aware":
            self.load_levels()
        m = np.load(fdir / "meta.npz")
        self.ts, self.seg, self.gap, self.valid = m["ts_ms"], m["seg"], m["gap"], m["valid"]
        self.n = len(self.mid)
        self.emb = np.load(edir / f"embeddings_{split}.npy", mmap_mode="r")
        sdir = run_dir(cfg, "signals", create=False)
        self.sig = np.load(sdir / f"signals_{split}.npy", mmap_mode="r") if (sdir / f"signals_{split}.npy").exists() else None
        ndir = run_dir(cfg, "news", create=False)
        nf = ndir / f"news_{'placebo_' if news_placebo else ''}{split}.npy"      # placebo = same arrival times, scores shuffled
        self.news = np.load(nf, mmap_mode="r") if nf.exists() else None
        self.news_placebo = news_placebo
        self.embed_dim = self.emb.shape[1]
        T = int(episode_steps or cfg["env"]["episode_steps"])
        warm = int(cfg["env"]["warmup_steps"])
        i = np.arange(self.n)
        seg_first = np.r_[0, np.flatnonzero(np.diff(self.seg)) + 1]
        counts = np.diff(np.r_[seg_first, self.n])
        pos = i - np.repeat(seg_first, counts)
        gcum = np.cumsum(self.gap.astype(np.int64))
        tail = max(120, int(cfg["env"].get("markout_steps", 20)), max(MARKOUT_STEPS.values()))
        j = np.minimum(i + T + tail, self.n - 1)
        ok = self.valid & (pos >= warm) & (i >= rl_start_row) & (i + T + tail < self.n) & (self.seg[j] == self.seg) & (gcum[j] - gcum == 0)
        emb_ok = np.empty(self.n, bool)                      # rows whose encoder window was invalid have an all-zero embedding
        for c0 in range(0, self.n, 1_000_000):
            emb_ok[c0:c0 + 1_000_000] = np.asarray(np.abs(self.emb[c0:c0 + 1_000_000, :4]).sum(1) > 0)
        if self.sig is not None and split == "train":
            missing = np.r_[0, np.cumsum(~np.isfinite(self.sig).all(axis=1))]
            ok &= missing[j+1] == missing[i]
        ok &= emb_ok
        self.starts = np.flatnonzero(ok)
        if len(self.starts) == 0:
            raise ValueError(f"no valid episode starts in split {split} (episode_steps={T}, warmup={warm})")
        fut = np.minimum(i + 120, self.n - 1)
        self.fut_ret_120 = np.where(self.seg[fut] == self.seg, self.mid[fut] / self.mid - 1.0, 0.0)  # dealer-flow simulator ONLY
        self.day_idx = m["day_idx"]

    def load_levels(self) -> None:
        a = self._arrays_dir
        need = [f"{s}_{k}{i}" for i in range(2, 6) for s in ("bid", "ask") for k in ("px", "qty")] + ["bid_dep_5bp", "ask_dep_5bp"]
        if not all((a / f"{k}.npy").exists() for k in need):
            raise ValueError("fill_mode=queue_aware needs level/depth arrays; rebuild features from a Bybit replay with 5 levels")
        ld = lambda k: np.asarray(np.load(a / f"{k}.npy"))  # noqa: E731
        self.lvl = {k: ld(k) for k in need}
        self.lvl.update({"bid_px1": self.bid_px, "ask_px1": self.ask_px, "bid_qty1": ld("bid_qty"), "ask_qty1": ld("ask_qty")})


class VecMMEnv:
    """Per step (500 ms): decode action -> quotes (bp of mid, 2+2 levels, risk layer) -> latency queue -> fills in the NEXT bucket ->
    accounting -> reward = 1e4 * (cash_flow + dMTM_inventory - fees)/N_ref - inventory penalty - quote-churn penalty.
    Fill modes: queue_aware (optional HEURISTIC using 5-level depth, see _queue_ahead), snapshot_approx (a trade at <= our bid price fills us up
    to that bucket's volume), conservative (strictly through the price, half the volume), dealer_flow (synthetic Poisson user flow; informed
    users use the future BY CONSTRUCTION: circular)."""

    STATE_KEYS = ("idx", "z", "cash", "t", "pend", "prev_b1", "prev_a1", "priv", "prev_act", "ep_ret", "start_idx")

    def __init__(self, data: EnvData, env_cfg: dict, tick: float, n_envs: int, seed: int = 0, use_signals: bool = True,
                 use_news: bool = False, episode_steps: int | None = None, fill_mode: str | None = None, auto_reset: bool = True):
        self.d, self.c, self.tick, self.n = data, dict(env_cfg), tick, n_envs
        if fill_mode:
            self.c["fill_mode"] = fill_mode
        if self.c.get("fill_mode") == "queue_aware" and data.lvl is None:
            data.load_levels()
        self.rng = np.random.default_rng(seed)
        self.T = int(episode_steps or self.c["episode_steps"])
        self.lat = max(int(self.c["latency_steps"]), int(self.c.get("cancel_latency_steps", 0)))
        if self.lat < 0 or not 0 <= self.c.get("queue_cancel_frac", 0) <= 1 or self.c.get("impact_bp", 0) < 0:
            raise ValueError("invalid execution assumptions")
        self.reward_mode = str(self.c.get("reward_mode", "mtm"))             # mtm (default) | markout
        self.markout_steps = int(self.c.get("markout_steps", 20))
        self.use_signals, self.use_news, self.auto_reset = use_signals, use_news, auto_reset
        self.E = data.embed_dim
        self.obs_dim = self.E + SIG_DIM + NEWS_DIM + OBS_PRIVATE
        self.zmax = float(self.c["max_inventory"])
        self.starts_fixed = None
        self.idx = np.zeros(n_envs, np.int64)

    # ---- resume support: the complete mutable env state (so a resumed policy run continues the same episodes)
    def get_state(self) -> dict:
        return {"state": {k: np.array(getattr(self, k)) for k in self.STATE_KEYS}, "rng": self.rng.bit_generator.state}

    def set_state(self, st: dict) -> None:
        for k, v in st["state"].items():
            setattr(self, k, np.array(v))
        self.rng.bit_generator.state = st["rng"]

    # ---------------------------------------------------------------- reset
    def reset(self, starts: np.ndarray | None = None) -> np.ndarray:
        n = self.n
        if starts is None:
            starts = self.rng.choice(self.d.starts, size=n)
        starts = np.asarray(starts, dtype=np.int64)
        if len(starts) != n:
            raise ValueError("starts must have n_envs entries")
        self._reset_rows(np.arange(n), starts)
        return self.current_obs()

    def _reset_rows(self, rows: np.ndarray, starts: np.ndarray) -> None:
        if not hasattr(self, "z"):
            n = self.n
            self.z, self.cash, self.t = np.zeros(n), np.zeros(n), np.zeros(n, np.int64)
            self.pend = np.zeros((n, max(self.lat, 1), 8))
            self.prev_b1, self.prev_a1 = np.zeros(n), np.zeros(n)
            self.priv = np.zeros((n, 4))
            self.prev_act = np.zeros((n, 2))
            self.ep_ret, self.ep_pnl_bp = np.zeros(n), np.zeros(n)
        self.idx[rows] = starts
        self.z[rows], self.cash[rows], self.t[rows] = 0.0, 0.0, 0
        self.pend[rows] = 0.0
        self.prev_b1[rows] = self.prev_a1[rows] = np.nan
        self.priv[rows] = 0.0
        self.prev_act[rows] = 0.0
        self.ep_ret[rows] = 0.0
        self.start_idx = getattr(self, "start_idx", np.zeros(self.n, np.int64))
        self.start_idx[rows] = starts

    # ---------------------------------------------------------------- observation
    def current_obs(self) -> np.ndarray:
        d, i = self.d, self.idx
        o = np.zeros((self.n, self.obs_dim), np.float32)
        o[:, :self.E] = d.emb[i]
        k = self.E
        if self.use_signals and d.sig is not None:
            o[:, k:k + SIG_DIM] = d.sig[i]
        k += SIG_DIM
        if self.use_news and d.news is not None:
            o[:, k:k + NEWS_DIM] = d.news[i]
        k += NEWS_DIM
        zmax = self.zmax
        o[:, k] = np.clip(self.z / zmax, -1, 1)
        o[:, k + 1] = 1.0                                   # cash: trained with ample cash (constant; serving ignores cash_norm)
        o[:, k + 2:k + 6] = self.priv                        # fractions of the per-side volume currently quoted (b1, b2, a1, a2)
        o[:, k + 6:k + 8] = self.prev_act                    # previous centre / spread actions in [-1, 1]: the churn penalty depends on the last quote
        return o

    def raw(self) -> dict:
        """Raw (unscaled) state for rule experts."""
        d, i = self.d, self.idx
        sig = np.asarray(d.sig[i]) if d.sig is not None else np.full((self.n, 12), 1 / 3)
        return {"mid": d.mid[i], "bid": d.bid_px[i], "ask": d.ask_px[i], "z_norm": np.clip(self.z / self.zmax, -1, 1),
                "p_down_1m": sig[:, 3], "p_up_1m": sig[:, 5]}

    # ---------------------------------------------------------------- step
    def _queue_ahead(self, rows, px, side: str, cancel_frac: float) -> np.ndarray:
        """Displayed size at prices at least as good as `px` (levels 1-5 of the book at the decision row), scaled by (1 - cancel_frac)."""
        L = self.d.lvl
        tot = np.zeros(self.n)
        for k in range(1, 6):
            p, q = L[f"{side}_px{k}"][rows], L[f"{side}_qty{k}"][rows]
            with np.errstate(invalid="ignore"):
                better = (p >= px) if side == "bid" else (p <= px)
            tot += np.where(better, q, 0.0)
        with np.errstate(invalid="ignore"):
            beyond = (px < L["bid_px5"][rows]) if side == "bid" else (px > L["ask_px5"][rows])
        tot = np.where(beyond, np.maximum(tot, L[f"{side}_dep_5bp"][rows]), tot)
        return np.nan_to_num(tot, nan=0.0) * (1.0 - cancel_frac)

    def step(self, actions: np.ndarray):
        c, d, i = self.c, self.d, self.idx
        mid0 = d.mid[i]
        q = decode(actions, mid0, self.z, c, self.tick)
        new = np.stack([q["bid1"], q["bid2"], q["ask1"], q["ask2"], q["sb1"], q["sb2"], q["sa1"], q["sa2"]], axis=1)
        if self.lat > 0:
            live = self.pend[:, 0].copy()
            self.pend = np.concatenate([self.pend[:, 1:], new[:, None]], axis=1)
        else:
            live = new
        j = i + 1
        b1, b2, a1, a2, sb1, sb2, sa1, sa2 = (live[:, k] for k in range(8))
        mode = c["fill_mode"]
        fb1 = fb2 = fa1 = fa2 = np.zeros(self.n)
        if mode == "dealer_flow":
            cap_sell, cap_buy = self._dealer_demand(j, mid0, b1, a1)
            th_b1 = th_b2 = th_a1 = th_a2 = np.ones(self.n, bool)
        elif mode == "queue_aware":
            # HEURISTIC (not a queue simulation: no order ids / queue positions exist in the data). Displayed size at prices at least as
            # good as our quote (levels 1-5 at decision time, else the 5 bp depth band), times (1 - queue_cancel_frac), must trade through
            # before we fill. Sensitivity over queue_cancel_frac is required when reporting results.
            cf = float(c.get("queue_cancel_frac", 0.3))
            th_b1 = th_b2 = th_a1 = th_a2 = np.ones(self.n, bool)
            qb1, qb2 = self._queue_ahead(i, b1, "bid", cf), self._queue_ahead(i, b2, "bid", cf)
            qa1, qa2 = self._queue_ahead(i, a1, "ask", cf), self._queue_ahead(i, a2, "ask", cf)
            tmin, tmax = d.tmin[j], d.tmax[j]
            with np.errstate(invalid="ignore"):
                th_b1, th_b2, th_a1, th_a2 = tmin <= b1, tmin <= b2, tmax >= a1, tmax >= a2
            cap_sell, cap_buy = d.sell_vol[j], d.buy_vol[j]
            # per-quote capacity after the queue ahead is consumed; level 1 fills first, level 2 queues behind it
            cap_b1, cap_b2 = np.maximum(cap_sell - qb1, 0.0), np.maximum(cap_sell - qb2, 0.0)
            cap_a1, cap_a2 = np.maximum(cap_buy - qa1, 0.0), np.maximum(cap_buy - qa2, 0.0)
        else:
            cons = mode == "conservative"
            share = c["conservative_fill_share"] if cons else 1.0
            cap_sell, cap_buy = d.sell_vol[j] * share, d.buy_vol[j] * share
            tmin, tmax = d.tmin[j], d.tmax[j]
            with np.errstate(invalid="ignore"):
                if cons:
                    th_b1, th_b2, th_a1, th_a2 = tmin < b1, tmin < b2, tmax > a1, tmax > a2
                else:
                    th_b1, th_b2, th_a1, th_a2 = tmin <= b1, tmin <= b2, tmax >= a1, tmax >= a2
        room_buy, room_sell = np.maximum(self.zmax - self.z, 0.0), np.maximum(self.zmax + self.z, 0.0)
        if mode == "queue_aware":
            fb1 = np.minimum(np.minimum(sb1, cap_b1), room_buy) * th_b1
            fb2 = np.minimum(np.minimum(sb2, cap_b2 - fb1), room_buy - fb1) * th_b2
            fa1 = np.minimum(np.minimum(sa1, cap_a1), room_sell) * th_a1
            fa2 = np.minimum(np.minimum(sa2, cap_a2 - fa1), room_sell - fa1) * th_a2
        else:
            fb1 = np.minimum(np.minimum(sb1, cap_sell), room_buy) * th_b1
            fb2 = np.minimum(np.minimum(sb2, cap_sell - fb1), room_buy - fb1) * th_b2
            fa1 = np.minimum(np.minimum(sa1, cap_buy), room_sell) * th_a1
            fa2 = np.minimum(np.minimum(sa2, cap_buy - fa1), room_sell - fa1) * th_a2
        fb2, fa2 = np.maximum(fb2, 0.0), np.maximum(fa2, 0.0)
        buy_q, sell_q = fb1 + fb2, fa1 + fa2                 # dealer buys at bids, sells at asks
        cash_flow = -(b1 * fb1 + b2 * fb2) + (a1 * fa1 + a2 * fa2)
        fee = c["fee_bp"] / 1e4 * (b1 * fb1 + b2 * fb2 + a1 * fa1 + a2 * fa2)
        # Conservative surcharge for delayed quotes marketable on arrival.
        taker = c.get("taker_fee_bp", c["fee_bp"])
        crossed = (b1*fb1*(b1 >= d.ask_px[i]) + b2*fb2*(b2 >= d.ask_px[i])
                   + a1*fa1*(a1 <= d.bid_px[i]) + a2*fa2*(a2 <= d.bid_px[i]))
        fee += (taker - c["fee_bp"]) * crossed / 1e4
        # Optional linear participation cost in bp per side-volume traded.
        impact = c.get("impact_bp", 0.) * mid0 * (buy_q**2 + sell_q**2) / (1e4 * c["volume_per_side_frac"] * self.zmax)
        cash_flow -= impact
        z_old = self.z
        self.z = z_old + buy_q - sell_q
        self.cash = self.cash + cash_flow - fee
        mid1 = d.mid[j]
        dmtm = cash_flow + self.z * mid1 - z_old * mid0
        zthr = c["inv_threshold_frac"] * self.zmax
        inv_pen = c["inv_penalty_bp"] * np.abs(self.z) / self.zmax * (np.abs(self.z) > zthr)
        with np.errstate(invalid="ignore"):
            churn_bp = np.nan_to_num((np.abs(q["bid1"] - self.prev_b1) + np.abs(q["ask1"] - self.prev_a1)) / mid0 * 1e4, nan=0.0)
        if self.reward_mode == "markout":
            # variance-reduced, action-attributable reward: every fill is revalued at the mid `markout_steps` later (the agent never sees the future,
            # only the reward does) instead of carrying the whole inventory's mark-to-market noise. The ledger/equity metrics stay true mark-to-market.
            midk = d.mid[np.minimum(j + self.markout_steps, self.d.n - 1)]
            core = (midk * buy_q - (b1 * fb1 + b2 * fb2)) + ((a1 * fa1 + a2 * fa2) - midk * sell_q)
        else:
            core = dmtm
            core -= impact
        reward = 1e4 * (core - fee) / c["n_ref"] - inv_pen - c["churn_penalty"] * churn_bp
        reward -= c.get("downside_penalty", 0.) * np.minimum(0., 1e4*(dmtm-fee)/c["n_ref"])**2
        self.prev_b1, self.prev_a1 = q["bid1"], q["ask1"]
        vol = c["volume_per_side_frac"] * self.zmax
        self.priv = np.stack([q["sb1"], q["sb2"], q["sa1"], q["sa2"]], axis=1) / vol
        self.prev_act = np.clip(np.asarray(actions, dtype=np.float64)[:, :2], -1.0, 1.0)
        self.idx = j
        self.t = self.t + 1
        self.ep_ret += reward
        done = self.t >= self.T
        info = {"uptime": (sb1 + sb2 + sa1 + sa2) > 0, "impact": impact, "fill_buy_qty": buy_q, "fill_sell_qty": sell_q,
                "fill_buy_px": np.where(buy_q > 0, (b1 * fb1 + b2 * fb2) / np.maximum(buy_q, 1e-12), np.nan),
                "fill_sell_px": np.where(sell_q > 0, (a1 * fa1 + a2 * fa2) / np.maximum(sell_q, 1e-12), np.nan),
                "z": self.z.copy(), "mid": mid1, "equity": self.cash + self.z * mid1, "row": j,
                "quote_bid1": q["bid1"], "quote_ask1": q["ask1"], "market_spread_bp": (d.ask_px[j] - d.bid_px[j]) / mid1 * 1e4,
                "fee": fee, "spread_capture": (a1 * fa1 + a2 * fa2 - mid1 * sell_q) + (mid1 * buy_q - (b1 * fb1 + b2 * fb2)),
                "ep_return": np.where(done, self.ep_ret, np.nan)}
        next_obs = self.current_obs()
        if done.any() and self.auto_reset:
            rows = np.flatnonzero(done)
            self._reset_rows(rows, self.rng.choice(self.d.starts, size=len(rows)))
        return next_obs, reward.astype(np.float32), done, info

    # ---------------------------------------------------------------- dealer-flow simulator
    def _dealer_demand(self, j, mid0, b1, a1):
        c = self.c["dealer_flow"]
        n = self.n
        total = self.rng.poisson(c["arrival_per_step"], n)
        informed = self.rng.random(n) < c["informed_frac"]
        up = self.d.fut_ret_120[j] > 0
        p_buy = np.where(informed, np.where(up, c["informed_accuracy"], 1 - c["informed_accuracy"]), 0.5)
        n_buy = self.rng.binomial(total, p_buy)
        n_sell = total - n_buy
        sens = c["price_sensitivity_bp"]
        # users only trade if the quote is not far from mid (thinning): a buyer looks at the ask, a seller at the bid
        keep_buy = np.exp(-np.maximum((a1 - mid0) / mid0 * 1e4, 0) / sens)
        keep_sell = np.exp(-np.maximum((mid0 - b1) / mid0 * 1e4, 0) / sens)
        n_buy = self.rng.binomial(n_buy, np.clip(keep_buy, 0, 1)); n_sell = self.rng.binomial(n_sell, np.clip(keep_sell, 0, 1))
        mu, sg = c["size_lognormal_mu"], c["size_lognormal_sigma"]

        def size(k):
            s = np.where(k > 0, np.sqrt(sg**2 / np.maximum(k, 1)), 0.0)
            return k * np.exp(mu + 0.5 * sg**2) * np.exp(s * self.rng.standard_normal(n) - 0.5 * s**2)
        return size(n_sell), size(n_buy)       # (user sells -> hit our bids, user buys -> lift our asks)


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, act_dim: int = 4):
        self.cap, self.n, self.pos = capacity, 0, 0
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.nobs = np.zeros((capacity, obs_dim), np.float32)
        self.act = np.zeros((capacity, act_dim), np.float32)
        self.exp = np.zeros((capacity, act_dim), np.float32)       # expert action a_E(s) for behaviour cloning
        self.rew = np.zeros(capacity, np.float32)
        self.done = np.zeros(capacity, np.float32)                  # true terminals only (time-limit truncation is NOT terminal)

    def add(self, obs, act, rew, nobs, done, exp):
        k = len(obs)
        idx = (self.pos + np.arange(k)) % self.cap
        self.obs[idx], self.act[idx], self.rew[idx], self.nobs[idx], self.done[idx], self.exp[idx] = obs, act, rew, nobs, done, exp
        self.pos = (self.pos + k) % self.cap
        self.n = min(self.cap, self.n + k)

    def sample(self, bs: int, rng: np.random.Generator, device) -> tuple:
        import torch
        i = rng.integers(0, self.n, bs)
        t = lambda a: torch.from_numpy(a[i]).to(device)  # noqa: E731
        return t(self.obs), t(self.act), t(self.rew), t(self.nobs), t(self.done), t(self.exp)

    # resume support (np.savez of the filled part only)
    def dump(self, prefix: str) -> dict:
        n = self.n
        return {f"{prefix}_{k}": getattr(self, k)[:n] for k in ("obs", "nobs", "act", "exp", "rew", "done")} | {f"{prefix}_meta": np.array([self.n, self.pos, self.cap])}

    def restore(self, prefix: str, z) -> None:
        n, pos, cap = (int(v) for v in z[f"{prefix}_meta"])
        if cap != self.cap:
            raise SystemExit(f"replay buffer capacity in the checkpoint ({cap}) != policy.buffer_size ({self.cap}); use --fresh")
        for k in ("obs", "nobs", "act", "exp", "rew", "done"):
            getattr(self, k)[:n] = z[f"{prefix}_{k}"]
        self.n, self.pos = n, pos


def quick_eval(env, act_fn, starts: np.ndarray) -> dict:
    """Run one deterministic episode per env from fixed starts; returns mean episode return (bp of N_ref) and mean |z|/Zmax."""
    env.auto_reset = False
    obs = env.reset(starts)
    tot = np.zeros(env.n)
    zabs = np.zeros(env.n)
    for _ in range(env.T):
        obs_next, r, done, info = env.step(act_fn(obs))
        tot += r
        zabs += np.abs(info["z"]) / env.zmax
        obs = obs_next
    return {"return_mean": float(tot.mean()), "return_std": float(tot.std()), "abs_inv_mean": float((zabs / env.T).mean())}


# ---- rollout recorder and market-making metrics (EPnL, MAP, RPT, PnLMAP, Sharpe, drawdown, fill rate, half-life, adverse selection, mark-outs)
MARKOUT_STEPS = {"10s": 20, "1m": 120, "5m": 600}


def rollout(env: VecMMEnv, act_fn, starts: np.ndarray) -> dict:
    env.auto_reset = False
    obs = env.reset(starts)
    T, n = env.T, env.n
    keys = ["equity", "z", "buy_q", "sell_q", "buy_px", "sell_px", "mid", "row", "bid1", "ask1", "mkt_spread_bp", "spread_capture", "fee", "reward", "uptime", "impact"]
    rec = {k: np.zeros((T, n)) for k in keys}
    for t in range(T):
        nobs, r, done, info = env.step(act_fn(obs))
        for k, v in (("equity", "equity"), ("z", "z"), ("buy_q", "fill_buy_qty"), ("sell_q", "fill_sell_qty"), ("buy_px", "fill_buy_px"),
                     ("sell_px", "fill_sell_px"), ("mid", "mid"), ("row", "row"), ("bid1", "quote_bid1"), ("ask1", "quote_ask1"),
                     ("mkt_spread_bp", "market_spread_bp"), ("spread_capture", "spread_capture"), ("fee", "fee")):
            rec[k][t] = info[v]
        rec["uptime"][t], rec["impact"][t] = info["uptime"], info["impact"]
        rec["reward"][t] = r
        obs = nobs
    rec["starts"] = np.asarray(starts)
    return rec


def _ar1_half_life(z: np.ndarray) -> float:
    x, y = z[:-1].ravel(), z[1:].ravel()
    den = float((x * x).sum())
    if den < 1e-12:
        return float("nan")
    phi = float((x * y).sum() / den)
    return float(np.log(2) / -np.log(phi)) if 0 < phi < 1 else float("inf") if phi >= 1 else 0.0


def episode_metrics(rec: dict, data, tick: float, n_ref: float) -> dict:
    eq, z = rec["equity"], rec["z"]
    epnl = eq[-1]                                                    # VUSD per episode
    absz = np.abs(z)
    map_ = absz.sum(0) / np.maximum((absz > 1e-9).sum(0), 1)
    sell_val, sell_q = np.nansum(np.nan_to_num(rec["sell_px"]) * rec["sell_q"], 0), rec["sell_q"].sum(0)
    buy_val, buy_q = np.nansum(np.nan_to_num(rec["buy_px"]) * rec["buy_q"], 0), rec["buy_q"].sum(0)
    ok = (sell_q > 0) & (buy_q > 0)
    mkt_spread_abs = (rec["mkt_spread_bp"] / 1e4 * rec["mid"]).mean(0)
    rpt = np.where(ok, (sell_val / np.maximum(sell_q, 1e-12) - buy_val / np.maximum(buy_q, 1e-12)) / np.maximum(mkt_spread_abs, 1e-12), np.nan)
    pnlmap = np.where(map_ > 1e-9, epnl / np.maximum(map_, 1e-9), np.nan)
    peak = np.maximum.accumulate(np.vstack([np.zeros((1, eq.shape[1])), eq]), axis=0)[1:]
    mdd = (peak - eq).max(0)
    fills = (rec["buy_q"] + rec["sell_q"]) > 0
    qchg = (np.diff(rec["bid1"], axis=0) != 0) | (np.diff(rec["ask1"], axis=0) != 0)
    # daily Sharpe over test days (no annualisation): episodes grouped by the day of their start row
    days = data.day_idx[rec["starts"]]
    dsum = np.array([epnl[days == d].sum() for d in np.unique(days)])  # noqa: F841
    dmean = np.array([epnl[days == d].mean() for d in np.unique(days)])
    sharpe = float(dmean.mean() / dmean.std()) if len(dmean) > 1 and dmean.std() > 1e-12 else float("nan")
    # adverse selection + mark-outs (per unit, bp of fill price; positive = good for the dealer)
    rows = rec["row"].astype(np.int64)
    N = len(data.mid)
    out_mo, adv = {}, []
    for side, q, px in (("sell", rec["sell_q"], rec["sell_px"]), ("buy", rec["buy_q"], rec["buy_px"])):
        m = q > 0
        r_, q_, p_ = rows[m], q[m], px[m]
        sgn = 1.0 if side == "sell" else -1.0                      # dealer sold -> gains if mid later is LOWER than fill price
        for name, h in MARKOUT_STEPS.items():
            idx = np.minimum(r_ + h, N - 1)
            mo = sgn * (p_ - data.mid[idx]) / p_ * 1e4
            out_mo.setdefault(name, []).append((mo * q_, q_))
        win = data.mid[np.minimum(r_[:, None] + np.arange(1, 11), N - 1)]
        adv.append((win.min(1) <= p_ - tick) if side == "buy" else (win.max(1) >= p_ + tick))
    mo = {k: float(sum(x[0].sum() for x in v) / max(1e-12, sum(x[1].sum() for x in v))) for k, v in out_mo.items()}
    adv_ratio = float(np.concatenate(adv).mean()) if sum(len(a) for a in adv) else float("nan")
    spread_cap = rec["spread_capture"].sum(0)
    fee = rec["fee"].sum(0)
    downside = np.sqrt(np.mean(np.minimum(0., dmean)**2))
    impact = rec["impact"].sum(0)
    future = data.mid[rows + 20]
    adverse = ((rec["sell_q"] - rec["buy_q"]) * (future - rec["mid"])).sum(0)
    return {"gross_pnl": float((epnl + fee + impact).mean()), "net_pnl": float(epnl.mean()),
            "Sortino_daily": float(dmean.mean()/downside) if len(dmean)>1 and downside>0 else None,
            "quote_uptime": float(rec["uptime"].mean()), "impact_cost": float(impact.mean()),
            "adverse_cost_10s": float(adverse.mean()), "turnover_Nref": float((sell_val+buy_val).mean()/n_ref),
            "episodes": int(eq.shape[1]), "EPnL_mean": float(epnl.mean()), "EPnL_std": float(epnl.std()),
            "EPnL_bp_Nref": float(1e4 * epnl.mean() / n_ref), "MAP": float(map_.mean()), "RPT": float(np.nanmean(rpt)) if ok.any() else float("nan"),
            "PnLMAP": float(np.nanmean(pnlmap)) if np.isfinite(pnlmap).any() else float("nan"), "Sharpe_daily": sharpe, "max_drawdown": float(mdd.mean()),
            "fill_rate": float(fills.mean()), "inventory_half_life_steps": _ar1_half_life(z), "quote_update_rate": float(qchg.mean()),
            "adverse_selection_ratio": adv_ratio, "markout_bp": mo, "attribution": {"spread_captured": float(spread_cap.mean()),
            "inventory_effect": float((epnl - spread_cap + fee + impact).mean()), "fees": float(-fee.mean())},
            "abs_inventory_frac": float(absz.mean() / 1.0), "epnl_per_episode": epnl.tolist()}


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 10_000, seed: int = 0) -> dict:
    """Paired bootstrap of mean(a - b) over episodes (use days when >= 5 test days are available)."""
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return {"mean_diff": float(d.mean()), "ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]}


# =====================================================================================================================
# 15. STAGE signals: 4 LightGBM horizons (early stopping, calibration, out-of-fold signals for the RL agent)
# =====================================================================================================================
def _load_split(fdir, name):
    sd = fdir / name
    m = np.load(sd / "meta.npz")
    return np.load(sd / "X_raw.npy", mmap_mode="r"), np.load(sd / "labels.npy"), m["valid"]


def signal_metrics(p: np.ndarray, y: np.ndarray, prior: np.ndarray) -> dict:
    from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss, precision_score, recall_score
    p = np.asarray(p, np.float64)
    p = p / p.sum(1, keepdims=True)
    pred = p.argmax(1)
    pp = np.tile(prior, (len(y), 1))
    lab = list(range(N_CLASSES))
    return {"n": int(len(y)), "logloss": float(log_loss(y, p, labels=lab)), "logloss_prior": float(log_loss(y, pp, labels=lab)),
            "accuracy": float((pred == y).mean()),
            "precision_macro": float(precision_score(y, pred, average="macro", labels=lab, zero_division=0)),
            "recall_macro": float(recall_score(y, pred, average="macro", labels=lab, zero_division=0)),
            "macro_f1": float(f1_score(y, pred, average="macro", labels=lab)),
            "macro_f1_prior": float(f1_score(y, np.full(len(y), prior.argmax()), average="macro", labels=lab)),
            "balanced_acc": float(balanced_accuracy_score(y, pred)), "ece": ece_top_label(p, y),
            "mean_max_prob": float(p.max(1).mean())}


def stage_signals(cfg: dict, a=None) -> None:
    """Pipeline per horizon H in {20,120,240,600} steps:
      1. final model: fit on train rows (stride), early-stop on the VAL-ES block;  2. calibrate on the VAL-CAL block (distinct from ES);
      3. K-fold contiguous OOF on train with embargo >= 1 day -> leak-free training signals for the policy;
      4. val/test signals from the final model; logloss/macro-F1 vs the train prior, ECE before/after, leakage alarms, gate.
    RESUME (per-unit, NOT mid-boosting): each (horizon, final-model) and each (horizon, OOF-fold) result is written to <ckpt>/<run>/signals/ as soon
    as it is finished and is skipped on re-run. Boosting itself is not chunked (init_model chaining would change bagging/early-stopping numerics);
    one unit takes seconds to about a minute, so at most that much work is lost on a kill."""
    lgb = import_lightgbm()
    sc = cfg["signals"]
    up = upstream_id(cfg)
    chash = stable_hash({"oof_method": "expanding-v2", "signals": sc, "seed": cfg["seed"], **up})
    fresh_stage(cfg, "signals", ckpt_subdirs=["signals"], paths=[run_dir(cfg, "signals")])
    sdir = run_dir(cfg, "signals")
    if is_done(cfg, "signals", chash) and (sdir / "signals_report.json").exists():
        log("signals already done for this config (use --fresh to redo)")
        return
    seed_everything(cfg["seed"]); set_threads(cfg)
    n_jobs = int(sc.get("n_jobs") or 0) or n_threads(cfg)
    udir = ckpt_path(cfg, "signals", create=True)
    clean_tmp(udir)
    meta_p = udir / "meta.json"
    expect = {"config_hash": chash, "feature_schema_hash": feature_schema_hash()}
    if meta_p.exists():
        require_match(read_json(meta_p), expect, udir, "signals unit results")
    else:
        write_json(meta_p, expect)
    fdir = run_dir(cfg, "features", create=False)
    Xtr, ytr, vtr = _load_split(fdir, "train")
    Xva, yva, vva = _load_split(fdir, "val")
    Xte, yte, vte = _load_split(fdir, "test")
    ntr, nva = len(Xtr), len(Xva)
    stride, emb, vemb = int(sc["train_stride"]), int(sc["embargo_steps"]), int(sc["val_embargo_steps"])
    if min(emb, vemb) < max(HORIZONS) or nva//3 <= vemb:
        raise ValueError("insufficient validation or embargo for prediction horizon")
    # val thirds: ES | CAL | EVAL with embargo trimmed between blocks
    third = nva // 3
    blocks = {"es": (0, third - vemb), "cal": (third, 2 * third - vemb), "eval": (2 * third, nva)}
    params = lgb_params(sc, cfg["seed"], n_jobs)
    sig = {s: np.zeros((n, 12), np.float32) for s, n in (("train", ntr), ("val", nva), ("test", len(Xte)))}
    calib, report, prior_all = {}, {"horizons": {}}, []
    Xtr_all = np.asarray(Xtr)                      # train stride subset is small; OOF predicts per block below
    t0 = time.time()
    n_units_done = 0
    for j, H in enumerate(HORIZONS):
        hp = udir / f"H{H}_result.json"
        if hp.exists():                            # the whole horizon is finished: reload its outputs
            res = read_json(hp)
            z = np.load(udir / f"H{H}_sig.npz")
            for s in ("train", "val", "test"):
                sig[s][:, 3 * j:3 * j + 3] = z[s]
            calib[str(H)] = res["calib"]; prior_all.append(res["prior"]); report["horizons"][HORIZON_NAMES[j]] = res["report"]
            shutil.copy2(udir / f"H{H}_model.txt", sdir / f"lgbm_H{H}.txt")
            log(f"H={H}: already done (resuming), skipping")
            n_units_done += 1
            continue
        yj = ytr[:, j]
        usable = vtr & (yj >= 0)
        prior = np.bincount(yj[usable], minlength=N_CLASSES) / max(1, usable.sum())
        prior_all.append(prior.tolist())
        idx_all = np.flatnonzero(usable)
        idx = idx_all[::stride]

        def sel(arr_valid, arr_y, lo, hi, step=1):
            r = np.arange(lo, hi)
            r = r[(arr_valid[lo:hi]) & (arr_y[lo:hi, j] >= 0)]
            return r[::step]
        es_i, cal_i = sel(vva, yva, *blocks["es"], 2), sel(vva, yva, *blocks["cal"])
        ev_i = sel(vva, yva, *blocks["eval"])
        fu = udir / f"H{H}_final.json"
        if fu.exists():                            # unit 1 (final model + calibration + val/test signals) already finished
            fr = read_json(fu)
            best, cal = fr["best"], fr["cal"]
            z = np.load(udir / f"H{H}_final.npz")
            sv, st_, raw_e = z["val"], z["test"], z["raw_e"]
            shutil.copy2(udir / f"H{H}_model.txt", sdir / f"lgbm_H{H}.txt")
            log(f"H={H}: final model already trained (resuming), best_iter={best}")
        else:
            dtr = lgb.Dataset(Xtr_all[idx], yj[idx])
            des = lgb.Dataset(np.asarray(Xva[es_i]), yva[es_i, j], reference=dtr)
            mdl = lgb.train(params, dtr, num_boost_round=sc["n_estimators"], valid_sets=[des],
                            callbacks=[lgb.early_stopping(sc["early_stopping_rounds"], verbose=False)])
            best = max(10, mdl.best_iteration or sc["n_estimators"])
            mdl.save_model(str(sdir / f"lgbm_H{H}.txt"), num_iteration=best)
            # calibration on a block distinct from early stopping
            p_cal_raw = mdl.predict(np.asarray(Xva[cal_i]), num_iteration=best)
            cal = fit_vector_scaling(p_cal_raw, yva[cal_i, j])

            def predict_all(X, valid, chunk=400_000):
                out = np.tile(prior.astype(np.float32), (len(X), 1))
                ii = np.flatnonzero(valid)
                for s in range(0, len(ii), chunk):
                    k = ii[s:s + chunk]
                    out[k] = apply_calibrator(cal, mdl.predict(np.asarray(X[k]), num_iteration=best))
                return out
            sv, st_ = predict_all(Xva, vva), predict_all(Xte, vte)        # val/test signals from the final model, calibrated
            raw_e = mdl.predict(np.asarray(Xva[ev_i]), num_iteration=best)
            shutil.copy2(sdir / f"lgbm_H{H}.txt", udir / f"H{H}_model.txt")
            atomic_save_npz(udir / f"H{H}_final.npz", val=sv, test=st_, raw_e=raw_e)
            write_json(fu, {"best": int(best), "cal": cal})
            log(f"H={H}: final model trained + saved (unit)")
        calib[str(H)] = cal
        sig["val"][:, 3 * j:3 * j + 3] = sv
        sig["test"][:, 3 * j:3 * j + 3] = st_
        # out-of-fold on train: K contiguous blocks, purge+embargo around each block
        K = int(sc["oof_folds"]); edges = np.linspace(0, ntr, K + 1).astype(int)
        # No prior, calibration or iteration selection from later blocks. Exclude
        # initial untrainable rows from policy starts instead of imputing signals.
        oof = np.full((ntr, N_CLASSES), np.nan, dtype=np.float32)
        oparams = dict(params)
        for k in range(K):
            a_, b_ = edges[k], edges[k + 1]
            fp = udir / f"H{H}_oof{k}.npy"
            if fp.exists():
                oof[a_:b_] = np.load(fp)
                log(f"H={H}: OOF fold {k + 1}/{K} already done (resuming), skipping")
                continue
            tr_i = idx[idx < a_ - emb]
            if len(tr_i) >= 1000:
                m_k = lgb.train(oparams, lgb.Dataset(Xtr_all[tr_i], yj[tr_i]), num_boost_round=sc["n_estimators"])
                ii = np.arange(a_, b_)[vtr[a_:b_]]
                for s in range(0, len(ii), 400_000):
                    kk = ii[s:s + 400_000]
                    oof[kk] = m_k.predict(Xtr_all[kk])
            atomic_save_npy(fp, oof[a_:b_].copy())
            log(f"H={H}: OOF fold {k + 1}/{K} done (unit saved)")
        sig["train"][:, 3 * j:3 * j + 3] = oof
        # report
        pe = sig["val"][ev_i, 3 * j:3 * j + 3].astype(np.float64)
        sub = np.array_split(np.arange(len(ev_i)), 3)
        blk = [signal_metrics(pe[s], yva[ev_i][s, j], prior) for s in sub]
        wins = sum(1 for m in blk if m["macro_f1"] - m["macro_f1_prior"] >= 0.01 and m["logloss_prior"] - m["logloss"] >= 0.01)
        full = signal_metrics(pe, yva[ev_i, j], prior)
        full["ece_uncalibrated"] = ece_top_label(raw_e, yva[ev_i, j])
        te_i = np.flatnonzero(vte & (yte[:, j] >= 0))
        tm = signal_metrics(sig["test"][te_i, 3 * j:3 * j + 3].astype(np.float64), yte[te_i, j], prior)
        oo = idx_all[np.isfinite(oof[idx_all]).all(axis=1)]
        if not len(oo):
            raise ValueError("no causal OOF rows, increase training span")
        conf_gap = float(oof[oo].max(1).mean() - pe.max(1).mean())
        alarm = (full["balanced_acc"] > (0.55 if H <= 20 else 0.65 if H >= 600 else 1.0)) or \
                ((full["logloss_prior"] - full["logloss"]) / full["logloss_prior"] > 0.15)
        rep_h = {"H_steps": H, "best_iteration": int(best), "prior": prior.tolist(), "val_eval": full,
                 "val_eval_blocks": blk, "gate_blocks_passed": int(wins), "gate_pass": bool(wins >= 2),
                 "test": tm, "oof_minus_val_confidence": conf_gap,
                 "confidence_gap_ok": bool(conf_gap <= 0.03), "leakage_alarm": bool(alarm)}
        report["horizons"][HORIZON_NAMES[j]] = rep_h
        atomic_save_npz(udir / f"H{H}_sig.npz", train=sig["train"][:, 3 * j:3 * j + 3], val=sig["val"][:, 3 * j:3 * j + 3], test=sig["test"][:, 3 * j:3 * j + 3])
        write_json(hp, {"calib": cal, "prior": prior.tolist(), "report": rep_h})          # commit marker of the horizon
        log(f"H={H:4d} ({HORIZON_NAMES[j]}): best_iter={best:4d} val logloss {full['logloss']:.4f} vs prior {full['logloss_prior']:.4f} | "
            f"macroF1 {full['macro_f1']:.3f} vs {full['macro_f1_prior']:.3f} | ECE {full['ece_uncalibrated']:.3f}->{full['ece']:.3f} | "
            f"OOF-val conf gap {conf_gap:+.3f} | gate {wins}/3 {'ALARM' if alarm else ''}")
    write_json(sdir / "calib.json", calib)
    write_json(sdir / "prior.json", prior_all)
    report["gate_overall"] = bool(all(h["gate_pass"] for h in report["horizons"].values()))
    report["note"] = "gate/ECE computed on the VAL-EVAL block; test numbers touched once for reporting only"
    report["seconds"] = time.time() - t0
    write_json(sdir / "signals_report.json", report)
    for s, arr in sig.items():
        np.save(sdir / f"signals_{s}.npy", arr)
    mark_done(cfg, "signals", chash, {"resumed_horizons": n_units_done})
    log(f"signals -> {sdir} ({report['seconds']:.1f}s)")


# =====================================================================================================================
# 16. STAGE encoder: TCN / TCN+feature-axis MHA / Transformer + 4 auxiliary horizon heads, then precomputed embeddings
# =====================================================================================================================
class Windows:
    """Vectorised window gather from a (memory-mapped) scaled feature matrix."""

    def __init__(self, X, seg, valid, y, L):
        self.X, self.L, self.off = X, L, np.arange(-L + 1, 1)
        n = len(X)
        t = np.arange(n)
        ok = valid & (t >= L - 1)
        ok[L - 1:] &= seg[L - 1:] == seg[: n - L + 1]
        self.y = y
        self.ends = np.flatnonzero(ok)

    def batch(self, ends):
        import torch
        return torch.from_numpy(np.ascontiguousarray(self.X[ends[:, None] + self.off]))


def _load_scaled(fdir, name):
    m = np.load(fdir / name / "meta.npz")
    return np.load(fdir / name / "X.npy", mmap_mode="r"), m["seg"], m["valid"], np.load(fdir / name / "labels.npy")


def encoder_evaluate(model, w: Windows, ends, device, bs=2048):
    import torch
    from sklearn.metrics import f1_score
    from torch import nn
    model.eval()
    ls, n, preds, ys = 0.0, 0, [], []
    ce = nn.CrossEntropyLoss(ignore_index=-1, reduction="sum")
    with torch.no_grad():
        for i in range(0, len(ends), bs):
            e = ends[i:i + bs]
            _, lg = model(w.batch(e).to(device))
            y = torch.from_numpy(w.y[e].astype(np.int64)).to(device)
            ls += sum(ce(lg[:, j], y[:, j]).item() for j in range(len(HORIZONS)))
            n += int((y >= 0).sum().item())
            preds.append(lg[:, 1].argmax(-1).cpu().numpy()); ys.append(y[:, 1].cpu().numpy())
    p, yy = np.concatenate(preds), np.concatenate(ys)
    m = yy >= 0
    return ls / max(1, n), float(f1_score(yy[m], p[m], average="macro", labels=[0, 1, 2]))


def compute_embeddings(model, w: Windows, device, out_path, embed_dim, bs=4096):
    import torch
    model.eval()
    tmp = _tmp(Path(out_path))                       # written under a .tmp name and renamed: a half-written file is never mistaken for a finished one
    E = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(len(w.X), embed_dim))
    E[:] = 0
    with torch.no_grad():
        for i in range(0, len(w.ends), bs):
            e = w.ends[i:i + bs]
            emb, _ = model(w.batch(e).to(device))
            E[e] = emb.cpu().numpy().astype(np.float16)
    E.flush()
    del E
    os.replace(tmp, out_path)


def stage_encoder(cfg: dict, a=None, out_name: str = "encoder", init_from: str | None = None, lr_scale: float = 1.0,
                  no_embeddings: bool = False) -> None:
    """Train the market encoder with 4 auxiliary horizon heads, then precompute embeddings for train/val/test.
    Leakage guard: the encoder trains only on the first `train_frac_of_train` (60%) of train rows; the policy later trains on the last 40%
    (+embargo). Stop rule: a linear probe on the same F features is compared by val macro-F1 at H=120 steps (embedding must win by >= 0.01).
    From scratch (random init); --init-from continues an existing encoder.pt (fine-tune).
    RESUME: every epoch writes ckpt_<epoch>.pt (model, AdamW, cosine scheduler, epoch, best val, patience counter, history, ALL RNG states);
    a rerun continues from the last finished epoch (logs `resuming encoder from epoch N/E`); early-stop state is preserved; the embeddings
    are written per split and skipped when finished."""
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from torch import nn
    nnm = _nn()
    ec = cfg["encoder"]
    up = upstream_id(cfg)
    chash = stable_hash({"encoder": ec, "seed": cfg["seed"], "init_from": init_from, "lr_scale": lr_scale, **up})
    key = f"encoder_{out_name}"
    odir0 = run_dir(cfg, out_name, create=False)
    fresh_stage(cfg, key, ckpt_subdirs=[out_name], paths=[odir0 / "encoder.pt", odir0 / "encoder_report.json"] + list(odir0.glob("embeddings_*.npy")) + list(odir0.glob(".emb_*.json")))
    odir = run_dir(cfg, out_name)
    if is_done(cfg, key, chash) and (odir / "encoder.pt").exists() and (no_embeddings or all((odir / f"embeddings_{s}.npy").exists() for s in ("train", "val", "test"))):
        log(f"encoder '{out_name}' already done for this config (use --fresh to retrain)")
        return
    seed_everything(cfg["seed"]); set_threads(cfg)
    device = get_device(cfg)
    fdir = run_dir(cfg, "features", create=False)
    check_scaler(fdir)
    L = ec["seq_len"]
    Xtr, str_, vtr, ytr = _load_scaled(fdir, "train")
    Xva, sva, vva, yva = _load_scaled(fdir, "val")
    cut = int(len(Xtr) * ec["train_frac_of_train"])
    wtr = Windows(Xtr, str_, vtr & (np.arange(len(Xtr)) < cut), ytr, L)
    wva = Windows(Xva, sva, vva, yva, L)
    tr_ends_all = wtr.ends[(ytr[wtr.ends] >= 0).any(1)]
    va_ends = wva.ends[(yva[wva.ends] >= 0).any(1)]
    va_ends = va_ends[:: max(1, len(va_ends) // ec["max_val_windows"])]
    model = nnm.build_encoder(ec).to(device)
    if init_from:
        ck0 = torch.load(init_from, map_location=device, weights_only=False)
        model.load_state_dict(ck0["state"])
        log(f"fine-tuning from {init_from}")
    opt = torch.optim.AdamW(model.parameters(), lr=ec["lr"] * lr_scale, weight_decay=ec["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, ec["epochs"]))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    ce = nn.CrossEntropyLoss(ignore_index=-1)
    rng = np.random.default_rng(cfg["seed"])
    best, bad, hist, t_prev = 1e9, 0, [], 0.0
    start_ep, finished = 0, False
    stride = max(1, int(ec["train_stride"]))
    store = CkptStore(ckpt_path(cfg, out_name), keep=2)
    clean_tmp(store.d)
    expect = {"config_hash": chash, "feature_schema_hash": feature_schema_hash()}
    loaded = store.load_latest(expect, f"encoder '{out_name}' checkpoint")
    scaler_hash = read_json(fdir / "scaler.json")["hash"]

    def best_payload(ep_done: int) -> dict:
        return {"state": model.state_dict(), "encoder_cfg": ec, "n_features": F, "feature_hash": feature_hash(),
                "scaler_hash": scaler_hash, "config_hash": stable_hash(ec), "train_rows_used": int(cut), "epoch": ep_done}

    if loaded is not None:
        ck, meta, _ = loaded
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        if ck.get("scaler") and device.type == "cuda":
            scaler.load_state_dict(ck["scaler"])
        start_ep, best, bad, hist, t_prev, finished = ck["epoch"], ck["best"], ck["bad"], ck["hist"], ck["seconds"], ck["finished"]
        rng_restore(ck["rng"], rng=rng)
        log(f"resuming encoder from epoch {start_ep}/{ec['epochs']}" + (" (training already finished; going to probe/embeddings)" if finished else ""))
        if not (odir / "encoder.pt").exists() and store.best.exists():
            shutil.copy2(store.best, odir / "encoder.pt")
    t0 = time.time() - t_prev
    if not finished:
        for ep in range(start_ep, ec["epochs"]):
            model.train()
            ends = tr_ends_all[rng.integers(0, stride)::stride]
            rng.shuffle(ends)
            ends = ends[: ec["max_train_windows"]]
            tl, nb = 0.0, 0
            for i in range(0, len(ends) - ec["batch_size"] + 1, ec["batch_size"]):
                e = ends[i:i + ec["batch_size"]]
                x = wtr.batch(e).to(device)
                y = torch.from_numpy(ytr[e].astype(np.int64)).to(device)
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    _, lg = model(x)
                    loss = sum(ce(lg[:, j], y[:, j]) for j in range(len(HORIZONS))) / len(HORIZONS)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), ec["grad_clip"])
                scaler.step(opt); scaler.update()
                tl += loss.item(); nb += 1
            sched.step()
            vl, f1 = encoder_evaluate(model, wva, va_ends, device)
            hist.append({"epoch": ep + 1, "train_loss": tl / max(1, nb), "val_loss": vl, "val_macro_f1_120": f1, "seconds": time.time() - t0})
            log(f"epoch {ep + 1}/{ec['epochs']} train {tl / max(1, nb):.4f} val {vl:.4f} macroF1@1m {f1:.3f} ({time.time() - t0:.0f}s)")
            stop = False
            if vl < best - 1e-4:
                best, bad = vl, 0
                bp = best_payload(ep + 1)
                atomic_torch_save(bp, odir / "encoder.pt")
                atomic_torch_save(bp, store.best)
            else:
                bad += 1
                if bad >= ec["patience"]:
                    log("early stop"); stop = True
            finished = stop or ep + 1 >= ec["epochs"]
            store.save(ep + 1, {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                                "scaler": scaler.state_dict() if device.type == "cuda" else None, "epoch": ep + 1, "best": best, "bad": bad,
                                "hist": hist, "seconds": time.time() - t0, "finished": finished, "rng": rng_capture(rng=rng)},
                       {"stage": "encoder", "epoch": ep + 1, "epochs": ec["epochs"], "best_val": best, "finished": finished,
                        "out_name": out_name, **expect})
            if stop:
                break
    ck = torch.load(odir / "encoder.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["state"])
    # linear probe on the SAME F features (stop rule)
    sub = tr_ends_all[:: max(1, len(tr_ends_all) // 30000)]
    ok = ytr[sub, 1] >= 0
    probe = LogisticRegression(max_iter=300).fit(np.asarray(Xtr[sub[ok]]), ytr[sub[ok], 1])
    ve = va_ends[yva[va_ends, 1] >= 0]
    probe_f1 = float(f1_score(yva[ve, 1], probe.predict(np.asarray(Xva[ve])), average="macro", labels=[0, 1, 2]))
    vl, f1 = encoder_evaluate(model, wva, va_ends, device)
    rep = {"kind": ec["kind"], "val_loss": vl, "val_macro_f1_120": f1, "linear_probe_macro_f1_120": probe_f1,
           "stop_rule_pass": bool(f1 - probe_f1 >= 0.01), "history": hist,
           "rl_train_start_row": int(cut + ec["embargo_steps"]), "params": int(sum(p.numel() for p in model.parameters()))}
    log(f"encoder[{ec['kind']}] val macroF1@1m {f1:.3f} vs linear probe {probe_f1:.3f} -> stop-rule {'PASS' if rep['stop_rule_pass'] else 'NO GAIN (report as such)'}")
    write_json(odir / "encoder_report.json", rep)
    if not no_embeddings:
        for name in ("train", "val", "test"):
            ep_ = odir / f"embeddings_{name}.npy"
            mk = odir / f".emb_{name}.json"
            if ep_.exists() and mk.exists() and read_json(mk).get("config_hash") == chash:
                log(f"  embeddings_{name}.npy already computed, skipping")
                continue
            X, seg, valid, y = _load_scaled(fdir, name)
            w = Windows(X, seg, valid, y, L)
            compute_embeddings(model, w, device, ep_, ec["embed_dim"])
            write_json(mk, {"config_hash": chash})
        log(f"embeddings -> {odir} ({time.time() - t0:.0f}s total)")
    mark_done(cfg, key, chash, {"epochs_run": len(hist)})


# =====================================================================================================================
# 17. STAGE policy: SAC+BC / TD3+BC on precomputed encoder embeddings + LightGBM signals (+ news), modes scratch | finetune | pretrained
# =====================================================================================================================
def expert_params(cfg: dict) -> dict:
    p = dict(cfg["policy"]["expert"])
    tuned = run_dir(cfg, "eval", create=False) / "expert_params.json"
    if tuned.exists():
        p.update(read_json(tuned)["ltiic"])
    return p


def arch_signature(algo, embed_dim, pc, sig_off, news_off) -> dict:
    return {"algo": algo, "embed_dim": embed_dim, "hidden": list(pc["hidden"]), "sig_off": sig_off, "news_off": news_off}


def resolve_policy_file(p: str) -> Path:
    q = Path(p)
    if q.is_dir():
        q = q / "policy.pt"
    if not q.exists():
        raise FileNotFoundError(f"policy checkpoint not found: {p}")
    return q


def pick_starts(data: EnvData, n: int, offset: int = 0) -> np.ndarray:
    k = np.linspace(0, len(data.starts) - 1, n + 1).astype(int)[:-1] + offset
    return data.starts[np.minimum(k, len(data.starts) - 1)]


def stage_policy(cfg: dict, a=None, *, mode: str = "scratch", init_from: str | None = None, out_name: str | None = None,
                 enc_name: str = "encoder", steps: int | None = None, algo: str | None = None, lr_scale: float = 1.0,
                 freeze_fusion: bool = False, bc_lambda0: float | None = None, fill_mode: str | None = None,
                 ckpt_every: int | None = None, save_buffer: bool = True) -> None:
    """Train / fine-tune / load a market-making policy.  scratch = random init (all networks from scratch); finetune = continue training from a
    policy.pt (lower lr, half the BC weight); pretrained = load + validate + evaluate + re-save (no training).
    Embeddings come from a FROZEN encoder (precomputed), so the replay buffer stores 89-d vectors, not raw windows.
    RESUME: every `policy.ckpt_every` (default 5000) env-steps (and on SIGINT/SIGTERM) a checkpoint is written with actor, critics, targets,
    optimisers, log_alpha, step, best-val, eval history, RNG states, the env state and the replay buffer (np.savez; skip with --no-save-buffer,
    then the buffer is refilled with expert rollouts on resume). A rerun continues from the saved step. Logs: <out>/train_log.csv.
    Best checkpoint by validation return -> <out>/policy.pt."""
    import torch
    import csv
    nnm = _nn()
    cfg = copy.deepcopy(cfg)                       # never mutate the caller's config (finetune lowers learning_starts, --steps/--algo override)
    pc = cfg["policy"]
    if algo:
        pc["algo"] = algo
    if steps:
        pc["steps"] = steps
    out_name = out_name or f"policy_{mode}"
    ckpt_every = int(ckpt_every or pc.get("ckpt_every", 5000))
    up = upstream_id(cfg)
    fdir = run_dir(cfg, "features", create=False)
    check_scaler(fdir)
    enc_rep_p = run_dir(cfg, enc_name, create=False) / "encoder_report.json"
    if not enc_rep_p.exists():
        raise SystemExit(f"encoder '{enc_name}' not trained ({enc_rep_p} missing). Run the encoder stage first.")
    enc_rep = read_json(enc_rep_p)
    env_cfg = dict(cfg["env"])
    if fill_mode:
        env_cfg["fill_mode"] = fill_mode
    if mode == "finetune" and not init_from:
        init_from = str(run_dir(cfg, "policy_scratch", create=False) / "policy.pt")
    pc_hash = {k: v for k, v in pc.items() if k not in ("ckpt_every", "checkpoint_every", "device")}
    chash = stable_hash({"policy": pc_hash, "env": env_cfg, "seed": cfg["seed"], "mode": mode, "init_from": init_from, "lr_scale": lr_scale,
                         "freeze_fusion": freeze_fusion, "bc_lambda0": bc_lambda0, "enc": enc_name,
                         "enc_val_loss": round(float(enc_rep["val_loss"]), 6), **up})
    key = f"policy_{out_name}"
    out0 = run_dir(cfg, out_name, create=False)
    fresh_stage(cfg, key, ckpt_subdirs=[out_name], paths=[out0])
    out = run_dir(cfg, out_name)
    if is_done(cfg, key, chash) and (out / "policy.pt").exists():
        log(f"policy '{out_name}' already done for this config (use --fresh to retrain)")
        return
    seed_everything(cfg["seed"]); set_threads(cfg)
    pdev = str(pc.get("device", "inherit"))        # policy.device: inherit (= top-level device) | auto | cpu | cuda
    device = get_device(cfg if pdev == "inherit" else {"device": pdev})
    log(f"policy device: {device}")
    tick = cfg["data"]["tick_size"]
    train_d = EnvData(cfg, "train", enc_name, rl_start_row=enc_rep["rl_train_start_row"] if cfg["encoder"]["train_frac_of_train"] < 1 else 0,
                      news_placebo=bool(pc.get("news_placebo")))
    val_d = EnvData(cfg, "val", enc_name, news_placebo=bool(pc.get("news_placebo")))
    sig_off, news_off = not pc["use_signals"], not pc["use_news"]
    n_envs = pc["n_envs"]
    env = VecMMEnv(train_d, env_cfg, tick, n_envs, cfg["seed"], pc["use_signals"], pc["use_news"])
    eval_env = VecMMEnv(val_d, env_cfg, tick, pc["eval_episodes"], cfg["seed"] + 1, pc["use_signals"], pc["use_news"], auto_reset=False)
    eval_starts = val_d.starts[np.linspace(0, len(val_d.starts) - 1, pc["eval_episodes"]).astype(int)]
    E, D = train_d.embed_dim, env.obs_dim
    algo = pc["algo"]
    Agent = nnm.SACBC if algo == "sac" else nnm.TD3BC
    agent = Agent(E, pc, device, sig_off, news_off, lr_scale)
    sig_now = arch_signature(algo, E, pc, sig_off, news_off)
    start_step = 0
    rscale = {"v": None}                                 # reward scale: rewards are multiplied by this in the buffers only (env/eval stay in bp)

    def load_into(path: Path, optimizers: bool):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck["arch"] != sig_now:
            raise SystemExit(f"architecture mismatch loading {path}:\n  checkpoint {ck['arch']}\n  current    {sig_now}\n"
                             "Use matching --algo / policy.use_signals / policy.use_news / encoder.embed_dim, or train from scratch.")
        agent.load(ck["agent"], optimizers=optimizers)
        if ck.get("meta", {}).get("reward_scale"):
            rscale["v"] = float(ck["meta"]["reward_scale"])    # critics were trained at this scale: keep it when continuing
        return ck

    meta = {"mode": mode, "init_from": init_from, "algo": algo, "arch": sig_now, "feature_hash": feature_hash(),
            "encoder_kind": cfg["encoder"]["kind"], "fill_mode": env_cfg["fill_mode"], "env": env_cfg, "obs_dim": D,
            "use_signals": pc["use_signals"], "use_news": pc["use_news"], "news_placebo": bool(pc.get("news_placebo")), "seed": cfg["seed"], "config_hash": stable_hash(pc),
            "synthetic_data": read_json(fdir / "features.json")["synthetic"]}

    if mode == "pretrained":
        if not init_from:
            raise SystemExit("--mode pretrained needs --init-from <dir or policy.pt>")
        ck = load_into(resolve_policy_file(init_from), optimizers=False)
        res = quick_eval(eval_env, lambda o: agent.act(o, deterministic=True), eval_starts)
        atomic_torch_save({"agent": agent.state(), "arch": sig_now, "meta": {**ck.get("meta", {}), **meta, "pretrained_from": str(init_from)}}, out / "policy.pt")
        write_json(out / "policy_meta.json", {**meta, "val_eval": res})
        log(f"[pretrained] loaded {init_from}; val episode return {res['return_mean']:.3f} bp (+-{res['return_std']:.3f}) -> {out / 'policy.pt'}")
        mark_done(cfg, key, chash)
        return

    ex_params = expert_params(cfg)
    def expert_act(e: VecMMEnv) -> np.ndarray:
        return ltiic_actions(e.raw(), ex_params, env_cfg, tick)

    lam0 = pc["bc"]["lambda0"] if bc_lambda0 is None else bc_lambda0
    if mode == "finetune":
        load_into(resolve_policy_file(init_from), optimizers=False)
        if bc_lambda0 is None:
            lam0 = 0.5 * lam0                       # gentle anchor to the expert while adapting to new data
        pc["learning_starts"] = min(pc["learning_starts"], 1000)
        if freeze_fusion:
            agent.freeze_fusion()
        log(f"[finetune] from {init_from}, lr x{lr_scale}, bc lambda0={lam0}, freeze_fusion={freeze_fusion}")

    log_p = out / "train_log.csv"
    store = CkptStore(ckpt_path(cfg, out_name), keep=2)
    clean_tmp(store.d)
    expect = {"config_hash": chash, "feature_schema_hash": feature_schema_hash()}
    loaded = store.load_latest(expect, f"policy '{out_name}' checkpoint")
    buf, ebuf = ReplayBuffer(pc["buffer_size"], D), ReplayBuffer(max(pc["bc"]["expert_steps"], 1), D)
    rng = np.random.default_rng(cfg["seed"] + start_step)
    total = pc["steps"]
    decay_steps = max(1, int(pc["bc"]["decay_frac"] * total))
    lam_floor = float(pc["bc"].get("floor_frac", 0.0)) * lam0          # BC never fully fades when floor_frac > 0 (anchors the actor to the rule teacher)
    t_prev = 0.0
    best, bad, ev = -1e18, 0, 0
    ep_rets: list[float] = []
    stats: dict = {}
    log_rows: list[dict] = []
    finished, have_buffer = False, False
    ckpt_step = 0
    if loaded is not None:
        ck, cmeta, cidx = loaded
        agent.load(ck["agent"], optimizers=True)
        agent.load_extra_state(ck.get("agent_extra", {}))
        start_step = ckpt_step = int(ck["step"])
        rscale["v"] = float(ck["reward_scale"])
        best, bad, ev, ep_rets, log_rows, t_prev, finished = ck["best"], ck["bad"], ck["ev"], ck["ep_rets"], ck["log_rows"], ck["seconds"], ck["finished"]
        stats = ck.get("stats", {})
        have_buffer = bool(cmeta.get("has_buffer"))
        if have_buffer:
            with np.load(store.path(cidx, ".buf.npz")) as z:
                buf.restore("buf", z)
                ebuf.restore("ebuf", z)
        log(f"resuming policy '{out_name}' from step {start_step}/{total}" + (f" (replay buffer restored: {buf.n} transitions)" if have_buffer else " (no buffer in the checkpoint: refilling with expert rollouts)")
            + (" - already finished" if finished else ""))
        if not (out / "policy.pt").exists() and store.best.exists():
            shutil.copy2(store.best, out / "policy.pt")
    t0 = time.time() - t_prev
    rng_resume = ck["rng"] if loaded is not None else None

    # ---- expert rollouts: initial exploration data + 10% expert batch share (a_E stored with every transition)
    obs = env.reset()
    if not have_buffer and not finished:
        rng = np.random.default_rng(cfg["seed"] + start_step)
        n_exp = 0 if lam0 <= 0 and pc["bc"]["expert_buffer_frac"] <= 0 else pc["bc"]["expert_steps"]
        while n_exp > 0 and ebuf.n < n_exp:
            ae = expert_act(env)
            a_run = np.clip(ae + 0.1 * rng.standard_normal(ae.shape), -1, 1).astype(np.float32)
            nobs, r, done, _ = env.step(a_run)
            ebuf.add(obs, a_run, r, nobs, np.zeros(n_envs, np.float32), ae)
            buf.add(obs, a_run, r, nobs, np.zeros(n_envs, np.float32), ae)
            obs = env.current_obs()
        if ebuf.n:
            log(f"expert rollouts: {ebuf.n} transitions ({time.time() - t0:.1f}s)")
        if rscale["v"] is None:
            cfg_rs = pc.get("reward_scale", "auto")
            if cfg_rs == "auto":
                r_ref = ebuf.rew[:ebuf.n] if ebuf.n else buf.rew[:max(buf.n, 1)]
                sd = float(np.std(r_ref)) if len(r_ref) > 10 else 0.0
                rscale["v"] = 1.0 / sd if sd > 1e-6 else 1.0
            else:
                rscale["v"] = float(cfg_rs)
        RS = rscale["v"]
        for b_ in (buf, ebuf):                                   # rescale the rewards already stored (expert warm-up data)
            b_.rew[:b_.n] *= RS
        obs = env.reset()
    RS = rscale["v"]
    meta["reward_scale"] = RS
    log(f"reward scale x{RS:.3f} (critic targets are in units of 1/{1 / RS:.3f} bp of N_ref per step)")
    if loaded is not None:                                       # restore the exact mid-run state AFTER the (skipped or repeated) warm-up
        if have_buffer:
            env.set_state(ck["env"])
        obs = env.current_obs()
        rng = np.random.default_rng(0)
        rng_restore(rng_resume, rng=rng)

    fields = ["step", "seconds", "steps_per_s", "critic_loss", "actor_loss", "bc_loss", "bc_lambda", "alpha", "q_mean", "train_ep_return", "val_return", "val_abs_inv"]

    def rewrite_log() -> None:
        tmp = _tmp(log_p)
        with open(tmp, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(log_rows)
        os.replace(tmp, log_p)

    rewrite_log()
    logf = open(log_p, "a", newline="")
    lw = csv.DictWriter(logf, fieldnames=fields)
    step = start_step
    ee = pc["eval_every"]

    def policy_payload(extra=None) -> dict:
        return {"agent": agent.state(), "arch": sig_now, "step": step, "meta": meta, **(extra or {})}

    def save_resume_ckpt(is_final: bool = False) -> None:
        payload = {"agent": agent.state(), "agent_extra": agent.extra_state(), "step": step, "reward_scale": RS, "best": best, "bad": bad, "ev": ev,
                   "ep_rets": ep_rets, "log_rows": log_rows, "seconds": time.time() - t0, "finished": is_final,
                   "stats": {k: float(v) for k, v in stats.items() if v is not None}, "env": env.get_state(), "rng": rng_capture(rng=rng)}
        bufd = None
        if save_buffer and not is_final:
            bufd = {**buf.dump("buf"), **ebuf.dump("ebuf")}
        store.save(step, payload, {"stage": "policy", "step": step, "total": total, "best_val": best, "finished": is_final, "out_name": out_name, **expect}, bufd)

    def evaluate_and_log(final=False):
        nonlocal best, bad
        res = quick_eval(eval_env, lambda o: agent.act(o, deterministic=True), eval_starts)
        better = res["return_mean"] > best
        if better:
            best, bad = res["return_mean"], 0
            pl = policy_payload({"val_return": res["return_mean"]})
            atomic_torch_save(pl, out / "policy.pt")
            atomic_torch_save(pl, store.best)
        else:
            bad += 1
        fl = lambda v: None if v is None else float(v)  # noqa: E731
        row = {"step": step, "seconds": round(time.time() - t0, 1), "steps_per_s": round((step - start_step) / max(1e-9, time.time() - t0), 1),
               "critic_loss": fl(stats.get("critic_loss")), "actor_loss": fl(stats.get("actor_loss")), "bc_loss": fl(stats.get("bc_loss")),
               "bc_lambda": round(max(lam_floor, lam0 * (1 - step / decay_steps)), 4), "alpha": fl(stats.get("alpha")), "q_mean": fl(stats.get("q_mean")),
               "train_ep_return": float(np.mean(ep_rets[-50:])) if ep_rets else None, "val_return": res["return_mean"], "val_abs_inv": res["abs_inv_mean"]}
        log_rows.append(row)
        lw.writerow(row); logf.flush()
        log(f"step {step:7d} | val return {res['return_mean']:8.3f} bp |z| {res['abs_inv_mean']:.2f} | train ep {row['train_ep_return']} | "
            f"{row['steps_per_s']} steps/s{' *best*' if better else ''}")
        return bad >= 20          # stop rule (c): no validation improvement for 20 evaluation rounds

    stop = finished
    interrupted = False
    with GracefulStop() as gs:
        while step < total and not stop:
            if step < pc["learning_starts"] and mode == "scratch" and ebuf.n == 0:
                act = rng.uniform(-1, 1, (n_envs, 4)).astype(np.float32)
            else:
                act = agent.act(obs, deterministic=False)
            ae = expert_act(env)
            nobs, r, done, info = env.step(act)
            buf.add(obs, act, r * RS, nobs, np.zeros(n_envs, np.float32), ae)   # time-limit end is truncation, never terminal
            ep_rets.extend(info["ep_return"][done].tolist())
            obs = env.current_obs()
            step += n_envs
            if buf.n >= max(pc["batch_size"], pc["learning_starts"]):
                lam = max(lam_floor, lam0 * (1 - step / decay_steps))
                for _ in range(max(1, int(round(n_envs * pc["utd"])))):
                    if ebuf.n and pc["bc"]["expert_buffer_frac"] > 0:
                        ne = int(pc["batch_size"] * pc["bc"]["expert_buffer_frac"])
                        b1, b2 = buf.sample(pc["batch_size"] - ne, rng, device), ebuf.sample(ne, rng, device)
                        batch = tuple(torch.cat([x, y]) for x, y in zip(b1, b2))
                    else:
                        batch = buf.sample(pc["batch_size"], rng, device)
                    stats = agent.update(batch, lam)
            if step - ev * ee >= ee:
                ev = step // ee
                stop = evaluate_and_log()
            if gs.flag:
                interrupted = True
                break
            if step - ckpt_step >= ckpt_every and not stop and step < total:
                save_resume_ckpt()
                ckpt_step = step
                log(f"  checkpoint saved at step {step} -> {store.d}")
    if interrupted:
        save_resume_ckpt()
        logf.close()
        log(f"stopped at step {step}; checkpoint saved. Re-run the same command to resume.")
        raise SystemExit(130)
    if not finished:
        if not (out / "policy.pt").exists() or step % ee != 0:
            evaluate_and_log(final=True)
        save_resume_ckpt(is_final=True)
    logf.close()
    meta["steps_trained"] = step
    meta["best_val_return"] = best
    write_json(out / "policy_meta.json", meta)
    mark_done(cfg, key, chash, {"steps": step})
    log(f"[{mode}] done in {time.time() - t0:.0f}s. best val return {best:.3f} bp -> {out / 'policy.pt'}")


# =====================================================================================================================
# 18. EVALUATION: expert tuning (tune), rule experts + policies on TEST (evaluate), ladder E0..E5/E2p, fee sweep, signal report, dealer gate
# =====================================================================================================================
FILLS = ["snapshot_approx", "conservative", "queue_aware"]


def run_rule(name: str, params: dict, data: EnvData, cfg: dict, starts, fill: str, d_override=None, seed=0) -> tuple[dict, dict]:
    env_cfg = dict(cfg["env"])
    if d_override is not None:
        env_cfg["inv_threshold_frac"] = d_override
    env = VecMMEnv(data, env_cfg, cfg["data"]["tick_size"], len(starts), seed, True, False, fill_mode=fill, auto_reset=False)
    fn = EXPERTS[name]
    rec = rollout(env, lambda o: fn(env.raw(), params, env_cfg, cfg["data"]["tick_size"]), starts)
    return episode_metrics(rec, data, cfg["data"]["tick_size"], env_cfg["n_ref"]), rec


def tune_experts(cfg: dict, val: EnvData, out: Path) -> dict:
    """Grid-search the LTIIC / LIIC rule experts on VAL (mean episode P&L, snapshot_approx fills), then freeze. LTIIC is the BC teacher, so this
    runs BEFORE policy training. RESUME: every grid point's score is saved to <out>/tune_partial.json; finished points are skipped."""
    import itertools
    g = cfg["evaluate"]["tune_grid"]
    starts = pick_starts(val, cfg["evaluate"]["episodes"])
    thr = cfg["policy"]["expert"]["signal_threshold"]
    best = {"ltiic": (-1e18, None), "liic": (-1e18, None)}
    part_p = out / "tune_partial.json"
    chash = stable_hash({"grid": g, "thr": thr, "episodes": cfg["evaluate"]["episodes"], "env": cfg["env"], **upstream_id(cfg)})
    part = read_json(part_p) if part_p.exists() and read_json(part_p).get("config_hash") == chash and not FRESH else {"config_hash": chash, "scores": {}}
    if part["scores"]:
        log(f"tune: resuming, {len(part['scores'])} grid points already scored")
    n_new = 0
    for a, b, c, d in itertools.product(g["a"], g["b"], g["c"], g["d"]):
        p = {"a": a, "b": b, "c": c, "d": d, "signal_threshold": thr}
        k = f"{a},{b},{c},{d}"
        if k in part["scores"]:
            score = part["scores"][k]
        else:
            m, _ = run_rule("ltiic", p, val, cfg, starts, "snapshot_approx", d)
            score = m["EPnL_mean"] if np.isfinite(m["EPnL_mean"]) else -1e18
            part["scores"][k] = score
            n_new += 1
            if n_new % 20 == 0:
                write_json(part_p, part)
        if score > best["ltiic"][0]:
            best["ltiic"] = (score, p)
        if c == 0.0 and score > best["liic"][0]:
            best["liic"] = (score, p)
    write_json(part_p, part)
    res = {"ltiic": best["ltiic"][1], "liic": best["liic"][1], "val_EPnL": {k: v[0] for k, v in best.items()},
           "selected_by": "mean episode P&L (the quantity the RL agent maximises) on VALIDATION episodes (snapshot_approx fills), then frozen"}
    write_json(out / "expert_params.json", res)
    return res


def stage_tune(cfg: dict, a=None) -> dict:
    """Tune LTIIC/LIIC on VAL -> <run>/eval/expert_params.json (the BC teacher for the policy stages, and the E0 floor)."""
    base = run_dir(cfg, "eval")
    chash = stable_hash({"grid": cfg["evaluate"]["tune_grid"], "thr": cfg["policy"]["expert"]["signal_threshold"], "episodes": cfg["evaluate"]["episodes"],
                         "env": cfg["env"], "seed": cfg["seed"], **upstream_id(cfg)})
    fresh_stage(cfg, "tune", paths=[base / "expert_params.json", base / "tune_partial.json"])
    if is_done(cfg, "tune", chash) and (base / "expert_params.json").exists():
        log("expert tuning already done (use --fresh to redo)")
        return read_json(base / "expert_params.json")
    seed_everything(cfg["seed"]); set_threads(cfg)
    val = EnvData(cfg, "val")
    experts = tune_experts(cfg, val, base)
    log(f"tuned LTIIC: {experts['ltiic']} | LIIC: {experts['liic']}")
    mark_done(cfg, "tune", chash)
    return experts


def md_table(rows: list[dict]) -> str:
    cols = ["EPnL_mean", "EPnL_bp_Nref", "MAP", "RPT", "PnLMAP", "Sharpe_daily", "max_drawdown", "fill_rate", "inventory_half_life_steps", "adverse_selection_ratio"]
    h = "| model | fills | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 2) + "\n"
    f = lambda v: "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else (f"{v:.3f}" if isinstance(v, float) else str(v))  # noqa: E731
    return h + "\n".join(f"| {r['model']} | {r['fill']} | " + " | ".join(f(r[c]) for c in cols) + " |" for r in rows)


def eval_policy_on_split(cfg: dict, pdir: str, enc: str, split: str) -> tuple[dict, np.ndarray, dict]:
    """Deterministic rollouts of one policy dir under both fill modes. -> (metrics per fill, starts, checkpoint)."""
    actor, ck = load_actor(run_dir(cfg, pdir, create=False) / "policy.pt")
    pd_ = EnvData(cfg, split, enc, news_placebo=bool(ck["meta"].get("news_placebo")))
    st = pick_starts(pd_, cfg["evaluate"]["episodes"])
    res = {}
    for fill in FILLS:
        env = VecMMEnv(pd_, cfg["env"], cfg["data"]["tick_size"], len(st), 0, ck["meta"]["use_signals"], ck["meta"]["use_news"], fill_mode=fill, auto_reset=False)
        rec = rollout(env, lambda o: deterministic_action(actor, ck["arch"]["algo"], o), st)
        res[fill] = episode_metrics(rec, pd_, cfg["data"]["tick_size"], cfg["env"]["n_ref"])
    return res, st, ck


def write_eval_report(cfg: dict, out: Path, rows: list[dict], results: dict, split: str) -> None:
    syn = read_json(run_dir(cfg, "features", create=False) / "features.json")["synthetic"]
    md = [f"# Evaluation ({split} split) - run `{cfg['run_name']}`", ""]
    if syn:
        md += ["> **SYNTHETIC DATA. These numbers are a smoke test of the pipeline, not evidence of any trading skill.**", ""]
    md += ["Episodes per row: %d, steps per episode: %d, fills: snapshot_approx (optimistic), conservative and queue_aware." % (cfg["evaluate"]["episodes"], cfg["env"]["episode_steps"]), "",
           md_table(rows), "", "Markout (bp per unit, + = good for the dealer) and attribution, snapshot_approx:", ""]
    for k, m in results.items():
        if k.endswith("snapshot_approx"):
            md.append(f"- {k}: markouts {json.dumps({x: round(y, 3) for x, y in m['markout_bp'].items()})}, attribution {json.dumps({x: round(y, 3) for x, y in m['attribution'].items()})}")
    (out / "report.md").write_text("\n".join(md))
    log(md_table(rows)); log(f"-> {out / 'report.md'}")


def evaluate_all(cfg: dict, policies: list[str], split: str, out_tag: str = "", skip_tune: bool = False) -> None:
    """E0 rule experts (FOIC / LIIC / LTIIC, both fill modes) + listed learned policies ('label=policy_dir[:encoder_dir]') on `split`.
    Writes <run>/eval[_tag]/{results.json, report.md}; a learned policy that beats the rules by a lot with a smooth equity curve is a LEAKAGE SUSPECT."""
    base = run_dir(cfg, "eval")
    out = run_dir(cfg, f"eval_{out_tag}") if out_tag else base
    if not (base / "expert_params.json").exists():
        if skip_tune:
            raise SystemExit(f"{base / 'expert_params.json'} missing: run the `tune` stage first")
        stage_tune(cfg)
    experts = read_json(base / "expert_params.json")
    data = EnvData(cfg, split)
    starts = pick_starts(data, cfg["evaluate"]["episodes"])
    rows, results, recs = [], {}, {}
    foic_p = {"d": cfg["policy"]["expert"]["d"]}
    for name, params in (("foic", foic_p), ("liic", experts["liic"]), ("ltiic", experts["ltiic"])):
        for fill in FILLS:
            m, rec = run_rule(name, params, data, cfg, starts, fill)
            rows.append({"model": f"E0 {name.upper()}", "fill": fill, **m}); recs[(name, fill)] = m["epnl_per_episode"]
            results[f"E0_{name}_{fill}"] = m
    for spec in policies:
        label, _, rest = spec.partition("=")
        pdir, _, enc = rest.partition(":")
        enc = enc or "encoder"
        if not (run_dir(cfg, pdir, create=False) / "policy.pt").exists():
            log(f"  WARNING: {pdir}/policy.pt not found, skipping '{label}'")
            continue
        res, st, ck = eval_policy_on_split(cfg, pdir, enc, split)
        for fill in FILLS:
            m = res[fill]
            if not np.array_equal(st, starts):
                raise ValueError("unpaired evaluation starts")
            m["vs_LTIIC_paired_bootstrap"] = paired_bootstrap(np.array(m["epnl_per_episode"]), np.array(recs[("ltiic", fill)]))
            rows.append({"model": f"{label} ({ck['arch']['algo']}+BC)", "fill": fill, **m}); results[f"{label}_{fill}"] = m
    write_json(out / "experiment.json", {"config": cfg, "split": split, "starts": starts.tolist()})
    write_json(out / "results.json", results)
    write_eval_report(cfg, out, rows, results, split)


def stage_evaluate(cfg: dict, a) -> None:
    seed_everything(cfg["seed"]); set_threads(cfg)
    if a.tune_only:
        stage_tune(cfg)
        return
    pols = a.policies if a.policies else ["scratch=policy_scratch", "finetune=policy_finetune", "pretrained=policy_pretrained"]
    evaluate_all(cfg, pols, a.split, a.out_tag, a.skip_tune)


def stage_fee_sweep(cfg: dict, a) -> None:
    """Fee sensitivity: env.fee_bp is applied in the env reward/equity, so the same trained policies are re-evaluated on TEST at each fee;
    rule experts reuse the fee-0 tuned params. Results: <run>/eval_fee<X>/{results.json, report.md}.
    Bybit VIP0 maker is 2 bp, taker 5.5 bp (UNVERIFIED); the default sweep is 0, 1, 2 bp. RESUME: a fee whose results.json exists is skipped."""
    pols = a.policies if a.policies else ["scratch=policy_scratch", "finetune=policy_finetune", "pretrained=policy_pretrained"]
    fees = [f.strip() for f in str(a.fees).replace(",", " ").split() if f.strip()]
    fresh_stage(cfg, "fee-sweep", paths=[run_dir(cfg, f"eval_fee{f}", create=False) for f in fees])
    base = run_dir(cfg, "eval")
    if not (base / "expert_params.json").exists():
        stage_tune(cfg)
    for f in fees:
        tag = f"fee{f}"
        rp = run_dir(cfg, f"eval_{tag}", create=False) / "results.json"
        meta_p = run_dir(cfg, f"eval_{tag}", create=False) / ".fee_sweep.json"
        chash = stable_hash({"fee": f, "pols": pols, "split": "test", "env": cfg["env"], "ep": cfg["evaluate"]["episodes"], **upstream_id(cfg)})
        if rp.exists() and meta_p.exists() and read_json(meta_p).get("config_hash") == chash:
            log(f"== maker fee {f} bp: already done, skipping")
            continue
        log(f"== maker fee {f} bp")
        c2 = build_config_from(cfg, {"env": {"fee_bp": _parse_value(f)}})
        seed_everything(c2["seed"]); set_threads(c2)
        evaluate_all(c2, pols, "test", tag, skip_tune=True)
        write_json(meta_p, {"config_hash": chash})


def build_config_from(cfg: dict, overlay: dict) -> dict:
    return deep_merge(cfg, overlay)


def stage_ladder(cfg: dict, a, ids: list[str] | None = None, seeds: list[int] | None = None, multiseed: list[str] | None = None) -> None:
    """Experiment ladder: E0 = tuned rule experts (no training); E1..E5/E2p = encoder + policy variants (LADDER dict). Each experiment trains its
    encoder (enc_<kind>, shared between experiments) if missing, then trains `policy_<tag>` from scratch with the experiment's overrides and
    evaluates it on TEST under both fills. Entries in --ladder-multiseed run every seed in --ladder-seeds, the others the first seed only.
    RESUME: each (experiment, seed) finishes by writing <run>/eval/ladder_units/<tag>.json and is skipped on re-run; an interrupted policy or
    encoder continues from its own checkpoint."""
    ids = ids if ids is not None else [x for x in a.ladder.split(",") if x]
    seeds = seeds if seeds is not None else [int(x) for x in str(a.ladder_seeds).split(",")]
    multiseed = multiseed if multiseed is not None else [x for x in str(a.ladder_multiseed).split(",") if x]
    for eid in ids:
        if eid not in LADDER:
            raise SystemExit(f"unknown ladder id {eid}; choose from {sorted(LADDER)}")
    base = run_dir(cfg, "eval")
    udir = run_dir(cfg, "eval", "ladder_units")
    fresh_stage(cfg, "ladder", paths=[udir])
    udir = run_dir(cfg, "eval", "ladder_units")
    if not (base / "expert_params.json").exists():
        stage_tune(cfg)
    tags = []
    for eid in ids:
        e = LADDER[eid]
        ov = {k: v for k, v in e.items() if k != "desc"}
        enc = f"enc_{e['encoder']['kind']}"
        for sd in (seeds if eid in multiseed else seeds[:1]):
            tag = eid if sd == seeds[0] else f"{eid}_s{sd}"
            tags.append((tag, enc))
            unit = udir / f"{tag}.json"
            chash = stable_hash({"fills": FILLS, "ov": ov, "seed": sd, "base": {k: cfg[k] for k in ("encoder", "policy", "env", "evaluate")}, **upstream_id(cfg)})
            if unit.exists() and read_json(unit).get("config_hash") == chash:
                log(f"[ladder] {tag}: already done, skipping")
                continue
            log(f"[ladder] {tag}: {e['desc']} (seed {sd})")
            c_tr = deep_merge(cfg, ov)
            stage_encoder(c_tr, None, out_name=enc)          # shared between experiments of the same kind; skipped when already done
            c_pol = deep_merge(c_tr, {"seed": sd})
            stage_policy(c_pol, None, mode="scratch", out_name=f"policy_{tag}", enc_name=enc)
            res, st, ck = eval_policy_on_split(cfg, f"policy_{tag}", enc, "test")
            write_json(unit, {"config_hash": chash, "tag": tag, "encoder": enc, "desc": e["desc"], "seed": sd, "algo": ck["arch"]["algo"],
                              "metrics": res, "starts": st.tolist()})
    # aggregate: E0 rules + every finished ladder unit (same layout as the old run_ladder output)
    pols = []
    for tag, enc in tags:
        if (udir / f"{tag}.json").exists():
            pols.append(f"{tag}=policy_{tag}:{enc}")
    base_results = {}
    data = EnvData(cfg, "test")
    starts = pick_starts(data, cfg["evaluate"]["episodes"])
    experts = read_json(base / "expert_params.json")
    rows, recs = [], {}
    for name, params in (("foic", {"d": cfg["policy"]["expert"]["d"]}), ("liic", experts["liic"]), ("ltiic", experts["ltiic"])):
        for fill in FILLS:
            m, _ = run_rule(name, params, data, cfg, starts, fill)
            rows.append({"model": f"E0 {name.upper()}", "fill": fill, **m}); recs[(name, fill)] = m["epnl_per_episode"]
            base_results[f"E0_{name}_{fill}"] = m
    for tag, enc in tags:
        if not (udir / f"{tag}.json").exists():
            continue
        u = read_json(udir / f"{tag}.json")
        for fill in FILLS:
            m = u["metrics"][fill]
            if not np.array_equal(np.asarray(u["starts"]), starts):
                raise ValueError("unpaired ladder starts")
            m["vs_LTIIC_paired_bootstrap"] = paired_bootstrap(np.array(m["epnl_per_episode"]), np.array(recs[("ltiic", fill)]))
            rows.append({"model": f"{tag} ({u['algo']})", "fill": fill, **m}); base_results[f"{tag}_{fill}"] = m
    write_json(base / "results.json", base_results)
    write_eval_report(cfg, base, rows, base_results, "test")
    mark_done(cfg, "ladder", stable_hash({"ids": ids, "seeds": seeds, "ms": multiseed}), {"units": len(pols)})


# ---- out-of-sample honesty report for the LightGBM signal heads
def _auc(score, up):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(up, score)) if 0 < up.sum() < len(up) else float("nan")


def block_ci(score, up, blocks, n=300, seed=0):
    rng = np.random.default_rng(seed)
    ub = np.unique(blocks)
    idx = {b: np.flatnonzero(blocks == b) for b in ub}
    out = []
    for _ in range(n):
        pick = rng.choice(ub, len(ub))
        ii = np.concatenate([idx[b] for b in pick])
        out.append(_auc(score[ii], up[ii]))
    return [float(np.nanquantile(out, 0.025)), float(np.nanquantile(out, 0.975))]


def evaluate_block(p, y, prior_tr, blocks):
    from sklearn.metrics import log_loss
    lab = list(range(N_CLASSES))
    ev_prior = np.bincount(y, minlength=N_CLASSES) / len(y)
    r = {"n": int(len(y)), "class_share": ev_prior.round(3).tolist(), "acc": float((p.argmax(1) == y).mean()),
         "acc_majority_train": float((y == prior_tr.argmax()).mean()), "acc_majority_eval_ORACLE": float(ev_prior.max()),
         "logloss": float(log_loss(y, p, labels=lab)), "logloss_train_prior": float(log_loss(y, np.tile(prior_tr, (len(y), 1)), labels=lab)),
         "logloss_eval_prior_ORACLE": float(log_loss(y, np.tile(ev_prior, (len(y), 1)), labels=lab))}
    m = y != 1
    if m.sum() > 50:
        s = p[m, 2] - p[m, 0]
        up = (y[m] == 2).astype(int)
        r["dir_n"], r["dir_auc"] = int(m.sum()), _auc(s, up)
        r["dir_acc"] = float(((s > 0) == (up == 1)).mean())
        r["dir_auc_ci95_block_bootstrap"] = block_ci(s, up, blocks[m])
    return r


def stage_signal_report(cfg: dict, a=None) -> None:
    """Out-of-sample honesty report for the LightGBM signal heads: for val and test (and each test day) and each horizon: 3-class accuracy vs
    the train-majority class and vs the evaluation-set majority (ORACLE baseline), log-loss vs the train prior, directional AUC of (p_up - p_down)
    with a block-bootstrap 95% CI. Writes <run>/eval/signal_report.json."""
    fdir, sdir = run_dir(cfg, "features", create=False), run_dir(cfg, "signals", create=False)
    prior = np.asarray(read_json(sdir / "prior.json"))
    rep = {}
    for split in ("val", "test"):
        m = np.load(fdir / split / "meta.npz")
        y = np.load(fdir / split / "labels.npy")
        sig = np.load(sdir / f"signals_{split}.npy")
        day = m["day_idx"]
        for j, H in enumerate(HORIZONS):
            ok = m["valid"] & (y[:, j] >= 0)
            blocks = np.arange(len(y)) // 1200
            rep[f"{split}/{HORIZON_NAMES[j]}"] = evaluate_block(sig[ok, 3 * j:3 * j + 3].astype(np.float64), y[ok, j].astype(int), prior[j], blocks[ok])
            for d in np.unique(day[ok]):
                k = ok & (day == d)
                if k.sum() > 2000:
                    rep[f"{split}/{HORIZON_NAMES[j]}/day{int(d)}"] = evaluate_block(sig[k, 3 * j:3 * j + 3].astype(np.float64), y[k, j].astype(int), prior[j], blocks[k])
    write_json(run_dir(cfg, "eval") / "signal_report.json", rep)
    log(f"{'block':22s} {'n':>7s} {'shares':>20s} {'acc':>6s} {'maj_tr':>6s} {'maj_ORA':>7s} {'LL':>6s} {'LL_tr':>6s} {'LL_ORA':>6s} {'dirAUC':>7s} {'CI95':>14s}")
    for k, r in rep.items():
        ci = r.get("dir_auc_ci95_block_bootstrap")
        log(f"{k:22s} {r['n']:7d} {str(r['class_share']):>20s} {r['acc']:6.3f} {r['acc_majority_train']:6.3f} {r['acc_majority_eval_ORACLE']:7.3f} "
            f"{r['logloss']:6.3f} {r['logloss_train_prior']:6.3f} {r['logloss_eval_prior_ORACLE']:6.3f} {r.get('dir_auc', float('nan')):7.3f} "
            f"{'' if ci is None else '[%.3f,%.3f]' % tuple(ci):>14s}")


def stage_gate(cfg: dict, a) -> None:
    """Dealer-mode go/no-go gate: may the learned policy quote live users? Synthetic dealer-flow simulator on TEST days: Poisson arrivals, log-normal
    sizes, price-sensitive participation, N seeds. The GATE scenario has no informed users (non-circular); a second scenario with 30% informed users
    (who use the FUTURE by construction) is informational only. PASS iff (i) mean episode P&L >= tuned LTIIC (neutral flow), (ii) max drawdown
    <= 1.25 x LTIIC, (iii) fallback rate < 1% (needs --model-dir: the serving self-check of an EXPORTED model; unmeasured = not passed)."""
    seed_everything(cfg["seed"]); set_threads(cfg)
    tick = cfg["data"]["tick_size"]
    data = EnvData(cfg, "test", a.encoder)
    starts = pick_starts(data, cfg["evaluate"]["episodes"])
    actor, ck = load_actor(run_dir(cfg, a.policy, create=False) / "policy.pt")
    ex = read_json(run_dir(cfg, "eval", create=False) / "expert_params.json")["ltiic"]
    fb = None
    if a.model_dir:
        try:
            from ai_models.serving.selfcheck import check
        except ImportError as e:
            raise SystemExit(f"--model-dir needs the ai_models serving package on the path ({e}); run from the repo root") from e
        fb = check(a.model_dir, cfg, 300)["fallback_rate"]
    scen = {}
    for sname, inf in (("neutral", 0.0), ("informed_circular", cfg["env"]["dealer_flow"]["informed_frac"])):
        pol_cfg = dict(cfg["env"]); pol_cfg["dealer_flow"] = {**cfg["env"]["dealer_flow"], "informed_frac": inf}
        ltc_cfg = dict(pol_cfg); ltc_cfg["inv_threshold_frac"] = ex["d"]
        res = {"policy": [], "ltiic": []}
        for seed in range(cfg["evaluate"]["dealer_gate_seeds"]):
            e1 = VecMMEnv(data, pol_cfg, tick, len(starts), 1000 + seed, ck["meta"]["use_signals"], ck["meta"]["use_news"], fill_mode="dealer_flow", auto_reset=False)
            m1 = episode_metrics(rollout(e1, lambda o: deterministic_action(actor, ck["arch"]["algo"], o), starts), data, tick, cfg["env"]["n_ref"])
            e2 = VecMMEnv(data, ltc_cfg, tick, len(starts), 1000 + seed, True, False, fill_mode="dealer_flow", auto_reset=False)
            m2 = episode_metrics(rollout(e2, lambda o: ltiic_actions(e2.raw(), ex, ltc_cfg, tick), starts), data, tick, cfg["env"]["n_ref"])
            res["policy"].append((m1["EPnL_mean"], m1["max_drawdown"])); res["ltiic"].append((m2["EPnL_mean"], m2["max_drawdown"]))
        p, l = np.asarray(res["policy"]), np.asarray(res["ltiic"])
        scen[sname] = {"policy_mean_EPnL": float(p[:, 0].mean()), "ltiic_mean_EPnL": float(l[:, 0].mean()),
                       "policy_mean_maxDD": float(p[:, 1].mean()), "ltiic_mean_maxDD": float(l[:, 1].mean()), "seeds": len(p)}
    g = scen["neutral"]
    crit = {"pnl_ge_ltiic_neutral_flow": bool(g["policy_mean_EPnL"] >= g["ltiic_mean_EPnL"]),
            "drawdown_le_1.25x_ltiic_neutral_flow": bool(g["policy_mean_maxDD"] <= 1.25 * max(g["ltiic_mean_maxDD"], 1e-9)),
            "fallback_rate_lt_1pct": None if fb is None else bool(fb < 0.01)}
    gate = {"pass": bool(all(v is True for v in crit.values())), "criteria": crit, "scenarios": scen, "fallback_rate": fb,
            "policy_mean_EPnL": g["policy_mean_EPnL"], "ltiic_mean_EPnL": g["ltiic_mean_EPnL"],
            "policy_mean_maxDD": g["policy_mean_maxDD"], "ltiic_mean_maxDD": g["ltiic_mean_maxDD"], "seeds": g["seeds"],
            "synthetic_data": read_json(run_dir(cfg, "features", create=False) / "features.json")["synthetic"],
            "caveat": "Gate uses a synthetic dealer-flow simulator with UNINFORMED users (no future information, so the gate is not circular); "
                      "the informed_circular scenario peeks at the future by construction and is informational only. Unmeasured fallback counts as not passed."}
    write_json(run_dir(cfg, "eval") / "dealer_gate.json", gate)
    log(("GATE PASS" if gate["pass"] else "GATE FAIL") + f" {gate}")


# =====================================================================================================================
# 19. STAGE synthetic / status / all / smoke
# =====================================================================================================================
def stage_synthetic(cfg: dict, a) -> None:
    """SYNTHETIC replay days (+ synthetic headlines when news is enabled) for smoke runs. NOT REAL MARKET DATA (MANIFEST.json says synthetic=true)."""
    d = cfg["data"]
    g = d["synthetic_gen"]
    out = Path(a.out) if a.out else storage_path(d["replay_dir"])
    hours = a.hours if a.hours else g["hours_per_day"]
    seed = a.synth_seed if a.synth_seed is not None else g["seed"]
    want = {"synthetic": True, "symbol": d["symbol"], "start": d["start"], "end": d["end"], "levels": N_LEVELS, "hours_per_day": hours, "seed": seed, "tick": d["tick_size"]}
    man = read_manifest(out, d["symbol"])
    have_all = all((out / d["symbol"] / f"{x}.parquet").exists() for x in date_range(d["start"], d["end"]))
    if have_all and not FRESH and all(man.get(k) == v for k, v in want.items()):
        log(f"synthetic replay already generated in {out / d['symbol']}")
    else:
        ps = generate_synthetic(out, d["symbol"], d["start"], d["end"], hours, g["base_price"], d["tick_size"], seed)
        log(f"[SYNTHETIC] wrote {len(ps)} day files to {out / d['symbol']}")
    if cfg["news"]["enabled"] and not a.no_news:
        npth = storage_path(cfg["news"]["path"]) if cfg["news"].get("source") == "synthetic" else STORAGE / "news/synthetic_news.parquet"
        if not npth.exists() or FRESH:
            log(f"[SYNTHETIC] wrote {synthetic_news(d['start'], d['end'], 60, 0, npth)}")


def _dir_size_mb(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6 if p.exists() else 0.0


def stage_status(cfg: dict, a=None) -> None:
    """Prints which stages are done and which checkpoints exist (reads JSON sidecars only: works without torch)."""
    rd = run_dir(cfg, create=False)
    log(f"run '{cfg['run_name']}'\n  storage : {STORAGE}\n  run dir : {rd}\n  ckpt dir: {ckpt_path(cfg)}")
    d = cfg["data"]
    rdir = storage_path(d["replay_dir"]) / d["symbol"]
    days = date_range(d["start"], d["end"])
    have = sum((rdir / f"{x}.parquet").exists() for x in days)
    log(f"\ndata      : {have}/{len(days)} replay days in {rdir}" + ("  (SYNTHETIC)" if d.get("synthetic") else ""))
    npth = storage_path(cfg["news"]["path"])
    log(f"news      : {'enabled' if cfg['news']['enabled'] else 'disabled'}; {npth} {'present' if npth.exists() else 'MISSING'}")
    fj = rd / "features" / "features.json"
    log(f"features  : {'built' if fj.exists() else 'not built'}" + (f" (config {read_json(fj)['config_hash']}, taus {[round(t, 2) for t in read_json(fj)['taus_bp']]})" if fj.exists() else ""))
    dn = rd / ".done"
    done = sorted(p.stem for p in dn.glob("*.json")) if dn.exists() else []
    log("\nfinished stages (.done markers): " + (", ".join(done) if done else "none"))
    root = ckpt_path(cfg)
    log("\ncheckpoints:")
    any_ck = False
    if root.exists():
        for sub in sorted(p for p in root.iterdir() if p.is_dir()):
            if sub.name == "signals":
                files = list(sub.glob("H*_*"))
                hz = sorted({f.name.split("_")[0] for f in files})
                nres = len(list(sub.glob("H*_result.json")))
                nfold = len(list(sub.glob("H*_oof*.npy")))
                nfin = len(list(sub.glob("H*_final.json")))
                log(f"  signals            : {nres}/{len(HORIZONS)} horizons complete, {nfin} final models, {nfold} OOF folds saved ({', '.join(hz) or '-'})")
                any_ck = True
                continue
            st = CkptStore(sub)
            m = st.latest_meta()
            if not m:
                continue
            any_ck = True
            when = datetime.fromtimestamp(m.get("time", 0)).strftime("%Y-%m-%d %H:%M:%S")
            if m.get("stage") == "encoder":
                prog = f"epoch {m['epoch']}/{m['epochs']}, best val loss {m['best_val']:.4f}"
            elif m.get("stage") == "policy":
                prog = f"step {m['step']}/{m['total']}, best val return {m['best_val']:.3f}" + (", replay buffer saved" if m.get("has_buffer") else "")
            else:
                prog = json.dumps({k: v for k, v in m.items() if k not in ("config_hash", "feature_schema_hash")})
            log(f"  {sub.name:19s}: {prog}{' [FINISHED]' if m.get('finished') else ''}  ({when}, {_dir_size_mb(sub):.0f} MB)")
    if not any_ck:
        log("  none")
    lu = rd / "eval" / "ladder_units"
    if lu.exists():
        log(f"\nladder units done: {', '.join(sorted(p.stem for p in lu.glob('*.json'))) or 'none'}")
    fee = sorted(p.parent.name for p in rd.glob("eval_fee*/results.json")) if rd.exists() else []
    if fee:
        log(f"fee-sweep done   : {', '.join(fee)}")
    log("\nResume = run the same command again; --fresh discards the checkpoints of the stage(s) you run.")


DEFAULT_CHAIN = ["data", "news", "features", "audit", "signals", "news-score", "encoder", "tune", "policy", "evaluate", "ladder", "fee-sweep"]
_CHAIN_ALIASES = {"news-download": "news", "synthetic": "data", "news-score": "news-score"}


def stage_all(cfg: dict, a) -> None:
    """Every stage in order, skipping finished ones (each stage is its own resume unit, so `all` is simply re-runnable):
    data -> news (download) -> features -> audit -> signals -> news-score -> encoder -> tune -> policy scratch -> policy finetune
    (from the scratch checkpoint) -> policy pretrained (loads a copy of the scratch checkpoint as if downloaded) -> evaluate
    [-> ladder if --ladder IDS] [-> fee-sweep if --fees LIST]."""
    only = {_CHAIN_ALIASES.get(x, x) for x in a.only} if a.only else None
    skip = {_CHAIN_ALIASES.get(x, x) for x in a.skip}
    use = lambda s: (only is None or s in only) and s not in skip  # noqa: E731
    t_all = time.time()
    nc = cfg["news"]

    def banner(s: str) -> None:
        log(f"\n===== {s} " + "=" * max(3, 90 - len(s)))

    if use("data"):
        banner("data")
        if cfg["data"]["synthetic"]:
            stage_synthetic(cfg, stage_ns("synthetic"))
        elif replay_complete(cfg) and not FRESH:
            log("replay days already present: skipping download/convert")
        else:
            stage_data(cfg, stage_ns("data"))
    if use("news") and nc["enabled"] and not cfg["data"]["synthetic"]:
        banner("news-download")
        if storage_path(nc["path"]).exists() and not FRESH:
            log(f"{storage_path(nc['path'])} present: skipping news download")
        else:
            stage_news_download(cfg, stage_ns("news-download"))
    if use("features"):
        banner("features"); stage_features(cfg)
    if use("audit"):
        banner("audit")
        if not stage_audit(cfg) and not a.ignore_audit:
            raise SystemExit("audit FAILED (fix the data, or pass --ignore-audit to continue anyway)")
    if use("signals"):
        banner("signals"); stage_signals(cfg)
    if use("news-score") and nc["enabled"]:
        banner("news-score"); stage_news_score(cfg, stage_ns("news-score"))
    if use("encoder"):
        banner("encoder"); stage_encoder(cfg, None)
    if use("tune"):
        banner("tune (LTIIC expert = behaviour-cloning teacher)"); stage_tune(cfg)
    if use("policy"):
        banner("policy: scratch"); stage_policy(cfg, None, mode="scratch", out_name="policy_scratch", ckpt_every=a.ckpt_every, save_buffer=not a.no_save_buffer)
        banner("policy: finetune (from the scratch checkpoint)")
        stage_policy(cfg, None, mode="finetune", out_name="policy_finetune", init_from=str(run_dir(cfg, "policy_scratch") / "policy.pt"),
                     steps=max(500, cfg["policy"]["steps"] // 2), lr_scale=0.3, ckpt_every=a.ckpt_every, save_buffer=not a.no_save_buffer)
        banner("policy: pretrained (load + validate + re-save)")
        demo = run_dir(cfg, "pretrained_demo")
        shutil.copy2(run_dir(cfg, "policy_scratch") / "policy.pt", demo / "policy.pt")      # stands in for a downloaded checkpoint
        stage_policy(cfg, None, mode="pretrained", out_name="policy_pretrained", init_from=str(demo))
    if use("evaluate"):
        banner("evaluate (E0 rules + policies, TEST)")
        evaluate_all(cfg, ["scratch=policy_scratch", "finetune=policy_finetune", "pretrained=policy_pretrained"], "test")
    if use("ladder") and a.ladder:
        banner(f"ladder {a.ladder}"); stage_ladder(cfg, a)
    if use("fee-sweep") and a.fees:
        banner(f"fee-sweep {a.fees}")
        stage_fee_sweep(cfg, stage_ns("fee-sweep", fees=a.fees))
    log(f"\nall: finished in {time.time() - t_all:.0f}s (models in {run_dir(cfg, create=False)}; export to the app is a separate step)")


def stage_smoke(cfg: dict, a) -> None:
    """Synthetic end to end (fast_smoke preset): synthetic days + lexicon news stub -> features -> audit -> signals -> encoder -> tune -> 3 policies
    -> evaluate -> a 2-experiment ladder (E1 TD3, E4 SAC) -> fee sweep 0/2 bp. About 2-3 min on a laptop CPU. The numbers mean NOTHING."""
    a.ladder = a.ladder or "E1,E4"
    a.fees = a.fees or "0,2"
    a.ladder_seeds, a.ladder_multiseed = "0", ""
    stage_all(cfg, a)


_SUBPARSERS: dict = {}


def stage_ns(name: str, **kw):
    """A Namespace with the defaults of a stage's flags (used by `all` to call stages programmatically)."""
    if not _SUBPARSERS:
        make_parser()
    ns = _SUBPARSERS[name].parse_args([])
    for k, v in kw.items():
        setattr(ns, k, v)
    return ns


def make_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="quoteo_train.py", description=__doc__.split("\n\n")[0] + "\nSee the top of this file for Colab instructions, stage timings and the data-size guide.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"quoteo_train {__version__}")
    sub = ap.add_subparsers(dest="stage", metavar="STAGE", required=True,
                            help="one of: " + ", ".join(STAGES))
    cm = argparse.ArgumentParser(add_help=False)
    g = cm.add_argument_group("config / locations (all stages)")
    g.add_argument("--preset", default=DEFAULT_PRESET, choices=sorted(PRESETS), help="named config (default bybit_3day)")
    g.add_argument("--config", nargs="*", default=[], help="YAML/JSON file(s) deep-merged over the preset")
    g.add_argument("--set", dest="set", action="append", default=[], metavar="a.b=value", help="dotted override, e.g. --set policy.steps=5000 --set splits.train_days=8")
    g.add_argument("--storage", default=None, help="data + run outputs (env QUOTEO_STORAGE; old name AI_MODELS_STORAGE). Default ai_models/storage")
    g.add_argument("--ckpt-dir", default=None, help="checkpoints (env QUOTEO_CKPT_DIR). Default <storage>/ckpt. Colab: /content/drive/MyDrive/quoteo/ckpt")
    g.add_argument("--run-dir", default=None, help="override the run directory (default <storage>/runs/<run_name>)")
    g.add_argument("--fresh", action="store_true", help="ignore + delete the checkpoints/units/done-markers of the stage(s) being run")
    g.add_argument("--symbol", default=None, help="override data.symbol")
    g.add_argument("--start", default=None, help="override data.start (YYYY-MM-DD)")
    g.add_argument("--end", default=None, help="override data.end (YYYY-MM-DD); with --set splits.* this sets how much data you use")

    def add(name: str, help_: str):
        p = sub.add_parser(name, parents=[cm], help=help_, description=help_, formatter_class=argparse.RawDescriptionHelpFormatter)
        _SUBPARSERS[name] = p
        return p

    p = add("news-download", "download + prepare + verify the market-wide news (HF, needs HF_TOKEN) or --source synthetic")
    p.add_argument("--source", choices=["hf", "synthetic"], default="hf")
    p.add_argument("--subset", default=NEWS_SUBSET)
    p.add_argument("--keep-day-level", action="store_true")
    p.add_argument("--min-per-day", type=int, default=MIN_NEWS_PER_DAY)
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--per-day", type=int, default=60, help="synthetic only")
    p.add_argument("--news-seed", type=int, default=0, help="synthetic only")
    p.add_argument("--out", default=None)

    p = add("data", "download (resumable) + convert Bybit ob500 book + trades to the 500 ms replay store")
    p.add_argument("--raw", default=None, help="raw download dir (default <storage>/raw/bybit)")
    p.add_argument("--out", default=None, help="replay store (default <storage>/<data.replay_dir>)")
    p.add_argument("--backend-out", default=None, help="also write the backend store pair (BTC_<date>.parquet + _trades), e.g. artifacts/replay")
    p.add_argument("--kinds", default="book,trades")
    p.add_argument("--jobs", type=int, default=max(1, min(2, os.cpu_count() or 1)), help="days converted in parallel (default min(cpus, 2); ~50 MB RAM/day)")
    p.add_argument("--delete-raw", action="store_true", help="delete the raw zips/csv after a successful conversion (saves disk)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--check", action="store_true", help="HEAD only: availability + sizes, download nothing")
    p.add_argument("--no-download", action="store_true")
    p.add_argument("--no-convert", action="store_true")
    p.add_argument("--force-real", action="store_true")

    p = add("synthetic", "generate SYNTHETIC replay days (+ synthetic headlines) for smoke runs")
    p.add_argument("--out", default=None)
    p.add_argument("--hours", type=float, default=None, help="hours of each day to generate (default config data.synthetic_gen.hours_per_day)")
    p.add_argument("--synth-seed", type=int, default=None)
    p.add_argument("--no-news", action="store_true")

    add("audit", "data audit + leakage checks -> <run>/data_audit.json (exit 1 on errors)")
    add("features", "build features + labels + train-only scaler (per-split resume)")
    add("signals", "4 LightGBM horizons + OOF signals + calibration (per horizon/fold resume)")
    p = add("news-score", "FinBERT (frozen) headline scoring + leak-free per-step news features")
    p.add_argument("--news", default=None)
    p.add_argument("--backend", default=None, help="finbert | lexicon (default config news.backend)")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--time-shift-days", type=float, default=0.0)
    p.add_argument("--chunk", type=int, default=20000, help="headlines per cache flush (resume granularity)")

    p = add("encoder", "market encoder training (per-epoch resume) + embeddings")
    p.add_argument("--out-name", default="encoder")
    p.add_argument("--init-from", default=None, help="encoder.pt to continue training (fine-tune)")
    p.add_argument("--lr-scale", type=float, default=1.0)
    p.add_argument("--no-embeddings", action="store_true")

    p = add("policy", "SAC+BC / TD3+BC policy (modes scratch | finetune | pretrained; resumable)")
    p.add_argument("--mode", choices=["scratch", "finetune", "pretrained"], default="scratch")
    p.add_argument("--algo", choices=["sac", "td3"], default=None)
    p.add_argument("--init-from", default=None, help="finetune/pretrained: policy.pt or its directory (finetune default: <run>/policy_scratch/policy.pt)")
    p.add_argument("--out-name", default=None, help="default policy_<mode>")
    p.add_argument("--enc-name", default="encoder")
    p.add_argument("--steps", type=int, default=None, help="env-steps (finetune default: policy.steps // 2, min 500)")
    p.add_argument("--lr-scale", type=float, default=None, help="finetune default 0.3, else 1.0")
    p.add_argument("--freeze-fusion", action="store_true")
    p.add_argument("--bc-lambda0", type=float, default=None)
    p.add_argument("--fill-mode", default=None)
    p.add_argument("--ckpt-every", type=int, default=None, help="resume checkpoint cadence in env-steps (default policy.ckpt_every = 5000)")
    p.add_argument("--no-save-buffer", action="store_true", help="smaller checkpoints: do not store the replay buffer (refilled with expert rollouts on resume)")

    add("tune", "tune the LTIIC/LIIC rule experts on VAL -> eval/expert_params.json (BC teacher)")
    p = add("evaluate", "E0 rule experts + policies on TEST/VAL under both fill modes -> eval/results.json + report.md")
    p.add_argument("--policies", nargs="*", default=[], help="label=policy_dir[:encoder_dir] (default scratch/finetune/pretrained)")
    p.add_argument("--skip-tune", action="store_true")
    p.add_argument("--tune-only", action="store_true")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--out-tag", default="", help="write to eval_<tag>/ instead of eval/")

    p = add("ladder", "experiment ladder E0..E5/E2p (per experiment x seed resume)")
    p.add_argument("--ladder", default="E1,E2,E2p,E3,E4,E5", help="comma list of ids: " + ",".join(LADDER))
    p.add_argument("--ladder-seeds", default="0", help="seeds, e.g. 0,1,2 (first = the base seed of every entry)")
    p.add_argument("--ladder-multiseed", default="", help="ids that run every seed, e.g. E1,E4,E5 (others: first seed only)")

    p = add("fee-sweep", "re-evaluate the trained policies at several maker fees (per-fee resume)")
    p.add_argument("--fees", default="0,1,2", help="bp list, e.g. 0,1,2")
    p.add_argument("--policies", nargs="*", default=[])

    add("signal-report", "out-of-sample honesty report of the LightGBM signals -> eval/signal_report.json")
    p = add("gate", "dealer-mode go/no-go gate -> eval/dealer_gate.json")
    p.add_argument("--policy", default="policy_finetune")
    p.add_argument("--encoder", default="encoder")
    p.add_argument("--model-dir", default=None, help="an EXPORTED model dir (for the serving fallback-rate check; needs the ai_models package)")

    p = add("all", "every stage in order, skipping finished ones")
    p.add_argument("--only", nargs="*", default=None, help="stage names: data news features audit signals news-score encoder tune policy evaluate ladder fee-sweep")
    p.add_argument("--skip", nargs="*", default=[])
    p.add_argument("--ladder", default="", help="also run the ladder for these ids, e.g. E1,E2,E2p,E3,E4,E5")
    p.add_argument("--ladder-seeds", default="0")
    p.add_argument("--ladder-multiseed", default="")
    p.add_argument("--fees", default="", help="also run the fee sweep, e.g. 0,1,2")
    p.add_argument("--ckpt-every", type=int, default=None)
    p.add_argument("--no-save-buffer", action="store_true")
    p.add_argument("--ignore-audit", action="store_true")

    p = add("smoke", "synthetic end-to-end smoke run (fast_smoke preset, ~2-3 min on a laptop CPU)")
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--skip", nargs="*", default=[])
    p.add_argument("--ladder", default="")
    p.add_argument("--ladder-seeds", default="0")
    p.add_argument("--ladder-multiseed", default="")
    p.add_argument("--fees", default="")
    p.add_argument("--ckpt-every", type=int, default=None)
    p.add_argument("--no-save-buffer", action="store_true")
    p.add_argument("--ignore-audit", action="store_true")

    add("status", "print finished stages and the checkpoint epoch/step of each stage")
    return ap


def config_from_cli(a) -> dict:
    global FRESH
    set_locations(a.storage, a.ckpt_dir)
    FRESH = bool(a.fresh)
    preset = "fast_smoke" if a.stage == "smoke" else a.preset
    cfg = build_config(preset, a.config, a.set)
    if a.symbol:
        cfg["data"]["symbol"] = a.symbol
    if a.start:
        cfg["data"]["start"] = a.start
    if a.end:
        cfg["data"]["end"] = a.end
    if a.run_dir:
        cfg["_run_dir"] = str(Path(a.run_dir).resolve())
    return cfg


def main(argv: list[str] | None = None) -> int:
    ap = make_parser()
    a = ap.parse_args(argv)
    cfg = config_from_cli(a)
    s = a.stage
    log(f"quoteo_train {__version__} | stage={s} preset={cfg['run_name']} | storage={STORAGE} | ckpt={ckpt_root()}" + (" | --fresh" if FRESH else ""))
    if s == "status":
        stage_status(cfg, a)
    elif s == "news-download":
        stage_news_download(cfg, a)
    elif s == "data":
        stage_data(cfg, a)
    elif s == "synthetic":
        stage_synthetic(cfg, a)
    elif s == "audit":
        return 0 if stage_audit(cfg, a) else 1
    elif s == "features":
        stage_features(cfg, a)
    elif s == "signals":
        stage_signals(cfg, a)
    elif s == "news-score":
        stage_news_score(cfg, a)
    elif s == "encoder":
        stage_encoder(cfg, a, out_name=a.out_name, init_from=a.init_from, lr_scale=a.lr_scale, no_embeddings=a.no_embeddings)
    elif s == "tune":
        stage_tune(cfg, a)
    elif s == "policy":
        mode = a.mode
        steps = a.steps or (max(500, cfg["policy"]["steps"] // 2) if mode == "finetune" else None)
        lr = a.lr_scale if a.lr_scale is not None else (0.3 if mode == "finetune" else 1.0)
        stage_policy(cfg, a, mode=mode, init_from=a.init_from, out_name=a.out_name, enc_name=a.enc_name, steps=steps, algo=a.algo, lr_scale=lr,
                     freeze_fusion=a.freeze_fusion, bc_lambda0=a.bc_lambda0, fill_mode=a.fill_mode, ckpt_every=a.ckpt_every,
                     save_buffer=not a.no_save_buffer)
    elif s == "evaluate":
        stage_evaluate(cfg, a)
    elif s == "ladder":
        stage_ladder(cfg, a)
    elif s == "fee-sweep":
        stage_fee_sweep(cfg, a)
    elif s == "signal-report":
        stage_signal_report(cfg, a)
    elif s == "gate":
        stage_gate(cfg, a)
    elif s == "all":
        stage_all(cfg, a)
    elif s == "smoke":
        stage_smoke(cfg, a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
