# ai_models - training (one file) and the model-to-app connection

See [the operating guide](../docs/MARKET_DATA.md) for live data, replay, model compatibility and verification.

There is exactly **one training file: `ai_models/quoteo_train.py`**. It holds all data download/conversion, features, LightGBM signals, FinBERT news scoring, the market encoder, SAC+BC / TD3+BC policies, the experiment ladder, the fee sweep and the evaluation code. Its header comment lists every stage, flag and time estimate.

Folder layout: `quoteo_train.py`, `serving/`, `export/`, `colab/` (notebook), `requirements.txt`, `README.md`, `DATASETS.md`. `serving/` and `export/` are the ONLY other code; they connect a trained model to the app:
* `ai_models/export/` - `export_to_app` writes `artifacts/models/<name>/` so the Model Centre lists it.
* `ai_models/serving/` - `load_quoter(model_dir)` is what the backend imports (falls back to the rule quoter on error or timeout).

> **Honesty box.** No pretrained weights ship here. 90% accuracy is **not** a realistic target: labels are 3-class price direction on noisy crypto. Measured on real Bybit BTCUSDT (22 days, test split), signal balanced accuracy is about **0.41 at 1 min, 0.35 at 2 min, 0.35 at 5 min** (chance 0.33; 10 s ~0.59 is inflated by the 0 bp "flat" class). The encoder gave **no gain over a linear probe**. The learned policy **did not beat the tuned LTIIC rule**, and all quoters **lost money even at zero fees** (fill rate 0.6-1%). Results come from one calm 2023 window. Simulation only, virtual money. Fee levels (VIP0 2 bp maker / 5.5 bp taker) are UNVERIFIED.

## 1. Train on Google Colab (recommended)
Open `ai_models/colab/Quoteo_Train_Colab.ipynb` in Colab. Each stage is one cell that calls `quoteo_train.py` with `--storage /content/storage` (local, rebuilt cheaply) and `--ckpt-dir` on Drive (`DRIVE_DIR`, default `MyDrive/quoteo/ckpt`). Add Colab secrets `HF_TOKEN` (and `GITHUB_TOKEN` for a private repo); they are never printed. Set `REPO_URL` in the settings cell. Run the smoke cell first, then either the `all` cell or the stage cells.

## 2. Run from a terminal
```bash
# [terminal, repo root] install (once)
pip install -r ai_models/requirements.txt

# [terminal, repo root] plumbing check on synthetic data, a few minutes
python ai_models/quoteo_train.py smoke

# [terminal, repo root] real data, every stage in order, default preset bybit_3day
export HF_TOKEN=...        # your terminal only, for the gated news dataset
python ai_models/quoteo_train.py all --storage ~/quoteo_storage --ckpt-dir ~/quoteo_ckpt

# [terminal, repo root] single stages
python ai_models/quoteo_train.py news-download        # also: data audit features signals news-score encoder ladder fee-sweep
python ai_models/quoteo_train.py policy --algo sac --mode scratch     # or --algo td3, --mode finetune
python ai_models/quoteo_train.py status
python ai_models/quoteo_train.py --help
```
Common flags: `--preset fast_smoke|bybit_3day|bybit_sanity|synthetic_skill`, `--config file.yaml`, `--set a.b=value`, `--start/--end YYYY-MM-DD`, `--storage DIR` (env `QUOTEO_STORAGE`), `--ckpt-dir DIR` (env `QUOTEO_CKPT_DIR`), `--fresh`.

## 3. Stop and resume
Stop any time (Ctrl-C, Colab stop, disconnect) and **run the same command again**. Encoder resumes from the last finished epoch, policies from the last checkpoint step (every 5000 env-steps), signals/features/news-score/data/ladder/fee-sweep per unit. Checkpoints hold a config hash and feature-schema hash: if you changed the preset or `--set` values, resuming is refused with a message; restore the old settings or add `--fresh` to that stage. `status` shows each stage's epoch/step. Policy checkpoints include the replay buffer (roughly 100-200 MB); `--no-save-buffer` keeps them small.

## 4. Where checkpoints and outputs go
* Checkpoints: `--ckpt-dir` (Colab: on Drive), `<ckpt-dir>/<run_name>/<stage>/`.
* Data and results: `--storage` -> `<storage>/runs/<run_name>/` (features, signals, news, encoder, `policy_scratch|finetune|pretrained`, `eval/` with `report.md`). On Colab local storage is erased on disconnect; re-running the same command rebuilds it from Drive checkpoints (features ~seconds, signals ~1 min).

## 5. How much data (guide, not a promise of accuracy)
| setup | days | use |
|---|---|---|
| `bybit_sanity` | 7 (4 train / 1 val / 2 test) | signals-only smoke-level sanity pass |
| `bybit_3day` (default) | 22 = 12 train / 1 gap / 3 val / 1 gap / 5 test (~2.07M train rows at 500 ms) | the measured run above |
| more | change `--start/--end` and `--set splits.train_days=.. splits.val_days=.. splits.test_days=..` | steadier scaler/thresholds, less noisy val/test; diminishing returns, time and disk grow |

Use several regimes (calm and volatile) and keep at least 5 test days before believing any number. More data will not reach 90%. Judge models by log-loss below the class prior, balanced accuracy / macro-F1 vs prior, mark-outs, EPnL vs the tuned LTIIC rule and the fee sweep. A result that looks too good is a leakage suspect.

Rough laptop-CPU times (Colab not measured): features ~5 s, signals ~1 min, encoder ~30 min, each SAC policy (150k steps) ~4 min, data ~15 s/day convert plus ~100 MB download/day, smoke 2-3 min.

## 6. Models
FinBERT (ProsusAI/finbert, CC BY-NC-SA 4.0) is the only pretrained model, used frozen. LightGBM x4 horizons, market encoder, SAC+BC and TD3+BC policies are trained from scratch. `policy --mode finetune` continues a trained policy; `--mode pretrained` loads, evaluates and re-saves one. Datasets: see `DATASETS.md`.

## 7. Connect a trained model to the app
```bash
# [terminal, repo root] export to artifacts/models/<name>/ (Colab cell 17 does this and zips it to Drive)
python -m ai_models.export.export_to_app --preset bybit_3day --storage ~/quoteo_storage --policy policy_scratch --name quoteo-btc-v1 --kind research

# [terminal, repo root] check the exported folder loads and predicts
python -m ai_models.serving.selfcheck --model-dir artifacts/models/quoteo-btc-v1 --synthetic-state   # or --preset/--storage to replay real test rows
```
The backend does `from ai_models.serving import load_quoter` and calls `predict(state)`; on import/load failure, an exception, or more than `model_timeout_ms` it falls back to the rule quoter. Activate the model in the admin Model Centre (`GET /api/admin/models`, `POST /api/admin/models/{id}/activate`). Smoke models are tagged `smoke` + `synthetic`. Serving requires the complete ordered window and timestamps. Re-export legacy checkpoints before activation. Passing the dealer gate is necessary, not sufficient; if it fails, ship the rule quoter and keep the model as a research result.

## 8. Known gaps (honest)
* Real-data result: no tradable edge (see the honesty box). On synthetic data the learned policy halves drawdown but does not beat the tuned LTIIC on mean P&L.
* Fills: `snapshot_approx` is optimistic (ignores queue position); `conservative` and `queue_aware` are alternative approximations.
* Labels use fixed train thresholds, so a volatility regime change shifts class balance. Avellaneda-Stoikov, Optuna sweeps and the 5-seed protocol are not automated. TD3+BC is untuned.
* Export takes its config from the presets embedded in `quoteo_train.py` (`--preset`, `--config`, `--set`, same as training); there are no YAML config files.
