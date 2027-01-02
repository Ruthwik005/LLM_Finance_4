# ai_models - everything needed to build the Quoteo models and plug them into the app

One folder: dataset download + conversion, feature/label building, LightGBM signals, market encoder (TCN / TCN + feature-axis multi-head attention / Transformer),
FinBERT news scoring, fusion network, SAC+BC and TD3+BC policies, rule experts (FOIC/LIIC/LTIIC), a vectorised market-making environment, the E0-E5 evaluation ladder,
the dealer-mode go/no-go gate, an exporter that makes the app's **Model Centre** list the model, and the serving package the backend imports.

> **Honesty box.** Shipped models were trained on **synthetic** data only (`smoke` = plumbing check, `synthetic_skill` = "does a correct pipeline learn?").
> No pretrained weights ship here. A first real-data run exists but showed no tradable edge (section 2); a LightGBM-only signal sanity pass is in section 9.
> Every metric a model card shows was measured by the scripts here; nothing is hard-coded. Simulation only, virtual money. Synthetic results are never evidence about real markets.

```
 Bybit ob500 + trades ──download_bybit──► raw zips ──convert_bybit──► replay store (500 ms parquet) ◄── synthetic.py (smoke only)
                                                                          │
                                  audit.py (leakage + schema checks) ◄────┤
                                                                          ▼
                features/build_features: 45 Bybit 5-level book + trades features (causal), labels @ 20/120/240/600 steps with gap purge, TRAIN-only scaler
                          │                                │                                   │
                          ▼                                ▼                                   ▼
        train_signals (LightGBM x4, OOF + calibration)  train_encoder (TCN | TCN+MHA | Transformer)   score_news (FinBERT once, +60 s delay)
                          │  12 probs                      │ 64-d embedding                      │ 5-d news (market-wide)
                          └──────────────┬─────────────────┴──────────────┬──────────────────────┘
                                         ▼  89-d observation (+ private state)
                       train_policy  --mode scratch | finetune | pretrained     (SAC+BC or TD3+BC, LTIIC expert, vectorised env)
                                         ▼
                  evaluate/run_ladder (E0 rules, tuned on VAL; both fill modes)  ──►  evaluate/dealer_gate (go / no-go)
                                         ▼
                  export/export_to_app  ──►  artifacts/models/<name>/{model_card.json, serving_config.json, *.txt, *.pt}
                                         ▼
                  backend:  from ai_models.serving import load_quoter ;  q = load_quoter(dir) ;  q.predict(state)
```

## 1. Quickstart (about 3 minutes, synthetic data)
```bash
cd ai_models
uv venv .venv --python 3.11 && uv pip install --python .venv/bin/python -r requirements.txt   # or: make venv
# macOS only, if `import lightgbm` fails with "libomp": brew install libomp   (or run scripts/fix_macos_libomp.sh)
make smoke                       # = python -m ai_models.train.run_pipeline --config fast_smoke.yaml --name quoteo-smoke-v0   (run from the repo root)
make skill                       # optional, about 20 min: longer synthetic run that shows learning (README section 8); writes to ai_models/storage/exports
make serve-check                 # latency / bounds / determinism of artifacts/models/quoteo-smoke-v0
```
`make smoke` generates SYNTHETIC days, builds features, trains signals + encoder, trains a policy in all three modes (scratch, fine-tune from the scratch checkpoint,
pretrained load), evaluates E0 rules + the three policies, runs the dealer gate and exports `artifacts/models/quoteo-smoke-v0` (policy) and `quoteo-smoke-v0-rule`
(tuned LTIIC on LightGBM signals, no neural net). All commands run from the **repo root** as modules (`python -m ai_models.<pkg>.<script>`); the Makefile does `cd` for you.
The smoke policy (3000 steps) is barely trained, so its dealer gate reports FAIL and it stays a plumbing artefact: that is the expected, honest outcome.
Outputs go to `ai_models/storage/runs/<run_name>/` (ignored by git); each stage is also runnable alone, e.g. `python -m ai_models.train.train_signals --config fast_smoke.yaml`.

## 2. Real data: Bybit 3-day plan (exact commands, in order)
Data is **Bybit only**: linear USDT perpetuals, order book from the `ob500` files (500 levels; the first 5 become features plus depth bands) and the public trades files. Features: F = 45 (`ai_models/common.py: FEATURE_NAMES`). News (market-wide stock headlines scored by FinBERT) is REQUIRED. Window: BTCUSDT 2023-06-01..2023-06-22 = 12 train / 1 gap / 3 val / 1 gap / 5 test days (`configs/bybit_3day.yaml` merged over `configs/btc_bybit_default.yaml`).
Every command runs in a **terminal on your own machine, from the repo root** `superdev-41/` (the folder containing `ai_models/`), unless it says otherwise. `make -C ai_models <target>` works from anywhere and uses `ai_models/.venv` when it exists.
```bash
# 1. environment (once)                                                   [terminal, repo root]
make -C ai_models venv                   # creates ai_models/.venv (python 3.11) and installs requirements.txt
# macOS only, if `import lightgbm` fails with "libomp": brew install libomp   (or ai_models/scripts/fix_macos_libomp.sh)

# 2. news (REQUIRED, about 31 MB)                                         [terminal, repo root]
ai_models/.venv/bin/huggingface-cli login      # paste YOUR read token in your terminal, never in a chat; accept the dataset terms on its HF page first
make -C ai_models news START=2023-06-01 END=2023-06-22    # download + prepare + verify (verify exits non-zero if any day has < 20 headlines)

# 3. one real day first: checks network, integrity and the converter (about 100 MB zip + trades)   [terminal, repo root]
make -C ai_models data-one

# 4. the whole window (22 days, book ~100 MB zip/day, raw zips deleted after conversion)   [terminal, repo root]
make -C ai_models data START=2023-06-01 END=2023-06-22

# 5. audit the converted replay and the 45-feature schema (exits non-zero on failure)   [terminal, repo root]
make -C ai_models data-check

# 6. train everything from scratch: features, LightGBM, news scoring, encoder, SAC policy, evaluation, dealer gate, export   [terminal, repo root; hours on CPU]
make -C ai_models train-all NAME=quoteo-btc-v1

# 7. experiment ladder E0..E5 + E2p placebo (E1, E4, E5 run seeds 0,1,2)      [terminal, repo root; hours on CPU]
make -C ai_models ladder

# 8. check the exported model, then activate it in the app
make -C ai_models serve-check MODEL=quoteo-btc-v1                         # [terminal, repo root]
```
Step 6 already exports `artifacts/models/quoteo-btc-v1` and `quoteo-btc-v1-rule`. To export another trained policy explicitly (for example a ladder entry): `ai_models/.venv/bin/python -m ai_models.export.export_to_app --config btc_bybit_default.yaml bybit_3day.yaml --policy policy_E5 --encoder enc_E5 --name quoteo-btc-e5 --kind research`.
**Activate in the app:** start the backend and web UI (root `README.md`), log in as admin, open **Model Centre**, select the model and press Activate (or `POST /api/admin/models/{id}/activate`). The backend falls back to the rule quoter on timeout or bad output. To replay the same real day(s) in the app, `make data` already wrote the backend store to `artifacts/replay/`; run `python -m dealer.cli import-bybit --symbol BTCUSDT --date 2023-06-01` from `apps/backend` to register it.
Use `make -C ai_models train-all CFGX=` to run the full default config (35 train / 10 val / 13 test days) instead of the 3-day budget; download a longer window first with `make -C ai_models data START=2023-06-01 END=2023-07-30`.

### What is trained from scratch and what is pretrained
| component | how |
|---|---|
| FinBERT (`ProsusAI/finbert`, news scoring) | **the only pretrained part**: downloaded from Hugging Face on first use (about 440 MB), used frozen, never fine-tuned. Licence CC BY-NC-SA 4.0 |
| LightGBM signals (4 horizons), market encoder (TCN / TCN+MHA / Transformer), fusion network, SAC+BC and TD3+BC policies | **from scratch** on your converted Bybit days (`--mode scratch`, the default of `train-all`) |
| `--mode finetune` / `--mode pretrained` | only to continue training a policy you already have on new days (section 3); not needed for the first run |

### Storage and time
About 100 MB per day for the book zip, about 660 MB per day unzipped (transient, inside the converter), trades are small. 22 days of zips is about 2.6 GB and is **deletable**: `make data` passes `--delete-raw`, so only the converted replay store (`ai_models/storage/replay/BTCUSDT/`, plus `artifacts/replay/`) stays. Conversion is about 14-15 s per day in pure Python (about 50 MB RAM). Training runtimes are in the table below.

### Expected-to-be-checked results (read before trusting any number)
The first real run on the 22-day window found, and you should expect to re-check rather than assume otherwise:
* learned policies did **not** beat the tuned LTIIC rule, and every quoter lost money even at **zero fees** (`fee_bp: 0`), so fees are not the cause (fill rates only about 0.6-1%, mostly adverse fills); adding a 1-2 bp fee can only make this worse;
* the market encoder showed no gain over a linear probe on the same features (0.467 vs 0.463);
* the 10 s signal score is inflated by the 0 bp "flat" class (tick-quantised returns), so it is not a tradable edge by itself;
* the dealer gate passes on a **synthetic** user-flow simulator only; passing it is necessary, not sufficient, and says nothing about real markets;
* one calm window only (June 2023): results carry a regime-dependence warning. None of this is guaranteed to repeat; these are outcomes to check on your own run.
**Fee sweep.** Bybit linear perp VIP0 fees (maker 2 bp, taker 5.5 bp) are **UNVERIFIED**: check the current schedule. The default config uses `env.fee_bp: 0` (a maker-rebate-style assumption), so always also run the ladder at 1 and 2 bp and compare: if P&L is positive only at 0 bp, the strategy earns less than its cost; if it is negative at 2 bp, a VIP0 account would lose money. Run it from the repo root after `make train-all`: `make -C ai_models fee-sweep` (default fees 0, 1, 2 bp; pass `FEES="0 0.5 1 2"` to change). It re-evaluates the trained policies on the test split at each fee and writes `eval_fee0/`, `eval_fee1/`, `eval_fee2/` next to `eval/`.
**Data terms.** The free Bybit archives (`quote-saver.bycsi.com`, `public.bybit.com`) carry no licence text the authors found: treat the data as private research use, do not redistribute it or models that embed it, and read Bybit's terms yourself.

### Expected runtimes (measured on a 10-core Apple laptop, CPU only)
| stage | measured |
|---|---|
| `make smoke` (12 synthetic days x 3 h, 3000-step policies) | about 2.3 min end to end (139 s measured) |
| `synthetic_skill` data+features+audit 20 s, signals 34 s, encoder (5 epochs, 60k windows) 150 s, tune rules 6 s | about 6 min |
| `synthetic_skill` SAC+BC policy, 300k steps (utd 0.25, batch 256, 16 envs) | 509 s = **590 env-steps/s including learning** (about 150 gradient updates/s) |
| vectorised env alone (random actions, embeddings precomputed, no learner) | **126k env-steps/s at 8 envs, 960k/s at 64 envs** (the env is never the bottleneck; the CPU gradient update is) |
| replay-buffer sample (batch 128) | 0.03 ms |
| real converter, BNBUSDT one day (1.4 M book rows) | 1.1 s; 9 days build_features 28 s, audit 2 s, LightGBM 4 heads 21 s |
Learner cost is set by `policy.utd` (updates per transition): `utd: 1.0` gives about 190 steps/s, `0.25` about 590 steps/s. A GPU makes the update cheap but the env stays on CPU.
**Estimates for the real 60-day BTC run (NOT measured):** features a few minutes; LightGBM 4 horizons x (1 final + 5 OOF) fits on about 2.5 M strided rows 20-60 min on 8 cores;
encoder 15 epochs x 400k windows plus embeddings for 10 M rows 1-3 h on CPU (minutes on a T4); policy 300k steps about 10-20 min per run at utd 0.25 (the ladder is 8 runs).
Serving latency measured: p95 0.5 ms for the smoke model; default-size nets (random weights, LightGBM 4x500 trees depth 6, encoder L=64) 0.2-0.5 ms each, well under the 20 ms target.

**Free GPUs (Colab / Kaggle):** `git clone` the repo, `pip install -r ai_models/requirements.txt` (keep the preinstalled CUDA torch), upload or download the replay parquet to
`ai_models/storage/replay/<SYM>/`, then run the same commands; `device: auto` picks CUDA and mixed precision is used automatically for the encoder on GPU only. Download the
trained folder (`artifacts/models/<name>/`) back. Kaggle: enable Internet to download from Bybit; the 20 GB output limit is plenty.

## 3. The three modes
| mode | when | command |
|---|---|---|
| **1. Use a pretrained model as-is** | you have an exported folder | copy it to `artifacts/models/<name>/`, run `python -m ai_models.serving.selfcheck --model-dir artifacts/models/<name> --synthetic-state`, activate it in the Model Centre. To evaluate it on your data first: `train_policy --mode pretrained --init-from <dir> --out-name policy_pretrained` then `run_ladder --policies pre=policy_pretrained` |
| **2. Fine-tune / continue training** | adapt a policy to new days or more steps | `python -m ai_models.train.train_policy --config <cfg> --mode finetune --init-from <dir or policy.pt> --steps 50000 --lr-scale 0.3 [--freeze-fusion] --out-name policy_ft`. Encoder: `train_encoder --init-from <encoder.pt> --lr-scale 0.3`. LightGBM is retrained (cheap): `train_signals` |
| **3. Build from scratch** | everything new | `make smoke` for the recipe at small size, or `python -m ai_models.train.run_pipeline --config btc_bybit_default.yaml --name <name>`. Individual stages: `build_features`, `train_signals`, `train_encoder`, `score_news`, `train_policy --mode scratch` |

Details that matter:
* `--init-from` checks the architecture (algo, embed_dim, hidden, use_signals, use_news) and prints which field differs. Resume an interrupted run with `--resume` (networks + optimisers + step restored; the replay buffer is refilled, so expect a short re-warm-up).
* `--freeze-encoder` (default) is always true for the policy: embeddings are precomputed from the frozen encoder, so the replay buffer holds 89-d vectors only. Fine-tune the encoder with `train_encoder --init-from`.
* Rewards are divided by an automatic scale (`policy.reward_scale: auto` = 1/std of the expert warm-up rewards) inside the buffers only; the value is stored in the checkpoint so `finetune` keeps it. `policy.init_alpha` (0.1) sets the SAC entropy coefficient start (alpha = 1 swamped bp-scale rewards in the first smoke run). `policy.bc.floor_frac` keeps a fraction of the BC weight after the decay (default 0 = the plan's fade-out; measured: 0.1 is fine, 0.5 held the policy at expert level but not above).
* Algorithms: `--algo sac` (SAC + fading behaviour cloning, custom trainer) or `--algo td3` (TD3 + BC = "IMM-lite"). BC weight: `lambda0` 2.5 normalised by mean |Q|, decays linearly to 0 at 30% of the steps, plus 10% of every batch from expert (LTIIC) rollouts.
* Ladder: `make ladder` trains E1, E1a, E1b, E2, E3, E3b, E4, E5 (`configs/ladder.yaml`) and writes one comparison table under both fill modes. Per-model overrides are in `configs/*.yaml` (`--config encoder_tcn.yaml policy_td3_bc.yaml` merges them over `btc_bybit_default.yaml`; `--set policy.steps=5000` overrides single keys).
* Seeds: `seed` in the config seeds numpy/torch/LightGBM (`deterministic: true`); signals and encoder are trained once and shared by all RL seeds.

## 4. How it connects to the app (step by step)
1. **Install** `ai_models/requirements.txt` into the backend's Python environment (torch + lightgbm are only needed if you want the model quoter; without them the backend uses the rule quoter) and put the repo root on `PYTHONPATH` so `import ai_models` works.
2. **Produce a model folder**: `make smoke` (smoke) or your real run. Export is `python -m ai_models.export.export_to_app --config <cfg> --policy <dir> --name <name> --kind research` -> `artifacts/models/<name>/model_card.json` + weights. The card has `{name, kind, version, created, data, metrics, feature_names, files}` plus `tags`, `disclaimer`, `data.synthetic`, `data.news_matched`.
3. **Model Centre**: `GET /api/admin/models` scans `artifacts/models/*/model_card.json`; activate with `POST /api/admin/models/{id}/activate` (or the UI). Smoke models are tagged `smoke` + `synthetic`.
4. **Serving contract** (`docs/API_CONTRACT.md`): the backend does `from ai_models.serving import load_quoter; q = load_quoter(model_dir); out = q.predict(state)`; on import/load failure, an exception, or more than `model_timeout_ms` (150) it falls back to the rule quoter.
   ```python
   out = q.predict({"mid": 27412.5, "spread_bp": 0.04, "imbalance": 0.12, "micro_minus_mid_bp": 0.01, "ret_10s_bp": 0.8, "ret_1m_bp": -1.5,
                    "ret_5m_bp": 3.0, "vol_1m_bp": 2.1, "flow_imbalance_10s": 0.2, "inventory_norm": 0.15, "cash_norm": 0.9, "has_news": 0, "news_score": 0.0})
   # {"center_bp","half_spread_bp","bid_split","ask_split","signals":{"10s":{"up","flat","down"},"1m","2m","5m"},"bid_enabled","ask_enabled"[,"warnings"]}
   ```
   `center_bp` in [-2, 2] bp, `half_spread_bp` in [0.25, 5] bp, splits in [0,1] = share of the per-side size on level 1 (rest on level 2, which is max(1 tick, 0.5 bp) further out).
   `bid_enabled/ask_enabled` = the inventory risk layer (stop buying when long beyond 40% of the cap, and vice versa): the backend should respect them and keep its own clamps.
5. **State mapping.** Scalars map to features `spread_bp, imbalance, micro_minus_mid_bp, ret_20_bp (=ret_10s), ret_120_bp (=ret_1m), ret_600_bp (=ret_5m), rvol_120_bp (=vol_1m), flow_imb_20 (=flow_imbalance_10s)`.
   The other features are filled with the training mean unless the backend sends `window` (last >= 64 rows) with `feature_names`; any names in `ai_models.common.FEATURE_NAMES` are used, the rest are mean-filled. For exact parity compute them with
   `ai_models.features.builder.compute_features(df_of_last_1300_replay_rows, warmup)` and send the last 120 rows. Without `window` the quoter keeps its own rolling history (call `q.reset()` when the replay restarts).
   `cash_norm` is ignored (trained with ample cash); `has_news/news_score` only matter for models with `use_news=true`. The last two private slots of the 89-d observation hold the PREVIOUS centre/spread actions (the churn penalty depends on the last quote); `ModelQuoter` keeps them itself. Episode P&L / time-left are not inputs (episodes end by truncation, so a time-left input would make the value function non-stationary).
   Train/serve parity was verified by feeding `window` rows to the exported quoter and comparing with the env's deterministic action at the same row: centre/half-spread agree to 1e-4 bp (fp16 embedding storage) and the signal probabilities agree exactly. Without `window` only 8 of 45 features are real, so quotes are only plausible, not equivalent.
6. **Gate before going live**: `python -m ai_models.evaluate.dealer_gate --config <cfg> --policy <dir> --model-dir artifacts/models/<name>` writes `eval/dealer_gate.json` (P&L >= tuned LTIIC, drawdown <= 1.25x, fallback < 1%). The GATE scenario uses an *uninformed* synthetic user flow (no future information, so it is not circular); a second scenario with informed users who peek at the future is reported for information only. Re-export so the card carries it. If it fails, ship the rule quoter and keep the model as a research result.
7. **Replay data for the app**: `python -m ai_models.data.synthetic --out artifacts/replay --hours 24` (labelled synthetic) or `convert_bybit --out artifacts/replay` (real).

## 5. Folder map
```
README.md DATASETS.md requirements.txt Makefile        configs/{btc_bybit_default,fast_smoke,signals_lgbm,encoder_*,policy_*,ladder}.yaml
common.py                         constants (FEATURE_NAMES F=45, horizons), config merge, seeding, hashing
data/        download_bybit.py convert_bybit.py synthetic.py download_news.py audit.py replay.py
features/    builder.py (causal features) labels.py splits.py build_features.py (+ train-only scaler)
models/      lightgbm_signals.py encoder.py finbert.py fusion.py sac_bc.py td3_bc.py experts.py rl_common.py policy_io.py
env/         mm_env.py (vectorised) quote_builder.py (action <-> bp quotes + risk layer, shared with serving) data.py
train/       train_signals.py train_encoder.py score_news.py train_policy.py run_pipeline.py
evaluate/    metrics.py run_ladder.py dealer_gate.py
serving/     quoter.py (ModelQuoter) selfcheck.py        export/ export_to_app.py        pretrained/README.md        scripts/fix_macos_libomp.sh
```

## 6. Correctness choices (what protects against leakage)
* Features at row t use only rows <= t (the audit recomputes on a truncated series and compares). Labels at H = 20/120/240/600 steps are invalid if `[t, t+H]` crosses a gap, a segment or the split end; classes use a TRAIN quantile of |return| (about 1/3 flat). Scaler fitted on train rows only (hash stored, re-checked by the audit).
* Date splits with 1 gap day. LightGBM: early stopping on one validation block, calibration (temperature scaling) on a different block, report on a third; **out-of-fold** train signals (K contiguous blocks, embargo >= 1 day on real configs) so the RL agent never sees in-sample confidence; a confidence-gap check is reported.
* Encoder trains on the first 60% of train rows; the policy trains on the last 40% (+ embargo). A linear probe on the same 45 features is the stop rule.
* News: market-wide (all tickers pooled), scored once and cached by `news_id`; visible only from `published + 60 s`; standardised on train only; not matched to the crypto. Ladder E2 uses it, E2p is the placebo (scores shuffled), E5 uses it. `model_card.json` has `news: {enabled, scope: market_wide|matched|none, source, backend: finbert|lexicon}` plus the old `data.news_matched`.
* Env: reward = delta mark-to-market (cash + inventory revaluation) - fees - inventory penalty - quote-churn; actions in bp of mid; 500 ms latency by default; fills only against the NEXT bucket's trades; two fill modes (snapshot_approx optimistic, conservative = strictly through the price, half the volume) are always both reported.
* Efficiency: cumulative-sum rolling features, memory-mapped `.npy` arrays, vectorised env over `n_envs` episodes (no Python loop over envs), torch threads and LightGBM `n_jobs` set from `threads`, gradient clipping, early stopping.

## 7. Troubleshooting
* `OSError ... libomp.dylib` on macOS: `brew install libomp`, or `scripts/fix_macos_libomp.sh` (points the venv's LightGBM at the libomp inside torch).
* `no valid episode starts`: episodes need `warmup_steps` (1500) after a segment start; lower `env.episode_steps` or generate longer synthetic days (`--hours`).
* `architecture mismatch` when loading a policy: use the same `--algo`, `policy.use_signals/use_news`, `encoder.embed_dim`, `policy.hidden` as the checkpoint.
* Download stalls: re-run, `.part` files resume; `<raw>/missing.log` lists 404 days (ob500 files exist 2023-01-18..2025-08-20).
* Out of memory on real data: lower `signals.train_stride` use (raise it to 8), `encoder.max_train_windows`, or process fewer days; arrays are memory-mapped but the env keeps the split's price arrays in RAM (about 8 bytes x 7 columns x rows).
* `make smoke` leaves generated files in `ai_models/storage/` (ignored by git) and `artifacts/models/quoteo-smoke-v0*`.

## 8. What to expect (honest)
Synthetic runs (`synthetic_skill.yaml`, held-out TEST days, 48 episodes of 300 s, fee 0.2 bp; synthetic data = hidden alpha + herding flow + mean-reverting noise + vol clusters, NOT a market):

| model (snapshot_approx fills / conservative fills) | EPnL (VUSD per episode) | max drawdown | daily Sharpe |
|---|---|---|---|
| E0 FOIC (quote at the touch) | -159 / -126 | 165 | -12 |
| E0 LIIC (inventory skew only, tuned on VAL) | 0 / 0 (barely trades) | 1 | n/a |
| E0 LTIIC (tuned on VAL, uses the LightGBM 1-min signal) | **+76 / +56** | 64 | 5.9 |
| learned SAC+BC (scratch, 300k steps) | +58 / +43 | **32** | **15.9** |
| fine-tuned (+100k steps, lr x0.3) | +49 / +38 | 27 | 15.5 |
Reading: the pipeline has demonstrable skill on data that contains a learnable structure: signal-informed rules (LTIIC) beat signal-free rules by a wide margin, and the learned policy beats FOIC/LIIC, with about half the drawdown and a higher P&L per unit of inventory (PnLMAP 42 vs 32) than LTIIC. It does **not** beat the tuned LTIIC on mean P&L (paired bootstrap vs LTIIC: -18 VUSD, 95% CI [-31, -6]); the earlier smoke run (3000 steps, 12 days of 3 h) learns nothing and is only a plumbing test.
Fee sensitivity of the tuned LTIIC on the same synthetic test days (bp of notional, snapshot/conservative EPnL): 0: 81/60, 0.2: 76/56, 0.5: 68/46, 1: 61/41, 2 (Bybit VIP0 maker, UNVERIFIED): 47/31. Real P&L will not look like this: real BTC top-of-book queues, adverse selection and a 1-tick spread are far harsher than the synthetic generator.
For real data expect (section 9): a small but real 10-s directional signal, almost none at 1-5 min, regime shifts that move class balance, and policies that at best match simple rules. RL needs >= 100k-300k steps to leave the behaviour-cloned start (measured: 60k steps gave no gain over the teacher); evaluation on 8 episodes is noise (episode std is about 6 bp, so use >= 32 episodes and several days).

## 9. Real-data sanity pass (LightGBM signals only)
```bash
make -C ai_models data-one        # or: make -C ai_models data START=2023-06-01 END=2023-06-07
ai_models/.venv/bin/python -m ai_models.features.build_features --config bybit_sanity.yaml && ai_models/.venv/bin/python -m ai_models.data.audit --config bybit_sanity.yaml
ai_models/.venv/bin/python -m ai_models.train.train_signals --config bybit_sanity.yaml && ai_models/.venv/bin/python -m ai_models.evaluate.signal_report --config bybit_sanity.yaml
```
(Run from the repo root. `bybit_sanity.yaml` = BTCUSDT 2023-06-01..07, 4 train / 1 val / 2 test days, no news.) **The table below is HISTORICAL**: it was measured on an earlier 9-day BNBUSDT L1 sample from a previous data source that this repo no longer uses. It is kept only to show how the 10 s signal was read; re-measure on Bybit with the commands above.
Split: train 06-01..04, gap 05, val 06, gap 07, test 08..09 (the gap day 2023-06-05 is the SEC-vs-exchanges news day: the val day sits in a much higher-volatility regime than train).
Result on the two TEST days (n about 344k rows per horizon; direction metric = AUC of p_up - p_down on rows labelled up/down, 95% CI from a 10-minute block bootstrap):

| horizon | 3-class acc / majority class (test oracle) | logloss / train prior | direction AUC |
|---|---|---|---|
| 10 s | 0.480 / 0.402 | 1.016 / 1.518 | **0.636** [0.628, 0.645] |
| 1 min | 0.488 / 0.485 | 0.879 / 1.099 | 0.539 [0.527, 0.551] |
| 2 min | 0.459 / 0.457 | 1.008 / 1.099 | 0.523 [0.507, 0.542] |
| 5 min | 0.455 / 0.455 | 1.035 / 1.099 | 0.492 [0.456, 0.527] |
Honest reading: a real, stable (both test days) short-horizon directional signal exists at 10 s (order-book imbalance / microprice effect on a tick-limited book; whether it survives fees and queue position is NOT tested here), a marginal one at 1 min, and **none** at 2-5 min. The 1-min log-loss gain over the train prior is mostly volatility (flat vs non-flat) forecasting; against the test-set prior (an oracle) it is worse, because class thresholds are fixed from train and the regime shifted (flat share 33% train vs 3% test at 1 min; at 10 s the train flat share is 67% because returns are tick-quantised and tau = 0). Four train days is far too little to claim anything beyond "the plumbing works on real data and the 10 s signal is not an artefact".

## 10. Known gaps (honest)
* A first real Bybit 22-day run did not show learned policies beating tuned LTIIC and every quoter lost money even at zero fees (section 2); treat any positive real-data result as unproven until you re-run it. On synthetic data the learned policy does not beat the tuned LTIIC on mean P&L (it halves drawdown); it beats the signal-free rules.
* SAC+BC was run for 300k steps on synthetic data (stable, deterministic for a fixed seed); TD3+BC was only run for 2000 steps (works, untuned). Labels use fixed train thresholds, so a volatility regime change shifts class balance (no vol-normalised labels yet). The IMM-style spatial attention is replaced by feature-axis MHA as specified; E1 is "IMM-lite", not an IMM replica.
* Avellaneda-Stoikov and the plan's HEURISTIC baseline, the 5-seed protocol, optimiser sweeps (Optuna), the L1-vs-L5 sensitivity run, the multi-seed news placebo test (a single E2p run exists) and the paper tables T1-T7 are not automated. `run_ladder` prints the E0/learned comparison, paired-bootstrap vs LTIIC over episodes (not over days).
* Fills: `snapshot_approx` credits the whole bucket volume once a print reaches our price and ignores queue position (optimistic); `conservative` needs a print strictly through the price and half the volume (use it as the realistic floor). The earlier all-losing smoke result was caused by (i) the old generator having no structure, (ii) SAC alpha = 1 and unscaled rewards, (iii) an untuned teacher: all fixed.
* Serving feeds the policy the live private state only for inventory, the last quote fractions and the last actions. The GATE uses an uninformed synthetic user flow, the informed (circular) flow is informational; passing the gate is necessary, not sufficient.
* `env.reward_mode: markout` (fills revalued 20 steps later, lower variance) exists but measured WORSE for the LTIIC teacher: the rule earns its P&L from inventory carried along the signal, not from spread capture, so a markout reward misprices it. Default stays `mtm`.

## Train on Google Colab

1. Push the repo to GitHub (or zip it into Google Drive). In Colab open `ai_models/colab/Quoteo_Train_Colab.ipynb` and choose Runtime > T4 GPU.
2. Add Colab secrets (key icon): `HF_TOKEN` (Hugging Face read token, dataset terms accepted) and, for a private repo, `GITHUB_TOKEN`. Tokens are only exported as environment variables, never printed or saved.
3. Fill `REPO_URL` (or `REPO_ZIP`) in the settings cell and run the cells top to bottom. Storage lives in `/content/storage` (`AI_MODELS_STORAGE`) and every finished stage is copied to `MyDrive/quoteo` by `ai_models/scripts/colab_sync.py`.
4. Each stage is skipped when its output exists, so after a disconnect rerun the first five cells (they restore from Drive) and continue. Features (about 5 GB) are rebuilt rather than stored unless `SAVE_FEATURES = True`.
5. `policy.device` (`inherit` | `auto` | `cpu` | `cuda`) picks the device for policy training only; the encoder and FinBERT use the GPU. Set `LADDER_SEEDS = "0"` for a reduced ladder.
6. Rough time on a T4 with 2 vCPUs: 2-4 h for the core pipeline, 5-9 h including the full ladder and fee sweep. The exported model is zipped to `MyDrive/quoteo/<name>.zip`.
