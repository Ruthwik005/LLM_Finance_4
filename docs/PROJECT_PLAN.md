> ## SUPERSESSION NOTE (read first)
> **Code layout now:** `ai_models/` holds ONE training file (`ai_models/quoteo_train.py`, all stages, Colab-resumable) plus `ai_models/serving/` and `ai_models/export/` (model-to-app connection). Older module, script and config names in this plan (`train/`, `data/`, `models/`, `configs/*.yaml`, `scripts/`) no longer exist; see `ai_models/README.md`.
> **This plan was written for a Binance data path that is no longer used.** The project is now **Bybit-only**: linear USDT perpetuals (BTCUSDT primary; ETHUSDT and SOLUSDT for the app replay), order book from the free `ob500` files (`quote-saver.bycsi.com`) plus the public trades files (`public.bybit.com`), **5 book levels plus depth bands**, **F = 45 features** (not 25), and **market-wide FinBERT news is REQUIRED** model input. There is no Binance fallback. Wherever this document names Binance, `bookTicker`, `aggTrades`, "L1 only", "F = 25" or the Tardis L5 sensitivity check as the data source, read it as replaced by the above; those lines are marked **[SUPERSEDED]** and kept only as history. Current data facts, exact commands and honest result caveats (Bybit terms unread, fees 2 / 5.5 bp UNVERIFIED, first real run showed no edge over the tuned LTIIC rule) live in `ai_models/README.md` section 2 and `ai_models/DATASETS.md`.

# PROJECT PLAN: "DealerDesk" - an AI market-maker you can trade against (simulation only)

## How to read this / status

- **Status:** FINAL PLAN v2 for your confirmation. Written 2026-12-30, then put through a five-lens verification pass (models and paper, free data, trading engine and accounting, UI/admin/log, backend/security/phases). Every blocker and major finding has been fixed in this text; Appendix A lists what was found and how it was resolved.
- **No application code is written by this document.** It is a plan only.
- **Constraint honoured throughout:** free datasets and free tooling only (no Databento, no paid Tardis, no paid cloud).
- **Evidence labels** used in the data and model sections:
  - **VERIFIED** = fetched, listed, downloaded or read in code/PDF during this project (by me or a reviewer).
  - **REPORTED** = read from a dataset card, docs page or search result but not downloaded; check before relying on it.
  - **UNVERIFIED** = memory or inference; must be checked before use.
- **Reading order.** Section "Executive summary" (one page) gives the decisions. Sections 1-15 are the full plan. Section 16 lists the decisions made for you and the decisions I need you to confirm. Appendix A is the verification log, Appendix B is a plain-words glossary for a student.
- Section numbers are stable; the code and docs of the project should refer to them (for example "6.7 golden test").

---

## Executive summary (one page)

**What we build.** One engine, two products. (1) A *research pipeline* (already largely in `superdev-41`): SAC market-making agent, FinBERT news features, Transformer encoder, Gymnasium replay environment, experiments, report. (2) A *demo app*: a Zerodha/Groww-style trading app (patterns only, no copied branding) where a human trader places market and limit orders and the counterparty is **our AI dealer**. The AI posts two bid and two ask levels with sizes, holds inventory and cash, earns the spread, and an Admin console shows inventory, P&L, risk and a plain-English log of every transaction. It runs on a **replay clock over free historical data with virtual money**. Nothing here is real trading or investment advice.

**Key decisions.**
1. **Build the app first with a rule-based dealer** (MVP, about 65 working days including buffer). The AI is an upgrade path (Stretch 1-3), so the demo never depends on ML success. Realistic total for everything: **130-150 working days**.
2. **[SUPERSEDED: Bybit-only now]** **Data (free only):** Binance USD-M futures `bookTicker` (best bid/ask with sizes, VERIFIED range **2023-05-16 to 2024-03-30**, the archive stops there) plus `aggTrades`. Instruments are crypto (BTC first) shown in a stock-style UI and honestly labelled "crypto instrument, replayed data". Tardis free first-of-month L5 sample (VERIFIED for 2023-06-01) is used only to validate the "L1 is enough" assumption. News is a placebo/illustration on this path, never evidence.
3. **Dealer design, not exchange design.** Users hit the AI's quotes. IMM-style queue backtest numbers therefore do not describe what the app earns; the app is judged by its own double-entry ledger.
4. **Money is exact.** Decimal arithmetic, a double-entry ledger with explicit user-funding and session-rollover accounts, one DB transaction per command, and a golden worked example (+21.9985, -18.0015, trade-effect -8.00) pinned in tests.
5. **Honest explanations.** The transaction log is built from templates, tags every sentence as FACT, RULE or MODEL OUTPUT, and never invents a "why" for a neural network.
6. **Learned policy goes live only through a gate:** it must match or beat the tuned rule quoter in a dealer-flow simulator; otherwise the app ships with the rule quoter and the model stays a research result.

**What changed after verification (biggest items).**
- *Data:* real bookTicker end date (2024-03-30), real file sizes (about 2.6x larger than first estimated: 267 MB/day for four symbols), `aggTrades` instead of `trades` (repo already has a converter), verified CSV headers, verified Tardis free L5 sample, Benzinga "UTC-4" and "2009-2020" demoted to UNVERIFIED, FinBERT licence is CC BY-NC-SA 4.0.
- *Models:* IMM's "spatial attention" is attention over the **feature axis**, not LOB levels, so the MHA substitution is redone; the experiment ladder was confounded and is rebuilt with an explicit baseline ("IMM-lite"); signals fed to RL must be out-of-fold; actions and rewards are in basis points because tick units do not fit BTC; behaviour cloning needs a custom trainer (stable-baselines3 SAC cannot take it).
- *Accounting:* the first version double-counted restock cost, had the fee sign wrong, omitted realised P&L from the journal, had no account that funds users, and ignored the price jump between replay days (fake P&L). All fixed; hard inventory caps, cash re-check at fill time, a "user stuck unable to sell" rule, and a no-last-look fill rule added.
- *Backend:* one transaction per command (no snapshots), inference runs one step ahead and is precomputed offline, ledger tables are normalised, WebSocket contract completed, API now serves every screen, phases re-estimated.
- *UI/log:* charts and headlines cannot leak the future, traders get separate serializers, the log is dealer-view and honesty-tagged, onboarding/demo flow and admin safety tiers added.
- *Paper corrections:* the claim "a no-RL no-IL variant has higher Sharpe" was wrong (it is IMM_BC(0), RL without imitation, 2.87 vs 2.80); the "-274" silver cell is very probably copied from the FU column.

**What I need from you:** the submission deadline and your hardware, confirmation of the data choice (crypto-as-stocks), of the MVP scope, and of the labelling of crypto as stock-style instruments (section 16.2).

---

## 1. Scope, caveats

### 1.1 What we are building
Two products on one engine:

1. **A research pipeline** (already largely built in `superdev-41`): SAC market-making agent, FinBERT news features, Transformer temporal encoder, Gymnasium replay environment, experiments, report. Used for the research paper.
2. **A demo application** (new): a trading app where a human trader places buy/sell orders and the counterparty is **our AI dealer**. The AI publishes a two-sided quote (2 bid + 2 ask levels with sizes), holds inventory and cash, earns the spread, and an Admin console shows inventory, P&L, risk, and a plain-English explanation of every transaction.

The app runs on a **replay clock** over free historical market data. It is a **simulation with virtual money**.

### 1.2 One-paragraph data decision (details in section 3)
**[SUPERSEDED: Bybit-only now]** **Primary path (PATH A): Binance USD-M futures public archive (data.binance.vision) `bookTicker` (best bid/ask updates with sizes) + `aggTrades`, for BTC first and ETH/SOL/BNB later, presented as instruments in the stock-style UI, plus a free-text news layer that is honestly labelled "illustrative headlines, not instrument-specific" and is OFF in the live app by default.** Fallback (PATH B): free 1-minute equity bars (Alpaca IEX free tier or similar) + a calibrated synthetic book + free minute-stamped equity news, which gives a true stock-and-news match but a fake book. Reasons and trade-offs are in 3.8.

### 1.3 In scope
- One replay "market" with 1 instrument in MVP (BTC), widening to 3-4 later.
- Trader: sign up/login, watchlist, instrument page (candles, 2x2 depth from AI quotes, headlines), market and limit orders, buy and sell, holdings (long only), funds, orders, trade detail.
- AI dealer: rule-based quoter first (FOIC/LIIC in MVP, LTIIC once signals exist, from the IMM paper), learned SAC quoter later; inventory and budget logic; risk limits; kill switch; rule-based fallback.
- Admin: overview, inventory, P&L with attribution, capital, live quotes, risk, model centre, news monitor, backtests, replay control, users, logs, audit (which screens are MVP vs stretch: section 13).
- Transaction explanation log generated from stored numbers by templates (no LLM).
- Experiments E0-E5 (plus sub-variants), seeds as budgeted in 5.5, ablations, paper.

### 1.4 Out of scope (explicitly)
Real money; real exchange/broker connectivity; real KYC; user short selling, margin, leverage, options/futures trading by the user; order types other than market and limit (no stop, no IOC/FOK in v1); mobile native apps; Indian-market compliance work; live news; live (non-replay) trading.

### 1.5 Honest caveats (these go on a slide and in the paper)
1. **Simulation only.** Virtual money, historical data replayed. Nothing here is investment advice. If anyone ever wanted to offer this to real clients in India, SEBI/exchange registration would apply; that is not this project.
2. **Dealer design, not exchange design.** In IMM, the agent's quotes rest in a queue and fill only when the *market* trades through them. In our app, *users* hit the AI's quotes directly and there is no queue. Consequence: IMM-style backtest numbers (EPnL, MAP, queue-based fills) **do not describe what the app earns**. The app's P&L is measured by the app's own ledger. We keep both and never mix them in one table.
3. **Spread is not guaranteed profit.** The spread is the dealer's gross margin per trade; profit = spread earned +/- inventory moves - costs. Worked example (pinned in tests, full ledger in 6.7): the dealer sells 100 units at 100.02 when mid is 100.00 -> spread earned +2.00. Mid then rises to 100.10. The 100 units given up would have gained 10.00 had we kept them, so the trade's net effect versus not trading is **+2.00 - 10.00 = -8.00**. With the whole book (500 opening units, 3 bp opening fee) the total is +21.9985 when mid rises and **-18.0015** when mid stays flat. Adverse selection (informed users trading just before the price moves) can exceed the spread earned.
4. **No last-look**: a quote shown is honoured within the user's price tolerance until it expires, and fills are made at the live version's prices (6.3). We do not reject or reprice trades that turn out unprofitable for the dealer.
5. **Users can be informed.** A user who knows the historical date can look up what BTC did next. Mitigations in section 11 (date hiding, shuffled day order, display clock, per-user trade-size limits, no future data in charts or headlines). This cannot be fully removed; we state it as a threat to validity.
6. **News and market are mismatched in the primary path** (equity or general news vs crypto book). The paper may not claim "news improves trading" on that path (3.7, 14); in the live app the news branch is disabled by default.
7. **No fees/latency/impact in the IMM paper**; our simulator adds fees and latency, but fills against historical data never move the historical market (no market impact). Stated in the paper.
8. **L1-only data.** The free archive has best bid/ask only (no depth, no queue). Level 2 of our 2+2 quote is a dealer configuration, not market depth (3.1).

---

## 2. Reconciliation with the existing repo (`/Users/ruthwik.chamala/Desktop/superdev-41`)

### 2.1 What exists (read from README.md, BUILD_STATUS.md, docs/SPEC_COMPLIANCE.md, source tree, configs, and code review)
- **[SUPERSEDED: Bybit-only now]** Python package `src/market_maker/` with: `data/` (LOB/news loaders, validators, chronological split, synthetic generator, Binance live collector `binance_live.py`, Binance public downloader `binance_public.py`, generic adapters), `features/` (LOB features, FinBERT sentiment with cache, leak-free as-of news alignment `news_alignment.py`, temporal dataset, fusion, pipeline), `models/` (Transformer temporal encoder, training, checkpoints bound to feature hash), `env/` (Gymnasium `market_making_env.py`, `execution.py` snapshot-approx fills, `accounting.py`, `reward.py` truncated/quadratic inventory penalty, `reference_price.py`), `agents/` (`heuristic.py`, `avellaneda_stoikov.py`), `training/` (SAC `train_sac.py` on **stable-baselines3** `SAC("MlpPolicy")` net_arch [256,256], buffer 200k, experiment runner, 4 variants), `evaluation/` (metrics, backtest, ablation, plots, 24-section report), `db/` (SQLAlchemy over SQLite: Run, Metric, Episode, Fill, Step, ExperimentAggregate), `api/main.py` (FastAPI, read-only research API), `orchestration.py`.
- Action space: Box(-1,1,shape=(4,)) = mid offset, spread, bid split, ask split -> 2 bid + 2 ask levels, currently in **ticks** (offset +/-4 ticks, spread 1-8 ticks). 500 ms steps (`action_interval_ms: 500`).
- **Reward already includes the inventory re-valuation term** (VERIFIED in code: `delta_MTM = (cash + inv*mid)_{t+1} - (cash + inv*mid)_t`, minus truncated inventory penalty and cancel penalty). The IMM Eq. 3 fix is therefore already implemented; the remaining reward changes are rename and bp scaling (5.5).
- Frontend: React 19 + Vite 8 + Recharts + lucide-react, **plain JSX (not TypeScript)**, research dashboard views (Overview, Replay, Training, Behavior, Compare, Signals, Risk, PnL), GET-only, unauthenticated.
- **[SUPERSEDED: Bybit-only now]** Scripts: `prepare_data`, `build_features`, `train_transformer`, `train_agent`, `run_experiments`, `evaluate`, `generate_report`, `run_all`, `launch_demo`, `collect_binance_lob`, `download_binance_public`, `merge_lob_parts`, `prepare_fnspid`, `run_finbert`.
- **[SUPERSEDED: Bybit-only now]** Honest status in repo: **no real-data result exists**; shipped artifacts are synthetic smoke tests. README says Mode B = Binance book + FNSPID equity news, "not causally matched". **Not built:** TD3, LightGBM (not in `requirements.txt`), behaviour cloning/imitation, FOIC/LIIC/LTIIC rule experts, TCN, `nn.MultiheadAttention`, stable reference price (repo `imm_stable` is just mid), Docker, MLflow. `chronological_split` has **no day gap**. Transformer labels are time-based (`searchsorted` of t+h minutes) with a fixed 5 bp threshold and horizons [1,5] min.

### 2.2 Differences from the chat's plan that matter
| Item | Repo today | Chat plan | Resolution |
|---|---|---|---|
| Temporal encoder | Transformer encoder, mean-pooled | TCN + spatial attention (IMM) -> TCN + MHA | Keep the Transformer as an optional variant; add a small TCN (new) for the IMM-lite baseline; E3 replaces IMM's feature-axis attention with `nn.MultiheadAttention` over feature tokens (5.2). |
| RL | SB3 SAC, no imitation | SAC + behaviour cloning | Add a **custom trainer** (own SAC/TD3 loop, about 300 lines) for BC; SB3 SAC stays as the no-BC baseline (5.5). |
| Trend predictors | Transformer multi-horizon heads (1,5 min) | 4 LightGBM at 20/120/240/600 steps | Add LightGBM signal module (new); add `lightgbm`, `optuna` to dependencies. |
| Frontend language | JSX | React+TS | **Decision (16.2)**. Recommend a new trader/admin app in TypeScript in `apps/web`; research dashboard `frontend/` stays JSX and untouched. |
| DB | SQLite (research) | PostgreSQL | App uses PostgreSQL (free, Docker); research DB stays SQLite; they never touch each other (4.1). |
| **[SUPERSEDED: Bybit-only now]** Public Binance downloader | `binance_public.py` parses bookTicker -> depth-1; `scripts/download_binance_public.py` supports `--kinds bookTicker,aggTrades --trades-market futures/um` and a 500 ms resample (`--interval-ms`) | futures bookTicker | **VERIFIED**: spot has no bookTicker/bookDepth; they exist only under `data/futures/um/daily/`. Reuse the existing downloader with futures/um (confirm the bookTicker market flag with `--help`). |

### 2.3 Reuse / modify / new table
| Component | Status | Detail |
|---|---|---|
| `data/validators.py`, `lob_loader.py`, `adapters.py` | **Reuse** | Extend validators with gap detection (BUILD_STATUS lists "episodes not guarded against gaps"). |
| `data/splits.py` | **Modify** | Add a `gap_days` parameter (current `chronological_split` has none). |
| **[SUPERSEDED: Bybit-only now]** `data/binance_public.py`, `scripts/download_binance_public.py`, `scripts/merge_lob_parts.py` | **Reuse + small modify** | Point at `futures/um`, kinds `bookTicker,aggTrades`; add checksum verification (CHECKSUM format VERIFIED, 3.5). Microsecond timestamps from 2025-01-01 apply to spot (README); our window is earlier, so ms; the repo autodetects ms/us anyway. |
| `scripts/build_replay_store.py` | **New (thin)** | Wrapper over the existing resampler: adds trade-flow columns, `stale_ms`, `gap_flag`, and precomputed signal columns (3.6). |
| **[SUPERSEDED: Bybit-only now]** `data/binance_live.py` | **Modify (optional)** | Keep depth-5 collector for a self-collected L5 bonus set used only for the sensitivity check (3.1). |
| `data/news_loader.py`, `scripts/prepare_fnspid.py` | **Reuse + new sibling** | FNSPID is mostly daily-only: keep for daily context. **New** `prepare_benzinga.py` (and optional HF multisource loader) for minute-stamped news. |
| `features/lob_features.py` | **Modify** | Add `schema='l1_trades'` that emits exactly F=25 columns and asserts `depth==1`; trade-flow features; realised vol at 10 s/1/5/10 min. |
| `features/sentiment.py`, `news_alignment.py` | **Reuse** | Scores once, caches, aligns with `published_at <= t`. **Add** decayed score (30-min half-life), count, minutes-since, has-news flag, 60 s safety delay (check if present). |
| `features/fusion.py`, `pipeline.py` | **Modify** | Add account-state block and signals block; hash binding already exists. |
| `models/transformer_encoder.py`, `features/temporal_dataset.py` | **Modify** | Horizons in steps {20,120,240,600}, gap-aware labels, optional feature-axis MHA block, TCN variant. |
| LightGBM signals | **New** | `models/lgbm_signals.py`. |
| `env/market_making_env.py`, `execution.py`, `accounting.py`, `reward.py` | **Modify** | bp-scaled actions and reward, quote-churn penalty rename, dealer-mode fill model alongside snapshot-approx mode, shared `QuoteBuilder` and risk layer. |
| `agents/heuristic.py`, `avellaneda_stoikov.py` | **Reuse** | Existing baselines (do not call `heuristic.py` FOIC unless its logic is checked). **New** FOIC, LIIC, LTIIC rule experts (5.7). |
| `training/train_sac.py` | **Keep** | SB3 SAC = no-BC baseline. **New** `training/actor_critic_bc.py` (custom SAC/TD3 + BC). |
| TD3 (IMM-lite) | **New** | in the custom trainer. |
| `evaluation/*`, `report*.py` | **Reuse + extend** | Add mark-out, dealer P&L attribution tables. |
| `db/` SQLite research schema | **Reuse as-is** | App uses a separate PostgreSQL schema (section 10). |
| `api/main.py` research API | **Reuse as-is** | Read-only; runs under the `research` compose profile on port 8001. New app API is a separate FastAPI service on port 8000 (4.1). |
| React research dashboard `frontend/` | **Reuse as-is** | See Decision D-UI-1 (8.2). |
| Trader UI, Admin UI | **New** | `apps/web`. |
| Dealer engine, ledger, risk, explain, replay clock, WS | **New** | `apps/backend`. |
| Docker Compose, Alembic, CI | **New** | `infra/`. |

### 2.4 Repo layout after the plan
```
superdev-41/
  src/market_maker/            # existing research package (unchanged API where possible)
  frontend/                    # existing research dashboard (JSX, untouched)
  scripts/                     # existing + prepare_benzinga.py, build_replay_store.py, import_experiments.py, make_demo_day.py
  apps/
    backend/dealerdesk/        # api, engine, risk, ledger, inference, explain, replay, auth, jobs, cli
    backend/alembic/
    web/                       # React+TS+Vite trader + admin (routes /app/*, /admin/*)
  infra/docker-compose.yml, Dockerfile.*, caddy/ (optional), .env.example
  data/raw|processed|replay/   # parquet; git-ignored
  artifacts/                   # exported parquet replay store, model .pt/.txt files (mounted read-only into the app)
  tests/ (existing) + apps/backend/tests + apps/web/e2e
  requirements-app.txt, requirements-ml.txt, requirements-dev.txt
  docs/PROJECT_PLAN.md (this)
```
The backend imports `market_maker` as a library (`pip install -e .`), so the policy architecture, feature code, scalers and checkpoints are the **same code** in training and serving (prevents training/serving skew).

---

## 3. Free data plan

### 3.1 What the engine actually needs
A 500 ms replay needs, per instrument per step: best bid/ask (+sizes), a mid, last trade price/volume/side. Depth beyond level 1 is **not required for the dealer engine** because the dealer quotes its *own* prices; users trade against those, not against the historical book. So a free L1 + trades feed can drive the app.

**Fixed feature schema.** The feature schema is FIXED to **L1 + trades (F = 25 columns)** for all training, validation and test days. Self-collected L5 days (source E) and Tardis L5 days (source F) are used **only** for an L1-vs-L5 sensitivity check (train a separate LightGBM with L5 features and report the delta), never mixed into training, because mixed widths would break the models. The agent's 2+2 quote levels are a `QuoteBuilder` configuration, independent of data depth: level 2 is one tick or 0.5 bp further than level 1 (whichever is larger). Fills at level 2 in the research environment use a conservative rule (trade price strictly through the level price) and are reported as an approximation.

### 3.2 Source catalogue
| # | Source | URL | Fields | Range | Licence | Size | Drives 500 ms replay? | Status / caveats |
|---|---|---|---|---|---|---|---|---|
| **[SUPERSEDED: Bybit-only now]** A | **Binance USD-M futures `bookTicker` daily archive** | `https://data.binance.vision/data/futures/um/daily/bookTicker/<SYM>/<SYM>-bookTicker-YYYY-MM-DD.zip` (+ `.CHECKSUM`) | Header **VERIFIED**: `update_id,best_bid_price,best_bid_qty,best_ask_price,best_ask_qty,transaction_time,event_time` (ms epoch, e.g. 1685577600009); matches `BOOK_COLS` in `binance_public.py` | **VERIFIED**: BTCUSDT 2023-05-16 .. **2024-03-30** (2024-04-01 and 2025-06-01 return 404; the archive stopped). SOLUSDT also starts 2023-05-16; ETHUSDT and BNBUSDT return 200 for 2023-06-01 (their first day not checked). A monthly zip also exists but is far larger; use daily. | Repo MIT; data terms in the binance-public-data terms document (not read) - treat as research/non-commercial, attribute Binance | **VERIFIED Content-Length for 2023-06-01**: BTC 139,629,837 B; ETH 85,162,177; SOL 23,040,983; BNB 19,102,106 (sum about 267 MB/day, about 16 GB for 60 days of all four). 2024-03-30 BTC = 87.8 MB. (The 53.8 MB first quoted was the partial first day 2023-05-16.) | **Yes** (tick-level L1, resample to 500 ms; about tens of millions of raw updates/day for BTC, so every bucket is populated) | Level 1 only; no queue. Best primary source. |
| **[SUPERSEDED: Bybit-only now]** B | **Binance USD-M futures `aggTrades`** (replaces `trades`) | `.../futures/um/daily/aggTrades/<SYM>/<SYM>-aggTrades-YYYY-MM-DD.zip` | repo converter `agg_trades_to_trades` already handles it; futures header expected `agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker` (check once; the converter tolerates header or no header) | same period as A | as A | BTC 2023-06-01 = 13,109,066 B (**VERIFIED**; the raw `trades` file was 27.1 MB and the repo has **no converter** for its schema `id,price,qty,quote_qty,time,is_buyer_maker`) | **Yes** (trade flow, last price, aggressor side from `is_buyer_maker`: false = buyer aggressor) | Use aggTrades, not trades. |
| **[SUPERSEDED: Bybit-only now]** C | **Binance USD-M futures `bookDepth`** | `.../futures/um/daily/bookDepth/<SYM>/...` | **VERIFIED** header `timestamp,percentage,depth,notional` (percentage -5..-1, 1..5) | 2023-01-01+ | as A | 337 KB for BTC 2023-06-01 | **No** (percentage-depth every ~30 s, not price levels) | Coarse liquidity feature only. Do not call it an order book. |
| **[SUPERSEDED: Bybit-only now]** D | **Binance spot `klines`/`aggTrades`/`trades`** | `https://data.binance.vision/data/spot/daily/...` | klines OHLCV etc. | years | as A | small | 1 s klines for price path only | **VERIFIED: spot has no bookTicker/bookDepth directories.** |
| **[SUPERSEDED: Bybit-only now]** E | **Self-collected Binance depth-5** | existing `scripts/collect_binance_lob.py` (WebSocket) | 5 levels + trades | whatever you collect | Binance API terms; free public data | hundreds of MB/day | Yes, true L5 | Needs the machine on 24/7. Optional; for the L1-vs-L5 sensitivity check only. |
| **[SUPERSEDED: Bybit-only now]** F | **Tardis.dev free first-of-month samples** | `https://datasets.tardis.dev/v1/binance-futures/book_snapshot_5/2023/06/01/BTCUSDT.csv.gz` and `.../quotes/2023/06/01/BTCUSDT.csv.gz` | `book_snapshot_5`: exchange, symbol, timestamp, local_timestamp, asks[i]/bids[i] price and amount for i=0..4 (microseconds UTC; schema per docs) | **VERIFIED**: 2023/06/01 returns HTTP 200 without a key (book_snapshot_5 = 34.8 MB, quotes = 27.6 MB); 2023/06/02 returns **401**, confirming free = first day of each month only | Tardis terms; check before redistribution | one day/month/symbol | Yes for those days | **True-L5 validation day** (2023-06-01 and 2023-07-01 overlap the plan window; 07-01 not checked). Use for the sensitivity check (3.1) and as a demo day with a real book. |
| G | **LOBSTER free samples** | `https://lobsterdata.com/info/DataSamples.php` | message + orderbook, NASDAQ | **UNVERIFIED**: page returned HTTP 200 with a 457-byte JS shell; sample links could not be checked | Academic terms; full data paid | tens of MB/day | event-based, 1 day | Fixtures for unit tests only; never a dependency. |
| H | **Kaggle: Benzinga analyst ratings** (`miguelaenlle/massive-stock-news-analysis-db-for-nlpbacktests`) | `https://www.kaggle.com/datasets/miguelaenlle/massive-stock-news-analysis-db-for-nlpbacktests`; file `analyst_ratings_processed.csv` | **REPORTED** (mirror page): 71.07 MB, 1,400,469 rows, 4 columns `unnamed_0,title,date,stock`; dataset note says to assume the article was published the **next** day for backtests | **UNVERIFIED**: "2009-2020" and "UTC-4" are not confirmed. `date` is a string that may carry an offset; inspect the first 5 rows before parsing. | Content is Benzinga's (scraped); academic/non-commercial use; cite | 71 MB | n/a | Kaggle account + free API token (a user-only credential step). Audit timestamps against market hours (analyst ratings cluster before the open) before trusting any timezone. |
| H2 | **HF `Brianferrell787/financial-news-multisource`** | Hugging Face dataset | **REPORTED** by a reviewer: gated (login + accept terms), non-commercial research; 24 subsets incl. Benzinga, Bloomberg/Reuters, Yahoo; about 57 M rows, about 20.7 GB parquet; columns `date` (UTC ISO8601), `text`, `extra_fields` JSON; naive US times localised from America/New_York; day-level rows flagged `time_precision:"day"`; `date_trading` = next session open UTC; partial ticker tags in `extra_fields.stocks` | per subset | non-commercial research; re-check the card | download **one subset only** (`huggingface-cli download ... --include "data/<subset>/*"`) | n/a | Preferred news source if its terms are acceptable: explicit UTC and a precision flag remove the timezone guesswork. |
| I | **FNSPID** | HF `Zihan1004/FNSPID`; paper `https://arxiv.org/abs/2402.06698` | `Stock_news/nasdaq_exteral_data.csv` (and `All_external.csv`), `Stock_price/full_history.zip`; columns Date ("YYYY-MM-DD HH:MM:SS UTC"), Article_title, Stock_symbol, Url, Publisher, Author, Article, summaries | 1999-2023 | **CC BY-NC 4.0** (REPORTED; not SA) | 29.6 GB total repo (HEAD each file first; download only the one news file) | n/a | Many rows are 00:00:00 (day-level); about 99% lack time-of-day per the earlier chat. Daily context/validation only. |
| J | **Alpaca free tier** | `https://docs.alpaca.markets/docs/historical-stock-data-1` | bars (1Min etc.), trades, quotes; **free plan = IEX feed only (about 2.5% of volume)** | **REPORTED**: history since 2016; 200 calls/min | Alpaca ToS, no redistribution | API pull | Bars yes; IEX quotes thin | Free key needed (user step). PATH B only. Chat advised avoiding Alpaca *news* history; keep that. |
| K | **ProsusAI/FinBERT weights** | `https://huggingface.co/ProsusAI/finbert` | labels 0=positive,1=negative,2=neutral; about 0.1 B parameters; files incl. `model.safetensors` | n/a | **CC BY-NC-SA 4.0 (VERIFIED via the HF API `cardData.license = cc-by-nc-sa-4.0`)**. Fine for student/research, not commercial; adaptations share-alike. | about 440 MB (UNVERIFIED) | n/a | `transformers` pipeline; max length 512 tokens (standard BERT, UNVERIFIED on page). |
| L | **Financial PhraseBank** | HF / Kaggle mirrors | 4.8k labelled sentences | n/a | CC BY-NC-SA | tiny | n/a | Sanity-check FinBERT only. URL UNVERIFIED. |
| M | **Free crypto-news options** | CryptoPanic free API, GDELT 2.0, RSS archives | headline + time | recent only / varies | varies | n/a | n/a | **All UNVERIFIED** for 2023 history. Optional spike only (3.7). |
| N | **Crypto Lake sample** | `pip install lakeapi`; `lakeapi.use_sample_data(anonymous_access=True)` | 20-level `book`, `level_1`, `trades` | sample symbols/dates **UNVERIFIED** | per provider | small | maybe | **REPORTED**; optional extra, not primary. |
| O | **NSE/BSE** | NSE bhavcopy (daily EOD) | daily OHLCV | years | NSE terms | small | **No** (no free intraday tick) | Rejected; limitation noted in the paper. |
| P | **FI-2010** | academic LOB benchmark | normalised | 2010 | academic | - | **No** (normalised, cannot drive a simulator) | Reject. |

### 3.3 Recommended primary path (PATH A: "Crypto-as-stocks")
- **Instruments:** **BTCUSDT first** (MVP). Later ETHUSDT, SOLUSDT, BNBUSDT (USD-M perpetual archives; liquid, tight spreads, tick-level).
- **Window (full plan): 60 consecutive days 2023-06-01 .. 2023-07-30**, all inside the VERIFIED range. Split: train 2023-06-01..07-05 (35 d), gap 1 d, validation 07-07..07-16 (10 d), gap 1 d, test 07-18..07-30 (13 d). 1-day gaps per the chat spec (needs the `gap_days` change in `splits.py`).
- **MVP window:** BTC only, 10-14 test days (for example 2023-07-18..07-30) plus a few warm-up days. About 2 GB downloaded.
- **Out-of-regime window (optional, stretch):** the archive also covers Jan-Feb 2024 (to 2024-03-30); use 2024-02-01..02-14 as a second test window because one 2023 window is a calm regime (BTC about 25-31k).
- **Volume:** for the full four-symbol 60-day set, about 16 GB bookTicker + about 1 GB aggTrades; BTC+ETH only is about 13.5 GB over 60 days. Process-and-delete per day: keep only resampled parquet (about 100 MB/symbol) and delete raw zips. 500 ms buckets = 172,800 rows/day/symbol; 60 days = 10.4 M rows per symbol.
- **Presentation:** tickers shown as "BTC", "ETH", ..., priced in USDT, labelled "Crypto instrument - replayed data". The UI mimics a stock broker (patterns only); it does not pretend they are NSE shares. The virtual wallet is "VUSD" (virtual USD) to avoid INR/stock confusion (16.2).
- **Why this beats the alternatives for the app:** real tick data with real spreads, free, continuous 24/7, and code support already exists.
- **Session handling:** crypto trades 24/7, so "sessions" are synthetic: each replay day is split into 4 x 6-hour blocks labelled "Session 1-4" and **each replay day ends with a CLOSED rollover** (6.12). Optional: pause quoting 5 min at each session break to demonstrate the closed state.

### 3.4 Fallback path (PATH B: "Equity bars + synthetic book + matched news")
Use only if the user insists on real equities (AAPL, MSFT, ...), or the supervisor rejects Path A's news mismatch.
- Prices: free 1-minute bars (Alpaca IEX free tier; needs a key; or other free minute-bar sets, UNVERIFIED). IEX volume is about 2.5% of consolidated, so volumes are understated; restrict to 5-10 mega-caps.
- Overlap with news: Benzinga/Kaggle or HF multisource news (3.2 H/H2); the date overlap with Alpaca's history (since 2016, REPORTED) must be **verified with a one-day test call before committing**.
- Synthetic book: a 500 ms mid path from 1-min bars (Brownian bridge scaled to bar high/low and volume), spread from a calibrated model, level sizes from a log-normal regime. Everything labelled **SYNTHETIC MICROSTRUCTURE** in the UI footer and paper. Research claims about microstructure are not allowed on this path; only claims about news-conditioned quoting behaviour *given the synthetic generator* (weak).
- Cost: +5-7 days (generator, calibration, validation) and lower scientific value. It is the **fallback**, not the default.

### 3.5 Download steps (commands; run in repo root; venv active)
```bash
# 0. listing check (VERIFIED to work): first keys for a symbol
curl -s "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?prefix=data/futures/um/daily/bookTicker/ETHUSDT/&max-keys=3" | grep -o '<Key>[^<]*</Key>'   # SUPERSEDED: Binance; use Bybit (ai_models/README.md section 2)
# 1. one-day smoke test (BTCUSDT, 2023-06-01: bookTicker 139.6 MB, aggTrades 13.1 MB)
mkdir -p data/raw/binance/um && cd data/raw/binance/um   # SUPERSEDED: Binance; use Bybit (ai_models/README.md section 2)
B=https://data.binance.vision/data/futures/um/daily   # SUPERSEDED: Binance; use Bybit (ai_models/README.md section 2)
S=BTCUSDT; D=2023-06-01
curl -fO $B/bookTicker/$S/$S-bookTicker-$D.zip
curl -fO $B/bookTicker/$S/$S-bookTicker-$D.zip.CHECKSUM
shasum -a 256 -c $S-bookTicker-$D.zip.CHECKSUM     # CHECKSUM format VERIFIED: "<sha256>  <filename>" (two spaces)
curl -fO $B/aggTrades/$S/$S-aggTrades-$D.zip
unzip -p $S-aggTrades-$D.zip | head -3             # check the aggTrades header once
# repo-native alternative (check --help for date arguments):
#   python scripts/download_binance_public.py --symbol BTCUSDT --kinds bookTicker,aggTrades --trades-market futures/um ...   # SUPERSEDED: Binance; use Bybit (ai_models/README.md section 2)
# 2. loop (after the smoke test is OK); loop over bookTicker and aggTrades (NOT trades)
for S in BTCUSDT; do for D in $(seq -f "2023-06-%02g" 1 30); do
  for T in bookTicker aggTrades; do curl -sfO $B/$T/$S/$S-$T-$D.zip || echo "MISSING $S $T $D" >> missing.log; done; done; done
# 3. resample to 500 ms parquet (existing resampler via thin wrapper, written in Phase 1)
python scripts/build_replay_store.py --raw data/raw/binance/um --symbols BTCUSDT --out data/replay --step-ms 500   # SUPERSEDED: Binance; use Bybit (ai_models/README.md section 2)
# 4. optional true-L5 validation day (Tardis free first-of-month sample, no key, 34.8 MB)
curl -fO https://datasets.tardis.dev/v1/binance-futures/book_snapshot_5/2023/06/01/BTCUSDT.csv.gz   # SUPERSEDED: Binance; use Bybit (ai_models/README.md section 2)
# 5. news (Stretch 2 only): user supplies ~/.kaggle/kaggle.json themselves, or accepts the HF dataset terms
pip install kaggle
kaggle datasets download -d miguelaenlle/massive-stock-news-analysis-db-for-nlpbacktests -p data/raw/news --unzip
python scripts/prepare_benzinga.py --in data/raw/news/analyst_ratings_processed.csv --out data/raw/news/benzinga.parquet
# 6. FinBERT scoring (existing script, offline; scores cached by news_id)
python scripts/run_finbert.py --news data/raw/news/benzinga.parquet --out artifacts/features/news_scores.parquet
```
The Kaggle and Hugging Face credentials are the user's own; the plan never asks anyone to paste them into chat.

### 3.6 Schemas
**Replay store** (`data/replay/<SYM>/<YYYY-MM-DD>.parquet`, one row per 500 ms bucket, UTC, `ts_ms` int64 end-of-bucket):

| column | type | meaning |
|---|---|---|
| ts_ms | int64 | bucket end, epoch ms UTC |
| bid_px, bid_qty, ask_px, ask_qty | float64 | last L1 update in bucket (forward-filled; `stale_ms` tracks age; `groupby.last()` per bucket) |
| mid, spread, microprice | float64 | derived |
| stale_ms | int32 | ms since last L1 update (>2000 triggers the staleness rule, 6.9) |
| n_quote_updates | int16 | L1 update count in bucket |
| trade_n, trade_vol, trade_buy_vol, trade_sell_vol | int/float | aggressor-side volumes (`is_buyer_maker` false = buyer aggressor) |
| last_px, vwap | float64 | bucket trade stats (LTP = last_px; 7.3) |
| gap_flag | bool | bucket inside a detected data gap |
| sig_* (precomputed) | float32 | LightGBM signal probabilities, encoder embedding, news features: filled offline in Stretch 1/2 (5.6) |
| depth_qty_bid_L2.. (optional) | float | only for self-collected/Tardis L5 days; never used in training |

**News store** (`news.parquet`): `news_id`, `published_at_utc`, `headline`, `tickers[]`, `source`, `raw_tz_assumed`, `time_precision`, `finbert_pos/neg/neu`, `finbert_score = pos-neg`, `dup_cluster_id`, `news_matched` (bool; false on PATH A).

**Minute candles** (derived server-side from the same stream the dealer consumed, for charts): open/high/low/close from **mid**, volume from replayed market trades, per 1m, 5m, 15m, only up to the replay clock (7.3).

### 3.7 The news/market mismatch, stated plainly, and how to handle it
- Free headlines are **equity or general-finance** headlines from other years. The primary path replays **crypto in 2023**. There is **no causal link**, and dates may not overlap.
- Therefore, in PATH A the news pipeline is a **functional demonstration and an engineering ablation, not evidence**:
  1. Run the whole news branch end-to-end (FinBERT, decay features, delay, fusion) and the UI headlines panel (Stretch 2).
  2. For the *demo*, headlines are shown as **"illustrative headlines (replay)"**, sampled from a chosen historical period and **remapped in time** onto the replay window with a mapping `t_news -> t_replay` that preserves the intra-day clock; each is labelled "Illustrative headline - not related to this instrument". The label is mandatory (7.3).
  3. **In the live app the news branch is disabled by default** (the no-news twin is active). Whenever a model's `news_matched` flag is false, the admin log prints "News feature: unmatched placeholder headlines, not used", the admin news toggle is locked, and the "without news" counterfactual is not shown. News on/off is allowed only for models with `news_matched=true`.
  4. For the paper: E2/E5 on PATH A are reported as "news features with **unmatched** news act as a noise control; if the agent improves with them, suspect leakage". Positive news claims are only allowed on PATH B or on a matched-news experiment.
- **Better matched option (stretch, UNVERIFIED sources):** free crypto headlines (CryptoPanic, GDELT queries for "bitcoin", RSS archives). Spike 1 day in Stretch 2; if viable use it for BTC/ETH (FinBERT on crypto slang degrades; note as limitation).
- **Another matched option:** SEC EDGAR 8-K filings carry acceptance timestamps to the second and are free (UNVERIFIED for bulk intraday use); viable only for PATH B.
- **Randomisation control (always run):** shuffle news timestamps by +/- random days; the sentiment gain must vanish (placebo test, 12.3).
- **Honest hybrid:** keep Path A for execution and microstructure and run any news-matters experiment separately on equity data; do not claim news alpha on Path A.

### 3.8 Is the stock-style UI honest on crypto?
Yes if labelled: the UI is a *broker-style front end* over tradable instruments; the instrument class is displayed ("Crypto perpetual, replay"), the word "stock" is avoided in microcopy ("instrument"), holdings show units not shares, and the ticket footer reads "Quantities are fractional units of {asset}". Zerodha/Groww features that make no sense here (circuit limits, delivery vs intraday, T+1, corporate actions, F&O) are omitted. Features that carry over: watchlist, LTP and change %, candles, depth (our AI's 2x2 levels, **not** exchange depth), order ticket, orders, holdings with average price and P&L, funds. Trade-off: less "stock-like" but the market data is real and free. PATH B is more stock-like but its book is fabricated. I recommend A for the app and primary research; B only if required (decision in 16.2).

### 3.9 Audit checks (all automated, written to `artifacts/data_audit.json`, fail the build on error)
| Check | Rule | Action |
|---|---|---|
| Checksum | zip SHA-256 matches `.CHECKSUM` | re-download |
| Crossed/locked book | ask <= bid | drop row, count |
| Non-positive price/qty | any <= 0 | drop row |
| Timestamp monotonic | per file non-decreasing after sort | sort, count out-of-order |
| Unit detection | ms vs us (>= 2025-01-01 us on spot) | convert |
| Gap detection | consecutive L1 updates > 5 s apart | mark `gap_flag`; episodes may not span a gap |
| Daily coverage | updates/day within 50%-200% of median | flag day, exclude if < 50% |
| Spread sanity | spread/mid between 0 and 50 bp | drop outliers |
| Duplicate rows | identical rows | dedupe |
| News tz audit | histogram of hour-of-day shows the expected analyst-rating spike at the expected local time | pick tz offset; record `raw_tz_assumed` |
| News dedupe | normalised-headline hash + 10-min window | keep first |
| Split leakage | max(train ts) < min(val ts) - 1 day etc. | assert |
| Scaler | fit on train only, hash stored | assert |
| Feature schema | exactly F=25 columns, depth==1 | assert |

---
## 4. System architecture

### 4.1 Modules and process model
```mermaid
flowchart LR
  subgraph Browser
    TUI["Trader UI"]
    AUI["Admin UI"]
  end
  subgraph Compose["Docker Compose"]
    WEB["web: static build behind Caddy"]
    APP["app: FastAPI + engine task + inference thread"]
    WRK["worker: mark-outs, counterfactuals, CSV, backups"]
    DB[("db: PostgreSQL 16")]
    RES["research API (profile research)"]
  end
  ART[("artifacts volume: replay parquet, model files")]
  TUI --> WEB
  AUI --> WEB
  WEB --> APP
  APP --> DB
  WRK --> DB
  APP --> ART
  WRK --> ART
  RES -.->|SQLite read-only| ART
```

| Service / process | Tech | Responsibility |
|---|---|---|
| `app` | FastAPI (uvicorn, **1 worker**), `requirements-app.txt` only (fastapi, uvicorn, sqlalchemy 2 async, asyncpg, alembic, pydantic, argon2-cffi, numpy, pyarrow, torch CPU wheel from the CPU index, lightgbm) | REST + WebSocket, auth, validation. Contains the **engine**: an asyncio task that is the **only** writer of trading state (replay clock tick, quote refresh, order matching, ledger posting). |
| inference thread | torch CPU, `torch.set_num_threads(2)`, one worker thread | Computes the encoder + actor output for the **next** step ahead of time (4.3). The sequencer never blocks on it. |
| `worker` | separate container, own DB connection | Mark-outs, counterfactuals, CSV export, nightly `pg_dump`, ledger/cache reconciliation checks. Mark-outs read future mids from the replay parquet **by replay timestamp**, not by wall time, so they stay correct at any speed. Counterfactual "without news" uses the offline no-news twin and a read-only copy of features, on demand, 30 s timeout, result cached. Ledger balance check is read-only SQL (READ COMMITTED, `statement_timeout` 5 s) and cannot lock writers. |
| `db` | PostgreSQL 16.x (`CREATE EXTENSION citext`), port **not** published to the host, password from env (no default `postgres/postgres`) | System of record. |
| `web` | Vite build served by Caddy (or `vite preview` in dev) | Trader and Admin SPA. |
| `research` (compose profile) | the existing read-only FastAPI on **8001**, SQLite mounted `:ro` | Research data. **Never touches Postgres; the app never touches SQLite.** The Backtests screen reads a `backtest_runs` table loaded by `scripts/import_experiments.py` from SQLite/JSON results. |
| `ml` (compose profile, off by default) | host venv with `requirements-ml.txt` | Training runs on the host, not in Compose. The app reads only exported artifacts (parquet replay store, model `.pt`/`.txt` files) from a mounted `artifacts/` volume. |

Ports: `apps/web` dev server 5174 (80 behind Caddy), app 8000 (new), research API 8001, existing research dashboard `frontend/` 5173.

Why a single engine process: one writer removes race conditions in inventory/cash. 20 demo users x a few orders/minute is trivial. If we later need to scale, shard by instrument (each instrument has its own engine task and inventory book). A crash restarts only the container; state is in Postgres (4.1a). Jobs run in `worker` so they cannot block the engine loop.

### 4.1a Persistence and recovery (single source of truth)
- **Source of truth is the relational state** (`accounts`, `holdings`, `house_inventory`, `orders`, `fills`, ledger tables). Each engine command runs in **ONE Postgres transaction** that (a) inserts the `engine_events` row carrying `engine_seq`, (b) applies all state changes and ledger rows, (c) inserts fills and explanations. The `engine_events` row is therefore written **before the HTTP acknowledgement**, in the same transaction as the fill.
- Quote rows are inserted (sync, same transaction as the `engine_events` "quote" row) **lazily**: only when a quote's prices/sizes differ from the previous version, or when an order/fill references it. Unchanged quotes extend `valid_until` in memory. A fill always stores the `quote_hash` and the full level snapshot it consumed (`fill_levels`), so it never depends on a quote row that was not persisted.
- **There are no snapshots.** On restart the engine reads the current tables plus `MAX(engine_seq)` and resumes **PAUSED**; `engine_events` is an audit/replay log, not a recovery input. Per-step `decisions` rows (features/action) are batch-written asynchronously and may be lost on crash; **fills never are**.
- `engine_seq` is assigned in the engine (in-memory counter initialised from `MAX(engine_seq)+1`), not by a Postgres sequence (sequences are not gapless on rollback). DB has a unique constraint on it.
- The explanation is built inside the same transaction from stored numbers only; if the template fails the engine stores `explanation_error` and **does not** roll back the fill.
- Use asyncpg/SQLAlchemy async; the engine task `await`s the commit (typically < 10 ms locally). A commit stalling > 200 ms raises an alert and the step is skipped (quotes keep the last version until expiry, then are withdrawn). The command queue is bounded at 1,000; overflow returns `ENGINE_BUSY`. Commands carry a `deadline`; expired commands are rejected without effect.

### 4.2 Replay clock
- `ReplayClock` holds: `replay_ts_ms` (historical timestamp), `speed` (1,2,5,10,20), `state` (running/paused/stopped/halted/closed), `day_cursor`, `run_id`.
- Tick loop: each wall-clock interval `500/speed` ms advances one 500 ms bucket (1x = real time, 20x = 25 ms per step). **Trader sessions are limited to speed <= 5x**; above that only admins may run, and the **rule quoter is used by default** (the learned policy only runs at <= 5x; see 5.6). Demos use 1-2x. The engine enforces `speed <= max_speed_for_active_quoter`.
- **Day order** is a seeded permutation of the test-window days (table `replay_days(hist_date, order_idx, display_label)`). Traders see `display_ts` (session-relative, "Day N - Session k - hh:mm:ss") only; `replay_ts_ms` (historical) is admin-only and never appears in trader API responses, candles, headlines or the DOM.
- **Between days** the clock inserts a CLOSED rollover session (6.12) so price discontinuities between permuted days never create fake P&L.
- **Pause** freezes quotes: new orders are rejected with `MARKET_PAUSED`; resting limit orders stay open but cannot fill until resume (they are re-validated on resume).
- **Restart / jump** creates a new `run_id` (6.12). All of orders, fills, quotes, decisions and ledger journals carry `replay_run_id` so logs and P&L can be filtered by run.
- All time in the DB is stored twice: `wall_ts` (real) and `replay_ts_ms` (historical). Admin explanations show both; trader views show `display_ts` and are labelled "Replay time".
- **Speed vs expiry.** Quote lifetime is defined for users in **wall** time (6.2), not in replay milliseconds, so a 20x replay does not make every quote instantly stale.

### 4.3 Data flow (one 500 ms step)
1. Clock advances to bucket `k`. The engine loads market row `k` (and news state) for each instrument from the in-memory replay store (memmap parquet -> numpy). **Heavy ML (4 LightGBM, FinBERT, encoder embedding) is precomputed offline into the replay store for every bucket**; live inference is only the actor (and, if used, a small encoder), under about 20 ms. Signals and news are lookups, not live models.
2. Staleness/gap check (6.9).
3. **Inference runs one step AHEAD in the worker thread:** while step `k` is being quoted, the features for `k+1` are computed from data with `ts <= k+1` (replay data is known, so there is no real-time dependence), and the action is computed. At tick `k+1` the engine uses the result if it is ready; otherwise it falls back (step 4). Inference budget 100 ms (p99 target), **`model_timeout_ms` = 150**.
4. Fallback rule: on timeout, NaN/inf, or an action outside [-1,1], the engine reuses the previous valid quote re-anchored to the new mid if it is at most 1 step old, else the rule quoter (LTIIC if signals are loaded, LIIC otherwise); `decisions.fallback_reason` is recorded; alert after 3 consecutive fallbacks.
5. `QuoteBuilder` maps the action (or the rule quote) to a raw quote (2 bid + 2 ask: price, size). The **risk layer** adjusts it into the **final quote version `v_k`** with `quote_id`/`version`, `valid_until`, and a quote hash.
6. **The "live version" is defined as the version built for the latest loaded market row.** Market data and the quote travel in **one** WebSocket message (one `seq`), and the engine holds queued orders until `v_k` for the latest loaded row exists. If no unexpired version exists the order is rejected `MARKET_UNAVAILABLE`. This closes the latency-arbitrage window (a trader can never see market row `k+1` and trade on `v_k`).
7. Pending limit orders are evaluated against `v_k` first, ordered by `engine_seq` (6.4); then queued market orders in arrival order against the same live version.
8. Publish: WS `/ws/market` snapshot to traders (prices and sizes only, never AI internals), `/ws/admin` decision sample to admins.
9. Persist (4.1a): quote lazily, `decisions` row asynchronously.

### 4.4 Sequence diagrams
```mermaid
sequenceDiagram
  participant T as Trader UI
  participant A as API
  participant E as Engine
  participant L as Ledger DB
  T->>A: POST /orders with Idempotency-Key, quote_version, tolerance
  A->>A: auth, CSRF, schema allow-list, per-user limits
  A->>E: enqueue OrderCommand with deadline
  E->>E: validate against live quote version and risk, re-check cash and inventory
  E->>L: BEGIN, insert engine_events, order, fills, ledger entries, projections, explanation, COMMIT
  E-->>A: result filled, partial or rejected
  A-->>T: 200 with order state
  E-->>T: WS user channel order_update seq n
```
```mermaid
sequenceDiagram
  participant C as Replay clock
  participant E as Engine
  participant F as Features and policy thread
  participant R as Risk layer
  C->>E: tick k
  E->>F: take prepared action for step k, computed one step ahead
  alt ready in time and valid
    F-->>E: action a_k
  else slow, NaN or out of range
    E->>E: rule quoter fallback and alert
  end
  E->>R: raw quote
  R-->>E: final quote v_k with trims and blocks
  E->>E: publish market row and v_k in one message, match limits, then queued orders
```
```mermaid
sequenceDiagram
  participant E as Engine
  participant D as DB
  Note over E: crash mid-trade, transaction rolls back or has committed whole
  E->>D: on restart read current tables and MAX engine_seq
  E->>E: state PAUSED, republish, require admin Resume
```

### 4.5 Tech stack (all free)
| Layer | Choice |
|---|---|
| Frontend | React 19 + TypeScript + Vite + Tailwind + TanStack Query + Zustand + **TradingView Lightweight Charts `^5`** (Apache-2.0; v5 API: `chart.addSeries(CandlestickSeries)`) for candles; Recharts (already used) for admin charts. New app in `apps/web`; `frontend/` untouched. |
| Backend | Python 3.11, FastAPI, Pydantic v2, SQLAlchemy 2.0 async + asyncpg, Alembic, structlog |
| DB | PostgreSQL 16.x (app); SQLite (research); Parquet + DuckDB for replay/analysis |
| ML | PyTorch (CPU is enough for inference; GPU optional for training; free GPU fallback: Kaggle notebooks or Colab free), LightGBM (needs `libgomp1` in slim images, `brew install libomp` on mac), HF Transformers, Gymnasium, Optuna |
| Auth | Argon2id (argon2-cffi), signed httpOnly SameSite=Lax session cookie, signed CSRF token bound to the session, roles Trader/Admin |
| Infra | Docker Compose, GitHub Actions or GitLab CI free tier (pick one; the repo host decides), pytest + Hypothesis, Playwright (E2E), Locust or k6 (load), Caddy |
| Pins | Postgres 16.x, Python 3.11, Node 22 LTS, Lightweight Charts ^5, SQLAlchemy 2.0 async + asyncpg, Alembic. Dependency files: `requirements-app.txt` (runtime), `requirements-ml.txt` (training; add `lightgbm`, `optuna`), `requirements-dev.txt`. Torch CPU wheel via `--index-url https://download.pytorch.org/whl/cpu`. |
| Money | Python `Decimal`, DB `numeric(24,8)`; never float in the ledger. Ratios (bp, scores) use `numeric(12,6)` or double precision. |

---

## 5. Models

Common conventions: step = 500 ms; windows use only data with `ts <= t`; scalers fit on the train split only; every checkpoint stores `{feature_hash, config_hash, git_sha, train_date_range}` (the repo already binds the Transformer to a base-feature hash). **The ML work is Stretch 1-2; the MVP ships a rule quoter.**

### 5.1 Trend signals (LightGBM, x4)
- **Input:** about 25 L1+trades features (fixed schema F=25, 3.1): L1 spread (bp), mid return over 1/5/20/120 steps, microprice-minus-mid (bp), top-of-book imbalance `(bq-aq)/(bq+aq)`, trade-flow imbalance over 5/20/120 steps, volume over the same windows, realised vol (std of 500 ms returns) over 10 s/1/5/10 min, time-of-session sin/cos. (An earlier idea of about 60 features and optional L5 imbalance is dropped: the schema is fixed.)
- **Labels:** `r = mid_{t+H}/mid_t - 1` for H in {20,120,240,600} steps (10 s, 1, 2, 5 min). Classes (down, flat, up) with `tau_H` set so that about 1/3 of **train** rows are flat (a quantile of `|r|`, not a fixed bp threshold: a fixed 5 bp makes almost every 10 s label "flat" on BTC). Rows whose `[t, t+H]` crosses a `gap_flag` or a split boundary are dropped (NaN).
- **Shapes:** X (N,25) -> P (N,3) per horizon -> signal vector `s_s` of 12 numbers (4 x 3).
- **Training:** 500 trees, max_depth 6, learning rate 0.05, num_leaves 63, feature_fraction 0.8, early stopping 50 on validation logloss; **no class weights** (they distort probabilities); about 1-3 minutes per horizon on CPU for 5-10 M rows (subsample every 4th step if slow).
- **Calibration:** after training, calibrate with isotonic/Platt on validation days using a calibration split distinct from the early-stopping split (or two halves); report reliability and ECE. The explanation log prints probabilities only from calibrated models.
- **Out-of-fold signals for RL (leakage guard):** signals used to train the RL agent are **out-of-fold**. Split the train days into K=5 contiguous blocks with a 1-day purge/embargo (>= 600 steps); fit on 4 blocks and predict the 5th; validation/test rows use the model fit on all train days. The same applies to the encoder's auxiliary heads, **or** freeze the encoder after training on the first 60% of train days and train RL only on the last 40%. (In-sample probabilities are far more confident than out-of-sample ones; an RL agent trained on them over-trusts signals.) Test `test_signal_confidence_train_vs_val`: mean max-probability on RL-train rows must not exceed validation by more than 0.03.
- **Gate (on VALIDATION, test touched once at the end):** macro-F1 and logloss better than the train-prior baseline by >= 0.01 / 0.01 on at least 2 of 3 validation blocks; otherwise signals are dropped from the state and we say so.
- **Leakage alarm:** balanced accuracy > 0.55 at H=20 or > 0.65 at H=600, or logloss improvement over prior > 15% => leakage hunt before anything else. (Raw accuracy thresholds are meaningless when "flat" is the majority class.)
- **Live use:** frozen and **precomputed into the replay store** (not computed live).

### 5.2 Market encoder
- **[SUPERSEDED: Bybit-only now]** **Input:** window of the last `L = 64` steps (32 s) x `F = 25` features. Repo `default.yaml` already has `sequence_length 64, d_model 64, nhead 4, layers 2`; `real_binance.yaml` has 32/32/2/1.
- **Output:** market vector `s_m` in R^64.
- **IMM's actual mechanism (PDF Sec 4.1):** a TCN output `H in R^{FxL}`, then **spatial attention over the feature axis**: `S_hat = V * sigmoid(H W1)(H W2)^T + b` with `V, b in R^{FxF}`, row-softmax -> `S in R^{FxF}`, then `H' = S x H_hat + x` (residual), then FC. It attends over features, **not** LOB levels, and it still exists with L1 data (F is just smaller).
- **Variants:**
  - *IMM-lite encoder (E1):* a small TCN (4 layers, dilations 1,2,4,8, 64 channels) **without** attention (new code, about 100 lines).
  - *E3, feature-axis MHA:* replace the F x F attention with `nn.MultiheadAttention(embed_dim=d, num_heads=4)` where the tokens are the F features (each embedded from its L-step history), followed by the same residual (`H = S x H_hat + x`) and FC. This is the "spatial attention -> MHA" substitution the user asked for.
  - *E3b, Transformer time-pooling (existing encoder):* the existing `nn.TransformerEncoder` with mean pooling, or a learned-query MHA pooling head over the L hidden states. Reported separately as E3b.
- **Training:** supervised, AdamW lr 1e-3, wd 1e-2, batch 256, 10-30 epochs, patience 3-5, cross-entropy on four horizon heads (same labels as 5.1). Pretrained once, then **frozen during RL** (5.4).
- **Stop rule:** a linear probe trained on the **same 25 features** is compared by validation macro-F1 at 120 steps; the embeddings must win by >= 0.01, otherwise E3 is reported as "no gain".
- **Inference:** one 64x25 window forward, CPU about 2-10 ms (estimate, UNVERIFIED until profiled). Embeddings are precomputed in the replay store for research; live serving runs the encoder once per step on a rolling window only if the active model needs it.

### 5.3 News branch (FinBERT, offline; Stretch 2)
- **Input:** headline text (<= 64 tokens used; truncation 128). **Output:** (p_pos, p_neg, p_neu) -> score = p_pos - p_neg in [-1,1], cached per `news_id`.
- **No fine-tuning in v1** (pretrained, frozen). Optional: Financial PhraseBank accuracy check (sanity only).
- **Licence:** FinBERT is CC BY-NC-SA 4.0 (VERIFIED); fine for a student/research project, not for commercial use; keep the licence notice and share-alike in mind for any adapted weights.
- **Per-step features at t** (only items with `published_at + 60 s <= t`): `decayed_score = sum(score_i * 0.5^((t-t_i)/30min))`, `count_30m`, `minutes_since_last` (capped 240), `has_news` flag, `max_abs_score_30m` -> 5-d news vector `s_n` (standardised on train).
- **Cost:** about 1.4 M headlines on CPU at about 20-50 headlines/s = 8-20 hours (speed UNVERIFIED); use a **subsample** (for example 150 k headlines) or a free GPU; cache in parquet.
- **Live use:** lookup only (no FinBERT at runtime). On PATH A the news branch is **disabled in the app by default** (3.7).

### 5.4 Fusion network and RL observation
- **Offline-computed state.** The encoder (5.2), LightGBM heads (5.1) and news features (5.3) are computed offline and stored per step; the **RL observation is the flat 89-d vector** `concat(s_m 64, s_s 12, s_n 5, s_p 8)`. Private state `s_p` = [inventory/Zmax, cash_ratio, open-volume fractions (bid L1, L2, ask L1, L2), unrealised P&L / scale, time-left fraction]. IMM's queue-position state is **dropped** (no queue in a dealer), and the reference price is plain mid (IMM's stable `p_ref` has no meaning in the dealer app).
- **Fusion MLP** (89 -> 256 -> 128, LayerNorm + GELU) is part of the actor and critic networks. Actor and critics use **separate copies** (critic gradients only), as in SB3 `share_features_extractor=False`. The encoder is frozen during RL, so the replay buffer stores 89-d vectors only (end-to-end training on 64x25 windows would put about 6.4 KB per observation in the buffer).
- **Modality masking:** during training, with p=0.1 each, the signals or news blocks are replaced by a **learned mask token** plus a mask-flag input (zeros are a valid probability vector and would hide the missing state), so that toggling news at serve time is less out-of-distribution.

### 5.5 Policy: SAC with behaviour cloning (and TD3 for the IMM-lite baseline)
**Action (4-d in [-1,1]) decoded in basis points of mid, not ticks:** mid offset in [-2, +2] bp; full spread in [max(1 tick, 0.5 bp), 10 bp]; bid and ask size splits between L1 and L2; level 2 is one tick or 0.5 bp further than level 1, whichever is larger. (Repo defaults were tick-based: on BTCUSDT 1 tick = about 0.37 bp, so a tick-based action can only quote 0.04-0.3 bp and earns no edge; ticks also do not transfer across BTC/ETH/SOL.) Prices are `bid_L1 = mid + off - hs`, `ask_L1 = mid + off + hs`.

**Units and scales (per instrument, normalised):** `Zmax` = the instrument's inventory cap; threshold `Z_thr = 0.4 Zmax`; `total_volume_per_side = 0.2 Zmax`. Reward is in bp of a fixed reference notional `N_ref` (for example 100k VUSD): `r = 1e4 * (dMTM - penalties) / N_ref`. (Repo defaults total_volume 20, max_inventory 100, threshold 40, eta 1e-3, pnl_scale 50 were set for synthetic units.)

**Reward (ours; corrects IMM Eq. 3):** `r_t = [cash_t + z_{t+1} m_{t+1} - z_t m_t] - F_t - eta * |z| * 1(|z| > Z_thr) - kappa * Q_t`, where `cash_t` is the signed fill cash flow, `F_t` fees, and `Q_t` a **quote-churn** penalty (replaces IMM's cancellation cost, whose queue-loss rationale does not exist in a dealer; here it is justified by UI flicker and stale-quote rejects). This is exactly what `MarketMakingEnv` already computes as delta_MTM (VERIFIED in code); the repo changes are the churn rename and bp scaling. IMM's transaction bonus `beta * sum(p v)` (Eq. 5) is omitted (beta=0) because there is no exchange rebate. (Paper symbols differ: in IMM `C_t` is the bonus and `C` the inventory threshold; we use `Z_thr`.)

**Hyperparameters (coherent with the repo):**
- **SAC:** lr 3e-4, gamma 0.99, tau 0.005, batch 256, buffer 200k (500k if validation reward is still improving), nets 256x256, learning_starts 5,000, automatic entropy target -4, update-to-data 1, **200k steps per run**.
- **TD3:** same nets, policy noise 0.2, noise clip 0.5, delay 2, exploration noise 0.1.
- **BC (new, custom trainer):** SB3 SAC's actor loss is internal, so BC needs a **custom `ActorCriticTrainer`** (own SAC/TD3 loop in PyTorch, about 300 lines; SB3 kept only for the SAC-no-BC baseline). Actor loss = `-Q(s, pi(s)) / mean|Q| + lambda_t * ||pi(s) - a_E(s)||^2` with `lambda_t = 2.5` decayed linearly to 0 by 30% of steps (TD3+BC-style normalisation, so the weight does not depend on reward units). **Single schedule, no separate warm start.**
- **Expert action `a_E(s)`:** compute the LTIIC (a,b,c,d) quote prices from (mid, z, y_hat); set `m* = (ask+bid)/2 - mid`, `delta* = ask - bid`; size splits = 0.7 on L1 for the side the expert favours else 0.5; clip to [-1,1]. State plainly: this labels **replay states on the fly** (a DAgger-like variant); IMM's Eq. 9 samples Q-updates from both the replay buffer and a separate expert dataset `D_E` and applies BC on `D_E` states. We also add an optional expert-rollout buffer (10% of each batch). IMM's `y_hat` is in {-1,0,1}; we use `y_hat in {-1,0,1}` from the 1-min signal with threshold 0.55 for the expert, and the continuous `P_up - P_down` only inside the state.

**Episodes and data handling:**
- Episodes are **3,600 steps (30 min)** from random starts inside a day, with **>= 1,500 steps warm-up** before the start (features only, no trading; 10-min vol needs 1,200 steps). Episodes may not cross a `gap_flag`, a day boundary or a split boundary. (IMM used 1.5 h = 10,800 steps; the repo uses 20 min.)
- **Fill modes:** every E-row is run under both `snapshot_approx` (optimistic) and `conservative` (fill only on trades strictly through the price) and both are reported.
- **Signals and encoder are trained once (seed 0) and fixed** for all RL seeds. RL seeds 0..N.

**Experiment ladder (one-factor changes from a defined baseline; each variant gets the same tuning budget, N Optuna/grid trials on validation):**
| ID | Model | Change vs E1 | Hypothesis |
|---|---|---|---|
| E0 | FOIC, LIIC, LTIIC (+ existing HEURISTIC and Avellaneda-Stoikov) | rules | floor |
| E1 | **IMM-lite**: TD3 + BC (LTIIC expert), LightGBM signals, TCN encoder without attention, mid reference, L1+trades, snapshot fills | baseline | reference (NOT an IMM replica: no TCSA, stable p_ref, queue state, 5-level LOB) |
| E1a | E1 without BC (RL only) | - imitation | isolates imitation |
| E1b | E1 without signals | - signals | isolates signals |
| E2 | E1 + unmatched news | + placebo news | control on PATH A; real claim only with matched news |
| E3 | E1 + feature-axis MHA (5.2) | encoder | maybe helps |
| E3b | E1 with Transformer time-pooled encoder | encoder | maybe |
| E4 | E1 with SAC + BC instead of TD3 + BC | algorithm | more stable |
| E5 | E3 + E4 (+ news only if matched) | combined | best or not |
Twin runs (no-news versions) exist only for the models that are deployed, listed explicitly (for example "E5-nonews"). Training budget: 200k steps/run; the encoder is pretrained once and frozen (only E3/E3b train it); **3 seeds in Stretch 2, 5 seeds only for E1 vs E5**; measured steps/s from a 10-minute benchmark must be recorded before committing (at about 1-2k env steps/s on CPU 1M steps would be 8-16 h per run, over 200 h total, which is why 200k steps is the budget).

**Metrics** (defined once, used consistently): EPnL (episode P&L); **MAP = sum_t |z_t| / sum_t 1(|z_t|>0)**; **RPT = (avg ask fill price - avg bid fill price) / mean market spread**; **PnLMAP = EPnL / MAP**; Sharpe = mean/std of **daily** P&L (no annualisation; stated); max drawdown; fill rate; inventory half-life; quote-update rate; IMM's adverse-selection ratio = fraction of fills followed by a one-tick adverse move of the touch within 10 steps. **Dealer-mode metrics (ours):** spread captured, inventory effect, mark-out at +10 s/1 m/5 m (6.7), user-flagged adverse selection.

**Statistics:** mean +/- std over seeds; **paired bootstrap over test days** (13 days, 10k resamples) reporting effect size with CI; Welch t-test exploratory only (few seeds, shared test days).

**Stop rules:** (a) an agent that beats E0 by a lot with a smooth equity curve => leakage suspect, run the leakage suite; (b) if E2..E5 do not beat E1 in validation, **stop and report the negative result** (valid per the chat); (c) abort a run when validation reward has not improved for 20 evaluation rounds; (d) cap at the time budget in 13.

### 5.6 How the trained policy plugs into the live dealer engine
- **Training env vs dealer engine:** training uses "snapshot-approx" fills (the agent's passive quotes filled by historical trades). The live engine has **user flow** instead: every user order that crosses is filled, including large orders walking two levels, and there is no queue. A policy trained only on historical-trade fills lives in a different MDP (fill model, fill-size distribution, adverse selection). Plan:
  1. **Stretch 1 (v1):** use the SAC/TD3 policy as the *quote shaper* trained on the historical-fill env; accept and **log** the mismatch; judge by dealer-mode metrics.
  2. **Stretch 3 (v2):** train/finetune against a **synthetic dealer-flow simulator** (Poisson arrivals, log-normal sizes, a fraction of "informed" users). The informed users trade in the direction of the next 1-min return, i.e. they use the future **by construction**; evaluation in the same simulator is therefore circular and results depend on this assumption, which the paper must state.
- **Dealer-mode gate (go/no-go for live users):** the learned policy may quote live users only if, in the dealer-flow simulator (Poisson arrivals, log-normal sizes, 30% informed users with signal accuracy 55%, 10 seeds, test days only), it (i) has mean daily spread-adjusted P&L >= the tuned LTIIC rule, (ii) has max drawdown <= 1.25x LTIIC, (iii) has a fallback rate < 1%. Otherwise **the app ships with the rule quoter and the learned model remains a research result**.
- **Same constraints in training and serving:** the risk layer (6.6/6.9: one-sided quoting, soft limits, cash caps, clipping) is applied inside the training env through the shared `QuoteBuilder`, so the policy learns under the executed-quote constraints.
- **Interface:** `Policy.act(state: np.ndarray[89]) -> np.ndarray[4]` deterministic (mean action) for serving; `QuoteBuilder.build(action, market_row, inventory, limits) -> RawQuote`. The same `QuoteBuilder` runs in the env and the live engine (shared code in `market_maker`).
- **Latency:** as 4.3 (precomputed offline, actor one step ahead, 100 ms budget, 150 ms timeout, fallback to previous quote re-anchored or the rule quoter). Speeds > 5x always use the rule quoter and are flagged on the Admin page.
- **Versioning:** `model_versions` row (id, kind, path, feature_hash, metrics JSON, `news_matched`, status: staged/active/retired). Activation is atomic at a step boundary; the old version is retained for rollback. Policy changes **never** mutate an already-published quote.

### 5.7 Rule experts (new, small)
- **FOIC(d):** bid at the current best bid, ask at the current best ask, no quote on the side that would breach `|z| > d` (IMM definition; a fixed "mid +/- k ticks" rule would be wrong).
- **LTIIC(a,b,c,d):** `ask = m + a + b*z + c*y_hat`, `bid = m - a + b*z + c*y_hat` for `|z| <= d`; for `z >= d` only ask, for `z <= -d` only bid; `y_hat in {-1,0,1}` from the 1-min signal (threshold 0.55).
- **LIIC = LTIIC with c = 0** (inventory-only skew; used in the MVP because it needs no signals).
- **Tuning:** grid search of (a,b,c,d) on **VALIDATION** days of the snapshot env maximising **PnLMAP** (as in the paper), then frozen. Selecting by raw P&L would reward inventory accumulation. The same parameters are the **app fallback** (the dealer-flow simulator that could re-tune them exists only in Stretch 3).

### 5.8 News toggle and twin models
Each deployed news variant has a no-news twin. The Admin toggle switches the active model between twins, and only if `news_matched=true`; if the twin does not exist the rule quoter is used. Twins are listed explicitly in the ladder; they are not free.

---

## 6. Trading engine

### 6.1 Entities
Instrument (tick size, lot size, min/max order qty, price decimals); Quote version; Order; Fill; Account (user cash); House accounts (AI cash, AI inventory per instrument, capital, fees); Ledger journals and entries; Replay run and day.

### 6.2 Quote lifecycle and versioning
- `quote_id` = monotonic version per instrument (`BTC-000123456`). Fields: `instrument_id, version, replay_ts_ms, valid_until, bids[2](px, qty), asks[2](px, qty), mid_ref, source (model|rule|fallback), model_version_id, raw_quote_json, risk_adjustments_json, status (live|superseded|expired|halted), quote_hash`.
- A new version is built every step; identical versions are **not** persisted separately (persistence rule in 4.1a). The engine keeps a ring buffer of the last 600 versions in memory; **`ref_px` for an order is looked up server-side by version id from this buffer, never trusted from the client**. If the version is not in the buffer the order is rejected `STALE_QUOTE`.
- **Remaining quantity per level** is engine state (`remaining_qty`), reset on every new version; a fill reduces the corresponding level of the live version; **filled quantity is not restored until the next version**, whose sizes are recomputed from inventory/budget first, so sizes never overshoot capacity.
- **Expiry in wall time.** The version shown to a user has a lifetime of `min(2 steps replay, 1500 ms wall)`; the UI countdown uses wall time. Orders whose seen version is older than **1,500 ms wall** are rejected `STALE_QUOTE`; younger ones are evaluated against the live version under the tolerance rule (6.3). Trader sessions are limited to speed <= 5x, so a human can always act within the window.
- Per-step full decisions are archived to Parquet per day for research (172,800 rows/day/instrument); the DB keeps `decisions` only for fills, for 1-in-20 sampled non-fill steps and for all fallbacks (`decisions.features` is nullable).

### 6.3 Market orders
Input: side, qty, `quote_version` seen by the user, `tolerance_bp` (default 25 bp = 0.25% in the UI; admin max 100 bp).
1. Resolve the **live** version `Q` (the version for the latest loaded market row, 4.3). If the instrument is halted/paused/stale/closed -> reject `MARKET_UNAVAILABLE` / `MARKET_PAUSED` / `MARKET_HALTED`.
2. Validate: qty > 0 and a multiple of lot (quantities ROUND_DOWN to lot); <= `max_order_qty`/notional; **buy requires `cash >= qty * worst_allowed_px * (1+fee)`** (the worst price allowed by tolerance); **sell requires `qty <= holdings - reserved_qty`**, else `INSUFFICIENT_HOLDINGS` (zero holdings: `NO_HOLDINGS`).
3. Walk the live book: buy consumes asks L1 then L2; sell consumes bids L1 then L2; `fill_qty_i = min(remaining_i, qty_left)`.
4. **Fill price is the live version's level price. No last-look and no price-improvement withholding.** (A `max(shown, live)` rule would be an asymmetric last-look: the dealer would pick the better of two quotes after seeing the order.) **Tolerance:** `ref_px` = the best price of that side in the version the user saw; a level is usable only if it is not worse for the user than `ref_px` by more than the tolerance. Stale-screen abuse is limited by the 1,500 ms age limit and the tolerance.
5. **Rounding:** prices are quantised to the tick with **bids ROUND_DOWN and asks ROUND_UP** (rounding never favours the user); quantities ROUND_DOWN to lot; fee `quantize(1e-8, ROUND_HALF_EVEN)` per fill; the stored rounded values are the ones used everywhere. After rounding re-check `ask1 - bid1 >= min_spread_ticks` and that L2 is strictly beyond L1 by >= 1 tick.
6. The remainder after the book or tolerance is **cancelled** (market orders never rest). Status: `filled`, `partly_filled` (rest cancelled with reason), `rejected` (zero fill).
7. **Re-check inside the fill transaction:** `HOUSE:CASH - cost >= Kmin_hard >= 0` (the AI pays `q*bid` for a user sell; the user, not the AI, pays the fee) and `Z + q <= Zmax_hard` / `Z - q >= 0`; otherwise fill the affordable part and cancel the rest with `NO_LIQUIDITY`. DB `CHECK (balance >= 0)` on house cash, user cash, holdings and inventory.
8. Post in one transaction (4.1a): `engine_events`, order, fills (with `quote_hash`, `fill_levels`), ledger journals and entries, projections (user cash, holdings, house inventory), quote level remaining, explanation.

### 6.4 Limit orders
- Buy limit at `P` is executable when `live best ask <= P` -> fills against asks at prices <= P. Sell limit at `P` symmetric (`best bid >= P`).
- **Marketable on submission:** fill immediately at the **live price**, with cap `min(limit, tolerance)`; the remainder rests (time in force: good till the end of the replay day; expires at day end, status `expired`).
- **Not marketable:** rests; evaluated at **every new quote version before queued market orders, ordered by `engine_seq`, and capped by level `remaining_qty`**. Fill price = the **AI's quote price at that moment**, not the user's limit (the user gets the better price).
- **The dealer is never obliged to improve a quote to meet a resting limit.** Microcopy: "Your limit order waits until our price reaches it. It may never fill."
- **Reservation:** buy limit reserves `qty*P*(1+fee)` cash, released pro rata on partial fills (for example P=100.02, filled at 100.00: the difference 0.02*q is released) and to zero on cancel/expire; sell limit reserves holdings (`holdings.reserved_qty`). Modify = cancel + replace (new order id, new `engine_seq`, loses priority). Cancel/modify are idempotent and race against fills by `engine_seq`.
- Partial fills occur when level sizes are smaller than the order.

### 6.5 Fees and tolerances
**[SUPERSEDED: Bybit-only now]** User fee: `fee_bp` default 0 (v1), admin setting 0-10 bp, so the fee-income line in P&L attribution is testable. The user fee is **house income**. The AI **restock fee** `restock_fee_bp` (default 3 bp, assumed taker cost; a placeholder to calibrate) is a house cost. Tick/lot per instrument (for example BTC tick 0.1, lot 0.001 per Binance futures filters - UNVERIFIED, read from `exchangeInfo`). Rounding rules in 6.3 step 5.

### 6.6 Inventory and budget logic
Definitions: `Z` AI inventory (units), `Zmax`, `Zmin >= 0` (the AI never shorts in v1), cash `K`, `Kmin`.
- **Opening inventory = a restock.** The admin funds `capital0` (for example 1,000,000 VUSD); `opening_inventory_pct` (default 30%) is bought from the replayed market at **market ask x (1 + restock_fee)** like any restock. Cash goes out and inventory is booked at that full cost; the cost above mid appears as the named decomposition line `OpeningInventoryCost` (it is **not** a capital-to-inventory transfer and not hidden).
- **User buys** -> AI inventory decreases by qty, AI cash increases by `qty x px`. **User sells** -> inventory increases, cash decreases. Moving-average cost is updated on every inventory purchase: `new_avg = (Z*avg + q*p)/(Z+q)`; reset when `Z = 0`.
- **Hard caps (the sizes themselves respect them):** `bid_size_total = min(taper_bid(Z), Zmax - Z)`, `ask_size_total = min(taper_ask(Z), Z - Zmin)`; L1+L2 sums respect the cap; re-checked at fill time (6.3 step 7). (A taper alone is not a cap: with Zmax=1000 and Z=700, a bid of 500 filled would give Z=1200.)
- **Price first, size second (so users are never stuck):** as `Z` rises, **skew** the reservation price `r = m - gamma*Z` (bid moves down, ask moves down); keep a **minimum bid size until `Zmax_hard`**. Only when truly zero does the ticket show "Selling is paused by the market maker, your holdings are safe", logged as `NO_LIQUIDITY`, with an admin alert "users cannot sell". Similarly below `Zmin` the ask size goes to 0 and the **bid is raised** (skew) so users are encouraged to sell to us. Skew is bounded by `max_skew_bp`.
- **Soft limits:** between `0.7 Zmax` and `Zmax` bid size scales down linearly (to the minimum bid size, not to 0); between `Zmin` and `1.3 Zmin` ask size scales down.
- **Cash:** bid size capped by `max_qty_by_cash = (K - Kmin) / bid_px` (the user pays the fee).
- **Restock** (below target or zero stock): the engine "buys from the replayed market" at **market best ask x (1 + restock_fee)** for `restock_lot = clip(target - Z)`, at most once per 60 s replay, only if `K - cost >= Kmin + reserve_for_bids`. Own audit event `RESTOCK`. **De-stock** (symmetric): when `Z > Zmax_soft`, sell at **market bid x (1 - fee)** with the same cooldown and its own audit event `DESTOCK`.
- **Restock-aware spread floor:** because each restocked unit costs more than mid by the restock fee plus the market half-spread, the risk layer applies `min_half_spread >= restock_fee_bp + market_half_spread_bp + margin` **while restock is enabled and stock is below target** (otherwise restock loops bleed money while "spread is revenue" is displayed). The floor is an admin-editable setting and shows as a `risk_adjustment`. Admin P&L shows a "restock-adjusted spread".
- **Capital top-up:** Admin "Add capital" posts `DEPOSIT` (Dr `HOUSE:CASH`, Cr `HOUSE:CAPITAL`); not profit; P&L subtracts net deposits.
- **Daily loss limit:** `daily_pnl = equity_now - equity_at_session_open - deposits_today`, with "session" = the replay day (not the wall day), threshold `max_daily_loss = 2% of capital_at_session_open`; checked every step after fills; breach sets `HALTED_RISK`, stops quoting, writes an alert. Resume requires either a **new limit (audited)** or the next session (otherwise it would re-halt immediately). Seam adjustments (6.12) are excluded.

### 6.7 Accounting formulas with worked numbers
Notation: for each trade `i`: side from the user's view, price `p_i`, qty `q_i`, **`m_i` = the mid of the market row the quote version was built on (`mid_ref`)** (the same series as valuation, so the identity is exact), user fee `f_i`.
- **Spread earned:** user buys -> `q_i (p_i - m_i)`; user sells -> `q_i (m_i - p_i)`. **It can be negative** (when the AI raises its bid above mid to attract sellers, 6.6); negative values are labelled "price paid to rebalance".
- **Inventory valuation:** `V_t = Z_t x m_t` (mark-to-mid).
- **Inventory effect:** `Z_{t-1} (m_t - m_{t-1})` summed per step, **excluding session seams** (6.12).
- **Total P&L:** `(K_t + V_t) - (K_0 + V_0) - net_deposits` (equity change, excluding deposits).
- **Decomposition (exact):**
  `Total = Spread + InventoryEffect + UserFeeIncome - RestockCost - OpeningInventoryCost - Rounding + SeamAdjustment`
  where `RestockCost = q*(ask_mkt*(1+fee_r) - m)` (the restock fee is included **once**, inside this line; it is not also a "fees paid" line), `DestockCost` is analogous (`q*(m - bid_mkt*(1-fee_r))`) and is added to the cost lines, and `Rounding` is a tracked residual asserted |x| < 1e-6. User fees are **income** (+), not cost.
- **Accounting (average-cost) view** and the attribution view reconcile every minute (tolerance 1e-6):
  `realised(avg-cost) + unrealised(avg-cost at mid) = Spread + InventoryEffect + UserFeeIncome - RestockCost - OpeningInventoryCost` (+ seam, rounding). Restock cost is **inside the average cost**, not an extra expense account. The P&L page has an `unexplained` row that must be 0.00.
- **Mark-out (dealer view):** `markout_h = s * q * (p_fill - m_{t+h})` with `s = +1` if the user bought and `-1` if the user sold; positive = dealer gain; `markout_0 = spread earned`. `m_{t+h}` is **null (not 0)** if the horizon crosses a day seam, a gap or a halt.

**Golden worked example ("golden test", Decimal arithmetic, G1-G3):**
- **t0 (opening purchase).** Cash `K0 = 100,000.00`, `Z = 0`, mid 100.00. Buy 500 units from the market at ask 100.01 with 3 bp fee: gross 50,005.00, fee 15.0015, total cost **50,020.0015** (avg cost 100.040003). `K = 49,979.9985`, `Z = 500`. Equity at mid = 49,979.9985 + 50,000.00 = 99,979.9985, so `OpeningInventoryCost = 500 x (100.01 x 1.0003 - 100.00) = 20.0015`.
- **t1 (mid 100.00, quotes 99.98 / 100.02).** User buys 100 at 100.02, proceeds 10,002.00. `K = 59,981.9985`, `Z = 400`. **Spread earned = 100 x (100.02 - 100.00) = 2.00.** Accounting view: cost out = 100 x 100.040003 = 10,004.0003, so realised = 10,002.00 - 10,004.0003 = **-2.0003**. Equity at mid = 59,981.9985 + 40,000.00 = 99,981.9985.
- **G1 (mid rises to 100.10).** `V = 400 x 100.10 = 40,040.00`; equity = 100,021.9985. Inventory effect = 400 x 0.10 = +40.00. **Total = +21.9985 = 2.00 + 40.00 - 20.0015** (fees 0). Accounting view: realised -2.0003 + unrealised 400 x (100.10 - 100.040003) = +23.9988 = 21.9985. The decomposition must match to 1e-8.
- **G2 (flat mid, stays 100.00).** Total = 2.00 - 20.0015 = **-18.0015**. Accounting: realised -2.0003 + unrealised 400 x (100.00 - 100.040003) = -16.0012 = -18.0015.
- **G3 (trade effect vs hold, the "-8.00" case, matching the caveat in 1.5).** Holding the 500 opening units untouched would have made 500 x 0.10 - 20.0015 = +29.9985. Trading made +21.9985. **Trade effect = 21.9985 - 29.9985 = -8.00 = +2.00 (spread) - 10.00 (the 100 units given up would have gained 0.10 each).** This is the Admin P&L "trade effect vs total" toggle (8.1).
- **G4 (adverse variant).** At t1 instead the user **sells** 100 at 99.98: `K = 49,979.9985 - 9,998.00 = 39,981.9985`, `Z = 600` (new avg cost = (500 x 100.040003 + 100 x 99.98) / 600 = 100.030003); spread +2.00; mid falls to 99.90: equity = 39,981.9985 + 59,940.00 = 99,921.9985; total **-78.0015 = 2.00 - 60.00 - 20.0015** (inventory effect = 600 x (-0.10)).
- Note: the restocked units themselves lose money in the flat-mid case (-0.0200 per unit sold at 100.02 vs cost 100.040003), which is exactly why the restock-aware spread floor exists (6.6).

### 6.8 Double-entry ledger
- **`ledger_accounts` table** (`id, code unique, owner_user_id null, instrument_id null, unit in ('VUSD','UNIT'), normal_side`) and `ledger_entries.account_id` as a foreign key (no free-text account names in entries). Chart of accounts (codes):
  - **VUSD:** `USER:<id>:CASH`, `USER:<id>:HOLDINGS_COST` (the user's cost basis), `USER:<id>:FEES_PAID`, `HOUSE:CASH`, `HOUSE:INVENTORY_VALUE:<instr>` (asset at moving-average cost), `HOUSE:CAPITAL` (equity), `HOUSE:TRADING_PNL` (realised vs cost), `HOUSE:FEES_INCOME`, `HOUSE:ROLLOVER_REVAL` and `SYSTEM:ROLLOVER_REVAL_USERS` (seam), `SYSTEM:USER_FUNDING` (contra-equity: the source of every user's virtual money).
  - **UNIT:** `USER:<id>:HOLDINGS:<instr>`, `HOUSE:INVENTORY_UNITS:<instr>`, `MARKET:UNITS:<instr>` (the replayed market as counterparty for restocks).
  - There is **no `HOUSE:RESTOCK_COST` account**: `RESTOCK_COST` and `SPREAD_EARNED` are attribution lines computed from stored fills, not ledger expense accounts.
- **Rule:** every journal has `sum(debits) = sum(credits)` **per unit class (VUSD and UNIT separately)**. `debit>=0 and credit>=0 and exactly one is non-zero` per entry. A **deferred constraint trigger** enforces this per `journal_id` (not only a cron job). `ledger_entries` is insert-only; corrections are reversing journals.
- **Cached projections:** `accounts.cash`, `holdings.qty/reserved_qty`, `house_inventory.qty/avg_cost` are cached projections updated in the same transaction; a per-minute and nightly job asserts `cache == SUM(ledger_entries)` per account, mismatch raises a **critical alert** and halts.
- **Journal: user 7 buys 100 at 100.02 (avg cost 100.040003, no fee).**
  - VUSD, house leg: **Dr `HOUSE:CASH` 10,002.0000; Dr `HOUSE:TRADING_PNL` 2.0003; Cr `HOUSE:INVENTORY_VALUE:BTC` 10,004.0003** (debits 10,004.0003 = credits 10,004.0003; a gain would be a credit to `TRADING_PNL`).
  - VUSD, user leg: **Dr `USER:7:HOLDINGS_COST` 10,002.0000; Cr `USER:7:CASH` 10,002.0000.**
  - UNIT: Dr `USER:7:HOLDINGS:BTC` 100 / Cr `HOUSE:INVENTORY_UNITS:BTC` 100.
  - User fee (if any): Dr `USER:7:FEES_PAID` fee / Cr `USER:7:CASH` fee on the user side; Dr `HOUSE:CASH` fee / **Cr `HOUSE:FEES_INCOME`** fee on the house side (income is credited).
- **Opening purchase / restock:** VUSD Dr `HOUSE:INVENTORY_VALUE:BTC` 50,020.0015 / Cr `HOUSE:CASH` 50,020.0015; UNIT Dr `HOUSE:INVENTORY_UNITS:BTC` 500 / Cr `MARKET:UNITS:BTC` 500.
- **Deposit:** Dr `HOUSE:CASH` / Cr `HOUSE:CAPITAL`.
- **User funding (sign-up 10,000 VUSD):** Dr `USER:i:CASH` / Cr `SYSTEM:USER_FUNDING`. **Reset:** post the reverse for the old balance, then re-fund; limited to 3/day. Property test: `sum(all cash accounts) + SYSTEM:USER_FUNDING + HOUSE:CAPITAL net of house P&L = 0` (so money is never created or destroyed unledgered).
- **Session close (seam):** 6.12.
- **Cost basis:** moving-average cost per instrument in `house_inventory.avg_cost`; reset when `Z=0`. Dashboard "spread earned" uses the mid reference (6.7); the "accounting view" and the "attribution view" are reconciled on the P&L page.

### 6.9 Risk limits and kill switch (admin-editable, stored in `risk_settings`, instrument NULL = global)
| Limit | Default | Behaviour |
|---|---|---|
| max_inventory / min_inventory (`Zmax`/`Zmin`) | per instrument | hard size caps and skew (6.6) |
| max_order_notional | 50,000 VUSD | reject `QTY_TOO_LARGE` |
| max_user_position_notional | 100,000 VUSD | reject |
| max_user_orders_per_min | 30 | reject `RATE_LIMITED` |
| max_distance_from_mid | 15 bp | quote prices clipped; this is **above** the action range (offset +/-2 bp, spread up to 10 bp, 5.5) and is intended only for fallback and manual overrides; if a model asks more, clip + log |
| min_spread_ticks / max_spread_ticks | 1 tick or 0.5 bp / 10 bp (bp-based) | clip |
| min_half_spread (restock-aware) | restock_fee_bp + market half-spread + margin while restocking | clip up (6.6) |
| max_skew_bp | 5 | bound the inventory skew |
| max_daily_loss | 2% of session-open capital | halt (6.6) |
| stale_data_ms | 2000 | no quoting; quotes `halted` |
| gap_halt | any gap flag | halt until data resumes |
| model_timeout_ms | 150 | fallback (4.3) |
| kill switch | admin | A command **in the same sequence** (6.10): orders with lower `engine_seq` complete fully in their own transaction; orders with higher `engine_seq` get `MARKET_HALTED`; no order is split. Resting limits stay open but cannot execute; resume re-validates them. Typed word HALT. |

### 6.10 Idempotency and concurrency
- Header `Idempotency-Key` (UUID) required on every mutating POST (orders, funds reset, admin capital/restock). Stored in `idempotency_keys(key, scope, user_id, request_hash, response jsonb)` with unique `(scope, user_id, key)`. A repeat with the **same body** returns the stored original response; the **same key with a different body** returns `409 IDEMPOTENCY_MISMATCH`.
- The engine sequencer assigns `engine_seq` (global, in-memory counter, 4.1a) to every command; DB unique on it. Concurrent orders from many users are serialised by the queue; fairness = arrival order at the engine.
- Optimistic UI: the confirm button is disabled after the first click until the response; server-side idempotency covers retries. `accounts.version` optimistic locking is dropped (single writer).
- **Restart rebuild:** 4.1a (read tables + `MAX(engine_seq)`, resume PAUSED).
- Commit stall, queue bounds and command deadlines: 4.1a.

### 6.11 Fallback and halting summary
Model slow/invalid -> previous quote re-anchored or rule quoter for that step (flag). Data stale/gap -> quote withdrawn. Exceeded daily loss, ledger/cache mismatch or admin kill -> halt. All produce `alerts` rows and appear in Admin Overview.

### 6.12 Session rollover (new)
Replay days come from a seeded permutation, so the mid can jump between days (for example 100.00 -> 140.00). Without handling, `Z_{t-1}(m_t - m_{t-1})` across the seam would book `400 x 40 = +16,000` of fake "inventory effect" and revalue every user holding. At each day end the engine:
1. Enters state **CLOSED**; cancels/expires open limit orders (`DAY` time in force).
2. Marks house inventory and user holdings at the last mid and posts a **`SESSION_CLOSE` journal** that rebases cost to the next day's opening mid; the difference goes to `HOUSE:ROLLOVER_REVAL` (house) and `SYSTEM:ROLLOVER_REVAL_USERS` (users). It is shown on the P&L page as "overnight gap (excluded)" (`SeamAdjustment`) and **excluded** from spread earned, inventory effect and the daily-loss check.
3. Excludes the seam from inventory-effect sums and from mark-outs (mark-out is null across a seam).
4. Users carry their holdings across the seam (default: cost basis rebased, so their displayed P&L resets at the open with the label "New day: P&L reset at open"). **Decision 16.2 #7:** carry (default) or flatten at close.

**Replay restart = new `run_id`:** the ledger is partitioned by run, user cash is re-funded through `SYSTEM:USER_FUNDING` (the reverse for the old balance, then the new), open orders are cancelled, and a new day-permutation seed is drawn. This also prevents users from re-trading a path they already saw within the same run.

---
## 7. Trader UI

### 7.1 Design system
- **Pattern-level conventions only.** Dense watchlist with live LTP and day change, depth panel, side-docked ticket, Orders/Holdings/Funds tabs, blue buy / red sell, an order-review step. **No logos, names, fonts, icon sets, copy text or colour hexes taken from Zerodha, Groww or others;** product name DealerDesk with its own logo; font Inter; icons `lucide-react` (already in the repo). Terms like "Kite", "Console", "MIS/CNC/NRML", "F&O" are not used. A checklist item in the hardening phase verifies this.
- **Colour tokens** (light default; dark is Stretch 3): bg `#FFFFFF / #0F1115`; surface `#F5F6F8 / #171A21`; border `#E3E6EB / #2A2F3A`; text `#14171F / #E8EAF0`; muted `#6B7280 / #9AA3B2`; **buy blue** `#2563EB / #4C8DFF`; **sell red** `#D92D20 / #FF6B5E`; positive `#12805C / #3DD598`; negative `#B42318 / #FF7A70`; warning `#B54708 / #F5A524`. Buy/sell are always paired with the words BUY/SELL and arrows (colour-blind safe). Contrast >= 4.5:1 checked by an automated axe test. "Buy blue / sell red" collides with semantic colours in the research dashboard, so tokens are defined **once** in a shared `tokens.css` used by both apps (and `chartTheme.js` colours are imported, not copied, or copied once with the source noted).
- **Type:** Inter (free, OFL) 14 px base; tabular numerals for all prices (`font-variant-numeric: tabular-nums`); sizes 12/14/16/20/28.
- **Spacing:** 4 px grid (4,8,12,16,24,32). Radius 8. Row height 40 (tables) / 48 (touch).
- **Permanent badge** in the top bar: `SIMULATION - VIRTUAL MONEY` (amber pill, never dismissible) plus footer line "Replayed historical data. Prices are not live."
- Number formats: price with instrument decimals; quantities with lot decimals; percentages 2 dp; VUSD with thousands separators.

### 7.2 Layout
Desktop >= 1200 px: top bar (logo, market status chip, replay clock "Day 3 - Session 2 - 10:42:31", funds, user menu) / left watchlist (280 px) / main panel / right order ticket (320 px). Tablet 768-1199: watchlist collapses to a drawer; ticket stays right. Mobile < 768: bottom tab bar (Watchlist, Orders, Holdings, Funds, Profile); ticket is a bottom sheet opened by BUY/SELL buttons (drag-to-close plus a close button); tables become card lists. Tested at 360, 768, 1024, 1440 px. The **admin app is desktop-first (>= 1024)** with a "best on desktop" notice.

### 7.3 Screens
Common states for every data screen: **loading** (skeleton rows, no spinner-only), **empty** (text + action), **error** (message + Retry + request id), **stale** (amber banner "Prices are delayed - trading paused" when `stale_ms>2000` or WS silent > 3 s), **offline** (red banner, ticket disabled). Ticket-disabled reasons are explicit: "Trading is paused by the market operator", "Market closed (session break)".

**S1 Sign up / Login**
```
+------------------------------+
| DealerDesk   [SIMULATION]    |
| Email    [______________]    |
| Password [______________] (eye)
| (sign-up only) Confirm password [____]
| (sign-up only) [x] Virtual money only. No real trading.
| [ Log in ]   Forgot? (disabled: "Ask your admin to reset", admin contact from config)
| New here? Create account     |
+------------------------------+
```
Validation: email RFC-lite; password >= 10 chars, not in a 1,000-common list, strength hints inline; sign-up shows "You receive 10,000 VUSD virtual funds" and requires the terms checkbox (and an invite code in demo mode). Lock for 15 min after 5 failed attempts with a progressive delay, never permanent ("Too many attempts. Try again in 14:32"). Errors never reveal whether the email exists ("Email or password is incorrect"). Enter submits. Disabled account: "Your account is disabled. Contact the operator." Idle 30 min: session-expiry modal that preserves the ticket state.

**S2 Watchlist** (left panel and mobile tab): rows `[symbol] [kind chip] [LTP] [chg %] [spread bp]` with a star toggle (persisted via `/watchlist`); sorting; search box (`/` focuses). **LTP = the last replayed market trade price (not our quote); change % is versus the session open.** Empty: "Add instruments with the star." LTP flashes green/red 300 ms on change (respect `prefers-reduced-motion`).

**S3 Instrument page**
```
BTC  Crypto perpetual (replay)        LTP 27,412.5  +0.84%
[1m][5m][15m]  candles + volume (Lightweight Charts)  Replay time (UTC)   [Show as table]
Day range 27,201-27,498   Market volume (replayed) 1,204   Session 2
+-- Our prices ---------------------+  Headlines (illustrative)  [Why am I seeing this?]
| Sell to us (bid) 27,412.3 x 0.40  |  09:14 [Positive 0.62] ...
|                  27,412.1 x 0.80  |  09:02 [Neutral 0.05]  ...
| Buy from us (ask) 27,412.7 x 0.40 |
|                  27,412.9 x 0.80  |  Recent trades (market)
+-----------------------------------+
Prices updated 0.4 s ago        [ BUY ]  [ SELL ]
```
- Depth shows only the 2+2 **AI quote levels**, titled "Our prices" (not "market depth"); the quote age pill reads "Prices updated 0.4 s ago" and never reveals the quote source (model/rule/fallback).
- **Chart data rule (no future leakage).** Candles are built server-side by the engine from the same 500 ms mid/trade stream the dealer consumed, only for `ts <= replay_clock`. The current (open) candle is a partial bar updated from the `candle` WS message and flagged `partial:true`. `GET /market/{sym}/candles?tf&limit&before_ts` clamps `to=replay_clock` server-side; the client never supplies an upper bound. Headlines: `GET /news/{sym}` returns only items with `shown_at_replay_ts <= replay_clock` (the 60 s safety delay included). On replay restart/jump the client discards chart state and refetches. Backfill history before day 1 is allowed only if it is earlier than the first replay timestamp. Candles are mid-based OHLC; volume is replayed market volume labelled "Market volume (replayed)", not our fills; the x-axis shows `display_ts` labelled "Replay time". **Automated test:** for 100 random clock values, assert `max(candle.ts)` and `max(news.shown_at)` are <= the clock.
- Headlines carry the mandatory label "Illustrative headline - not specific to this instrument" in PATH A, plus a sentiment tag (FinBERT label + score, tooltip "Automated score; may be wrong"). "Why am I seeing this?" opens a modal: the news is general finance/crypto news, not matched to the instrument.
- Chart has a text alternative ("Show as table" with the last 20 candles); depth rows are a real table.

**S4 Order ticket** (right panel / sheet)
Fields: tabs BUY | SELL; Quantity (stepper, lot size, max from limits and funds, `Max` button); Type: Market | Limit; Limit price (Limit only; tick-aligned); Price tolerance (market only: 0.1% / 0.25% / 0.5% / custom, default 0.25%); live estimate: "Est. average price", "Est. cost" (incl. fee), "Funds after". Button: `Review order`. Limits for validation come from `GET /instruments/{sym}/limits`.
Validation (inline, on blur and on submit): qty > 0 and multiple of lot; <= `max_order_qty`; buy: cost <= available funds (inline "Add funds? Reset account" link to S8); sell: qty <= available holdings (shown "You hold 0.50"; with zero holdings the SELL tab shows "You hold 0. Selling short is not available."); limit price within +/-20% of LTP else warn "far from market" (soft) and tick-aligned (hard); instrument open. Microcopy: "You are trading against our simulated dealer. Your order is filled from our displayed prices only." Limit microcopy: "Your limit order waits until our price reaches it. It may never fill." Time in force shown: "Good till the end of this replay day". Footer: "Quantities are fractional units of {asset}."

**S5 Order review** (modal)
```
Review BUY 0.50 BTC (Market)
Price shown at 27,412.7 (quote v1042, valid 0.8 s)
Worst acceptable price 27,481.3 (0.25%)
Est. cost 13,707.1  Fee 0.00  Funds after 6,292.9
[Cancel (Esc)]  [Confirm BUY (Enter)]
```
Countdown ring on quote validity (wall time). If expired the modal refreshes the quote and highlights changed numbers ("Price changed: 27,412.7 -> 27,413.1") and requires a second click; **at most two refreshes**, then "Prices are moving fast; try again" and return to the ticket. Confirm disables immediately and shows "Sending...". Result toast (8 s; persistent for rejected; `aria-live` polite for fills, assertive for rejects): "Filled 0.50 @ 27,412.74 avg" / "Partly filled 0.30 of 0.50 - rest cancelled: prices moved beyond your tolerance" / "Rejected: ...". Preview (`POST /orders/preview`) returns `quote_version` and `expires_at`.

**S6 Orders:** tabs Open | History; columns: time (replay), symbol, side, type, qty, filled, price/avg, status chip (open, partly filled, filled, cancelled, rejected, expired), reason, actions (Cancel; Modify for open limits - "Modify = cancel and replace; you lose your place in line", same validation as S4). Rejection reasons are mapped to friendly text from error codes (10.4). Rejected orders appear here (they are persisted). Empty: "No orders yet." Cursor pagination, 50/page.

**S7 Holdings:** symbol, qty (units), avg price, LTP, value, P&L and %, day change; total row; "Sell" shortcut. Empty: "You do not hold anything. Buy something from the watchlist." Footnote: "P&L uses the middle price, not what you would get when selling". After a day rollover the label "New day: P&L reset at open" appears (6.12).

**S8 Funds:** available, reserved (open buy limits), total equity, statement table (time, type [credit/trade/fee/reset], amount, balance); `Reset to 10,000 VUSD` (confirm; limited to 3 per day; ledgered through `SYSTEM:USER_FUNDING`).

**S9 Trade detail (Stretch 3; MVP shows an inline expandable order row):** instrument, side, qty, price, fee, replay time, status timeline (received -> validated -> filled), and the *user-safe* explanation: "You bought 0.50 at 27,412.74. The price was within your tolerance." It never shows the mid, spread earned or any AI field.

### 7.4 Keyboard, responsive, accessibility
Shortcuts: `B` buy, `S` sell (focus ticket), `/` search, `Esc` close/cancel, `Enter` confirm in review, `?` help overlay; **shortcuts are disabled while typing in inputs and can be turned off** (WCAG 2.1.4). Skip-to-content link; landmarks and labelled inputs; error summary at the top of forms with `aria-describedby`; focus trap in modals and focus returns to the trigger; 2 px focus ring; live-region announcements for fills; all colour cues duplicated by text and icons; touch targets >= 44 px; WCAG 2.2 AA target; reduced motion respected; i18n not in v1. Axe and Lighthouse run in CI through Playwright.

### 7.5 First-run and demo flow
- After signup: a 3-step coach-mark tour (Watchlist -> Our prices -> Order ticket) with Skip, replayable from `?`. The first screen opens on BTC with the ticket pre-filled to the smallest lot. Day-1 banner: "Prices are a replay of past data and our dealer is an AI. The spread is our fee for taking the other side."
- **Demo mode** (`DEMO_MODE=1`): seeded accounts `trader1..trader3` and `admin` created by `make seed` (passwords printed once to the console, never committed), replay auto-starts at 5x or lower, an optional **demo order bot** toggle in A10 places random small orders every 5-15 s so admin dashboards move, and a "Reset demo" button in A10 (typed confirm).
- **6-minute presenter script:** signup -> buy -> view detail -> admin overview -> open that trade's log -> change a risk limit -> HALT -> resume.
- Pre-seeded users only (no open registration) is an option that cuts about 3 days of auth work (16.2).

### 7.6 What the trader may NOT see (enforced, not just a list)
Trader API serializers are **separate Pydantic models, not shared with admin**, and expose only: public quote levels (two levels, sizes capped at `display_qty`), own orders/fills/holdings/funds, and own `fills.price/fee/qty`. **Never returned to traders:** `mid_at_fill`, `spread_earned`, `raw` quotes, `adjustments`, `model_version_id`, `source` (model/rule/fallback), house inventory (not inferable: remaining level quantity beyond the two levels is never shown), other users, `engine_seq`, any `decision` data, `replay_ts_ms` (only `display_ts`). **Contract tests:** serialize a fill as a trader and assert the forbidden keys are absent; assert `GET /admin/*` returns 403 for traders; assert a user cannot read another user's orders (IDOR).

---

## 8. Admin UI

### 8.1 Permissions, safety tiers, and layout
Permissions: role `admin` only, with a separate 30-minute admin idle timeout (banner) and a "who is logged in" chip. Layout: left nav, top bar with the HALT button always visible. Every table has CSV export (UTF-8, ISO-8601 replay and wall timestamps; Stretch 3). Pagination 50/page with cursor, default last 24 h of replay time, sticky filters in the URL, a "live tail" toggle for the log, and a "data as of" stamp on each screen. Auto-refresh: WebSocket for A1/A5 (or a 2 s poll in the MVP), 5 s poll for the others. When the engine is disconnected: "Engine disconnected - showing last data at HH:MM:SS".

**Action tiers** (every action writes `audit_log` with before/after JSON; audit rows link to the affected entity):
- **Tier 1** (one click + undo toast): acknowledge alert, flag a log row.
- **Tier 2** (confirm dialog + reason): switch quoter, activate model, toggle news, edit limits, add capital.
- **Tier 3** (typed word + reason, plus password step-up for kill/capital/reset): HALT, restart replay, reset funds, disable user, reset demo.
Semantics of HALT: stops new quoting and rejects new orders (`MARKET_HALTED`); open limit orders stay open but cannot fill; resume re-validates them. Limit edits: `Zmin < Zmax`, all > 0; a change of more than 50% needs a second typed word.

### 8.2 Screens
| # | Screen | Wireframe / widgets | Metrics (definition) | Controls and confirmations | Phase |
|---|---|---|---|---|---|
| A1 | **Overview** | wireframe below | Equity = cash + inventory x mid; P&L per 6.7 | HALT ALL (Tier 3) | MVP |
| A2 | **Inventory** | wireframe below | Utilisation = Z/Zmax; half-life of inventory (steps to halve) | Edit limits (reason), manual restock/destock (type quantity, confirm) | MVP |
| A3 | **Profit and loss** | Stacked bars: spread earned / inventory effect / user-fee income / restock and opening cost / seam (excluded) / total; by day, session, instrument, **run**; drawdown chart; table of trades; reconciliation panel (attribution vs ledger; `unexplained` must be 0.00); **"trade effect vs total" toggle** (trade effect = total minus hold-only P&L, as in G3) | Spread earned, inventory effect, fees, restock, max drawdown, Sharpe(daily, caveated), mark-out 10 s/1 m/5 m, restock-adjusted spread, adverse-selection ratio = -mark-out/spread | Export CSV | MVP |
| A4 | **Capital and budget** | wireframe below | Net deposits excluded from profit; runway = cash / avg buy notional per hour | Add capital (Tier 2): amount (>0, <= 10,000,000), reason (>= 10 chars), "This is a deposit, not profit", type amount to confirm; posts DEPOSIT | MVP |
| A5 | **Live quotes** | Current version per instrument: **raw vs final** side by side with differences highlighted (amber = trimmed by a rule, with the rule name), risk adjustments, source (model/rule/fallback), age, remaining qty per level, last 50 versions | Fallback rate, quote update rate | "Switch to rule-based quoter" (Tier 2), per-instrument pause/resume | Stretch 1 |
| A6 | **Risk** | Limits editor (6.9 table) with current values and defaults, breaches log, alerts list (severity info/warn/critical, ack) | Breach counts | Save limits (diff view + reason + confirm), acknowledge alert | MVP (minimal form) |
| A7 | **Model centre** | Model versions table (kind, features hash, val metrics, `news_matched`, status), active badge, inference latency p50/p95/p99, fallback counts, signal accuracy rolling; **reliability chart: x = predicted P(up) bin, y = observed frequency, diagonal reference, bin counts as bars** | Calibration of P(up) | Activate / rollback (Tier 2; applied at the next step) | Stretch 1 |
| A8 | **News monitor** | Latest headlines, FinBERT label/score, decayed score per instrument, "unmatched news" warning on PATH A, news toggle (locked when `news_matched=false`) | Coverage per hour | News on/off (switches to twin model, 5.8) | Stretch 2 |
| A9 | **Backtests** | List of `backtest_runs` E0-E5 with seeds, mean+/-std table, "Research dashboard" button, "run" button for a quick job | EPnL, MAP, RPT, PnLMAP, Sharpe | Run backtest (queued job, cancel) | Stretch 3 |
| A10 | **Replay control** | Speed 1/2/5/10/20x (>5x admin only, rule quoter), pause/resume, restart, jump to session, day-order seed, demo order bot toggle, reset demo | | Restart (Tier 3: "starts a new run, keeps old runs in the ledger") | MVP (minimal) |
| A11 | **Users** | Table: email, status, equity, trades, last seen; detail with orders; per-user informed-trading flag (6.9/11) | | Disable, reset funds, unlock (Tier 3/2; before the screen exists: `python -m app.cli`) | Stretch 3 |
| A12 | **Logs** | Transaction log (section 9) with filters (instrument, side, outcome, from/to, user, fallback, flagged, min P&L), search by order id, detail drawer (9.6), live tail | | Export, flag | MVP |
| A13 | **Audit** (read-only) | Append-only admin actions: who, when, what, before/after JSON, link to entity | | none | MVP (list only) |

**Decision D-UI-1 (research dashboard).** Keep `frontend/` as the *research* app on its own port (5173, read-only, backtest artifacts, bound to 127.0.0.1, never exposed to traders). Admin A9 embeds it through a "Research dashboard" button opening it in a new tab with `?run={run_id}`. Do not copy its components; share only the colour tokens. Mapping: research Overview/Compare -> A9; Training/Signals -> A7 deep link; Replay/PnL/Risk/Behavior stay research-only (they describe backtests, not the live dealer; A1-A3 show the live dealer). The admin nav has a "Research (backtests)" item. Accepted risk: two toolchains (TypeScript new app, JSX old). If time is short, fall back to JSX and Recharts everywhere, with Lightweight Charts for the trader chart only.

**A1 Overview**
```
[LIVE|PAUSED|HALTED] Day 3 S2 10:42:31  speed 1x  quoter: RULE LIIC (or MODEL v7)   [HALT ALL]
Equity 1,004,210 | Total P&L +4,210 | Today +312 | Inventory 8.2 BTC (64% of max) | Cash 412k | Alerts 2
[Equity curve]        [Inventory vs Zmin/Zmax band]     [Spread captured / hour]
Live decisions feed:  10:42:31 SOLD 0.30 BTC to u_17 @27,412.9 spread +1.2 [open]
```
**A2 Inventory**
```
BTC  8.20 units  value 224,800  avg cost 27,380  [====|-----o----] Zmin 2 .. Zmax 12
Time in zone histogram | Restock/destock history (time, qty, price, cost) | [Edit limits] [Manual restock]
```
**A4 Capital**
```
Cash 412,000 | Reserved 0 | Contributed 1,000,000 | Runway 6.3 h   [Add capital]
Add capital dialog: amount (>0, <= 10,000,000), reason (required, >= 10 chars), "This is a deposit, not profit", type amount to confirm
```
(Example numbers are illustrative.) Each screen inherits the common states of 7.3 plus the "engine disconnected" state.

---

## 9. Transaction explanation log

### 9.1 Honesty rules
Written by **deterministic templates** from stored numbers; no LLM, so every sentence is reproducible and testable. Plain language for admins; no jargon without a gloss.
(a) Every sentence is one of three types, visually tagged in the UI: **FACT** (stored number: prices, sizes, fills, balances), **RULE** (deterministic check with its numbers: "inventory 82% of limit, so our buy size was cut from 0.80 to 0.40 by rule R3"), **MODEL OUTPUT** (what the network emitted, with the caveat chip "Model output - not an explanation").
(b) The log **never states a causal reason for a model action**. Forbidden in templates unless backed by a stored counterfactual: "because the model thought/wanted/decided". Permitted: "The model's output was X; the rule layer then did Y."
(c) Why-the-order-filled is always a FACT/RULE reason (the order price was inside our quote; the tolerance held), never a model claim.
(d) The effect of news is shown only when a stored what-if exists (`counterfactual.status=done`), else "News effect: not computed"; and only for `news_matched=true` models (otherwise "News feature: unmatched placeholder headlines, not used").
(e) A **lint test** fails the build if a template contains a model-attribution verb outside the MODEL OUTPUT type.

### 9.2 Stored per decision/trade (never recomputed later)
`quote_id`/`quote_hash`, replay and wall timestamps, `replay_run_id`, model version, **feature snapshot** (the 89-d state), all model outputs (action, signal probabilities, news score), raw quote, adjusted quote, rule results (each limit: passed/trimmed/blocked with numbers), order, fills (level, qty, price), balances and inventory before/after, mid at fill, spread earned, mark-outs (filled by a background job at +10 s, +1 m, +5 m). **Storage rule:** the feature snapshot is stored for fills, for a 1-in-20 sample of non-fill decisions and for all fallbacks; the rest goes to the Parquet archive (`decisions.features` nullable). `user_alias` = `u_{id}` pseudonym by default; the email is visible to the admin only on the Users screen.

### 9.3 Template grammar
```
TRADE   := HEADLINE " " QUOTES-POSTED " " MARKET " " SIGNALS " " NEWS " " INVENTORY " " CHECKS " " FILL " " PROFIT [" " MARKOUT]
HEADLINE:= "[{replay_time} replay / {wall_time} local] {user_alias} {BOUGHT|SOLD} {qty} {sym} at {avg_px} ({market|limit}). We {SOLD|BOUGHT} from our stock, net inventory {inv_before} -> {inv_after}."   + OUTCOME badge (Filled / Partly / Rejected / Expired) on every log row
QUOTES-POSTED := "[RULE/MODEL] Our quotes were: sell at {ask1} x {aq1}, {ask2} x {aq2}; buy at {bid1} x {bq1}, {bid2} x {bq2}. Not taken: {untaken_levels}."
MARKET  := "[FACT] At the time the middle market price was {mid} with a gap of {spread_bp} between buyers and sellers."
SIGNALS := "[MODEL OUTPUT] The model's output was a {p_up_1m}% chance of a rise within 1 minute ({p_up_10s}% in 10 s, {p_up_5m}% in 5 min)." | "[FACT] Signal unavailable - rule quote used."
NEWS    := IF news_matched AND has_news AND counterfactual.done "[MODEL OUTPUT] The latest headline {mins} min ago scored {score} ({label}); without it we would have quoted {x} instead of {y}."
           ELSE IF NOT news_matched "[FACT] News feature: unmatched placeholder headlines, not used."  ELSE "[FACT] No recent news was used."
INVENTORY:= "[FACT] We held {inv} {sym} ({inv_pct}% of our {limit} limit) and {cash} cash."
CHECKS  := "[RULE] Risk checks: {passed|trimmed (rule, from, to)|blocked (rule)}."
FILL    := "[FACT] The order took {qty} from the {n}-th price level(s); {remaining} was {cancelled|left waiting}. Price was within tolerance ({tol})."
PROFIT  := "[FACT] Spread earned vs the middle price: {spread_earned}. After the trade we hold {inv_after}; fees {fee}."
MARKOUT := "[FACT] One minute later the middle price was {mid_1m}: we {gained|lost} {abs_markout_1m} so far." | "pending - replay has not reached +1 m"
```
Every number field has a unit and rounding rule; percentages 0 dp, prices instrument decimals. Missing inputs print an explicit phrase ("signal unavailable - rule quote used"), never blanks.

### 9.4 Non-trade records
- **Rejected:** "Order rejected: {friendly_reason}. Quote {id} was {state}. Nothing was traded." (codes 10.4). Rejections are persisted and shown in the log with an OUTCOME badge.
- **Unfilled / cancelled / expired limit:** "Limit buy at {px} waited {duration} and was {cancelled by user|expired}; our lowest sell price was {min_ask}."
- **Fallback quote:** "The model did not answer in time ({ms} ms); the rule-based quoter was used."
- **Halt events:** reason, who, balances at the time. **Rollover events:** the overnight-gap adjustment, excluded from spread/inventory effect.

### 9.5 Counterfactual and mark-out
- **Mark-out** per trade at 10 s/1 m/5 m: `markout_h = s * q * (p_fill - m_{t+h})` (6.7), stored in `trade_markouts`; null across seams/gaps/halts; aggregates feed A3.
- **Counterfactual "without news"** (Stretch 3; only for `news_matched=true` models): a worker job reruns the **decision** (not the market) at step t with `s_n = 0, has_news=0` through the no-news twin and stores the alternative quote and implied spread. It does not rerun the trade, and is labelled "what-if on quotes only". If it was not computed the log says "not computed".
- Storage: `decisions`, `explanations` (text + JSON of fields), Parquet per-step archive for research.

### 9.6 Admin detail drawer wireframe
```
Trade #88123  BOUGHT/SOLD from our side  [FACT]  [Copy link] [Flag]
Summary (plain text, 9.3)
[Timeline] 12:00:00.5 quote v1042 posted -> 12:00:01.1 order received -> 12:00:01.1 filled
[Quotes we posted]  table  side | level | price | size | taken?   (raw vs final, rule trims in amber)
[What was taken]    level, qty, price, fee, mid at fill, spread earned
[Checks]            rule | limit | value | result (passed/trimmed/blocked)  [RULE]
[Model output]      signals P(up) 10s/1m/2m/5m, news score, action vector, latency, model version  [MODEL OUTPUT]
[Money]             spread earned, inventory effect (so far), fee, net-so-far; cash and inventory before/after
[Mark-out]          10s | 1m | 5m  (pending until the clock passes)
[What-if]           without news: quote x vs y (status done/pending/not run), labelled quotes-only
[Raw JSON]          collapsed, for researchers
```
States: loading skeleton; mark-outs "pending - replay has not reached +5 m"; what-if "not computed"; a missing decision (fallback) shows the 9.4 fallback sentence; a restarted replay shows a "run #N" badge.

---

## 10. Backend

### 10.1 Database schema (PostgreSQL; PK `id bigserial` unless stated; `created_at timestamptz default now()`; money and quantities `numeric(24,8)`; ratios/scores `numeric(12,6)` or double precision; FK types follow the referenced PK)
| Table | Columns (type) | Keys / indexes |
|---|---|---|
| users | id, email citext unique, password_hash text, role enum(trader,admin), status enum(active,disabled,locked), failed_logins int, locked_until timestamptz, last_seen_at, approved bool | unique(email) |
| user_prefs | user_id pk, theme, default_tolerance_bp, default_tf | |
| watchlist | user_id, instrument_id, position | pk(user_id, instrument_id) |
| sessions | id, user_id, token_hash, csrf_secret, is_admin_session, last_seen, expires_at | idx(token_hash) |
| accounts | id, user_id fk, currency text='VUSD', cash, reserved | unique(user_id); check cash>=0 (cached projection of the ledger) |
| instruments | id, symbol unique, name, kind, tick, lot, price_dp, qty_dp, status | |
| holdings | user_id, instrument_id, qty, reserved_qty, avg_price | pk(user_id,instrument_id); check qty>=0 and qty-reserved_qty>=0 |
| replay_runs | id, started_at, seed, status, note | |
| replay_days | id, hist_date, order_idx, display_label, run_id | |
| engine_state | id=1, replay_run_id, replay_day_id, cursor_ms, speed, state, active_model_id, quoter_mode, kill_switch | single row |
| orders | id uuid pk, user_id, instrument_id, side, type, qty, limit_price null, tolerance_bp, status enum(received,open,partly_filled,filled,cancelled,rejected,expired), filled_qty, avg_px, reason_code, quote_version_seen, idempotency_key, engine_seq bigint unique, replay_run_id, wall_ts, replay_ts_ms, created_at | unique(user_id,idempotency_key); idx(user_id,created_at desc); partial idx(status) where status in ('open','partly_filled') |
| fills | id, order_id uuid fk, instrument_id, level int, qty, price, fee, mid_at_fill, quote_hash, fill_levels jsonb, spread_earned, replay_run_id, replay_ts_ms | idx(order_id), idx(replay_ts_ms) |
| quotes | id, instrument_id, first_version bigint, last_version bigint, replay_ts_ms, valid_until, mid_ref, source, model_version_id, raw jsonb, adjustments jsonb, quote_hash | unique(instrument_id, first_version); partitioned by replay day; persisted lazily (4.1a) |
| quote_levels | quote_id, side, level, price, size, filled_qty | pk(quote_id, side, level) (for "posted vs taken") |
| decisions | id, quote_id fk, features bytea/jsonb **null**, action real[], signals jsonb, news jsonb, latency_ms, fallback_reason null, replay_run_id | idx(quote_id); partitioned by replay day; retention: drop non-fill decisions older than 3 replay days |
| house_inventory | instrument_id pk, qty, avg_cost, updated_at | check qty>=0 |
| restock_events | id, instrument_id, kind(restock/destock/opening), qty, mkt_price, fee, cost, journal_id, replay_run_id | |
| ledger_accounts | id, code text unique, owner_user_id null, instrument_id null, unit text check in ('VUSD','UNIT'), normal_side | |
| ledger_journals | id, kind (TRADE, RESTOCK, DESTOCK, OPENING, DEPOSIT, FEE, FUNDING, RESET, SESSION_CLOSE, REVERSAL), ref_type, ref_id, replay_run_id, replay_ts_ms | |
| ledger_entries | id, journal_id fk, account_id fk, debit, credit, cost_amount null | check(debit>=0 and credit>=0 and (debit=0) <> (credit=0)); idx(journal_id), idx(account_id); deferred constraint trigger: balanced per journal and per unit class; insert-only |
| capital_events | id, admin_id, amount, reason, journal_id | |
| user_funds_resets | id, user_id, old_balance, new_balance, journal_id | |
| fee_schedule | id, instrument_id null, user_fee_bp, restock_fee_bp, valid_from | |
| news_items | id, published_at, headline, tickers text[], source, finbert_pos, finbert_neg, finbert_neu, score, news_matched, shown_at_replay_ts | idx(published_at); GIN idx(tickers) |
| risk_settings | instrument_id null, key, value jsonb, updated_by, updated_at | unique index (coalesce(instrument_id,0), key) |
| alerts | id, severity enum(info,warn,critical), kind, message, ack_by, ack_at | |
| audit_log | id, actor_id, action, before jsonb, after jsonb, ip, entity_ref | insert-only (revoke UPDATE/DELETE) |
| model_versions | id, kind, path, feature_hash, metrics jsonb, news_matched bool, status | |
| backtest_runs | id, experiment, variant, seed, metrics jsonb, run_ref | loaded by `scripts/import_experiments.py` |
| explanations | id, subject_type (fill, order, halt, fallback, rollover), subject_id, text, fields jsonb, counterfactual jsonb, explanation_error null, flagged bool, flag_note, flagged_by | idx(subject_type, subject_id) |
| trade_markouts | fill_id, horizon_s, mid_after null, markout null | pk(fill_id, horizon_s) |
| engine_events | seq pk (assigned by the engine), kind, payload jsonb, wall_ts | append-only audit/replay log; unique(seq) |
| idempotency_keys | key, scope, user_id, request_hash, response jsonb, created_at | unique(scope, user_id, key) |

`orders.created_at` and `wall_ts` both exist (the index refers to `created_at`). Cached projections (`accounts.cash`, `holdings`, `house_inventory`) are reconciled against `ledger_entries` (6.8). CI runs engine tests against Postgres as a service container, not SQLite; `test_alembic_upgrade_downgrade_roundtrip` is mandatory.

### 10.2 REST API (JSON; auth cookie; errors as `{ "error": {"code","message","request_id"} }`)
**Conventions.** Cursor pagination `?limit=50&cursor=<opaque>` returning `{items, next_cursor}` for orders, fills, logs, audit and the funds statement (max limit 200). Log filters: `from/to` (replay), `instrument`, `side`, `outcome`, `fallback`, `min_pnl`, `flagged`, `user`. HTTP codes: 400 `VALIDATION_ERROR`, 401, 403 `FORBIDDEN`/`CSRF_FAILED`, 404, **409 for business rejects raised by the engine before anything is persisted** (`MARKET_HALTED`, `STALE_QUOTE`), 422 only for schema errors, 429 `RATE_LIMITED` with `Retry-After`, 503 `ENGINE_BUSY`. **Orders rejected by risk checks are persisted and returned `200` with `status=rejected`** so they appear in Orders; 4xx is used only when nothing was persisted. An idempotent repeat returns the original body with 200. Snapshot endpoints include `as_of_seq`.

| Method + path | Purpose | Notes |
|---|---|---|
| POST /auth/register, /auth/login, /auth/logout, GET /auth/me, POST /auth/password | auth | rate-limited; CSRF on all non-GET including logout; session rotated on login |
| GET /instruments, GET /instruments/{sym}/limits | list; max_order_qty, lot, tick, min notional, trading status | for ticket validation |
| GET /replay/clock (alias /me/replay-status) | display day, session, display_ts, status running/paused/halted/closed, speed | public to logged-in users |
| GET /market/{sym} | snapshot: ltp, change, day range, 2+2 quote, version, `as_of_seq` | |
| GET /market/{sym}/candles?tf=1m&limit=300&before_ts | candles | upper bound clamped to the replay clock server-side |
| GET /market/{sym}/trades?limit=50 | replayed market prints <= clock | |
| GET /news/{sym} | headlines with `shown_at_replay_ts <= clock` (illustrative label) | |
| GET/PUT /watchlist | watchlist | |
| POST /orders/preview | estimate | body: sym, side, qty, type, limit_price?, tolerance_bp; returns `quote_version`, `expires_at` |
| POST /orders | place | header `Idempotency-Key`; explicit allow-list schema; `user_id` from session only |
| PATCH /orders/{id} (qty/price), DELETE /orders/{id} | modify = cancel and replace with a new `engine_seq`; cancel | `ORDER_NOT_CANCELLABLE` |
| GET /orders?status=, GET /orders/{id} (+ timeline), /holdings, /funds, /funds/statement?cursor=&type=, /trades/{id} | user data | |
| POST /funds/reset | reset | idempotent; 3/day |
| **Admin** (all require admin + CSRF; step-up password for kill/capital/reset) | | |
| GET /admin/overview, /admin/inventory, /admin/pnl?by=day, /admin/pnl/export.csv, /admin/risk, /admin/capital, /admin/capital/events, /admin/quotes/live (and ?instrument&limit=50), /admin/news, /admin/models, /admin/backtests, /admin/alerts, /admin/users, /admin/users/{id}, /admin/audit | reads | |
| GET /admin/logs?filters, GET /admin/logs/{fill_id}, GET /admin/trades/{id}/counterfactual, GET /admin/export/{table}.csv | logs and exports | |
| POST /admin/capital, /admin/kill, /admin/resume, /admin/restock, /admin/destock | money and halt | idempotent |
| PUT /admin/limits | risk limits (diff + reason) | |
| POST /admin/instruments/{id}/pause, /resume; POST /admin/quoter {mode:"model"\|"rule"}; PUT /admin/news/toggle {on}; POST /admin/models/{id}/activate | quoting controls | news toggle rejected when `news_matched=false` |
| POST /admin/backtests, POST /admin/backtests/{id}/cancel | backtest jobs | |
| POST /admin/replay {action,speed}, POST /admin/replay/jump | replay control | restart creates a new run |
| POST /admin/users/{id}/disable, /enable, /unlock, /reset | user management | |
| POST /admin/alerts/{id}/ack, POST /admin/logs/{fill_id}/flag {note} | tier-1 actions | |
| GET /healthz, /readyz | health | |

Example:
```
POST /orders   Idempotency-Key: 3f2c...
{ "symbol":"BTC","side":"BUY","type":"MARKET","qty":"0.50","quote_version":1042,"tolerance_bp":25 }
200 { "order_id":"...","status":"partly_filled","filled_qty":"0.30","avg_price":"27412.74",
      "reason_code":"TOLERANCE_EXCEEDED","fills":[{"level":1,"qty":"0.30","price":"27412.74"}] }
409 { "error": {"code":"MARKET_HALTED","message":"Trading is paused","request_id":"..."} }
```
(`engine_seq` is omitted from trader responses; it is admin-only.)

### 10.3 WebSocket contract
- **Auth:** the WS upgrade is authenticated by the session cookie; the `Origin` header is checked against an allowlist; the admin channel requires an admin session. Close codes: 4401 unauthenticated, 4403 forbidden, 4429 too many connections (max 3 per user).
- **Channels:** `/ws/market?symbols=BTC,ETH` (public prices; messages `quote` (which **includes the market row**, 4.3), `candle`, `news`, `clock`, `status`); `/ws/user` (`order_update`, `fill`, `funds`); `/ws/admin` (decision sampled at 1/s unless a fill occurred, alert, pnl_tick, inventory; in the MVP admin polls every 2 s instead).
- **Message envelope:** `{channel, seq, type, ts, data}`; `seq` is per (channel, user). Snapshot endpoints (`GET /market/{sym}`, `/orders?status=open`, `/funds`, `/admin/overview`) include `as_of_seq`. On a gap or reconnect the client refetches the snapshot, then discards messages with `seq <= as_of_seq`.
- **Resume:** `/ws/user` keeps a ring buffer of the last 500 messages per user; `?since=<seq>` replays them, else the client gets `{type:'resync'}`.
- **Liveness and backpressure:** server heartbeat every 5 s; the client shows a stale banner after 3 s of silence. Each connection has a bounded queue of 100; on overflow the server sends `resync` and conflates `/ws/market` quote messages (only the latest per symbol). Quotes at 2 Hz x N users is fine.

### 10.4 Error codes -> friendly text
`INVALID_QTY`, `QTY_TOO_LARGE`, `INSUFFICIENT_FUNDS`, `INSUFFICIENT_HOLDINGS`, `NO_HOLDINGS`, `PRICE_OUT_OF_RANGE`, `TOLERANCE_EXCEEDED`, `NO_LIQUIDITY` (level empty or dealer cannot afford it), `MARKET_PAUSED`, `MARKET_HALTED`, `KILL_SWITCH`, `MARKET_UNAVAILABLE` (stale or no live quote), `STALE_QUOTE`, `RATE_LIMITED`, `DUPLICATE_REQUEST` (returns original), `IDEMPOTENCY_MISMATCH`, `ORDER_NOT_CANCELLABLE`, `ENGINE_BUSY`, `CSRF_FAILED`, `ACCOUNT_LOCKED`, `FORBIDDEN`, `VALIDATION_ERROR`.

### 10.5 Auth and security
- Argon2id; session cookie httpOnly, SameSite=Lax, `Secure` set via env (set when TLS; some browsers reject Secure on plain `http://localhost`); **CSRF token signed and bound to the session, required on every non-GET request including logout**; session rotated on login (fixation); admin routes behind a role check **and** a separate admin session timeout (30 min) **and** password step-up for kill/capital/reset.
- **Rate limiting:** token bucket keyed by IP and user (slowapi or custom; in-memory is acceptable for one worker and resets on restart).
- **Registration** is not open to the internet: invite code or admin-approve flag (or pre-seeded users only); enumeration-safe responses. Account lock is 15 min with progressive delay, never permanent (avoids per-user DoS).
- **Mass-assignment guard:** the order create schema is an explicit allow-list (Pydantic rejects unknown fields); `user_id` always comes from the session. **IDOR:** every query filters by the session user.
- SQL via ORM only; secrets via env vars; CORS allowlist; security headers; logs scrubbed of cookies; **no feature vectors with PII are logged**; audit log for admin actions; dependency scanning (`pip-audit`, `npm audit`, free).
- Docker: non-root user, DB port not published to the host, secrets via `.env` (gitignored) with `.env.example`; **no default `postgres/postgres`**. Seed admin created by `python -m app.cli create-admin` with the password never in the repo.

### 10.6 Background jobs (in the `worker` container)
Mark-out filler (from the replay parquet by replay time), counterfactual runner (on demand, 30 s timeout), ledger balance check and cache-vs-ledger check (60 s), daily roll-over bookkeeping, CSV export builder, news stats, backup (`pg_dump` nightly to local disk). **Cut from MVP:** CSV export, backups job, counterfactual (Stretch 3).

### 10.7 Configuration, logging, observability
YAML + env (extends repo `config.py`). structlog JSON logs with `request_id`, `engine_seq`; optional Prometheus metrics (Stretch 3: step duration, inference ms, queue depth, order latency, fallback count, ledger imbalance gauge); simple `/healthz` and `/readyz`. Alerts shown in Admin (no paging in a student project).

---
## 11. Failure modes and mitigations
| Failure | Detection | Mitigation | Test |
|---|---|---|---|
| Strong one-way trend | inventory at limit + negative mark-out streak | hard size caps, skew, loss limit | replay a trending day; assert `Z <= Zmax` and `Z >= Zmin` always |
| Users cannot sell (dealer at cap or out of cash) | `NO_LIQUIDITY` count | price-first skew, minimum bid size until `Zmax_hard`, user message "Selling is paused...", admin alert | drive Z to the cap; assert a user can still sell at a worse price |
| Gaps / halts in data | `gap_flag`, `stale_ms` | withdraw quotes, halt | inject a 10 s gap; assert quotes `halted` |
| Day-seam price jump / replay restart | seam detector | rollover journal, seam excluded from P&L (6.12) | permuted days; assert spread/inventory effect unchanged by the seam |
| Late/absent news | `has_news=0` | learned mask token during training; news off by default on PATH A | no-news run equals twin |
| FinBERT misread | spot checks vs PhraseBank, sarcasm cases | news weight cap (max shift 2 bp), admin toggle (matched models only) | unit test on cap |
| Optimistic fills (research) | fill rate vs data trade count | `conservative` mode reported next to `snapshot_approx` | compare modes |
| Leakage (features, news, signals, charts) | placebo (shuffled news/labels), timestamp asserts, OOF check | stop rule 5.5; server-side clamp of charts and headlines to the replay clock | named tests 12.3 |
| Extreme actions | NaN/out-of-range, > max distance | clip + fallback | property test |
| Churning | quote update rate | quote-churn penalty, min hold of 2 steps | rate metric |
| Model crash/slow | latency timer | previous quote re-anchored or rule quoter | kill model thread test |
| Latency arbitrage inside a step | order accepted against an older version than the visible row | market row and quote in one message; engine holds orders until `v_k` exists (4.3) | order injected between row and quote is not filled at `v_{k-1}` |
| Stale-screen abuse | order carries an old version | 1,500 ms wall age limit, tolerance, server-side `ref_px` | stale version rejected `STALE_QUOTE` |
| User knows historical date | n/a | hide dates, shuffled days, display clock, order size caps, no `replay_ts_ms` in trader API | manual + e2e check no date in DOM/API |
| Informed trading exploiting the AI | mark-out by user | per-user size limit, user-level adverse-selection flag when the 20-trade mean dealer mark-out < -spread (admin-visible), widened spread for flagged users | simulated informed user in E2E |
| Wash/pattern exploitation (round trips, bots arbitraging skew) | repeated round trips | round trip costs the full spread, rate limit, no price improvement, bounded skew `max_skew_bp`, per-user daily round-trip counter | scripted loop |
| Double click | two POSTs | idempotency + disabled button | e2e |
| Concurrent orders on the last unit | race | single sequencer + in-transaction re-check | 100 parallel orders; no negative inventory or cash |
| Server crash mid-trade | restart | atomic transaction; recovery PAUSED | kill -9 inside the transaction; ledger balanced, no partial state |
| Admin error (wrong limit) | diff view | confirmation tiers, audit, settings rollback | |
| Account attack | failed logins | lock, rate limit, Argon2, CSRF | brute-force test |
| Ledger imbalance / cache drift | balance and cache-vs-ledger jobs | halt on non-zero, critical alert | tamper test |
| Money created by funding/reset | funding invariant | `SYSTEM:USER_FUNDING` account | property test (12.2) |
| **[SUPERSEDED: Bybit-only now]** Data-source change (Binance schema/unit) | schema checks | audit step 3.9 | schema test |

---

## 12. Testing strategy
12.1 **Unit**: `test_quote_levels_sum_to_total_volume`, `test_one_sided_quote_at_zmax`, `test_bid_size_never_exceeds_zmax_minus_z`, `test_market_buy_walks_two_levels`, `test_tolerance_blocks_second_level`, `test_partial_fill_remainder_cancelled`, `test_limit_fills_at_quote_price_not_limit`, `test_fill_at_live_price_no_last_look`, `test_restock_posts_balanced_journal`, `test_opening_purchase_is_restock`, `test_rounding_never_favours_user`, `test_user_can_sell_when_dealer_near_cap`, `test_golden_pnl_G1_21_9985`, `test_golden_flat_G2_minus_18_0015`, `test_golden_trade_effect_G3_minus_8`, `test_golden_adverse_G4_minus_78_0015`, `test_decimal_no_float`, `test_explanation_template_every_branch`.
12.2 **Property (Hypothesis)**: random order streams (partial fills, restocks, deposits, seams, resets) never create money (`sum(all cash accounts) + SYSTEM:USER_FUNDING + capital net of P&L = 0`); inventory never negative; every journal balanced per unit class; cash >= 0; `Total - (spread + inv + fee_income - restock - opening - rounding + seam) == 0`; idempotent replays give identical state; the engine is deterministic given seed + command log.
12.3 **Leakage**: `test_features_use_only_past` (perturb future data, features unchanged), `test_news_published_plus_delay`, `test_scaler_fit_on_train_only`, `test_split_gap_one_day`, `test_shuffled_labels_gives_chance`, `test_shuffled_news_no_gain` (placebo), `test_signal_confidence_train_vs_val`, `test_chart_and_news_not_after_clock` (100 random clock values), `test_replay_day_display_ts_hides_date`.
12.4 **Hand-checked replay**: 3 recorded mini-days where P&L is computed in a spreadsheet; the engine must match to 1e-6.
12.5 **Engine, backend and security**: `test_ws_gap_triggers_resync`, `test_ws_reconnect_since_seq_replays`, `test_idempotency_same_key_same_response`, `test_idempotency_same_key_different_body_rejected`, `test_concurrent_100_orders_inventory_never_negative`, `test_crash_between_fill_and_explanation_recovers` (kill -9 inside the transaction; no partial state), `test_restart_resumes_paused_with_balances_equal`, `test_kill_switch_orders_after_seq_rejected_before_seq_complete`, `test_stale_quote_version_rejected`, `test_model_timeout_uses_rule_quoter_and_logs_reason`, `test_nan_action_rejected`, `test_csrf_required_on_post_and_ws_origin_checked`, `test_user_cannot_read_other_user_orders`, `test_trader_endpoints_never_expose_inventory_or_model_fields` (response allow-list), `test_admin_routes_403_for_trader`, `test_account_lock_after_5`, `test_rate_limit_429`, `test_ledger_cache_equals_entries`, `test_rollover_reval_excluded_from_spread_earned`, `test_alembic_upgrade_downgrade_roundtrip`, `test_explanation_text_numbers_equal_stored_fields`, `test_explanation_lint_no_model_attribution_verbs`. CI runs Postgres as a service container.
12.6 **E2E (Playwright)**: sign up -> buy -> holdings; limit order rests then fills; cancel; rejection shown; halt banner; admin adds capital; log entry text matches stored numbers; mobile viewport; keyboard-only buy; axe accessibility; scripted informed user is flagged.
12.7 **Load** (Stretch 3): 20 virtual users x 1 order/3 s for 10 min (about 7 orders/s) plus WebSocket fan-out of 20 clients x 2 Hz (Locust): p95 order latency < 300 ms, zero ledger imbalance, step overrun < 1%.
12.8 **Drills** (MVP: four of them): kill the engine mid-order; DB restart; data gap; admin kill; (Stretch: model timeout; clock pause/resume). Run each once and write results to `docs/drills.md`.
12.9 CI: lint (ruff, mypy-lite, oxlint/eslint), pytest, vitest, Playwright smoke on push.

---

## 13. Phased build plan (MVP first: rule-based dealer before AI)
**Realistic estimate: 130-150 working days (6-7 months) for the full scope** for one student at about 4-6 productive hours/day, including about 25% contingency; ML runs are CPU-only unless a free GPU is used. The plan is therefore split into an MVP and three stretch blocks. Deadline and compute are unknown (16.2), so no calendar dates.

### 13.1 MVP (target about 65 working days = 55 planned + about 10 buffer). Rule-based quoter only, BTC only, no news.
| Phase | Tasks | Deliverables | Acceptance | Depends | Days |
|---|---|---|---|---|---|
| P0 Setup | repo layout, Docker Compose (Postgres), CI, decide TS vs JSX | running skeleton | `make dev` green | - | 3 |
| P1 Data (BTC only) | reuse downloader on futures/um, 1-day smoke test, 10-14 test days + warm-up, resample, audit, `build_replay_store.py` | replay store, audit JSON | all 3.9 checks pass | P0 | 7 |
| P2 Engine + rule quoter | replay clock, FOIC/LIIC quoter, `QuoteBuilder`, matching, ledger, inventory/budget/restock, risk, rollover, golden tests | headless engine CLI replaying a day; P&L matches the spreadsheet | 12.1/12.2/12.4 pass | P1 | 12 |
| P3 App core | auth, REST, WS, trader screens **S1-S8** (login, watchlist, stock page + ticket + review, orders, holdings, funds) | a trader can trade against the rule quoter | E2E happy path | P2 | 12 |
| P4-lite Admin + logs | A1 Overview, A2 Inventory, A3 P&L, A4 Capital, A12 Logs with templates and drawer, minimal A6/A10/A13, kill switch, mark-outs | admin sees P&L, inventory, logs | log text tests; reconciliation = 0.00 | P3 | 12 |
| P7-lite Hardening | E2E happy path + 4 drills, security pass | drill results | 12.5/12.8 core pass | P4 | 4 |
| Demo script | 6-minute presenter flow (7.5), demo mode | rehearsed demo | demo script rehearsed | P7 | 3 |
| PS-1 abstract | KMIT PS-1 abstract | abstract | supervisor review | - | 2 |
| **MVP demo checkpoint** | | rule-based dealer app | | | 55 + buffer |

### 13.2 Stretch blocks (each stands alone if the earlier ones succeed)
- **Stretch 1 (about 25 days): first AI.** LightGBM signals with out-of-fold generation and calibration (5.1), E0 table (FOIC/LIIC/LTIIC), LTIIC rule quoter in the app, E1 IMM-lite (TD3 + BC custom trainer), a minimal **dealer-flow evaluation simulator** for the go/no-go gate (5.6; about 2 of the 25 days), live model toggle with rule fallback, A5 Live quotes and A7 Model centre. Benchmark steps/s in a 10-minute run first.
- **Stretch 2 (about 25 days): the research ladder.** FinBERT news branch and the unmatched-news control (E2), SAC + BC (E4), feature-axis MHA (E3, E3b), E5, **3 seeds first, 5 seeds only for E1 vs E5**; stop rules applied; A8 News monitor.
- **Stretch 3 (about 15 days): breadth and polish.** Second/third instrument, counterfactual job, A9 Backtests, S9 trade detail, A11 Users, dark theme, mobile polish, Prometheus, CSV export, backups job, load test, dealer-flow *training* simulator (5.6 v2), L1-vs-L5 sensitivity check. **Paper writing runs in parallel from about week 6.**

Dependencies: P5/Stretch 1 needs P1 and P2 (it can start in parallel with P3/P4 if one person alternates; if strictly serial add about 10 days); Stretch 2 needs Stretch 1; Stretch 3 items are independent.

### 13.3 What to cut first (in order)
TD3 replica as a separate E1 (unless the paper requires it); dealer-flow training simulator (v2); per-trade counterfactual; `/ws/admin` decision stream (poll every 2 s instead); multi-instrument; dark/light theme; Prometheus; CSV export; backups job; PATH B; E3b; the Backtests screen (link to the research dashboard).

### 13.4 Total
MVP about 65 + Stretch 1 25 + Stretch 2 25 + Stretch 3 15 = about 130 working days, and 130-150 with contingency.

---

## 14. Research paper plan
**Claims allowed:** (1) a corrected reward and a dealer-mode evaluation protocol; (2) a fair, same-split comparison of rule baselines, IMM-lite (TD3+BC) and SAC+BC on free tick data; (3) attribution of dealer P&L into spread / inventory / fees / restock and mark-out adverse selection; (4) negative or positive ablation results, reported as found; (5) system contribution: a reproducible open pipeline on free data.

**Claims not allowed:** that news improves trading on PATH A; real-market profitability; novelty of multi-level quoting (IMM already does it); that results transfer to live markets; superiority over IMM (we use L1 data, not a 5-level LOB; E1 is "IMM-lite", not a replica).

**Corrections and observations about the IMM paper** (each verified against the PDF `/Users/ruthwik.chamala/Downloads/0663.pdf`; state them as "we observe" with table/line references, not accusations):
1. **Eq. 3 omits a term.** `delta MTM = cash + z_{t+1}(p_{t+1} - p_t) + (z_{t+1} - z_t) p_t`; the paper's PnL is realised cash flow plus floating value on `z_{t+1}` only, so it does not telescope to the true wealth change. (Our reward, 5.5, includes the term; the repo already did.)
2. **Table 3 row IMM_BC(1) on FU** (8.22 +/- 3.70, 51 +/- 4, 156 +/- 61) is identical to **DRL_OS on RB in Table 1**: a probable duplicated row.
3. **The "no signals" ablation** IMM_SL(s) has Signals X **and** IL X in Table 2, so it removes imitation as well as signals (confounded).
4. **Silver (AG) IMM PnLMAP of -274 +/- 89 in Table 1** looks like a copy-paste: EPnL -14.5k / MAP 102 = about -142, and "274 +/- 89" is exactly the FU IMM PnLMAP in Tables 1/3/4. Also the FU DRL_OS PnLMAP "30 +/- 36" is inconsistent with EPnL 11.03k / MAP 37 = about 298.
5. **Text overclaims inventory rank:** the text says IMM keeps "the second-lowest inventory level" on FU, but Table 1 FU MAP is DRL_OS 37, LTIIC 52, RL_SD 76, IMM 102 (fourth-lowest of six). In Table 4, IMM_PnL has a higher EPnL (58.76k) than IMM (28.1k) and the text itself says IMM "has the lowest average terminal wealth".
6. **A variant has a higher Sharpe than full IMM:** IMM_BC(0) (RL on, imitation off) has Sharpe 2.87 vs 2.80 for IMM, although its EPnL and PnLMAP are lower. (An earlier chat note said "a no-RL no-IL variant"; that is wrong, and there is no such variant: IMM_BC(1) is RL off, imitation on, Sharpe 2.22.)
7. **No fees, latency or market impact** in the paper's simulator.
8. **Spatial attention is over the F x F feature axis** (Sec 4.1), which matters for how E3 is built (5.2).

**Tables:** T1 data (days, rows, gaps); T2 E0-E5 main results mean +/- std on test days under **both fill modes**; T3 dealer-mode attribution; T4 mark-outs; T5 ablation of news (matched vs shuffled); T6 latency/fallback; T7 L1-vs-L5 sensitivity. Figures: equity curves, inventory histograms, quote behaviour around news.

**Metric definitions** (as in 5.5): MAP = sum_t |z_t| / sum_t 1(|z_t|>0); RPT = (avg ask fill - avg bid fill) / mean market spread; PnLMAP = EPnL / MAP; IMM adverse-selection ratio = fraction of fills followed by a one-tick adverse move within 10 steps; mark-out (ours) = dealer-signed mid move at +10 s/1 m/5 m.

**Threats to validity:** L1-only book (no queue, features reduced), no market impact, optimistic vs conservative fills, historical-day familiarity, unmatched news, crypto vs equity generality, one calm 60-day 2023 window (optional second window Jan-Feb 2024), hyper-parameter budget, 3-5 seeds only, informed flow in the dealer-flow simulator is an assumption, FinBERT licence is non-commercial (CC BY-NC-SA 4.0) and crypto language drift.

**Related work to cite:** IMM (IJCAI 2024); PIMMA (2025, same group) and a 2026 multi-level RL MM paper named in the chat (look up exact titles); Avellaneda-Stoikov 2008; Ho-Stoll; Glosten-Milgrom (adverse selection); FinBERT (Araci 2019); FNSPID (arXiv 2402.06698); SAC (Haarnoja 2018); TD3 (Fujimoto 2018) and TD3+BC (Fujimoto & Gu 2021); LightGBM (Ke 2017); TCN (Bai 2018); Spooner et al. 2018 RL market making; LOBSTER (Huang & Polak); FI-2010 / DeepLOB (Zhang 2019).

---

## 15. Risks and open questions
**Risks:**
- (R1) Other symbols' first archive dates and the aggTrades header are not yet checked; do the 1-day smoke test first.
- (R2) News mismatch weakens E2/E5 conclusions (by design these are controls on PATH A).
- (R3) A policy trained on historical fills may behave badly against user flow; the dealer-mode gate (5.6) decides whether it goes live.
- (R4) Effort 130-150 days vs an unknown deadline; MVP is about 65.
- (R5) Disk/bandwidth: about 2 GB for the MVP, up to about 16 GB for the full four-symbol window (process-and-delete).
- (R6) FinBERT scoring time on CPU (subsample or a free GPU).
- **[SUPERSEDED: Bybit-only now]** (R7) Data terms: Binance archive terms not read; Benzinga content is scraped (academic use only); FNSPID CC BY-NC; FinBERT CC BY-NC-SA.
- (R8) Alpaca free-tier history is REPORTED, not tested (PATH B only).
- (R9) Regime: one calm 2023 window.
- (R10) CPU training budget: measured steps/s decides the number of seeds.

**[SUPERSEDED: Bybit-only now]** **UNVERIFIED items still open:** Binance tick/lot filters; ETH/BNB first archive date; Tardis 2023-07-01 sample; Benzinga timezone/DST/date range; HF multisource dataset terms; FinBERT file size/max length; crypto-news free sources; FinBERT throughput; LOBSTER sample list; Crypto Lake sample symbols; encoder inference latency.

---

## 16. Decisions made and decisions needing your confirmation

### 16.1 Decisions made (where evidence or reviews conflicted)
1. **FinBERT licence:** CC BY-NC-SA 4.0 (VERIFIED via the HF API) over an unverified "Apache-2.0" claim. The non-commercial threat stays in the paper.
2. **Inference latency:** budget 100 ms, timeout 150 ms, inference one step ahead and precomputed offline (blends the 100/200 ms and 150/400 ms proposals; 150 ms leaves 350 ms for risk, commit and WS).
3. **Restock accounting:** inventory carried at average cost including the restock fee; restock cost is an attribution line, not a ledger expense (avoids the double count).
4. **Fill price:** the live version's price, no last-look (rejects a `max(shown, live)` rule), with tolerance and a 1,500 ms wall age limit as the stale-screen guard.
5. **Quote persistence:** lazy rows (changed or referenced) plus a `quote_hash`/`fill_levels` snapshot on every fill and an in-memory ring buffer for `ref_px` (merges the "ranges" and "lazy persist" proposals).
6. **Day seam:** a CLOSED rollover with a `SESSION_CLOSE` journal that rebases cost and books the gap to `ROLLOVER_REVAL` accounts, excluded from spread and inventory effect; users carry holdings by default (flatten-at-close was the alternative; carry-with-rebase is simpler to build).
7. **Data:** `aggTrades` over `trades` (repo has a converter; file is 2x smaller); HF multisource news preferred over Kaggle Benzinga if terms allow (explicit UTC); Benzinga "UTC-4" and "2009-2020" treated as UNVERIFIED.
8. **Experiment ladder:** E1 renamed IMM-lite, with E1a/E1b ablations, 200k-step budget, 3 seeds (5 only for E1 vs E5); the "E-ladder one factor from E1" framing replaces "change vs previous".
9. **Paper correction #6** follows the PDF tables (IMM_BC(0), Sharpe 2.87), not the earlier chat note.
10. **Research dashboard** stays a separate JSX app (D-UI-1); new app in TypeScript; if time is short, JSX everywhere.
11. **MVP admin:** A1-A4, A6/A10/A13 minimal, A12; A5/A7 move to Stretch 1, A8 to Stretch 2, A9/A11 to Stretch 3; S9 detail to Stretch 3.
12. **Rule quoter in the MVP is FOIC/LIIC** (no signals); LTIIC needs Stretch 1 signals; the fallback is LTIIC when signals are loaded, else LIIC.
13. **Dealer-flow simulator** is split: a minimal evaluation version (Stretch 1, for the go/no-go gate) and the training version (Stretch 3, cuttable).

### 16.2 Decisions needing your confirmation (before Phase 1)
1. **Submission deadline and hardware** (GPU? RAM? disk free?). Determines how much of Stretch 1-3 is realistic and the number of seeds.
2. **Data choice:** PATH A (crypto instruments on free tick data, honest labels) vs PATH B (real equities with a synthetic book; +5-7 days, weaker science). Recommended: A.
3. **Crypto-as-stocks labelling:** are you comfortable that the "stock-style" UI trades labelled crypto instruments with VUSD virtual money (not INR, no NSE look)? Or do you need Indian-market look-and-feel?
4. **MVP scope:** accept the rule-based MVP (about 65 days) with AI as stretch, and the cut line in 13.
5. **TypeScript** for the new app (recommended) vs keep JSX.
6. **News handling:** accept "illustrative headlines" with news OFF in the live app, or fund a crypto-news spike in Stretch 2? Is a Kaggle account (and a Hugging Face login) available?
7. **Day rollover:** carry user holdings across days with P&L reset (default) or flatten at close?
8. **Registration:** open sign-up (needs invite/approve) or pre-seeded users only (saves about 3 days)?
9. **Hosting:** demo on one laptop or hosted (affects Compose, TLS, WebSocket)?
10. **Is the TD3 IMM-lite replica (E1) mandatory for the paper,** or can SAC+BC be the main model?
11. **Instruments:** BTC only for the MVP (recommended), then ETH/SOL; test-window dates (default 2023-07-18..07-30).
12. **Grading:** are the paper and the app graded separately (affects trimming)?
13. **Simulation-only and dealer design** (users trade against our AI) confirmed?

---

## Appendix A: Verification log
Severity: B = blocker, M = major, m = minor. Lens: Models (models and paper), Data (free data), Engine (trading engine and accounting), UI (UI, admin, log), Backend (backend, security, phases).

| # | Finding | Lens | Sev | How resolved |
|---|---|---|---|---|
| 1 | MHA justification wrong: IMM attention is over the F x F feature axis, not LOB levels | Models | B | 5.2 rewritten: E3 = feature-axis MHA, time pooling is E3b; threat text fixed (14) |
| 2 | Experiment ladder confounded; E1 not an IMM replica | Models | B | 5.5 ladder rebuilt: IMM-lite baseline, E1a/E1b, E2 placebo, E5 = E3+E4, same tuning budget |
| 3 | In-sample signals leak into the RL state | Models | M | 5.1 out-of-fold signals, purge, test `test_signal_confidence_train_vs_val` |
| 4 | Labels, class weights, uncalibrated probabilities, stop rule on test, splitter lacks gap | Models | M | 5.1 quantile labels, no weights, calibration, validation gate, leakage alarm; `splits.py` modify |
| 5 | BC cannot be added to SB3 SAC; lambda scale; expert action undefined | Models | M | 5.5 custom trainer, normalised BC loss, defined `a_E(s)`, DAgger-like variant stated |
| 6 | Tick/size/reward units do not fit BTC; limits unreachable | Models | M | 5.5 bp-based actions, normalised inventory units and bp reward; 6.9 limits in bp |
| 7 | Fusion/encoder architecture contradicts the offline pipeline | Models | M | 5.4 precomputed 89-d obs, frozen encoder, separate actor/critic extractors |
| 8 | Dealer plug-in gaps: MDP mismatch, no go/no-go, circular simulator, churn penalty rationale | Models | M | 5.6 dealer-mode gate, risk layer in training, p_ref dropped, circularity stated |
| 9 | Reward symbol clash; repo already has the revaluation term | Models | M | 5.5/2.1 reward restated, VERIFIED in code, beta=0 stated |
| 10 | Episode length, warm-up, fill mode, seeds, statistics unspecified | Models | M | 5.5 episodes 3,600 steps, both fill modes, fixed signals, paired bootstrap |
| 11 | FOIC/LTIIC mis-specified; tuned on wrong criterion | Models | M | 5.7 IMM definitions, PnLMAP on validation |
| 12 | Paper corrections partly wrong ("no-RL no-IL" Sharpe; -274 under-evidenced; overclaim specifics) | Models | M | 14 rewritten with eight verified items against the PDF |
| 13 | L1-only data vs multi-level features and mixed L5 days | Models | M | 3.1 fixed F=25 schema; L5 only for sensitivity check; `schema='l1_trades'` |
| 14 | Unmatched news would appear as causal in live logs | Models | M | 3.7/9.1: news off by default, `news_matched` flag, mask token |
| 15 | SAC/TD3 hyperparameters incoherent with the repo | Models | m | 5.5 repo-coherent values, single BC schedule |
| 16 | Latency numbers inconsistent | Models | m | 4.3/5.6 one set: 100 ms budget, 150 ms timeout |
| 17 | Encoder spec vs repo; linear-probe rule vague | Models | m | 5.2/2.3 modify entry and precise probe rule |
| 18 | Metric definitions imprecise (MAP, RPT, adverse-selection) | Models | m | 5.5/14 definitions once |
| 19 | Twin models double the cost | Models | m | 5.8/5.5 twins listed explicitly, only for deployed models |
| 20 | Repo description slips (heuristic is not FOIC; lightgbm missing) | Models | m | 2.3, 4.5 |
| 21 | bookTicker end date wrong/unknown | Data | M | 3.2 A VERIFIED 2023-05-16 to 2024-03-30; window inside it |
| 22 | File sizes 2.6x too low | Data | M | 3.2/3.3 real sizes (267 MB/day), BTC-only MVP, process-and-delete |
| 23 | Use aggTrades, not trades; repo has no `trades` converter | Data | M | 3.2 B, 3.5 loops, 2.3 |
| 24 | CHECKSUM format verified | Data | m | 3.5 `shasum -c` works |
| 25 | bookDepth size | Data | m | 3.2 C |
| 26 | Repo already has downloader/resampler; no new script needed beyond a wrapper | Data | m | 2.3, 3.5 |
| 27 | Tardis free sample verified and useful | Data | M | 3.2 F upgraded to VERIFIED; used for L5 sensitivity check |
| 28 | Kaggle Benzinga details unverified; timezone and range unknown | Data | M | 3.2 H reduced to REPORTED/UNVERIFIED; audit step kept |
| 29 | Better free news source with explicit UTC (HF multisource) | Data | M | 3.2 H2 added |
| 30 | FNSPID licence and files | Data | m | 3.2 I |
| 31 | FinBERT licence verified (CC BY-NC-SA 4.0) | Data | m | 3.2 K, 5.3, decision 16.1 #1 |
| 32 | Alpaca facts | Data | m | 3.2 J |
| 33 | LOBSTER unverifiable | Data | m | 3.2 G, fixtures only |
| 34 | Crypto Lake optional sample | Data | m | 3.2 N |
| 35 | NSE rejection fair | Data | m | 3.2 O unchanged |
| 36 | Regime diversity / second window | Data | M | 3.3 optional Jan-Feb 2024 window |
| 37 | Restock cost double counted vs average-cost view | Engine | B | 6.7/6.8: restock inside average cost; attribution identity with reconciliation |
| 38 | Fee sign wrong; income account debited | Engine | B | 6.7 user fee is income; restock fee counted once; 6.8 fee legs |
| 39 | Trade journal omits realised P&L; unbalanced | Engine | B | 6.8 journal with TRADING_PNL and inventory value; per-unit-class balance trigger |
| 40 | User funding/reset/deposits not ledgered | Engine | B | 6.8 `SYSTEM:USER_FUNDING`, property test |
| 41 | Day boundary/restart creates fake P&L | Engine | B | 6.12 session rollover, `run_id`, seam excluded |
| 42 | Hard inventory caps only soft | Engine | M | 6.6 `min(taper, Zmax - Z)` and fill-time re-check |
| 43 | AI cannot pay / cash race at fill time | Engine | M | 6.3 step 7 in-transaction re-check, CHECK constraints |
| 44 | User stuck unable to sell | Engine | M | 6.6 price-first skew, minimum bid size, NO_LIQUIDITY message and alert |
| 45 | Restock loss-making by construction; no destock | Engine | M | 6.6 restock-aware spread floor, DESTOCK |
| 46 | Opening inventory contradicts itself | Engine | M | 6.6 opening = restock, `OpeningInventoryCost` line |
| 47 | Fill-price rule is an asymmetric last-look | Engine | M | 6.3 live price, tolerance reference, decision 16.1 #4 |
| 48 | Latency-arbitrage window within a step | Engine | M | 4.3 one message, orders held until `v_k` |
| 49 | Replay speed vs wall-clock expiry | Engine | M | 6.2 wall-time lifetime, 1,500 ms age limit, trader speed <= 5x |
| 50 | Quote persistence contradicts fills | Engine | M | 4.1a/6.2 lazy persist, `quote_hash`, `fill_levels`, ring buffer |
| 51 | Daily loss limit semantics | Engine | M | 6.6 session-based formula, resume rule |
| 52 | Rounding unspecified | Engine | M | 6.3 step 5 rounding rules, Rounding line |
| 53 | Spread definition breaks with skew | Engine | M | 6.7 `mid_ref`, negative allowed |
| 54 | Decomposition not exact as written | Engine | M | 6.7 `unexplained` row, property test |
| 55 | Golden example flatters spread-as-revenue | Engine | m | 1.5 #3 and 6.7 G1-G4 |
| 56 | Mark-out definition ambiguous | Engine | m | 6.7/9.5 formula and nulls |
| 57 | Kill switch vs sequencer | Engine | m | 6.9/6.10 kill as a sequenced command; write-ahead in the same transaction |
| 58 | Reservations and edge cases | Engine | m | 6.3/6.4 rules, `IDEMPOTENCY_MISMATCH` |
| 59 | Wash trading / bots arbitraging skew | Engine | m | 6.6 bounded skew, 11 flags and counters |
| 60 | Charts and headlines can leak the future | UI | B | 7.3 chart data rule, clamped endpoints, test |
| 61 | Log risks a fake explanation of a neural net | UI | B | 9.1 FACT/RULE/MODEL OUTPUT tags, forbidden verbs, lint test, 9.6 drawer |
| 62 | Log headline from the user's side | UI | M | 9.3 dealer-view headline, quotes-posted line, OUTCOME, `user_alias` |
| 63 | Trader screens lack endpoints/tables | UI | M | 10.1 `watchlist`, `user_prefs`; 10.2 clock/trades/statement/limits |
| 64 | Admin controls lack endpoints | UI | M | 10.2 full admin list; `explanations.flagged`, `users.last_seen_at` |
| 65 | Admin wireframes too thin | UI | M | 8.2 A1/A2/A4 wireframes, states, validation, reliability chart axes |
| 66 | Research dashboard reuse vague | UI | M | 8.2 Decision D-UI-1 |
| 67 | Onboarding/demo flow missing | UI | M | 7.5 |
| 68 | Trader-visibility only a one-line list | UI | M | 7.6 separate serializers, contract tests |
| 69 | Ticket/review/login microcopy and states incomplete | UI | M | 7.3 S1-S8 additions |
| 70 | Zerodha/Groww branding rules | UI | M | 7.1 pattern-level rules, shared tokens |
| 71 | Accessibility/responsive details thin | UI | m | 7.2/7.4 |
| 72 | Admin action tiers/HALT semantics | UI | m | 8.1 tiers and semantics |
| 73 | Replay vs wall clock in UI and log | UI | m | 4.2/9.3 `replay_run_id`, both timestamps |
| 74 | Honest PATH A labelling details | UI | m | 3.8/7.3 kind chip, units, "Why am I seeing this?" |
| 75 | Log scale and retention | UI | m | 8.1 pagination; 9.2 storage rule |
| 76 | Engine persistence contradicts itself (4.3 vs 4.4 vs 6.10) | Backend | B | 4.1a one transaction per command, no snapshots |
| 77 | Inference blocks the event loop; budgets inconsistent | Backend | B | 4.1/4.3 inference thread one step ahead, precomputed ML, 150 ms timeout |
| 78 | Ledger vs cached balances duplicated without reconciliation | Backend | B | 6.8/10.1 `ledger_accounts`, projections reconciled per minute |
| 79 | Schema gaps and type inconsistencies | Backend | M | 10.1 new tables, `reserved_qty`, `idempotency_keys`, `quote_levels`, `engine_state`, etc. |
| 80 | Per-step `quotes` writes unsized | Backend | M | 4.1a/10.1 lazy persist, partitioning, retention |
| 81 | Replay clock vs dates/candles/pause/restart/seam | Backend | M | 4.2/6.12/`replay_days` |
| 82 | WebSocket contract incomplete | Backend | M | 10.3 rewritten |
| 83 | REST does not serve every screen; pagination/errors missing | Backend | M | 10.2 conventions and full endpoint list |
| 84 | Auth/CSRF/rate-limit details thin | Backend | M | 10.5 |
| 85 | Process model, dependencies, coexistence with SQLite API | Backend | M | 4.1 Compose services and requirement files |
| 86 | Jobs inside the engine loop | Backend | M | 4.1 `worker` container, replay-time mark-outs |
| 87 | Async commit blocks quote loop; `engine_seq` gaplessness | Backend | M | 4.1a/6.10 |
| 88 | Journal example does not balance in VUSD | Backend | M | 6.8 corrected journal (consistent with #39) |
| 89 | Missing named tests | Backend | M | 12.5 |
| 90 | Phase plan unrealistic | Backend | M | 13 MVP/stretch split, 130-150 days |
| 91 | 5 seeds x E0-E5 on CPU unbudgeted | Backend | M | 5.5 200k steps, 3 seeds, 5 only for E1 vs E5, benchmark first |
| 92 | Tech-stack/version pitfalls | Backend | m | 4.5 pins and notes |
| 93 | Security/legal details (mass assignment, IDOR, step-up, Docker) | Backend | m | 10.5 |
| 94 | Explanation built inside the order path | Backend | m | 4.1a explanation error does not roll back the fill |
| 95 | Open questions to add | Backend | m | 16.2 #8, #9 |

---

## Appendix B: Glossary (plain words)
- **Market maker / dealer:** a trader that always posts a price to buy (bid) and a price to sell (ask) so others can trade at once. Here, our AI plays this role.
- **Bid / ask / spread:** the bid is what the dealer pays; the ask is what the dealer charges. The gap between them is the spread, the dealer's gross margin per trade.
- **Mid price:** the halfway point between the best bid and best ask; used as the "fair price" reference.
- **Basis point (bp):** one hundredth of one percent (0.01%). 25 bp = 0.25%.
- **Tick / lot:** the smallest price step (tick) and the smallest quantity step (lot) allowed.
- **Inventory:** how many units the dealer currently holds. Too much or too little is risky.
- **Adverse selection:** trading with someone who knows more than you; the price then moves against you right after the trade.
- **Mark-out:** how the price moved after a trade (10 s, 1 min, 5 min later), seen from the dealer's side. Negative mark-outs signal adverse selection.
- **Slippage / tolerance:** the worst price difference a user accepts compared with the price they saw.
- **Market order / limit order:** a market order trades now at our shown prices; a limit order waits until our price reaches the user's price (and may never fill).
- **Last-look:** a dealer's right to reject a trade after seeing it. We do not have it.
- **Replay clock:** the app plays old market data as if it were live, at a speed you choose.
- **L1 / L5 (order book depth):** L1 is only the best bid and ask; L5 is five price levels on each side.
- **Queue position:** your place in line at a price on a real exchange. Our dealer has no queue because users trade directly with it.
- **Double-entry ledger:** every money movement is written as two sides (debit and credit) that must add up, so money cannot appear or vanish.
- **Idempotency key:** a unique id on a request so that a double click or retry cannot place the order twice.
- **Reinforcement learning (RL), SAC, TD3:** a way to train an agent by trial and reward; SAC and TD3 are two common algorithms.
- **Behaviour cloning (BC) / imitation:** teaching the agent to copy a simple rule-based expert at first, then letting it improve.
- **LightGBM:** a fast tree-based model; here it predicts whether the price will go up, flat or down over short horizons.
- **Encoder / attention / TCN / MHA:** neural-network parts that summarise a window of recent market data into a short vector; attention lets the model weigh which inputs matter; MHA is multi-head attention.
- **FinBERT:** a language model pre-trained on finance text that labels a headline positive, negative or neutral.
- **Leakage:** accidentally letting the model see the future during training or testing, which makes results look unrealistically good.
- **Out-of-fold:** predictions made by a model that did not train on that part of the data.
- **Placebo test:** feeding shuffled or fake inputs to check that a claimed gain disappears.
- **Seed:** a number that fixes random choices so a run can be repeated.
- **FOIC / LIIC / LTIIC:** the simple rule-based quoters from the IMM paper: quote at the best prices; skew by inventory; skew by inventory and a trend signal.
- **PnL, EPnL, MAP, RPT, PnLMAP, Sharpe:** profit and loss; episode profit; mean absolute position held; return per trade; profit per unit of position; return per unit of risk.
- **Kill switch / halt:** an admin button that stops all quoting immediately.
- **Rollover / seam:** the jump between one replay day and the next; handled separately so it never counts as profit or loss.
- **VUSD:** virtual dollars; no real value.
