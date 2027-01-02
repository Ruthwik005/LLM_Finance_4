# Quoteo dealer backend

FastAPI backend for **Quoteo**, a simulated broker where users trade against an AI market maker.
**SIMULATION. Virtual money only.** Market data is a replay of a historical or *synthetic* book; synthetic data is always
labelled as such (`data_source` in `/api/replay/clock` and admin status).

Contract: `docs/API_CONTRACT.md` (binding). Accounting rules: `docs/PROJECT_PLAN.md` section 6.

## Setup

```bash
cd apps/backend
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m dealer.cli seed          # schema + house capital + opening inventory + demo users
.venv/bin/uvicorn dealer.main:app --port 8000
```

Interactive API docs: `http://localhost:8000/api/docs`. Health: `/api/healthz`, `/api/readyz`.

If `artifacts/replay/` has no parquet files, **synthetic demo data is generated automatically** on first start
(3 symbols x 3 sessions, deterministic). Replay starts automatically (`AUTOPLAY=1`) at 1x.

### Seeded logins (local demo only)

| Role | Email | Password |
|---|---|---|
| trader (100000 VUSD) | `demo@dealer.local` | `Demo@12345` |
| admin | `admin@dealer.local` | `Admin@12345` |

Real admins: `python -m dealer.cli create-admin --email you@example.com` (prompts for the password).

## CLI

| Command | What it does |
|---|---|
| `python -m dealer.cli seed` | create schema, house capital (1,000,000 VUSD), opening inventory, demo users (idempotent) |
| `python -m dealer.cli make-demo-data [--out DIR] [--seed N]` | write deterministic SYNTHETIC replay parquet (`artifacts/replay/`) |
| `python -m dealer.cli import-bybit --symbol BTCUSDT --date 2023-06-01 [--src DIR] [--out DIR]` | register Bybit linear-perp replay files written by the `ai_models` converter (`python -m ai_models.data.convert_bybit ... --backend-out artifacts/replay`: ob500 rebuilt on the 500 ms grid, trades, 5 book levels). Validates the 5-level columns and updates `manifest.json`. Importing real data replaces the synthetic files in the output directory. |
| `python -m dealer.cli create-admin --email E [--password P] [--name N]` | create an admin |

Replay file format (`artifacts/replay/`): `{SYM}_{YYYY-MM-DD}.parquet` (`ts_ms,bid,ask,bid_qty,ask_qty` = level 1, plus `bid_px2..5,bid_qty2..5,ask_px2..5,ask_qty2..5`; optional `ofi_l1,ofi_l5` and `bid_dep_*/ask_dep_*` bands; regular 500 ms grid,
first 7200 rows = visible pre-roll history) and `{SYM}_{date}_trades.parquet` (`ts_ms,price,qty,side`), plus `manifest.json`.
Each date is one session; the session order is a seeded permutation.

## Environment variables

| Var | Default | Meaning |
|---|---|---|
| `DATABASE_URL` | `sqlite:///./dealer.db` | SQLAlchemy URL (SQLite in WAL mode, or Postgres) |
| `REPLAY_DIR` | `<repo>/artifacts/replay` | replay parquet directory |
| `MODELS_DIR` | `<repo>/artifacts/models` | scanned for `*/model_card.json` |
| `REGISTRATION` | `open` | `open` or `closed` |
| `COOKIE_SECURE` | `0` | set `1` behind TLS |
| `ALLOWED_ORIGINS` | localhost 5173/5174/8000 | CORS and WebSocket Origin allow-list |
| `AUTOPLAY` | `1` | start replaying on boot (otherwise paused until admin presses play) |
| `DEFAULT_SPEED` | `1` | initial replay speed on a fresh DB |
| `STARTING_FUNDS` / `HOUSE_CAPITAL` | `100000` / `1000000` | VUSD per new trader / house capital on first seed |
| `REPLAY_SEED` | `42` | session-order seed on a fresh DB |
| `ADMIN_IDLE_MINUTES` / `SESSION_TTL_HOURS` | `30` / `24` | admin idle timeout / session lifetime |

## Architecture

```
dealer/
  main.py            FastAPI app, error envelope, lifespan (store -> engine -> ws hub)
  cli.py             seed / make-demo-data / import-bybit / create-admin
  config.py db.py models.py money.py errors.py security.py instruments.py
  market/            store.py (parquet replay, candles <= clock, features, news), demo.py (synthetic), bybit.py (importer)
  quoter/            rule.py (FOIC + LTIIC, bp-based), model.py (ai_models.serving adapter, worker thread, timeout)
  engine/            core.py (single-writer engine), ledger.py (double entry + reconcile), explain.py (templates)
  api/               auth.py trader.py admin.py ws.py deps.py schemas.py serializers.py
```

* **One writer.** All state changes (replay step, orders, cancels, funding, every admin action, registration) are commands
  executed one at a time by the engine asyncio task; one DB transaction per command containing state, ledger journals,
  engine event, explanation inputs and audit rows. Read-only routes use their own sessions. In-memory state
  (live quotes, ring buffer of 600 versions) is rebuilt from the DB on restart; the replay resumes where it stopped.
* **Replay step** every 500 ms replay time at `speed` (1 to 20): advance cursor, mark inventory effect, finish mark-outs,
  daily-loss check, restock/destock, build quotes (rule or model with 150 ms timeout then fallback), risk layer
  (spread floor, max distance, inventory limits and one-sided quoting, cash-based bid shrink, stale data pull,
  kill switch), match resting limit orders, snapshot P&L.
* **Quotes**: 2 bid + 2 ask levels, version bumps only when the visible quote changes (including fills consuming size).
  Market orders walk levels at live prices with a tolerance measured from the best price of the version the user saw;
  seen versions older than 1500 ms (after being superseded) are rejected `STALE_QUOTE`.
* **Accounting** (plan 6.7/6.8): average-cost house inventory (`value` = cost basis), restock fee inside cost, fee income,
  realised P&L to `HOUSE:TRADING_PNL`, `SYSTEM:USER_FUNDING` as source of user money, session rollover journals that rebase
  cost and book the seam to `ROLLOVER_REVAL` accounts (excluded from P&L). Every journal balances per unit class;
  projections (user cash/holdings, house cash/inventory) are reconciled with the ledger each minute (mismatch halts and alerts).
  `unexplained = ledger_net - seam - (spread + inventory_effect + fees - restock_cost)` is shown on the admin P&L and must be 0.00.
* **Explanations**: stored per fill at trade time (`fills.fields_json`), rendered by deterministic templates
  (FACT / RULE / MODEL sections; MODEL lines only list numbers). Mark-outs (10 s, 1 m, 5 m) are computed from replay data.
* **Trader safety**: trader serializers never expose AI inventory, predictions, profit or the historical date
  (`display_ts_ms` is shifted to a fixed demo date; admins see true historical ms in logs).
* **Auth**: Argon2id, `dealer_session` httpOnly SameSite=Lax cookie, CSRF header on every non-GET (except login/register),
  5 failed logins lock for 15 min, in-memory rate limits, enumeration-safe registration, admin idle timeout, kill switch
  requires the admin password.

## Notes beyond the contract

* `limits` returned by `GET /api/admin/risk` has per-symbol maps for `max_inventory`, `min_inventory`, `max_order_qty`; other
  keys are scalars (strings). `PUT /api/admin/limits` accepts a partial `limits` object (per-symbol maps merge) and a `reason`.
  Extra keys: `user_fee_bp` (0 to 10), `restock_fee_bp`, `restock_margin_bp`, `target_pct`, `restock_enabled`,
  `min_cash`, `max_user_orders_per_min`, `max_tolerance_bp`, `restock_cooldown_s`.
* `GET /api/admin/quotes/live?symbol=BTC` (default BTC).
* `POST /api/orders` requires the `Idempotency-Key` header.
* Registration of an already-used email returns the same 201 shape without creating anything (enumeration safe).
* A halted quote has empty `bids`/`asks` and `halted: true`; a one-sided quote has one empty side.
* Admin overview `status` also reports `risk_halt`, `data_source`, `run_id`, `historical_date`, `ledger_ok`.

## Model quoter

`artifacts/models/<id>/model_card.json` directories are listed by `GET /api/admin/models`; activating one
(`POST /api/admin/models/{id}/activate`, then `POST /api/admin/quoter {"mode":"model"}`) loads
`ai_models.serving.load_quoter(dir)` (repo root is appended to `sys.path`).

Install the optional model dependencies into the backend venv (torch ~125 MB, lightgbm, scikit-learn):

```bash
.venv/bin/pip install -r requirements-model.txt
sh ../../ai_models/scripts/fix_macos_libomp.sh .venv/bin/python   # macOS only, if lightgbm complains about libomp
```

Verified with `quoteo-smoke-v0` and `quoteo-smoke-v0-rule`: inference 1 to 20 ms per symbol (150 ms budget), the engine awaits
the three symbols concurrently on worker threads (event-loop lag stays below 2 ms even when a model hangs).

* **One quoter instance per symbol** (the serving quoter keeps rolling per-instrument state and is not thread-safe), each behind a
  lock. If a timed-out call is still running, the next step does not queue behind it: that symbol falls back immediately
  (`model busy: previous inference still running`). Rolling state is reset on every session change and replay restart.
* **State** sent to `predict()`: the contract scalars (bp units; `vol_1m_bp` is the 1-minute volatility) plus `window` = last 120
  rows of the `len(FEATURE_NAMES)` (45) `ai_models` training features computed by the shared
  `ai_models.features.builder.compute_features` over the replay grid (from the 5 book levels, trades, depth bands and OFI)
  and `feature_names`. If that window cannot be built (ai_models not importable, replay data without levels 2-5, feature
  error) the symbol is flagged `degraded` (reason in the state dict and the quote's fallback reason) and the RULE quoter is
  used: the backend never falls back to an 8-feature or mean-filled window. `serving/quoter.py`
  converts `vol_1m_bp` to the training per-step unit (divide by sqrt(120)) and accepts contract names in a window.
* **Validation**: non-dict, missing/NaN/inf outputs, exceptions and >`model_timeout_ms` (10..1000) answers fall back to the FOIC
  rule quoter for that step (`mode: "fallback"`, reason in `/admin/quotes/live` and in the stored explanation, `fallback_count`).
  Wild but finite outputs are clamped by the risk layer and the clamps are listed as `RULE` adjustments. Malformed `signals` are
  dropped (never shown). `bid_enabled` / `ask_enabled = false` from the model withdraws that side (listed as a MODEL adjustment).
* Activation loads weights on a worker thread (not on the event loop). If import or load fails the activation returns an error
  and the previous quoter stays active.

## Operational notes

* **Replay restart** (`POST /admin/replay {"action":"restart","reset_users":false}`) starts a NEW RUN: `run_id` + 1, new seeded day
  order, open orders cancelled (`REPLAY_RESTART`), cost bases rebased with the seam excluded from P&L, markouts finalised. Balances
  are KEPT by default (user cash/holdings, house cash/inventory and cumulative P&L continue). `reset_users:true` additionally
  re-funds every trader to their starting funds in the same transaction (not counted against the 3/day self-service limit).
  The choice is recorded in the audit log.
* **Rejected orders** appear in `GET /admin/logs` (merged with fills, newest first) as rows with `kind:"rejected_order"`,
  `fill_id:"order:<uuid>"` and `reason_code`; `GET /admin/logs/order:<uuid>` returns a FACT/RULE detail. `outcome=rejected` lists only
  these; `min_pnl` / `flagged` filters apply to fills only. Cursors are opaque strings.
* **`/api/ws/user?since=<wall ms>`**: replays orders whose `updated_ms` and fills whose `created_ms` (also on every `fill` message)
  are newer than `since` (max 24 h back, flagged `replayed:true`); more than 100 missed items of a kind, or a bad value, yields one
  `{"type":"resync"}`. A client that stops reading is dropped after 10 s; the per-connection queue holds 100 messages and then
  collapses to a `resync`.
* **Schema**: tables are created with `create_all` at start (additive only). There is no migration tool yet: for column changes
  either start from a new database or apply SQL by hand; adopt Alembic (baseline = current `models.py`) before using Postgres in
  anger. The DB pool is sized for concurrent traders (`DB_POOL_SIZE` 30, `DB_MAX_OVERFLOW` 60, `DB_POOL_TIMEOUT` 20).
* **Rate limits** are in memory per process: `RL_LOGIN_PER_MIN` (20), `RL_REGISTER_PER_MIN` (10), `RL_KILL_PER_MIN` (5),
  `LOGIN_MAX_FAILURES` (5), `LOCK_MINUTES` (15). `MAX_ORDERS_PER_MIN` (30) seeds `max_user_orders_per_min` on a fresh DB and, when
  set explicitly, overrides the stored value at every start (otherwise change it with `PUT /admin/limits`).
* Model mode at 20x: each step waits up to `model_timeout_ms` for the model, so steps can run slower than 25 ms.
* Admin accounts have no trading account: `/orders*`, `/funds*`, `/holdings` answer 403 for them.

## News input

News is a model input, not an event trigger. What the model receives depends on the active model's `model_card.json` block
`"news": {"enabled", "scope": "market_wide"|"matched"|"none", "source", "backend": "finbert"|"lexicon"}` (cards without it count as
scope `none`, disabled).

* **Scope `market_wide`** (the trained default): a sentiment score from general stock-market headlines (HF
  `financial-news-multisource`, `yahoo_finance_felixdrinkall` subset). It is NOT matched to the traded asset.
* `GET /api/admin/models` items and `/api/admin/overview` `status.news` (`{enabled, scope, on}`) expose this.
* `POST /api/admin/news/toggle` is allowed whenever the active model's card has `news.enabled` true; otherwise it is rejected
  (`VALIDATION_ERROR`) with an explanation. With the rule quoter or a news-off model the toggle has no effect and is refused.
* The fill explanation (MODEL section) says whether the news input was on; for `market_wide` it states "market-wide headline
  sentiment, not specific to this asset" and shows the score / headline count only when news was on. It never claims the model
  reacted to a headline.
* `GET /api/news/{sym}` (trader-facing) stays `illustrative: true`: headlines appear only once their replay time has passed, and
  when no real news data is installed the deterministic demo headlines are shown, labelled illustrative.
