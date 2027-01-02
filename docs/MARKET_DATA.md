# Running Quoteo with replay and public live prices

[Initial audit](AUDIT.md) · [API contract](API_CONTRACT.md) · [Training reference](../ai_models/README.md)

All balances and orders are simulated. The live connection reads public BTCUSDT, ETHUSDT and SOLUSDT linear perpetual data. The application symbols are BTC, ETH and SOL. BTC-only models use the rule fallback for ETH and SOL.

```mermaid
flowchart LR
  P[Bybit archive or synthetic Parquet] --> R[ReplayStore]
  W[Public WebSocket] --> B[Validated snapshot and deltas]
  B --> A[500 ms book and public prints]
  A --> L[Live provider]
  R --> G[Common market grid]
  L --> G
  G --> H{Fresh and complete?}
  H -->|No| X[Withdraw quotes and block fills]
  H -->|Yes| F[Shared training features]
  F --> Q[Model or rule with recorded reason]
  Q --> E[Single writer and risk checks]
  O[Virtual customer orders] --> E
  E --> M[Matching and double entry ledger]
  M --> D[(SQLAlchemy)]
  E --> D
  E --> U[REST and WebSocket dashboards]
  D --> U
```

## Install and run locally

Use Python 3.12 and Node with npm. Run from the repository root. The AI requirements are optional for a rule-only server.

```sh
python3 -m venv apps/backend/.venv
source apps/backend/.venv/bin/activate
python -m pip install -r apps/backend/requirements.txt
python -m pip install -r ai_models/requirements.txt
cd apps/backend
python -m dealer.cli seed
uvicorn dealer.main:app --port 8000 --workers 1
```

In another terminal from the root run `cd apps/web && npm ci && npm run dev`. Open http://localhost:5174 and use the [local demo accounts](../README.md#quick-start). Leave VITE_MOCK unset. Use Admin → Controls to select a source. Changing sources cancels open orders and passes holdings through session rollover. It preserves account balances. Restarting the service uses the environment selection.

- **Historical replay** is the default. Pause, play, change speed or restart from Controls. Replay uses original UTC timestamps and the configured seed. An empty replay directory generates labelled synthetic data. Check the badge before testing. To prepare a historical day in a separate directory, stop the server and run the following from the root with the virtual environment active.

```sh
python ai_models/quoteo_train.py data --symbol BTCUSDT,ETHUSDT,SOLUSDT --storage /tmp/quoteo-data --start 2023-06-01 --end 2023-06-01 --backend-out "$PWD/artifacts/bybit-day"
export REPLAY_DIR="$PWD/artifacts/bybit-day"
cd apps/backend
MARKET_DATA_MODE=replay uvicorn dealer.main:app --workers 1
```

- **Demo** uses a separate demo directory under REPLAY_DIR. The basic synthetic generator lacks full training inputs. Expect a recorded rule fallback if a model needs those inputs.
- **Live** can also start directly with `MARKET_DATA_MODE=live uvicorn dealer.main:app --workers 1` from apps/backend. Allow outbound WSS, maintain a synchronised clock and check the live badge, freshness and synchronisation. No keys are needed. On failure the app stays in live mode with trading blocked. Check network access, local time, TLS trust and the feed reason. Wait for resynchronisation. The kill switch independently withdraws quotes.

## Source and model settings

| Variable | Default | Meaning |
|---|---|---|
| MARKET_DATA_MODE | replay | replay, demo or live |
| MARKET_SYMBOL | BTCUSDT | Primary instrument. The app subscribes to all three instruments |
| BOOK_DEPTH | 1000 | 50, 200 or 1000. Shallow books may lack band coverage |
| AGGREGATION_MS | 500 | Fixed by training schema |
| WS_TIMEOUT_S | 10 | Connection timeout, 2–60 |
| WS_RECONNECT_S | 3 | Reconnect delay, 1–60 |
| MARKET_STALE_MS | 2000 | 1000–10000. Admin limits can be stricter |
| RULE_VARIANT | ltiic | ltiic, foic or experimental adaptive |
| RESERVATION_GAMMA | 0.01 | Experimental skew coefficient per bp of risk, 0–1 |
| RESERVATION_MINUTES | 1 | Horizon in minutes, above zero through 60 |
| BTC_NEWS_PATH | unset | Optional cached BTC FinBERT Parquet file |

The adapter uses [Bybit public linear WSS](https://bybit-exchange.github.io/docs/v5/ws/connect) at `wss://stream.bybit.com/v5/public/linear`, [orderbook.1000.BTCUSDT](https://bybit-exchange.github.io/docs/v5/websocket/public/orderbook) and [publicTrade.BTCUSDT](https://bybit-exchange.github.io/docs/v5/websocket/public/trade). The same two topics are subscribed for ETHUSDT and SOLUSDT on the same connection. All three books must be fresh for a common 500 ms tick. A gap in any stream pauses the group during recovery. Live charts start with 5-second candles built since connection. Replay defaults to one minute. Orders opens on All orders. Open shows only pending limit orders. Budget reconnects across all processes sharing an IP under [Bybit limits](https://bybit-exchange.github.io/docs/v5/rate-limit) of 500 connection attempts per five minutes and 1,000 concurrent market data connections per IP per market category.

Snapshots replace the book. Zero size deletes a price. The continuity check on update ID u is deliberately conservative. Bybit does not promise consecutive IDs in the linked specification. A jump may cause an unnecessary resync. Cross-sequence seq tracks ordering. The adapter discards partial startup intervals, uses book ts and trade T in right-closed UTC buckets, and waits for a book event 200 ms beyond the end. No trade means zero observed flow. A missing book interval or late print invalidates the stream. Public trades lack a gap-free delivery guarantee. The nearest 500 levels bound band calculations to archive depth. Live publication cadence differs from archived data. The live buffer retains 1,800 observations (15 minutes).

The default dealer uses rules. Activate a trusted export in Admin → Model Centre. Legacy exports require re-export with their original training settings. Checksums detect changes but cannot authenticate an untrusted model. Both providers use compute_features with 45 ordered values, exported scalers, sequence length and 500 ms timestamps. Allow 1,200 clean warm-up rows plus the exported sequence after gaps. Private state belongs to the writer. A model error, timeout or insufficient history on a healthy feed selects the rule fallback. An unhealthy feed blocks quotes. Missing news uses the explicit missing indicator. There is no live headline service.

## Research and verification

Use a fresh storage directory for each independent experiment. Run from the root with AI requirements installed.

```sh
python ai_models/quoteo_train.py smoke --storage /tmp/quoteo-final --set data.synthetic_gen.hours_per_day=0.55 --set encoder.epochs=1 --set policy.steps=800 --set policy.eval_every=400 --set policy.learning_starts=200 --set evaluate.episodes=3 --ladder SAC,E1,E4
python -m ai_models.export.export_to_app --preset fast_smoke --storage /tmp/quoteo-final --name smoke-final --policy policy_scratch --out artifacts/models
python -m ai_models.diagnostics /tmp/quoteo-final/runs/smoke/features/features.json /tmp/quoteo-final/replay_synthetic/BTCUSDT
python -m ai_models.walk_forward 2023-06-01 2023-07-31 --storage /tmp/quoteo-plan
(cd apps/backend && TEST_MODEL="$PWD/../../artifacts/models/smoke-final" python -m unittest discover tests)
(cd apps/web && npm run build)
```

Without TEST_MODEL the export integration test skips. Walk-forward writes a plan by default. Add `--execute development` to run expanding folds with three seeds and embargo days. Freeze choices before `--execute final`. Training signals use earlier folds only. Diagnostics screen validation data by daily return, depth, volatility, jumps and rank correlation. No candidate was added to the serving schema. Enable matched BTC news with `--set news.matched=true --set news.scope=matched` when preparing news. Record actual availability and avoid using later headlines.

The smoke ladder compares FOIC, LIIC, LTIIC, SAC, SAC with BC and TD3 with BC on common episode starts. Inspect eval/report.md, results.json and experiment.json. Stress settings include `--set env.taker_fee_bp=4 --set env.cancel_latency_steps=2 --set env.impact_bp=0.1 --set env.downside_penalty=0.01`. Queue position, impact and latency are research approximations. External prints never generate customer fills. The adaptive rule uses normalised inventory deviation, squared one-minute volatility in bp and a horizon in minutes. Its parameters require calibration.

| Phase | Evidence and outstanding work |
|---|---|
| 1 | Source audit in AUDIT.md |
| 2 | Export selfcheck on 300 synthetic actor steps with zero fallbacks. One historical BTCUSDT day on 2023-06-01 yielded 172,798 rows and 171,598 comparable rows after warm-up. All 45 features matched training within absolute and relative tolerance 1e-5 |
| 3–5 | Replay controls and mocked book, gap, reconnect and bucket tests. A public live sample produced 117 consecutive observations. No full live model warm-up or endurance run |
| 6–7 | Export integration exercised replay and mocked live history through virtual fills, reconciliation and market serialization. Kill, stale feed, partial fills and duplicate order tests passed |
| 8 | Synthetic smoke and stress evaluations completed. Real multi-regime folds, full seed studies, FinBERT scoring and skew calibration remain unverified. No evidence of profitability |
| 9 | SQLite API and ledger checks passed. PostgreSQL dialect compiled 38 schema statements. No running PostgreSQL instance tested |
| 10–11 | All 15 backend tests passed with TEST_MODEL. TypeScript and Vite build passed. Browser check covered mobile trader depth and desktop admin switching to public live data with the trader badge updated. Follow-up browser checks verified ETH and SOL candles on both feeds and a filled market order in All orders |

## Database and deployment

Back up the database before rollout. Existing SQLAlchemy init_db creates missing tables on startup. The additive change creates market_data_sessions for source boundaries, market_data_health for connection samples and model_predictions for recorded decisions including fallback and latency. Existing ledger tables stay intact. No prior migration chain exists. For rollback stop the service and restore the earlier build, leaving the extra tables in place. Set a retention and backup policy for decisions before long runs.

Install `apps/backend/requirements-postgres.txt` in addition to the backend dependencies. Set DATABASE_URL to a secret-managed `postgresql+psycopg://` URL with verified TLS. Use a fresh database, COOKIE_SECURE=true, REGISTRATION=closed and explicit HTTPS ALLOWED_ORIGINS. Create an admin with `python -m dealer.cli create-admin --email operator@example.org` from apps/backend. Never seed demo accounts on a shared deployment. Use one worker and one replica for the writer, in-memory throttles and feed. Serve apps/web/dist after npm run build behind HTTPS with same-origin /api forwarding and WebSocket upgrades. Monitor /api/readyz, reconnects, latency, fallback rate, ledger reconciliation and storage growth. Test failover, PostgreSQL transactions and sustained feed load in staging before deployment.

## Modified files

- README.md
- ai_models/README.md
- ai_models/export/export_to_app.py
- ai_models/quoteo_train.py
- ai_models/serving/quoter.py
- ai_models/serving/selfcheck.py
- apps/backend/README.md
- apps/backend/dealer/api/admin.py
- apps/backend/dealer/api/deps.py
- apps/backend/dealer/api/serializers.py
- apps/backend/dealer/api/trader.py
- apps/backend/dealer/api/ws.py
- apps/backend/dealer/cli.py
- apps/backend/dealer/config.py
- apps/backend/dealer/engine/core.py
- apps/backend/dealer/engine/newsfeat.py
- apps/backend/dealer/main.py
- apps/backend/dealer/market/store.py
- apps/backend/dealer/models.py
- apps/backend/dealer/quoter/model.py
- apps/backend/dealer/quoter/rule.py
- apps/backend/requirements.txt
- apps/web/README.md
- apps/web/src/components/Chart.tsx
- apps/web/src/components/OrderTicket.tsx
- apps/web/src/components/Overlays.tsx
- apps/web/src/components/Shell.tsx
- apps/web/src/lib/hooks.ts
- apps/web/src/lib/mock.ts
- apps/web/src/lib/store.ts
- apps/web/src/lib/types.ts
- apps/web/src/pages/AdminShell.tsx
- apps/web/src/pages/Landing.tsx
- apps/web/src/pages/Markets.tsx
- apps/web/src/pages/Portfolio.tsx
- apps/web/src/pages/Stock.tsx
- apps/web/src/pages/admin/Controls.tsx
- apps/web/src/pages/admin/Overview.tsx
- docs/API_CONTRACT.md

## New files

- ai_models/diagnostics.py
- ai_models/walk_forward.py
- apps/backend/dealer/engine/telemetry.py
- apps/backend/dealer/market/live.py
- apps/backend/dealer/market/provider.py
- apps/backend/requirements-postgres.txt
- apps/backend/tests/test_feed.py
- apps/backend/tests/test_simulator.py
- docs/AUDIT.md
- docs/MARKET_DATA.md
