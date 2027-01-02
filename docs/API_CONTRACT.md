# Build contract (MVP) — backend, web UI and ai_models must all follow this exactly

See [the operating guide](../docs/MARKET_DATA.md) for live data, replay, model compatibility and verification.

Subset of `docs/PROJECT_PLAN.md` (sections 4, 6, 9, 10) with pinned shapes. If the plan and this file differ, this file wins for the build.

## Layout
- `apps/backend/` — Python package `dealer` (FastAPI). Run: `cd apps/backend && uvicorn dealer.main:app --port 8000`.
- `apps/web/` — React 18 + TypeScript + Vite + Tailwind. Dev server port 5174. Vite proxies `/api` (HTTP and WebSocket) to `http://localhost:8000`.
- `ai_models/` — all model code, dataset links, training recipes, one training file `quoteo_train.py`, plus `serving/` and `export/` (the only other code) that connect a trained model to the app; the backend imports `ai_models.serving` and `ai_models.quoteo_train` (optional; backend falls back to the rule quoter).
- Existing `src/`, `frontend/`, `scripts/` (research pipeline) stay untouched unless a file is copied/adapted into `ai_models/`.

## Conventions
- Everything is under the `/api` prefix, including WebSockets (`/api/ws/...`). JSON. Money, prices and quantities are **strings** (Decimal) on the wire; timestamps are integer **milliseconds since epoch UTC** (`*_ms`) except candle `t` (seconds). Both `display_ts_ms` and `market_ts_ms` use original UTC market time.
- Errors: HTTP 4xx/5xx with `{"error":{"code","message","request_id"}}`. Codes: VALIDATION_ERROR, UNAUTHENTICATED(401), FORBIDDEN(403), CSRF_FAILED(403), NOT_FOUND(404), MARKET_HALTED(409), MARKET_PAUSED(409), KILL_SWITCH(409), MARKET_UNAVAILABLE(409), RATE_LIMITED(429), ACCOUNT_LOCKED(423), ORDER_NOT_CANCELLABLE(409), IDEMPOTENCY_MISMATCH(409). Orders rejected by risk checks are persisted and returned **200 with `status:"rejected"` and `reason_code`** (INSUFFICIENT_FUNDS, INSUFFICIENT_HOLDINGS, NO_HOLDINGS, QTY_TOO_LARGE, INVALID_QTY, PRICE_OUT_OF_RANGE, TOLERANCE_EXCEEDED, NO_LIQUIDITY, STALE_QUOTE).
- Auth: httpOnly cookie `dealer_session` (SameSite=Lax). `login` and `GET /auth/me` return `csrf_token`; every non-GET request sends header `X-CSRF-Token`. Argon2id hashes. Lock 15 min after 5 failed logins. Roles `trader`, `admin`. Admin-only routes are under `/api/admin/*`.
- Seed users created by `python -m dealer.cli seed` (documented in README, local demo only): trader `demo@dealer.local` / `Demo@12345` (virtual funds 100000 VUSD), admin `admin@dealer.local` / `Admin@12345`.
- Database: SQLAlchemy 2.x. `DATABASE_URL` env; default `sqlite:///./dealer.db` (WAL mode), Postgres supported by URL. Money columns `Numeric(24,8)`. A single engine task is the only writer of trading state; one DB transaction per command containing state change + ledger rows + engine event + explanation row.
- Instruments: `BTC`, `ETH`, `SOL` (crypto shown as instruments; UI must label them honestly, e.g. a small "crypto" tag, and the persistent badge "SIMULATION · VIRTUAL MONEY"). Market data = replay of a historical/synthetic book stepped every 500 ms of replay time; wall-clock rate = `speed` (1x default, 1 to 20).
- Demo data: `python -m dealer.cli make-demo-data` generates deterministic synthetic replay parquet into `artifacts/replay/`; `python -m dealer.cli import-bybit --symbol BTCUSDT --date 2023-06-01` registers real Bybit linear-perp replay files (ob500 rebuilt to a 500 ms grid with 5 book levels, written by the `ai_models` converter `--backend-out`) in the same format (documented in `ai_models/README.md` too). If no real data is present the backend auto-generates demo data on first start. Never claim synthetic data is real.

## Quote object (used everywhere)
```
{"version": 1042, "symbol":"BTC", "valid_until_ms": 1710000000500, "mid":"27412.50",
 "bids":[{"price":"27412.00","size":"0.40"},{"price":"27411.50","size":"0.60"}],
 "asks":[{"price":"27413.00","size":"0.40"},{"price":"27413.50","size":"0.60"}],
 "mode":"rule"|"model"|"fallback", "halted": false}
```
Version increments only when the quote changes. A level's `size` shrinks as fills consume it until the next version.

## REST
### Auth
- `POST /auth/register {email,password,display_name}` -> 201 `{user}` (registration open in demo mode; env `REGISTRATION=open|closed`).
- `POST /auth/login {email,password}` -> `{user, csrf_token}`; `POST /auth/logout`; `GET /auth/me` -> `{user, csrf_token}`.
- `user` = `{id, email, display_name, role, created_at_ms}`.

### Market (trader, logged in)
- `GET /instruments` -> `[{symbol,name,kind:"crypto",tick,lot,price_dp,qty_dp,max_order_qty,min_notional,status:"open"|"paused"|"halted",data_available:boolean}]`. `data_available=false` means the loaded replay has no file for that symbol (e.g. ETH/SOL with a BTC-only Bybit dataset): its quote is halted with an empty book and order placement returns 409 `MARKET_UNAVAILABLE`.
- `GET /replay/clock` -> `{display_ts_ms, session_label, status:"running"|"paused"|"halted"|"closed", speed, market_open:true}`
- `GET /market/{sym}` -> `{symbol, ltp, prev_close, change, change_pct, day_high, day_low, volume, quote:<Quote>, as_of_seq}`
- `GET /market/{sym}/candles?tf=5s|1m|5m|15m&limit=300` -> `[{t,o,h,l,c,v}]` oldest first, never later than the replay clock.
- `GET /market/{sym}/trades?limit=50` -> `[{t_ms,price,qty,side:"buy"|"sell"}]`
- `GET /news/{sym}?limit=20` -> `[{id,headline,source,published_ms,sentiment:{label:"positive"|"negative"|"neutral",score:"0.31"},illustrative:true}]` only items already "shown" at the replay clock.
- `GET /watchlist` -> `{symbols:[...]}`; `PUT /watchlist {symbols:[...]}`.
### Orders
- `POST /orders/preview {symbol,side:"BUY"|"SELL",type:"MARKET"|"LIMIT",qty,limit_price?,tolerance_bp}` -> `{quote_version, expires_at_ms, est_avg_price, est_notional, est_fee, funds_after, holdings_after, levels:[{level,price,qty}], warnings:[...], can_submit:boolean, blocking_reason?:code}`
- `POST /orders` header `Idempotency-Key` (uuid). Body `{symbol,side,type,qty,limit_price?,tolerance_bp,quote_version}` -> `Order`.
- `Order` = `{id,symbol,side,type,qty,limit_price,status:"open"|"partly_filled"|"filled"|"cancelled"|"rejected"|"expired",filled_qty,avg_price,fee,reason_code,reason_text,fills:[{level,qty,price,fee}],created_ms,updated_ms}`
- `GET /orders?status=open|all&limit=50&cursor=` -> `{items:[Order],next_cursor}`; `GET /orders/{id}` -> `{order:Order,timeline:[{t_ms,event,detail}]}`; `DELETE /orders/{id}` -> `Order`.
- Market order fills level by level against the posted quote; anything beyond posted size or beyond tolerance is cancelled and reported (final `filled` or `partly_filled`/`cancelled` with `reason_code`). Limit order that does not cross rests until the AI quote reaches the price or the user cancels.
### Portfolio
- `GET /holdings` -> `{items:[{symbol,qty,avg_price,last_price,value,pnl,pnl_pct,day_change}],total_value,total_pnl}`
- `GET /funds` -> `{currency:"VUSD",cash,reserved,available,holdings_value,total_equity,starting_funds}`
- `GET /funds/statement?limit=50&cursor=` -> `{items:[{t_ms,type,amount,balance_after,ref}],next_cursor}`
- `POST /funds/reset` -> funds object above (restores starting funds, max 3/day).
- `GET /trades/{fill_id}` -> trader-safe trade detail `{fill_id,order_id,symbol,side,qty,price,fee,t_ms,quote_seen:Quote,plain_text:"You bought 0.30 BTC at ..."}` (never AI inventory, predictions or profit).

## Admin (role admin, CSRF)
- `GET /admin/overview` -> `{net_profit, spread_earned, inventory_effect, fees, restock_cost, unexplained, equity, cash, inventory:[{symbol,qty,avg_cost,mark,value,limit_min,limit_max}], fills_today, volume_today, status:{quoter_mode,model_version,kill_switch,replay_status,data_age_ms,fallback_count}, alerts:[Alert], series:{t:[ms],net_profit:[..],inventory:[..]} }`
- `GET /admin/inventory` -> `{items:[{symbol,qty,avg_cost,mark,value,unrealised,limit_min,limit_max,utilisation_pct}],series:[{t_ms,qty,value}],restocks:[{t_ms,kind,qty,price,fee,cost}]}`
- `GET /admin/pnl?by=session|hour` -> `{rows:[{label,spread_earned,inventory_effect,fees,restock_cost,net}],total:{...},drawdown_pct,series:[{t_ms,net}]}`. Identity: `net = spread_earned + inventory_effect + fees_income - restock_cost` and `unexplained = ledger_net - net` is shown (must be 0.00).
- `GET /admin/capital` -> `{cash,reserved,stock_value,equity,low_cash_alert_level,events:[{id,t_ms,type:"deposit"|"withdraw",amount,admin,reason}]}`; `POST /admin/capital {amount,type,reason}` (deposit is never profit).
- `GET /admin/risk` -> `{limits:{max_inventory,min_inventory,max_order_qty,max_user_position,max_distance_bp,max_daily_loss,stale_data_ms,model_timeout_ms},usage:{...},breaches:[...],meters:{data_age_ms,inference_ms,step_ms}}`; `PUT /admin/limits {limits:{...},reason}` (audited).
- `GET /admin/quotes/live` -> `{quote:<Quote>,raw_quote,adjustments:[text],reference:{best_bid,best_ask,mid},signals:{"10s":{up,flat,down},"1m":{...},"2m":{...},"5m":{...}},model:{mode,version,latency_ms,fallback_reason}}`
- `POST /admin/quoter {mode:"model"|"rule"}`; `POST /admin/kill {reason,password}`; `POST /admin/resume`; `POST /admin/restock {symbol,qty}`; `POST /admin/destock {symbol,qty}`; `POST /admin/replay {action:"play"|"pause"|"restart"|"speed",speed?}`; `POST /admin/news/toggle {on}`.
- `GET /admin/models` -> `[{id,name,kind,created,metrics,active,path}]`; `POST /admin/models/{id}/activate` (scans `artifacts/models/*/model_card.json`).
- `GET /admin/logs?outcome=&side=&min_pnl=&flagged=&limit=50&cursor=` -> `{items:[LogRow],next_cursor}`; `LogRow={fill_id,t_ms,user,symbol,side,qty,price,spread_earned,pnl_1m,summary}`. `GET /admin/logs/{fill_id}` -> `LogDetail` below. `POST /admin/logs/{fill_id}/flag {note}`.
- `GET /admin/users`, `POST /admin/users/{id}/disable|enable|unlock|reset`; `GET /admin/audit?limit=&cursor=`; `GET /admin/alerts`, `POST /admin/alerts/{id}/ack`.

### LogDetail (the per-transaction explanation; built from stored numbers by templates, no LLM)
```
{"fill_id":..,"headline":"Sold 0.30 BTC to user U-17 at 27413.00 (AI inventory 4.20 -> 3.90)",
 "sections":[
  {"kind":"FACT","title":"Market at the time","lines":["Best bid 27412.00, best ask 27413.00, mid 27412.50"]},
  {"kind":"MODEL","title":"What the model saw and output","lines":["Chance of a rise: 46% (10s), 41% (1m), 35% (2m), 33% (5m)","Model proposed centre -0.4 bp, half-spread 1.8 bp"]},
  {"kind":"RULE","title":"Checks applied","lines":["All risk checks passed, no changes"]},
  {"kind":"FACT","title":"Quotes posted","lines":["Bids: 0.40 @ 27412.00, 0.60 @ 27411.50","Asks: ..."],"taken":{"side":"ask","level":1,"qty":"0.30"}},
  {"kind":"FACT","title":"Result","lines":["Spread earned +0.15 vs mid","1 minute later mid was 27412.20 -> this trade -0.09 in total"]} ],
 "mark_outs":{"10s":"..","1m":"..","5m":".."},"quote_version":1042,"model_version":"rule-foic-v1","balances":{"cash_before":..,"cash_after":..,"inventory_before":..,"inventory_after":..}}
```
Wording rules: FACT/RULE/MODEL kinds are labelled in the UI; never state a reason for a neural-net output beyond listing its numbers.

## WebSocket (cookie auth, Origin allow-list)
Envelope `{channel,seq,type,ts_ms,data}`; `seq` per connection; server heartbeat message `{type:"hb"}` every 5 s.
- `/api/ws/market?symbols=BTC,ETH,SOL`: `tick` (`data` = same as `GET /market/{sym}` snapshot, sent when quote or ltp changes, conflated to at most 4/s), `clock`, `news`, `status`.
- `/api/ws/user`: `order_update` (Order), `fill`, `funds` (funds object).
- `/api/ws/admin` (admin): `pnl_tick`, `inventory`, `decision` (sampled 1/s), `alert`.
On reconnect the client refetches snapshots; a message with `type:"resync"` means do the same.

## Quoter / model serving interface (backend <-> ai_models)
Backend tries `from ai_models.serving import load_quoter`; `load_quoter(model_dir) -> ModelQuoter`; if import or load fails, or inference exceeds `model_timeout_ms` (150), the rule quoter (FOIC/LTIIC) is used and `fallback_reason` is logged.
```
class ModelQuoter:
    name: str; version: str
    def predict(self, state: dict) -> dict
# state (all floats, bp = basis points of mid):
#   mid, spread_bp, imbalance, micro_minus_mid_bp, ret_10s_bp, ret_1m_bp, ret_5m_bp, vol_1m_bp,
#   flow_imbalance_10s, inventory_norm (inventory / max_inventory, in [-1,1]), cash_norm,
#   news (RAW 5-d vector, identical to training's train/score_news.py features; zeros + news_on=0 when news is off or the card has news disabled):
#     news_score (decayed sum of visible scores, 30-min half-life, unbounded), news_count_30m, news_mins_since_last (cap 240; 240 if none),
#     has_news(0/1 = count_30m>0), news_max_abs (max |score| in last 30 min), news_on(0/1). Headlines visible from published+60 s.
#     Older states with only news_score+has_news are still accepted. Scores are synthetic/illustrative in the demo backend.
#   plus "window": list of the exact exported sequence of feature vectors with matching "window_ts_ms", "feature_names": [...]
#     (window = the F = len(ai_models FEATURE_NAMES) = 45 training features; when it cannot be built the state carries
#      "degraded": "<reason>" instead, no window is sent, and the backend uses the rule quoter (mode "fallback"))
# returns:
#   {"center_bp": float, "half_spread_bp": float, "bid_split": float in [0,1], "ask_split": float in [0,1],
#    "signals": {"10s":{"up":p,"flat":p,"down":p},"1m":{..},"2m":{..},"5m":{..}} (optional)}
```
Backend clamps outputs (spread >= 1 tick, |center| <= max_distance_bp, splits in [0,1]) and records raw vs adjusted. The rule quoter has the same signature (`dealer.quoter.rule`). Model directories: `artifacts/models/<name>/{model_card.json, ...weights}`. `model_card.json` = `{name,kind,version,created,data,metrics,feature_names,files}`.

## Design requirements (web)
Dark-first fintech look with a polished light theme; responsive (phones stack, ticket becomes a bottom sheet); permanent "SIMULATION · VIRTUAL MONEY" badge; Buy blue / Sell red plus words; flashing price ticks (green/red), depth ladder of the 2+2 quote levels with size bars, countdown ring for quote validity, skeleton loaders, empty states with guidance, toasts, stale-connection banner, keyboard shortcuts (B, S, Esc), first-run guided tour, accessible (labels, focus rings, contrast). Trader never sees AI inventory, predictions or profit. Own brand name and logo (do not copy Zerodha/Groww branding): product name **"Quoteo"**.

## Data-source labels
`data_source` (market/status payloads) is `"Historical Bybit replay"` when the replay manifest has `synthetic=false` and a Bybit venue, with separate labels for other historical replay, synthetic demo data and live data. `/admin/overview` status also carries `data_synthetic` (bool) and `symbols_with_data` (list of symbols that have replay files).

## Feed additions

- `POST /api/admin/source?mode=live|demo|replay` requires admin and CSRF. Optional JSON body `{"reason":"Market demo"}`. Six changes per admin per minute. Changing source cancels open orders and starts a feed session.
- `GET /api/admin/predictions?limit=20` returns recent decisions for the current session (1–100). Dealer state stays admin-only.
- Clock, market and market socket updates carry feed status. Market snapshots include reference bids, asks, spread and volatility separately from executable dealer quotes. Admin overview exposes `status.feed`. Holdings add `realised_before_fees`.
- `GET /api/readyz` returns 503 for unhealthy data. Live source label is `LIVE DATA – SIMULATED TRADING`.
