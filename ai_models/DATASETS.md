# Datasets (all free)

All downloading and conversion below is done by stages of the single training file `ai_models/quoteo_train.py` (`data`, `news-download`); see `ai_models/README.md` for commands, data-size guide and measured (modest) accuracy. Older per-module names (`download_bybit`, `convert_bybit`, `download_news`, `score_news`) mean those stages.

Facts below were checked against the Bybit endpoints and the code in this folder (the older `docs/PROJECT_PLAN.md` data sections describe a superseded source). **VERIFIED** = checked by an HTTP request / header read by the
plan author; **REPORTED** = taken from a mirror page or a reviewer; **UNVERIFIED** = not checked. Items marked "tested here" were also exercised by the code in this folder.

Fixed feature schema: **Bybit 5-level book + trades, F = 45** (`ai_models/quoteo_train.py: FEATURE_NAMES`, append-only; the first 25 are the original L1 + trades features). Scaler and models are keyed by a hash of these names.

## A. Primary and only market data: Bybit linear USDT perpetuals
| item | value |
|---|---|
| Order book URL | `https://quote-saver.bycsi.com/orderbook/linear/<SYM>/<YYYY-MM-DD>_<SYM>_ob500.data.zip` (zip holds one `.data` file of JSON lines `{"topic","type":"snapshot"\|"delta","ts":ms,"data":{"s","b","a","u","seq"},"cts"}`) |
| Trades URL | `https://public.bybit.com/trading/<SYM>/<SYM><YYYY-MM-DD>.csv.gz` (header `timestamp,symbol,side,size,price,tickDirection,trdMatchID,grossValue,homeNotional,foreignNotional,RPI`; `timestamp` is epoch SECONDS, `side` = taker side) |
| Range | ob500 files exist 2023-01-18 .. 2025-08-20 (ob200 returns 404 in 2023, so ob500 is used). Symbols: BTCUSDT primary; ETHUSDT and SOLUSDT for the app replay |
| Book facts (measured on real days) | UTC days; about 860k messages/day; `u` increases by 1 per delta; 2 snapshots per day (start and next midnight), the first about 1.45 s after midnight; `qty "0"` deletes a level |
| Sizes | about 100 MB per book zip per day, about 660 MB unzipped (transient, inside the converter); trades are small. 22 days of zips is about 2.6 GB and is deletable (`--delete-raw`) |
| Integrity | Bybit publishes **no checksums**. the `data` stage checks Content-Length equality, zip/gzip CRC, MD5 against the ETag when the ETag is a plain 32-hex MD5, and writes a local `<file>.ok` sidecar holding the sha256. Re-running skips verified files and resumes partial downloads |
| Licence / terms | **Not read by the authors and no licence text found.** Treat the data as private research use: do not redistribute the data or models derived from it, and read Bybit's terms yourself before any other use |
| Fees | Bybit linear perp VIP0 maker 0.02% (2 bp), taker 0.055% (5.5 bp): **UNVERIFIED**, check the current schedule. Run every evaluation at 0, 1 and 2 bp |
| Caveats | one calm 2023 window (BTC about 25-31k), so results carry a regime-dependence warning; no order ids, so queue position is a heuristic (`env.fill_mode: queue_aware`) |

```bash
# check availability / sizes without downloading
ai_models/.venv/bin/python ai_models/quoteo_train.py data --symbol BTCUSDT --start 2023-06-01 --end 2023-06-01 --check
# one-day test, then the 22-day window (book + trades, verified, converted; --delete-raw removes the raw files afterwards)
ai_models/.venv/bin/python ai_models/quoteo_train.py data --start 2023-06-01 --end 2023-06-01 --backend-out artifacts/replay --delete-raw
ai_models/.venv/bin/python ai_models/quoteo_train.py data --start 2023-06-01 --end 2023-06-22 --backend-out artifacts/replay --delete-raw
```
Conversion takes about 14-15 s per day in pure Python. Use `--kinds book` or `--kinds trades` to download one kind, `--jobs N` to convert days in parallel, `--overwrite` to rebuild.

### Replay store (what the converter writes, what the backend reads)
`<out>/<SYM>/<YYYY-MM-DD>.parquet`, one row per 500 ms bucket, UTC, `ts_ms` = bucket **end** (epoch ms). Default `ai_models/storage/replay/`; `--backend-out artifacts/replay` additionally writes the backend store (`BTC_<date>.parquet` plus a per-trade file, including the 5 levels). A bucket uses only messages with `ts <= bucket end` (causal).

| column | meaning |
|---|---|
| ts_ms | bucket end |
| bid_px, bid_qty, ask_px, ask_qty | LEVEL 1 at bucket end, forward-filled |
| bid_px2..5, bid_qty2..5, ask_px2..5, ask_qty2..5 | levels 2-5 |
| bid_dep_05bp/1bp/2bp/5bp, ask_dep_* | cumulative quantity within X bp of the mid, from the FULL 500-level book |
| ofi_l1, ofi_l5 | event-based order-flow imbalance accumulated in the bucket (level 1; levels 1-5) |
| mid, spread, microprice, stale_ms, n_quote_updates | derived |
| trade_n, trade_vol, trade_buy_vol, trade_sell_vol, last_px, vwap, trade_min_px, trade_max_px | trades in the bucket (t-500, t] |
| gap_flag | set on a `u` gap, out-of-order ts, a mid-day re-sync snapshot, a crossed/locked/empty book, or a stretch without updates (episodes may not cross it) |

Parquet metadata `quoteo_meta`: `{"synthetic": false, "venue": "bybit", "levels": 5, "source_depth": "ob500"}`. Synthetic data lives in `storage/replay_synthetic/` and is never mixed with real data.

## B. Optional / not used
| source | status |
|---|---|
| Tardis.dev free first-of-month samples | optional validation only; check Tardis terms. Not part of training |
| LOBSTER free samples, Crypto Lake sample | UNVERIFIED, fixtures at most |
| Alpaca free tier | equity fallback path only (IEX feed, key required) |
| rejected | NSE bhavcopy, FI-2010 (no free intraday ticks / normalised data cannot drive a simulator) |

## REQUIRED datasets (the whole default pipeline needs exactly these)
Run every command from the **repo root** (the folder that contains `ai_models/`), with `ai_models/.venv` active.

| # | dataset | command | size | status |
|---|---|---|---|---|
| 1 | Bybit `ob500` book zips (BTCUSDT) | `python ai_models/quoteo_train.py data --start 2023-06-01 --end 2023-06-22 --delete-raw` (downloads book + trades, then converts) | about 100 MB per day (about 2.6 GB for 22 days, deleted after conversion) | one-day download and conversion VERIFIED (section A) |
| 2 | Bybit trades `csv.gz` (BTCUSDT) | same command as 1 | a few MB per day; replay store about 100 MB total | VERIFIED (section A) |
| 3 | HF `Brianferrell787/financial-news-multisource`, folder `data/yahoo_finance_felixdrinkall/` | `huggingface-cli login` (once, accept the terms on the dataset page; gated, automatic approval, research use only), then `python ai_models/quoteo_train.py news-download --start 2023-06-01 --end 2023-06-22` | one parquet shard, about 31 MB (file list VERIFIED through the public HF API) | **download, schema and 2023-06/07 coverage NOT VERIFIED: nobody has logged in and read the data yet. Run `verify`.** |
| 4 | FinBERT weights `ProsusAI/finbert` | downloaded automatically on first `news-score` (cached in `~/.cache/huggingface`) | about 440 MB | VERIFIED: ran on dummy headlines, labels (pos, neg, neu) correct, about 370 headlines/s on a 10-core laptop CPU, batch 32 |

News commands (HF subset, from the repo root):
```bash
huggingface-cli login                                   # paste YOUR read token in your terminal; never in a chat
python ai_models/quoteo_train.py news-download --start 2023-06-01 --end 2023-06-22        # download + prepare + verify in one stage
python ai_models/quoteo_train.py news-download --verify-only --start 2023-06-01 --end 2023-06-22   # EXITS 1 if any day has < 20 headlines
```
`verify` prints per-day headline counts and the hour-of-day (UTC) histogram. **Coverage of 2023-06-01..22 must be confirmed with this command before
training**; if it fails the subset does not cover the window (change `data.start/end` or disable news). Not claimed by this repo.

## C. News branch: what it is, honestly
The required news is **stock news (Yahoo Finance), not crypto news**. It is used as **market-wide sentiment**: all tickers are aggregated into one stream, scored by FinBERT,
and turned into the 5-d news vector (decayed score with a 30-min half-life, headline count in the last 30 min, minutes since the last headline, has-news flag, max |score| in the
last 30 min). It is **not ticker-matched to the traded crypto** (`news_matched=false`, `news_scope="market_wide"`); the model card says `news.scope = "market_wide"`.
Experiment E2 (news) vs E1 and the placebo E2p (same arrival times, scores shuffled across headlines) measure whether it helps. **No news-alpha claim is made.**
Only headlines with `published + 60 s <= t` are visible at step t. Rows with day-level `time_precision` are excluded (no intraday time); the same headline within 10 minutes is deduplicated.

Prepared schema (`news.parquet`): `news_id, published_at_utc, headline, tickers, source, raw_tz_assumed ('UTC'), time_precision, news_matched (false), news_scope ('market_wide')`.
Schema assumptions about `extra_fields` (keys `stocks`, `time_precision`, `publisher`) come from the dataset card and are **UNVERIFIED** until a real shard is read; `prepare-hf` prints the
`time_precision` values it finds so you can check.

| # | source | status |
|---|---|---|
| K | FinBERT weights https://huggingface.co/ProsusAI/finbert | licence **CC BY-NC-SA 4.0** (VERIFIED via the HF API): research only; adaptations share-alike |
| rejected | Kaggle Benzinga analyst ratings | ends about 2020, no overlap with the 2023 window |
| not required | FNSPID, Tardis, CryptoPanic / GDELT (the only route to MATCHED crypto news, unverified for 2023) | out of the required set |

Smoke and synthetic configs use SYNTHETIC headlines (`news-download --source synthetic`, source `synthetic`) and the clearly labelled `lexicon` stub, never FinBERT.

## D. Synthetic data (smoke only)
`python ai_models/quoteo_train.py synthetic --start 2023-06-01 --end 2023-06-12 --hours 3` writes **SYNTHETIC** days (hidden slow alpha drives returns, trade-flow
imbalance and L1 size imbalance so that the models have something to learn). Use `--out artifacts/replay` for the backend demo store. Results on it prove only that the pipeline runs.

## E. Audit (`python ai_models/quoteo_train.py audit`)
Per day: schema, crossed/locked books, non-positive prices or quantities, monotonic timestamps, 500 ms regularity, spread sanity (0-50 bp), gap share, coverage vs the median
(< 50% = error), NaNs. After features exist: fixed F=45 schema, train/val/test gap days, scaler fitted on train only (recomputed and compared), and a **causality test**
(features recomputed on a truncated series must equal the full-series values at the same row, i.e. no look-ahead). Writes `<run>/data_audit.json`, exits non-zero on error.
Checks from the plan not implemented yet: daily coverage < 50% *exclusion*, (news dedupe by 10-min window is now done in `prepare-hf`).
