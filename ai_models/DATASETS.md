# Datasets (all free)

Every fact below is copied from `docs/PROJECT_PLAN.md` section 3 and Appendix A. **VERIFIED** = checked by an HTTP request / header read by the
plan author; **REPORTED** = taken from a mirror page or a reviewer; **UNVERIFIED** = not checked. Items marked "tested here" were also exercised by the code in this folder.

Fixed feature schema: **L1 + trades, F = 25** (`ai_models/common.py: FEATURE_NAMES`). Deeper books (Tardis L5, self-collected depth-5) are used only for an L1-vs-L5
sensitivity check, never mixed into training.

## A. Primary: Binance USD-M futures daily archives (bookTicker + aggTrades)
| item | value |
|---|---|
| URL pattern | `https://data.binance.vision/data/futures/um/daily/<kind>/<SYM>/<SYM>-<kind>-<YYYY-MM-DD>.zip` and `<same>.zip.CHECKSUM` (`kind` = `bookTicker` or `aggTrades`) |
| bookTicker header | VERIFIED: `update_id,best_bid_price,best_bid_qty,best_ask_price,best_ask_qty,transaction_time,event_time` (epoch ms) |
| aggTrades header | futures: `agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker` (expected; the converter handles header or no header). `is_buyer_maker=false` means buyer aggressor |
| Use aggTrades, NOT `trades` | the raw `trades` file has another schema (`id,price,qty,quote_qty,time,is_buyer_maker`) and no converter here |
| Verified range | BTCUSDT 2023-05-16 .. **2024-03-30**; **2024-04-01 and 2025-06-01 return 404** (the archive stopped). SOLUSDT starts 2023-05-16; ETHUSDT and BNBUSDT return 200 for 2023-06-01 (first day not checked) |
| Sizes (2023-06-01, VERIFIED Content-Length) | BTC bookTicker 139.6 MB, aggTrades 13.1 MB; ETH 85.2 MB; SOL 23.0 MB; BNB 19.1 MB. 2024-03-30 BTC = 87.8 MB. About 16 GB for 60 days of all four symbols |
| Licence / terms | repo MIT; data terms are in the binance-public-data terms document (NOT read). Treat as research / non-commercial and attribute Binance |
| Checksum | `<sha256>  <filename>` (two spaces) VERIFIED. `download_binance.py` verifies every file |
| Caveats | Level 1 only (no queue position, no depth). Spot has **no** bookTicker/bookDepth directories (VERIFIED). One calm 2023 window (BTC about 25-31k); optional second window 2024-02-01..2024-02-14 |
| **Tested here** | `BNBUSDT 2023-06-01` bookTicker + aggTrades downloaded (checksum OK) and converted: 1,419,245 book rows -> 172,800 buckets, no gaps, spread 0.33 bp. BTC/ETH/SOL were not downloaded in this session |

```bash
# list the first archive keys (VERIFIED to work)
python -m ai_models.data.download_binance --symbol ETHUSDT --list
# one-day smoke test (about 155 MB for BTC), resumable, checksum-verified
python -m ai_models.data.download_binance --symbol BTCUSDT --start 2023-06-01 --end 2023-06-01
python -m ai_models.data.convert_binance  --symbol BTCUSDT --start 2023-06-01 --end 2023-06-01
# full plan window (60 days). Raw zips are deleted after conversion; replay store is about 100 MB per symbol
python -m ai_models.data.download_binance --symbol BTCUSDT --start 2023-06-01 --end 2023-07-30
python -m ai_models.data.convert_binance  --symbol BTCUSDT --start 2023-06-01 --end 2023-07-30 --delete-raw
# equivalent plain curl
B=https://data.binance.vision/data/futures/um/daily; S=BTCUSDT; D=2023-06-01
curl -fO $B/bookTicker/$S/$S-bookTicker-$D.zip; curl -fO $B/bookTicker/$S/$S-bookTicker-$D.zip.CHECKSUM
shasum -a 256 -c $S-bookTicker-$D.zip.CHECKSUM
```
Missing days are written to `<raw>/missing.log`. Re-running skips verified files and resumes partial `.part` files (HTTP Range).

### Replay store (what the converter writes, what the backend reads)
`<out>/<SYM>/<YYYY-MM-DD>.parquet`, one row per 500 ms bucket, UTC, `ts_ms` = bucket **end** (epoch ms). Default `ai_models/storage/replay/`; pass `--out artifacts/replay`
to feed the backend directly (`dealer.cli import-binance` writes the same format).

| column | type | meaning |
|---|---|---|
| ts_ms | int64 | bucket end |
| bid_px, bid_qty, ask_px, ask_qty | float64 | last L1 update in the bucket, forward-filled |
| mid, spread, microprice | float64 | derived |
| stale_ms | int32 | age of the last L1 update (bucket granularity) |
| n_quote_updates | int16 | L1 updates in the bucket |
| trade_n, trade_vol, trade_buy_vol, trade_sell_vol | int32/float64 | aggressor-side volumes |
| last_px, vwap | float64 | trade stats (forward-filled last price) |
| gap_flag | bool | bucket inside a stretch with no L1 update for more than 5 s (episodes may not cross it) |
| trade_min_px, trade_max_px | float64 | extra columns used by the env's fill model (NaN if no trade) |

Parquet metadata key `quoteo_meta` records `synthetic: true/false`; `<SYM>/MANIFEST.json` repeats it. Synthetic data lives in `storage/replay_synthetic/` and is never mixed with real data.

## B. Optional / secondary
| # | source | URL | status |
|---|---|---|---|
| C | Binance `bookDepth` | `.../futures/um/daily/bookDepth/<SYM>/...`, header `timestamp,percentage,depth,notional` (VERIFIED, 337 KB for BTC 2023-06-01) | percentage-depth every about 30 s, **not** an order book. Coarse liquidity feature only; not used by the models |
| F | Tardis.dev free first-of-month samples | `https://datasets.tardis.dev/v1/binance-futures/book_snapshot_5/2023/06/01/BTCUSDT.csv.gz` (34.8 MB) and `.../quotes/2023/06/01/BTCUSDT.csv.gz` (27.6 MB) | VERIFIED HTTP 200 without a key for the first day of a month; 2023/06/02 returns 401. True-L5 validation day for the sensitivity check; check Tardis terms before redistribution |
| E | Self-collected depth-5 | `scripts/collect_binance_lob.py` in the old research pipeline (WebSocket) | optional; needs a machine running 24/7 |
| G | LOBSTER free samples | https://lobsterdata.com/info/DataSamples.php | UNVERIFIED (JS shell only). Fixtures at most |
| N | Crypto Lake sample | `pip install lakeapi`; `lakeapi.use_sample_data(anonymous_access=True)` | REPORTED; sample symbols/dates UNVERIFIED |
| J | Alpaca free tier | https://docs.alpaca.markets/docs/historical-stock-data-1 | free plan = IEX feed only (about 2.5% of volume), key required; only for the equity fallback path |
| rejected | NSE bhavcopy, FI-2010 | | no free intraday ticks / normalised data cannot drive a simulator |

## REQUIRED datasets (the whole default pipeline needs exactly these)
Run every command from the **repo root** (the folder that contains `ai_models/`), with `ai_models/.venv` active or `make -C ai_models <target>`.

| # | dataset | command | size | status |
|---|---|---|---|---|
| 1 | Binance USD-M `bookTicker` (daily zips) | `python -m ai_models.data.download_binance --symbol BTCUSDT --start 2023-06-01 --end 2023-07-30` | about 60 days, several GB of zips (deleted after conversion) | listing + one-day download VERIFIED (section A) |
| 2 | Binance USD-M `aggTrades` (daily zips) | same command as 1 (downloads both); then `python -m ai_models.data.convert_binance --symbol BTCUSDT --start 2023-06-01 --end 2023-07-30 --delete-raw` | replay store about 100 MB | VERIFIED (section A) |
| 3 | HF `Brianferrell787/financial-news-multisource`, folder `data/yahoo_finance_felixdrinkall/` | `huggingface-cli login` (once, accept the terms on the dataset page; gated, automatic approval, research use only), then `make -C ai_models news` or the three commands below | one parquet shard, about 31 MB (file list VERIFIED through the public HF API) | **download, schema and 2023-06/07 coverage NOT VERIFIED: nobody has logged in and read the data yet. Run `verify`.** |
| 4 | FinBERT weights `ProsusAI/finbert` | downloaded automatically on first `score_news` (cached in `~/.cache/huggingface`) | about 440 MB | VERIFIED: ran on dummy headlines, labels (pos, neg, neu) correct, about 370 headlines/s on a 10-core laptop CPU, batch 32 |

News commands (HF subset, from the repo root):
```bash
huggingface-cli login                                   # paste YOUR read token in your terminal; never in a chat
python -m ai_models.data.download_news hf --subset yahoo_finance_felixdrinkall
python -m ai_models.data.download_news prepare-hf --start 2023-06-01 --end 2023-07-31      # -> ai_models/storage/news/news.parquet
python -m ai_models.data.download_news verify --start 2023-06-01 --end 2023-07-30          # EXITS 1 if any day has < 20 headlines
```
`verify` prints per-day headline counts and the hour-of-day (UTC) histogram. **Coverage of 2023-06 and 2023-07 must be confirmed with this command before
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
| rejected | Kaggle Benzinga analyst ratings | ends about 2020, no overlap with the 2023 Binance window |
| not required | FNSPID, Tardis, CryptoPanic / GDELT (the only route to MATCHED crypto news, unverified for 2023) | out of the required set |

Smoke and synthetic configs use SYNTHETIC headlines (`download_news synthetic`, source `synthetic`) and the clearly labelled `lexicon` stub, never FinBERT.

## D. Synthetic data (smoke only)
`python -m ai_models.data.synthetic --start 2023-06-01 --end 2023-06-12 --hours 3` writes **SYNTHETIC** days (hidden slow alpha drives returns, trade-flow
imbalance and L1 size imbalance so that the models have something to learn). Use `--out artifacts/replay` for the backend demo store. Results on it prove only that the pipeline runs.

## E. Audit (`python -m ai_models.data.audit --config <cfg>`)
Per day: schema, crossed/locked books, non-positive prices or quantities, monotonic timestamps, 500 ms regularity, spread sanity (0-50 bp), gap share, coverage vs the median
(< 50% = error), NaNs. After features exist: fixed F=25 schema, train/val/test gap days, scaler fitted on train only (recomputed and compared), and a **causality test**
(features recomputed on a truncated series must equal the full-series values at the same row, i.e. no look-ahead). Writes `<run>/data_audit.json`, exits non-zero on error.
Checks from the plan not implemented yet: daily coverage < 50% *exclusion*, (news dedupe by 10-min window is now done in `prepare-hf`).
