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

## C. News (optional; the news branch is OFF by default and is never evidence on crypto)
Free headlines are equity/general finance from other years: **no causal link to crypto in 2023** (plan 3.7). The news branch is a functional demo and a placebo control.
In the app it stays disabled unless a model card says `news_matched: true`.

| # | source | access | facts |
|---|---|---|---|
| H | Kaggle Benzinga analyst ratings | https://www.kaggle.com/datasets/miguelaenlle/massive-stock-news-analysis-db-for-nlpbacktests, file `analyst_ratings_processed.csv`; `pip install kaggle`, put YOUR token in `~/.kaggle/kaggle.json`, then `python -m ai_models.data.download_news kaggle` | REPORTED: 71.07 MB, 1,400,469 rows, columns `unnamed_0,title,date,stock`; dataset note: assume the article was published the **next** day for backtests. **UNVERIFIED**: the date range ("2009-2020") and timezone ("UTC-4"). Inspect the first rows and the hour-of-day histogram printed by `prepare-benzinga` before trusting any timezone. Content is Benzinga's (scraped): academic/non-commercial, cite |
| H2 | HF `Brianferrell787/financial-news-multisource` | `huggingface-cli login`, accept the terms, then `huggingface-cli download Brianferrell787/financial-news-multisource --repo-type dataset --include "data/<one subset>/*" --local-dir ai_models/storage/raw/news/hf` | REPORTED by a reviewer: gated, non-commercial research, 24 subsets, about 57 M rows, about 20.7 GB; `date` is UTC ISO8601, rows with day-level time carry `time_precision:"day"`. Download ONE subset only and re-read the card licence |
| I | FNSPID | HF `Zihan1004/FNSPID`, paper https://arxiv.org/abs/2402.06698 | REPORTED CC BY-NC 4.0, 29.6 GB repo (download only one news file, HEAD it first). Many rows have 00:00:00 time (day-level): daily context only |
| K | FinBERT weights | https://huggingface.co/ProsusAI/finbert (`pip install transformers`) | licence **CC BY-NC-SA 4.0** (VERIFIED via the HF API): fine for research, not commercial; adaptations share-alike. Labels 0=positive, 1=negative, 2=neutral. About 440 MB (UNVERIFIED) |
| L | Financial PhraseBank | HF / Kaggle mirrors | CC BY-NC-SA; URL UNVERIFIED; sanity check of FinBERT only |
| M | CryptoPanic free API, GDELT 2.0, RSS archives | | ALL UNVERIFIED for 2023 history. The only route to MATCHED crypto news; spike one day first |

Prepared schema (`news.parquet`): `news_id, published_at_utc, headline, tickers, source, raw_tz_assumed, time_precision, news_matched`. `score_news.py` scores each `news_id`
once (parquet cache), applies `published_at + 60 s <= t` availability and builds the 5-d per-step vector. **Not tested here:** the real FinBERT backend (no
transformers install/download in this session); the smoke run uses the clearly labelled `lexicon` stub.

## D. Synthetic data (smoke only)
`python -m ai_models.data.synthetic --start 2023-06-01 --end 2023-06-12 --hours 3` writes **SYNTHETIC** days (hidden slow alpha drives returns, trade-flow
imbalance and L1 size imbalance so that the models have something to learn). Use `--out artifacts/replay` for the backend demo store. Results on it prove only that the pipeline runs.

## E. Audit (`python -m ai_models.data.audit --config <cfg>`)
Per day: schema, crossed/locked books, non-positive prices or quantities, monotonic timestamps, 500 ms regularity, spread sanity (0-50 bp), gap share, coverage vs the median
(< 50% = error), NaNs. After features exist: fixed F=25 schema, train/val/test gap days, scaler fitted on train only (recomputed and compared), and a **causality test**
(features recomputed on a truncated series must equal the full-series values at the same row, i.e. no look-ahead). Writes `<run>/data_audit.json`, exits non-zero on error.
Checks from the plan not implemented yet: daily coverage < 50% *exclusion*, news timezone histogram test (printed by `prepare-benzinga`, judged by eye), news dedupe by 10-min window.
