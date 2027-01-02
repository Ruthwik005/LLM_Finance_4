# Quoteo — AI market-maker trading simulator

See [the operating guide](docs/MARKET_DATA.md) for live data, replay, model compatibility and verification.

A broker-style web app (in the spirit of Zerodha / Groww, with its own brand) where traders buy and sell with **virtual money**. Instead of an exchange, every order is filled by a **rule-based or AI market maker** that posts two bid and two ask prices, keeps an inventory and a budget, and earns the spread. An admin control room shows inventory, profit and loss, risk limits, model versions, and a plain-language explanation of every transaction.

> **Simulation only.** Virtual money, historical, synthetic or public live data. Orders stay inside Quoteo. Nothing here is investment advice. The spread is not guaranteed profit: price moves on held inventory can outweigh it.

Based on the IMM paper (Imitative Market Maker, IJCAI 2024), extended with multi-head attention, SAC with behaviour cloning and FinBERT news features.

## What is in the repo

| Folder | What it is |
|---|---|
| [`apps/backend`](apps/backend/README.md) | FastAPI dealer: replay clock, matching engine, double-entry ledger, risk checks, auth, REST + WebSocket API |
| [`apps/web`](apps/web/README.md) | React + TypeScript UI: trader app and admin control room |
| [`ai_models`](ai_models/README.md) | One resumable training file (`quoteo_train.py`, Colab notebook included), dataset links, plus `export/` and `serving/` that connect models to the app |
| [`docs`](docs/PROJECT_PLAN.md) | Full project plan and the API contract the three parts are built against ([`API_CONTRACT.md`](docs/API_CONTRACT.md)) |

## Quick start

Backend (port 8000):

```bash
cd apps/backend
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m dealer.cli seed
.venv/bin/uvicorn dealer.main:app --port 8000
```

Web (port 5174):

```bash
cd apps/web
npm install && npm run dev
```

Open http://localhost:5174. Local demo logins (created by `dealer.cli seed`): trader `demo@dealer.local` / `Demo@12345`, admin `admin@dealer.local` / `Admin@12345`.

On first start the backend generates **synthetic** demo market data if none exists. It is labelled synthetic and is not real performance.

## Models

The app runs with a rule-based quoter out of the box. To train and plug in AI models, follow [`ai_models/README.md`](ai_models/README.md) (single training file, Colab/terminal commands, resume, data-size guide, honest accuracy; datasets in [`ai_models/DATASETS.md`](ai_models/DATASETS.md)); exported models appear in the admin Model Centre and fall back to the rule quoter on timeout or bad output.

## Honest status

- The shipped smoke model only proves the pipeline works end to end; it has no trading skill.
- Market data is **Bybit only** (linear USDT perps; `ob500` order book with 5 levels plus trades, 45 features). The free Bybit archives carry no licence text: treat them as private research data and read Bybit's terms.
- A first real run on 22 BTCUSDT days found learned policies did NOT beat the tuned LTIIC rule, every quoter lost money even at zero fees (fill rate 0.6-1%, mostly adverse fills; the 2 / 5.5 bp VIP0 fees are UNVERIFIED and would only make it worse), the encoder gave no gain over a linear probe, the 10 s signal score is inflated by the 0 bp flat class, and the dealer gate passes on a synthetic simulator only. Treat these as results to re-check on your own run, not guarantees.
- Only FinBERT (news scoring, frozen) is pretrained; everything else trains from scratch.
- Crypto instruments are shown in the stock-style UI because free Bybit order-book data is available for them; the news dataset is stock news and is treated as illustrative.
