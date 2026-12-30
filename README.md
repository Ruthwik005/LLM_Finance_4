# Quoteo — AI market-maker trading simulator

A broker-style web app (in the spirit of Zerodha / Groww, with its own brand) where traders buy and sell with **virtual money**. Instead of an exchange, every order is filled by an **AI market maker** that posts two bid and two ask prices, keeps an inventory and a budget, and earns the spread. An admin control room shows inventory, profit and loss, risk limits, model versions, and a plain-language explanation of every transaction.

> **Simulation only.** Virtual money, replayed historical or synthetic data, no real exchange or broker connection. Nothing here is investment advice. The spread is not guaranteed profit: price moves on held inventory can outweigh it.

Based on the IMM paper (Imitative Market Maker, IJCAI 2024), extended with multi-head attention, SAC with behaviour cloning and FinBERT news features.

## What is in the repo

| Folder | What it is |
|---|---|
| [`apps/backend`](apps/backend/README.md) | FastAPI dealer: replay clock, matching engine, double-entry ledger, risk checks, auth, REST + WebSocket API |
| [`apps/web`](apps/web/README.md) | React + TypeScript UI: trader app and admin control room |
| [`ai_models`](ai_models/README.md) | All model code: free dataset links, training from scratch / fine-tune / pretrained, evaluation, export, and the serving package the backend loads |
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

The app runs with a rule-based quoter out of the box. To train and plug in AI models, follow [`ai_models/README.md`](ai_models/README.md) (datasets in [`ai_models/DATASETS.md`](ai_models/DATASETS.md)); exported models appear in the admin Model Centre and fall back to the rule quoter on timeout or bad output.

## Honest status

- The shipped smoke model only proves the pipeline works end to end; it has no trading skill.
- On one week of real Binance data a small 10-second direction signal exists; nothing reliable beyond a minute. No policy has been trained on real data yet.
- Crypto instruments are shown in the stock-style UI because free tick-level order-book data is available for them; the news dataset is stock news and is treated as illustrative.
