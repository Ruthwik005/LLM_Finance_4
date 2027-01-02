# Quoteo web

See [the operating guide](../../docs/MARKET_DATA.md) for live data, replay, model compatibility and verification.

React 18 + TypeScript + Vite + Tailwind UI for **Quoteo**, a simulated broker where users trade against a rule-based or AI market maker (virtual money only). It follows `docs/API_CONTRACT.md` exactly.

## Run

```bash
cd apps/web
npm install
npm run dev          # real mode: http://localhost:5174, proxies /api (http + ws) to http://localhost:8000
npm run dev:mock     # mock mode (VITE_MOCK=1): no backend needed
npx tsc --noEmit && npm run build
```

Demo logins (also used by the landing page buttons): trader `demo@dealer.local` / `Demo@12345`, admin `admin@dealer.local` / `Admin@12345`.

## Mock mode

`VITE_MOCK=1` swaps `lib/api.ts` and `lib/ws.ts` for an in-memory implementation of the whole contract (`lib/mock.ts`): random-walk prices, 2+2 level quotes, candles, order matching with tolerance and fees, holdings/funds, plus admin data (P&L identity with `unexplained = 0.00`, logs with FACT/RULE/MODEL explanations, risk limits, models, audit). A simulated 500 ms tick stream feeds the WebSocket handlers. Real mode uses the same call sites with zero code changes. Mock kill-switch password is the admin password.

## Structure

```
src/lib        api client (CSRF, errors), ws (reconnect, resync), store (zustand), hooks, format, types, mock
src/components Logo, Shell (top bar, nav, banners, shortcuts), OrderTicket + ReviewDialog, Market (chart, depth ladder, countdown ring),
               Watchlist, Overlays (command palette, help, tour), ui (modal, sheet, drawer, toasts, chips, skeletons)
src/pages      Landing (login/register), Markets, Stock, Portfolio (orders, holdings, funds, trade detail)
src/pages/admin  Overview, Money (inventory, P&L, capital), Controls (quotes, risk, alerts, models, news, replay, users, audit), Logs (+ explanation drawer)
```

Shortcuts: `B` buy, `S` sell, `/` search, `Cmd/Ctrl+K` palette, `Esc` close, `?` help, `Enter` confirms in review. Single-key shortcuts are off while typing and can be disabled.

## Notes

- Order review treats quote validity windows under 3 s as advisory (the engine enforces your tolerance); longer windows auto-refresh at most twice and then ask for a manual refresh.
- Crypto instruments carry a `crypto` tag; prices are labelled replayed, never live.

## News

The Model centre cards and the Admin News monitor show a scope badge from the model card: "Market-wide sentiment (stock headlines)",
"Asset-matched" or "No news", with a short explainer that no quote is claimed to react to a single headline. The news switch is
disabled (with the reason shown) when the active model has no news input. The trader Headlines panel keeps its "illustrative" label
and a tooltip that headlines are general market news. Mock mode (`VITE_MOCK`) includes the news fields: `sac-v7` is market-wide,
`sac-v6` and the rule quoter have no news.
