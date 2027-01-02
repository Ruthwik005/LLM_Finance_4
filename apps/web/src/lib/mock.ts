/* Mock backend: implements the API contract in memory with a simulated live tick stream. Enabled by VITE_MOCK=1. */
import type { WsMsg } from './ws'
import type { Candle, Quote, Snapshot, Order, LogRow, LogDetail, Alert } from './types'

class MockErr extends Error { constructor(public code: string, message: string, public status: number) { super(message) } }
const f2 = (x: number, dp = 2) => x.toFixed(dp)
const rnd = (a: number, b: number) => a + Math.random() * (b - a)
const pick = <T,>(a: T[]) => a[Math.floor(Math.random() * a.length)]
let idc = 1000
const nid = (p: string) => `${p}-${++idc}`

const INSTR = [
  { symbol: 'BTC', name: 'Bitcoin', tick: '0.50', lot: '0.01', price_dp: 2, qty_dp: 2, max_order_qty: '5', min_notional: '10', base: 27412.5, vol: 0.00022 },
  { symbol: 'ETH', name: 'Ether', tick: '0.05', lot: '0.01', price_dp: 2, qty_dp: 2, max_order_qty: '50', min_notional: '10', base: 1851.2, vol: 0.00028 },
  { symbol: 'SOL', name: 'Solana', tick: '0.01', lot: '0.1', price_dp: 2, qty_dp: 1, max_order_qty: '500', min_notional: '10', base: 24.62, vol: 0.00045 },
]
const DAY0 = Date.UTC(2024, 2, 14, 9, 30, 0)
const START_FUNDS = 100000
const FEE = 0.0005

interface M { mid: number; open: number; hi: number; lo: number; vol: number; ltp: number; seq: number; quote: Quote; candles: Candle[]; trades: { t_ms: number; price: string; qty: string; side: 'buy' | 'sell' }[]; drift: number }
const S = {
  speed: 5, status: 'running' as 'running' | 'paused' | 'halted', disp: DAY0 + 300 * 60000, kill: false, quoter: 'model' as 'model' | 'rule', news: true, model: 'sac-v7',
  mk: {} as Record<string, M>,
  user: null as null | { id: string; email: string; display_name: string; role: 'trader' | 'admin'; created_at_ms: number },
  cash: START_FUNDS, reserved: 0, hold: {} as Record<string, { qty: number; cost: number }>,
  orders: [] as Order[], fills: new Map<string, any>(), statement: [] as any[], idem: new Map<string, Order>(), resets: 0,
  watch: ['BTC', 'ETH', 'SOL'],
  // house
  house: { BTC: { qty: 4.2, cost: 27380 }, ETH: { qty: 38, cost: 1846 }, SOL: { qty: 620, cost: 24.4 } } as Record<string, { qty: number; cost: number }>,
  pnl: { spread: 184.2, invfx: 61.4, fees: 22.9, restock: 12.5 }, series: { t: [] as number[], net: [] as number[], inv: [] as number[] },
  logs: [] as (LogRow & { detail: LogDetail })[], audit: [] as any[], alerts: [] as Alert[], capital: [] as any[], restocks: [] as any[],
  limits: { max_inventory: '10', min_inventory: '1', max_order_qty: '5', max_user_position: '8', max_distance_bp: '25', max_daily_loss: '2500', stale_data_ms: '2000', model_timeout_ms: '150' } as Record<string, string>,
  users: [
    { id: 'U-1', email: 'demo@dealer.local', display_name: 'Demo Trader', role: 'trader', disabled: false, locked: false, equity: '100000.00', trades: 12, last_seen_ms: Date.now() - 60000, created_at_ms: Date.now() - 864e5 * 3 },
    { id: 'U-17', email: 'ava@example.com', display_name: 'Ava', role: 'trader', disabled: false, locked: false, equity: '104220.40', trades: 41, last_seen_ms: Date.now() - 3.6e6, created_at_ms: Date.now() - 864e5 * 9 },
    { id: 'U-23', email: 'noah@example.com', display_name: 'Noah', role: 'trader', disabled: false, locked: true, equity: '96110.10', trades: 8, last_seen_ms: Date.now() - 7.2e6, created_at_ms: Date.now() - 864e5 * 5 },
    { id: 'U-2', email: 'admin@dealer.local', display_name: 'Admin', role: 'admin', disabled: false, locked: false, equity: '0.00', trades: 0, last_seen_ms: Date.now(), created_at_ms: Date.now() - 864e5 * 30 },
  ] as any[],
}
const subs = new Map<string, Set<(m: WsMsg) => void>>()
const seqs: Record<string, number> = {}
function emit(channel: string, type: string, data?: any) {
  const set = subs.get(channel); if (!set) return
  const m: WsMsg = { channel, seq: (seqs[channel] = (seqs[channel] ?? 0) + 1), type, ts_ms: Date.now(), data }
  set.forEach((cb) => cb(m))
}
export function mockSubscribe(channel: string, cb: (m: WsMsg) => void) {
  if (!subs.has(channel)) subs.set(channel, new Set())
  subs.get(channel)!.add(cb)
  return () => { subs.get(channel)?.delete(cb) }
}

function buildQuote(sym: string, m: M): Quote {
  const ins = INSTR.find((i) => i.symbol === sym)!
  const tick = parseFloat(ins.tick)
  const h = S.house[sym]; const inv = h.qty / parseFloat(S.limits.max_inventory) / (sym === 'BTC' ? 1 : sym === 'ETH' ? 10 : 150)
  const skewBp = -inv * 1.2
  const half = Math.max(tick, m.mid * (S.quoter === 'model' ? 0.00009 : 0.00013))
  const c = m.mid * (1 + skewBp / 1e4)
  const rt = (x: number) => Math.round(x / tick) * tick
  const base = sym === 'BTC' ? 0.4 : sym === 'ETH' ? 3 : 60
  const halted = S.status === 'halted' || S.kill
  const bid1 = rt(c - half), ask1 = rt(c + half)
  const gap = Math.max(tick, rt(m.mid * 0.00006))
  const dp = ins.price_dp
  return {
    version: m.seq, symbol: sym, valid_until_ms: Date.now() + 5000, mid: f2(m.mid, dp),
    bids: [{ price: f2(bid1, dp), size: f2(base * rnd(.8, 1.1), 2) }, { price: f2(bid1 - gap, dp), size: f2(base * 1.5 * rnd(.8, 1.1), 2) }],
    asks: [{ price: f2(ask1, dp), size: f2(base * rnd(.8, 1.1), 2) }, { price: f2(ask1 + gap, dp), size: f2(base * 1.5 * rnd(.8, 1.1), 2) }],
    mode: S.quoter === 'model' ? 'model' : 'rule', halted,
  }
}
function snap(sym: string): Snapshot {
  const m = S.mk[sym]; const dp = INSTR.find((i) => i.symbol === sym)!.price_dp
  return { symbol: sym, ltp: f2(m.ltp, dp), prev_close: f2(m.open, dp), change: f2(m.ltp - m.open, dp), change_pct: f2(((m.ltp - m.open) / m.open) * 100, 2), day_high: f2(m.hi, dp), day_low: f2(m.lo, dp), volume: f2(m.vol, 2), quote: m.quote, as_of_seq: m.seq }
}
function genHistory(ins: (typeof INSTR)[number]): Candle[] {
  const out: Candle[] = []; let p = ins.base * rnd(.985, 1.0)
  const n = 300; const start = S.disp - n * 60000
  for (let i = 0; i < n; i++) {
    const o = p; const drift = Math.sin(i / 23) * ins.vol * 0.35 + Math.sin(i / 7) * ins.vol * .15
    let h = o, l = o, c = o
    for (let k = 0; k < 8; k++) { c *= 1 + drift / 8 + (Math.random() - 0.5) * ins.vol * 2.2; h = Math.max(h, c); l = Math.min(l, c) }
    out.push({ t: Math.floor((start + i * 60000) / 1000), o, h, l, c, v: rnd(2, 30) * (ins.base > 1000 ? 1 : 20) }); p = c
  }
  return out
}
function init() {
  INSTR.forEach((ins) => {
    const candles = genHistory(ins); const last = candles[candles.length - 1]
    const m: M = { mid: last.c, open: candles[0].o, hi: Math.max(...candles.map((c) => c.h)), lo: Math.min(...candles.map((c) => c.l)), vol: candles.reduce((a, c) => a + c.v, 0), ltp: last.c, seq: 1000 + Math.floor(Math.random() * 100), quote: null as any, candles, trades: [], drift: 0 }
    m.quote = buildQuote(ins.symbol, m); S.mk[ins.symbol] = m
    for (let i = 0; i < 25; i++) m.trades.push({ t_ms: S.disp - i * 4000, price: f2(m.mid * (1 + (Math.random() - .5) * 0.0004), ins.price_dp), qty: f2(rnd(.01, .4) * (ins.base > 1000 ? 1 : 12), 2), side: Math.random() > .5 ? 'buy' : 'sell' })
  })
  // seed series & logs
  const now = Date.now(); let net = 0
  for (let i = 120; i >= 0; i--) { net += rnd(-.6, 1.4); S.series.t.push(now - i * 5000); S.series.net.push(net * 3.1); S.series.inv.push(4.2 + Math.sin(i / 12) * 1.6) }
  for (let i = 0; i < 28; i++) seedLog(now - (28 - i) * 47000)
  S.alerts = [
    { id: 'A-1', severity: 'warn', title: 'BTC inventory at 64% of limit', detail: 'Quotes are skewed to attract sellers.', t_ms: now - 600000 },
    { id: 'A-2', severity: 'info', title: 'Model v7 activated', detail: 'Activated by admin@dealer.local', t_ms: now - 3600000 },
  ]
  S.audit = [
    { id: 'AU-1', t_ms: now - 7200000, admin: 'admin@dealer.local', action: 'model.activate', detail: 'Activated sac-v7', before: { active: 'rule-foic-v1' }, after: { active: 'sac-v7' } },
    { id: 'AU-2', t_ms: now - 5400000, admin: 'admin@dealer.local', action: 'limits.update', detail: 'max_inventory 12 -> 10 (reason: tighten risk)', before: { max_inventory: '12' }, after: { max_inventory: '10' } },
  ]
  S.capital = [{ id: 'C-1', t_ms: now - 864e5, type: 'deposit', amount: '1000000.00', admin: 'admin@dealer.local', reason: 'Initial dealer capital' }]
  S.restocks = [{ t_ms: now - 5e6, kind: 'restock', qty: '1.50', price: '27355.00', fee: '1.20', cost: '41.00' }, { t_ms: now - 2e6, kind: 'destock', qty: '0.80', price: '27401.50', fee: '0.60', cost: '21.90' }]
}
function seedLog(t: number) {
  const sym = pick(['BTC', 'BTC', 'ETH', 'SOL']); const ins = INSTR.find((i) => i.symbol === sym)!
  const m = S.mk[sym]; const side = Math.random() > .5 ? 'BUY' : 'SELL'
  const q = sym === 'BTC' ? rnd(.05, .5) : sym === 'ETH' ? rnd(.2, 3) : rnd(5, 60)
  const q0 = m.quote; const lv = side === 'BUY' ? q0.asks[0] : q0.bids[0]
  addLog(pick(['U-17', 'U-23', 'U-1', 'U-17']), sym, side, Number(q.toFixed(2)), parseFloat(lv.price), parseFloat(q0.mid), q0, t, ins.price_dp)
}
function addLog(user: string, sym: string, side: 'BUY' | 'SELL', qty: number, price: number, mid: number, q0: Quote, t: number, dp: number, fillId?: string) {
  const spread = (side === 'BUY' ? price - mid : mid - price) * qty
  const id = fillId ?? nid('F')
  const pnl1m = spread - rnd(-.4, .5) * qty
  const hb = S.house[sym]; const invAfter = hb.qty; const invBefore = side === 'BUY' ? invAfter + qty : invAfter - qty
  const sig = () => rnd(.3, .62)
  const [s10, s1, s2, s5] = [sig(), sig(), sig(), sig()]
  const detail: LogDetail = {
    fill_id: id,
    headline: `${side === 'BUY' ? 'Sold' : 'Bought'} ${f2(qty)} ${sym} ${side === 'BUY' ? 'to' : 'from'} user ${user} at ${f2(price, dp)} (AI inventory ${f2(invBefore)} -> ${f2(invAfter)})`,
    sections: [
      { kind: 'FACT', title: 'Market at the time', lines: [`Best bid ${q0.bids[0].price}, best ask ${q0.asks[0].price}, mid ${q0.mid}`, `Gap between buyers and sellers: ${f2((parseFloat(q0.asks[0].price) - parseFloat(q0.bids[0].price)) / mid * 1e4, 1)} bp`] },
      { kind: 'MODEL', title: 'What the model saw and output', lines: [`Chance of a rise: ${Math.round(s10 * 100)}% (10s), ${Math.round(s1 * 100)}% (1m), ${Math.round(s2 * 100)}% (2m), ${Math.round(s5 * 100)}% (5m)`, `Model proposed centre ${f2(rnd(-1, 1), 1)} bp, half-spread ${f2(rnd(1.2, 2.4), 1)} bp`] },
      { kind: 'RULE', title: 'Checks applied', lines: [Math.random() > .75 ? `Inventory at 64% of limit: ask size cut from 0.80 to 0.60 by rule R3` : 'All risk checks passed, no changes'] },
      { kind: 'FACT', title: 'Quotes posted', lines: [`Bids: ${q0.bids.map((l) => `${l.size} @ ${l.price}`).join(', ')}`, `Asks: ${q0.asks.map((l) => `${l.size} @ ${l.price}`).join(', ')}`], taken: { side: side === 'BUY' ? 'ask' : 'bid', level: 1, qty: f2(qty) } },
      { kind: 'FACT', title: 'Result', lines: [`Spread earned ${spread >= 0 ? '+' : ''}${f2(spread, 3)} vs mid`, `1 minute later mid was ${f2(mid * (1 + rnd(-.0002, .0002)), dp)} -> this trade ${pnl1m >= 0 ? '+' : ''}${f2(pnl1m, 3)} in total`] },
    ],
    mark_outs: { '10s': f2(spread - rnd(-.1, .2), 3), '1m': f2(pnl1m, 3), '5m': Math.random() > .3 ? f2(spread + rnd(-.8, .8), 3) : null },
    quote_version: q0.version, model_version: S.quoter === 'model' ? 'sac-v7' : 'rule-foic-v1',
    balances: { cash_before: f2(412000 + rnd(-5000, 5000)), cash_after: f2(412000 + rnd(-5000, 5000)), inventory_before: f2(invBefore), inventory_after: f2(invAfter) },
  }
  S.logs.unshift({ fill_id: id, t_ms: t, user, symbol: sym, side, qty: f2(qty), price: f2(price, dp), spread_earned: f2(spread, 3), pnl_1m: f2(pnl1m, 3), summary: detail.headline, detail })
  if (S.logs.length > 400) S.logs.pop()
}

let started = false
function loop() {
  setInterval(() => {
    if (S.status === 'paused' || S.status === 'halted' && false) { emit('market', 'hb'); return }
    S.disp += 500 * S.speed
    INSTR.forEach((ins) => {
      const m = S.mk[ins.symbol]
      if (S.status === 'running') {
        m.drift = m.drift * 0.97 + (Math.random() - .5) * ins.vol * .35
        const prev = m.mid; m.mid = Math.max(1, m.mid * (1 + m.drift + (Math.random() - .5) * ins.vol * 1.6))
        S.pnl.invfx += S.house[ins.symbol].qty * (m.mid - prev) * (ins.base > 1000 ? 1 : 0.01) * 0.02
        if (Math.random() < .35) { const side = Math.random() > .5 ? 'buy' : 'sell'; m.ltp = m.mid * (1 + (side === 'buy' ? 1 : -1) * 0.00004); m.vol += rnd(.01, .2); m.trades.unshift({ t_ms: S.disp, price: f2(m.ltp, ins.price_dp), qty: f2(rnd(.01, .3) * (ins.base > 1000 ? 1 : 12), 2), side }); m.trades.length = Math.min(m.trades.length, 60) }
        m.hi = Math.max(m.hi, m.mid); m.lo = Math.min(m.lo, m.mid)
        // candle
        const bucket = Math.floor(S.disp / 60000) * 60; const last = m.candles[m.candles.length - 1]
        if (last.t === bucket) { last.c = m.mid; last.h = Math.max(last.h, m.mid); last.l = Math.min(last.l, m.mid); last.v += rnd(0, .3) } else m.candles.push({ t: bucket, o: m.mid, h: m.mid, l: m.mid, c: m.mid, v: 0.1 })
        if (m.candles.length > 800) m.candles.shift()
      }
      m.seq++; m.quote = buildQuote(ins.symbol, m)
      emit('market', 'tick', snap(ins.symbol))
    })
    emit('market', 'clock', clock())
    emit('market', 'hb')
    // resting limit orders
    S.orders.filter((o) => o.status === 'open' && o.type === 'LIMIT').forEach((o) => {
      const q = S.mk[o.symbol].quote; if (q.halted) return
      const lp = parseFloat(o.limit_price!)
      if (o.side === 'BUY' && parseFloat(q.asks[0].price) <= lp) execute(o, true)
      if (o.side === 'SELL' && parseFloat(q.bids[0].price) >= lp) execute(o, true)
    })
    // admin series
    const net = S.pnl.spread + S.pnl.invfx + S.pnl.fees - S.pnl.restock
    S.series.t.push(Date.now()); S.series.net.push(net); S.series.inv.push(S.house.BTC.qty)
    if (S.series.t.length > 300) { S.series.t.shift(); S.series.net.shift(); S.series.inv.shift() }
    emit('admin', 'pnl_tick', { t: Date.now(), net_profit: f2(net), inventory: f2(S.house.BTC.qty) })
    if (Math.random() < .25) {
      const sym = pick(['BTC', 'BTC', 'ETH', 'SOL']); const side = Math.random() > .5 ? 'BUY' : 'SELL'
      const m = S.mk[sym]; const qty = sym === 'BTC' ? rnd(.05, .3) : sym === 'ETH' ? rnd(.2, 2) : rnd(4, 40)
      const lv = side === 'BUY' ? m.quote.asks[0] : m.quote.bids[0]
      botFill(pick(['U-17', 'U-23']), sym, side, Number(qty.toFixed(2)), lv.price)
    }
  }, 500)
}
function botFill(user: string, sym: string, side: 'BUY' | 'SELL', qty: number, price: string) {
  const m = S.mk[sym]; const dp = INSTR.find((i) => i.symbol === sym)!.price_dp
  if (S.status !== 'running' || S.kill) return
  applyHouse(sym, side, qty, parseFloat(price), parseFloat(m.quote.mid))
  addLog(user, sym, side, qty, parseFloat(price), parseFloat(m.quote.mid), m.quote, Date.now(), dp)
  const r = S.logs[0]
  emit('admin', 'decision', { fill_id: r.fill_id, t_ms: r.t_ms, user, symbol: sym, side, qty: r.qty, price: r.price, spread_earned: r.spread_earned, summary: r.summary })
}
function applyHouse(sym: string, userSide: 'BUY' | 'SELL', qty: number, price: number, mid: number) {
  const h = S.house[sym]; h.qty += userSide === 'BUY' ? -qty : qty
  const sp = (userSide === 'BUY' ? price - mid : mid - price) * qty
  S.pnl.spread += sp * (sym === 'BTC' ? 1 : sym === 'ETH' ? 1 : 1); S.pnl.fees += price * qty * FEE * 0.4
}
const NEWS_CFG: Record<string, { enabled: boolean; scope: string; source: string; backend: string }> = { 'sac-v7': { enabled: true, scope: 'market_wide', source: 'financial-news-multisource (yahoo_finance_felixdrinkall)', backend: 'finbert' }, 'sac-v6': { enabled: false, scope: 'none', source: '', backend: '' }, 'rule-foic-v1': { enabled: false, scope: 'none', source: '', backend: '' } }
const curNews = () => (S.quoter === 'model' ? NEWS_CFG[S.model] : NEWS_CFG['rule-foic-v1']) ?? NEWS_CFG['rule-foic-v1']
const newsStatus = () => ({ enabled: curNews().enabled, scope: curNews().scope, on: curNews().enabled && S.news })
const clock = () => ({ data_source: 'Synthetic demo data', market_ts_ms: S.disp, display_ts_ms: S.disp, session_label: 'Day 1 · Session 1', status: (S.kill ? 'halted' : S.status) as any, speed: S.speed, market_open: true })

function requireUser() { if (!S.user) throw new MockErr('UNAUTHENTICATED', 'Not signed in', 401); return S.user }
function requireAdmin() { const u = requireUser(); if (u.role !== 'admin') throw new MockErr('FORBIDDEN', 'Admin only', 403); return u }
function holdingsOut() {
  const items = Object.entries(S.hold).filter(([, h]) => h.qty > 1e-9).map(([symbol, h]) => {
    const dp = INSTR.find((i) => i.symbol === symbol)!.price_dp; const last = S.mk[symbol].mid; const val = h.qty * last; const pnl = val - h.cost
    return { symbol, qty: f2(h.qty, 4), avg_price: f2(h.cost / h.qty, dp), last_price: f2(last, dp), value: f2(val), pnl: f2(pnl), pnl_pct: f2(h.cost ? (pnl / h.cost) * 100 : 0), day_change: f2(h.qty * (last - S.mk[symbol].open)) }
  })
  return { items, total_value: f2(items.reduce((a, i) => a + parseFloat(i.value), 0)), total_pnl: f2(items.reduce((a, i) => a + parseFloat(i.pnl), 0)) }
}
function fundsOut() {
  const hv = parseFloat(holdingsOut().total_value)
  return { currency: 'VUSD', cash: f2(S.cash), reserved: f2(S.reserved), available: f2(S.cash - S.reserved), holdings_value: f2(hv), total_equity: f2(S.cash + hv), starting_funds: f2(START_FUNDS) }
}
function walk(sym: string, side: 'BUY' | 'SELL', qty: number, tolBp: number, limit?: number) {
  const q = S.mk[sym].quote; const lv = side === 'BUY' ? q.asks : q.bids
  const first = parseFloat(lv[0].price); const worst = side === 'BUY' ? first * (1 + tolBp / 1e4) : first * (1 - tolBp / 1e4)
  let rem = qty; const out: { level: number; price: number; qty: number }[] = []
  lv.forEach((l, i) => {
    const p = parseFloat(l.price); const ok = limit !== undefined ? (side === 'BUY' ? p <= limit : p >= limit) : (side === 'BUY' ? p <= worst + 1e-9 : p >= worst - 1e-9)
    if (rem <= 1e-12 || !ok) return
    const t = Math.min(rem, parseFloat(l.size)); out.push({ level: i + 1, price: p, qty: t }); rem -= t
  })
  return { levels: out, unfilled: rem, worst }
}
function validate(b: any): string | null {
  const ins = INSTR.find((i) => i.symbol === b.symbol); if (!ins) return 'NOT_FOUND'
  const qty = parseFloat(b.qty); const lot = parseFloat(ins.lot)
  if (!(qty > 0) || Math.abs(qty / lot - Math.round(qty / lot)) > 1e-6) return 'INVALID_QTY'
  if (qty > parseFloat(ins.max_order_qty)) return 'QTY_TOO_LARGE'
  if (b.type === 'LIMIT') { const lp = parseFloat(b.limit_price); if (!(lp > 0) || Math.abs(lp / S.mk[b.symbol].mid - 1) > .2) return 'PRICE_OUT_OF_RANGE' }
  return null
}
function previewOf(b: any) {
  const ins = INSTR.find((i) => i.symbol === b.symbol)!; const m = S.mk[b.symbol]; const qty = parseFloat(b.qty) || 0
  const limit = b.type === 'LIMIT' ? parseFloat(b.limit_price) : undefined
  const w = walk(b.symbol, b.side, qty, b.tolerance_bp, limit)
  const crossing = b.type === 'MARKET' || w.levels.length > 0
  const filled = crossing ? w.levels.reduce((a, l) => a + l.qty, 0) : 0
  const notional = crossing ? w.levels.reduce((a, l) => a + l.qty * l.price, 0) : qty * (limit ?? m.mid)
  const avg = filled ? notional / filled : (limit ?? m.mid)
  const fee = (crossing ? notional : 0) * FEE
  const held = S.hold[b.symbol]?.qty ?? 0
  const warnings: string[] = []; let can = true; let reason: string | undefined
  const bad = validate(b); if (bad) { can = false; reason = bad }
  else if (b.side === 'BUY' && notional + fee > S.cash - S.reserved + 1e-9) { can = false; reason = 'INSUFFICIENT_FUNDS' }
  else if (b.side === 'SELL' && held <= 0) { can = false; reason = 'NO_HOLDINGS' }
  else if (b.side === 'SELL' && qty > held + 1e-9) { can = false; reason = 'INSUFFICIENT_HOLDINGS' }
  else if (m.quote.halted) { can = false; reason = S.kill ? 'KILL_SWITCH' : 'MARKET_HALTED' }
  else if (b.type === 'MARKET' && w.levels.length === 0) { can = false; reason = 'TOLERANCE_EXCEEDED' }
  if (can && b.type === 'MARKET' && w.unfilled > 1e-9) warnings.push(`Only ${f2(filled, ins.qty_dp)} of ${f2(qty, ins.qty_dp)} can fill within your tolerance; the rest will be cancelled.`)
  if (can && b.type === 'LIMIT' && !crossing) warnings.push('Your limit price is not reachable yet. The order will wait and may never fill.')
  const dp = ins.price_dp
  const cashAfter = S.cash - S.reserved + (b.side === 'BUY' ? -(notional + fee) : notional - fee)
  return {
    quote_version: m.quote.version, expires_at_ms: Date.now() + 20000, est_avg_price: f2(avg, dp), est_notional: f2(notional), est_fee: f2(fee), funds_after: f2(cashAfter),
    holdings_after: f2(held + (b.side === 'BUY' ? filled : -filled), ins.qty_dp), levels: w.levels.map((l) => ({ level: l.level, price: f2(l.price, dp), qty: f2(l.qty, ins.qty_dp) })), warnings, can_submit: can, blocking_reason: reason,
  }
}
function newOrder(b: any): Order {
  const t = Date.now()
  return { id: nid('O'), symbol: b.symbol, side: b.side, type: b.type, qty: b.qty, limit_price: b.type === 'LIMIT' ? b.limit_price : null, status: 'open', filled_qty: '0', avg_price: null, fee: '0.00', reason_code: null, reason_text: null, fills: [], created_ms: t, updated_ms: t }
}
const timelines = new Map<string, { t_ms: number; event: string; detail: string }[]>()
const tl = (o: Order, event: string, detail: string) => { const a = timelines.get(o.id) ?? []; a.push({ t_ms: Date.now(), event, detail }); timelines.set(o.id, a) }
function reject(o: Order, code: string) { o.status = 'rejected'; o.reason_code = code; o.reason_text = code; o.updated_ms = Date.now(); tl(o, 'rejected', code) }
function execute(o: Order, resting = false) {
  const ins = INSTR.find((i) => i.symbol === o.symbol)!; const dp = ins.price_dp; const m = S.mk[o.symbol]
  const qty = parseFloat(o.qty); const remaining = qty - parseFloat(o.filled_qty)
  const tol = (o as any)._tol ?? 25
  const w = walk(o.symbol, o.side, remaining, tol, o.type === 'LIMIT' ? parseFloat(o.limit_price!) : undefined)
  if (o.type === 'MARKET' && w.levels.length === 0) { return reject(o, m.quote.bids.length ? 'TOLERANCE_EXCEEDED' : 'NO_LIQUIDITY') }
  if (o.type === 'LIMIT' && w.levels.length === 0) return
  const filled = w.levels.reduce((a, l) => a + l.qty, 0); const notional = w.levels.reduce((a, l) => a + l.qty * l.price, 0); const fee = notional * FEE
  if (o.side === 'BUY' && notional + fee > S.cash + 1e-9) return reject(o, 'INSUFFICIENT_FUNDS')
  if (o.side === 'SELL' && filled > (S.hold[o.symbol]?.qty ?? 0) + 1e-9) return reject(o, 'INSUFFICIENT_HOLDINGS')
  w.levels.forEach((l) => {
    const fee1 = l.qty * l.price * FEE; const fid = nid('F')
    o.fills.push({ level: l.level, qty: f2(l.qty, ins.qty_dp), price: f2(l.price, dp), fee: f2(fee1, 4), fill_id: fid })
    S.fills.set(fid, { fill_id: fid, order_id: o.id, symbol: o.symbol, side: o.side, qty: f2(l.qty, ins.qty_dp), price: f2(l.price, dp), fee: f2(fee1, 4), t_ms: Date.now(), quote_seen: m.quote })
    S.fills.get(fid).plain_text = `You ${o.side === 'BUY' ? 'bought' : 'sold'} ${f2(l.qty, ins.qty_dp)} ${o.symbol} at ${f2(l.price, dp)} VUSD. The price was within your tolerance.`
    applyHouse(o.symbol, o.side, l.qty, l.price, parseFloat(m.quote.mid))
    addLog('U-1', o.symbol, o.side, Number(l.qty.toFixed(4)), l.price, parseFloat(m.quote.mid), m.quote, Date.now(), dp, fid)
  })
  const h = S.hold[o.symbol] ?? { qty: 0, cost: 0 }
  if (o.side === 'BUY') { h.qty += filled; h.cost += notional; S.cash -= notional + fee } else { const avg = h.qty ? h.cost / h.qty : 0; h.cost -= avg * filled; h.qty -= filled; S.cash += notional - fee }
  S.hold[o.symbol] = h
  const prevFilled = parseFloat(o.filled_qty); const prevAvg = o.avg_price ? parseFloat(o.avg_price) : 0
  const totalFilled = prevFilled + filled; o.avg_price = f2((prevAvg * prevFilled + notional) / totalFilled, dp)
  o.filled_qty = f2(totalFilled, ins.qty_dp); o.fee = f2(parseFloat(o.fee) + fee, 4); o.updated_ms = Date.now()
  if (qty - totalFilled <= 1e-9) o.status = 'filled'
  else if (o.type === 'MARKET') { o.status = 'partly_filled'; o.reason_code = w.unfilled > 0 ? 'TOLERANCE_EXCEEDED' : null }
  tl(o, o.status, `Filled ${o.filled_qty} @ ${o.avg_price}`)
  S.statement.unshift({ t_ms: Date.now(), type: 'trade', amount: f2(o.side === 'BUY' ? -notional : notional), balance_after: f2(S.cash + fee * 0), ref: o.id })
  S.statement.unshift({ t_ms: Date.now(), type: 'fee', amount: f2(-fee, 4), balance_after: f2(S.cash), ref: o.id })
  if (o.type === 'LIMIT' && o.status === 'open') { S.reserved = Math.max(0, S.reserved) }
  if (resting) S.reserved = Math.max(0, S.reserved - (o.side === 'BUY' ? parseFloat(o.limit_price!) * qty : 0))
  emit('user', 'order_update', o); emit('user', 'funds', fundsOut())
}

const qsParse = (u: URL) => Object.fromEntries(u.searchParams.entries())
function page<T>(arr: T[], q: Record<string, string>) { const lim = parseInt(q.limit ?? '50'); const start = q.cursor ? parseInt(q.cursor) : 0; return { items: arr.slice(start, start + lim), next_cursor: start + lim < arr.length ? String(start + lim) : null } }
const audit = (action: string, detail: string, before?: any, after?: any) => S.audit.unshift({ id: nid('AU'), t_ms: Date.now(), admin: S.user?.email ?? 'admin', action, detail, before, after })
const delay = (ms = 120) => new Promise((r) => setTimeout(r, ms + Math.random() * 120))

function aggregate(c: Candle[], mins: number) {
  if (mins === 1) return c
  const out: Candle[] = []
  for (const x of c) { const b = Math.floor(x.t / (mins * 60)) * mins * 60; const l = out[out.length - 1]; if (l && l.t === b) { l.h = Math.max(l.h, x.h); l.l = Math.min(l.l, x.l); l.c = x.c; l.v += x.v } else out.push({ ...x, t: b }) }
  return out
}
function adminOverview() {
  const net = S.pnl.spread + S.pnl.invfx + S.pnl.fees - S.pnl.restock
  const inv = INSTR.map((i) => { const h = S.house[i.symbol]; const scale = i.symbol === 'BTC' ? 1 : i.symbol === 'ETH' ? 10 : 150; return { symbol: i.symbol, qty: f2(h.qty, 2), avg_cost: f2(h.cost, i.price_dp), mark: S.mk[i.symbol].quote.mid, value: f2(h.qty * S.mk[i.symbol].mid), limit_min: f2(parseFloat(S.limits.min_inventory) * scale, 2), limit_max: f2(parseFloat(S.limits.max_inventory) * scale, 2), unrealised: f2(h.qty * (S.mk[i.symbol].mid - h.cost)), utilisation_pct: f2((h.qty / (parseFloat(S.limits.max_inventory) * scale)) * 100, 1) } })
  const eq = 412000 + inv.reduce((a, i) => a + parseFloat(i.value), 0)
  return { net_profit: f2(net), spread_earned: f2(S.pnl.spread), inventory_effect: f2(S.pnl.invfx), fees: f2(S.pnl.fees), restock_cost: f2(S.pnl.restock), unexplained: '0.00', equity: f2(eq), cash: '412000.00', inventory: inv, fills_today: S.logs.length, volume_today: f2(S.logs.reduce((a, l) => a + parseFloat(l.qty) * parseFloat(l.price), 0)),
    status: { data_source: 'Synthetic demo data', data_synthetic: true, quoter_mode: S.quoter, model_version: S.quoter === 'model' ? 'sac-v7' : 'rule-foic-v1', kill_switch: S.kill, replay_status: S.kill ? 'halted' : S.status, data_age_ms: Math.round(rnd(80, 380)), fallback_count: 2, news: newsStatus() },
    alerts: S.alerts.filter((a) => !a.acked), series: { t: S.series.t, net_profit: S.series.net.map((x) => f2(x)), inventory: S.series.inv.map((x) => f2(x)) } }
}

export async function mockHandle(method: string, path: string, body: any, headers: Record<string, string>): Promise<unknown> {
  if (!started) { started = true; init(); loop() }
  await delay()
  const u = new URL('http://x' + path); const p = u.pathname; const q = qsParse(u)
  const m = (re: RegExp) => p.match(re)
  let r: RegExpMatchArray | null
  // auth
  if (p === '/auth/login' && method === 'POST') {
    const stored = JSON.parse(localStorage.getItem('mock-users') ?? '[]') as any[]
    const ok = (body.email === 'demo@dealer.local' && body.password === 'Demo@12345') || (body.email === 'admin@dealer.local' && body.password === 'Admin@12345') || stored.find((x) => x.email === body.email && x.password === body.password)
    if (!ok) throw new MockErr('UNAUTHENTICATED', 'Email or password is incorrect', 401)
    const adm = body.email === 'admin@dealer.local'
    S.user = { id: adm ? 'U-2' : 'U-1', email: body.email, display_name: adm ? 'Admin' : (stored.find((x) => x.email === body.email)?.display_name ?? 'Demo Trader'), role: adm ? 'admin' : 'trader', created_at_ms: Date.now() - 864e5 }
    localStorage.setItem('mock-session', JSON.stringify(S.user)); return { user: S.user, csrf_token: 'mock-csrf' }
  }
  if (p === '/auth/register' && method === 'POST') {
    if (!body.email?.includes('@')) throw new MockErr('VALIDATION_ERROR', 'Enter a valid email address', 422)
    const stored = JSON.parse(localStorage.getItem('mock-users') ?? '[]'); stored.push(body); localStorage.setItem('mock-users', JSON.stringify(stored))
    return { user: { id: nid('U'), email: body.email, display_name: body.display_name, role: 'trader', created_at_ms: Date.now() } }
  }
  if (p === '/auth/logout') { S.user = null; localStorage.removeItem('mock-session'); return {} }
  if (p === '/auth/me') { if (!S.user) { const s = localStorage.getItem('mock-session'); if (s) S.user = JSON.parse(s) } return S.user ? { user: S.user, csrf_token: 'mock-csrf' } : (() => { throw new MockErr('UNAUTHENTICATED', 'Not signed in', 401) })() }
  // market (market data is available once signed in)
  if (p === '/instruments') { requireUser(); return INSTR.map(({ base, vol, ...i }) => ({ ...i, kind: 'crypto', status: S.kill ? 'halted' : S.status === 'paused' ? 'paused' : 'open' })) }
  if (p === '/replay/clock') return clock()
  if ((r = m(/^\/market\/(\w+)\/candles$/))) { const c = aggregate(S.mk[r[1]].candles, q.tf === '15m' ? 15 : q.tf === '5m' ? 5 : 1); return c.slice(-parseInt(q.limit ?? '300')) }
  if ((r = m(/^\/market\/(\w+)\/trades$/))) return S.mk[r[1]].trades.slice(0, parseInt(q.limit ?? '50'))
  if ((r = m(/^\/market\/(\w+)$/))) { if (!S.mk[r[1]]) throw new MockErr('NOT_FOUND', 'Unknown symbol', 404); return snap(r[1]) }
  if ((r = m(/^\/news\/(\w+)$/))) {
    const H = [['Spot ETF inflows reach a three-week high as traders eye the Fed', 'positive', '0.62'], ['Exchange reserves slip while open interest stays flat', 'neutral', '0.05'], ['Regulators signal tougher stance on offshore venues', 'negative', '-0.48'], ['Mining difficulty adjusts upward after record hashrate', 'neutral', '0.11'], ['Options skew turns bullish ahead of quarterly expiry', 'positive', '0.37'], ['Stablecoin supply dips for the first time this month', 'negative', '-0.22']]
    return H.map((h, i) => ({ id: `N-${i}`, headline: h[0], source: pick(['Ledger Wire', 'Chainbeat', 'Macro Desk']), published_ms: S.disp - (i + 1) * 780000, sentiment: { label: h[1], score: h[2] }, illustrative: true }))
  }
  if (p === '/watchlist') { if (method === 'PUT') { S.watch = body.symbols; return { symbols: S.watch } } return { symbols: S.watch } }
  // orders
  if (p === '/orders/preview' && method === 'POST') { requireUser(); return previewOf(body) }
  if (p === '/orders' && method === 'POST') {
    requireUser(); const key = headers['Idempotency-Key']; if (key && S.idem.has(key)) return S.idem.get(key)
    if (S.kill) throw new MockErr('KILL_SWITCH', 'Trading is paused by the market operator', 409)
    if (S.status === 'halted') throw new MockErr('MARKET_HALTED', 'Market halted', 409)
    if (S.status === 'paused') throw new MockErr('MARKET_PAUSED', 'Market paused', 409)
    const o = newOrder(body); (o as any)._tol = body.tolerance_bp; tl(o, 'received', 'Order received'); S.orders.unshift(o)
    const pv = previewOf(body)
    if (!pv.can_submit) reject(o, pv.blocking_reason ?? 'VALIDATION_ERROR')
    else { tl(o, 'validated', 'Passed checks'); if (body.type === 'LIMIT' && pv.levels.length === 0) { if (body.side === 'BUY') S.reserved += parseFloat(body.limit_price) * parseFloat(body.qty) } else execute(o) }
    const out = JSON.parse(JSON.stringify(o)); delete out._tol
    if (out.status === 'rejected') out.reason_text = (await import('./format')).reasonText(out.reason_code)
    if (out.status === 'partly_filled' || (out.status === 'filled' && false)) out.reason_text = 'Rest cancelled: prices moved beyond your tolerance'
    if (key) S.idem.set(key, out); emit('user', 'order_update', out); return out
  }
  if (p === '/orders' && method === 'GET') { requireUser(); const arr = S.orders.filter((o) => q.status !== 'open' || o.status === 'open' || o.status === 'partly_filled'); return page(arr.map((o) => { const c: any = { ...o }; delete c._tol; if (c.reason_code && !c.reason_text) c.reason_text = c.reason_code; return c }), q) }
  if ((r = m(/^\/orders\/([\w-]+)$/))) {
    const o = S.orders.find((x) => x.id === r![1]); if (!o) throw new MockErr('NOT_FOUND', 'Order not found', 404)
    if (method === 'DELETE') { if (o.status !== 'open') throw new MockErr('ORDER_NOT_CANCELLABLE', 'Order not cancellable', 409); o.status = 'cancelled'; o.updated_ms = Date.now(); if (o.side === 'BUY') S.reserved = Math.max(0, S.reserved - parseFloat(o.limit_price!) * parseFloat(o.qty)); tl(o, 'cancelled', 'Cancelled by you'); emit('user', 'order_update', o); return o }
    return { order: o, timeline: timelines.get(o.id) ?? [] }
  }
  if (p === '/holdings') return holdingsOut()
  if (p === '/funds') return fundsOut()
  if (p === '/funds/statement') { const base = S.statement.length ? S.statement : []; return page([...base, { t_ms: Date.now() - 864e5, type: 'credit', amount: f2(START_FUNDS), balance_after: f2(START_FUNDS), ref: 'Starting funds' }], q) }
  if (p === '/funds/reset' && method === 'POST') { if (S.resets >= 3) throw new MockErr('RATE_LIMITED', 'Reset limit reached for today', 429); S.resets++; S.cash = START_FUNDS; S.reserved = 0; S.hold = {}; S.statement.unshift({ t_ms: Date.now(), type: 'reset', amount: '0.00', balance_after: f2(START_FUNDS), ref: 'Reset' }); return fundsOut() }
  if ((r = m(/^\/trades\/([\w-]+)$/))) { const f = S.fills.get(r[1]); if (!f) throw new MockErr('NOT_FOUND', 'Trade not found', 404); return f }
  // admin
  if (p.startsWith('/admin')) {
    requireAdmin()
    if (p === '/admin/overview') return adminOverview()
    if (p === '/admin/inventory') { const o = adminOverview(); return { items: o.inventory, series: S.series.t.map((t, i) => ({ t_ms: t, qty: f2(S.series.inv[i]), value: f2(S.series.inv[i] * S.mk.BTC.mid) })), restocks: S.restocks } }
    if (p === '/admin/pnl') {
      const labels = q.by === 'hour' ? ['09:00', '10:00', '11:00', '12:00', '13:00', '14:00'] : ['Session 1', 'Session 2', 'Session 3', 'Session 4']
      const rows = labels.map((label) => { const s = rnd(30, 120), i = rnd(-40, 60), fe = rnd(6, 20), rs = rnd(2, 14); return { label, spread_earned: f2(s), inventory_effect: f2(i), fees: f2(fe), restock_cost: f2(rs), net: f2(s + i + fe - rs) } })
      const T = rows.reduce((a, r) => ({ s: a.s + +r.spread_earned, i: a.i + +r.inventory_effect, f: a.f + +r.fees, r: a.r + +r.restock_cost }), { s: 0, i: 0, f: 0, r: 0 })
      return { rows, total: { label: 'Total', spread_earned: f2(T.s), inventory_effect: f2(T.i), fees: f2(T.f), restock_cost: f2(T.r), net: f2(T.s + T.i + T.f - T.r), unexplained: '0.00', ledger_net: f2(T.s + T.i + T.f - T.r) }, drawdown_pct: '1.84', series: S.series.t.map((t, i) => ({ t_ms: t, net: f2(S.series.net[i]) })) }
    }
    if (p === '/admin/capital') { if (method === 'POST') { S.capital.unshift({ id: nid('C'), t_ms: Date.now(), type: body.type, amount: f2(parseFloat(body.amount)), admin: S.user!.email, reason: body.reason }); audit('capital.' + body.type, `${body.type} ${body.amount}: ${body.reason}`); return {} } const o = adminOverview(); return { cash: o.cash, reserved: '0.00', stock_value: f2(o.inventory.reduce((a, i) => a + +i.value, 0)), equity: o.equity, low_cash_alert_level: '50000.00', events: S.capital } }
    if (p === '/admin/risk') return { limits: S.limits, usage: { max_inventory: '64', max_user_position: '38', max_daily_loss: '12' }, breaches: [{ t_ms: Date.now() - 900000, limit: 'max_order_qty', value: '6.00', detail: 'Order of 6.00 BTC rejected (QTY_TOO_LARGE)' }], meters: { data_age_ms: Math.round(rnd(60, 340)), inference_ms: Math.round(rnd(8, 42)), step_ms: 500 } }
    if (p === '/admin/limits' && method === 'PUT') { const before = { ...S.limits }; S.limits = { ...S.limits, ...body.limits }; audit('limits.update', `Limits edited (reason: ${body.reason})`, before, S.limits); return {} }
    if (p === '/admin/quotes/live') { const sym = q.symbol || 'BTC'; const mk = S.mk[sym]; const raw = { ...mk.quote, bids: mk.quote.bids.map((l) => ({ ...l, size: f2(parseFloat(l.size) * 1.25) })), asks: mk.quote.asks.map((l) => ({ ...l, size: f2(parseFloat(l.size) * 1.25) })) }
      const sg = () => { const up = rnd(.3, .55), dn = rnd(.2, .4); return { up: f2(up), down: f2(dn), flat: f2(1 - up - dn) } }
      return { quote: mk.quote, raw_quote: raw, adjustments: ['Ask level 1 size 0.50 -> 0.40 (inventory skew rule R3)', 'Half-spread floor applied: 1.4 bp -> 1.8 bp (R1 minimum)'], reference: { best_bid: f2(mk.mid * .99997), best_ask: f2(mk.mid * 1.00003), mid: mk.quote.mid }, signals: { '10s': sg(), '1m': sg(), '2m': sg(), '5m': sg() }, model: { mode: S.quoter, version: S.quoter === 'model' ? 'sac-v7' : 'rule-foic-v1', latency_ms: Math.round(rnd(9, 38)), fallback_reason: null } } }
    if (p === '/admin/quoter' && method === 'POST') { audit('quoter.switch', `Quoter -> ${body.mode}`, { mode: S.quoter }, { mode: body.mode }); S.quoter = body.mode; return {} }
    if (p === '/admin/kill' && method === 'POST') { if (body.password !== 'Admin@12345') throw new MockErr('FORBIDDEN', 'Password incorrect', 403); S.kill = true; audit('kill', `Kill switch engaged: ${body.reason}`); S.alerts.unshift({ id: nid('A'), severity: 'critical', title: 'Kill switch engaged', detail: body.reason, t_ms: Date.now() }); return {} }
    if (p === '/admin/resume' && method === 'POST') { S.kill = false; S.status = 'running'; audit('resume', 'Trading resumed'); return {} }
    if (p === '/admin/restock' || p === '/admin/destock') { const sym = body.symbol; const qty = parseFloat(body.qty); const d = p.endsWith('/restock') ? 1 : -1; S.house[sym].qty += d * qty; S.pnl.restock += 3.2; S.restocks.unshift({ t_ms: Date.now(), kind: d > 0 ? 'restock' : 'destock', qty: f2(qty), price: S.mk[sym].quote.mid, fee: '0.80', cost: '3.20' }); audit(p.slice(7), `${sym} ${qty}`); return {} }
    if (p === '/admin/replay' && method === 'POST') { if (body.action === 'pause') S.status = 'paused'; if (body.action === 'play') S.status = 'running'; if (body.action === 'speed') S.speed = body.speed; if (body.action === 'restart') { S.disp = DAY0 + 300 * 60000; S.status = 'running' } audit('replay.' + body.action, JSON.stringify(body)); return clock() }
    if (p === '/admin/news/toggle') { if (!curNews().enabled) throw new MockErr('VALIDATION_ERROR', 'The active model does not use a news input, so the news switch has no effect.', 422); S.news = !!body.on; audit('news.toggle', String(body.on)); return {} }
    if (p === '/admin/models') return [{ id: 'sac-v7', name: 'SAC dealer v7', kind: 'sac', created: '2024-03-10', metrics: { epnl: '+4.21', sharpe: 1.38, map: '0.41' }, active: S.quoter === 'model' && S.model === 'sac-v7', path: 'artifacts/models/sac-v7', news: NEWS_CFG['sac-v7'] }, { id: 'sac-v6', name: 'SAC dealer v6', kind: 'sac', created: '2024-03-02', metrics: { epnl: '+3.67', sharpe: 1.12, map: '0.47' }, active: S.quoter === 'model' && S.model === 'sac-v6', path: 'artifacts/models/sac-v6', news: NEWS_CFG['sac-v6'] }, { id: 'rule-foic-v1', name: 'Rule quoter FOIC', kind: 'rule', created: '2024-02-14', metrics: { epnl: '+2.10', sharpe: 0.88, map: '0.35' }, active: S.quoter === 'rule', path: 'built-in', news: NEWS_CFG['rule-foic-v1'] }]
    if ((r = m(/^\/admin\/models\/([\w-]+)\/activate$/))) { S.quoter = r[1].startsWith('rule') ? 'rule' : 'model'; if (S.quoter === 'model') S.model = r[1]; audit('model.activate', `Activated ${r[1]}`); return {} }
    if (p === '/admin/logs') { let a = S.logs.slice(); if (q.side) a = a.filter((l) => l.side.toLowerCase() === q.side.toLowerCase()); if (q.flagged === 'true') a = a.filter((l) => l.flagged); if (q.min_pnl) a = a.filter((l) => parseFloat(l.spread_earned) >= parseFloat(q.min_pnl)); const pg = page(a, q); return { items: pg.items.map(({ detail, ...row }) => row), next_cursor: pg.next_cursor } }
    if ((r = m(/^\/admin\/logs\/([\w-]+)\/flag$/))) { const l = S.logs.find((x) => x.fill_id === r![1]); if (l) l.flagged = true; audit('log.flag', `${r[1]}: ${body.note}`); return {} }
    if ((r = m(/^\/admin\/logs\/([\w-]+)$/))) { const l = S.logs.find((x) => x.fill_id === r![1]); if (!l) throw new MockErr('NOT_FOUND', 'Log not found', 404); return l.detail }
    if (p === '/admin/users') return S.users
    if ((r = m(/^\/admin\/users\/([\w-]+)\/(disable|enable|unlock|reset)$/))) { const u2 = S.users.find((x) => x.id === r![1]); if (u2) { if (r[2] === 'disable') u2.disabled = true; if (r[2] === 'enable') u2.disabled = false; if (r[2] === 'unlock') u2.locked = false } audit('user.' + r[2], r[1]); return {} }
    if (p === '/admin/audit') return page(S.audit, q)
    if (p === '/admin/alerts') return S.alerts
    if ((r = m(/^\/admin\/alerts\/([\w-]+)\/ack$/))) { const a = S.alerts.find((x) => x.id === r![1]); if (a) a.acked = true; audit('alert.ack', r[1]); return {} }
  }
  throw new MockErr('NOT_FOUND', `No mock for ${method} ${p}`, 404)
}
