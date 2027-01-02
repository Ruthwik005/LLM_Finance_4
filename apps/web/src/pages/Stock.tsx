import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import { useParams, Navigate } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { Table2, LineChart, HelpCircle, Newspaper, Activity } from 'lucide-react'
import clsx from 'clsx'
import { WatchlistPanel } from '../components/Watchlist'
import { OrderTicket } from '../components/OrderTicket'
import { DepthLadder, CountdownRing } from '../components/Market'
const CandleChart = lazy(() => import('../components/Chart').then((m) => ({ default: m.CandleChart })))
const CandleTable = lazy(() => import('../components/Chart').then((m) => ({ default: m.CandleTable })))
import { Flash } from '../components/Spark'
import { Chip, Segmented, Skel, Sheet, Modal, Empty, ErrorState } from '../components/ui'
import { get } from '../lib/api'
import { useInstruments, useLive, useNow, useMedia } from '../lib/hooks'
import { useMarket, useUi } from '../lib/store'
import { fmt, pct, tone, num, fmtTime, ago } from '../lib/format'
import type { MTrade, NewsItem, Quote } from '../lib/types'

function QuoteAge() {
  const last = useMarket((s) => s.lastMsg); const now = useNow(200)
  const age = Math.max(0, now - last) / 1000
  return <span className={clsx('chip num', age < 2 ? 'border-pos/40 text-pos bg-pos/10' : 'border-warn/40 text-warn bg-warn/10')}>Prices updated {age.toFixed(1)} s ago</span>
}
function QuoteRing({ quote }: { quote: Quote }) {
  const tot = useRef(1000); const v = useRef(0)
  if (v.current !== quote.version) { v.current = quote.version; tot.current = Math.max(400, quote.valid_until_ms - Date.now()) }
  return <CountdownRing expiresAt={quote.valid_until_ms} total={tot.current} size={40} />
}
function DayRange({ lo, hi, p, dp }: { lo: string; hi: string; p: string; dp: number }) {
  const pos = Math.min(100, Math.max(0, ((num(p) - num(lo)) / (num(hi) - num(lo) || 1)) * 100))
  return (
    <div><p className="label">Observed range</p>
      <div className="mt-1.5 flex items-center gap-2 num text-xs"><span>{fmt(lo, dp)}</span>
        <div className="relative h-1.5 flex-1 rounded-full bg-gradient-to-r from-neg/50 via-line to-pos/50"><span className="absolute top-1/2 h-3.5 w-1.5 -translate-y-1/2 rounded-full bg-fg shadow transition-all" style={{ left: `calc(${pos}% - 3px)` }} /></div><span>{fmt(hi, dp)}</span></div></div>
  )
}
const sentTone = { positive: 'pos', negative: 'neg', neutral: 'muted' } as const

export default function Stock() {
  const { sym = 'BTC' } = useParams(); const symbol = sym.toUpperCase()
  const { data: instruments } = useInstruments(); const ins = instruments?.find((i) => i.symbol === symbol)
  const live = useLive(symbol); const ui = useUi(); const clock = useMarket((s) => s.clock)
  const desktop = useMedia('(min-width: 1024px)')
  const [interval, setTf] = useState<'5s' | '1m' | '5m' | '15m'>()
  const tf = interval ?? (clock?.feed?.mode === 'live' ? '5s' : '1m')
  const [table, setTable] = useState(false); const [why, setWhy] = useState(false)
  const news = useQuery({ queryKey: ['news', symbol], queryFn: () => get<NewsItem[]>(`/news/${symbol}?limit=8`), refetchInterval: 20000 })
  const trades = useQuery({ queryKey: ['trades', symbol], queryFn: () => get<MTrade[]>(`/market/${symbol}/trades?limit=12`), refetchInterval: 2500 })
  useEffect(() => { ui.closeTicket() }, [symbol]) // eslint-disable-line
  if (instruments && !ins) return <Navigate to="/markets" replace />
  const dp = ins?.price_dp ?? 2; const chg = num(live?.change_pct)
  const open = (s: 'BUY' | 'SELL') => { ui.openTicket(s); setTimeout(() => document.getElementById('qty')?.focus(), 400) }

  return (
    <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_340px] xl:grid-cols-[280px_minmax(0,1fr)_340px]">
      <div className="hidden xl:block"><div className="sticky top-[72px]"><WatchlistPanel active={symbol} /></div></div>
      <div className="min-w-0 space-y-5">
        <section className="card p-4 sm:p-5">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div>
              <div className="flex items-center gap-2"><h1 className="text-2xl font-extrabold tracking-tight">{symbol}</h1>{ins && <span className="text-muted">{ins.name}</span>}<Chip title="Crypto instrument, shown stock-style for learning">crypto</Chip><Chip tone="muted" className="hidden sm:inline-flex">{clock?.feed?.mode ?? 'simulation'}</Chip></div>
              <div className="mt-1.5 flex items-baseline gap-3">
                {live ? <Flash value={live.ltp} className="text-[34px] font-extrabold leading-none">{fmt(live.ltp, dp)}</Flash> : <Skel className="h-9 w-44" />}
                {live && <span className={clsx('num text-sm font-bold', tone(chg))}>{chg >= 0 ? '▲' : '▼'} {fmt(live.change, dp, { sign: true })} ({pct(chg)})</span>}
              </div>
              <p className="mt-1 text-xs text-muted">LTP is the latest market trade, or the midpoint before the first trade.</p>
            </div>
            <div className="ml-auto flex flex-col items-end gap-2"><QuoteAge /><div className="hidden sm:flex gap-2"><button className="btn-buy h-10 w-28" onClick={() => open('BUY')}>BUY</button><button className="btn-sell h-10 w-28" onClick={() => open('SELL')}>SELL</button></div></div>
          </div>
          <div className="mt-4 grid gap-4 border-t border-line/60 pt-4 sm:grid-cols-3">
            {live ? <DayRange lo={live.day_low} hi={live.day_high} p={live.ltp} dp={dp} /> : <Skel className="h-10" />}
            <div><p className="label">Market volume</p><p className="num mt-1 text-sm font-semibold">{live ? fmt(live.volume, 2) : '—'} <span className="text-muted">{symbol}</span></p></div>
            <div><p className="label">Market time</p><p className="mt-1 text-sm font-semibold">{clock?.session_label ?? '—'} <span className="text-muted num">· {clock ? fmtTime(clock.display_ts_ms) : ''} UTC</span></p></div>
          </div>
        </section>

        <section className="card overflow-hidden" aria-label="Price chart">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line/60 px-3 py-2.5">
            <Segmented size="sm" label="Timeframe" value={tf} onChange={setTf} options={(['5s', '1m', '5m', '15m'] as const).map((v) => ({ v, label: v }))} />
            <div className="flex items-center gap-3 text-xs text-muted"><span className="hidden md:inline">Time UTC</span><button className="flex items-center gap-1.5 rounded-lg px-2 h-8 hover:bg-surface2 hover:text-fg" onClick={() => setTable(!table)} aria-pressed={table}>{table ? <LineChart size={14} /> : <Table2 size={14} />}{table ? 'Show chart' : 'Show as table'}</button></div>
          </div>
          <div className="h-[300px] sm:h-[380px]"><Suspense fallback={<div className="skeleton h-full" />}>{table ? <CandleTable symbol={symbol} tf={tf} dp={dp} /> : <CandleChart symbol={symbol} tf={tf} dp={dp} />}</Suspense></div>
        </section>

        <div className="grid gap-5 md:grid-cols-2">
          <section data-tour="prices" className="card overflow-hidden" aria-label="Our prices">
            <div className="flex items-center justify-between border-b border-line/60 px-4 py-3">
              <div><h2 className="font-bold">Our prices</h2><p className="text-xs text-muted">Posted by our AI dealer · tap a level to trade</p></div>
              {live && <QuoteRing quote={live.quote} />}
            </div>
            <div className="py-2">{live ? <DepthLadder quote={live.quote} dp={dp} onPick={open} /> : <div className="space-y-2 p-4">{[0, 1, 2, 3, 4].map((k) => <Skel key={k} className="h-9" />)}</div>}</div>
            {live?.quote.halted && <p className="mx-4 mb-4 rounded-xl border border-warn/40 bg-warn/10 px-3 py-2 text-xs text-warn">{ins?.data_available === false ? `No market data for ${symbol} on this feed. Trading is unavailable for this instrument.` : 'Dealer quotes are suspended.'}</p>}
          </section>
          <section className="card overflow-hidden" aria-label="Headlines">
            <div className="flex items-center justify-between border-b border-line/60 px-4 py-3"><h2 className="flex items-center gap-2 font-bold"><Newspaper size={16} className="text-brand2" />Headlines</h2><button onClick={() => setWhy(true)} className="flex items-center gap-1 text-xs text-muted hover:text-fg"><HelpCircle size={13} />Why am I seeing this?</button></div>
            <p className="px-4 pt-3 text-[11px] font-semibold uppercase tracking-wider text-warn" title="General market news headlines, not news about this specific instrument">Illustrative headlines · not specific to this instrument</p>
            {news.isLoading ? <div className="space-y-3 p-4">{[0, 1, 2].map((k) => <Skel key={k} className="h-10" />)}</div> : news.error ? <ErrorState error={news.error} retry={() => news.refetch()} /> : !news.data?.length ? <Empty title="No headlines yet" body="No headlines available for this feed." /> : (
              <ul className="divide-y divide-line/50 px-4 pb-2">{news.data.slice(0, 5).map((n) => (
                <li key={n.id} className="py-3"><p className="text-sm font-medium leading-snug">{n.headline}</p>
                  <div className="mt-1.5 flex items-center gap-2 text-xs text-muted"><span className="num">{fmtTime(n.published_ms, false)}</span><span>{n.source}</span><Chip tone={sentTone[n.sentiment.label]} title="Automated score; may be wrong">{n.sentiment.label[0].toUpperCase() + n.sentiment.label.slice(1)} {fmt(n.sentiment.score, 2)}</Chip></div></li>))}</ul>)}
          </section>
        </div>

        <section className="card overflow-hidden" aria-label="Reference order book">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line px-4 py-3">
            <h2 className="font-bold">Reference book</h2>
            <span className="num text-xs text-muted">Spread {fmt(live?.spread, dp)} · 1 min volatility {fmt(live?.volatility_bp)} bp</span>
          </div>
          {live?.bids && live.asks && live.feed?.healthy ? <div className="overflow-x-auto">
            <table className="w-full text-right text-xs sm:text-sm"><thead><tr>
              {['Bid size','Bid','Ask','Ask size'].map(x => <th key={x} className="px-3 py-2 text-muted">{x}</th>)}
            </tr></thead><tbody>{live.bids.map((bid,i) => <tr key={i} className="num border-t border-line/40">
              <td className="px-3 py-2">{fmt(bid.size,3)}</td><td className="bg-pos/5 px-3 font-semibold text-pos">{fmt(bid.price,dp)}</td>
              <td className="bg-neg/5 px-3 font-semibold text-neg">{fmt(live.asks?.[i].price,dp)}</td><td className="px-3">{fmt(live.asks?.[i].size,3)}</td>
            </tr>)}</tbody></table>
          </div> : <p className="p-4 text-sm text-muted">Waiting for a synchronized five-level book.</p>}
        </section>
        <section className="card overflow-hidden" aria-label="Recent market trades">
          <div className="flex items-center gap-2 border-b border-line/60 px-4 py-3"><Activity size={16} className="text-brand2" /><h2 className="font-bold">Recent trades</h2><span className="text-xs text-muted">(reference market)</span></div>
          {trades.isLoading ? <div className="space-y-2 p-4"><Skel className="h-6" /><Skel className="h-6" /></div> : (
            <table className="w-full text-sm"><thead><tr><th className="th">Time UTC</th><th className="th text-right">Price</th><th className="th text-right">Qty</th><th className="th text-right">Side</th></tr></thead>
              <tbody>{trades.data?.slice(0, 8).map((t, i) => <tr key={i} className="border-t border-line/40 num"><td className="td text-muted">{fmtTime(t.t_ms)}</td><td className={clsx('td text-right', t.side === 'buy' ? 'text-pos' : 'text-neg')}>{fmt(t.price, dp)}</td><td className="td text-right">{fmt(t.qty, 2)}</td><td className={clsx('td text-right text-xs font-semibold', t.side === 'buy' ? 'text-pos' : 'text-neg')}>{t.side === 'buy' ? '▲ buy' : '▼ sell'}</td></tr>)}</tbody></table>)}
        </section>
      </div>

      {desktop && <aside data-tour="ticket"><div className="card sticky top-[72px] p-4"><h2 className="mb-3 flex items-center justify-between font-bold">Order ticket<span className="text-xs font-semibold text-muted">{symbol}</span></h2><OrderTicket symbol={symbol} /></div></aside>}

      <div className="fixed inset-x-0 bottom-14 z-30 grid grid-cols-2 gap-3 border-t border-line bg-bg/90 p-3 backdrop-blur-xl md:bottom-0 lg:hidden">
        <button className="btn-buy h-12" onClick={() => open('BUY')}>BUY {symbol}</button><button className="btn-sell h-12" onClick={() => open('SELL')}>SELL {symbol}</button>
      </div>
      {!desktop && <Sheet open={ui.ticket.open} onClose={ui.closeTicket} title={`Order · ${symbol}`}><OrderTicket symbol={symbol} onDone={ui.closeTicket} /></Sheet>}
      <Modal open={why} onClose={() => setWhy(false)} title="Why am I seeing this?" footer={<button className="btn-primary" onClick={() => setWhy(false)}>Got it</button>}>
        <p className="text-sm text-muted">These are general finance and crypto headlines, not matched to {symbol}. Sentiment tags are automated scores and may be wrong. They are illustrative and have no influence on your orders.</p>
      </Modal>
    </div>
  )
}
