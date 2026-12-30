import { useState } from 'react'
import { Link } from 'react-router-dom'
import { Info, X, ArrowRight, MousePointerClick, Gauge, Timer } from 'lucide-react'
import { WatchlistPanel } from '../components/Watchlist'
import { useMarket, useAuth, useUi } from '../lib/store'
import { useInstruments } from '../lib/hooks'
import { fmt, pct, tone, num } from '../lib/format'
import { Sparkline, Flash } from '../components/Spark'
import { Skel } from '../components/ui'

export default function Markets() {
  const user = useAuth((s) => s.user); const [hide, setHide] = useState(() => localStorage.getItem('quoteo-banner') === '1')
  const { data: ins } = useInstruments(); const ticks = useMarket((s) => s.ticks); const hist = useMarket((s) => s.hist); const setTour = useUi((s) => s.setTour)
  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-2xl font-extrabold tracking-tight">Hello, {user?.display_name?.split(' ')[0]}</h1>
        <p className="text-sm text-muted">Pick an instrument to see our prices and place a simulated order.</p>
      </div>
      {!hide && (
        <div className="relative overflow-hidden rounded-2xl border border-brand/30 bg-gradient-to-r from-brand/15 via-brand2/10 to-transparent p-4 pr-12">
          <div className="flex gap-3"><Info size={20} className="mt-0.5 shrink-0 text-brand" /><p className="text-sm"><b>How this works.</b> Prices are a replay of past data and our dealer is an AI. The spread (the gap between buy and sell prices) is our fee for taking the other side. <button onClick={() => setTour(true)} className="font-semibold text-brand hover:underline">Take the 30-second tour →</button></p></div>
          <button aria-label="Dismiss" className="absolute right-3 top-3 text-muted hover:text-fg" onClick={() => { localStorage.setItem('quoteo-banner', '1'); setHide(true) }}><X size={16} /></button>
        </div>
      )}
      <div className="grid gap-3 sm:grid-cols-3">
        {(ins ?? [null, null, null]).map((i, k) => {
          const s = i ? ticks[i.symbol] : undefined; const chg = num(s?.change_pct)
          return i && s ? (
            <Link key={i.symbol} to={`/stock/${i.symbol}`} className="card group p-4 transition hover:-translate-y-0.5 hover:border-brand/40">
              <div className="flex items-start justify-between"><div><p className="text-lg font-extrabold">{i.symbol}</p><p className="text-xs text-muted">{i.name} · crypto</p></div><span className={`num rounded-lg px-2 py-0.5 text-xs font-bold ${chg >= 0 ? 'bg-pos/15 text-pos' : 'bg-neg/15 text-neg'}`}>{chg >= 0 ? '▲' : '▼'} {pct(chg)}</span></div>
              <div className="mt-3 flex items-end justify-between"><Flash value={s.ltp} className="text-2xl font-bold">{fmt(s.ltp, i.price_dp)}</Flash><Sparkline data={hist[i.symbol] ?? []} w={110} h={40} up={chg >= 0} /></div>
              <p className="mt-2 flex items-center gap-1 text-xs text-muted opacity-0 transition group-hover:opacity-100">Trade {i.symbol} <ArrowRight size={12} /></p>
            </Link>
          ) : <div key={k} className="card p-4"><Skel className="h-6 w-20" /><Skel className="mt-4 h-9 w-full" /></div>
        })}
      </div>
      <div className="grid gap-5 lg:grid-cols-[1fr_340px]">
        <WatchlistPanel big />
        <aside className="card p-5 space-y-4 h-fit">
          <h2 className="font-bold">Quick guide</h2>
          {[[MousePointerClick, 'Pick a price level', 'Click a buy or sell level in "Our prices" to prefill the ticket.'], [Gauge, 'Set a tolerance', 'Market orders only fill within the worst price you accept.'], [Timer, 'Mind the ring', 'The review dialog shows how long a quoted price stays valid.']].map(([I, t, d]: any) => (
            <div key={t} className="flex gap-3"><span className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-brand/12 text-brand"><I size={17} /></span><div><p className="text-sm font-semibold">{t}</p><p className="text-xs text-muted">{d}</p></div></div>))}
          <p className="text-[11px] text-faint border-t border-line pt-3">Change % compares the last replayed trade with the session open, not with our quote.</p>
        </aside>
      </div>
    </div>
  )
}
