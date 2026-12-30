import { useEffect, useMemo, useRef, useState } from 'react'
import clsx from 'clsx'
import { useNow } from '../lib/hooks'
import { useMarket, useUi } from '../lib/store'
import { fmt, fmtTime } from '../lib/format'
import type { Quote } from '../lib/types'
import { Skel } from './ui'

export function CountdownRing({ expiresAt, total = 6000, size = 44 }: { expiresAt: number; total?: number; size?: number }) {
  const now = useNow(80)
  const left = Math.max(0, expiresAt - now); const frac = Math.min(1, left / total); const r = size / 2 - 4; const c = 2 * Math.PI * r
  const col = frac > .4 ? 'rgb(var(--brand2))' : frac > .18 ? 'rgb(var(--warn))' : 'rgb(var(--neg))'
  return (
    <div className="relative grid place-items-center" style={{ width: size, height: size }} role="timer" aria-label={`Price valid for ${(left / 1000).toFixed(1)} seconds`}>
      <svg width={size} height={size} className="-rotate-90">
        <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="rgb(var(--line))" strokeWidth="3.5" />
        <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke={col} strokeWidth="3.5" strokeLinecap="round" strokeDasharray={c} strokeDashoffset={c * (1 - frac)} />
      </svg>
      <span className="absolute num text-[11px] font-semibold">{(left / 1000).toFixed(1)}</span>
    </div>
  )
}

/** The 2 bid + 2 ask AI quote levels as a real table with size bars. */
export function DepthLadder({ quote, dp, onPick }: { quote: Quote; dp: number; onPick?: (side: 'BUY' | 'SELL') => void }) {
  const max = Math.max(...[...quote.bids, ...quote.asks].map((l) => parseFloat(l.size)), 0.0001)
  const asks = [...quote.asks].reverse().map((l, i) => ({ ...l, n: 2 - i }))
  const bids = quote.bids.map((l, i) => ({ ...l, n: i + 1 }))
  if (!quote.asks.length || !quote.bids.length) return <div className="px-4 py-8 text-center text-sm text-muted" role="status">{quote.halted ? 'Quoting is halted by the market operator. No prices are posted right now.' : 'No prices are posted right now.'}</div>
  const spread = parseFloat(quote.asks[0].price) - parseFloat(quote.bids[0].price)
  const row = (l: { price: string; size: string; n: number }, side: 'ask' | 'bid') => {
    const w = (parseFloat(l.size) / max) * 100; const ask = side === 'ask'
    return (
      <tr key={side + l.n} className="group relative h-10 cursor-pointer" onClick={() => onPick?.(ask ? 'BUY' : 'SELL')}>
        <td className="pl-3 w-[34%] text-xs font-medium text-muted">{ask ? 'Buy from us' : 'Sell to us'}{l.n === 1 ? '' : ' (L2)'}</td>
        <td className={clsx('relative text-right num text-[15px] font-semibold', ask ? 'text-buy' : 'text-sell')}>{fmt(l.price, dp)}</td>
        <td className="relative pr-3 text-right num text-sm w-[34%]">
          <span className={clsx('absolute inset-y-1 right-2 rounded-md transition-all duration-300 group-hover:opacity-100 opacity-80', ask ? 'bg-buy/20' : 'bg-sell/20')} style={{ width: `calc(${w}% - 8px)` }} />
          <span className="relative">{fmt(l.size, 2)}</span>
        </td>
      </tr>
    )
  }
  return (
    <table className="w-full" aria-label="Our prices: two buy-from-us levels and two sell-to-us levels">
      <thead className="sr-only"><tr><th>Side</th><th>Price</th><th>Size</th></tr></thead>
      <tbody>
        {asks.map((l) => row(l, 'ask'))}
        <tr className="h-9"><td colSpan={3}><div className="mx-3 flex items-center justify-between rounded-lg bg-surface2/80 px-3 py-1.5 text-xs"><span className="label !text-[10px]">Mid</span><span className="num font-semibold">{fmt(quote.mid, dp)}</span><span className="text-muted">Gap <span className="num">{fmt(spread, dp)}</span></span></div></td></tr>
        {bids.map((l) => row(l, 'bid'))}
      </tbody>
    </table>
  )
}

