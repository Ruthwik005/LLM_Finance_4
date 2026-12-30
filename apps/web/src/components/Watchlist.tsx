import { useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { Star, Search, ArrowUpDown } from 'lucide-react'
import clsx from 'clsx'
import { put } from '../lib/api'
import { useInstruments, useWatchlist, useSnapshotQ } from '../lib/hooks'
import { useMarket } from '../lib/store'
import { fmt, pct, tone, num } from '../lib/format'
import { Sparkline, Flash } from './Spark'
import { Chip, Empty, Segmented, Skel } from './ui'
import type { Instrument } from '../lib/types'

function Row({ ins, active, starred, onStar, big }: { ins: Instrument; active?: boolean; starred: boolean; onStar: () => void; big?: boolean }) {
  useSnapshotQ(ins.symbol)
  const s = useMarket((x) => x.ticks[ins.symbol]); const hist = useMarket((x) => x.hist[ins.symbol])
  const chg = num(s?.change_pct)
  const gapBp = s && s.quote.asks[0] && s.quote.bids[0] ? ((num(s.quote.asks[0].price) - num(s.quote.bids[0].price)) / num(s.quote.mid)) * 1e4 : NaN
  return (
    <li className={clsx('group relative flex items-center gap-3 rounded-2xl border border-transparent px-3 transition', big ? 'h-[72px]' : 'h-[60px]', active ? 'bg-brand/10 border-brand/30' : 'hover:bg-surface2/70')}>
      <button aria-label={starred ? `Remove ${ins.symbol} from watchlist` : `Add ${ins.symbol} to watchlist`} aria-pressed={starred} onClick={onStar} className="grid h-8 w-8 place-items-center rounded-lg text-faint hover:text-warn"><Star size={16} className={starred ? 'fill-warn text-warn' : ''} /></button>
      <Link to={`/stock/${ins.symbol}`} className="flex min-w-0 flex-1 items-center gap-3 outline-offset-4" aria-label={`${ins.name}, open`}>
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-1.5"><span className="font-bold">{ins.symbol}</span>{big && <Chip className="!py-0 !text-[9px]" title="Crypto instrument, shown stock-style for learning">crypto</Chip>}</div>
          <p className="truncate text-xs text-muted">{ins.name}{big && isFinite(gapBp) && <span className="num"> · gap {gapBp.toFixed(1)} bp</span>}</p>
        </div>
        <div className="hidden sm:block"><Sparkline data={hist ?? []} w={big ? 110 : 56} h={big ? 34 : 24} up={chg >= 0} /></div>
        <div className="text-right">
          {s ? <><Flash value={s.ltp} className="block text-[15px] font-semibold">{fmt(s.ltp, ins.price_dp)}</Flash><span className={clsx('num text-xs font-semibold', tone(chg))}>{chg >= 0 ? '▲' : '▼'} {pct(chg)}</span></> : <div className="space-y-1.5"><Skel className="h-4 w-20" /><Skel className="h-3 w-12 ml-auto" /></div>}
        </div>
      </Link>
    </li>
  )
}
export function WatchlistPanel({ active, big }: { active?: string; big?: boolean }) {
  const { data: ins, isLoading } = useInstruments(); const wl = useWatchlist(); const qc = useQueryClient()
  const [scope, setScope] = useState<'starred' | 'all'>('starred'); const [q, setQ] = useState(''); const [sort, setSort] = useState<'name' | 'chg'>('name')
  const ticks = useMarket((s) => s.ticks)
  const starred = wl.data?.symbols ?? []
  const save = useMutation({ mutationFn: (symbols: string[]) => put('/watchlist', { symbols }), onMutate: async (symbols) => { qc.setQueryData(['watchlist'], { symbols }) }, onSettled: () => qc.invalidateQueries({ queryKey: ['watchlist'] }) })
  const toggle = (s: string) => save.mutate(starred.includes(s) ? starred.filter((x) => x !== s) : [...starred, s])
  const rows = useMemo(() => {
    let r = (ins ?? []).filter((i) => scope === 'all' || starred.includes(i.symbol))
    if (q) r = r.filter((i) => (i.symbol + i.name).toLowerCase().includes(q.toLowerCase()))
    return [...r].sort((a, b) => sort === 'chg' ? num(ticks[b.symbol]?.change_pct) - num(ticks[a.symbol]?.change_pct) : a.symbol.localeCompare(b.symbol))
  }, [ins, starred, scope, q, sort, ticks])
  return (
    <section data-tour="watchlist" className="card flex flex-col overflow-hidden" aria-label="Watchlist">
      <div className="space-y-3 border-b border-line/70 p-3">
        <div className="flex items-center justify-between gap-2">
          <Segmented size="sm" label="Watchlist scope" value={scope} onChange={setScope} options={[{ v: 'starred', label: <>★ Watchlist</> }, { v: 'all', label: 'All' }]} />
          <button onClick={() => setSort(sort === 'name' ? 'chg' : 'name')} className="flex items-center gap-1 rounded-lg px-2 h-7 text-xs text-muted hover:bg-surface2 hover:text-fg" aria-label={`Sort by ${sort === 'name' ? 'change' : 'name'}`}><ArrowUpDown size={13} />{sort === 'name' ? 'A–Z' : 'Change'}</button>
        </div>
        <div className="relative"><Search size={15} className="absolute left-3 top-2.5 text-faint" /><input id="wl-search" aria-label="Search instruments" placeholder="Search  ( / )" value={q} onChange={(e) => setQ(e.target.value)} className="input !h-9 pl-9 text-[13px]" /></div>
      </div>
      <ul className="p-1.5 flex-1">
        {isLoading ? [0, 1, 2].map((k) => <li key={k} className="flex h-[60px] items-center gap-3 px-3"><Skel className="h-8 w-8" /><Skel className="h-8 flex-1" /></li>)
          : rows.map((i) => <Row key={i.symbol} ins={i} active={active === i.symbol} starred={starred.includes(i.symbol)} onStar={() => toggle(i.symbol)} big={big} />)}
      </ul>
      {!isLoading && !rows.length && (scope === 'starred' && !q ? <Empty icon={<Star size={26} />} title="Your watchlist is empty" body="Add instruments with the star to keep them here." action={<button className="btn-ghost h-9" onClick={() => setScope('all')}>Browse all instruments</button>} /> : <Empty title="No matches" body={`Nothing matches “${q}”.`} />)}
    </section>
  )
}
