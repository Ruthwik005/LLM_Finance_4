import { useState, Fragment } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { useInfiniteQuery, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Inbox, Briefcase, Wallet, RotateCcw, X, ChevronDown, ArrowLeft, Receipt, CheckCircle2, Circle } from 'lucide-react'
import clsx from 'clsx'
import { get, post, del, qs } from '../lib/api'
import { useFunds, useHoldings, useInstruments, errMsg } from '../lib/hooks'
import { useMarket, useUi, toast } from '../lib/store'
import { fmt, money, pct, tone, fmtDT, fmtTime, reasonText, num } from '../lib/format'
import { Chip, Empty, ErrorState, Modal, Segmented, Skel } from '../components/ui'
import { DepthLadder } from '../components/Market'
import type { Order, OrderDetail, StatementRow, TradeDetail, OStatus } from '../lib/types'

const ST: Record<OStatus, { label: string; tone: any }> = { open: { label: 'Open', tone: 'brand' }, partly_filled: { label: 'Partly filled', tone: 'warn' }, filled: { label: 'Filled', tone: 'pos' }, cancelled: { label: 'Cancelled', tone: 'muted' }, rejected: { label: 'Rejected', tone: 'neg' }, expired: { label: 'Expired', tone: 'muted' } }
export const SideChip = ({ side }: { side: string }) => side.toUpperCase() === 'BUY' ? <Chip tone="buy">▲ BUY</Chip> : <Chip tone="sell">▼ SELL</Chip>
const PageHead = ({ title, sub, right }: { title: string; sub?: string; right?: React.ReactNode }) => <div className="mb-4 flex flex-wrap items-end justify-between gap-3"><div><h1 className="text-2xl font-extrabold tracking-tight">{title}</h1>{sub && <p className="text-sm text-muted">{sub}</p>}</div>{right}</div>
const TableSkel = () => <div className="space-y-2 p-4">{[0, 1, 2, 3].map((k) => <Skel key={k} className="h-11" />)}</div>

export function Orders() {
  const ins = useInstruments().data; const qd = (sym: string) => ins?.find((i) => i.symbol === sym)?.qty_dp ?? 4; const pd = (sym: string) => ins?.find((i) => i.symbol === sym)?.price_dp ?? 2; const [tab, setTab] = useState<'open' | 'all'>('all'); const qc = useQueryClient(); const [exp, setExp] = useState<string | null>(null); const nav = useNavigate()
  const q = useInfiniteQuery({ queryKey: ['orders', tab], queryFn: ({ pageParam }) => get<{ items: Order[]; next_cursor: string | null }>(`/orders${qs({ status: tab, limit: 50, cursor: pageParam })}`), initialPageParam: undefined as string | undefined, getNextPageParam: (l) => l.next_cursor ?? undefined, refetchInterval: 6000 })
  const cancel = useMutation({ mutationFn: (id: string) => del<Order>(`/orders/${id}`), onSuccess: () => { toast('info', 'Order cancelled'); qc.invalidateQueries({ queryKey: ['orders'] }); qc.invalidateQueries({ queryKey: ['funds'] }) }, onError: (e) => toast('error', 'Could not cancel', errMsg(e)) })
  const rows = q.data?.pages.flatMap((p) => p.items) ?? []
  return (
    <div>
      <PageHead title="Orders" sub="All orders includes filled, pending, cancelled and rejected orders." right={<Segmented label="Order filter" value={tab} onChange={setTab} options={[{ v: 'all', label: 'All orders' }, { v: 'open', label: 'Open' }]} />} />
      <div className="card overflow-hidden">
        {q.isLoading ? <TableSkel /> : q.error ? <ErrorState error={q.error} retry={() => q.refetch()} /> : !rows.length ? (
          <Empty icon={<Inbox size={26} />} title={tab === 'open' ? 'No open orders' : 'No orders yet'} body={tab === 'open' ? 'Limit orders that have not reached our price wait here.' : 'Your first order will appear here, including any that were rejected.'} action={tab === 'open' ? <button className="btn-primary h-10" onClick={() => setTab('all')}>View all orders</button> : <Link className="btn-primary h-10" to="/stock/BTC">Place your first order</Link>} />
        ) : (
          <>
            <div className="hidden overflow-x-auto md:block">
              <table className="w-full text-sm"><thead><tr><th className="th">Time</th><th className="th">Symbol</th><th className="th">Side</th><th className="th">Type</th><th className="th text-right">Qty</th><th className="th text-right">Filled</th><th className="th text-right">Price / avg</th><th className="th">Status</th><th className="th">Reason</th><th className="th" /></tr></thead>
                <tbody>{rows.map((o) => (
                  <Fragment key={o.id}>
                    <tr className="cursor-pointer border-t border-line/50 hover:bg-surface2/50" onClick={() => setExp(exp === o.id ? null : o.id)}>
                      <td className="td num text-muted">{fmtTime(o.created_ms)}</td><td className="td font-bold">{o.symbol}</td><td className="td"><SideChip side={o.side} /></td><td className="td text-muted">{o.type === 'MARKET' ? 'Market' : 'Limit'}</td>
                      <td className="td num text-right">{fmt(o.qty, qd(o.symbol))}</td><td className="td num text-right">{fmt(o.filled_qty, qd(o.symbol))}</td><td className="td num text-right">{fmt(o.avg_price ?? o.limit_price, pd(o.symbol))}</td>
                      <td className="td"><Chip tone={ST[o.status].tone}>{ST[o.status].label}</Chip></td><td className="td max-w-[260px] truncate text-xs text-muted" title={reasonText(o.reason_code, o.reason_text)}>{reasonText(o.reason_code, o.reason_text)}</td>
                      <td className="td text-right" onClick={(e) => e.stopPropagation()}>{o.type === 'LIMIT' && (o.status === 'open' || o.status === 'partly_filled') && <button className="btn-danger h-8 !px-3 text-xs" disabled={cancel.isPending} onClick={() => cancel.mutate(o.id)}><X size={13} />Cancel</button>}</td>
                    </tr>
                    {exp === o.id && <tr key={o.id + 'x'} className="bg-surface2/40"><td colSpan={10} className="px-4 py-3"><OrderExpand qd={qd(o.symbol)} pd={pd(o.symbol)} o={o} onOpen={(f) => nav(`/trade/${f}`)} /></td></tr>}
                  </Fragment>))}</tbody></table>
            </div>
            <ul className="divide-y divide-line/50 md:hidden">{rows.map((o) => (
              <li key={o.id} className="space-y-2 p-4"><div className="flex items-center justify-between"><div className="flex items-center gap-2"><span className="font-bold">{o.symbol}</span><SideChip side={o.side} /></div><Chip tone={ST[o.status].tone}>{ST[o.status].label}</Chip></div>
                <div className="flex justify-between text-sm num"><span className="text-muted">{o.type === 'MARKET' ? 'Market' : 'Limit'} · {fmt(o.filled_qty, qd(o.symbol))}/{fmt(o.qty, qd(o.symbol))}</span><span>{fmt(o.avg_price ?? o.limit_price, pd(o.symbol))}</span></div>
                {o.reason_code && <p className="text-xs text-muted">{reasonText(o.reason_code, o.reason_text)}</p>}
                <OrderExpand qd={qd(o.symbol)} pd={pd(o.symbol)} o={o} onOpen={(f) => nav(`/trade/${f}`)} compact />
                {o.type === 'LIMIT' && (o.status === 'open' || o.status === 'partly_filled') && <button className="btn-danger h-10 w-full" onClick={() => cancel.mutate(o.id)}>Cancel order</button>}</li>))}</ul>
            {q.hasNextPage && <div className="border-t border-line p-3 text-center"><button className="btn-ghost h-9" onClick={() => q.fetchNextPage()}>Load more</button></div>}
          </>)}
      </div>
    </div>
  )
}
function OrderExpand({ o, onOpen, compact, qd, pd }: { qd: number; pd: number; o: Order; onOpen: (f: string) => void; compact?: boolean }) {
  if (!o.fills.length) return compact ? null : <p className="text-xs text-muted">No fills. {o.status === 'open' ? 'Waiting for our price to reach your limit.' : ''}</p>
  return <div className="flex flex-wrap gap-2">{o.fills.map((f, i) => <button key={i} onClick={() => f.fill_id != null && onOpen(String(f.fill_id))} disabled={f.fill_id == null} className="rounded-lg border border-line bg-surface2/60 px-2.5 py-1 text-xs num hover:border-brand/50"><Receipt size={11} className="mr-1 inline" />L{f.level}: {fmt(f.qty, qd)} @ {fmt(f.price, pd)}</button>)}</div>
}

export function Holdings() {
  const { data, isLoading, error, refetch } = useHoldings(); const ins = useInstruments().data; const ui = useUi(); const nav = useNavigate()
  return (
    <div>
      <PageHead title="Holdings" sub="What you currently own in the simulation." />
      {data && (
        <div className="mb-4 grid gap-3 sm:grid-cols-3">
          <div className="card p-4"><p className="label">Current value</p><p className="num mt-1 text-2xl font-bold">{money(data.total_value)} <span className="text-sm text-muted">VUSD</span></p></div>
          <div className="card p-4"><p className="label">Unrealised P&L</p><p className={clsx('num mt-1 text-2xl font-bold', tone(data.total_pnl))}>{money(data.total_pnl, true)}</p></div>
          <div className="card p-4"><p className="label">Realised P&L before fees</p><p className="num mt-1 text-2xl font-bold">{data.realised_before_fees ? money(data.realised_before_fees, true) : '—'}</p></div>
        </div>)}
      <div className="card overflow-hidden">
        {isLoading ? <TableSkel /> : error ? <ErrorState error={error} retry={refetch} /> : !data?.items.length ? <Empty icon={<Briefcase size={26} />} title="You do not hold anything" body="Buy something from the watchlist and it will show up here." action={<Link to="/markets" className="btn-primary h-10">Go to markets</Link>} /> : (
          <div className="overflow-x-auto"><table className="w-full text-sm"><thead><tr><th className="th">Symbol</th><th className="th text-right">Qty</th><th className="th text-right">Avg price</th><th className="th text-right">LTP</th><th className="th text-right">Value</th><th className="th text-right">P&L</th><th className="th text-right">Day change</th><th className="th" /></tr></thead>
            <tbody>{data.items.map((h) => (
              <tr key={h.symbol} className="border-t border-line/50 hover:bg-surface2/40"><td className="td"><Link to={`/stock/${h.symbol}`} className="font-bold hover:text-brand">{h.symbol}</Link> <Chip className="!py-0 !text-[9px]">crypto</Chip></td>
                <td className="td num text-right">{fmt(h.qty, ins?.find((i) => i.symbol === h.symbol)?.qty_dp ?? 2)}</td><td className="td num text-right">{fmt(h.avg_price, 2)}</td><td className="td num text-right">{fmt(h.last_price, 2)}</td><td className="td num text-right">{money(h.value)}</td>
                <td className={clsx('td num text-right font-semibold', tone(h.pnl))}>{money(h.pnl, true)} <span className="text-xs">({pct(h.pnl_pct)})</span></td><td className={clsx('td num text-right', tone(h.day_change))}>{money(h.day_change, true)}</td>
                <td className="td text-right"><button className="btn-sell h-8 !px-3 text-xs" onClick={() => { ui.openTicket('SELL'); nav(`/stock/${h.symbol}`) }}>Sell</button></td></tr>))}
              <tr className="border-t-2 border-line bg-surface2/40 font-semibold"><td className="td" colSpan={4}>Total</td><td className="td num text-right">{money(data.total_value)}</td><td className={clsx('td num text-right', tone(data.total_pnl))}>{money(data.total_pnl, true)}</td><td colSpan={2} /></tr></tbody></table></div>)}
      </div>
      <p className="mt-3 text-xs text-muted">P&L uses the middle price, not what you would get when selling.</p>
    </div>
  )
}

export function Funds() {
  const f = useFunds(); const qc = useQueryClient(); const [confirm, setConfirm] = useState(false)
  const st = useInfiniteQuery({ queryKey: ['statement'], queryFn: ({ pageParam }) => get<{ items: StatementRow[]; next_cursor: string | null }>(`/funds/statement${qs({ limit: 50, cursor: pageParam })}`), initialPageParam: undefined as string | undefined, getNextPageParam: (l) => l.next_cursor ?? undefined })
  const reset = useMutation({ mutationFn: () => post('/funds/reset'), onSuccess: () => { toast('success', 'Account reset', `Funds restored to ${money(f.data?.starting_funds)} VUSD.`); setConfirm(false); qc.invalidateQueries() }, onError: (e) => { toast('error', 'Reset failed', errMsg(e)); setConfirm(false) } })
  const d = f.data; const rows = st.data?.pages.flatMap((p) => p.items) ?? []
  const tiles = d ? [['Available', d.available, true], ['Reserved (open buy limits)', d.reserved], ['Holdings value', d.holdings_value], ['Total equity', d.total_equity]] : []
  return (
    <div>
      <PageHead title="Funds" sub="Virtual money only." right={<button className="btn-ghost h-10" onClick={() => setConfirm(true)}><RotateCcw size={15} />Reset to {d ? money(d.starting_funds, false).replace(/\.00$/, '') : '…'} VUSD</button>} />
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {f.isLoading ? [0, 1, 2, 3].map((k) => <Skel key={k} className="h-24" />) : tiles.map(([k, v, hero]: any) => <div key={k} className={clsx('card p-4', hero && 'border-brand/40 bg-gradient-to-br from-brand/15 to-transparent')}><p className="label">{k}</p><p className="num mt-1.5 text-2xl font-bold">{money(v)}</p><p className="text-xs text-muted">VUSD</p></div>)}
      </div>
      <h2 className="mb-3 mt-7 text-lg font-bold">Statement</h2>
      <div className="card overflow-hidden">
        {st.isLoading ? <TableSkel /> : !rows.length ? <Empty icon={<Wallet size={26} />} title="No transactions yet" body="Trades, fees and resets will be listed here." /> : (
          <div className="overflow-x-auto"><table className="w-full text-sm"><thead><tr><th className="th">Time</th><th className="th">Type</th><th className="th">Ref</th><th className="th text-right">Amount</th><th className="th text-right">Balance</th></tr></thead>
            <tbody>{rows.map((r, i) => <tr key={i} className="border-t border-line/50"><td className="td num text-muted">{fmtDT(r.t_ms)}</td><td className="td"><Chip tone={r.type === 'credit' || r.type === 'reset' ? 'brand' : r.type === 'fee' ? 'warn' : 'muted'}>{r.type}</Chip></td><td className="td text-xs text-muted">{r.ref}</td><td className={clsx('td num text-right', tone(r.amount))}>{money(r.amount, true)}</td><td className="td num text-right">{money(r.balance_after)}</td></tr>)}</tbody></table></div>)}
        {st.hasNextPage && <div className="border-t border-line p-3 text-center"><button className="btn-ghost h-9" onClick={() => st.fetchNextPage()}>Load more</button></div>}
      </div>
      <Modal open={confirm} onClose={() => setConfirm(false)} title="Reset your account?" footer={<><button className="btn-ghost" onClick={() => setConfirm(false)}>Cancel</button><button className="btn-primary" onClick={() => reset.mutate()} disabled={reset.isPending}>Reset account</button></>}>
        <p className="text-sm text-muted">This restores your virtual funds to {money(d?.starting_funds)} VUSD and clears your holdings. You can do this at most 3 times per day.</p>
      </Modal>
    </div>
  )
}

export function TradeDetailPage() {
  const { id = '' } = useParams(); const q = useQuery({ queryKey: ['trade', id], queryFn: () => get<TradeDetail>(`/trades/${id}`) })
  const d = q.data; const ins = useInstruments().data?.find((i) => i.symbol === d?.symbol); const o = useQuery({ queryKey: ['order', d?.order_id], queryFn: () => get<OrderDetail>(`/orders/${d!.order_id}`), enabled: !!d })
  return (
    <div className="mx-auto max-w-2xl">
      <Link to="/orders" className="mb-3 inline-flex items-center gap-1 text-sm text-muted hover:text-fg"><ArrowLeft size={15} />Orders</Link>
      {q.isLoading ? <Skel className="h-72" /> : q.error ? <ErrorState error={q.error} retry={() => q.refetch()} /> : d && (
        <div className="card p-5 sm:p-6 space-y-5">
          <div className="flex items-center justify-between"><div className="flex items-center gap-2"><h1 className="text-xl font-extrabold">{d.symbol}</h1><SideChip side={d.side} /></div><Chip tone="pos">Filled</Chip></div>
          <p className="rounded-xl bg-surface2/70 p-4 text-[15px]">{d.plain_text}</p>
          <dl className="grid grid-cols-2 gap-4 text-sm">{[['Quantity', fmt(d.qty, ins?.qty_dp ?? 2)], ['Price', fmt(d.price, ins?.price_dp ?? 2)], ['Fee', `${fmt(d.fee, 4)} VUSD`], ['Replay time', fmtDT(d.t_ms)]].map(([k, v]) => <div key={k}><dt className="label">{k}</dt><dd className="num mt-1 font-semibold">{v}</dd></div>)}</dl>
          <div><p className="label mb-2">Our prices when you traded (v{d.quote_seen.version})</p><div className="rounded-xl border border-line/60 py-1"><DepthLadder quote={d.quote_seen} dp={ins?.price_dp ?? 2} /></div></div>
          {o.data && <div><p className="label mb-2">Order timeline</p><ol className="space-y-2">{o.data.timeline.map((t, i) => <li key={i} className="flex items-center gap-3 text-sm"><CheckCircle2 size={16} className="text-pos" /><span className="font-medium capitalize">{t.event.replace('_', ' ')}</span><span className="text-muted">{t.detail}</span><span className="num ml-auto text-xs text-faint">{fmtTime(t.t_ms)}</span></li>)}</ol></div>}
        </div>)}
    </div>
  )
}
