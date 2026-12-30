import { useState } from 'react'
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis, ReferenceLine, Area, AreaChart } from 'recharts'
import { CheckCircle2, Wallet } from 'lucide-react'
import clsx from 'clsx'
import { AdminHead, Kpi, Panel, Gauge, useAdminQ, useColors, ChartTip, ConfirmDialog, useAdminPost, QErr } from './common'
import { fmt, money, tone, fmtTime, fmtDT, num } from '../../lib/format'
import { Segmented, Skel, Chip, Empty } from '../../components/ui'
import type { AdminInventory, AdminPnl, AdminCapital } from '../../lib/types'

export function Inventory() {
  const q = useAdminQ<AdminInventory>('inv', '/admin/inventory', 3000); const d = q.data; const c = useColors(); const act = useAdminPost()
  const [dlg, setDlg] = useState<null | { kind: 'restock' | 'destock'; symbol: string }>(null); const [qty, setQty] = useState('0.50')
  return (
    <div>
      <AdminHead title="Inventory" sub="Dealer stock per instrument against the min/max limits. Manual restock and destock are Tier 2 actions." />
      {q.error && <QErr q={q} />}
      <div className="grid gap-4 lg:grid-cols-3">{(d?.items ?? [null, null, null]).map((i, k) => i ? (
        <div key={i.symbol} className="card p-5"><div className="mb-4 flex items-center justify-between"><div><p className="text-xl font-extrabold">{i.symbol}</p><p className="num text-xs text-muted">avg cost {fmt(i.avg_cost, 2)} · mark {fmt(i.mark, 2)}</p></div><div className="text-right"><p className="num font-bold">{money(i.value)}</p><p className={clsx('num text-xs', tone(i.unrealised))}>{money(i.unrealised, true)} unrealised</p></div></div>
          <Gauge label={`${i.symbol} held`} value={num(i.qty)} min={num(i.limit_min)} max={num(i.limit_max)} />
          <div className="mt-5 flex gap-2"><button className="btn-ghost h-9 flex-1 text-xs" onClick={() => setDlg({ kind: 'restock', symbol: i.symbol })}>Restock</button><button className="btn-ghost h-9 flex-1 text-xs" onClick={() => setDlg({ kind: 'destock', symbol: i.symbol })}>Destock</button></div></div>
      ) : <Skel key={k} className="h-56" />)}</div>
      <div className="mt-5 grid gap-5 xl:grid-cols-2">
        <Panel title="BTC inventory value over time"><div className="h-60">{!d ? <Skel className="h-full" /> : <ResponsiveContainer><AreaChart data={d.series.map((s) => ({ t: s.t_ms, v: num(s.value) }))} margin={{ left: -4 }}><defs><linearGradient id="iv" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor={c.brand2} stopOpacity=".35" /><stop offset="1" stopColor={c.brand2} stopOpacity="0" /></linearGradient></defs><CartesianGrid stroke={c.line} strokeOpacity=".4" vertical={false} /><XAxis dataKey="t" tickFormatter={(t) => fmtTime(t, false)} stroke={c.muted} fontSize={11} minTickGap={60} tickLine={false} /><YAxis stroke={c.muted} fontSize={11} domain={['auto', 'auto']} tickLine={false} axisLine={false} /><Tooltip content={<ChartTip fmtLabel={(t: number) => fmtTime(t)} />} /><Area dataKey="v" name="Value" stroke={c.brand2} fill="url(#iv)" strokeWidth={2} isAnimationActive={false} /></AreaChart></ResponsiveContainer>}</div></Panel>
        <Panel title="Restock / destock history">{!d ? <Skel className="h-40" /> : !d.restocks.length ? <Empty title="No restocks yet" body="Manual and automatic restocks will be listed here." /> : <table className="w-full text-sm"><thead><tr><th className="th">Time</th><th className="th">Kind</th><th className="th text-right">Qty</th><th className="th text-right">Price</th><th className="th text-right">Cost</th></tr></thead><tbody>{d.restocks.map((r, i) => <tr key={i} className="border-t border-line/50 num"><td className="td text-muted">{fmtDT(r.t_ms)}</td><td className="td"><Chip tone={r.kind === 'restock' ? 'buy' : 'sell'}>{r.kind}</Chip></td><td className="td text-right">{r.qty}</td><td className="td text-right">{fmt(r.price, 2)}</td><td className="td text-right text-neg">{money(r.cost)}</td></tr>)}</tbody></table>}</Panel>
      </div>
      <ConfirmDialog open={!!dlg} onClose={() => setDlg(null)} tier={2} title={`${dlg?.kind === 'restock' ? 'Restock' : 'Destock'} ${dlg?.symbol ?? ''}`} word="CONFIRM" confirmLabel={dlg?.kind === 'restock' ? 'Restock' : 'Destock'} busy={act.isPending}
        body={<div><label htmlFor="rq" className="label mb-1.5 block">Quantity</label><input id="rq" className="input num" value={qty} onChange={(e) => setQty(e.target.value)} /><p className="mt-2 text-xs">Trades with the outside market at the mid price plus fees. The cost is booked as restock cost.</p></div>}
        onConfirm={() => { act.mutate({ path: `/admin/${dlg!.kind}`, body: { symbol: dlg!.symbol, qty }, ok: `${dlg!.kind} submitted` }); setDlg(null) }} />
    </div>
  )
}

export function Pnl() {
  const [by, setBy] = useState<'session' | 'hour'>('session'); const q = useAdminQ<AdminPnl>('pnl' + by, `/admin/pnl?by=${by}`, 5000); const d = q.data; const c = useColors()
  const T = d?.total; const unexpl = num(T?.unexplained ?? '0')
  return (
    <div>
      <AdminHead title="Profit & loss" sub="net = spread earned + inventory effect + fee income − restock cost." right={<Segmented label="Group by" value={by} onChange={setBy} options={[{ v: 'session', label: 'Session' }, { v: 'hour', label: 'Hour' }]} />} />
      {q.error && <QErr q={q} />}
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-5">
        <Kpi loading={!d} label="Net" value={T && money(T.net, true)} tone={T && tone(T.net)} big />
        <Kpi loading={!d} label="Spread earned" value={T && money(T.spread_earned, true)} tone="text-pos" />
        <Kpi loading={!d} label="Inventory effect" value={T && money(T.inventory_effect, true)} tone={T && tone(T.inventory_effect)} />
        <Kpi loading={!d} label="Fees − restock" value={T && money(num(T.fees) - num(T.restock_cost), true)} />
        <Kpi loading={!d} label="Max drawdown" value={d && `${d.drawdown_pct}%`} tone="text-warn" />
      </div>
      <div className="mt-5 grid gap-5 xl:grid-cols-[1.3fr_1fr]">
        <Panel title="Breakdown by period"><div className="h-72">{!d ? <Skel className="h-full" /> : <ResponsiveContainer><BarChart data={d.rows.map((r) => ({ label: r.label, 'Spread earned': num(r.spread_earned), 'Inventory effect': num(r.inventory_effect), Fees: num(r.fees), 'Restock cost': -num(r.restock_cost) }))} stackOffset="sign" margin={{ left: -6 }}>
          <CartesianGrid stroke={c.line} strokeOpacity=".4" vertical={false} /><XAxis dataKey="label" stroke={c.muted} fontSize={11} tickLine={false} /><YAxis stroke={c.muted} fontSize={11} tickLine={false} axisLine={false} /><Tooltip content={<ChartTip />} cursor={{ fill: c.line, fillOpacity: .15 }} /><Legend wrapperStyle={{ fontSize: 12 }} /><ReferenceLine y={0} stroke={c.muted} />
          <Bar dataKey="Spread earned" stackId="a" fill={c.pos} /><Bar dataKey="Inventory effect" stackId="a" fill={c.brand2} /><Bar dataKey="Fees" stackId="a" fill={c.accent} /><Bar dataKey="Restock cost" stackId="a" fill={c.neg} radius={[0, 0, 4, 4]} /></BarChart></ResponsiveContainer>}</div></Panel>
        <Panel title="Cumulative net P&L"><div className="h-72">{!d ? <Skel className="h-full" /> : <ResponsiveContainer><LineChart data={d.series.map((s) => ({ t: s.t_ms, net: num(s.net) }))} margin={{ left: -4 }}><CartesianGrid stroke={c.line} strokeOpacity=".4" vertical={false} /><XAxis dataKey="t" tickFormatter={(t) => fmtTime(t, false)} stroke={c.muted} fontSize={11} minTickGap={50} tickLine={false} /><YAxis stroke={c.muted} fontSize={11} tickLine={false} axisLine={false} domain={['auto', 'auto']} /><Tooltip content={<ChartTip fmtLabel={(t: number) => fmtTime(t)} />} /><Line dataKey="net" name="Net" stroke={c.accent} strokeWidth={2} dot={false} isAnimationActive={false} /></LineChart></ResponsiveContainer>}</div></Panel>
      </div>
      <div className="mt-5 grid gap-5 xl:grid-cols-[1.6fr_1fr]">
        <Panel title="Table"><div className="overflow-x-auto"><table className="w-full text-sm"><thead><tr><th className="th">Period</th><th className="th text-right">Spread</th><th className="th text-right">Inventory</th><th className="th text-right">Fees</th><th className="th text-right">Restock</th><th className="th text-right">Net</th></tr></thead>
          <tbody>{d?.rows.map((r) => <tr key={r.label} className="border-t border-line/50 num"><td className="td font-sans font-semibold">{r.label}</td><td className="td text-right">{money(r.spread_earned)}</td><td className={clsx('td text-right', tone(r.inventory_effect))}>{money(r.inventory_effect, true)}</td><td className="td text-right">{money(r.fees)}</td><td className="td text-right text-neg">{money(`-${r.restock_cost}`)}</td><td className={clsx('td text-right font-bold', tone(r.net))}>{money(r.net, true)}</td></tr>)}
            {T && <tr className="border-t-2 border-line bg-surface2/40 num font-bold"><td className="td font-sans">Total</td><td className="td text-right">{money(T.spread_earned)}</td><td className="td text-right">{money(T.inventory_effect, true)}</td><td className="td text-right">{money(T.fees)}</td><td className="td text-right">{money(`-${T.restock_cost}`)}</td><td className="td text-right">{money(T.net, true)}</td></tr>}</tbody></table></div></Panel>
        <Panel title="Reconciliation">{!T ? <Skel className="h-32" /> : <dl className="space-y-3 text-sm num">
          <div className="flex justify-between"><dt className="text-muted font-sans">Attribution net</dt><dd>{money(T.net, true)}</dd></div>
          <div className="flex justify-between"><dt className="text-muted font-sans">Ledger net</dt><dd>{money(T.ledger_net ?? T.net, true)}</dd></div>
          <div className="h-px bg-line" /><div className="flex items-center justify-between"><dt className="font-sans font-semibold">Unexplained</dt><dd className={clsx('flex items-center gap-1.5 text-lg font-bold', unexpl === 0 ? 'text-pos' : 'text-neg')}>{unexpl === 0 && <CheckCircle2 size={18} />}{unexpl === 0 ? '0.00' : money(unexpl)}</dd></div>
          <p className="font-sans text-xs text-muted">Unexplained = ledger net − attribution net. It must always be 0.00.</p></dl>}</Panel>
      </div>
    </div>
  )
}

export function Capital() {
  const q = useAdminQ<AdminCapital>('cap', '/admin/capital', 5000); const d = q.data; const act = useAdminPost(); const [open, setOpen] = useState(false); const [amt, setAmt] = useState(''); const [type, setType] = useState<'deposit' | 'withdraw'>('deposit')
  const a = num(amt); const valid = a > 0 && a <= 10_000_000
  return (
    <div>
      <AdminHead title="Capital & budget" sub="Deposits are never profit. Every change is audited." right={<button className="btn-primary h-10" onClick={() => setOpen(true)}><Wallet size={15} />Add capital</button>} />
      {q.error && <QErr q={q} />}
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4"><Kpi loading={!d} big label="Cash" value={d && money(d.cash)} /><Kpi loading={!d} label="Reserved" value={d && money(d.reserved)} /><Kpi loading={!d} label="Stock value" value={d && money(d.stock_value)} /><Kpi loading={!d} label="Equity" value={d && money(d.equity)} sub={d && `low-cash alert below ${money(d.low_cash_alert_level)}`} /></div>
      <Panel title="Capital events" className="mt-5">{!d ? <Skel className="h-32" /> : !d.events.length ? <Empty title="No capital events" /> : <table className="w-full text-sm"><thead><tr><th className="th">Time</th><th className="th">Type</th><th className="th text-right">Amount</th><th className="th">Admin</th><th className="th">Reason</th></tr></thead><tbody>{d.events.map((e) => <tr key={e.id} className="border-t border-line/50"><td className="td num text-muted">{fmtDT(e.t_ms)}</td><td className="td"><Chip tone={e.type === 'deposit' ? 'pos' : 'warn'}>{e.type}</Chip></td><td className="td num text-right font-semibold">{money(e.amount)}</td><td className="td text-xs">{e.admin}</td><td className="td text-xs text-muted">{e.reason}</td></tr>)}</tbody></table>}</Panel>
      <ConfirmDialog open={open} onClose={() => setOpen(false)} tier={2} title="Add capital" word={valid ? String(a) : '—'} confirmLabel={type === 'deposit' ? 'Post deposit' : 'Post withdrawal'} busy={act.isPending}
        body={<div className="space-y-3"><div className="flex gap-2">{(['deposit', 'withdraw'] as const).map((t) => <button key={t} onClick={() => setType(t)} className={clsx('h-9 flex-1 rounded-lg border text-sm font-semibold', type === t ? 'border-accent bg-accent/10 text-accent' : 'border-line text-muted')}>{t}</button>)}</div><div><label htmlFor="ca" className="label mb-1.5 block">Amount (VUSD, max 10,000,000)</label><input id="ca" className="input num" inputMode="decimal" value={amt} onChange={(e) => setAmt(e.target.value.replace(/[^\d.]/g, ''))} /></div><p className="rounded-lg bg-warn/10 p-2.5 text-xs text-warn">This is a deposit, not profit. It is excluded from P&L.</p></div>}
        onConfirm={({ reason }) => { if (valid) { act.mutate({ path: '/admin/capital', body: { amount: amt, type, reason }, ok: 'Capital event posted' }); setOpen(false); setAmt('') } }} />
    </div>
  )
}
