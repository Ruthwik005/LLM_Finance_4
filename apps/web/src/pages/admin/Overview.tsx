import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { Area, AreaChart, CartesianGrid, Line, LineChart, ReferenceArea, ResponsiveContainer, Tooltip, XAxis, YAxis, ReferenceLine } from 'recharts'
import { OctagonAlert, ShieldCheck, Radio, CheckCircle2, AlertTriangle, Info } from 'lucide-react'
import clsx from 'clsx'
import { AdminHead, Kpi, Panel, Gauge, useAdminQ, useColors, ChartTip, ConfirmDialog, useAdminPost, QErr } from './common'
import { get } from '../../lib/api'
import { useQuery } from '@tanstack/react-query'
import { fmt, money, tone, fmtTime, num, ago } from '../../lib/format'
import { Chip, Skel } from '../../components/ui'
import type { AdminOverview, AdminInventory, Alert, LogRow } from '../../lib/types'

export const SevChip = ({ s }: { s: Alert['severity'] }) => <Chip tone={s === 'critical' ? 'neg' : s === 'warn' || s === 'warning' ? 'warn' : 'brand'}>{s === 'critical' ? <OctagonAlert size={11} /> : s === 'warn' || s === 'warning' ? <AlertTriangle size={11} /> : <Info size={11} />}{s}</Chip>

export default function Overview() {
  const q = useAdminQ<AdminOverview>('overview', '/admin/overview', 2000); const d = q.data; const c = useColors(); const nav = useNavigate()
  const [kill, setKill] = useState(false); const act = useAdminPost(() => setKill(false))
  const fills = useQuery({ queryKey: ['admin', 'feed'], queryFn: () => get<{ items: LogRow[] }>('/admin/logs?limit=12'), refetchInterval: 3000 }); const feed = fills.data?.items ?? []
  const invq = useAdminQ<AdminInventory>('inventory-ov', '/admin/inventory', 5000)
  const series = d ? d.series.t.map((t, i) => ({ t, net: num(d.series.net_profit[i]) })) : []
  const invSeries = (invq.data?.series ?? []).map((p: any) => ({ t: p.t_ms, inv: num(p.by_symbol?.BTC) })).filter((p) => isFinite(p.inv))
  const btc = d?.inventory.find((i) => i.symbol === 'BTC')
  const halted = d?.status.kill_switch
  return (
    <div>
      <AdminHead title="Overview" sub="Live state of the AI dealer. P&L follows the identity below and must reconcile to the ledger." />
      {q.error && <QErr q={q} />}
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-6">
        <Kpi loading={!d} big label="Net profit (VUSD)" value={d && money(d.net_profit, true)} tone={d && tone(d.net_profit)} sub="spread + inventory + fees − restock" />
        <Kpi loading={!d} label="Spread earned" value={d && money(d.spread_earned, true)} tone="text-pos" />
        <Kpi loading={!d} label="Inventory effect" value={d && money(d.inventory_effect, true)} tone={d && tone(d.inventory_effect)} />
        <Kpi loading={!d} label="Fees" value={d && money(d.fees, true)} tone="text-pos" />
        <Kpi loading={!d} label="Restock cost" value={d && money(`-${d.restock_cost}`)} tone="text-neg" />
        <Kpi loading={!d} label="Unexplained" value={d && (num(d.unexplained) === 0 ? '0.00' : money(d.unexplained))} tone={d && num(d.unexplained) === 0 ? 'text-pos' : 'text-neg'} sub={d && (num(d.unexplained) === 0 ? <span className="inline-flex items-center gap-1"><CheckCircle2 size={12} />reconciled to ledger</span> : 'does not reconcile!')} />
      </div>
      <div className="mt-3 grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <Kpi loading={!d} label="Equity" value={d && money(d.equity)} sub={`cash ${d ? money(d.cash) : ''}`} />
        <Kpi loading={!d} label="Fills today" value={d?.fills_today} sub={`volume ${d ? money(d.volume_today) : ''}`} />
        <Kpi loading={!d} label="Quoter" value={d?.status.quoter_mode.toUpperCase()} sub={`${d?.status.model_version} · fallbacks ${d?.status.fallback_count}`} tone={d && d.status.fallback_count > 0 ? 'text-warn' : undefined} />
        <Kpi loading={!d} label="Data age" value={d && `${d.status.data_age_ms} ms`} sub={`${d?.status.feed?.status ?? ''} · ${d?.status.replay_status} · ${d?.status.data_source ?? ''}`} tone={d && d.status.data_age_ms > 1500 ? 'text-warn' : undefined} />
      </div>

      <div className="mt-5 grid gap-5 xl:grid-cols-[1.4fr_1fr]">
        <Panel title="Net profit, live" right={<span className="chip border-pos/40 bg-pos/10 text-pos"><Radio size={11} className="animate-pulseDot" />streaming</span>}>
          <div className="h-64">{!d ? <Skel className="h-full" /> : <ResponsiveContainer><AreaChart data={series} margin={{ left: -10, right: 6, top: 6 }}>
            <defs><linearGradient id="np" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor={c.accent} stopOpacity=".4" /><stop offset="1" stopColor={c.accent} stopOpacity="0" /></linearGradient></defs>
            <CartesianGrid stroke={c.line} strokeOpacity=".4" vertical={false} /><XAxis dataKey="t" tickFormatter={(t) => fmtTime(t, false)} stroke={c.muted} fontSize={11} tickLine={false} minTickGap={50} /><YAxis stroke={c.muted} fontSize={11} tickLine={false} axisLine={false} domain={['auto', 'auto']} tickFormatter={(v: number) => fmt(v, 0)} width={46} />
            <Tooltip content={<ChartTip fmtLabel={(t: number) => fmtTime(t)} />} /><Area dataKey="net" name="Net profit" stroke={c.accent} strokeWidth={2} fill="url(#np)" isAnimationActive={false} /></AreaChart></ResponsiveContainer>}</div>
        </Panel>
        <Panel title="BTC inventory vs limits">
          <div className="h-64">{!d || !btc || !invq.data ? <Skel className="h-full" /> : <ResponsiveContainer><LineChart data={invSeries} margin={{ left: -10, right: 6, top: 6 }}>
            <CartesianGrid stroke={c.line} strokeOpacity=".4" vertical={false} /><XAxis dataKey="t" tickFormatter={(t) => fmtTime(t, false)} stroke={c.muted} fontSize={11} tickLine={false} minTickGap={50} />
            <YAxis stroke={c.muted} fontSize={11} tickLine={false} axisLine={false} domain={[0, Math.max(num(btc.limit_max) * 1.1, 1)]} tickCount={5} tickFormatter={(v: number) => fmt(v, 1)} width={46} />
            <ReferenceArea y1={num(btc.limit_min)} y2={num(btc.limit_max)} fill={c.pos} fillOpacity={.08} /><ReferenceLine y={num(btc.limit_max)} stroke={c.neg} strokeDasharray="4 4" label={{ value: 'max', fill: c.neg, fontSize: 10, position: 'insideTopRight' }} /><ReferenceLine y={num(btc.limit_min)} stroke={c.warn} strokeDasharray="4 4" label={{ value: 'min', fill: c.warn, fontSize: 10, position: 'insideBottomRight' }} />
            <Tooltip content={<ChartTip fmtLabel={(t: number) => fmtTime(t)} />} /><Line dataKey="inv" name="BTC held" stroke={c.brand2} strokeWidth={2} dot={false} isAnimationActive={false} /></LineChart></ResponsiveContainer>}</div>
        </Panel>
      </div>

      <div className="mt-5 grid gap-5 xl:grid-cols-3">
        <Panel title="Inventory vs limit" className="xl:col-span-1"><div className="space-y-6">{d ? d.inventory.map((i) => <Gauge key={i.symbol} label={i.symbol} value={num(i.qty)} min={num(i.limit_min)} max={num(i.limit_max)} />) : <Skel className="h-24" />}</div></Panel>
        <Panel title="Live decisions" right={<button className="text-xs text-accent hover:underline" onClick={() => nav('/admin/logs')}>All logs →</button>} className="xl:col-span-1">
          <ul className="space-y-1.5">{feed.length === 0 && <p className="py-6 text-center text-sm text-muted">Waiting for fills…</p>}
            {feed.map((f) => <li key={f.fill_id}><button onClick={() => nav(`/admin/logs?open=${f.fill_id}`)} className="flex w-full items-center gap-2 rounded-lg border border-line/60 bg-surface2/40 px-2.5 py-1.5 text-left text-xs transition hover:border-accent/50"><span className="num text-muted">{fmtTime(f.t_ms)}</span><Chip tone={f.side === 'BUY' ? 'sell' : 'buy'}>{f.side === 'BUY' ? 'SOLD' : 'BOUGHT'}</Chip><span className="num font-semibold">{f.qty} {f.symbol}</span><span className="num text-muted">@{f.price}</span><span className="num ml-auto text-pos">{fmt(f.spread_earned, 3, { sign: true })}</span></button></li>)}</ul>
        </Panel>
        <div className="space-y-5 xl:col-span-1">
          <Panel title="Alerts" right={<button className="text-xs text-accent hover:underline" onClick={() => nav('/admin/alerts')}>Manage →</button>}>
            {!d ? <Skel className="h-16" /> : !d.alerts.length ? <p className="flex items-center gap-2 text-sm text-pos"><ShieldCheck size={16} />No open alerts</p> : <ul className="space-y-2">{d.alerts.slice(0, 4).map((a) => <li key={a.id} className="flex items-start gap-2 text-sm"><SevChip s={a.severity} /><div><p className="font-medium leading-snug">{a.title ?? a.kind}</p><p className="text-xs text-muted">{a.detail ?? a.message}</p><p className="text-xs text-muted">{ago(a.t_ms)}</p></div></li>)}</ul>}
          </Panel>
          <section className={clsx('card relative overflow-hidden p-5', halted ? 'border-neg/60' : 'border-neg/30')}>
            <div className="absolute inset-0 bg-[repeating-linear-gradient(135deg,transparent_0_12px,rgb(var(--neg)/.05)_12px_24px)]" />
            <div className="relative"><p className="label !text-neg">Emergency</p><h3 className="mt-1 text-lg font-extrabold">{halted ? 'Trading is HALTED' : 'Kill switch'}</h3><p className="mt-1 text-sm text-muted">{halted ? 'All new orders are rejected. Resume from the top bar when safe.' : 'Stops all quoting and rejects new orders immediately. Requires reason, typed word and your password.'}</p>
              {!halted && <button className="btn mt-4 h-12 w-full bg-neg text-base font-extrabold text-white shadow-[0_8px_30px_-6px_rgb(var(--neg)/.7)] hover:brightness-110" onClick={() => setKill(true)}><OctagonAlert size={18} />HALT ALL</button>}</div>
          </section>
        </div>
      </div>
      <ConfirmDialog open={kill} onClose={() => setKill(false)} tier={3} danger title="HALT ALL trading" word="HALT" password busy={act.isPending} confirmLabel="Engage kill switch" body="This stops quoting and rejects every new order (KILL_SWITCH)." onConfirm={({ reason, password }) => act.mutate({ path: '/admin/kill', body: { reason, password }, ok: 'Kill switch engaged.' })} />
    </div>
  )
}
