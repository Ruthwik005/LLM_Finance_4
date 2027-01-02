import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Play, Pause, RotateCcw, Cpu, Check, Lock, Unlock, UserX, UserCheck, KeyRound } from 'lucide-react'
import clsx from 'clsx'
import { AdminHead, Kpi, Panel, useAdminQ, ConfirmDialog, useAdminPost, QErr } from './common'
import { SevChip } from './Overview'
import { get, post } from '../../lib/api'
import { fmt, money, tone, fmtDT, fmtTime, num, ago } from '../../lib/format'
import { Chip, Segmented, Skel, Switch, Empty, Modal } from '../../components/ui'
import { toast, useAuth } from '../../lib/store'
import type { NewsCfg, AdminLive, AdminRisk, Limits, ModelRow, AdminUser, AuditRow, Alert, NewsItem, Clock, Level } from '../../lib/types'

const SYMS = ['BTC', 'ETH', 'SOL']
function Levels({ bids, asks, raw, dp = 2 }: { bids: Level[]; asks: Level[]; raw?: { bids: Level[]; asks: Level[] }; dp?: number }) {
  const cell = (l: Level, r?: Level) => { const trim = r && num(r.size) !== num(l.size); return <td className={clsx('td num text-right', trim && 'bg-warn/15 text-warn font-semibold')}>{fmt(l.size, 2)}</td> }
  return <table className="w-full text-sm"><thead><tr><th className="th">Side</th><th className="th text-right">Price</th><th className="th text-right">Size</th></tr></thead><tbody>
    {[...asks].reverse().map((l, i) => <tr key={'a' + i} className="border-t border-line/40"><td className="td text-buy text-xs font-semibold">ASK L{2 - i}</td><td className="td num text-right text-buy">{fmt(l.price, dp)}</td>{cell(l, raw?.asks[1 - i])}</tr>)}
    {bids.map((l, i) => <tr key={'b' + i} className="border-t border-line/40"><td className="td text-sell text-xs font-semibold">BID L{i + 1}</td><td className="td num text-right text-sell">{fmt(l.price, dp)}</td>{cell(l, raw?.bids[i])}</tr>)}</tbody></table>
}
function RawParams({ raw }: { raw: Record<string, any> }) {
  const rows: [string, string, string][] = [['center_bp', 'Centre offset from mid', 'bp'], ['half_spread_bp', 'Half spread', 'bp'], ['bid_split', 'Bid size split', ''], ['ask_split', 'Ask size split', '']]
  if (!raw || !Object.keys(raw).length) return <p className="text-sm text-muted">No decision recorded yet for this instrument.</p>
  return <dl className="num space-y-2.5 text-sm">{rows.map(([k, l, u]) => raw[k] !== undefined && <div key={k} className="flex justify-between border-b border-line/40 pb-2 last:border-0"><dt className="font-sans text-muted">{l}</dt><dd className="font-semibold">{fmt(raw[k], 3)} {u}</dd></div>)}<p className="pt-1 font-sans text-xs text-muted">Raw numbers before the rule layer clamps them. The final quote is on the right.</p></dl>
}
export function LiveQuotes() {
  const [sym, setSym] = useState('BTC'); const q = useQuery({ queryKey: ['admin', 'live', sym], queryFn: () => get<AdminLive>(`/admin/quotes/live?symbol=${sym}`), refetchInterval: 1500 }); const d = q.data; const act = useAdminPost(); const [sw, setSw] = useState(false)
  return (
    <div>
      <AdminHead title="Live quotes & model signals" sub="Raw model output beside the final posted quote. Amber marks anything the rule layer changed." right={<Segmented label="Instrument" value={sym} onChange={setSym} options={SYMS.map((v) => ({ v, label: v }))} />} />
      {q.error && <QErr q={q} />}
      <div className="grid gap-5 xl:grid-cols-2">
        <Panel title="Raw (model / rule output)">{!d ? <Skel className="h-48" /> : <RawParams raw={d.raw_quote as any} />}</Panel>
        <Panel title="Final (posted to traders)" right={d && <Chip tone="brand">v{d.quote.version} · {d.quote.mode}</Chip>}>{!d ? <Skel className="h-48" /> : <Levels bids={d.quote.bids} asks={d.quote.asks} />}</Panel>
      </div>
      <div className="mt-5 grid gap-5 xl:grid-cols-3">
        <Panel title="Rule adjustments">{!d ? <Skel className="h-20" /> : d.adjustments.length ? <ul className="space-y-2 text-sm">{d.adjustments.map((a) => <li key={a} className="flex gap-2"><span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-warn" /><span><Chip tone="warn" className="mr-1.5">RULE</Chip>{a}</span></li>)}</ul> : <p className="text-sm text-muted">No adjustments. The raw quote was posted as is.</p>}</Panel>
        <Panel title="Reference market">{!d ? <Skel className="h-20" /> : <dl className="num space-y-2 text-sm"><div className="flex justify-between"><dt className="font-sans text-muted">Best bid</dt><dd>{fmt(d.reference?.best_bid, 2)}</dd></div><div className="flex justify-between"><dt className="font-sans text-muted">Best ask</dt><dd>{fmt(d.reference?.best_ask, 2)}</dd></div><div className="flex justify-between"><dt className="font-sans text-muted">Mid</dt><dd className="font-bold">{fmt(d.reference?.mid, 2)}</dd></div></dl>}</Panel>
        <Panel title="Model status" right={<button className="btn-ghost h-8 !px-3 text-xs" onClick={() => setSw(true)}>Switch quoter</button>}>{!d ? <Skel className="h-20" /> : <dl className="space-y-2 text-sm"><div className="flex justify-between"><dt className="text-muted">Mode</dt><dd><Chip tone={d.model.mode === 'model' ? 'brand' : 'warn'}>{d.model.mode ?? '—'}</Chip></dd></div><div className="flex justify-between"><dt className="text-muted">Version</dt><dd className="num">{d.model.version}</dd></div><div className="flex justify-between"><dt className="text-muted">Latency</dt><dd className="num">{d.model.latency_ms ?? '—'} ms</dd></div><div className="flex justify-between"><dt className="text-muted">Fallback</dt><dd className="num">{d.model.fallback_reason ?? 'none'}</dd></div></dl>}</Panel>
      </div>
      <Panel title="Trend signals (model output, not an explanation)" className="mt-5"><div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">{!d ? <Skel className="h-24 col-span-4" /> : !d.signals || !Object.keys(d.signals).length ? <p className="col-span-4 text-sm text-muted">No model signals right now. The rule quoter does not produce trend signals.</p> : (['10s', '1m', '2m', '5m'] as const).map((h) => { const s = d.signals[h]; if (!s) return null; return (
        <div key={h} className="rounded-xl border border-line/70 bg-surface2/40 p-3.5"><p className="label mb-2">Horizon {h}</p><div className="flex h-3 overflow-hidden rounded-full"><span className="bg-pos" style={{ width: `${num(s.up) * 100}%` }} /><span className="bg-faint/50" style={{ width: `${num(s.flat) * 100}%` }} /><span className="bg-neg" style={{ width: `${num(s.down) * 100}%` }} /></div><div className="num mt-2 flex justify-between text-xs"><span className="text-pos">up {Math.round(num(s.up) * 100)}%</span><span className="text-muted">flat {Math.round(num(s.flat) * 100)}%</span><span className="text-neg">down {Math.round(num(s.down) * 100)}%</span></div></div>) })}</div></Panel>
      <ConfirmDialog open={sw} onClose={() => setSw(false)} tier={2} title="Switch quoter" confirmLabel={d?.model.mode === 'model' ? 'Switch to rule quoter' : 'Switch to model'} body="Applies at the next quote step." busy={act.isPending} onConfirm={({ reason }) => { act.mutate({ path: '/admin/quoter', body: { mode: d?.model.mode === 'model' ? 'rule' : 'model' }, ok: 'Quoter switched' }); setSw(false) }} />
    </div>
  )
}

const LIM_META: Record<string, [string, string]> = {
  max_inventory: ['Max inventory', 'units'], min_inventory: ['Min inventory', 'units'], max_order_qty: ['Max order qty', 'units'], max_user_position: ['Max user position', 'VUSD'], max_order_notional: ['Max order notional', 'VUSD'],
  max_distance_bp: ['Max distance from mid', 'bp'], min_half_spread_bp: ['Min half spread', 'bp'], max_half_spread_bp: ['Max half spread', 'bp'], max_skew_bp: ['Max skew', 'bp'], max_daily_loss: ['Max daily loss', 'VUSD'],
  stale_data_ms: ['Stale data threshold', 'ms'], model_timeout_ms: ['Model timeout', 'ms'], max_tolerance_bp: ['Max user tolerance', 'bp'], max_user_orders_per_min: ['Orders per minute', '/min'], user_fee_bp: ['User fee', 'bp'],
  low_cash_alert_level: ['Low cash alert', 'VUSD'], min_cash: ['Minimum house cash', 'VUSD'],
}
type Field = { id: string; key: string; sym?: string; label: string; unit: string; cur: string }
const fieldsOf = (limits: Limits): Field[] => Object.keys(LIM_META).filter((k) => k in limits).flatMap((k) => {
  const v = limits[k]; const [label, unit] = LIM_META[k]
  return v && typeof v === 'object' ? Object.keys(v).map((sym) => ({ id: `${k}.${sym}`, key: k, sym, label: `${label} · ${sym}`, unit, cur: String(v[sym]) })) : [{ id: k, key: k, label, unit, cur: String(v) }]
})
export function Risk() {
  const q = useAdminQ<AdminRisk>('risk', '/admin/risk', 4000); const d = q.data; const act = useAdminPost(); const [edit, setEdit] = useState<Record<string, string>>({}); const [dlg, setDlg] = useState(false)
  const fields = d ? fieldsOf(d.limits) : []
  const cur = (f: Field) => edit[f.id] ?? f.cur
  const changed = fields.filter((f) => edit[f.id] !== undefined && edit[f.id] !== f.cur)
  const big = changed.some((f) => Math.abs(num(edit[f.id]) - num(f.cur)) / (num(f.cur) || 1) > .5)
  const invalid = changed.some((f) => !isFinite(num(edit[f.id])) || num(edit[f.id]) < 0) || changed.some((f) => f.key === 'max_distance_bp' && !(num(edit[f.id]) > 0))
  const patch = () => { const o: Record<string, any> = {}; changed.forEach((f) => { if (f.sym) (o[f.key] ??= {})[f.sym] = edit[f.id]; else o[f.key] = edit[f.id] }); return o }
  const usage = d?.usage ?? {}
  return (
    <div>
      <AdminHead title="Risk limits" sub="Edits are Tier 2: diff, reason and confirmation. Changes over 50% need a second typed word." />
      {q.error && <QErr q={q} />}
      <div className="grid gap-3 sm:grid-cols-3"><Kpi loading={!d} label="Data age" value={d && `${d.meters.data_age_ms} ms`} /><Kpi loading={!d} label="Inference" value={d && `${d.meters.inference_ms} ms`} /><Kpi loading={!d} label="Step" value={d && `${d.meters.step_ms} ms`} /></div>
      <div className="mt-3 grid gap-3 sm:grid-cols-3"><Kpi loading={!d} label="Daily P&L" value={d && money(usage.daily_pnl, true)} tone={d && tone(usage.daily_pnl)} /><Kpi loading={!d} label="Daily loss limit used" value={d && `${usage.daily_loss_used_pct ?? '0'}%`} /><Kpi loading={!d} label="Orders in last minute" value={d && String(usage.orders_last_min ?? 0)} /></div>
      <Panel title="Limits editor" className="mt-5" right={<button className="btn-primary h-9" disabled={!changed.length || invalid} onClick={() => setDlg(true)}>Review {changed.length || ''} change{changed.length === 1 ? '' : 's'}</button>}>
        {!d ? <Skel className="h-48" /> : <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">{fields.map((f) => { const u = f.sym ? usage.inventory_utilisation_pct?.[f.sym] : undefined; const dirty = edit[f.id] !== undefined && edit[f.id] !== f.cur; return (
          <div key={f.id}><label htmlFor={f.id} className="label mb-1.5 block">{f.label}</label><div className="relative"><input id={f.id} inputMode="decimal" className={clsx('input num pr-14', dirty && '!border-accent')} value={cur(f)} onChange={(e) => setEdit({ ...edit, [f.id]: e.target.value.replace(/[^\d.]/g, '') })} /><span className="absolute right-3 top-2.5 text-[11px] text-muted">{f.unit}</span></div>{f.key === 'max_inventory' && u !== undefined && <div className="mt-1.5 h-1 overflow-hidden rounded-full bg-surface2"><span className={clsx('block h-full', num(u) > 80 ? 'bg-neg' : 'bg-pos')} style={{ width: `${Math.min(100, num(u))}%` }} /></div>}<p className="mt-1 text-[11px] text-faint">{f.key === 'max_inventory' && u !== undefined ? `usage ${u}% · ` : ''}currently {f.cur}</p></div>) })}</div>}
        {invalid && changed.length > 0 && <p className="mt-3 text-sm text-neg" role="alert">Limits must be non-negative numbers, and max distance must be above 0.</p>}
      </Panel>
      <Panel title="Active breaches" className="mt-5">{!d ? <Skel className="h-16" /> : !d.breaches.length ? <p className="text-sm text-pos">No breaches.</p> : <ul className="space-y-2">{d.breaches.map((b, i) => <li key={i} className="flex gap-3 text-sm">{typeof b === 'string' ? <><Chip tone="warn">breach</Chip><span>{b}</span></> : <><span className="num text-muted">{fmtTime(b.t_ms)}</span><Chip tone="warn">{b.limit}</Chip><span>{b.detail ?? b.value}</span></>}</li>)}</ul>}</Panel>
      <ConfirmDialog open={dlg} onClose={() => setDlg(false)} tier={2} title="Confirm limit changes" word={big ? 'LARGE CHANGE' : undefined} confirmLabel="Save limits" busy={act.isPending}
        body={<div><p className="mb-2">These values will be applied immediately and audited.</p><table className="w-full text-sm num"><tbody>{changed.map((f) => <tr key={f.id} className="border-t border-line/50"><td className="py-1.5 font-sans text-muted">{f.label}</td><td className="text-right text-neg line-through">{f.cur}</td><td className="w-6 text-center">→</td><td className="text-right font-bold text-pos">{edit[f.id]}</td></tr>)}</tbody></table></div>}
        onConfirm={({ reason }) => { act.mutate({ path: '/admin/limits', method: 'PUT', body: { limits: patch(), reason }, ok: 'Limits saved' }); setDlg(false); setEdit({}) }} />
    </div>
  )
}
export function Alerts() {
  const q = useAdminQ<Alert[]>('alerts', '/admin/alerts', 4000); const act = useAdminPost()
  return (
    <div><AdminHead title="Alerts" sub="Tier 1: acknowledge with one click." />
      {q.error && <QErr q={q} />}
      <div className="card overflow-hidden">{!q.data ? <Skel className="m-4 h-28" /> : !q.data.length ? <Empty title="All clear" body="No alerts have been raised." /> : <ul className="divide-y divide-line/50">{q.data.map((a) => <li key={a.id} className={clsx('flex items-center gap-4 p-4', a.acked && 'opacity-50')}><SevChip s={a.severity} /><div className="min-w-0 flex-1"><p className="font-semibold">{a.title ?? a.kind}</p><p className="text-sm text-muted">{a.detail ?? a.message} · {ago(a.t_ms)}</p></div>{a.acked ? <span className="text-xs text-muted">acknowledged</span> : <button className="btn-ghost h-9" onClick={() => act.mutate({ path: `/admin/alerts/${a.id}/ack`, ok: 'Alert acknowledged' })}><Check size={14} />Acknowledge</button>}</li>)}</ul>}</div></div>
  )
}

const SCOPE_LABEL: Record<string, string> = { market_wide: 'Market-wide sentiment (stock headlines)', matched: 'Asset-matched', none: 'No news' }
function ScopeBadge({ n }: { n?: NewsCfg }) {
  const sc = n?.enabled ? n.scope : 'none'
  return <Chip tone={sc === 'none' ? 'muted' : sc === 'matched' ? 'pos' : 'warn'} title={sc === 'market_wide' ? 'General stock-market headline sentiment; not specific to any one asset' : undefined}>{SCOPE_LABEL[sc]}</Chip>
}
export function Models() {
  const q = useAdminQ<ModelRow[]>('models', '/admin/models', 8000); const act = useAdminPost(); const [m, setM] = useState<ModelRow | null>(null)
  return (
    <div><AdminHead title="Model centre" sub="Models found in artifacts/models. Activating one applies at the next quote step (Tier 2)." />
      {q.error && <QErr q={q} />}
      <div className="grid gap-4 lg:grid-cols-3">{!q.data ? [0, 1, 2].map((k) => <Skel key={k} className="h-52" />) : q.data.map((r) => (
        <div key={r.id} className={clsx('card p-5', r.active && 'border-accent/60 shadow-[0_0_0_1px_rgb(var(--accent)/.3),0_12px_40px_-16px_rgb(var(--accent)/.5)]')}>
          <div className="mb-3 flex items-start justify-between"><div><p className="flex items-center gap-2 font-bold"><Cpu size={16} className="text-accent" />{r.name}</p><p className="num mt-0.5 text-xs text-muted">{r.id} · {r.kind} · {r.created}</p></div>{r.active && <Chip tone="warn">ACTIVE</Chip>}</div>
          <dl className="grid grid-cols-3 gap-2">{Object.entries(r.metrics).filter(([, v]) => ['number', 'boolean', 'string'].includes(typeof v)).slice(0, 3).map(([k, v]) => <div key={k} className="min-w-0 rounded-lg bg-surface2/60 p-2"><dt className="label truncate !text-[9px]" title={k}>{k.replace(/_/g, ' ')}</dt><dd className="num mt-0.5 truncate text-sm font-semibold">{typeof v === 'number' ? fmt(v, 3) : typeof v === 'boolean' ? (v ? 'yes' : 'no') : v}</dd></div>)}{!Object.values(r.metrics).some((v) => typeof v !== 'object') && <p className="col-span-3 text-xs text-muted">{r.kind === 'rule' ? 'Deterministic rule quoter, no training metrics.' : 'See model card for metrics.'}</p>}</dl>
          <p className="mt-3 flex items-center gap-2 text-xs"><span className="text-muted">News input</span><ScopeBadge n={r.news} /></p>
          <p className="mt-2 truncate num text-[11px] text-faint" title={r.path}>{r.path}</p>
          <button className="btn-ghost mt-3 h-9 w-full" disabled={r.active} onClick={() => setM(r)}>{r.active ? 'Active' : 'Activate'}</button></div>))}</div>
      <ConfirmDialog open={!!m} onClose={() => setM(null)} tier={2} title={`Activate ${m?.name}`} confirmLabel="Activate" body="The previous model stays on disk and can be restored the same way." busy={act.isPending} onConfirm={() => { act.mutate({ path: `/admin/models/${m!.id}/activate`, ok: 'Model activated' }); setM(null) }} />
    </div>
  )
}
export function NewsMonitor() {
  const act = useAdminPost(); const n = useQuery({ queryKey: ['admin', 'news'], queryFn: () => get<NewsItem[]>('/news/BTC?limit=12'), refetchInterval: 15000 })
  const ov = useQuery({ queryKey: ['admin', 'overview', 'news'], queryFn: () => get<{ status: { news?: { enabled: boolean; scope: string; on: boolean } } }>('/admin/overview'), refetchInterval: 5000 })
  const st = ov.data?.status.news; const enabled = !!st?.enabled; const on = !!st?.on; const sc = enabled ? st!.scope : 'none'
  return (
    <div><AdminHead title="News monitor" sub="Headlines shown here are illustrative and are general market news, not matched to instruments." right={<div className="flex items-center gap-3 text-sm"><ScopeBadge n={st && { enabled: st.enabled, scope: st.scope as NewsCfg['scope'] }} /><span className="text-muted">News input</span><Switch label="Toggle news input" checked={on} disabled={!enabled} onChange={(v) => act.mutate({ path: '/admin/news/toggle', body: { on: v }, ok: `News ${v ? 'on' : 'off'}` })} /></div>} />
      {ov.data && !enabled && <p className="mb-3 text-sm text-muted" role="status">Switch disabled: the active model has no news input (its model card has news off), so toggling would change nothing. Activate a news-enabled model in Model centre.</p>}
      <div className="mb-4 rounded-xl border border-warn/40 bg-warn/10 p-3 text-sm text-warn">{sc === 'market_wide' ? 'Market-wide sentiment: the model receives a sentiment score from general stock-market headlines. It is not specific to any asset, and no quote is claimed to be a reaction to a single headline.' : sc === 'matched' ? 'Asset-matched: headlines are matched to the instrument they relate to. No quote is claimed to be a reaction to a single headline.' : 'No news: the active quoter does not use news. The headlines below are for display only.'}</div>
      <div className="card overflow-hidden">{!n.data ? <Skel className="m-4 h-32" /> : <table className="w-full text-sm"><thead><tr><th className="th">Replay time</th><th className="th">Headline</th><th className="th">Source</th><th className="th">Label</th><th className="th text-right">Score</th></tr></thead><tbody>{n.data.map((x) => <tr key={x.id} className="border-t border-line/50"><td className="td num text-muted">{fmtTime(x.published_ms)}</td><td className="td max-w-[480px] truncate">{x.headline}</td><td className="td text-xs text-muted">{x.source} <Chip tone="muted" title="General market news, not specific to an instrument">illustrative</Chip></td><td className="td"><Chip tone={x.sentiment.label === 'positive' ? 'pos' : x.sentiment.label === 'negative' ? 'neg' : 'muted'}>{x.sentiment.label}</Chip></td><td className="td num text-right">{x.sentiment.score}</td></tr>)}</tbody></table>}</div></div>
  )
}

interface Decision {
  id: number; symbol: string; ts_ms: number; version: string; latency_ms: number; fallback: boolean
  model: {name: string; mode: string; volatility_bp: number; inventory_norm: number; spread_bp: number; fallback_reason?: string}
  action: Record<string, number>; adjustments: string[]; bids: string[][]; asks: string[][]
  signals?: Record<string, {up: number; down: number; flat: number}>
}
function History() {
  const q = useAdminQ<Decision[]>('predictions', '/admin/predictions', 3000)
  const levels = (side: string[][]) => side.map(([p,s]) => fmt(s,3) + ' @ ' + fmt(p,2)).join(', ') || 'Withdrawn'
  return <Panel title="Recent quote decisions" className="mt-5">
    {q.error ? <QErr q={q}/> : !q.data?.length ? <p className="text-sm text-muted">Waiting for decisions in this session.</p> :
      q.data.map(r => <details key={r.id} className="border-b border-line/50 py-3 text-sm">
        <summary className="cursor-pointer num">{fmtDT(r.ts_ms)} UTC · {r.symbol} · {r.version} · {r.model.mode} · {fmt(r.latency_ms)} ms</summary>
        <div className="mt-3 space-y-2 text-muted">
          <p>{r.model.name} · Spread {fmt(r.model.spread_bp)} bp · Volatility {fmt(r.model.volatility_bp)} bp · Inventory {fmt(100*r.model.inventory_norm)}% of limit</p>
          {r.fallback && <p className="text-warn">Fallback · {r.model.fallback_reason}</p>}
          {Object.entries(r.signals ?? {}).map(([h,v]) => <p key={h}>{h} · Up {fmt(v.up*100)}% · Flat {fmt(v.flat*100)}% · Down {fmt(v.down*100)}%</p>)}
          <RawParams raw={r.action}/><p>{r.adjustments.join(' · ')}</p>
          <p className="num">Bids {levels(r.bids)} · Asks {levels(r.asks)}</p>
        </div>
      </details>)}
  </Panel>
}

export function Replay() {
  const [source,setSource] = useState('')
  const q = useQuery({ queryKey: ['admin', 'clock'], queryFn: () => get<Clock>('/replay/clock'), refetchInterval: 1500 }); const act = useAdminPost(); const d = q.data; const [rs, setRs] = useState(false)
  const run = (action: string, speed?: number) => act.mutate({ path: '/admin/replay', body: { action, speed }, ok: `Replay: ${action}` })
  return (
    <div><AdminHead title="Market data" sub="All orders and balances are simulated." />
      {q.error && <QErr q={q}/>}
      <Panel title="Data source" className="mb-5">
        <div className="flex flex-wrap gap-2">{['live','replay','demo'].map(mode =>
          <button key={mode} aria-pressed={d?.feed?.mode === mode} className={d?.feed?.mode === mode ? 'btn-primary h-10' : 'btn h-10'}
            disabled={!d?.feed || d.feed.mode === mode || act.isPending} onClick={() => setSource(mode)}>
            {mode === 'live' ? 'Live BTC · ETH · SOL' : mode === 'replay' ? 'Historical replay' : 'Synthetic demo'}</button>)}</div>
        {d?.feed && <p role="status" className="mt-3 text-sm text-muted">{d.data_source} · {d.feed.status} · {d.feed.synchronised ? 'Synchronized' : 'Waiting for snapshot'} · {d.feed.healthy && d.feed.age_ms != null ? d.feed.age_ms + ' ms · ' : ''}{d.feed.gaps} gaps · {d.feed.reconnects} reconnects</p>}
      </Panel>
      <ConfirmDialog open={!!source} onClose={() => setSource('')} tier={3} danger title="Change market data" word="SWITCH" confirmLabel="Switch source"
        body={'Switch to ' + source + '? This cancels open orders and rebases holdings for all users. Restarting the service restores its configured source.'}
        onConfirm={({reason}) => { act.mutate({path: '/admin/source?mode=' + source, body: {reason}, ok: 'Source changed'}); setSource('') }}/>
      <div className="grid gap-3 sm:grid-cols-3"><Kpi loading={!d} label="Status" value={d?.status.toUpperCase()} tone={d?.status === 'running' ? 'text-pos' : 'text-warn'} /><Kpi loading={!d} label="Speed" value={d && `${d.speed}x`} /><Kpi loading={!d} label="Session" value={d?.session_label} sub={d?.market_ts_ms ? fmtDT(d.market_ts_ms) + " UTC" : "Waiting"} /></div>
      {d?.feed?.mode !== "live" && <Panel title="Controls" className="mt-5"><div className="flex flex-wrap items-center gap-3"><button className="btn-primary h-11" onClick={() => run(d?.status === 'running' ? 'pause' : 'play')}>{d?.status === 'running' ? <><Pause size={16} />Pause</> : <><Play size={16} />Play</>}</button>
        <div><p className="label mb-1.5">Speed</p><Segmented label="Replay speed" value={String(d?.speed ?? 1) as any} onChange={(v) => run('speed', Number(v))} options={['1', '2', '5', '10', '20'].map((v) => ({ v: v as any, label: v + 'x' }))} /></div>
        <button className="btn-danger ml-auto h-11" onClick={() => setRs(true)}><RotateCcw size={16} />Restart replay</button></div>
        <p className="mt-3 text-xs text-muted">Speeds above 5x are for admins and the rule quoter only. Restart starts a new run and keeps previous runs in the ledger.</p></Panel>}
      <History />
      <ConfirmDialog open={rs} onClose={() => setRs(false)} tier={3} danger title="Restart replay" word="RESTART" confirmLabel="Restart" body="Trader charts will refetch from the start of the session." onConfirm={() => { run('restart'); setRs(false) }} />
    </div>
  )
}

export function UsersPage() {
  const q = useAdminQ<AdminUser[]>('users', '/admin/users', 8000); const act = useAdminPost(); const [t, setT] = useState<{ u: AdminUser; a: 'disable' | 'enable' | 'unlock' | 'reset' } | null>(null)
  return (
    <div><AdminHead title="Users" sub="Disable, unlock and reset are audited actions." />
      {q.error && <QErr q={q} />}
      <div className="card overflow-x-auto">{!q.data ? <Skel className="m-4 h-32" /> : <table className="w-full text-sm"><thead><tr><th className="th">User</th><th className="th">Role</th><th className="th">Status</th><th className="th text-right">Cash (VUSD)</th><th className="th">Last seen</th><th className="th" /></tr></thead>
        <tbody>{q.data.map((u) => <tr key={u.id} className="border-t border-line/50"><td className="td"><p className="font-semibold">{u.display_name}</p><p className="text-xs text-muted">{u.email} · <span className="num">{u.id}</span></p></td><td className="td"><Chip tone={u.role === 'admin' ? 'warn' : 'muted'}>{u.role}</Chip></td>
          <td className="td">{u.status === 'disabled' || u.disabled ? <Chip tone="neg">disabled</Chip> : u.status === 'locked' || u.locked ? <Chip tone="warn">locked</Chip> : <Chip tone="pos">active</Chip>}</td><td className="td num text-right">{u.cash ? money(u.cash) : '—'}</td><td className="td text-xs text-muted">{u.last_seen_ms ? ago(u.last_seen_ms) : '—'}</td>
          <td className="td text-right"><div className="flex justify-end gap-1.5">{(u.locked || u.status === 'locked') && <button className="btn-ghost h-8 !px-2.5 text-xs" onClick={() => setT({ u, a: 'unlock' })}><Unlock size={13} />Unlock</button>}<button className="btn-ghost h-8 !px-2.5 text-xs" onClick={() => setT({ u, a: 'reset' })}><KeyRound size={13} />Reset</button>{(u.disabled || u.status === 'disabled') ? <button className="btn-ghost h-8 !px-2.5 text-xs" onClick={() => setT({ u, a: 'enable' })}><UserCheck size={13} />Enable</button> : u.role !== 'admin' && <button className="btn-danger h-8 !px-2.5 text-xs" onClick={() => setT({ u, a: 'disable' })}><UserX size={13} />Disable</button>}</div></td></tr>)}</tbody></table>}</div>
      <ConfirmDialog open={!!t} onClose={() => setT(null)} tier={t?.a === 'disable' || t?.a === 'reset' ? 3 : 2} danger={t?.a === 'disable'} title={`${t?.a} ${t?.u.email}`} word={t?.a === 'disable' || t?.a === 'reset' ? String(t.u.id) : undefined} confirmLabel={t?.a ?? ''} busy={act.isPending} body={t?.a === 'reset' ? 'Resets this user’s virtual funds and holdings.' : undefined} onConfirm={() => { act.mutate({ path: `/admin/users/${t!.u.id}/${t!.a}`, ok: `User ${t!.a}d` }); setT(null) }} />
    </div>
  )
}
export function Audit() {
  const q = useQuery({ queryKey: ['admin', 'audit'], queryFn: () => get<{ items: AuditRow[] }>('/admin/audit?limit=50'), refetchInterval: 6000 }); const [open, setOpen] = useState<string | number | null>(null)
  return (
    <div><AdminHead title="Audit log" sub="Append-only record of every admin action." />
      <div className="card overflow-hidden">{!q.data ? <Skel className="m-4 h-32" /> : !q.data.items.length ? <Empty title="No audit entries yet" /> : <ul className="divide-y divide-line/50">{q.data.items.map((a) => (
        <li key={a.id}><button className="flex w-full flex-wrap items-center gap-x-4 gap-y-1 px-4 py-3 text-left hover:bg-surface2/40" onClick={() => setOpen(open === a.id ? null : a.id)}><span className="num text-xs text-muted">{fmtDT(a.t_ms)}</span><Chip tone="warn">{a.action}</Chip><span className="min-w-0 flex-1 text-sm">{[a.entity ?? a.detail, a.reason].filter(Boolean).join(' · ')}</span><span className="text-xs text-muted">{a.actor ?? a.admin}{a.ip ? ` · ${a.ip}` : ''}</span></button>
          {open === a.id && <div className="grid gap-3 px-4 pb-4 sm:grid-cols-2">{(['before', 'after'] as const).map((k) => <div key={k}><p className="label mb-1">{k}</p><pre className="num overflow-auto rounded-xl border border-line bg-surface2/60 p-3 text-xs">{JSON.stringify(a[k] ?? null, null, 2)}</pre></div>)}</div>}</li>))}</ul>}</div></div>
  )
}
