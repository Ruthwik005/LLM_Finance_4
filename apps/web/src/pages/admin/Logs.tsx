import { useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { useInfiniteQuery, useQuery, useQueryClient } from '@tanstack/react-query'
import { Flag, Link2, Database, Brain, ScanLine, ListChecks, Clock, Radio, ChevronDown, Target, Wallet2 } from 'lucide-react'
import clsx from 'clsx'
import { AdminHead, QErr } from './common'
import { get, post, qs } from '../../lib/api'
import { fmt, tone, fmtTime, fmtDT, num } from '../../lib/format'
import { Chip, Drawer, Empty, Skel, Switch } from './logui'
import { toast } from '../../lib/store'
import type { LogDetail, LogRow, LogSection } from '../../lib/types'

const KIND = {
  FACT: { icon: Database, label: 'FACT', hint: 'Stored number', box: 'border-brand2/30 bg-brand2/[.06]', bar: 'bg-brand2', chip: 'border-brand2/50 text-brand2 bg-brand2/10', dash: '' },
  RULE: { icon: ListChecks, label: 'RULE', hint: 'Deterministic check', box: 'border-warn/35 bg-warn/[.07]', bar: 'bg-warn', chip: 'border-warn/50 text-warn bg-warn/10', dash: '' },
  MODEL: { icon: Brain, label: 'MODEL OUTPUT', hint: 'Model output, not an explanation', box: 'border-brand/45 bg-brand/[.07]', bar: 'bg-brand', chip: 'border-brand/50 text-brand bg-brand/10', dash: 'border-dashed' },
} as const

function Section({ s }: { s: LogSection }) {
  const k = KIND[s.kind]; const Icon = k.icon
  return (
    <section className={clsx('relative overflow-hidden rounded-2xl border p-4 pl-5', k.box, k.dash)}>
      <span className={clsx('absolute inset-y-0 left-0 w-1', k.bar)} />
      <header className="mb-2 flex flex-wrap items-center gap-2"><span className={clsx('chip', k.chip)}><Icon size={11} />{k.label}</span><h4 className="text-sm font-bold">{s.title}</h4>{s.kind === 'MODEL' && <span className="chip border-line text-muted bg-surface2/60">Model output - not an explanation</span>}</header>
      <ul className="space-y-1.5 text-[13.5px] leading-snug">{s.lines.map((l, i) => <li key={i} className={clsx(s.kind === 'FACT' || s.kind === 'MODEL' ? 'num' : '')}>{l}</li>)}</ul>
      {s.taken && <div className="mt-3 flex items-center gap-2 rounded-xl border border-pos/40 bg-pos/10 px-3 py-2 text-xs font-semibold text-pos"><Target size={14} />Taken: {s.taken.side.toUpperCase()} level {s.taken.level} · <span className="num">{s.taken.qty}</span> filled</div>}
    </section>
  )
}
function MarkOut({ k, v, st }: { k: string; v: string | null; st?: string }) {
  const pending = v === null || v === undefined
  return <div className="rounded-xl border border-line bg-surface2/50 p-3 text-center"><p className="label">{k}</p>{pending ? <p className="mt-1 text-xs text-muted" title={st === 'n/a' ? 'Not available: the replay crossed a session boundary, gap or restart' : undefined}><Clock size={12} className="mr-1 inline" />{st === 'n/a' ? 'n/a' : 'pending'}</p> : <p className={clsx('num mt-1 text-lg font-bold', tone(v))}>{fmt(v, 3, { sign: true })}</p>}</div>
}
export function LogDrawer({ id, onClose }: { id: string | null; onClose: () => void }) {
  const q = useQuery({ queryKey: ['admin', 'log', id], queryFn: () => get<LogDetail>(`/admin/logs/${id}`), enabled: !!id }); const d = q.data; const qc = useQueryClient(); const [raw, setRaw] = useState(false); const [flag, setFlag] = useState(false); const [note, setNote] = useState('')
  const sendFlag = async () => { try { await post(`/admin/logs/${id}/flag`, { note: note || 'Flagged for review' }); toast('success', 'Flagged', 'Undo is available from the audit log.'); qc.invalidateQueries({ queryKey: ['admin', 'logs'] }); setFlag(false); setNote('') } catch { toast('error', 'Could not flag') } }
  return (
    <Drawer open={!!id} onClose={onClose} width="max-w-2xl" title={<span className="flex items-center gap-2">Trade <span className="num text-accent">{id}</span></span>}>
      <div className="space-y-4 p-5">
        {q.isLoading && <><Skel className="h-24" /><Skel className="h-32" /><Skel className="h-32" /></>}
        {q.error && <QErr q={q} />}
        {d && <>
          <div className="rounded-2xl border border-accent/40 bg-gradient-to-br from-accent/12 to-transparent p-4"><p className="label !text-accent mb-1">Summary</p><p className="text-[15px] font-semibold leading-snug">{d.headline}</p>
            <div className="mt-3 flex flex-wrap gap-2"><Chip tone="muted">quote v{d.quote_version}</Chip><Chip tone="brand">{d.model_version}</Chip><button className="chip border-line text-muted hover:text-fg" onClick={() => { navigator.clipboard?.writeText(`${location.origin}/admin/logs?open=${d.fill_id}`); toast('info', 'Link copied') }}><Link2 size={11} />Copy link</button><button className="chip border-warn/40 text-warn hover:bg-warn/10" onClick={() => setFlag(true)}><Flag size={11} />Flag</button></div>
            {flag && <div className="mt-3 flex gap-2"><input autoFocus aria-label="Flag note" className="input !h-9" placeholder="Why flag this trade?" value={note} onChange={(e) => setNote(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && sendFlag()} /><button className="btn-primary h-9" onClick={sendFlag}>Flag</button></div>}</div>
          <div className="flex flex-wrap items-center gap-3 text-[11px] text-muted"><span className="font-semibold uppercase tracking-wider">Legend</span>{(['FACT', 'RULE', 'MODEL'] as const).map((k) => <span key={k} className={clsx('chip', KIND[k].chip)}>{KIND[k].label}</span>)}<span>every sentence is stored numbers or a deterministic template; no model reasons are inferred</span></div>
          {d.sections.map((s, i) => <Section key={i} s={s} />)}
          <section><h4 className="label mb-2 flex items-center gap-1.5"><ScanLine size={13} />Mark-outs (what the mid did afterwards)</h4><div className="grid grid-cols-3 gap-2">{Object.entries(d.mark_outs).map(([k, v]) => <MarkOut key={k} k={k} v={v} st={(d as any).mark_out_status?.[k]} />)}</div></section>
          <section><h4 className="label mb-2 flex items-center gap-1.5"><Wallet2 size={13} />Balances</h4><dl className="grid grid-cols-2 gap-2 text-sm">{Object.entries(d.balances).map(([k, v]) => <div key={k} className="flex justify-between rounded-lg bg-surface2/50 px-3 py-2"><dt className="text-muted">{k.replace('_', ' ')}</dt><dd className="num font-semibold">{fmt(v, k.startsWith('inventory') ? 4 : 2)}</dd></div>)}</dl></section>
          <section><button className="flex items-center gap-1 text-xs text-muted hover:text-fg" onClick={() => setRaw(!raw)}><ChevronDown size={14} className={clsx('transition', raw && 'rotate-180')} />Raw JSON (for researchers)</button>{raw && <pre className="num mt-2 max-h-72 overflow-auto rounded-xl border border-line bg-surface2/60 p-3 text-[11px]">{JSON.stringify(d, null, 2)}</pre>}</section>
        </>}
      </div>
    </Drawer>
  )
}

export default function Logs() {
  const [sp, setSp] = useSearchParams(); const open = sp.get('open'); const side = sp.get('side') ?? ''; const flagged = sp.get('flagged') === '1'; const minPnl = sp.get('min_pnl') ?? ''
  const [tail, setTail] = useState(true)
  const set = (k: string, v: string) => { const n = new URLSearchParams(sp); v ? n.set(k, v) : n.delete(k); setSp(n, { replace: true }) }
  const q = useInfiniteQuery({ queryKey: ['admin', 'logs', side, flagged, minPnl], queryFn: ({ pageParam }) => get<{ items: LogRow[]; next_cursor: string | null }>(`/admin/logs${qs({ side, flagged: flagged || undefined, min_pnl: minPnl, limit: 50, cursor: pageParam })}`), initialPageParam: undefined as string | undefined, getNextPageParam: (l) => l.next_cursor ?? undefined, refetchInterval: tail ? 3000 : false })
  const rows = q.data?.pages.flatMap((p) => p.items) ?? []
  useEffect(() => { /* keep drawer in URL */ }, [open])
  return (
    <div>
      <AdminHead title="Decision logs" sub="Every fill with a stored, template-written explanation. Click a row for the full breakdown." right={<label className="flex items-center gap-2 text-sm text-muted"><Radio size={14} className={tail ? 'text-pos animate-pulseDot' : ''} />Live tail<Switch label="Live tail" checked={tail} onChange={setTail} /></label>} />
      <div className="card mb-4 flex flex-wrap items-end gap-4 p-4">
        <div><label htmlFor="f-side" className="label mb-1.5 block">Side</label><select id="f-side" className="input !w-36" value={side} onChange={(e) => set('side', e.target.value)}><option value="">All</option><option value="BUY">User bought</option><option value="SELL">User sold</option></select></div>
        <div><label htmlFor="f-pnl" className="label mb-1.5 block">Min spread earned</label><input id="f-pnl" className="input num !w-36" inputMode="decimal" value={minPnl} onChange={(e) => set('min_pnl', e.target.value.replace(/[^\d.-]/g, ''))} placeholder="0.00" /></div>
        <label className="flex h-10 items-center gap-2 text-sm"><input type="checkbox" className="h-4 w-4 accent-[rgb(var(--accent))]" checked={flagged} onChange={(e) => set('flagged', e.target.checked ? '1' : '')} />Flagged only</label>
      </div>
      {q.error && <QErr q={q} />}
      <div className="card overflow-x-auto">
        {q.isLoading ? <div className="space-y-2 p-4">{[0, 1, 2, 3, 4].map((k) => <Skel key={k} className="h-11" />)}</div> : !rows.length ? <Empty title="No matching decisions" body="Adjust the filters, or wait for the next fill." /> : (
          <table className="w-full text-sm"><thead><tr><th className="th">Time</th><th className="th">User</th><th className="th">Symbol</th><th className="th">User side</th><th className="th text-right">Qty</th><th className="th text-right">Price</th><th className="th text-right">Spread</th><th className="th text-right">1m P&L</th><th className="th">Summary</th></tr></thead>
            <tbody>{rows.map((r) => (
              <tr key={r.fill_id} tabIndex={0} onKeyDown={(e) => e.key === 'Enter' && set('open', r.fill_id)} onClick={() => set('open', r.fill_id)} className={clsx('cursor-pointer border-t border-line/50 transition hover:bg-accent/[.06]', open === r.fill_id && 'bg-accent/10')}>
                <td className="td num text-muted">{fmtTime(r.t_ms)}</td><td className="td num">{r.user}</td><td className="td font-bold">{r.symbol}{r.flagged && <Flag size={11} className="ml-1.5 inline text-warn" />}</td><td className="td"><Chip tone={r.side.toUpperCase() === 'BUY' ? 'buy' : 'sell'}>{r.side.toUpperCase() === 'BUY' ? '▲ BUY' : '▼ SELL'}</Chip></td>
                <td className="td num text-right">{r.qty}</td><td className="td num text-right">{fmt(r.price, 2)}</td><td className={clsx('td num text-right', tone(r.spread_earned))}>{fmt(r.spread_earned, 3, { sign: true })}</td><td className={clsx('td num text-right', tone(r.pnl_1m))}>{r.pnl_1m ? fmt(r.pnl_1m, 3, { sign: true }) : <span className="text-faint">pending</span>}</td><td className="td max-w-[360px] truncate text-xs text-muted" title={r.summary}>{r.summary}</td></tr>))}</tbody></table>)}
        {q.hasNextPage && <div className="border-t border-line p-3 text-center"><button className="btn-ghost h-9" onClick={() => q.fetchNextPage()}>Load more</button></div>}
      </div>
      <LogDrawer id={open} onClose={() => set('open', '')} />
    </div>
  )
}
