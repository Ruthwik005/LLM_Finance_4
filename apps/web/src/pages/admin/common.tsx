import { useMemo, useState, type ReactNode } from 'react'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { Loader2 } from 'lucide-react'
import clsx from 'clsx'
import { get, post, put } from '../../lib/api'
import { useUi, toast } from '../../lib/store'
import { errMsg } from '../../lib/hooks'
import { Modal, ErrorState, Skel } from '../../components/ui'
import { fmtTime } from '../../lib/format'

export function useColors() {
  const theme = useUi((s) => s.theme)
  return useMemo(() => {
    const v = (n: string) => `rgb(${getComputedStyle(document.documentElement).getPropertyValue('--' + n).trim().split(' ').join(',')})`
    return { pos: v('pos'), neg: v('neg'), brand: v('brand'), brand2: v('brand2'), warn: v('warn'), accent: v('accent'), buy: v('buy'), sell: v('sell'), line: v('line'), muted: v('muted'), fg: v('fg'), surface: v('surface') }
  }, [theme])
}
export const useAdminQ = <T,>(key: string, path: string, every = 4000) => useQuery({ queryKey: ['admin', key, path], queryFn: () => get<T>(path), refetchInterval: every })
export function useAdminPost(onDone?: () => void) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ path, body, method }: { path: string; body?: unknown; method?: 'POST' | 'PUT'; ok?: string }) => (method === 'PUT' ? put(path, body) : post(path, body)),
    onSuccess: (_d, v) => { if (v.ok) toast('success', v.ok); qc.invalidateQueries({ queryKey: ['admin'] }); onDone?.() },
    onError: (e) => toast('error', 'Action failed', errMsg(e)),
  })
}
export const AdminHead = ({ title, sub, right, stamp }: { title: string; sub?: string; right?: ReactNode; stamp?: boolean }) => {
  return <div className="mb-5 flex flex-wrap items-end justify-between gap-3"><div><p className="label !text-accent">Control room</p><h1 className="text-2xl font-extrabold tracking-tight">{title}</h1>{sub && <p className="text-sm text-muted">{sub}</p>}</div><div className="flex items-center gap-3">{stamp !== false && <span className="num text-[11px] text-faint">data as of {fmtTime(Date.now())}</span>}{right}</div></div>
}
export function Kpi({ label, value, sub, tone, big, loading }: { label: string; value?: ReactNode; sub?: ReactNode; tone?: string; big?: boolean; loading?: boolean }) {
  return (
    <div className="card relative overflow-hidden p-4">
      <span className="absolute inset-y-3 left-0 w-[3px] rounded-r bg-accent/70" />
      <p className="label">{label}</p>
      {loading ? <Skel className="mt-2 h-8 w-28" /> : <p className={clsx('num mt-1.5 font-bold', big ? 'text-3xl' : 'text-2xl', tone)}>{value}</p>}
      {sub && <p className="mt-0.5 text-xs text-muted">{sub}</p>}
    </div>
  )
}
export const Panel = ({ title, right, children, className = '' }: { title: ReactNode; right?: ReactNode; children: ReactNode; className?: string }) => (
  <section className={clsx('card overflow-hidden', className)}><div className="flex items-center justify-between gap-3 border-b border-line/60 px-4 py-3"><h2 className="label !text-fg">{title}</h2>{right}</div><div className="p-4">{children}</div></section>
)
export const QErr = ({ q }: { q: { error: unknown; refetch: () => void } }) => <ErrorState error={q.error} retry={q.refetch} />
export function ChartTip({ active, payload, label, fmtLabel }: any) {
  if (!active || !payload?.length) return null
  return <div className="rounded-xl border border-line bg-surface px-3 py-2 text-xs shadow-xl"><p className="mb-1 num text-muted">{fmtLabel ? fmtLabel(label) : label}</p>{payload.map((p: any) => <p key={p.dataKey} className="num flex items-center gap-2"><span className="h-2 w-2 rounded-full" style={{ background: p.color || p.fill }} />{p.name}: <b>{Number(p.value).toLocaleString('en-US', { maximumFractionDigits: 2 })}</b></p>)}</div>
}

/** Tiered confirm dialog: reason (min chars), optional typed word and password step-up. */
export function ConfirmDialog({ open, onClose, title, body, confirmLabel, tier, word, reasonMin = 10, password, onConfirm, busy, danger }: { open: boolean; onClose: () => void; title: string; body?: ReactNode; confirmLabel: string; tier: 2 | 3; word?: string; reasonMin?: number; password?: boolean; onConfirm: (v: { reason: string; password: string }) => void; busy?: boolean; danger?: boolean }) {
  const [reason, setReason] = useState(''); const [typed, setTyped] = useState(''); const [pw, setPw] = useState('')
  const ok = reason.trim().length >= reasonMin && (!word || typed === word) && (!password || pw.length > 0)
  const close = () => { setReason(''); setTyped(''); setPw(''); onClose() }
  return (
    <Modal open={open} onClose={close} title={<span>{title} <span className="chip ml-2 border-accent/40 text-accent bg-accent/10">Tier {tier}</span></span>} danger={danger}
      footer={<><button className="btn-ghost" onClick={close}>Cancel</button><button className={danger ? 'btn-danger' : 'btn-primary'} disabled={!ok || busy} onClick={() => { onConfirm({ reason: reason.trim(), password: pw }); setReason(''); setTyped(''); setPw('') }}>{busy && <Loader2 size={15} className="animate-spin" />}{confirmLabel}</button></>}>
      <div className="space-y-4">
        {body && <div className="text-sm text-muted">{body}</div>}
        <div><label htmlFor="cd-reason" className="label mb-1.5 block">Reason (min {reasonMin} characters)</label><textarea id="cd-reason" data-autofocus rows={2} className="input !h-auto py-2" value={reason} onChange={(e) => setReason(e.target.value)} /></div>
        {word && <div><label htmlFor="cd-word" className="label mb-1.5 block">Type <b className="text-fg num">{word}</b> to confirm</label><input id="cd-word" className="input num" value={typed} onChange={(e) => setTyped(e.target.value)} autoComplete="off" /></div>}
        {password && <div><label htmlFor="cd-pw" className="label mb-1.5 block">Admin password (step-up)</label><input id="cd-pw" type="password" className="input" value={pw} onChange={(e) => setPw(e.target.value)} autoComplete="current-password" /></div>}
      </div>
    </Modal>
  )
}
export function Gauge({ value, min, max, label, unit = '' }: { value: number; min: number; max: number; label: string; unit?: string }) {
  const span = max * 1.25; const pos = Math.min(100, Math.max(0, (value / span) * 100)); const lo = (min / span) * 100; const hi = (max / span) * 100
  const util = (value / max) * 100; const tone = util > 85 ? 'bg-neg' : util > 65 ? 'bg-warn' : 'bg-pos'
  return (
    <div>
      <div className="mb-1.5 flex items-baseline justify-between"><span className="font-bold">{label}</span><span className="num text-sm"><b>{value.toFixed(2)}</b> <span className="text-muted">{unit} · {util.toFixed(0)}% of max</span></span></div>
      <div className="relative h-3 rounded-full bg-surface2 border border-line overflow-visible">
        <span className="absolute inset-y-0 rounded-full bg-pos/12" style={{ left: `${lo}%`, width: `${hi - lo}%` }} />
        <span className={clsx('absolute inset-y-0 left-0 rounded-full transition-all duration-500', tone)} style={{ width: `${pos}%`, opacity: .85 }} />
        <span className="absolute -top-1 h-5 w-0.5 bg-fg/70" style={{ left: `${lo}%` }} /><span className="absolute -top-1 h-5 w-0.5 bg-neg" style={{ left: `${hi}%` }} />
        <span className="absolute -top-1.5 h-6 w-1.5 rounded-full bg-fg shadow transition-all duration-500" style={{ left: `calc(${pos}% - 3px)` }} />
      </div>
      <div className="mt-1 flex justify-between num text-[11px] text-muted"><span>0</span><span style={{ marginLeft: `${lo - 4}%` }}>min {min}</span><span>max {max}</span></div>
    </div>
  )
}
