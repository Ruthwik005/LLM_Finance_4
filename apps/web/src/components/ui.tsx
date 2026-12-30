import { useEffect, useRef, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { motion, AnimatePresence, useDragControls } from 'framer-motion'
import { X, AlertTriangle, CheckCircle2, Info, XCircle, RefreshCw, Inbox } from 'lucide-react'
import clsx from 'clsx'
import { useToasts } from '../lib/store'
import { ApiError } from '../lib/api'

export const Skel = ({ className = '', style }: { className?: string; style?: React.CSSProperties }) => <div className={clsx('skeleton', className)} style={style} aria-hidden />
export const Kbd = ({ children }: { children: ReactNode }) => <kbd className="num inline-flex min-w-[20px] h-5 items-center justify-center rounded-md border border-line bg-surface2 px-1.5 text-[11px] text-muted shadow-[0_1px_0_rgb(var(--line))]">{children}</kbd>

export function Chip({ tone = 'muted', children, className = '', title }: { tone?: 'muted' | 'pos' | 'neg' | 'warn' | 'buy' | 'sell' | 'brand'; children: ReactNode; className?: string; title?: string }) {
  const m = { muted: 'border-line text-muted bg-surface2/60', pos: 'border-pos/40 text-pos bg-pos/10', neg: 'border-neg/40 text-neg bg-neg/10', warn: 'border-warn/40 text-warn bg-warn/10', buy: 'border-buy/40 text-buy bg-buy/10', sell: 'border-sell/40 text-sell bg-sell/10', brand: 'border-brand/40 text-brand bg-brand/10' }
  return <span title={title} className={clsx('chip', m[tone], className)}>{children}</span>
}
export function Empty({ icon, title, body, action }: { icon?: ReactNode; title: string; body?: string; action?: ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center text-center gap-3 py-14 px-6">
      <div className="grid place-items-center h-14 w-14 rounded-2xl bg-gradient-to-br from-brand/20 to-brand2/10 border border-brand/25 text-brand">{icon ?? <Inbox size={26} />}</div>
      <h3 className="text-base font-semibold">{title}</h3>
      {body && <p className="max-w-sm text-sm text-muted">{body}</p>}
      {action}
    </div>
  )
}
export function ErrorState({ error, retry }: { error: unknown; retry?: () => void }) {
  const e = error as ApiError
  return (
    <div role="alert" className="flex flex-col items-center gap-3 py-12 px-6 text-center">
      <div className="grid place-items-center h-12 w-12 rounded-2xl bg-neg/10 border border-neg/30 text-neg"><XCircle size={24} /></div>
      <p className="text-sm font-medium">{e?.message || 'Something went wrong'}</p>
      {e?.requestId && <p className="text-2xs text-muted num">request id {e.requestId}</p>}
      {retry && <button className="btn-ghost h-9" onClick={retry}><RefreshCw size={14} /> Retry</button>}
    </div>
  )
}
export function Switch({ checked, onChange, label, disabled }: { checked: boolean; onChange: (b: boolean) => void; label: string; disabled?: boolean }) {
  return (
    <button role="switch" aria-checked={checked} aria-label={label} disabled={disabled} onClick={() => onChange(!checked)}
      className={clsx('relative h-6 w-11 rounded-full border transition disabled:opacity-50', checked ? 'bg-brand border-brand' : 'bg-surface2 border-line')}>
      <span className={clsx('absolute top-0.5 h-4.5 w-[18px] h-[18px] rounded-full bg-white shadow transition-all', checked ? 'left-[23px]' : 'left-[3px]')} />
    </button>
  )
}
export function Segmented<T extends string>({ value, onChange, options, label, size = 'md' }: { value: T; onChange: (v: T) => void; options: { v: T; label: ReactNode; cls?: string }[]; label: string; size?: 'sm' | 'md' }) {
  return (
    <div role="tablist" aria-label={label} className="inline-flex rounded-xl bg-surface2/80 border border-line p-0.5">
      {options.map((o) => (
        <button key={o.v} role="tab" aria-selected={value === o.v} onClick={() => onChange(o.v)}
          className={clsx('rounded-[10px] font-semibold transition', size === 'sm' ? 'px-2.5 h-7 text-xs' : 'px-3.5 h-8 text-[13px]', value === o.v ? (o.cls ?? 'bg-surface text-fg shadow') : 'text-muted hover:text-fg')}>{o.label}</button>
      ))}
    </div>
  )
}

export function Modal({ open, onClose, title, children, width = 'max-w-md', footer, danger }: { open: boolean; onClose: () => void; title: ReactNode; children: ReactNode; width?: string; footer?: ReactNode; danger?: boolean }) {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!open) return
    const prevFocus = document.activeElement as HTMLElement | null
    const t = setTimeout(() => (ref.current?.querySelector<HTMLElement>('[data-autofocus]') ?? ref.current?.querySelector<HTMLElement>('input,button,[tabindex]'))?.focus(), 30)
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') { e.stopPropagation(); onClose() }
      if (e.key === 'Tab' && ref.current) {
        const f = [...ref.current.querySelectorAll<HTMLElement>('button:not([disabled]),input:not([disabled]),select,textarea,[tabindex]:not([tabindex="-1"]),a[href]')]
        if (!f.length) return
        const first = f[0], last = f[f.length - 1]
        if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus() } else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus() }
      }
    }
    document.addEventListener('keydown', onKey, true)
    return () => { clearTimeout(t); document.removeEventListener('keydown', onKey, true); prevFocus?.focus?.() }
  }, [open, onClose])
  return createPortal(
    <AnimatePresence>
      {open && (
        <div className="fixed inset-0 z-[80] grid items-end justify-items-center sm:items-center p-0 sm:p-4">
          <motion.div className="absolute inset-0 bg-black/60 backdrop-blur-sm" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={onClose} />
          <motion.div ref={ref} role="dialog" aria-modal="true" aria-label={typeof title === 'string' ? title : undefined}
            initial={{ opacity: 0, y: 24, scale: .98 }} animate={{ opacity: 1, y: 0, scale: 1 }} exit={{ opacity: 0, y: 16, scale: .98 }} transition={{ type: 'spring', stiffness: 420, damping: 34 }}
            className={clsx('relative w-full card !rounded-b-none sm:!rounded-2xl max-h-[92vh] overflow-auto', width, danger && '!border-neg/50')}>
            <div className="flex items-center justify-between gap-3 px-5 pt-4 pb-3 border-b border-line/70">
              <h2 className="text-base font-bold">{title}</h2>
              <button aria-label="Close dialog" onClick={onClose} className="grid h-8 w-8 place-items-center rounded-lg text-muted hover:bg-surface2 hover:text-fg"><X size={18} /></button>
            </div>
            <div className="p-5">{children}</div>
            {footer && <div className="px-5 pb-5 pt-0 flex gap-2 justify-end flex-wrap">{footer}</div>}
          </motion.div>
        </div>
      )}
    </AnimatePresence>, document.body)
}
/** Bottom sheet (mobile) with drag-to-close. */
export function Sheet({ open, onClose, title, children }: { open: boolean; onClose: () => void; title: ReactNode; children: ReactNode }) {
  const dc = useDragControls()
  useEffect(() => { if (!open) return; const k = (e: KeyboardEvent) => e.key === 'Escape' && onClose(); document.addEventListener('keydown', k); return () => document.removeEventListener('keydown', k) }, [open, onClose])
  return createPortal(
    <AnimatePresence>
      {open && (
        <div className="fixed inset-0 z-[70]">
          <motion.div className="absolute inset-0 bg-black/60 backdrop-blur-[2px]" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={onClose} />
          <motion.div role="dialog" aria-modal="true" aria-label="Order ticket" drag="y" dragControls={dc} dragListener={false} dragConstraints={{ top: 0, bottom: 0 }} dragElastic={{ top: 0, bottom: .6 }}
            onDragEnd={(_, i) => { if (i.offset.y > 120 || i.velocity.y > 600) onClose() }}
            initial={{ y: '100%' }} animate={{ y: 0 }} exit={{ y: '100%' }} transition={{ type: 'spring', stiffness: 380, damping: 38 }}
            className="absolute inset-x-0 bottom-0 max-h-[92vh] overflow-auto rounded-t-3xl border-t border-line bg-surface safe-b shadow-2xl">
            <div className="sticky top-0 z-10 bg-surface/95 backdrop-blur px-4 pt-2 pb-2 flex items-center justify-between touch-none" onPointerDown={(e) => dc.start(e)}>
              <div className="absolute left-1/2 -translate-x-1/2 top-1.5 h-1 w-10 rounded-full bg-line" />
              <h2 className="font-bold pt-3">{title}</h2>
              <button aria-label="Close" onClick={onClose} className="grid h-9 w-9 place-items-center rounded-lg text-muted hover:bg-surface2 mt-2"><X size={18} /></button>
            </div>
            <div className="px-4 pb-6">{children}</div>
          </motion.div>
        </div>
      )}
    </AnimatePresence>, document.body)
}
export function Drawer({ open, onClose, title, children, width = 'max-w-xl' }: { open: boolean; onClose: () => void; title: ReactNode; children: ReactNode; width?: string }) {
  useEffect(() => { if (!open) return; const k = (e: KeyboardEvent) => e.key === 'Escape' && onClose(); document.addEventListener('keydown', k); return () => document.removeEventListener('keydown', k) }, [open, onClose])
  return createPortal(
    <AnimatePresence>
      {open && (
        <div className="fixed inset-0 z-[75]">
          <motion.div className="absolute inset-0 bg-black/55 backdrop-blur-[2px]" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={onClose} />
          <motion.aside role="dialog" aria-modal="true" aria-label="Details" initial={{ x: '100%' }} animate={{ x: 0 }} exit={{ x: '100%' }} transition={{ type: 'spring', stiffness: 360, damping: 38 }}
            className={clsx('absolute right-0 top-0 h-full w-full overflow-auto border-l border-line bg-surface shadow-2xl', width)}>
            <div className="sticky top-0 z-10 flex items-center justify-between gap-3 border-b border-line bg-surface/95 backdrop-blur px-5 h-14">
              <h2 className="font-bold truncate">{title}</h2>
              <button aria-label="Close" onClick={onClose} className="grid h-8 w-8 place-items-center rounded-lg text-muted hover:bg-surface2"><X size={18} /></button>
            </div>
            {children}
          </motion.aside>
        </div>
      )}
    </AnimatePresence>, document.body)
}

export function Toaster() {
  const { items, dismiss } = useToasts()
  const ic = { success: <CheckCircle2 size={18} className="text-pos" />, error: <XCircle size={18} className="text-neg" />, info: <Info size={18} className="text-brand2" />, warn: <AlertTriangle size={18} className="text-warn" /> }
  return createPortal(
    <div className="fixed z-[100] right-3 top-14 sm:top-16 flex w-[calc(100vw-1.5rem)] max-w-sm flex-col gap-2" aria-live="polite">
      <AnimatePresence initial={false}>
        {items.map((t) => (
          <motion.div key={t.id} layout initial={{ opacity: 0, x: 40, scale: .96 }} animate={{ opacity: 1, x: 0, scale: 1 }} exit={{ opacity: 0, x: 40 }} role={t.kind === 'error' ? 'alert' : 'status'}
            className="card flex gap-3 p-3.5 pr-2 !bg-surface/95 shadow-2xl">
            <div className="pt-0.5">{ic[t.kind]}</div>
            <div className="min-w-0 flex-1"><p className="text-sm font-semibold">{t.title}</p>{t.body && <p className="text-[13px] text-muted mt-0.5">{t.body}</p>}</div>
            <button aria-label="Dismiss" onClick={() => dismiss(t.id)} className="grid h-7 w-7 place-items-center rounded-md text-muted hover:bg-surface2"><X size={14} /></button>
          </motion.div>
        ))}
      </AnimatePresence>
    </div>, document.body)
}
export function Field({ label, hint, error, children, id }: { label: string; hint?: ReactNode; error?: string | null; children: ReactNode; id: string }) {
  return (
    <div>
      <label htmlFor={id} className="label block mb-1.5">{label}</label>
      {children}
      {error ? <p id={id + '-err'} className="mt-1 text-xs text-neg" role="alert">{error}</p> : hint ? <p className="mt-1 text-xs text-muted">{hint}</p> : null}
    </div>
  )
}
export function SectionTitle({ children, right }: { children: ReactNode; right?: ReactNode }) {
  return <div className="flex items-center justify-between gap-3 mb-3"><h3 className="label">{children}</h3>{right}</div>
}
