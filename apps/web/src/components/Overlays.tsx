import { useEffect, useMemo, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { motion, AnimatePresence } from 'framer-motion'
import { Search, CornerDownLeft, LineChart, ListOrdered, Briefcase, Wallet, Sun, Moon, Keyboard, Compass, ArrowRight, X, Shield } from 'lucide-react'
import { useUi, useAuth } from '../lib/store'
import { useInstruments } from '../lib/hooks'
import { Kbd, Modal } from './ui'
import { createPortal } from 'react-dom'
import clsx from 'clsx'

export function CommandPalette() {
  const { palette, setPalette, toggleTheme, setHelp, setTour, theme } = useUi(); const nav = useNavigate(); const user = useAuth((s) => s.user)
  const { data: ins } = useInstruments(); const [q, setQ] = useState(''); const [i, setI] = useState(0); const input = useRef<HTMLInputElement>(null)
  const items = useMemo(() => {
    const go = (p: string) => () => nav(p)
    const all = [
      ...(ins ?? []).map((x) => ({ id: 's' + x.symbol, label: `${x.symbol} · ${x.name}`, hint: 'Instrument', icon: <LineChart size={16} />, run: go(`/stock/${x.symbol}`) })),
      { id: 'm', label: 'Markets / watchlist', hint: 'Go to', icon: <Compass size={16} />, run: go('/markets') },
      { id: 'o', label: 'Orders', hint: 'Go to', icon: <ListOrdered size={16} />, run: go('/orders') },
      { id: 'h', label: 'Holdings', hint: 'Go to', icon: <Briefcase size={16} />, run: go('/holdings') },
      { id: 'f', label: 'Funds & statement', hint: 'Go to', icon: <Wallet size={16} />, run: go('/funds') },
      ...(user?.role === 'admin' ? [{ id: 'a', label: 'Admin control room', hint: 'Go to', icon: <Shield size={16} />, run: go('/admin') }] : []),
      { id: 't', label: theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme', hint: 'Action', icon: theme === 'dark' ? <Sun size={16} /> : <Moon size={16} />, run: toggleTheme },
      { id: 'k', label: 'Keyboard shortcuts', hint: 'Help', icon: <Keyboard size={16} />, run: () => setHelp(true) },
      { id: 'tour', label: 'Replay the guided tour', hint: 'Help', icon: <Compass size={16} />, run: () => { nav('/stock/BTC'); setTimeout(() => setTour(true), 300) } },
    ]
    const n = q.trim().toLowerCase(); return n ? all.filter((x) => x.label.toLowerCase().includes(n)) : all
  }, [ins, q, nav, theme, toggleTheme, setHelp, setTour, user])
  useEffect(() => { if (palette) { setQ(''); setI(0); setTimeout(() => input.current?.focus(), 20) } }, [palette])
  useEffect(() => setI(0), [q])
  const run = (k: number) => { const it = items[k]; if (it) { setPalette(false); it.run() } }
  return createPortal(
    <AnimatePresence>
      {palette && (
        <div className="fixed inset-0 z-[90] grid place-items-start justify-center pt-[12vh] px-3" onKeyDown={(e) => {
          if (e.key === 'Escape') setPalette(false); if (e.key === 'ArrowDown') { e.preventDefault(); setI((x) => Math.min(items.length - 1, x + 1)) }
          if (e.key === 'ArrowUp') { e.preventDefault(); setI((x) => Math.max(0, x - 1)) }; if (e.key === 'Enter') run(i)
        }}>
          <motion.div className="absolute inset-0 bg-black/60 backdrop-blur-sm" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={() => setPalette(false)} />
          <motion.div role="dialog" aria-modal="true" aria-label="Command palette" initial={{ opacity: 0, y: -12, scale: .98 }} animate={{ opacity: 1, y: 0, scale: 1 }} exit={{ opacity: 0, y: -8 }} className="card relative w-[min(36rem,100%)] overflow-hidden shadow-2xl">
            <div className="flex items-center gap-3 border-b border-line px-4 h-14"><Search size={18} className="text-muted" /><input ref={input} value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search symbols and screens" placeholder="Jump to a symbol or screen…" className="flex-1 bg-transparent outline-none text-[15px] placeholder:text-faint" /><Kbd>Esc</Kbd></div>
            <ul role="listbox" className="max-h-[50vh] overflow-auto p-2">
              {items.map((it, k) => (
                <li key={it.id} role="option" aria-selected={k === i}>
                  <button onMouseMove={() => setI(k)} onClick={() => run(k)} className={clsx('flex w-full items-center gap-3 rounded-xl px-3 h-11 text-left text-sm', k === i ? 'bg-brand/15 text-fg' : 'text-muted')}>
                    <span className={k === i ? 'text-brand' : ''}>{it.icon}</span><span className="flex-1 font-medium text-fg">{it.label}</span><span className="text-xs text-faint">{it.hint}</span>{k === i && <CornerDownLeft size={14} />}
                  </button>
                </li>
              ))}
              {!items.length && <li className="py-8 text-center text-sm text-muted">No results for “{q}”</li>}
            </ul>
          </motion.div>
        </div>
      )}
    </AnimatePresence>, document.body)
}

export function ShortcutsHelp() {
  const { help, setHelp, shortcuts, setShortcuts, setTour } = useUi(); const nav = useNavigate()
  const rows: [string[], string][] = [[['B'], 'Buy: focus the order ticket on BUY'], [['S'], 'Sell: focus the order ticket on SELL'], [['/'], 'Search the watchlist'], [['⌘/Ctrl', 'K'], 'Command palette'], [['Enter'], 'Confirm in the review dialog'], [['Esc'], 'Close or cancel'], [['?'], 'This help']]
  return (
    <Modal open={help} onClose={() => setHelp(false)} title="Keyboard shortcuts" width="max-w-md">
      <ul className="space-y-2.5">{rows.map(([k, d]) => <li key={d} className="flex items-center justify-between gap-4 text-sm"><span className="text-muted">{d}</span><span className="flex gap-1">{k.map((x) => <Kbd key={x}>{x}</Kbd>)}</span></li>)}</ul>
      <div className="mt-5 flex items-center justify-between rounded-xl border border-line bg-surface2/50 p-3 text-sm">
        <span>Enable single-key shortcuts<span className="block text-xs text-muted">Disabled while typing in fields</span></span>
        <button role="switch" aria-checked={shortcuts} onClick={() => setShortcuts(!shortcuts)} className={clsx('h-6 w-11 rounded-full border relative transition', shortcuts ? 'bg-brand border-brand' : 'bg-surface2 border-line')} aria-label="Enable single-key shortcuts"><span className={clsx('absolute top-0.5 h-[18px] w-[18px] rounded-full bg-white shadow transition-all', shortcuts ? 'left-[23px]' : 'left-[3px]')} /></button>
      </div>
      <button className="btn-ghost w-full mt-3" onClick={() => { setHelp(false); nav('/stock/BTC'); setTimeout(() => setTour(true), 300) }}>Replay the guided tour <ArrowRight size={15} /></button>
    </Modal>
  )
}

const STEPS = [
  { sel: '[data-tour=watchlist]', title: 'Your watchlist', body: 'Live prices, mini charts and day change. Star instruments to keep them here. Prices are a replay of past data, not live.' },
  { sel: '[data-tour=prices]', title: 'Our prices', body: 'Our AI dealer posts two buy and two sell levels. Click a level to start an order. The ring shows how long the quote stays valid.' },
  { sel: '[data-tour=ticket]', title: 'The order ticket', body: 'Choose side, size and a price tolerance. You always get a review step before anything is sent. It is virtual money.' },
]
export function Tour() {
  const { tour, setTour } = useUi(); const [n, setN] = useState(0); const [rect, setRect] = useState<DOMRect | null>(null)
  useEffect(() => { if (tour) setN(0) }, [tour])
  useEffect(() => {
    if (!tour) return
    const upd = () => {
      let el = [...document.querySelectorAll<HTMLElement>(STEPS[n].sel)].find((e) => e.offsetParent !== null)
      if (!el) { setRect(null); if (n < STEPS.length - 1) setN(n + 1); return }
      el.scrollIntoView({ block: 'nearest', behavior: 'smooth' }); setRect(el.getBoundingClientRect())
    }
    upd(); const t = setInterval(upd, 400); window.addEventListener('resize', upd); return () => { clearInterval(t); window.removeEventListener('resize', upd) }
  }, [tour, n])
  const done = () => { localStorage.setItem('quoteo-tour-done', '1'); setTour(false) }
  useEffect(() => { if (!tour) return; const k = (e: KeyboardEvent) => e.key === 'Escape' && done(); window.addEventListener('keydown', k); return () => window.removeEventListener('keydown', k) }, [tour]) // eslint-disable-line
  const s = STEPS[n]
  const pos = rect ? { top: Math.min(window.innerHeight - 220, Math.max(12, rect.bottom + 12)), left: Math.min(window.innerWidth - 340, Math.max(12, rect.left)) } : { top: window.innerHeight / 2 - 100, left: Math.max(12, window.innerWidth / 2 - 160) }
  return createPortal(
    <AnimatePresence>
      {tour && (
        <div className="fixed inset-0 z-[95]" role="dialog" aria-label="Guided tour">
          <div className="absolute inset-0" onClick={done} />
          {rect && <motion.div layout className="absolute rounded-2xl pointer-events-none" initial={false} animate={{ top: rect.top - 6, left: rect.left - 6, width: rect.width + 12, height: rect.height + 12 }} style={{ boxShadow: '0 0 0 9999px rgba(0,0,0,.66), 0 0 0 2px rgb(var(--brand)), 0 0 40px rgb(var(--brand) / .5)' }} />}
          <motion.div key={n} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} style={pos} className="card absolute w-[320px] p-4 shadow-2xl !bg-surface">
            <div className="flex items-center justify-between mb-1.5"><span className="label">Step {n + 1} of {STEPS.length}</span><button aria-label="Skip tour" onClick={done} className="text-muted hover:text-fg"><X size={16} /></button></div>
            <h3 className="font-bold">{s.title}</h3><p className="mt-1 text-sm text-muted">{s.body}</p>
            <div className="mt-4 flex items-center justify-between">
              <button className="text-sm text-muted hover:text-fg" onClick={done}>Skip</button>
              <div className="flex gap-1.5">{STEPS.map((_, k) => <span key={k} className={clsx('h-1.5 rounded-full transition-all', k === n ? 'w-5 bg-brand' : 'w-1.5 bg-line')} />)}</div>
              <button className="btn-primary h-9 !px-3" onClick={() => (n < STEPS.length - 1 ? setN(n + 1) : done())}>{n < STEPS.length - 1 ? 'Next' : 'Got it'}</button>
            </div>
          </motion.div>
        </div>
      )}
    </AnimatePresence>, document.body)
}
