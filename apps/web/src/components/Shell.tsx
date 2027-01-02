import { RouteBoundary } from './RouteBoundary'
import { useEffect, useState } from 'react'
import { NavLink, Outlet, useLocation, useNavigate, Link } from 'react-router-dom'
import { useQueryClient } from '@tanstack/react-query'
import { motion, AnimatePresence } from 'framer-motion'
import { Compass, ListOrdered, Briefcase, Wallet, Sun, Moon, Search, HelpCircle, LogOut, Shield, WifiOff, AlertTriangle, User as UserIcon, ChevronDown } from 'lucide-react'
import clsx from 'clsx'
import { Logo } from './Logo'
import { CommandPalette, ShortcutsHelp, Tour } from './Overlays'
import { Toaster, Kbd } from './ui'
import { useAuth, useMarket, useUi } from '../lib/store'
import { useFunds, useMarketFeed, useUserFeed } from '../lib/hooks'
import { post } from '../lib/api'
import { money, fmtDT } from '../lib/format'

export const DataBadge = ({ source, className = '' }: { source?: string; className?: string }) => {
  if (!source) return null
  const synth = /synthetic/i.test(source)
  return <span className={clsx('inline-flex items-center rounded-full border px-2.5 py-1 text-[10.5px] font-bold tracking-[0.06em] whitespace-nowrap', synth ? 'border-neg/50 bg-neg/10 text-neg' : 'border-pos/40 bg-pos/10 text-pos', className)} title={synth ? 'The replayed book is generated demo data, not a real market.' : source}>{synth ? 'SYNTHETIC DATA' : source.toUpperCase()}</span>
}
export const SimBadge = ({ className = '' }: { className?: string }) => (
  <span className={clsx('inline-flex items-center gap-1.5 rounded-full border border-warn/50 bg-warn/10 px-2.5 py-1 text-[10.5px] font-bold tracking-[0.08em] text-warn whitespace-nowrap', className)} title="Virtual orders only. No real money.">
    <span className="h-1.5 w-1.5 rounded-full bg-warn animate-pulseDot" />SIMULATION · VIRTUAL MONEY
  </span>
)
export function ThemeBtn() { const { theme, toggleTheme } = useUi(); return <button aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`} onClick={toggleTheme} className="grid h-9 w-9 place-items-center rounded-xl text-muted hover:bg-surface2 hover:text-fg">{theme === 'dark' ? <Sun size={18} /> : <Moon size={18} />}</button> }

export function useShortcuts() {
  const ui = useUi(); const nav = useNavigate(); const loc = useLocation()
  useEffect(() => {
    const h = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement; const typing = /INPUT|TEXTAREA|SELECT/.test(t.tagName) || t.isContentEditable
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); ui.setPalette(!ui.palette); return }
      if (typing || e.metaKey || e.ctrlKey || e.altKey || !ui.shortcuts) return
      const k = e.key
      if (k === '?') { ui.setHelp(true) }
      else if (k === 'b' || k === 'B' || k === 's' || k === 'S') {
        const side = k.toLowerCase() === 'b' ? 'BUY' : 'SELL'
        if (!loc.pathname.startsWith('/stock/')) nav('/stock/BTC')
        ui.openTicket(side); setTimeout(() => document.getElementById('qty')?.focus(), 80)
      } else if (k === '/') { const el = document.getElementById('wl-search'); if (el) { e.preventDefault(); el.focus() } else { nav('/markets'); setTimeout(() => document.getElementById('wl-search')?.focus(), 150) } }
      else if (k === 'Escape') ui.closeTicket()
    }
    window.addEventListener('keydown', h); return () => window.removeEventListener('keydown', h)
  }, [ui, nav, loc.pathname])
}

const NAV = [{ to: '/markets', label: 'Markets', icon: Compass }, { to: '/orders', label: 'Orders', icon: ListOrdered }, { to: '/holdings', label: 'Holdings', icon: Briefcase }, { to: '/funds', label: 'Funds', icon: Wallet }]

export function ConnBanner() {
  const conn = useMarket((s) => s.conn)
  return (
    <AnimatePresence>
      {(conn === 'offline' || conn === 'stale') && (
        <motion.div initial={{ height: 0, opacity: 0 }} animate={{ height: 'auto', opacity: 1 }} exit={{ height: 0, opacity: 0 }} className="overflow-hidden" role="alert">
          <div className={clsx('flex items-center justify-center gap-2 px-4 py-2 text-[13px] font-semibold', conn === 'offline' ? 'bg-neg text-white' : 'bg-warn text-black')}>
            {conn === 'offline' ? <WifiOff size={15} /> : <AlertTriangle size={15} />}
            {conn === 'offline' ? 'Connection lost. Reconnecting… Trading is disabled.' : 'Prices are delayed. Trading paused.'}
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  )
}

export function TraderShell() {
  useMarketFeed(); useUserFeed(); useShortcuts()
  const loc = useLocation(); const nav = useNavigate(); const qc = useQueryClient()
  const { user, clear } = useAuth(); const ui = useUi(); const clock = useMarket((s) => s.clock); const funds = useFunds().data
  const [menu, setMenu] = useState(false)
  useEffect(() => { if (!localStorage.getItem('quoteo-tour-done') && loc.pathname.startsWith('/stock')) { const t = setTimeout(() => ui.setTour(true), 1200); return () => clearTimeout(t) } }, []) // eslint-disable-line
  const logout = async () => { try { await post('/auth/logout') } catch { /* ignore */ } clear(); qc.clear(); nav('/') }
  return (
    <div className="flex min-h-full flex-col">
      <a href="#main" className="sr-only focus:not-sr-only focus:fixed focus:left-3 focus:top-3 focus:z-[200] btn-primary">Skip to content</a>
      <header className="sticky top-0 z-40 border-b border-line/70 bg-bg/75 backdrop-blur-xl">
        <div className="mx-auto flex h-14 max-w-[1680px] items-center gap-3 px-3 sm:px-5">
          <Link to="/markets" aria-label="Quoteo home"><Logo size={28} /></Link>
          <nav className="ml-4 hidden items-center gap-1 md:flex" aria-label="Primary">
            {NAV.map((n) => <NavLink key={n.to} to={n.to} className={({ isActive }) => clsx('relative flex h-9 items-center gap-2 rounded-xl px-3 text-[13px] font-semibold transition', isActive ? 'bg-surface2 text-fg' : 'text-muted hover:text-fg')}><n.icon size={15} /><span className="hidden lg:inline">{n.label}</span><span className="sr-only lg:hidden">{n.label}</span></NavLink>)}
          </nav>
          <div className="ml-auto flex min-w-0 items-center gap-2">
            <SimBadge className="hidden lg:inline-flex" />

            <div className="hidden 2xl:flex items-center gap-2 whitespace-nowrap rounded-xl border border-line px-3 h-9 text-xs">
              <span className={clsx('h-2 w-2 rounded-full', clock?.status === 'running' ? 'bg-pos animate-pulseDot' : clock?.status === 'paused' ? 'bg-warn' : 'bg-neg')} />
              <span className="font-semibold">{clock?.status === 'running' ? 'Market open' : clock?.status === 'paused' ? 'Paused' : clock?.status === 'halted' ? 'Halted' : '—'}</span>
              {clock && <span className="num text-muted">{clock.feed?.mode === 'live' ? 'BTC · ETH · SOL' : clock.session_label + ' · ' + clock.speed + 'x'}</span>}
            </div>
            {funds && <Link to="/funds" className="hidden lg:flex flex-col items-end leading-tight pr-1" aria-label="Available funds"><span className="label !text-[9px]">Available</span><span className="num text-[13px] font-semibold">{money(funds.available)} <span className="text-muted text-[11px]">VUSD</span></span></Link>}
            <button onClick={() => ui.setPalette(true)} aria-label="Open command palette" className="hidden sm:flex h-9 items-center gap-2 rounded-xl border border-line bg-surface2/50 px-3 text-xs text-muted hover:text-fg"><Search size={14} /><span className="hidden xl:inline">Search</span><Kbd>⌘K</Kbd></button>
            <button onClick={() => ui.setPalette(true)} aria-label="Search" className="sm:hidden grid h-9 w-9 place-items-center rounded-xl text-muted hover:bg-surface2"><Search size={18} /></button>
            <button aria-label="Help and shortcuts" onClick={() => ui.setHelp(true)} className="hidden sm:grid h-9 w-9 place-items-center rounded-xl text-muted hover:bg-surface2 hover:text-fg"><HelpCircle size={18} /></button>
            <ThemeBtn />
            <div className="relative">
              <button onClick={() => setMenu(!menu)} aria-haspopup="menu" aria-expanded={menu} className="flex h-9 items-center gap-1.5 rounded-xl border border-line pl-1 pr-2 hover:bg-surface2">
                <span className="grid h-7 w-7 place-items-center rounded-lg bg-gradient-to-br from-brand to-brand2 text-xs font-bold text-white">{(user?.display_name ?? '?').slice(0, 1).toUpperCase()}</span><ChevronDown size={14} className="text-muted" />
              </button>
              {menu && <>
                <div className="fixed inset-0 z-40" onClick={() => setMenu(false)} />
                <div role="menu" className="card absolute right-0 z-50 mt-2 w-60 p-1.5 !bg-surface shadow-2xl">
                  <div className="px-3 py-2"><p className="text-sm font-semibold truncate">{user?.display_name}</p><p className="text-xs text-muted truncate">{user?.email}</p></div>
                  <div className="h-px bg-line my-1" />
                  {user?.role === 'admin' && <Link role="menuitem" to="/admin" onClick={() => setMenu(false)} className="flex items-center gap-2 rounded-lg px-3 h-9 text-sm hover:bg-surface2"><Shield size={15} className="text-accent" />Admin control room</Link>}
                  <button role="menuitem" onClick={() => { setMenu(false); ui.setHelp(true) }} className="flex w-full items-center gap-2 rounded-lg px-3 h-9 text-sm hover:bg-surface2"><HelpCircle size={15} />Shortcuts & tour</button>
                  <button role="menuitem" onClick={logout} className="flex w-full items-center gap-2 rounded-lg px-3 h-9 text-sm text-neg hover:bg-neg/10"><LogOut size={15} />Log out</button>
                </div></>}
            </div>
          </div>
        </div>
        <div className="lg:hidden border-t border-line/50 bg-warn/5 py-1 text-center"><SimBadge className="!border-0 !bg-transparent !py-0.5" /></div>
        <div className="flex flex-wrap items-center justify-center gap-x-3 gap-y-1 border-t border-line/50 py-1.5 text-xs">
          <DataBadge source={clock?.data_source} />
          <span className="num text-muted">{clock?.market_ts_ms ? fmtDT(clock.market_ts_ms) + ' UTC' : 'Awaiting market data'}</span>
          {clock?.feed && <span role="status" className={clock.feed.healthy ? 'text-pos' : 'text-warn'}>
            {clock.feed.healthy ? 'Synchronized' : 'Quotes suspended'} · {clock.feed.status}
            {clock.feed.age_ms != null && clock.feed.healthy && ' · ' + clock.feed.age_ms + ' ms'}
          </span>}
        </div>
        <ConnBanner />
      </header>
      <main id="main" className="mx-auto w-full max-w-[1680px] flex-1 px-3 sm:px-5 py-4 pb-28 md:pb-8">
        <AnimatePresence mode="wait" initial={false}>
          <motion.div key={loc.pathname.startsWith('/stock') ? 'stock' : loc.pathname} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={{ duration: .18 }}><RouteBoundary><Outlet /></RouteBoundary></motion.div>
        </AnimatePresence>
      </main>
      <footer className="hidden md:block border-t border-line/60 py-3 text-center text-xs text-muted">{clock?.data_source} · Simulation only · no real money, no real trading. Crypto instruments are shown as stock-style instruments for learning only.</footer>
      <nav aria-label="Mobile" className="fixed inset-x-0 bottom-0 z-40 border-t border-line bg-bg/90 backdrop-blur-xl md:hidden safe-b">
        <div className="grid grid-cols-5">
          {[...NAV, { to: '/profile', label: 'Profile', icon: UserIcon }].map((n) => (
            n.to === '/profile' ? <button key="p" onClick={() => setMenu(true)} className="flex h-14 flex-col items-center justify-center gap-0.5 text-[10.5px] font-semibold text-muted"><n.icon size={20} />{n.label}</button>
              : <NavLink key={n.to} to={n.to} className={({ isActive }) => clsx('flex h-14 flex-col items-center justify-center gap-0.5 text-[10.5px] font-semibold', isActive ? 'text-brand' : 'text-muted')}><n.icon size={20} />{n.label}</NavLink>
          ))}
        </div>
      </nav>
      <CommandPalette /><ShortcutsHelp /><Tour /><Toaster />
    </div>
  )
}
