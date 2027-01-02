import { useState } from 'react'
import { NavLink, Outlet, Link, useLocation, useNavigate } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { motion, AnimatePresence } from 'framer-motion'
import { LayoutDashboard, Boxes, TrendingUp, Landmark, Radio, ShieldAlert, Brain, Newspaper, PlayCircle, Users, ScrollText, History, Bell, OctagonAlert, ArrowLeft, Sun, Moon, Monitor, Power } from 'lucide-react'
import clsx from 'clsx'
import { Logo } from '../components/Logo'
import { Toaster } from '../components/ui'
import { RouteBoundary } from '../components/RouteBoundary'
import { ConfirmDialog, useAdminPost } from './admin/common'
import { ThemeBtn } from '../components/Shell'
import { get } from '../lib/api'
import { useAuth, useUi } from '../lib/store'
import type { AdminOverview } from '../lib/types'

const NAV = [
  ['/admin', 'Overview', LayoutDashboard, true], ['/admin/inventory', 'Inventory', Boxes], ['/admin/pnl', 'Profit & loss', TrendingUp], ['/admin/capital', 'Capital', Landmark],
  ['/admin/quotes', 'Live quotes', Radio], ['/admin/risk', 'Risk limits', ShieldAlert], ['/admin/models', 'Model centre', Brain], ['/admin/news', 'News monitor', Newspaper],
  ['/admin/replay', 'Market data', PlayCircle], ['/admin/users', 'Users', Users], ['/admin/logs', 'Decision logs', ScrollText], ['/admin/audit', 'Audit', History], ['/admin/alerts', 'Alerts', Bell],
] as const

export default function AdminShell() {
  const loc = useLocation(); const user = useAuth((s) => s.user); const nav = useNavigate(); const { theme, toggleTheme } = useUi()
  const [kill, setKill] = useState(false); const [resume, setResume] = useState(false)
  const ov = useQuery({ queryKey: ['admin', 'shell-ov'], queryFn: () => get<AdminOverview>('/admin/overview'), refetchInterval: 3000 })
  const halted = ov.data?.status.kill_switch
  const act = useAdminPost(() => { setKill(false); setResume(false) })
  return (
    <div className="admin-bg flex min-h-full" data-admin>
      <aside className="sticky top-0 hidden h-screen w-60 shrink-0 flex-col border-r border-line/80 bg-surface/80 backdrop-blur-xl lg:flex">
        <div className="flex h-14 items-center border-b border-line/70 px-4"><Logo size={26} tag="ADMIN" /></div>
        <nav className="flex-1 space-y-0.5 overflow-auto p-2.5" aria-label="Admin">
          {NAV.map(([to, label, Icon, end]) => <NavLink key={to} to={to} end={!!end} className={({ isActive }) => clsx('flex h-9 items-center gap-2.5 rounded-lg px-3 text-[13px] font-semibold transition', isActive ? 'bg-accent/15 text-accent shadow-[inset_2px_0_0_rgb(var(--accent))]' : 'text-muted hover:bg-surface2 hover:text-fg')}><Icon size={16} />{label}</NavLink>)}
        </nav>
        <div className="space-y-2 border-t border-line/70 p-3"><Link to="/markets" className="flex items-center gap-2 text-xs text-muted hover:text-fg"><ArrowLeft size={13} />Back to trader app</Link></div>
      </aside>
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-40 border-b border-line/80 bg-bg/80 backdrop-blur-xl">
          <div className="flex h-14 items-center gap-3 px-4">
            <div className="lg:hidden"><Logo size={24} tag="ADMIN" /></div>
            <div className="hidden items-center gap-2 sm:flex">
              <span className={clsx('chip', halted ? 'border-neg/50 bg-neg/15 text-neg' : 'border-pos/40 bg-pos/10 text-pos')}><span className={clsx('h-1.5 w-1.5 rounded-full', halted ? 'bg-neg' : 'bg-pos animate-pulseDot')} />{halted ? 'HALTED' : ov.data?.status.replay_status === 'paused' ? 'PAUSED' : ov.data?.status.feed?.healthy === false ? 'FEED DOWN' : 'RUNNING'}</span>
              {ov.data?.status.data_source && <span className={clsx('chip', ov.data.status.data_synthetic ? 'border-neg/50 bg-neg/10 text-neg' : 'border-pos/40 bg-pos/10 text-pos')} title="Market data source">{ov.data.status.data_source}</span>}
              <span className="chip border-line text-muted">quoter: {ov.data?.status.quoter_mode?.toUpperCase() ?? '—'} · {ov.data?.status.model_version ?? ''}</span>
            </div>
            <div className="ml-auto flex items-center gap-2">
              <span className="hidden md:flex items-center gap-1.5 rounded-lg border border-line px-2.5 h-8 text-xs text-muted" title="Signed in as"><span className="h-1.5 w-1.5 rounded-full bg-accent" />{user?.email}</span>
              <ThemeBtn />
              {halted ? <button className="btn h-9 bg-pos text-white hover:brightness-110" onClick={() => setResume(true)}><Power size={15} />RESUME</button>
                : <button className="btn h-9 bg-neg text-white shadow-[0_0_24px_-4px_rgb(var(--neg)/.8)] hover:brightness-110" onClick={() => setKill(true)}><OctagonAlert size={15} />HALT ALL</button>}
            </div>
          </div>
          <div className="lg:hidden overflow-x-auto border-t border-line/60"><nav className="flex gap-1 p-1.5" aria-label="Admin sections">{NAV.map(([to, label, , end]) => <NavLink key={to} to={to} end={!!end} className={({ isActive }) => clsx('whitespace-nowrap rounded-lg px-3 h-8 grid place-items-center text-xs font-semibold', isActive ? 'bg-accent/15 text-accent' : 'text-muted')}>{label}</NavLink>)}</nav></div>
        </header>
        <div className="flex items-center gap-2 bg-accent/10 px-4 py-1.5 text-[11px] text-accent md:hidden"><Monitor size={12} />{ov.data?.status.data_source ?? 'Connecting'}</div>
        <main className="flex-1 p-4 sm:p-6">
          <AnimatePresence mode="wait" initial={false}><motion.div key={loc.pathname} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={{ duration: .16 }}><RouteBoundary><Outlet /></RouteBoundary></motion.div></AnimatePresence>
        </main>
      </div>
      <ConfirmDialog open={kill} onClose={() => setKill(false)} tier={3} danger title="HALT ALL trading" word="HALT" password busy={act.isPending} confirmLabel="Engage kill switch"
        body={<p>This stops all quoting and rejects every new order with <b>KILL_SWITCH</b>. Open limit orders stay open but cannot fill. Use only in an emergency.</p>}
        onConfirm={({ reason, password }) => act.mutate({ path: '/admin/kill', body: { reason, password }, ok: 'Kill switch engaged. Trading halted.' })} />
      <ConfirmDialog open={resume} onClose={() => setResume(false)} tier={2} title="Resume trading" confirmLabel="Resume" body="Open limit orders are re-validated. Quotes resume at the next step." onConfirm={() => act.mutate({ path: '/admin/resume', ok: 'Trading resumed.' })} reasonMin={0} />
      <Toaster />
    </div>
  )
}
