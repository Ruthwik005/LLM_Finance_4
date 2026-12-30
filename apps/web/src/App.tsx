import { lazy, Suspense, useEffect } from 'react'
import { Navigate, Route, Routes, useLocation } from 'react-router-dom'
import { useAuth } from './lib/store'
import { api } from './lib/api'
import { TraderShell } from './components/Shell'
import { LogoMark } from './components/Logo'
import Landing from './pages/Landing'
import Markets from './pages/Markets'
import Stock from './pages/Stock'
import { Orders, Holdings, Funds, TradeDetailPage } from './pages/Portfolio'
import type { User } from './lib/types'

const AdminShell = lazy(() => import('./pages/AdminShell'))
const Overview = lazy(() => import('./pages/admin/Overview'))
const Logs = lazy(() => import('./pages/admin/Logs'))
const MoneyPages = {
  Inventory: lazy(() => import('./pages/admin/Money').then((m) => ({ default: m.Inventory }))), Pnl: lazy(() => import('./pages/admin/Money').then((m) => ({ default: m.Pnl }))), Capital: lazy(() => import('./pages/admin/Money').then((m) => ({ default: m.Capital }))),
}
const C = (n: string) => lazy(() => import('./pages/admin/Controls').then((m) => ({ default: (m as any)[n] })))
const LiveQuotes = C('LiveQuotes'), Risk = C('Risk'), Alerts = C('Alerts'), Models = C('Models'), NewsMonitor = C('NewsMonitor'), Replay = C('Replay'), UsersPage = C('UsersPage'), Audit = C('Audit')

function Splash() { return <div className="grid h-full place-items-center"><div className="animate-pulse"><LogoMark size={56} /></div></div> }
function Guard({ children, role }: { children: JSX.Element; role?: 'admin' }) {
  const { user, ready } = useAuth(); const loc = useLocation()
  if (!ready) return <Splash />
  if (!user) return <Navigate to="/login" state={{ from: loc.pathname }} replace />
  if (role && user.role !== role) return <Navigate to="/markets" replace />
  return children
}
export default function App() {
  const { user, ready, set, clear } = useAuth()
  useEffect(() => { api<{ user: User; csrf_token: string }>('GET', '/auth/me').then((r) => set(r.user, r.csrf_token)).catch(() => clear()) }, []) // eslint-disable-line
  if (!ready) return <Splash />
  const home = user ? (user.role === 'admin' ? '/admin' : '/markets') : null
  return (
    <Suspense fallback={<Splash />}>
      <Routes>
        <Route path="/" element={home ? <Navigate to={home} replace /> : <Landing />} />
        <Route path="/login" element={home ? <Navigate to={home} replace /> : <Landing />} />
        <Route path="/register" element={home ? <Navigate to={home} replace /> : <Landing />} />
        <Route element={<Guard><TraderShell /></Guard>}>
          <Route path="/markets" element={<Markets />} /><Route path="/stock/:sym" element={<Stock />} /><Route path="/orders" element={<Orders />} />
          <Route path="/holdings" element={<Holdings />} /><Route path="/funds" element={<Funds />} /><Route path="/trade/:id" element={<TradeDetailPage />} />
        </Route>
        <Route path="/admin" element={<Guard role="admin"><AdminShell /></Guard>}>
          <Route index element={<Overview />} /><Route path="inventory" element={<MoneyPages.Inventory />} /><Route path="pnl" element={<MoneyPages.Pnl />} /><Route path="capital" element={<MoneyPages.Capital />} />
          <Route path="quotes" element={<LiveQuotes />} /><Route path="risk" element={<Risk />} /><Route path="models" element={<Models />} /><Route path="news" element={<NewsMonitor />} />
          <Route path="replay" element={<Replay />} /><Route path="users" element={<UsersPage />} /><Route path="logs" element={<Logs />} /><Route path="audit" element={<Audit />} /><Route path="alerts" element={<Alerts />} />
        </Route>
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </Suspense>
  )
}
