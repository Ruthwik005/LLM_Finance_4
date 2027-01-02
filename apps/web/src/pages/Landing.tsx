import { useEffect, useMemo, useState } from 'react'
import { useNavigate, useLocation, Link } from 'react-router-dom'
import { motion } from 'framer-motion'
import { Eye, EyeOff, ArrowRight, Sparkles, ShieldCheck, Layers, Timer, Loader2, Shield } from 'lucide-react'
import clsx from 'clsx'
import { Logo } from '../components/Logo'
import { SimBadge, ThemeBtn } from '../components/Shell'
import { Sparkline } from '../components/Spark'
import { Field } from '../components/ui'
import { post, ApiError } from '../lib/api'
import { useAuth } from '../lib/store'
import { reasonText, fmt } from '../lib/format'
import type { User } from '../lib/types'

const TICK: [string, number][] = [['BTC', 27412.5], ['ETH', 1851.2], ['SOL', 24.62]]
function useFakeTicker() {
  const [d, setD] = useState(() => TICK.map(([s, p]) => ({ s, p: p as number, o: p as number, h: Array.from({ length: 40 }, (_, i) => p * (1 + Math.sin(i / 5) * 0.002 + (Math.random() - .5) * 0.001)) })))
  useEffect(() => { const t = setInterval(() => setD((x) => x.map((r) => { const p = r.p * (1 + (Math.random() - .48) * 0.0009); return { ...r, p, h: [...r.h.slice(-39), p] } })), 900); return () => clearInterval(t) }, [])
  return d
}
function Marquee() {
  const d = useFakeTicker()
  const items = [...d, ...d, ...d, ...d].map((r, i) => (
    <span key={i} className="flex items-center gap-3 px-6 whitespace-nowrap">
      <span className="font-bold">{r.s}</span><span className="num">{fmt(r.p, 2)}</span>
      <span className={clsx('num text-xs', r.p >= r.o ? 'text-pos' : 'text-neg')}>{r.p >= r.o ? '▲' : '▼'} {fmt(((r.p - r.o) / r.o) * 100, 2)}%</span><span className="text-line">│</span>
    </span>))
  return <div className="overflow-hidden border-y border-line/70 bg-surface/50 py-2.5 text-sm" aria-hidden><div className="flex w-max animate-marquee">{items}{items}</div></div>
}
function HeroCard() {
  const d = useFakeTicker()
  return (
    <div className="relative">
      <div className="absolute -inset-6 rounded-[2rem] bg-gradient-to-br from-brand/30 via-transparent to-brand2/25 blur-3xl" />
      <motion.div animate={{ y: [0, -6, 0] }} transition={{ duration: 7, repeat: Infinity, ease: 'easeInOut' }} className="card relative p-4 w-full max-w-md">
        <div className="flex items-center justify-between mb-3"><span className="label">Our prices · BTC</span><span className="chip border-pos/40 text-pos bg-pos/10"><span className="h-1.5 w-1.5 rounded-full bg-pos animate-pulseDot" />illustrative</span></div>
        <div className="space-y-1">
          <div className="flex items-center justify-between rounded-xl bg-buy/10 px-3 h-10"><span className="text-xs text-muted">Buy from us</span><span className="num font-bold text-buy">{fmt(d[0].p * 1.00004, 2)}</span><span className="num text-xs text-muted">0.40</span></div>
          <div className="rounded-lg bg-surface2/80 px-3 py-1 text-center text-xs text-muted">Mid <span className="num text-fg font-semibold">{fmt(d[0].p, 2)}</span></div>
          <div className="flex items-center justify-between rounded-xl bg-sell/10 px-3 h-10"><span className="text-xs text-muted">Sell to us</span><span className="num font-bold text-sell">{fmt(d[0].p * 0.99996, 2)}</span><span className="num text-xs text-muted">0.40</span></div>
        </div>
        <div className="mt-4 grid grid-cols-3 gap-2">{d.map((r) => <div key={r.s} className="rounded-xl border border-line/70 bg-surface2/40 p-2.5"><p className="text-xs font-bold">{r.s}</p><Sparkline data={r.h} w={80} h={30} /><p className="num text-[11px] text-muted">{fmt(r.p, 2)}</p></div>)}</div>
      </motion.div>
    </div>
  )
}
const strength = (p: string) => { let s = 0; if (p.length >= 10) s++; if (/[A-Z]/.test(p) && /[a-z]/.test(p)) s++; if (/\d/.test(p)) s++; if (/[^A-Za-z0-9]/.test(p)) s++; return s }

export default function Landing() {
  const loc = useLocation(); const nav = useNavigate(); const setAuth = useAuth((s) => s.set)
  const [mode, setMode] = useState<'login' | 'register'>(loc.pathname === '/register' ? 'register' : 'login')
  useEffect(() => setMode(loc.pathname === '/register' ? 'register' : 'login'), [loc.pathname])
  const [email, setEmail] = useState(''); const [password, setPassword] = useState(''); const [confirm, setConfirm] = useState(''); const [name, setName] = useState(''); const [terms, setTerms] = useState(false)
  const [show, setShow] = useState(false); const [busy, setBusy] = useState(false); const [err, setErr] = useState<string | null>(null)
  const st = useMemo(() => strength(password), [password])
  const login = async (e: string, p: string, first = false) => {
    setBusy(true); setErr(null)
    try {
      const r = await post<{ user: User; csrf_token: string }>('/auth/login', { email: e, password: p })
      setAuth(r.user, r.csrf_token); nav(r.user.role === 'admin' ? '/admin' : first ? '/stock/BTC' : '/markets')
    } catch (x) { setErr(x instanceof ApiError ? (x.code === 'UNAUTHENTICATED' ? 'Email or password is incorrect.' : reasonText(x.code, x.message)) : 'Something went wrong') } finally { setBusy(false) }
  }
  const submit = async (ev: React.FormEvent) => {
    ev.preventDefault()
    if (mode === 'login') return login(email.trim(), password)
    if (!/^\S+@\S+\.\S+$/.test(email)) return setErr('Enter a valid email address.')
    if (password.length < 10) return setErr('Password must be at least 10 characters.')
    if (password !== confirm) return setErr('Passwords do not match.')
    if (!terms) return setErr('Please confirm this is virtual money only.')
    setBusy(true); setErr(null)
    try { await post('/auth/register', { email: email.trim(), password, display_name: name || email.split('@')[0] }); await login(email.trim(), password, true) }
    catch (x) { setErr(x instanceof ApiError ? reasonText(x.code, x.message) : 'Something went wrong'); setBusy(false) }
  }
  return (
    <div className="relative min-h-full overflow-x-hidden">
      <header className="mx-auto flex h-16 max-w-7xl items-center justify-between px-4 sm:px-6">
        <Logo size={30} /><div className="flex items-center gap-1.5 sm:gap-2"><SimBadge className="!px-2 !text-[9px] !tracking-[0.04em] sm:!px-2.5 sm:!text-[10.5px] sm:!tracking-[0.08em]" /><ThemeBtn /></div>
      </header>
      <section className="mx-auto grid max-w-7xl gap-x-10 gap-y-8 px-4 pb-14 pt-4 sm:px-6 lg:grid-cols-[1.15fr_.85fr] lg:pt-12">
        <div className="lg:col-start-1 lg:row-start-1">
          <motion.span initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="chip border-brand/40 bg-brand/10 text-brand mb-5"><Sparkles size={12} />Trade against an AI market maker</motion.span>
          <motion.h1 initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: .05 }} className="text-[40px] leading-[1.04] font-extrabold tracking-tight sm:text-6xl">Practice trading <br className="hidden sm:block" />with <span className="grad-text">nothing at stake</span>.</motion.h1>
          <motion.p initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: .12 }} className="mt-4 max-w-xl text-base sm:text-lg text-muted">Quoteo is a broker-style simulator. Every price you see is posted by our AI dealer, and every order is filled from those prices. Learn order types, slippage and tolerance with simulated orders, with 100,000 virtual dollars.</motion.p>
        </div>
        <div className="order-3 lg:order-none lg:col-start-1 lg:row-start-2">
          <ul className="grid gap-3 text-sm sm:grid-cols-3 max-w-2xl">
            {[[Layers, 'Real depth', 'Two buy and two sell levels, with sizes, from the dealer'], [Timer, 'Quote validity', 'A countdown ring shows how long a price holds'], [ShieldCheck, 'Zero real risk', 'Virtual money. Nothing here is real trading']].map(([I, t, d]: any) => (
              <li key={t} className="card p-3.5"><I size={18} className="text-brand2 mb-1.5" /><p className="font-semibold">{t}</p><p className="text-xs text-muted mt-0.5">{d}</p></li>))}
          </ul>
          <div className="mt-8 hidden lg:block"><HeroCard /></div>
        </div>
        <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: .1 }} className="card relative w-full max-w-md justify-self-center p-6 sm:p-7 shadow-glow order-2 lg:order-none lg:col-start-2 lg:row-start-1 lg:row-span-2 lg:self-start">
          <h2 className="text-xl font-bold">{mode === 'login' ? 'Welcome back' : 'Create your account'}</h2>
          <p className="mt-1 text-sm text-muted">{mode === 'login' ? 'Log in to your simulated trading desk.' : 'You receive 100,000 VUSD of virtual funds.'}</p>
          <form onSubmit={submit} className="mt-5 space-y-4" noValidate>
            {mode === 'register' && <Field id="dn" label="Display name"><input id="dn" className="input" value={name} onChange={(e) => setName(e.target.value)} autoComplete="nickname" /></Field>}
            <Field id="email" label="Email"><input id="email" type="email" autoComplete="email" className="input" value={email} onChange={(e) => setEmail(e.target.value)} placeholder="you@example.com" required /></Field>
            <Field id="pw" label="Password" hint={mode === 'register' ? 'At least 10 characters' : undefined}>
              <div className="relative"><input id="pw" type={show ? 'text' : 'password'} autoComplete={mode === 'login' ? 'current-password' : 'new-password'} className="input pr-11" value={password} onChange={(e) => setPassword(e.target.value)} required />
                <button type="button" aria-label={show ? 'Hide password' : 'Show password'} onClick={() => setShow(!show)} className="absolute right-1 top-1 grid h-8 w-8 place-items-center rounded-lg text-muted hover:text-fg">{show ? <EyeOff size={16} /> : <Eye size={16} />}</button></div>
              {mode === 'register' && password && <div className="mt-2 flex gap-1" aria-label={`Password strength ${st} of 4`}>{[0, 1, 2, 3].map((k) => <span key={k} className={clsx('h-1 flex-1 rounded-full', k < st ? (st < 3 ? 'bg-warn' : 'bg-pos') : 'bg-line')} />)}</div>}
            </Field>
            {mode === 'register' && <>
              <Field id="pw2" label="Confirm password"><input id="pw2" type={show ? 'text' : 'password'} autoComplete="new-password" className="input" value={confirm} onChange={(e) => setConfirm(e.target.value)} /></Field>
              <label className="flex items-start gap-2.5 text-sm text-muted"><input type="checkbox" checked={terms} onChange={(e) => setTerms(e.target.checked)} className="mt-1 h-4 w-4 accent-[rgb(var(--brand))]" />Virtual money only. No real trading. All orders stay inside the simulator.</label></>}
            {err && <p role="alert" className="rounded-xl border border-neg/40 bg-neg/10 px-3 py-2 text-sm text-neg">{err}</p>}
            <button className="btn-primary w-full h-11" disabled={busy}>{busy ? <Loader2 size={16} className="animate-spin" /> : null}{mode === 'login' ? 'Log in' : 'Create account'}<ArrowRight size={16} /></button>
          </form>
          {mode === 'login' && (import.meta.env.DEV || import.meta.env.VITE_MOCK === '1') && <>
            <div className="my-4 flex items-center gap-3 text-xs text-faint"><span className="h-px flex-1 bg-line" />or<span className="h-px flex-1 bg-line" /></div>
            <button className="btn-ghost w-full h-11" disabled={busy} onClick={() => login('demo@dealer.local', 'Demo@12345')}><Sparkles size={16} className="text-brand" />Try the demo account</button>
            <button className="mt-2 flex w-full items-center justify-center gap-1.5 text-xs text-muted hover:text-fg" disabled={busy} onClick={() => login('admin@dealer.local', 'Admin@12345')}><Shield size={13} />Open admin demo</button>
          </>}
          <p className="mt-5 text-center text-sm text-muted">{mode === 'login' ? <>New here? <Link className="font-semibold text-brand hover:underline" to="/register">Create account</Link></> : <>Have an account? <Link className="font-semibold text-brand hover:underline" to="/login">Log in</Link></>}</p>
          {mode === 'login' && <p className="mt-2 text-center text-[11px] text-faint">Forgot your password? Ask your admin to reset it.</p>}
        </motion.div>
      </section>
      <Marquee />
      <p className="mx-auto max-w-3xl px-4 py-8 text-center text-xs text-muted">Quoteo is an educational simulation. Reference prices may be live, historical or synthetic. Crypto instruments are presented stock-style for learning. There is no real money, no real trading, and nothing here is investment advice. The ticker above is illustrative.</p>
    </div>
  )
}
