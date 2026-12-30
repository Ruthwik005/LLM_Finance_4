import { useEffect, useMemo, useRef, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { motion } from 'framer-motion'
import { ArrowDownRight, ArrowUpRight, Minus, Plus, ShieldCheck, Info, AlertTriangle, Wallet } from 'lucide-react'
import clsx from 'clsx'
import { post, ApiError } from '../lib/api'
import { fmt, money, num, uuid, reasonText, dpOf } from '../lib/format'
import { useFunds, useHoldings, useInstruments, useLive, useNow, errMsg, submitted } from '../lib/hooks'
import { useMarket, useUi, toast } from '../lib/store'
import type { Order, Preview, PreviewReq, Side, OType } from '../lib/types'
import { CountdownRing } from './Market'
import { Modal, Chip } from './ui'

const TOLS = [{ bp: 10, label: '0.10%' }, { bp: 25, label: '0.25%' }, { bp: 50, label: '0.50%' }]

export function OrderTicket({ symbol, onDone }: { symbol: string; onDone?: () => void }) {
  const ui = useUi(); const side = ui.ticket.side
  const setSide = (s: Side) => ui.openTicket(s)
  const { data: instruments } = useInstruments(); const ins = instruments?.find((i) => i.symbol === symbol)
  const live = useLive(symbol); const funds = useFunds().data; const hold = useHoldings().data?.items.find((h) => h.symbol === symbol)
  const conn = useMarket((s) => s.conn); const clock = useMarket((s) => s.clock)
  const [type, setType] = useState<OType>('MARKET'); const [qty, setQty] = useState(''); const [limit, setLimit] = useState(''); const [tol, setTol] = useState(25); const [custom, setCustom] = useState(''); const [touched, setTouched] = useState(false)
  const [review, setReview] = useState<PreviewReq | null>(null)
  const lot = ins ? num(ins.lot) : 0.01; const qdp = ins?.qty_dp ?? 2; const dp = ins?.price_dp ?? 2
  const tolBp = tol === -1 ? Math.round(num(custom) * 100) || 0 : tol
  useEffect(() => { if (ins && !qty) setQty(ins.lot) }, [ins?.symbol]) // eslint-disable-line
  useEffect(() => { setLimit(''); setQty(ins?.lot ?? '') }, [symbol]) // eslint-disable-line

  const q = num(qty); const held = num(hold?.qty ?? 0)
  const err = useMemo(() => {
    if (!ins) return null
    if (!qty || !(q > 0)) return 'Enter a quantity greater than 0'
    if (Math.abs(q / lot - Math.round(q / lot)) > 1e-6) return `Quantity must be a multiple of ${ins.lot}`
    if (q > num(ins.max_order_qty)) return `Maximum per order is ${ins.max_order_qty}`
    if (side === 'SELL' && held <= 0) return `You hold 0 ${symbol}. Selling short is not available.`
    if (side === 'SELL' && q > held + 1e-9) return `You hold ${fmt(held, qdp)} ${symbol}`
    if (type === 'LIMIT') {
      const lp = num(limit); if (!(lp > 0)) return 'Enter a limit price'
      const tk = num(ins.tick); if (Math.abs(lp / tk - Math.round(lp / tk)) > 1e-6) return `Limit price must be a multiple of ${ins.tick}`
    }
    return null
  }, [ins, qty, q, lot, side, held, type, limit, symbol, qdp])
  const limitWarn = type === 'LIMIT' && live && num(limit) > 0 && Math.abs(num(limit) / num(live.quote.mid) - 1) > 0.05 ? 'This price is far from the market.' : null

  const req: PreviewReq | null = !err && ins ? { symbol, side, type, qty, limit_price: type === 'LIMIT' ? limit : undefined, tolerance_bp: tolBp } : null
  const pv = useQuery({ queryKey: ['preview', req], queryFn: () => post<Preview>('/orders/preview', req), enabled: !!req, refetchInterval: 2500, placeholderData: (p) => p, retry: false })
  const p = req ? pv.data : undefined
  const maxQty = () => {
    if (!ins || !live) return
    const lim = num(ins.max_order_qty)
    let m = side === 'SELL' ? held : Math.min(lim, (num(funds?.available) * 0.995) / (num(live.quote.asks[0]?.price ?? live.quote.mid) * (1 + tolBp / 1e4)))
    m = Math.floor(Math.min(m, lim) / lot) * lot; setQty(m > 0 ? m.toFixed(qdp) : ins.lot)
  }
  const step = (d: number) => { const n = Math.max(lot, Math.round((q || 0) / lot + d) * lot); setQty(n.toFixed(qdp)) }
  const disabledReason = conn === 'offline' ? 'Connection lost. Trading is disabled until we reconnect.' : conn === 'stale' ? 'Prices are delayed. Trading is paused.' : live?.quote.halted ? 'Trading is halted by the market operator.' : clock?.status === 'paused' ? 'Trading is paused by the market operator.' : clock && !clock.market_open ? 'Market closed (session break).' : ins && ins.status !== 'open' ? 'Trading is paused by the market operator.' : null
  const blocking = p && !p.can_submit ? reasonText(p.blocking_reason) : null
  const canReview = !err && !disabledReason && !!p?.can_submit
  const isBuy = side === 'BUY'

  return (
    <div className="flex flex-col gap-4">
      <div className="relative grid grid-cols-2 rounded-2xl bg-surface2/80 border border-line p-1" role="tablist" aria-label="Order side">
        <motion.div layout className={clsx('absolute inset-y-1 w-[calc(50%-4px)] rounded-xl', isBuy ? 'left-1 bg-buy' : 'left-[calc(50%+0px)] bg-sell')} transition={{ type: 'spring', stiffness: 500, damping: 36 }} />
        {(['BUY', 'SELL'] as Side[]).map((s) => (
          <button key={s} role="tab" aria-selected={side === s} onClick={() => setSide(s)} className={clsx('relative z-10 h-10 rounded-xl font-bold text-sm flex items-center justify-center gap-1.5 transition-colors', side === s ? 'text-white' : 'text-muted hover:text-fg')}>
            {s === 'BUY' ? <ArrowUpRight size={16} /> : <ArrowDownRight size={16} />}{s === 'BUY' ? 'BUY' : 'SELL'}
          </button>
        ))}
      </div>

      <div className="flex gap-2">
        {(['MARKET', 'LIMIT'] as OType[]).map((t) => (
          <button key={t} onClick={() => setType(t)} aria-pressed={type === t} className={clsx('flex-1 h-9 rounded-lg text-[13px] font-semibold border transition', type === t ? 'border-brand/60 bg-brand/10 text-fg' : 'border-line text-muted hover:text-fg')}>{t === 'MARKET' ? 'Market' : 'Limit'}</button>
        ))}
      </div>

      <div>
        <div className="flex items-center justify-between mb-1.5">
          <label htmlFor="qty" className="label">Quantity ({symbol})</label>
          <button type="button" onClick={maxQty} className="text-xs font-semibold text-brand hover:underline">Max</button>
        </div>
        <div className="flex items-stretch gap-1.5">
          <button aria-label="Decrease quantity" className="btn-ghost !px-0 w-10" onClick={() => step(-1)}><Minus size={16} /></button>
          <input id="qty" inputMode="decimal" className="input num text-center text-base font-semibold" value={qty} onChange={(e) => setQty(e.target.value.replace(/[^\d.]/g, ''))} onBlur={() => setTouched(true)} aria-invalid={touched && !!err} aria-describedby="qty-help" />
          <button aria-label="Increase quantity" className="btn-ghost !px-0 w-10" onClick={() => step(1)}><Plus size={16} /></button>
        </div>
        <p id="qty-help" className={clsx('mt-1.5 text-xs', err && (touched || qty) ? 'text-neg' : 'text-muted')} role={err ? 'alert' : undefined}>
          {err ?? (side === 'SELL' ? `You hold ${fmt(held, qdp)} ${symbol}` : `Available ${money(funds?.available)} VUSD · lot ${ins?.lot ?? ''}`)}
        </p>
      </div>

      {type === 'LIMIT' ? (
        <div>
          <label htmlFor="lp" className="label block mb-1.5">Limit price (VUSD)</label>
          <input id="lp" inputMode="decimal" className="input num text-base font-semibold" placeholder={live ? fmt(live.quote.mid, dp) : ''} value={limit} onChange={(e) => setLimit(e.target.value.replace(/[^\d.]/g, ''))} />
          <p className="mt-1.5 text-xs text-muted">{limitWarn ?? 'Your limit order waits until our price reaches it. It may never fill. Good till the end of this replay day.'}</p>
        </div>
      ) : (
        <div>
          <span className="label block mb-1.5">Price tolerance</span>
          <div className="flex gap-1.5 flex-wrap">
            {TOLS.map((t) => <button key={t.bp} aria-pressed={tol === t.bp} onClick={() => setTol(t.bp)} className={clsx('h-8 rounded-lg px-3 text-xs font-semibold border num transition', tol === t.bp ? 'border-brand/60 bg-brand/10' : 'border-line text-muted hover:text-fg')}>{t.label}</button>)}
            <button aria-pressed={tol === -1} onClick={() => setTol(-1)} className={clsx('h-8 rounded-lg px-3 text-xs font-semibold border transition', tol === -1 ? 'border-brand/60 bg-brand/10' : 'border-line text-muted hover:text-fg')}>Custom</button>
            {tol === -1 && <div className="relative"><input aria-label="Custom tolerance percent" className="input !h-8 !w-20 num text-xs pr-5" value={custom} onChange={(e) => setCustom(e.target.value.replace(/[^\d.]/g, ''))} placeholder="0.30" /><span className="absolute right-2 top-1.5 text-xs text-muted">%</span></div>}
          </div>
          <p className="mt-1.5 text-xs text-muted">Worst price you will accept versus our displayed price.</p>
        </div>
      )}

      <div className="rounded-2xl border border-line bg-surface2/50 p-3.5 text-sm space-y-2">
        <Row k="Est. average price" v={p ? fmt(p.est_avg_price, dp) : '—'} />
        <Row k={isBuy ? 'Est. cost (incl. fee)' : 'Est. proceeds (net of fee)'} v={p ? money(num(p.est_notional) + (isBuy ? 1 : -1) * num(p.est_fee)) : '—'} />
        <Row k="Fee" v={p ? fmt(p.est_fee, 2) : '—'} />
        <div className="h-px bg-line/70" />
        <Row k="Funds after" v={p ? money(p.funds_after) : '—'} strong icon={<Wallet size={13} />} />
        {p?.warnings.map((w) => <p key={w} className="flex gap-1.5 text-xs text-warn"><AlertTriangle size={13} className="mt-0.5 shrink-0" />{w}</p>)}
        {blocking && !err && <p className="flex gap-1.5 text-xs text-neg" role="alert"><AlertTriangle size={13} className="mt-0.5 shrink-0" />{blocking}</p>}
      </div>

      {disabledReason && <p className="flex gap-2 rounded-xl border border-warn/40 bg-warn/10 p-3 text-xs text-warn" role="alert"><AlertTriangle size={15} className="shrink-0" />{disabledReason}</p>}
      <button onClick={() => req && setReview(req)} disabled={!canReview} className={clsx(isBuy ? 'btn-buy' : 'btn-sell', 'h-12 text-[15px]')}>Review {isBuy ? 'BUY' : 'SELL'} order</button>
      <p className="flex gap-1.5 text-[11px] leading-snug text-muted"><ShieldCheck size={13} className="shrink-0 mt-px text-brand2" />You are trading against our simulated AI dealer. Orders fill from our displayed prices only. Virtual money; nothing is real.</p>
      <p className="text-[11px] text-faint -mt-2">Quantities are fractional units of {symbol}.</p>

      {review && <ReviewDialog req={review} dp={dp} qdp={qdp} onClose={() => setReview(null)} onSent={() => { setReview(null); onDone?.() }} />}
    </div>
  )
}
const Row = ({ k, v, strong, icon }: { k: string; v: string; strong?: boolean; icon?: React.ReactNode }) => <div className="flex items-center justify-between gap-3"><span className="flex items-center gap-1.5 text-muted">{icon}{k}</span><span className={clsx('num', strong && 'font-bold text-[15px]')}>{v}</span></div>

export function ReviewDialog({ req, dp, qdp, onClose, onSent }: { req: PreviewReq; dp: number; qdp: number; onClose: () => void; onSent: () => void }) {
  const qc = useQueryClient(); const now = useNow(200)
  const key = useRef(uuid())
  const [pv, setPv] = useState<Preview | null>(null); const [prevAvg, setPrevAvg] = useState<string | null>(null)
  const [refreshes, setRefreshes] = useState(0); const [ack, setAck] = useState(true); const [busy, setBusy] = useState(false); const [fail, setFail] = useState<string | null>(null)
  const [refreshing, setRefreshing] = useState(false); const [advisory, setAdvisory] = useState(false)
  const total = useRef(6000)
  const isBuy = req.side === 'BUY'

  const load = async (auto: boolean) => {
    setRefreshing(true)
    try {
      const n = await post<Preview>('/orders/preview', req)
      const win = Math.max(300, n.expires_at_ms - Date.now())
      const adv = win < 3000 // very short validity windows are advisory: the engine decides using your tolerance
      setAdvisory(adv)
      setPv((old) => { if (old && old.est_avg_price !== n.est_avg_price) { if (!adv) { setPrevAvg(old.est_avg_price); setAck(false) } } else if (auto && !adv) setAck(false); return n })
      total.current = win
    } catch (e) { setFail(errMsg(e)) } finally { setRefreshing(false) }
  }
  const started = useRef(false)
  useEffect(() => { if (started.current) return; started.current = true; load(false) }, []) // eslint-disable-line
  const expiredRaw = !!pv && now >= pv.expires_at_ms
  const expired = expiredRaw && !advisory
  useEffect(() => { if (expiredRaw && !busy && !refreshing && (advisory || refreshes < 2)) { if (!advisory) setRefreshes((r) => r + 1); load(true) } }, [expiredRaw]) // eslint-disable-line
  const movingFast = expired && refreshes >= 2 && !refreshing

  const submit = useMutation({
    mutationFn: () => post<Order>('/orders', { symbol: req.symbol, side: req.side, type: req.type, qty: req.qty, limit_price: req.limit_price, tolerance_bp: req.tolerance_bp, quote_version: pv!.quote_version }, { 'Idempotency-Key': key.current }),
    onSuccess: (o) => {
      submitted.add(o.id)
      qc.invalidateQueries({ queryKey: ['orders'] }); qc.invalidateQueries({ queryKey: ['holdings'] }); qc.invalidateQueries({ queryKey: ['funds'] })
      const verb = o.side === 'BUY' ? 'Bought' : 'Sold'
      if (o.status === 'filled') toast('success', `Filled ${fmt(o.filled_qty, qdp)} ${o.symbol} @ ${fmt(o.avg_price, dp)} avg`, `${verb} ${o.symbol}. Fee ${fmt(o.fee, 2)} VUSD.`)
      else if (o.status === 'partly_filled' || (o.status === 'cancelled' && num(o.filled_qty) > 0)) toast('warn', `Partly filled ${fmt(o.filled_qty, qdp)} of ${fmt(o.qty, qdp)}`, `Rest cancelled: ${reasonText(o.reason_code, o.reason_text) || 'prices moved beyond your tolerance'}`)
      else if (o.status === 'rejected') toast('error', 'Order rejected', reasonText(o.reason_code, o.reason_text), true)
      else toast('info', 'Limit order placed', 'It waits until our price reaches yours. It may never fill.')
      onSent()
    },
    onError: (e) => {
      const msg = errMsg(e); setFail(msg); setBusy(false)
      if (e instanceof ApiError && ['MARKET_HALTED', 'MARKET_PAUSED', 'KILL_SWITCH', 'MARKET_UNAVAILABLE'].includes(e.code)) { toast('error', 'Order not sent', msg, true); onClose() }
    },
  })
  const confirm = () => {
    if (!pv || busy || submit.isPending || expired || refreshing) return
    if (!ack) { setAck(true); setPrevAvg(null); return }
    setBusy(true); setFail(null); submit.mutate()
  }
  const worst = pv ? (isBuy ? num(pv.levels[0]?.price ?? pv.est_avg_price) * (1 + req.tolerance_bp / 1e4) : num(pv.levels[0]?.price ?? pv.est_avg_price) * (1 - req.tolerance_bp / 1e4)) : 0
  const changed = prevAvg && pv && prevAvg !== pv.est_avg_price
  const label = busy ? 'Sending…' : !ack ? 'Accept new price' : `Confirm ${req.side}`
  return (
    <Modal open onClose={onClose} width="max-w-md" title={<span className="flex items-center gap-2"><span className={clsx('chip', isBuy ? 'border-buy/40 text-buy bg-buy/10' : 'border-sell/40 text-sell bg-sell/10')}>{isBuy ? '▲ BUY' : '▼ SELL'}</span>Review {fmt(req.qty, qdp)} {req.symbol} · {req.type === 'MARKET' ? 'Market' : 'Limit'}</span>}
      footer={<>
        <button className="btn-ghost" onClick={onClose} disabled={busy}>Cancel <span className="text-[11px] text-muted">Esc</span></button>
        {movingFast ? <button className="btn-primary" onClick={() => { setRefreshes(0); load(false) }}>Refresh price</button>
          : <button data-autofocus className={isBuy ? 'btn-buy' : 'btn-sell'} onClick={confirm} disabled={!pv || busy || expired || refreshing || !pv.can_submit}>{label} <span className="text-[11px] opacity-80">↵</span></button>}
      </>}>
      <div onKeyDown={(e) => { if (e.key === 'Enter' && !(e.target as HTMLElement).closest('button')) { e.preventDefault(); confirm() } }}>
        {!pv ? <div className="space-y-3"><div className="skeleton h-14" /><div className="skeleton h-24" /></div> : (
          <div className="space-y-4">
            <div className="flex items-center justify-between gap-4 rounded-2xl bg-surface2/70 border border-line p-3.5">
              <div>
                <p className="label">Price shown at</p>
                <p className={clsx('num text-2xl font-bold transition', changed && 'text-warn')}>{fmt(pv.est_avg_price, dp)}</p>
                <p className="text-xs text-muted">quote v{pv.quote_version} · {movingFast ? 'prices are moving fast' : expired ? 'refreshing…' : 'valid while the ring runs'}</p>
              </div>
              <CountdownRing expiresAt={pv.expires_at_ms} total={total.current} size={56} />
            </div>
            {changed && <p className="rounded-xl border border-warn/40 bg-warn/10 px-3 py-2 text-sm text-warn" role="alert">Price changed: <span className="num font-semibold">{fmt(prevAvg, dp)} → {fmt(pv.est_avg_price, dp)}</span>. Review and accept to continue.</p>}
            {movingFast && <p className="rounded-xl border border-neg/40 bg-neg/10 px-3 py-2 text-sm text-neg" role="alert">Prices are moving fast; try again.</p>}
            <dl className="space-y-2 text-sm">
              {req.type === 'MARKET' && <Line k="Worst acceptable price" v={`${fmt(worst, dp)} (${(req.tolerance_bp / 100).toFixed(2)}%)`} />}
              {req.type === 'LIMIT' && <Line k="Limit price" v={fmt(req.limit_price, dp)} />}
              <Line k="Order value" v={`${money(pv.est_notional)} VUSD`} />
              <Line k="Fee" v={`${fmt(pv.est_fee, 2)} VUSD`} />
              <Line k={isBuy ? 'Est. total cost' : 'Est. net proceeds'} v={`${money(num(pv.est_notional) + (isBuy ? 1 : -1) * num(pv.est_fee))} VUSD`} bold />
              <Line k="Funds after" v={`${money(pv.funds_after)} VUSD`} bold />
              <Line k="Holdings after" v={`${fmt(pv.holdings_after, qdp)} ${req.symbol}`} />
            </dl>
            {pv.levels.length > 0 && <div className="rounded-xl border border-line/70 p-2.5 text-xs"><p className="label mb-1.5">Fills from our price levels</p>{pv.levels.map((l) => <div key={l.level} className="flex justify-between num py-0.5"><span className="text-muted">Level {l.level}</span><span>{fmt(l.qty, qdp)} @ {fmt(l.price, dp)}</span></div>)}</div>}
            {pv.warnings.map((w) => <p key={w} className="flex gap-1.5 text-xs text-warn"><Info size={13} className="mt-0.5 shrink-0" />{w}</p>)}
            {fail && <p role="alert" className="text-sm text-neg">{fail}</p>}
          </div>
        )}
      </div>
    </Modal>
  )
}
const Line = ({ k, v, bold }: { k: string; v: string; bold?: boolean }) => <div className="flex items-center justify-between gap-3"><dt className="text-muted">{k}</dt><dd className={clsx('num', bold && 'font-bold')}>{v}</dd></div>
export { Chip }
