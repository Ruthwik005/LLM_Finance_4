export const num = (v: string | number | null | undefined): number => {
  if (v === null || v === undefined || v === '') return NaN
  return typeof v === 'number' ? v : parseFloat(v)
}
export function fmt(v: string | number | null | undefined, dp = 2, opts: { sign?: boolean; group?: boolean } = {}): string {
  const x = num(v)
  if (!isFinite(x)) return '—'
  const s = Math.abs(x).toLocaleString('en-US', { minimumFractionDigits: dp, maximumFractionDigits: dp, useGrouping: opts.group !== false })
  const neg = x < 0 && Number(s.replace(/[^\d]/g, '')) !== 0
  return (neg ? '−' : opts.sign && x > 0 ? '+' : '') + s
}
export const money = (v: string | number | null | undefined, sign = false) => fmt(v, 2, { sign })
export const pct = (v: string | number | null | undefined, sign = true) => { const s = fmt(v, 2, { sign }); return s === '—' ? s : s + '%' }
export const dpOf = (s?: string) => (s && s.includes('.') ? s.split('.')[1].length : 0)
export const tone = (v: string | number | null | undefined) => { const x = num(v); return !isFinite(x) || Math.abs(x) < 1e-9 ? 'text-muted' : x > 0 ? 'text-pos' : 'text-neg' }
const pad = (n: number) => String(n).padStart(2, '0')
export const fmtTime = (ms: number, secs = true) => { const d = new Date(ms); return `${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}${secs ? ':' + pad(d.getUTCSeconds()) : ''}` }
export const fmtDate = (ms: number) => new Date(ms).toISOString().slice(0, 10)
export const fmtDT = (ms: number) => `${fmtDate(ms)} ${fmtTime(ms)}`
export const localTime = (ms: number) => new Date(ms).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })
export const ago = (ms: number, now = Date.now()) => { const s = Math.max(0, Math.round((now - ms) / 1000)); if (s < 60) return `${s}s ago`; if (s < 3600) return `${Math.floor(s / 60)}m ago`; return `${Math.floor(s / 3600)}h ago` }
export const uuid = () => (crypto.randomUUID ? crypto.randomUUID() : 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, (c) => { const r = (Math.random() * 16) | 0; return (c === 'x' ? r : (r & 3) | 8).toString(16) }))
export const REASONS: Record<string, string> = {
  INSUFFICIENT_FUNDS: 'Not enough available funds for this order.',
  INSUFFICIENT_HOLDINGS: 'You do not hold enough to sell this quantity.',
  NO_HOLDINGS: 'You hold none of this instrument. Short selling is not available.',
  QTY_TOO_LARGE: 'Quantity is above the maximum order size.',
  INVALID_QTY: 'Quantity must be positive and a multiple of the lot size.',
  PRICE_OUT_OF_RANGE: 'Limit price is outside the allowed range.',
  TOLERANCE_EXCEEDED: 'Prices moved beyond your tolerance, so the rest was cancelled.',
  NO_LIQUIDITY: 'Our dealer cannot quote that size right now.',
  STALE_QUOTE: 'The price changed before your order arrived.',
  MARKET_PAUSED: 'Trading is paused by the market operator.',
  MARKET_HALTED: 'Trading is halted by the market operator.',
  KILL_SWITCH: 'Trading is halted by the market operator.',
  MARKET_UNAVAILABLE: 'No live price is available right now.',
  RATE_LIMITED: 'Too many requests. Slow down for a moment.',
  ACCOUNT_LOCKED: 'Too many attempts. Try again in a few minutes.',
  UNAUTHENTICATED: 'Email or password is incorrect.',
  ORDER_NOT_CANCELLABLE: 'This order can no longer be cancelled.',
  IDEMPOTENCY_MISMATCH: 'This request conflicts with an earlier one. Please retry.',
  CSRF_FAILED: 'Your session looks out of date. Reload the page.',
  FORBIDDEN: 'You do not have access to this area.',
}
export const reasonText = (code?: string | null, fallback?: string | null) => (code && REASONS[code]) || fallback || code || ''
