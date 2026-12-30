import { useMemo, useRef, useEffect, useState } from 'react'
import { usePrev } from '../lib/hooks'

export function Sparkline({ data, w = 76, h = 26, up }: { data: number[]; w?: number; h?: number; up?: boolean }) {
  const { d, area, color } = useMemo(() => {
    if (data.length < 2) return { d: '', area: '', color: 'rgb(var(--muted))' }
    const min = Math.min(...data), max = Math.max(...data), r = max - min || 1
    const pts = data.map((v, i) => [(i / (data.length - 1)) * w, h - 2 - ((v - min) / r) * (h - 4)])
    const d = pts.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join('')
    const isUp = up ?? data[data.length - 1] >= data[0]
    return { d, area: `${d}L${w},${h}L0,${h}Z`, color: isUp ? 'rgb(var(--pos))' : 'rgb(var(--neg))' }
  }, [data, w, h, up])
  const gid = useMemo(() => 'sg' + Math.random().toString(36).slice(2, 8), [])
  if (!d) return <div className="skeleton" style={{ width: w, height: h }} />
  return (
    <svg width={w} height={h} aria-hidden>
      <defs><linearGradient id={gid} x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor={color} stopOpacity=".28" /><stop offset="1" stopColor={color} stopOpacity="0" /></linearGradient></defs>
      <path d={area} fill={`url(#${gid})`} />
      <path d={d} fill="none" stroke={color} strokeWidth="1.5" strokeLinejoin="round" strokeLinecap="round" />
    </svg>
  )
}
/** Price text that flashes green/red when the value changes. */
export function Flash({ value, children, className = '' }: { value: string | number; children?: React.ReactNode; className?: string }) {
  const prev = usePrev(value)
  const ref = useRef<HTMLSpanElement>(null)
  const [cls, setCls] = useState('')
  useEffect(() => {
    if (prev === undefined || prev === value) return
    const a = parseFloat(String(value)), b = parseFloat(String(prev))
    if (!isFinite(a) || !isFinite(b) || a === b) return
    setCls(a > b ? 'flash-up' : 'flash-down'); const t = setTimeout(() => setCls(''), 520); return () => clearTimeout(t)
  }, [value]) // eslint-disable-line
  return <span ref={ref} className={`num rounded px-0.5 -mx-0.5 ${cls} ${className}`}>{children ?? value}</span>
}
