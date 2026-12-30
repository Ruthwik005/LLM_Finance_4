import { useId } from 'react'
export function LogoMark({ size = 32 }: { size?: number }) {
  const id = useId()
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" role="img" aria-label="Quoteo logo">
      <defs>
        <linearGradient id={id} x1="0" y1="0" x2="1" y2="1"><stop stopColor="#8B7CFF" /><stop offset="1" stopColor="#38BDF8" /></linearGradient>
      </defs>
      <rect width="32" height="32" rx="9" fill="#0b0e14" />
      <rect x=".5" y=".5" width="31" height="31" rx="8.5" fill="none" stroke={`url(#${id})`} strokeOpacity=".5" />
      <circle cx="15" cy="15" r="8" fill="none" stroke={`url(#${id})`} strokeWidth="3.2" />
      <path d="M19.5 19.5 25 25" stroke={`url(#${id})`} strokeWidth="3.2" strokeLinecap="round" />
      <path d="M11 13.4h8" stroke="#4C8DFF" strokeWidth="1.9" strokeLinecap="round" />
      <path d="M11 17.2h8" stroke="#FF6258" strokeWidth="1.9" strokeLinecap="round" />
    </svg>
  )
}
export function Logo({ size = 30, tag }: { size?: number; tag?: string }) {
  return (
    <span className="inline-flex items-center gap-2.5">
      <LogoMark size={size} />
      <span className="text-[19px] font-extrabold tracking-tight leading-none">Quote<span className="grad-text">o</span></span>
      {tag && <span className="chip border-accent/50 text-accent bg-accent/10 tracking-widest">{tag}</span>}
    </span>
  )
}
