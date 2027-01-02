import { create } from 'zustand'
import type { Snapshot, Clock, User } from './types'

export const useAuth = create<{ user: User | null; csrf: string | null; ready: boolean; set: (u: User | null, c: string | null) => void; clear: () => void; setReady: () => void }>((set) => ({
  user: null, csrf: null, ready: false,
  set: (user, csrf) => set({ user, csrf, ready: true }),
  clear: () => set({ user: null, csrf: null, ready: true }),
  setReady: () => set({ ready: true }),
}))

export type Conn = 'connecting' | 'live' | 'stale' | 'offline'
interface MarketState {
  ticks: Record<string, Snapshot>
  prev: Record<string, string>
  hist: Record<string, number[]>
  clock: Clock | null
  conn: Conn
  lastMsg: number
  pushTick: (s: Snapshot) => void
  seedHist: (sym: string, mids: number[]) => void
  setClock: (c: Clock) => void
  setConn: (c: Conn) => void
  beat: () => void
}
export const useMarket = create<MarketState>((set, get) => ({
  ticks: {}, prev: {}, hist: {}, clock: null, conn: 'connecting', lastMsg: Date.now(),
  pushTick: (s) => {
    const cur = get().ticks[s.symbol]
    const h = (get().hist[s.symbol] ?? []).slice(-119)
    if (s.quote.mid != null) h.push(parseFloat(s.quote.mid))
    set({ ticks: { ...get().ticks, [s.symbol]: s }, prev: cur ? { ...get().prev, [s.symbol]: cur.ltp } : get().prev, hist: { ...get().hist, [s.symbol]: h }, lastMsg: Date.now() })
  },
  seedHist: (sym, mids) => { const cur = get().hist[sym] ?? []; if (cur.length < 30) set({ hist: { ...get().hist, [sym]: [...mids, ...cur] } }) },
  setClock: (clock) => set({ clock, lastMsg: Date.now() }),
  setConn: (conn) => set({ conn }),
  beat: () => set({ lastMsg: Date.now() }),
}))

export interface Toast { id: number; kind: 'success' | 'error' | 'info' | 'warn'; title: string; body?: string; sticky?: boolean }
let tid = 1
export const useToasts = create<{ items: Toast[]; push: (t: Omit<Toast, 'id'>) => void; dismiss: (id: number) => void }>((set, get) => ({
  items: [],
  push: (t) => {
    const id = tid++
    set({ items: [...get().items.slice(-3), { ...t, id }] })
    if (!t.sticky) setTimeout(() => get().dismiss(id), t.kind === 'error' ? 9000 : 6000)
  },
  dismiss: (id) => set({ items: get().items.filter((x) => x.id !== id) }),
}))
export const toast = (kind: Toast['kind'], title: string, body?: string, sticky?: boolean) => useToasts.getState().push({ kind, title, body, sticky })

type Theme = 'dark' | 'light'
const initTheme = (): Theme => (localStorage.getItem('quoteo-theme') as Theme) || 'dark'
export const useUi = create<{
  theme: Theme; toggleTheme: () => void
  palette: boolean; setPalette: (b: boolean) => void
  help: boolean; setHelp: (b: boolean) => void
  tour: boolean; setTour: (b: boolean) => void
  ticket: { open: boolean; side: 'BUY' | 'SELL' }; openTicket: (side: 'BUY' | 'SELL') => void; closeTicket: () => void
  shortcuts: boolean; setShortcuts: (b: boolean) => void
}>((set, get) => ({
  theme: initTheme(),
  toggleTheme: () => { const t = get().theme === 'dark' ? 'light' : 'dark'; localStorage.setItem('quoteo-theme', t); document.documentElement.dataset.theme = t; set({ theme: t }) },
  palette: false, setPalette: (palette) => set({ palette }),
  help: false, setHelp: (help) => set({ help }),
  tour: false, setTour: (tour) => set({ tour }),
  ticket: { open: false, side: 'BUY' },
  openTicket: (side) => set({ ticket: { open: true, side } }),
  closeTicket: () => set({ ticket: { ...get().ticket, open: false } }),
  shortcuts: localStorage.getItem('quoteo-shortcuts') !== 'off',
  setShortcuts: (b) => { localStorage.setItem('quoteo-shortcuts', b ? 'on' : 'off'); set({ shortcuts: b }) },
}))
