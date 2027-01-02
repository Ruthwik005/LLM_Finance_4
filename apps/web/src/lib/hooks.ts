import { useEffect, useRef } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { get, qs, ApiError } from './api'
import { connectWs } from './ws'
import { useMarket, toast } from './store'
import type { Instrument, Snapshot, Clock, Funds, Holdings, Order, Candle } from './types'
import { fmt, reasonText } from './format'

export const useInstruments = () => useQuery({ queryKey: ['instruments'], queryFn: () => get<Instrument[]>('/instruments'), staleTime: 5 * 60_000 })
export const useFunds = () => useQuery({ queryKey: ['funds'], queryFn: () => get<Funds>('/funds'), refetchInterval: 15_000 })
export const useHoldings = () => useQuery({ queryKey: ['holdings'], queryFn: () => get<Holdings>('/holdings'), refetchInterval: 8_000 })
export const useWatchlist = () => useQuery({ queryKey: ['watchlist'], queryFn: () => get<{ symbols: string[] }>('/watchlist') })
export const useSnapshotQ = (sym: string) => useQuery({ queryKey: ['market', sym], queryFn: () => get<Snapshot>(`/market/${sym}`), staleTime: 10_000 })
export function useLive(sym: string): Snapshot | undefined {
  const t = useMarket((s) => s.ticks[sym])
  const q = useSnapshotQ(sym)
  return t ?? q.data
}
export const normCandles = (c: any[]): Candle[] => (c ?? []).map((x) => ({ t: Number(x.t), o: Number(x.o), h: Number(x.h), l: Number(x.l), c: Number(x.c), v: Number(x.v) })).filter((x) => isFinite(x.t) && isFinite(x.o) && isFinite(x.c))
export function useCandles(sym: string, tf: string) {
  const mode = useMarket((s) => s.clock?.feed?.mode)
  return useQuery({ queryKey: ['candles', mode, sym, tf], queryFn: async () => normCandles(await get<any[]>(`/market/${sym}/candles${qs({ tf, limit: 300 })}`)), refetchInterval: tf === '5s' ? 1500 : 4000 })
}
export const errMsg = (e: unknown) => (e instanceof ApiError ? reasonText(e.code, e.message) || e.message : e instanceof Error ? e.message : 'Something went wrong')

/** Market WebSocket: ticks + clock + connection health. Mount once inside the trader shell. */
export function useMarketFeed() {
  const qc = useQueryClient()
  const { data: instruments } = useInstruments()
  const syms = (instruments ?? []).map((i) => i.symbol).join(',')
  useEffect(() => {
    if (!syms) return
    const st = useMarket.getState()
    const loadSnapshots = () => {
      syms.split(',').forEach((s) => get<Snapshot>(`/market/${s}`).then(st.pushTick).catch(() => {}))
      get<Clock>('/replay/clock').then(st.setClock).catch(() => {})
    }
    loadSnapshots()
    syms.split(',').forEach((s) => get<any[]>(`/market/${s}/candles${qs({ tf: '1m', limit: 60 })}`).then((c) => st.seedHist(s, normCandles(c).map((x) => x.c))).catch(() => {}))
    const close = connectWs(`/ws/market?symbols=${syms}`, (m) => {
      if (m.type === 'tick') st.pushTick(m.data)
      else if (m.type === 'clock') st.setClock(m.data)
      else if (m.type === 'hb' || m.type === 'status') st.beat()
      else if (m.type === 'resync') { useMarket.setState({ ticks: {}, hist: {}, prev: {} }); loadSnapshots(); qc.invalidateQueries() }
      st.setConn('live')
    }, (s) => st.setConn(s === 'open' ? 'live' : 'offline'))
    const iv = setInterval(() => { const x = useMarket.getState(); if (x.conn === 'live' && Date.now() - x.lastMsg > 3500) x.setConn('stale'); else if (x.conn === 'stale' && Date.now() - x.lastMsg < 3000) x.setConn('live') }, 1000)
    return () => { close(); clearInterval(iv) }
  }, [syms, qc])
}
export const submitted = new Set<string>()
const resting = new Set<string>()
export function useUserFeed() {
  const qc = useQueryClient()
  useEffect(() => connectWs('/ws/user', (m) => {
    if (m.type === 'order_update' || m.type === 'fill' || m.type === 'resync') {
      qc.invalidateQueries({ queryKey: ['orders'] }); qc.invalidateQueries({ queryKey: ['holdings'] }); qc.invalidateQueries({ queryKey: ['funds'] })
      const o = m.data as Order
      if (m.type === 'order_update' && o?.status === 'open') resting.add(o.id)
      if (m.type === 'order_update' && o && resting.has(o.id) && !submitted.has(o.id)) {
        if (o.status === 'filled' || o.status === 'partly_filled') { submitted.add(o.id); toast('success', `${o.side === 'BUY' ? 'Bought' : 'Sold'} ${fmt(o.filled_qty, 2)} ${o.symbol}`, `Your limit order filled at ${fmt(o.avg_price, 2)} avg.`) }
      }
    } else if (m.type === 'funds') qc.setQueryData(['funds'], m.data)
  }), [qc])
}
/** Re-renders every `ms` and returns Date.now() */
import { useState } from 'react'
export function useNow(ms = 250) { const [n, set] = useState(Date.now()); useEffect(() => { const i = setInterval(() => set(Date.now()), ms); return () => clearInterval(i) }, [ms]); return n }
export function usePrev<T>(v: T) { const r = useRef<T>(v); const p = r.current; useEffect(() => { r.current = v }, [v]); return p }
export function useMedia(q: string) { const [m, set] = useState(() => matchMedia(q).matches); useEffect(() => { const l = matchMedia(q); const f = () => set(l.matches); l.addEventListener('change', f); return () => l.removeEventListener('change', f) }, [q]); return m }
