import { useEffect, useMemo, useRef, useState } from 'react'
import { createChart, CandlestickSeries, HistogramSeries, ColorType, CrosshairMode, type IChartApi, type ISeriesApi, type UTCTimestamp } from 'lightweight-charts'
import clsx from 'clsx'
import { useNow, useCandles } from '../lib/hooks'
import { useMarket, useUi } from '../lib/store'
import { fmt, fmtTime } from '../lib/format'
import type { Candle } from '../lib/types'
import { Skel } from './ui'

const cssVar = (n: string) => `rgb(${getComputedStyle(document.documentElement).getPropertyValue('--' + n).trim().split(' ').join(',')})`
export function CandleChart({ symbol, tf, dp }: { symbol: string; tf: '5s' | '1m' | '5m' | '15m'; dp: number }) {
  const el = useRef<HTMLDivElement>(null)
  const chart = useRef<IChartApi | null>(null)
  const cs = useRef<ISeriesApi<'Candlestick'> | null>(null)
  const vs = useRef<ISeriesApi<'Histogram'> | null>(null)
  const loaded = useRef('')
  const theme = useUi((s) => s.theme)
  const { data, isLoading, isError } = useCandles(symbol, tf)
  const tick = useMarket((s) => s.ticks[symbol])
  const mid = tick?.quote.mid
  const mode = useMarket((s) => s.clock?.feed?.mode)

  useEffect(() => {
    if (!el.current) return
    const c = createChart(el.current, {
      autoSize: true, layout: { background: { type: ColorType.Solid, color: 'transparent' }, textColor: cssVar('muted'), fontFamily: 'JetBrains Mono, monospace', fontSize: 11, attributionLogo: false },
      grid: { vertLines: { color: cssVar('line').replace('rgb', 'rgba').replace(')', ',.25)') }, horzLines: { color: cssVar('line').replace('rgb', 'rgba').replace(')', ',.35)') } },
      crosshair: { mode: CrosshairMode.Normal }, rightPriceScale: { borderVisible: false, scaleMargins: { top: .08, bottom: .18 } }, timeScale: { borderVisible: false, timeVisible: true, secondsVisible: tf === '5s' },
    })
    cs.current = c.addSeries(CandlestickSeries, { upColor: cssVar('pos'), downColor: cssVar('neg'), wickUpColor: cssVar('pos'), wickDownColor: cssVar('neg'), borderVisible: false, priceFormat: { type: 'price', precision: dp, minMove: Math.pow(10, -dp) } })
    vs.current = c.addSeries(HistogramSeries, { priceFormat: { type: 'volume' }, priceScaleId: '', lastValueVisible: false, priceLineVisible: false })
    vs.current.priceScale().applyOptions({ scaleMargins: { top: .88, bottom: 0 } })
    chart.current = c; loaded.current = ''
    return () => { c.remove(); chart.current = null }
  }, [dp, tf, symbol, mode])
  useEffect(() => { // theme recolor
    if (!chart.current) return
    chart.current.applyOptions({ layout: { textColor: cssVar('muted') }, grid: { vertLines: { color: cssVar('line').replace('rgb', 'rgba').replace(')', ',.25)') }, horzLines: { color: cssVar('line').replace('rgb', 'rgba').replace(')', ',.35)') } } })
    cs.current?.applyOptions({ upColor: cssVar('pos'), downColor: cssVar('neg'), wickUpColor: cssVar('pos'), wickDownColor: cssVar('neg') })
  }, [theme])
  const toBar = (x: Candle) => ({ time: x.t as UTCTimestamp, open: x.o, high: x.h, low: x.l, close: x.c })
  const toVol = (x: Candle) => ({ time: x.t as UTCTimestamp, value: x.v, color: (x.c >= x.o ? cssVar('pos') : cssVar('neg')).replace('rgb', 'rgba').replace(')', ',.35)') })
  const lastT = useRef(0)
  const full = (d: Candle[]) => { cs.current!.setData(d.map(toBar)); vs.current!.setData(d.map(toVol)); lastT.current = d.length ? d[d.length - 1].t : 0 }
  useEffect(() => {
    if (!data || !cs.current || !vs.current) return
    const key = symbol + tf
    try {
      if (loaded.current !== key || !lastT.current || !data.length) { full(data); chart.current?.timeScale().fitContent(); loaded.current = key }
      else if (data.length && data[data.length - 1].t < lastT.current) { full(data) } // replay restarted / jumped back
      else { data.slice(-3).filter((x) => x.t >= lastT.current - 0).forEach((x) => { cs.current!.update(toBar(x)); vs.current!.update(toVol(x)); lastT.current = Math.max(lastT.current, x.t) }) }
    } catch { full(data) }
  }, [data, symbol, tf, dp, mode]) // eslint-disable-line
  useEffect(() => { // live mid into the open candle
    if (!mid || !data?.length || loaded.current !== symbol + tf) return
    const l = data[data.length - 1]; const p = parseFloat(mid)
    const seconds = { '5s': 5, '1m': 60, '5m': 300, '15m': 900 }[tf]
    if (l.t < lastT.current || !tick?.market_ts_ms || Math.floor(tick.market_ts_ms / 1000 / seconds) * seconds !== l.t) return
    try { cs.current?.update({ time: l.t as UTCTimestamp, open: l.o, high: Math.max(l.h, p), low: Math.min(l.l, p), close: p }) } catch { /* ignore */ }
  }, [mid]) // eslint-disable-line
  return (
    <div className="relative h-full w-full tv-lite">
      <div ref={el} className="absolute inset-0" role="img" aria-label={`${symbol} ${tf} candlestick chart. Use Show as table for a text alternative.`} />
      {isLoading && <Skel className="absolute inset-3" />}
      {!isLoading && !data?.length && <div className="absolute inset-0 grid place-items-center text-sm text-muted" role="status">
        {isError ? 'Unable to load candles. Retrying…' : mode === 'live' ? `Waiting for ${symbol} market data…` : `No ${symbol} candles in this session.`}
      </div>}
    </div>
  )
}
export function CandleTable({ symbol, tf, dp }: { symbol: string; tf: string; dp: number }) {
  const { data } = useCandles(symbol, tf)
  const rows = useMemo(() => (data ?? []).slice(-20).reverse(), [data])
  return (
    <div className="h-full overflow-auto">
      <table className="w-full text-sm"><caption className="sr-only">Last 20 candles</caption>
        <thead className="sticky top-0 bg-surface"><tr><th className="th">Replay time (UTC)</th><th className="th text-right">Open</th><th className="th text-right">High</th><th className="th text-right">Low</th><th className="th text-right">Close</th><th className="th text-right">Volume</th></tr></thead>
        <tbody>{rows.map((c) => <tr key={c.t} className="border-t border-line/50 num"><td className="td">{fmtTime(c.t * 1000, false)}</td><td className="td text-right">{fmt(c.o, dp)}</td><td className="td text-right">{fmt(c.h, dp)}</td><td className="td text-right">{fmt(c.l, dp)}</td><td className="td text-right">{fmt(c.c, dp)}</td><td className="td text-right">{fmt(c.v, 2)}</td></tr>)}</tbody>
      </table>
    </div>
  )
}
