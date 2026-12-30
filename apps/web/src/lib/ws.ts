import { MOCK } from './api'

export interface WsMsg { channel?: string; seq?: number; type: string; ts_ms?: number; data?: any }
/** Opens a contract WebSocket (or the mock stream). Returns a close function. */
export function connectWs(path: string, onMsg: (m: WsMsg) => void, onState?: (s: 'open' | 'closed') => void): () => void {
  if (MOCK) {
    const channel = path.includes('/market') ? 'market' : path.includes('/admin') ? 'admin' : 'user'
    onState?.('open')
    let off: (() => void) | undefined; let dead = false
    import('./mock').then((m) => { if (!dead) off = m.mockSubscribe(channel, onMsg) })
    return () => { dead = true; off?.() }
  }
  let ws: WebSocket | null = null
  let stop = false
  let tries = 0
  let timer: ReturnType<typeof setTimeout> | undefined
  let was = false
  const open = () => {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws'
    ws = new WebSocket(`${proto}://${location.host}/api${path}`)
    ws.onopen = () => { tries = 0; onState?.('open'); if (was) onMsg({ type: 'resync' }); was = true }
    ws.onmessage = (e) => { try { onMsg(JSON.parse(e.data)) } catch { /* ignore */ } }
    ws.onclose = () => { onState?.('closed'); if (!stop) timer = setTimeout(open, Math.min(8000, 500 * 2 ** tries++)) }
    ws.onerror = () => ws?.close()
  }
  open()
  return () => { stop = true; if (timer) clearTimeout(timer); ws?.close() }
}
