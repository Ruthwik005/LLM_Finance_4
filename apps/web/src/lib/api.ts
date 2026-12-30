import { useAuth, toast } from './store'

export const MOCK = import.meta.env.VITE_MOCK === '1'
export class ApiError extends Error {
  constructor(public code: string, message: string, public status: number, public requestId?: string) { super(message) }
}
type Method = 'GET' | 'POST' | 'PUT' | 'DELETE'
export async function api<T = unknown>(method: Method, path: string, body?: unknown, headers: Record<string, string> = {}): Promise<T> {
  if (MOCK) {
    try { const { mockHandle } = await import('./mock'); return (await mockHandle(method, path, body, headers)) as T } catch (e: any) {
      if (e && e.code && e.status) { if (e.status === 401 && !path.startsWith('/auth/')) useAuth.getState().clear(); throw new ApiError(e.code, e.message, e.status, 'req-mock') }
      throw e
    }
  }
  const h: Record<string, string> = { Accept: 'application/json', ...headers }
  if (body !== undefined) h['Content-Type'] = 'application/json'
  if (method !== 'GET') { const t = useAuth.getState().csrf; if (t) h['X-CSRF-Token'] = t }
  let res: Response
  try {
    res = await fetch('/api' + path, { method, headers: h, credentials: 'same-origin', body: body !== undefined ? JSON.stringify(body) : undefined })
  } catch {
    throw new ApiError('NETWORK', 'Cannot reach the server. Check your connection.', 0)
  }
  if (res.status === 204) return undefined as T
  let data: any = null
  try { data = await res.json() } catch { /* empty */ }
  if (!res.ok) {
    const e = data?.error ?? {}
    if (res.status === 401 && !path.startsWith('/auth/')) { if (useAuth.getState().user) toast('info', 'Session ended', 'Please log in again.'); useAuth.getState().clear() }
    throw new ApiError(e.code ?? 'HTTP_' + res.status, e.message ?? res.statusText, res.status, e.request_id)
  }
  return data as T
}
export const get = <T,>(p: string) => api<T>('GET', p)
export const post = <T,>(p: string, b?: unknown, h?: Record<string, string>) => api<T>('POST', p, b ?? {}, h)
export const put = <T,>(p: string, b?: unknown) => api<T>('PUT', p, b ?? {})
export const del = <T,>(p: string) => api<T>('DELETE', p)
export const qs = (o: Record<string, string | number | boolean | undefined | null>) => {
  const p = Object.entries(o).filter(([, v]) => v !== undefined && v !== null && v !== '').map(([k, v]) => `${k}=${encodeURIComponent(String(v))}`)
  return p.length ? '?' + p.join('&') : ''
}
