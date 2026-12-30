import React from 'react'
import ReactDOM from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import App from './App'
import './index.css'

class Boundary extends React.Component<{ children: React.ReactNode }, { err: Error | null }> {
  state = { err: null as Error | null }
  static getDerivedStateFromError(err: Error) { return { err } }
  render() {
    if (!this.state.err) return this.props.children
    return <div style={{ padding: 32, fontFamily: 'Inter, sans-serif', color: '#e8ebf3' }}><h1>Something went wrong</h1><p style={{ opacity: .7 }}>{this.state.err.message}</p><button onClick={() => location.reload()} style={{ padding: '8px 16px', borderRadius: 10 }}>Reload</button></div>
  }
}
const qc = new QueryClient({ defaultOptions: { queries: { retry: 1, refetchOnWindowFocus: false, staleTime: 2000 } } })
ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode><Boundary><QueryClientProvider client={qc}><BrowserRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}><App /></BrowserRouter></QueryClientProvider></Boundary></React.StrictMode>,
)
