import React from 'react'
import { useLocation } from 'react-router-dom'
import { AlertTriangle } from 'lucide-react'

class B extends React.Component<{ children: React.ReactNode }, { err: Error | null }> {
  state = { err: null as Error | null }
  static getDerivedStateFromError(err: Error) { return { err } }
  render() {
    if (!this.state.err) return this.props.children
    return (
      <div className="card mx-auto mt-10 max-w-md p-6 text-center" role="alert">
        <AlertTriangle className="mx-auto mb-3 text-warn" />
        <h2 className="text-lg font-bold">This screen hit a problem</h2>
        <p className="mt-1 text-sm text-muted">{this.state.err.message}</p>
        <button className="btn-primary mt-4 h-10" onClick={() => this.setState({ err: null })}>Try again</button>
      </div>
    )
  }
}
/** Error boundary that resets whenever the route changes, so one broken screen never blanks the whole app. */
export function RouteBoundary({ children }: { children: React.ReactNode }) {
  const { pathname } = useLocation()
  return <B key={pathname}>{children}</B>
}
