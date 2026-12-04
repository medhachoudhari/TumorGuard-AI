import { Component, type ErrorInfo, type ReactNode } from 'react';
import { XCircle } from 'lucide-react';

/** Contains a render failure to the page it happened on: the navigation stays usable and the message is shown, instead of a blank screen. */
export class ErrorBoundary extends Component<{ children: ReactNode }, { error: Error | null }> {
  state = { error: null as Error | null };
  static getDerivedStateFromError(error: Error) { return { error }; }
  componentDidCatch(error: Error, info: ErrorInfo) { console.error('Page render failed:', error, info.componentStack); }
  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div className="error-state" role="alert">
        <XCircle size={18} aria-hidden />
        <div>
          <strong>This page could not be displayed.</strong>
          <p>{this.state.error.message}</p>
          <p className="muted small">Nothing was changed or lost: your cases and files are untouched. Use the navigation to go to another page, or retry.</p>
          <button type="button" className="btn" onClick={() => this.setState({ error: null })}>Retry</button>
        </div>
      </div>
    );
  }
}
