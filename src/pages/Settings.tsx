import { API_BASE } from '../api/client';
import { useBackend } from '../state/backend';
import { useCases } from '../state/cases';
import { KV, Note, PageHeader, Panel, StatusDot } from '../components/ui';
import { connectionTone } from '../components/Shell';
import { bytes, dash } from '../lib/format';

export default function SettingsPage() {
  const { connection, error, lastChecked, refresh } = useBackend();
  const { cases, clearAll, storageWarning } = useCases();
  const used = (() => { try { return new Blob([localStorage.getItem('tumorguard.cases.v1') ?? '']).size; } catch { return 0; } })();
  const st = connectionTone(connection);
  return (
    <>
      <PageHeader title="Settings" subtitle="Connection and local data. There is no user account system." />
      <Panel title="Backend connection" aside={<button className="btn btn-sm" onClick={refresh}>Re-check</button>}>
        <KV rows={[['API base URL', API_BASE], ['Configured by', 'VITE_API_BASE_URL (build time); default “/api” via the Vite dev/preview proxy'], ['Proxy target', 'VITE_BACKEND_PROXY_TARGET (default http://127.0.0.1:8000)'], ['Last checked', lastChecked ? lastChecked.toLocaleTimeString() : dash]]} />
        <StatusDot tone={st.tone} label={st.label} />{error && connection !== 'connected' && <p className="muted small">{error}</p>}
        <p className="muted small">The backend ships without CORS middleware. Using an absolute URL for a different origin requires enabling CORS on the server; the default proxy avoids that.</p>
      </Panel>
      <Panel title="Local data">
        <KV rows={[['Stored cases', cases.length], ['Case list size in browser storage', bytes(used)]]} />
        <p className="muted small">Case metadata and returned reports are kept in this browser’s local storage. MRI volumes, masks and uncertainty maps are held in memory only and are lost when the tab closes. Nothing is sent anywhere except to the configured backend.</p>
        {storageWarning && <Note tone="warn">{storageWarning}</Note>}
        <button className="btn btn-danger" disabled={!cases.length} onClick={() => { if (window.confirm('Delete all stored cases and reports from this browser?')) clearAll(); }}>Delete all stored cases</button>
      </Panel>
    </>
  );
}
