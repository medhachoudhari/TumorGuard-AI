import { Link, useNavigate } from 'react-router-dom';
import { PlusCircle } from 'lucide-react';
import { useBackend } from '../state/backend';
import { useCases } from '../state/cases';
import { Badge, CaseStatusBadge, EmptyState, KV, Panel, PageHeader, ResearchNotice, StatusDot } from '../components/ui';
import { connectionTone } from '../components/Shell';
import { dash, num, when } from '../lib/format';

const MODULES: { route: string; name: string; what: string }[] = [
  { route: '/predict/volume', name: 'Volume inference', what: 'Slice-by-slice 2D inference with optional MC Dropout; returns NIfTI outputs and all audit blocks' },
  { route: '/geometry/analyze', name: 'Geometry audit', what: 'Connected components, volume, shape and position of a binary mask' },
  { route: '/signal/analyze', name: 'Signal audit', what: 'Inside / ring / far-field intensity of a mask per modality' },
  { route: '/evaluate/ground-truth', name: 'Ground-truth evaluation', what: 'Per-case overlap and surface metrics against a reference mask (research use only)' },
  { route: '/audit/report', name: 'Audit report assembly', what: 'Evidence report from previously computed blocks' },
];

export default function Overview() {
  const nav = useNavigate();
  const { connection, health, model, routes, error, lastChecked, refresh } = useBackend();
  const { cases, setCurrent } = useCases();
  const st = connectionTone(connection);
  const done = cases.filter((c) => c.status === 'complete' && c.report?.audit_report);
  const activity = cases
    .flatMap((c) => [
      { at: c.createdAt, text: `Case ${c.id} created`, id: c.id },
      ...(c.analysedAt ? [{ at: c.analysedAt, text: `Analysis ${c.status === 'complete' ? 'completed' : 'finished'} for ${c.id}`, id: c.id }] : []),
      ...(c.status === 'failed' ? [{ at: c.updatedAt, text: `Analysis failed for ${c.id}`, id: c.id }] : []),
    ])
    .sort((a, b) => b.at.localeCompare(a.at)).slice(0, 8);

  return (
    <>
      <PageHeader title="Command centre" subtitle="Reliability evidence for brain-tumour MRI segmentation: geometry, signal and uncertainty audits of a single-model, binary whole-tumour prediction."
        actions={<button className="btn btn-primary" onClick={() => nav('/analysis/new')}><PlusCircle size={16} aria-hidden /> New analysis</button>} />
      <ResearchNotice />
      <div className="grid g-2">
        <Panel title="Backend and model" aside={<button className="btn btn-sm" onClick={refresh}>Re-check</button>}>
          <StatusDot tone={st.tone} label={st.label} />
          {connection === 'disconnected' && <p className="muted">{error}</p>}
          {connection === 'degraded' && <p className="muted">The server is up but reports no loaded model{health?.detail ? `: ${health.detail}` : ''}. Analysis requests will be refused until a checkpoint is available.</p>}
          {model && (
            <KV rows={[
              ['Architecture', model.architecture], ['Task', model.task], ['Input channels', model.input_channels.join(', ')],
              ['Parameters', num(model.parameter_count, 0)], ['MC Dropout rate', num(model.dropout_rate)],
              ['Checkpoint SHA-256', model.checkpoint_sha256_verified ? 'verified against expected value' : model.checkpoint_sha256 ? 'present, NOT verified' : dash],
            ]} />
          )}
          <p className="muted small">Last checked {lastChecked ? lastChecked.toLocaleTimeString() : dash}. Status is read from <code>/health</code> and <code>/model/info</code>; nothing is cached or assumed.</p>
        </Panel>
        <Panel title="Evidence modules">
          {!routes ? <p className="muted">Route list unavailable{connection === 'disconnected' ? ' while the backend is disconnected' : ''}.</p> : (
            <ul className="module-list">
              {MODULES.map((m) => {
                const up = routes.includes(m.route);
                return <li key={m.route}><div><strong>{m.name}</strong><span className="muted small">{m.what}</span></div><Badge tone={up ? 'ok' : 'bad'}>{up ? 'Route exposed' : 'Not exposed'}</Badge></li>;
              })}
            </ul>
          )}
          <p className="muted small">“Route exposed” means the server lists the endpoint in its OpenAPI document. It does not mean the module has been validated on real MRI data.</p>
        </Panel>
      </div>
      <div className="grid g-2">
        <Panel title="Recent research cases" aside={<Link to="/cases">All cases</Link>}>
          {!cases.length ? <EmptyState title="No cases yet" action={<Link className="btn btn-primary" to="/analysis/new">Create a case</Link>}>Create a research case, then upload FLAIR, T1ce and T2 volumes.</EmptyState> : (
            <table className="table"><thead><tr><th>Case</th><th>Status</th><th>Updated</th></tr></thead>
              <tbody>{cases.slice(0, 6).map((c) => (
                <tr key={c.id}><td><Link className="mono" to={c.status === 'complete' ? '/reports' : '/cases'} onClick={() => setCurrent(c.id)}>{c.id}</Link></td><td><CaseStatusBadge status={c.status} /></td><td>{when(c.updatedAt)}</td></tr>
              ))}</tbody></table>
          )}
        </Panel>
        <Panel title="Recent activity">
          {!activity.length ? <p className="muted">No activity recorded.</p> : <ul className="activity">{activity.map((a, i) => <li key={i}><span>{a.text}</span><time className="muted small">{when(a.at)}</time></li>)}</ul>}
        </Panel>
      </div>
      <Panel title="Latest audit summaries">
        {!done.length ? <p className="muted">No analysis available. Summaries appear here only after the backend returns an audit report for a case.</p> : (
          <table className="table"><thead><tr><th>Case</th><th>Observed evidence</th><th>Potential concerns</th><th>Unavailable evidence</th><th>Cross-source</th><th /></tr></thead>
            <tbody>{done.slice(0, 5).map((c) => {
              const k = c.report!.audit_report!.counts;
              return <tr key={c.id}><td className="mono">{c.id}</td><td>{k.observed_evidence}</td><td>{k.potential_concern}</td><td>{k.unavailable_evidence}</td><td>{k.cross_source_inconsistencies ?? 0}</td>
                <td><Link to="/reports" onClick={() => setCurrent(c.id)}>Open report</Link></td></tr>;
            })}</tbody></table>
        )}
        <p className="muted small">Counts are tallies of evidence items by category. They are not a score and do not rank a prediction as good or bad.</p>
      </Panel>
      <Panel title="Research system status">
        <ul className="plain">
          <li>The model segments <strong>one binary whole-tumour mask</strong> (label &gt; 0). It does not produce WT / TC / ET sub-regions.</li>
          <li>The orientation assumed for the model (LPS) {model ? 'is' : 'was'} <strong>not verified</strong> against real BraTS data.</li>
          <li>All audit thresholds are provisional measurement settings, not clinical values. Uncertainty is not calibrated.</li>
          <li>No performance metrics are shown in this application unless computed from a reference you upload.</li>
        </ul>
      </Panel>
    </>
  );
}
