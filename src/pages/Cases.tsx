import { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { Trash2 } from 'lucide-react';
import { useCases, CASE_ID_RE } from '../state/cases';
import { CaseStatusBadge, EmptyState, Note, Panel, PageHeader } from '../components/ui';
import { bytes, when } from '../lib/format';
import { MODALITIES, MODALITY_LABEL } from '../api/types';

export function suggestId(existing: string[]): string {
  const d = new Date();
  const stamp = `${d.getFullYear()}${String(d.getMonth() + 1).padStart(2, '0')}${String(d.getDate()).padStart(2, '0')}`;
  for (let n = 1; n < 1000; n++) { const id = `CASE-${stamp}-${String(n).padStart(3, '0')}`; if (!existing.includes(id)) return id; }
  return `CASE-${stamp}-${Date.now()}`;
}

export default function Cases() {
  const nav = useNavigate();
  const { cases, current, setCurrent, createCase, deleteCase, session } = useCases();
  const [id, setId] = useState('');
  const [err, setErr] = useState<string | null>(null);
  const create = () => { const e = createCase(id || suggestId(cases.map((c) => c.id))); setErr(e); if (!e) { setId(''); nav('/analysis/new'); } };
  return (
    <>
      <PageHeader title="MRI cases" subtitle="Research cases identified by an anonymised ID. Metadata and audit reports persist in this browser; MRI voxel data does not." />
      <Panel title="Create a research case">
        <form className="inline-form" onSubmit={(e) => { e.preventDefault(); create(); }}>
          <label>Anonymised case ID
            <input value={id} onChange={(e) => setId(e.target.value)} placeholder={suggestId(cases.map((c) => c.id))} maxLength={40} aria-invalid={!!err} aria-describedby="idhelp" />
          </label>
          <button className="btn btn-primary" type="submit">Create case</button>
        </form>
        <p id="idhelp" className="muted small">Leave blank to use the suggested ID. Allowed: letters, digits, “-”, “_” (pattern <code>{CASE_ID_RE.source}</code>). Do not use names, record numbers or dates of birth.</p>
        {err && <Note tone="bad">{err}</Note>}
      </Panel>
      <Panel title={`Cases (${cases.length})`}>
        {!cases.length ? <EmptyState title="No cases yet">Created cases appear here and are kept in this browser’s local storage.</EmptyState> : (
          <table className="table">
            <thead><tr><th>Case ID</th><th>Status</th><th>Modalities attached</th><th>Created</th><th>Analysed</th><th><span className="sr-only">Actions</span></th></tr></thead>
            <tbody>
              {cases.map((c) => {
                const live = session(c.id);
                return (
                  <tr key={c.id} className={current?.id === c.id ? 'row-current' : ''}>
                    <td><button className="link mono" onClick={() => setCurrent(c.id)} aria-pressed={current?.id === c.id}>{c.id}</button></td>
                    <td><CaseStatusBadge status={c.status} />{c.error && <div className="small bad-text">{c.error.message}</div>}</td>
                    <td className="small">{MODALITIES.filter((m) => c.files[m]).map((m) => <div key={m}>{MODALITY_LABEL[m]}: <span className="mono">{c.files[m]!.name}</span> ({bytes(c.files[m]!.size)})</div>)}
                      {!MODALITIES.some((m) => c.files[m]) && <span className="muted">none</span>}
                      {c.status === 'complete' && !live?.volumes.tumor_mask && <div className="muted">Voxel data not retained after reload; the viewer needs a new analysis.</div>}</td>
                    <td>{when(c.createdAt)}</td><td>{c.analysedAt ? when(c.analysedAt) : '—'}</td>
                    <td className="actions">
                      {c.status === 'complete' && <Link className="btn btn-sm" to="/reports" onClick={() => setCurrent(c.id)}>Report</Link>}
                      {c.status !== 'analysing' && <Link className="btn btn-sm" to="/analysis/new" onClick={() => setCurrent(c.id)}>{c.status === 'complete' ? 'Re-run' : 'Analyse'}</Link>}
                      <button className="btn btn-sm btn-danger" aria-label={`Delete case ${c.id}`} onClick={() => { if (window.confirm(`Delete case ${c.id} and its stored report from this browser?`)) deleteCase(c.id); }}><Trash2 size={14} aria-hidden /></button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </Panel>
    </>
  );
}
