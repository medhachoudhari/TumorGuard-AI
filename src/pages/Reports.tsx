import { useState } from 'react';
import { Download, Printer, RefreshCw } from 'lucide-react';
import { buildAuditReport } from '../api/client';
import type { AuditReport, AuditWarning, VolumeReport } from '../api/types';
import { CaseGate, CATEGORY, ErrorState, KV, Loading, Metric, MetricGrid, Note, Panel, WarningList } from '../components/ui';
import { MODALITY_LABEL, MODALITIES } from '../api/types';
import { dash, humanize, num, when } from '../lib/format';
import type { CaseRecord } from '../state/cases';

function download(name: string, obj: unknown) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(obj, null, 2)], { type: 'application/json' }));
  const a = document.createElement('a'); a.href = url; a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
}
const statusText = (s: string) => (s === 'available' ? 'available' : humanize(s));

function SectionSummary({ status, summary }: { status: string; summary: Record<string, unknown> }) {
  const rows = Object.entries(summary).filter(([, v]) => v === null || ['number', 'string', 'boolean'].includes(typeof v)).map(([k, v]): [string, string] => [humanize(k), typeof v === 'number' ? num(v, 4) : v === null ? dash : String(v)]);
  return <><p className="small">Evidence status: <strong>{statusText(status)}</strong></p>{rows.length ? <KV rows={rows} /> : <p className="muted small">No summary measurements.</p>}</>;
}

export function ReportView({ c, r, rep }: { c: Pick<CaseRecord, 'id' | 'files' | 'analysedAt'>; r: VolumeReport; rep: AuditReport }) {
  const all: AuditWarning[] = [...rep.input_validation.observations, ...rep.geometry.observations, ...rep.mri_signal.observations, ...rep.uncertainty.observations, ...rep.inconsistencies, ...rep.missing_evidence];
  const by = (cat: AuditWarning['category']) => all.filter((w) => w.category === cat);
  const concerns = [...by('potential_concern')];
  const geomVol = r.geometry_audit?.summary.total_volume_cm3;
  const ids = new Set(all.map((w) => w.id));
  const review = rep.review_considerations.filter((x) => x.related_warning_ids.every((id) => ids.has(id)));
  return (
    <article className="report">
      <Note>{rep.disclaimer}</Note>
      <Panel title="1 · Case information">
        <KV rows={[
          ['Case ID', c.id], ['Analysed', when(c.analysedAt)],
          ...MODALITIES.map((m): [string, string] => [`${MODALITY_LABEL[m]} file`, c.files[m]?.name ?? (rep.available_modalities.provided.includes(m) ? 'provided' : 'missing')]),
          ['Grid (voxels)', r.geometry.shape.join(' × ')], ['Voxel size (mm)', r.geometry.voxel_sizes_mm.map((x) => x.toFixed(2)).join(' × ')],
          ['Source orientation', r.geometry.source_axcodes.join('')], ['Model orientation assumed', `${r.metadata.preprocessing.model_orientation} (${r.metadata.preprocessing.model_orientation_verified ? 'verified' : 'unverified'})`],
          ['Checkpoint SHA-256', r.metadata.model.checkpoint_sha256 ? `${r.metadata.model.checkpoint_sha256.slice(0, 16)}… (${r.metadata.model.checkpoint_sha256_verified ? 'verified' : 'not verified'})` : dash],
        ]} />
        {r.findings.length > 0 && <><h3 className="sub">Processing findings</h3><ul className="plain">{r.findings.map((f, i) => <li key={i}><code>{f.code}</code> {f.message}</li>)}</ul></>}
      </Panel>
      <Panel title="2 · Prediction summary">
        <MetricGrid>
          <Metric label="Predicted voxels" value={num(r.summary.mask_voxels, 0)} />
          {geomVol !== undefined && <Metric label="Predicted volume" value={num(geomVol, 2)} unit="cm³" />}
          <Metric label="Slices processed" value={`${r.summary.processed_slice_count} / ${r.slices.n_axial_slices}`} />
          <Metric label="MC Dropout" value={r.summary.mc_dropout_enabled ? `${r.metadata.inference.num_passes} passes` : 'off'} />
        </MetricGrid>
        <p className="muted small">Output: one binary whole-tumour mask from a 2D model applied slice by slice. No sub-region labels, grade or diagnosis are produced. {rep.scoring_policy}</p>
        <MetricGrid>{(['observed_evidence', 'potential_concern', 'unavailable_evidence'] as const).map((k) => <Metric key={k} label={CATEGORY[k].label} value={rep.counts[k]} hint="tally of items" />)}</MetricGrid>
      </Panel>
      <Panel title="3 · Geometry evidence"><SectionSummary status={rep.geometry.status} summary={rep.geometry.summary} /></Panel>
      <Panel title="4 · MRI signal evidence"><SectionSummary status={rep.mri_signal.status} summary={rep.mri_signal.summary} /></Panel>
      <Panel title="5 · Uncertainty evidence"><SectionSummary status={rep.uncertainty.status} summary={rep.uncertainty.summary} />
        <p className="muted small">Uncertainty values are raw and uncalibrated; they are not probabilities of error.</p></Panel>
      <Panel title={`6 · Observed warnings and evidence (${by('observed_evidence').length})`}><WarningList items={by('observed_evidence')} empty="No observed-evidence items." /></Panel>
      <Panel title={`7 · Potential concerns (${concerns.length})`}>
        <WarningList items={concerns} empty="No potential concerns were triggered under the provisional thresholds. This does not show that the prediction is correct." />
        {rep.inconsistencies.length > 0 && <p className="muted small">Cross-source items combine observations from different analyses under provisional rules. They are tallies of co-occurring observations, not a score.</p>}
      </Panel>
      <Panel title={`8 · Missing evidence (${by('unavailable_evidence').length})`}><WarningList items={by('unavailable_evidence')} empty="None listed." /></Panel>
      <Panel title="9 · Limitations"><ul className="plain">{rep.limitations.map((l, i) => <li key={i}>{l}</li>)}</ul></Panel>
      <Panel title="10 · Considerations for specialist review">
        {review.length ? <ul className="plain">{review.map((x) => <li key={x.id}>{x.text} <code className="wid">{x.related_warning_ids.join(', ')}</code></li>)}</ul> : <p className="muted">The backend supplied no review considerations for this case.</p>}
        <p className="muted small">These are the backend’s suggestions for manual review linked to specific evidence. They do not replace specialist interpretation and are not a determination about the prediction.</p>
      </Panel>
      <Panel title="Provenance"><details><summary>Configuration and thresholds used</summary><pre className="json">{JSON.stringify(rep.provenance, null, 1)}</pre></details></Panel>
    </article>
  );
}

function Rebuild({ r, rep }: { r: VolumeReport; rep: AuditReport }) {
  const [st, setSt] = useState<{ busy: boolean; error: unknown; out: AuditReport | null }>({ busy: false, error: null, out: null });
  const run = async () => {
    setSt({ busy: true, error: null, out: null });
    try { setSt({ busy: false, error: null, out: await buildAuditReport({ findings: r.findings, geometry_audit: r.geometry_audit, signal_audit: r.signal_audit, uncertainty_audit: r.uncertainty_audit, stability: r.stability }) }); }
    catch (e) { setSt({ busy: false, error: e, out: null }); }
  };
  const same = st.out && JSON.stringify(st.out.counts) === JSON.stringify(rep.counts);
  return (
    <Panel title="Rebuild from stored evidence" aside={<code className="small">POST /audit/report</code>}>
      <p className="muted small">Sends this case’s stored evidence blocks to the backend, which assembles a report without recomputing any analysis. Useful to confirm the report is derived only from the blocks shown in the labs.</p>
      <button className="btn" onClick={run} disabled={st.busy}><RefreshCw size={14} aria-hidden /> Rebuild report</button>
      {st.busy && <Loading label="Assembling" />}
      {st.error ? <ErrorState error={st.error} title="Could not rebuild the report" /> : null}
      {st.out && <Note tone={same ? 'info' : 'warn'}>{same ? 'The rebuilt report has the same evidence counts as the stored report.' : 'The rebuilt report differs in its evidence counts from the stored report (the stored report also includes processing context that the blocks alone do not carry).'}</Note>}
    </Panel>
  );
}

export default function Reports() {
  return (
    <CaseGate title="Audit reports" subtitle="Evidence-linked report assembled by the backend. Observed evidence, potential concerns and unavailable evidence are kept separate.">
      {(c) => {
        const rep = c.report.audit_report;
        if (!rep) return <Panel><p className="muted">This case’s response carried no audit report (it was disabled or failed). Findings: {c.report.findings.map((f) => f.code).join(', ') || 'none'}.</p></Panel>;
        return (
          <>
            <div className="report-actions no-print">
              <button className="btn" onClick={() => download(`${c.id}_audit_report.json`, rep)}><Download size={14} aria-hidden /> Download audit report (JSON)</button>
              <button className="btn" onClick={() => download(`${c.id}_full_report.json`, c.report)}><Download size={14} aria-hidden /> Download full analysis (JSON)</button>
              <button className="btn" onClick={() => window.print()}><Printer size={14} aria-hidden /> Print / save as PDF</button>
            </div>
            <ReportView c={c} r={c.report} rep={rep} />
            <div className="no-print"><Rebuild r={c.report} rep={rep} /></div>
          </>
        );
      }}
    </CaseGate>
  );
}
