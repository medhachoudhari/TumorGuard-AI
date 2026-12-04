import { useEffect, useMemo, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { CheckCircle2, Play, XCircle } from 'lucide-react';
import { MODALITIES, MODALITY_LABEL, type AnalysisOptions, type Modality } from '../api/types';
import { useBackend } from '../state/backend';
import { CASE_ID_RE, DEFAULT_OPTIONS, useCases } from '../state/cases';
import { compatibility, validateFile, type FileValidation } from '../lib/niftiHeader';
import { CaseSelector, ErrorState, FileSlot, Note, PageHeader, Panel, ProgressBar, ResearchNotice, StatusDot } from '../components/ui';
import { bytes } from '../lib/format';
import { suggestId } from './Cases';

/** Time hints come from the CPU measurements in BACKEND.md (4 cores, 240×240×155): ≈5 s for the deterministic pass and ≈65 s
 *  for 10 MC passes, i.e. roughly 6 s per pass; the 2- and 5-pass figures are interpolated from that, not measured separately.
 *  They are indications only; your machine will differ. */
const PRESETS: { label: string; passes: number; hint: string }[] = [
  { label: 'Fast', passes: 0, hint: '≈ 5 s · no uncertainty' },
  { label: 'Quick Audit', passes: 2, hint: '≈ 15–20 s · 2 passes, limited uncertainty' },
  { label: 'Balanced', passes: 5, hint: '≈ 35 s · 5 passes' },
  { label: 'Standard', passes: 10, hint: '≈ 65 s · 10 passes' },
];

const HINTS: Record<Modality, string> = { flair: 'Fluid-attenuated inversion recovery', t1ce: 'T1-weighted, contrast-enhanced', t2: 'T2-weighted' };

export default function NewAnalysis() {
  const nav = useNavigate();
  const { connection, health } = useBackend();
  const { cases, current, createCase, attachFiles, runAnalysis, cancelAnalysis, jobs, session } = useCases();
  const [newId, setNewId] = useState('');
  const [idErr, setIdErr] = useState<string | null>(null);
  const [files, setFiles] = useState<Partial<Record<Modality, File>>>({});
  const [checks, setChecks] = useState<Partial<Record<Modality, FileValidation>>>({});
  const [opts, setOpts] = useState<AnalysisOptions>(DEFAULT_OPTIONS);
  const [override, setOverride] = useState(false);
  const [, tick] = useState(0);

  // restore files already attached to the selected case in this session
  useEffect(() => { setFiles(current ? session(current.id)?.files ?? {} : {}); if (current) setOpts(current.options); }, [current?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  // advisory pre-check of each file header (backend validation remains authoritative)
  useEffect(() => {
    let live = true;
    (async () => {
      const next: Partial<Record<Modality, FileValidation>> = {};
      for (const m of MODALITIES) if (files[m]) next[m] = await validateFile(files[m]!);
      if (live) setChecks(next);
    })();
    return () => { live = false; };
  }, [files]);

  const job = current ? jobs[current.id] : undefined;
  useEffect(() => { if (!job) return; const t = setInterval(() => tick((x) => x + 1), 1000); return () => clearInterval(t); }, [job]);

  const compat = useMemo(() => compatibility(checks), [checks]);
  const allPresent = MODALITIES.every((m) => files[m]);
  const allChecked = MODALITIES.every((m) => checks[m]);
  const fileOk = MODALITIES.every((m) => checks[m]?.ok);
  const passesOk = opts.numPasses === 0 || (Number.isInteger(opts.numPasses) && opts.numPasses >= 2 && opts.numPasses <= 50);
  const stabOk = opts.stabilityRuns === 0 || (opts.numPasses >= 2 && opts.stabilityRuns >= 2 && opts.stabilityRuns <= 5);
  const backendReady = connection === 'connected';
  const blockers: string[] = [];
  if (!current) blockers.push('Create or select a case.');
  if (!allPresent) blockers.push('Attach FLAIR, T1ce and T2.');
  else if (!allChecked) blockers.push('Validating files…');
  else if (!fileOk) blockers.push('Fix the file problems listed above.');
  if (compat.length && !override) blockers.push('Resolve the compatibility problems or tick “send anyway”.');
  if (!passesOk) blockers.push('MC passes must be 0 (disabled) or an integer from 2 to 50.');
  if (!stabOk) blockers.push('Stability runs must be 0, or 2–5 with MC passes ≥ 2.');
  if (!backendReady) blockers.push(connection === 'degraded' ? `The backend has no loaded model${health?.detail ? ` (${health.detail})` : ''}.` : connection === 'checking' ? 'Checking backend…' : 'The backend is disconnected.');
  if (current?.status === 'analysing') blockers.push('An analysis is already running for this case.');

  const setFile = (m: Modality, f: File | null) => {
    const next = { ...files }; if (f) next[m] = f; else delete next[m];
    setFiles(next);
    if (current) attachFiles(current.id, next, opts);
  };
  const create = () => { const e = createCase(newId || suggestId(cases.map((c) => c.id))); setIdErr(e); if (!e) setNewId(''); };
  const start = async () => {
    if (!current) return;
    attachFiles(current.id, files, opts);
    if (await runAnalysis(current.id, opts)) nav('/viewer');
  };
  const elapsed = job ? Math.round((Date.now() - job.startedAt) / 1000) : 0;
  const step = (n: number, done: boolean, active: boolean) => (done ? 'done' : active ? 'active' : '') + ` step-${n}`;

  return (
    <>
      <PageHeader title="New analysis" subtitle="Guided upload of the three modalities the model expects: FLAIR, T1ce and T2." actions={<CaseSelector />} />
      <ResearchNotice />
      <ol className="stepper" aria-label="Progress">
        {['Case', 'Upload', 'Validate', 'Review', 'Analyse'].map((s, i) => {
          const done = [!!current, allPresent, allPresent && allChecked && fileOk && !compat.length, !blockers.length, current?.status === 'complete'][i];
          const active = [!current, !!current && !allPresent, allPresent && !done, false, !!job][i];
          return <li key={s} className={step(i + 1, done, active)}>{done ? <CheckCircle2 size={14} aria-hidden /> : <span className="num">{i + 1}</span>}{s}</li>;
        })}
      </ol>

      <Panel title="1 · Research case">
        {current ? <p>Selected case <strong className="mono">{current.id}</strong>. Use the selector above to switch, or create another below.</p> : <p className="muted">No case selected.</p>}
        <form className="inline-form" onSubmit={(e) => { e.preventDefault(); create(); }}>
          <label>New anonymised case ID<input value={newId} onChange={(e) => setNewId(e.target.value)} placeholder={suggestId(cases.map((c) => c.id))} maxLength={40} pattern={CASE_ID_RE.source} /></label>
          <button className="btn" type="submit">Create case</button>
        </form>
        {idErr && <Note tone="bad">{idErr}</Note>}
      </Panel>

      <Panel title="2 · MRI files" aside={<span className="muted small">NIfTI (.nii, .nii.gz), co-registered, same grid</span>}>
        <div className="slots">
          {MODALITIES.map((m) => <FileSlot key={m} id={`file-${m}`} label={MODALITY_LABEL[m]} hint={HINTS[m]} required file={files[m] ?? null} onFile={(f) => setFile(m, f)} error={checks[m] && !checks[m]!.ok ? checks[m]!.problems : undefined} />)}
        </div>
        <p className="muted small">Only these three inputs are accepted. Segmentation (<code>seg</code>) files are never accepted for inference. Files are sent only to the configured backend; names are stored with the case, so avoid identifying file names.</p>
      </Panel>

      <Panel title="3 · Validation">
        {!allPresent ? <p className="muted">Awaiting MRI input. {MODALITIES.filter((m) => !files[m]).map((m) => MODALITY_LABEL[m]).join(', ')} still needed.</p> : (
          <>
            <table className="table"><thead><tr><th>Modality</th><th>File</th><th>Size</th><th>Grid (voxels)</th><th>Spacing</th><th>Header check</th></tr></thead>
              <tbody>{MODALITIES.map((m) => { const c = checks[m]; return (
                <tr key={m}><td>{MODALITY_LABEL[m]}</td><td className="mono">{files[m]!.name}</td><td>{bytes(files[m]!.size)}</td>
                  <td className="mono">{c?.header ? c.header.dims.join(' × ') : '—'}</td><td className="mono">{c?.header ? c.header.spacing.map((s) => s.toFixed(2)).join(' × ') : '—'}</td>
                  <td>{!c ? 'checking…' : c.ok ? <span className="ok-text"><CheckCircle2 size={14} aria-hidden /> readable</span> : <span className="bad-text"><XCircle size={14} aria-hidden /> {c.problems.join(' ')}</span>}</td></tr>); })}</tbody></table>
            {compat.length > 0 && <Note tone="bad"><strong>Compatibility problems</strong><ul>{compat.map((c, i) => <li key={i}>{c}</li>)}</ul>
              <label className="check"><input type="checkbox" checked={override} onChange={(e) => setOverride(e.target.checked)} /> Send anyway (the backend validates again and will reject incompatible grids)</label></Note>}
            {allChecked && fileOk && !compat.length && <Note>Header pre-check passed: dimensions and spacing agree{checks.flair?.header?.sformRows ? ', and sform affines agree within 1e-3' : ''}. This is an advisory browser-side check; the backend repeats it, plus orientation and NaN/Inf/empty-volume checks, and is authoritative.</Note>}
          </>
        )}
      </Panel>

      <Panel title="4 · Options">
        <fieldset><legend>Speed preset (sets MC passes)</legend>
          <div className="seg" role="radiogroup" aria-label="Speed preset">
            {PRESETS.map((p) => <button key={p.label} role="radio" aria-checked={opts.numPasses === p.passes} className={opts.numPasses === p.passes ? 'on' : ''} onClick={() => setOpts({ ...opts, numPasses: p.passes, stabilityRuns: p.passes === 0 ? 0 : opts.stabilityRuns })}>{p.label} <span className="preset-hint">{p.hint}</span></button>)}
          </div>
          <p className="muted small">Run time is dominated by MC Dropout: every pass re-runs the network on every slice, and the dropout sits in all blocks, so passes cannot share work. Fewer passes are faster but give noisier uncertainty maps (the report flags fewer than 10 passes). “Fast” skips uncertainty; geometry, signal and the mask are unaffected. Time hints are approximate, interpolated from the CPU measurements in BACKEND.md.</p>
          {opts.numPasses === 2 && <Note tone="warn"><strong>Quick Audit uses only 2 MC Dropout passes.</strong> The variance is estimated from two samples per voxel, so the uncertainty maps and region statistics are a limited, noisy estimate: they can change substantially with a different seed, and stability across runs will be poor. Use it for a fast look, not for conclusions about uncertainty. The report records the number of passes actually used and flags the low count.</Note>}
        </fieldset>
        <div className="form-grid">
          <label>MC Dropout passes<input type="number" min={0} max={50} value={opts.numPasses} onChange={(e) => setOpts({ ...opts, numPasses: Number(e.target.value) })} aria-describedby="passes-h" />
            <small id="passes-h" className="muted">0 disables uncertainty. 2–50 enables it; run time grows linearly (see BACKEND.md for measured CPU times).</small></label>
          <label>Seed (optional)<input type="number" min={0} value={opts.seed ?? ''} placeholder="unseeded" onChange={(e) => setOpts({ ...opts, seed: e.target.value === '' ? null : Number(e.target.value) })} />
            <small className="muted">A seed makes dropout masks reproducible for a fixed batch size and device.</small></label>
          <label>Stability runs<input type="number" min={0} max={5} value={opts.stabilityRuns} onChange={(e) => setOpts({ ...opts, stabilityRuns: Number(e.target.value) })} />
            <small className="muted">0 = off; 2–5 total runs. Each extra run is a full inference.</small></label>
          <label>Batch size (optional)<input type="number" min={1} value={opts.batchSize ?? ''} placeholder="server default" onChange={(e) => setOpts({ ...opts, batchSize: e.target.value === '' ? null : Number(e.target.value) })} />
            <small className="muted">Changes realised dropout masks even with a fixed seed.</small></label>
        </div>
      </Panel>

      <Panel title="5 · Analyse">
        <div className="start-row">
          <StatusDot tone={backendReady ? 'ok' : connection === 'checking' ? 'idle' : 'bad'} label={backendReady ? 'Backend ready' : connection === 'degraded' ? 'Model not loaded' : connection === 'checking' ? 'Checking backend' : 'Backend disconnected'} />
          <button className="btn btn-primary" disabled={blockers.length > 0} onClick={start}><Play size={15} aria-hidden /> Start analysis</button>
          {job && <button className="btn" onClick={() => current && cancelAnalysis(current.id)}>Cancel</button>}
        </div>
        {blockers.length > 0 && !job && <ul className="blockers">{blockers.map((b) => <li key={b}>{b}</li>)}</ul>}
        {job && (
          <div className="job" role="status">
            <ProgressBar value={job.phase === 'uploading' ? (job.loaded / job.total) * 100 : null} label={job.phase === 'uploading' ? 'Upload progress' : 'Server processing'} />
            <p>{job.phase === 'uploading' ? `Uploading ${bytes(job.loaded)} of ${bytes(job.total)}…` : 'Upload complete. The server is running inference and the audits; it reports no incremental progress.'} <span className="muted">Elapsed {elapsed}s.</span></p>
          </div>
        )}
        {current?.status === 'failed' && current.error && <ErrorState error={Object.assign(new Error(current.error.message), { items: current.error.items })} title="Analysis failed" />}
        {current?.status === 'complete' && !job && <Note>The last analysis for this case completed. <Link to="/viewer">Open the viewer</Link> or <Link to="/reports">the report</Link>.</Note>}
      </Panel>
    </>
  );
}
