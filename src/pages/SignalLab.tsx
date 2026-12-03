import { useState } from 'react';
import { MODALITIES, MODALITY_LABEL, type Contrast, type Modality, type ModalitySignal, type SignalAudit } from '../api/types';
import { analyzeSignal } from '../api/client';
import { BarChart, CaseGate, Definition, ErrorState, FileSlot, Histogram, Loading, Metric, MetricGrid, Note, ObservationList, Panel } from '../components/ui';
import { num } from '../lib/format';
import { validateFile } from '../lib/niftiHeader';

const REGION: [keyof ModalitySignal['regions'], string][] = [['inside', 'Inside mask'], ['ring', 'Surrounding ring'], ['far_field', 'Far field']];
const DIR: Record<string, string> = { inside_higher: 'inside the mask is higher', inside_lower: 'inside the mask is lower', equal: 'no difference in rank' };

function ContrastTable({ title, c, ref: refName }: { title: string; c: Contrast | null; ref: string }) {
  if (!c) return <p className="muted">{title}: unavailable (a region had too few voxels).</p>;
  return (
    <div>
      <h3 className="sub">{title}</h3>
      <MetricGrid>
        <Metric label="Median difference" value={num(c.median_difference, 2)} unit="a.u." hint={`inside − ${refName}`} />
        <Metric label="Ratio of medians" value={num(c.ratio_of_medians, 3)} />
        <Metric label="Cohen’s d" value={num(c.cohens_d, 2)} hint="mean difference / pooled SD" />
        <Metric label="Robust effect" value={num(c.robust_effect_mad_units, 2)} unit="MAD" hint="median difference / (1.4826·MAD of reference)" />
        <Metric label="AUC (inside > reference)" value={num(c.auc_inside_greater, 3)} hint={c.auc_subsampled ? 'computed on a capped random subsample' : undefined} />
        <Metric label="Separation |2·AUC−1|" value={num(c.separation, 3)} hint={DIR[c.direction] ?? c.direction} />
      </MetricGrid>
    </div>
  );
}

function ModalityPanel({ m, s }: { m: Modality; s: ModalitySignal }) {
  const sd = (r: keyof ModalitySignal['regions']) => s.regions[r];
  return (
    <Panel title={`${MODALITY_LABEL[m]} intensities`} aside={<span className="muted small">arbitrary units (scanner-dependent, not normalised across cases)</span>}>
      {s.status !== 'ok' && <Note tone="warn">Status: {s.status}. Some measurements below may be unavailable.</Note>}
      <table className="table"><thead><tr><th>Region</th><th>Voxels</th><th>Mean</th><th>SD</th><th>Median</th><th>MAD</th><th>5th %ile</th><th>95th %ile</th></tr></thead>
        <tbody>{REGION.map(([k, label]) => { const r = sd(k); return (
          <tr key={k}><td>{label}{k === 'far_field' && r.systematic_stride && r.systematic_stride > 1 ? <span className="muted small"> (every {r.systematic_stride}th of {num(r.n_total, 0)})</span> : null}</td>
            <td>{num(r.n, 0)}</td><td>{num(r.mean, 2)}</td><td>{num(r.std, 2)}</td><td>{num(r.median, 2)}</td><td>{num(r.mad, 2)}</td><td>{num(r.percentiles?.['5'], 2)}</td><td>{num(r.percentiles?.['95'], 2)}</td></tr>); })}</tbody></table>
      <BarChart title="Median intensity by region" unit="a.u." bars={REGION.map(([k, l]) => ({ label: l, value: sd(k).median }))} format={(v) => num(v, 1)} />
      {s.histogram && <Histogram title="Intensity distribution, inside vs ring" edges={s.histogram.bin_edges} a={s.histogram.inside.counts} b={s.histogram.ring.counts} aLabel="Inside mask" bLabel="Surrounding ring" />}
      {s.histogram && <p className="muted small">Histogram range: {s.histogram.range}.</p>}
      <ContrastTable title="Contrast against the surrounding ring" c={s.contrast_vs_ring} ref="ring" />
      <ContrastTable title="Contrast against the far field" c={s.contrast_vs_far_field} ref="far field" />
      {s.sample_size_warnings && s.sample_size_warnings.length > 0 && <Note tone="warn"><ul>{s.sample_size_warnings.map((w, i) => <li key={i}>{w}</li>)}</ul></Note>}
    </Panel>
  );
}

export function SignalView({ a }: { a: SignalAudit }) {
  const [tab, setTab] = useState<Modality>(() => (MODALITIES.find((m) => a.modalities[m]) ?? 'flair'));
  const present = MODALITIES.filter((m) => a.modalities[m]);
  return (
    <>
      <Note>These are measured intensity characteristics of the predicted region. Intensity contrast does not prove a tumour diagnosis, and neither a high nor a low contrast shows that the segmentation is right or wrong. Ring width: {num(a.regions_definition.ring_mm, 1)} mm.</Note>
      <Panel title="Region definitions">
        <ul className="plain"><li><strong>Inside mask</strong>: voxels of the predicted mask.</li><li><strong>Surrounding ring</strong>: tissue voxels outside the mask within {num(a.regions_definition.ring_mm, 1)} mm (spacing-aware distance).</li><li><strong>Far field</strong>: tissue voxels beyond the ring (systematically subsampled when very large).</li></ul>
        <p className="muted small">Tissue = finite values above the background value ({num(a.regions_definition.background_value)}). Modalities are never resampled or registered; incompatible grids are rejected. {a.input.spatial_compatibility}.</p>
      </Panel>
      {!present.length ? <Panel><p className="muted">No modality was analysed.</p></Panel> : (
        <>
          <div className="tabs" role="tablist" aria-label="Modality">{present.map((m) => <button key={m} role="tab" aria-selected={tab === m} className={tab === m ? 'on' : ''} onClick={() => setTab(m)}>{MODALITY_LABEL[m]}</button>)}</div>
          {a.modalities[tab] && <ModalityPanel m={tab} s={a.modalities[tab]!} />}
          {present.length > 1 && (
            <Panel title="Modality comparison: separation inside vs ring">
              <BarChart title="|2·AUC − 1| (0 = identical distributions, 1 = fully separated)" bars={present.map((m) => ({ label: MODALITY_LABEL[m], value: a.modalities[m]!.contrast_vs_ring?.separation }))} format={(v) => num(v, 3)} />
              <Definition term="How to read this">Separation is scale-free, so modalities can be compared. Very low separation in every modality is reported as a potential concern because it means the predicted region is not distinguishable by intensity from its surroundings; this can have many causes.</Definition>
            </Panel>
          )}
        </>
      )}
      <Panel title="Signal observations"><ObservationList obs={a.observations} /></Panel>
      <Panel title="Thresholds and limitations">
        <ul className="plain">{Object.entries(a.thresholds).map(([k, t]) => <li key={k}><code>{k}</code> = {String(t.value)} <span className="muted">· {t.meaning ?? ''} (provisional; not clinically validated)</span></li>)}</ul>
        <ul className="plain">{a.limitations.map((l, i) => <li key={i}>{l}</li>)}</ul>
      </Panel>
    </>
  );
}

function ExternalSignal() {
  const [mask, setMask] = useState<File | null>(null);
  const [mods, setMods] = useState<Partial<Record<Modality, File>>>({});
  const [problems, setProblems] = useState<Record<string, string[]>>({});
  const [st, setSt] = useState<{ busy: boolean; error: unknown; audit: SignalAudit | null }>({ busy: false, error: null, audit: null });
  const set = async (key: string, f: File | null, apply: (f: File | null) => void) => { apply(f); setSt({ busy: false, error: null, audit: null }); setProblems((p) => ({ ...p, [key]: f ? [] : [] })); if (f) { const v = await validateFile(f); setProblems((p) => ({ ...p, [key]: v.problems })); } };
  const any = MODALITIES.some((m) => mods[m]);
  const bad = Object.values(problems).some((p) => p.length);
  const run = async () => {
    if (!mask) return;
    setSt({ busy: true, error: null, audit: null });
    try { setSt({ busy: false, error: null, audit: (await analyzeSignal(mask, mods)).audit }); } catch (e) { setSt({ busy: false, error: e, audit: null }); }
  };
  return (
    <Panel title="Analyse an external mask" aside={<code className="small">POST /signal/analyze</code>}>
      <p className="muted small">Upload a binary mask and any subset of FLAIR / T1ce / T2 on the same grid. Nothing is resampled; a mismatch is rejected with a reason.</p>
      <div className="slots">
        <FileSlot id="sig-mask" label="Binary mask" required file={mask} onFile={(f) => set('mask', f, setMask)} error={problems.mask} />
        {MODALITIES.map((m) => <FileSlot key={m} id={`sig-${m}`} label={MODALITY_LABEL[m]} file={mods[m] ?? null} onFile={(f) => set(m, f, (x) => setMods((p) => { const n = { ...p }; if (x) n[m] = x; else delete n[m]; return n; }))} error={problems[m]} />)}
      </div>
      <button className="btn btn-primary" disabled={!mask || !any || bad || st.busy} onClick={run}>Analyse signal</button>
      {st.busy && <Loading label="Analysing signal" />}
      {st.error ? <ErrorState error={st.error} title="Signal analysis failed" /> : null}
      {st.audit && <div className="external-result"><h3 className="sub">Result for uploaded files</h3><SignalView a={st.audit} /></div>}
    </Panel>
  );
}

export default function SignalLab() {
  return (
    <>
      <CaseGate title="Signal Lab" subtitle="Intensity of the predicted region against its surroundings, per modality.">
        {(c) => c.report.signal_audit ? <SignalView a={c.report.signal_audit} /> : <Panel><p className="muted">The signal audit is not present in this case’s report (disabled or failed).</p></Panel>}
      </CaseGate>
      <ExternalSignal />
    </>
  );
}
