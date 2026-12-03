import { useEffect, useMemo, useState } from 'react';
import { ChevronLeft, ChevronRight } from 'lucide-react';
import { MODALITIES, MODALITY_LABEL, type Modality, type OutputName, type StabilityAudit, type UncRegionStats, type UncertaintyAudit } from '../api/types';
import { useCases } from '../state/cases';
import { BarChart, CaseGate, Definition, KV, Loading, Metric, MetricGrid, Note, ObservationList, Panel } from '../components/ui';
import { NiivuePane, type LayerSpec } from '../components/NiivuePane';
import { prepareFloatMap, type MapStats } from '../lib/volumeData';
import { dash, num, pct } from '../lib/format';
import { peakDisplaySlice } from '../lib/slices';

const MAPS: { key: OutputName; label: string; cmap: string; note: string }[] = [
  { key: 'mc_variance', label: 'MC variance', cmap: 'hot', note: 'Unbiased form U_unb = T/(T−1)·U as stored by the backend. Raw variability of the predicted probability across dropout passes; not calibrated.' },
  { key: 'mc_entropy', label: 'Predictive entropy', cmap: 'hot', note: 'Binary entropy (nats) of the MC mean probability. High where the mean probability is near 0.5.' },
  { key: 'mc_mean_probability', label: 'MC mean probability', cmap: 'viridis', note: 'Mean of the sigmoid outputs over the dropout passes. Not a calibrated probability.' },
  { key: 'probability', label: 'Deterministic probability', cmap: 'viridis', note: 'Single pass with dropout disabled.' },
];
const REGIONS: [string, string][] = [['core', 'Core'], ['inner_boundary_band', 'Inner boundary band'], ['outer_boundary_band', 'Outer boundary band'], ['far_field', 'Far field']];

function VoxelMap({ caseId }: { caseId: string }) {
  const { session, current } = useCases();
  const s = session(caseId);
  const [map, setMap] = useState<OutputName>('mc_variance');
  const [modality, setModality] = useState<Modality>('flair');
  const [opacity, setOpacity] = useState(0.7);
  const [showMask, setShowMask] = useState(false);
  const [slice, setSlice] = useState(() => peakDisplaySlice(current?.report) ?? 0);
  const [count, setCount] = useState(0);
  const [prepared, setPrepared] = useState<{ key: string; stats: MapStats } | null>(null);
  const [err, setErr] = useState<Error | null>(null);
  const blob = s?.volumes[map];
  const src = s?.files[modality];
  const mask = s?.volumes.tumor_mask;
  const meta = MAPS.find((m) => m.key === map)!;
  const key = `${caseId}-${map}`;

  useEffect(() => { let live = true; setPrepared(null); if (blob) prepareFloatMap(blob).then((st) => live && setPrepared({ key, stats: st })).catch((e) => live && setErr(e)); return () => { live = false; }; }, [key, blob]); // eslint-disable-line react-hooks/exhaustive-deps
  const stats = prepared?.key === key ? prepared.stats : null;
  const layers = useMemo<LayerSpec[]>(() => {
    if (!src || !stats) return [];
    const l: LayerSpec[] = [{ key: `src-${caseId}-${modality}-${src.name}`, data: src, name: src.name, colormap: 'gray', opacity: 1, visible: true }];
    l.push({ key: `map-${key}`, data: stats.blob, name: `${map}.nii`, colormap: meta.cmap, opacity, visible: true, calMin: map === 'mc_mean_probability' || map === 'probability' ? 0 : 0, calMax: map === 'mc_mean_probability' || map === 'probability' ? 1 : Math.max(stats.p995, 1e-12) });
    if (mask && showMask) l.push({ key: `mask-${caseId}`, data: mask, name: 'tumor_mask.nii', colormap: 'blue', opacity: 0.3, visible: true, calMin: 0, calMax: 1 });
    return l;
  }, [src, stats, key, opacity, showMask, mask, modality]); // eslint-disable-line react-hooks/exhaustive-deps
  const step = (d: number) => setSlice((k) => Math.min(Math.max(k + d, 0), Math.max(count - 1, 0)));

  if (!blob || !src) return <Panel title="Voxel-wise uncertainty map"><p className="muted">{current?.report?.metadata.inference.num_passes ? 'Voxel data is not in memory (it is never persisted). Re-run the analysis to view maps.' : 'MC Dropout was disabled for this case, so no uncertainty maps exist.'}</p></Panel>;
  return (
    <Panel title="Voxel-wise uncertainty map" aside={<span className="muted small">axial, overlaid on {MODALITY_LABEL[modality]}</span>}>
      <div className="viewer-controls">
        <div className="seg" role="radiogroup" aria-label="Map">{MAPS.filter((m) => s?.volumes[m.key]).map((m) => <button key={m.key} role="radio" aria-checked={map === m.key} className={map === m.key ? 'on' : ''} onClick={() => setMap(m.key)}>{m.label}</button>)}</div>
        <div className="seg" role="radiogroup" aria-label="Source modality">{MODALITIES.map((m) => <button key={m} role="radio" aria-checked={modality === m} className={modality === m ? 'on' : ''} disabled={!s?.files[m]} onClick={() => setModality(m)}>{MODALITY_LABEL[m]}</button>)}</div>
        <label>Opacity <span className="mono">{Math.round(opacity * 100)}%</span><input type="range" min={0.1} max={1} step={0.05} value={opacity} onChange={(e) => setOpacity(Number(e.target.value))} /></label>
        <label className="check"><input type="checkbox" checked={showMask} onChange={(e) => setShowMask(e.target.checked)} /> Predicted mask (blue)</label>
      </div>
      <div className="viewer-panes overlay unc">
        {stats ? <figure><NiivuePane layers={layers} slice={slice} onSliceCount={setCount} onSliceChange={setSlice} zoom={1} pan={false} radiological={false} crosshair={false} label={`${meta.label} map`} onError={setErr} /><figcaption>{meta.label} on {MODALITY_LABEL[modality]}</figcaption></figure> : <Loading label="Preparing map" />}
      </div>
      <div className="slice-bar">
        <button className="btn btn-icon" onClick={() => step(-1)} aria-label="Previous slice"><ChevronLeft size={16} aria-hidden /></button>
        <input type="range" min={0} max={Math.max(count - 1, 0)} value={slice} onChange={(e) => setSlice(Number(e.target.value))} aria-label="Axial slice" />
        <button className="btn btn-icon" onClick={() => step(1)} aria-label="Next slice"><ChevronRight size={16} aria-hidden /></button>
        <span className="mono slice-readout">{count ? slice + 1 : dash}/{count || dash}</span>
      </div>
      {stats && map !== 'mc_mean_probability' && map !== 'probability' && <p className="small"><span className="mono">0</span> → <span className="mono">{num(stats.p995, 3)}</span> (99.5th percentile of non-zero voxels; maximum {num(stats.max, 3)}). Colour scale is relative to this case only and must not be compared across cases.</p>}
      {stats && stats.nanCount > 0 && <p className="muted small">{num(stats.nanCount, 0)} voxels in slices the model did not process have no value; they are drawn transparent, not as zero uncertainty.</p>}
      <p className="muted small">{meta.note}</p>
      {err && <Note tone="bad">{err.message}</Note>}
    </Panel>
  );
}

function RegionTable({ a }: { a: UncertaintyAudit }) {
  const rows = REGIONS.map(([k, l]) => ({ k, l, r: a.regions[k] as UncRegionStats | undefined }));
  return (
    <>
      <table className="table"><thead><tr><th>Region</th><th>Voxels</th><th>Mean variance</th><th>Median variance</th><th>95th %ile</th><th>Mean probability</th><th>Mean entropy (nats)</th></tr></thead>
        <tbody>{rows.map(({ k, l, r }) => <tr key={k}><td>{l}</td><td>{num(r?.variance?.n, 0)}</td><td className="mono">{num(r?.variance?.mean)}</td><td className="mono">{num(r?.variance?.median)}</td><td className="mono">{num(r?.variance?.p95)}</td><td className="mono">{num(r?.mean_probability?.mean, 3)}</td><td className="mono">{num(r?.entropy_nats?.mean, 4)}</td></tr>)}</tbody></table>
      <BarChart title="Mean MC variance by region (population form)" bars={rows.map(({ l, r }) => ({ label: l, value: r?.variance?.mean }))} />
      <p className="muted small">Regions: core, inner and outer bands of width {num((a.regions.definition as { boundary_band_mm?: number } | undefined)?.boundary_band_mm, 1)} mm around the mask boundary, and far field. Variance here is U = (1/T)Σ(Pₜ − P̄)². Descriptive only.</p>
    </>
  );
}

function Stability({ st }: { st: StabilityAudit }) {
  return (
    <Panel title="Prediction stability across repeated MC runs" aside={<span className="muted small">{st.n_runs} runs × {st.num_passes_per_run} passes · seeds {st.seeds.map((x) => x ?? 'none').join(', ')}</span>}>
      <MetricGrid>
        <Metric label="Min pairwise Dice" value={num(st.min_pairwise_dice, 4)} hint="between MC-mean masks of different runs" />
        <Metric label="Volume CV" value={num(st.volume_cv, 4)} hint="std / mean of run volumes" />
        <Metric label="Unstable voxels" value={num(st.voxels_unstable, 0)} hint={`of ${num(st.voxels_in_union, 0)} in the union`} />
        <Metric label="AUC variance → instability" value={num(st.uncertainty_vs_instability?.auc_variance_detects_unstable, 3)} hint="descriptive" />
      </MetricGrid>
      <BarChart title="Run volumes" unit="mm³" bars={st.volumes_mm3.map((v, i) => ({ label: `Run ${i + 1}`, value: v }))} format={(v) => num(v, 1)} />
      <p className="muted small">This measures how much the Monte-Carlo estimate itself changes with the dropout seed (reducible with more passes). It says nothing about whether the prediction is correct. {st.inference_configuration.note}.</p>
      <ObservationList obs={st.observations} />
    </Panel>
  );
}

function UncertaintyView({ a, st, caseId }: { a: UncertaintyAudit; st: StabilityAudit | null; caseId: string }) {
  const d = a.decisiveness; const m = a.deterministic_vs_mc_mask;
  return (
    <>
      <Note tone="warn"><strong>How to read uncertainty here.</strong> MC Dropout variance and entropy indicate that the model’s output changes under random dropout (instability or low decisiveness). They are <em>raw and uncalibrated</em>; they are not a probability of error, not calibrated confidence, and not evidence that a prediction is medically wrong. Calibration would need a separate validation dataset, which this project does not have.</Note>
      <VoxelMap caseId={caseId} />
      <Panel title="Region-wise statistics" aside={<span className="muted small">T = {a.definitions.num_passes_T} passes</span>}><RegionTable a={a} /></Panel>
      <div className="grid g-2">
        <Panel title="Indecisive prediction fraction">
          {d ? <><MetricGrid><Metric label="Of the mask" value={pct(d.indecisive_fraction_of_mask)} /><Metric label="Of the core" value={pct(d.indecisive_fraction_of_core)} /><Metric label="Of the inner boundary band" value={pct(d.indecisive_fraction_of_boundary_band_inside)} /></MetricGrid>
            <p className="muted small">Definition: {d.definition}. A voxel counts as indecisive when the MC-mean probability is within the half-width of 0.5.</p></> : <p className="muted">Unavailable for this case.</p>}
          {a.boundary_vs_core && <p className="muted small">Boundary-to-core variance ratio {num(a.boundary_vs_core.mean_variance_boundary_band_over_core, 2)}. {a.boundary_vs_core.note}</p>}
        </Panel>
        <Panel title="Deterministic vs MC-mean mask">
          {m ? <><MetricGrid><Metric label="Dice" value={num(m.dice_deterministic_vs_mc_mean_mask, 4)} /><Metric label="Deterministic voxels" value={num(m.voxels_deterministic, 0)} /><Metric label="MC-mean voxels" value={num(m.voxels_mc_mean, 0)} /><Metric label="Voxels changed" value={num(m.voxels_changed, 0)} /></MetricGrid>
            <p className="muted small">{m.construction}.</p></> : <p className="muted">Deterministic probability was not available for this comparison.</p>}
        </Panel>
      </div>
      {st ? <Stability st={st} /> : <Panel title="Prediction stability"><p className="muted">Not computed. Re-run the analysis with “stability runs” of 2–5 (needs MC passes ≥ 2) to measure variation across seeds.</p></Panel>}
      <Panel title="Uncertainty observations"><ObservationList obs={a.observations} /></Panel>
      <Panel title="Definitions and limitations">
        <Definition term="Variance and entropy">{a.definitions.mean_probability}. {a.definitions.predictive_variance}. {a.definitions.stored_variance_form}. Entropy: {a.definitions.entropy}.</Definition>
        <KV rows={[['Calibrated', a.definitions.calibrated ? 'yes' : 'no'], ['Is a probability of error', a.definitions.not_a_probability_of_error ? 'no' : 'unknown']]} />
        <ul className="plain">{a.limitations.map((l, i) => <li key={i}>{l}</li>)}</ul>
      </Panel>
    </>
  );
}

export default function UncertaintyLab() {
  return (
    <CaseGate title="Uncertainty Lab" subtitle="Monte-Carlo Dropout statistics of the prediction: where and how much it varies, and how stable it is.">
      {(c) => c.report.uncertainty_audit
        ? <UncertaintyView a={c.report.uncertainty_audit} st={c.report.stability} caseId={c.id} />
        : <Panel><p className="muted">No uncertainty analysis exists for this case: {c.report.metadata.inference.num_passes === 0 ? 'MC Dropout was disabled (0 passes).' : 'the uncertainty audit is missing from the report (it may have failed; see the report findings).'}</p></Panel>}
    </CaseGate>
  );
}
