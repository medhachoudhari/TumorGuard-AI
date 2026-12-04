import { useEffect, useRef, useState } from 'react';
import type { GeometryAudit } from '../api/types';
import { analyzeGeometry, ApiError } from '../api/client';
import { BarChart, CaseGate, Definition, ErrorState, FileSlot, KV, Metric, MetricGrid, Note, ObservationList, Panel, ProgressBar } from '../components/ui';
import { Mask3DView } from '../components/Mask3DView';
import { useCases } from '../state/cases';
import { dash, num, pct, vec } from '../lib/format';
import { validateFile } from '../lib/niftiHeader';

/** `mask3d`: undefined = no 3D panel; null = no mask held in this session; Blob/File = display-only 3D view of that mask. */
export function GeometryView({ a, mask3d, label3d = 'Predicted mask' }: { a: GeometryAudit; mask3d?: Blob | null; label3d?: string }) {
  const s = a.summary;
  const largest = a.components[0];
  const bars = a.components.slice(0, 10).map((c) => ({ label: `#${c.id}`, value: c.volume_mm3 }));
  const sh = a.components.filter((c) => c.shape.assessed);
  const concern = a.observations.filter((o) => o.category.startsWith('potential'));
  const unavail = a.observations.filter((o) => o.category === 'unable_to_assess');
  const computed = a.observations.filter((o) => !o.category.startsWith('potential') && o.category !== 'unable_to_assess');
  const sp = a.spatial;
  // Empty mask: the backend returns status "empty", spatial = null and a reduced summary. Show exactly that, nothing derived.
  if (a.status === 'empty' || !sp || largest === undefined) {
    return (
      <>
        <Note tone="warn"><strong>The mask contains no foreground voxels, so no geometry can be assessed.</strong> This describes this prediction only; it does not indicate the absence of tumour, and no shape, position or component values exist to show.</Note>
        <Panel title="Physical volume (predicted mask)">
          <MetricGrid>
            <Metric label="Total volume" value={num(s.total_volume_cm3, 2)} unit="cm³" hint={`${num(s.total_volume_mm3, 1)} mm³`} />
            <Metric label="Predicted voxels" value={num(s.total_voxels, 0)} />
            <Metric label="Voxel volume" value={num(a.input.voxel_volume_mm3, 3)} unit="mm³" hint="from the affine; native grid" />
          </MetricGrid>
        </Panel>
        <Panel title="Geometry observations"><ObservationList obs={a.observations} empty="None." /></Panel>
        <Panel title="Limitations"><ul className="plain">{a.limitations.map((l, i) => <li key={i}>{l}</li>)}</ul></Panel>
      </>
    );
  }
  return (
    <>
      <Note>Geometric measurements describe the <em>predicted mask</em> only. A regular or irregular shape does not establish that the segmentation is correct or incorrect, and none of these values is a diagnosis. Thresholds below are provisional measurement settings, not clinical values.</Note>
      {mask3d !== undefined && <Panel title="3D view (display only)"><Mask3DView source={mask3d} label={label3d} /></Panel>}
      <Panel title="Physical tumour volume (predicted mask)">
        <MetricGrid>
          <Metric label="Total volume" value={num(s.total_volume_cm3, 2)} unit="cm³" hint={`${num(s.total_volume_mm3, 1)} mm³`} />
          <Metric label="Predicted voxels" value={num(s.total_voxels, 0)} />
          <Metric label="Voxel volume" value={num(a.input.voxel_volume_mm3, 3)} unit="mm³" hint="from the affine; native grid" />
          <Metric label="Largest component" value={num(s.largest_component_volume_mm3 / 1000, 2)} unit="cm³" hint={`${pct(s.largest_component_fraction)} of total`} />
        </MetricGrid>
        <Definition term="Definition and units">Volume = voxel count × |det| of the affine’s linear part (mm³; cm³ = mm³ / 1000). It is a property of the mask on its own grid, interpolated from a 128×128 model output.</Definition>
      </Panel>
      <Panel title="Connected components" aside={<span className="muted small">connectivity {a.input.connectivity}; numbered by descending size</span>}>
        <MetricGrid>
          <Metric label="Components" value={s.n_components} />
          <Metric label="Small isolated" value={s.small_isolated_component_count} hint="below the provisional size threshold" />
          <Metric label="Touching volume edge" value={s.edge_touching_component_count} />
          <Metric label="Components not listed" value={a.components_not_listed} hint="list is capped for cost" />
        </MetricGrid>
        <table className="table"><thead><tr><th>#</th><th>Voxels</th><th>Volume (cm³)</th><th>Share</th><th>Axial slices</th><th>Centroid (mm, world)</th><th>Dist. to largest (mm)</th></tr></thead>
          <tbody>{a.components.slice(0, 20).map((c) => <tr key={c.id}><td>{c.id}</td><td>{num(c.voxels, 0)}</td><td>{num(c.volume_cm3, 3)}</td><td>{pct(c.fraction_of_total_volume)}</td><td>{c.axial_slices.first}–{c.axial_slices.last}</td><td className="mono">{vec(c.centroid_world_mm)}</td><td>{num(c.centroid_distance_to_largest_mm, 1)}</td></tr>)}</tbody></table>
        {a.components.length > 0 && <BarChart title="Component volume" unit="mm³" bars={bars} format={(v) => num(v, 1)} />}
      </Panel>
      <div className="grid g-2">
        <Panel title="Centroid and position">
          <KV rows={[['Centroid (voxel i,j,k)', vec(sp.centroid_voxel, 2)], ['Centroid (world mm)', vec(sp.centroid_world_mm, 2)], ['Axial span', `${sp.axial_distribution.first_slice}–${sp.axial_distribution.last_slice} (${num(sp.axial_distribution.span_mm, 1)} mm)`], ['Occupied axial slices', sp.axial_distribution.occupied_slices], ['Largest empty gap inside span', `${sp.axial_distribution.max_gap_slices} slice(s)`]]} />
          <p className="muted small">{sp.coordinate_note}. {a.orientation.note}</p>
        </Panel>
        <Panel title="Bounding box and dimensions">
          <KV rows={[['Voxel box min', vec(sp.bbox_voxel.min, 0)], ['Voxel box max (inclusive)', vec(sp.bbox_voxel.max_inclusive, 0)], ['World box min (mm)', vec(sp.bbox_world_mm.min, 1)], ['World box max (mm)', vec(sp.bbox_world_mm.max, 1)], ['Voxel-aligned extent (mm)', vec(sp.extent_mm_voxel_aligned_box, 1)]]} />
          <p className="muted small">The box is aligned with the array axes of the supplied grid, so extents depend on how the volume is oriented.</p>
        </Panel>
      </div>
      <Panel title="Shape measurements" aside={<span className="muted small">components with enough voxels only</span>}>
        {!sh.length ? <p className="muted">Shape was not assessed for any component (too few voxels, or the boundary-size guard applied). This is unavailable evidence, not a normal result.</p> : (
          <table className="table"><thead><tr><th>#</th><th>Sphericity</th><th>Solidity</th><th>Elongation</th><th>Flatness</th><th>Aspect ratio</th><th>Surface area (mm²)</th></tr></thead>
            <tbody>{sh.slice(0, 20).map((c) => <tr key={c.id}><td>{c.id}</td><td>{num(c.shape.sphericity)}</td><td>{num(c.shape.solidity)}</td><td>{num(c.shape.elongation_ratio)}</td><td>{num(c.shape.flatness_ratio)}</td><td>{num(c.shape.aspect_ratio)}</td><td>{num(c.shape.surface_area_mm2, 1)}</td></tr>)}</tbody></table>
        )}
        <Definition term="Sphericity">π^(1/3)(6V)^(2/3)/A for a smooth mesh area A; 1 for a sphere, lower for irregular or elongated masks. Computed on a marching-cubes surface, so it is an estimate. A low value is a shape description, not evidence of error.</Definition>
        <Definition term="Solidity, elongation, flatness, aspect ratio">Solidity = volume / convex-hull volume. Elongation, flatness and aspect ratio come from the principal axis lengths of the component (ratios ≥ 1).</Definition>
      </Panel>
      <Panel title="Fragmentation indicators">
        <MetricGrid>
          <Metric label="Largest-component share" value={pct(s.largest_component_fraction)} />
          <Metric label="Fragmentation index" value={num(s.fragmentation_index_1_minus_largest_fraction, 4)} hint="1 − largest share" />
          <Metric label="Small isolated components" value={s.small_isolated_component_count} />
          {largest && <Metric label="Largest touches edge" value={largest.touches_volume_edge ? 'yes' : 'no'} />}
        </MetricGrid>
        <Definition term="Interpretation">More than one component can reflect multifocal disease or a fragmented prediction; the mask alone cannot distinguish them.</Definition>
      </Panel>
      <Panel title="Geometry observations">
        <h3 className="sub">Potential geometric concerns ({concern.length})</h3><ObservationList obs={concern} empty="No potential concern was triggered under the provisional thresholds." />
        <h3 className="sub">Computed observations ({computed.length})</h3><ObservationList obs={computed} empty="None." />
        <h3 className="sub">Unavailable evidence ({unavail.length})</h3><ObservationList obs={unavail} empty="None." />
      </Panel>
      <Panel title="Thresholds and limitations">
        <table className="table"><thead><tr><th>Setting</th><th>Value</th><th>Meaning</th><th>Status</th></tr></thead><tbody>{Object.entries(a.thresholds).map(([k, t]) => <tr key={k}><td className="mono">{k}</td><td>{String(t.value)}</td><td>{t.meaning ?? dash}</td><td>{t.provisional ? 'provisional' : ''}{t.clinically_validated ? '' : ' · not clinically validated'}</td></tr>)}</tbody></table>
        <ul className="plain">{a.limitations.map((l, i) => <li key={i}>{l}</li>)}</ul>
      </Panel>
    </>
  );
}

function ExternalMask() {
  const [file, setFile] = useState<File | null>(null);
  const [problems, setProblems] = useState<string[]>([]);
  const [conn, setConn] = useState<6 | 18 | 26>(26);
  const [state, setState] = useState<{ busy: boolean; error: unknown; audit: GeometryAudit | null }>({ busy: false, error: null, audit: null });
  const [up, setUp] = useState<number | null>(null); // upload fraction 0..1
  const [elapsed, setElapsed] = useState(0);
  const ac = useRef<AbortController | null>(null);
  const pickId = useRef(0);
  useEffect(() => () => ac.current?.abort(), []);
  useEffect(() => { if (!state.busy) return; const t0 = performance.now(); const t = setInterval(() => setElapsed((performance.now() - t0) / 1000), 250); return () => clearInterval(t); }, [state.busy]);

  const pick = async (f: File | null) => {
    ac.current?.abort();
    const id = ++pickId.current; // a slow header check for an earlier file must not overwrite a newer pick
    setFile(f); setUp(null); setState({ busy: false, error: null, audit: null }); setProblems([]);
    if (f) { const v = await validateFile(f); if (id === pickId.current) setProblems(v.problems); }
  };
  const run = async () => {
    if (!file) return;
    ac.current?.abort();
    const c = new AbortController(); ac.current = c;
    setElapsed(0); setUp(0); setState({ busy: true, error: null, audit: null });
    try {
      const r = await analyzeGeometry(file, conn, { signal: c.signal, onUploadProgress: (l, t) => setUp(t ? l / t : null) });
      setState({ busy: false, error: null, audit: r.audit });
    } catch (e) {
      if (e instanceof ApiError && e.kind === 'aborted') setState({ busy: false, error: null, audit: null });
      else setState({ busy: false, error: e, audit: null });
    } finally { setUp(null); }
  };
  const phase = up !== null && up < 1 ? `Uploading mask… ${Math.round(up * 100)}%` : 'Analysing on the server (labelling components, measuring shape)…';
  return (
    <Panel title="Analyse an external mask" aside={<code className="small">POST /geometry/analyze</code>}>
      <p className="muted small">Upload any binary mask (values 0/1). It is analysed on its own grid; multi-label masks are rejected, not binarised. Repeating an identical request is answered from a server-side cache of finished reports.</p>
      <FileSlot id="geo-mask" label="Binary mask" file={file} onFile={pick} error={problems} />
      <div className="inline-form"><label>Connectivity<select value={conn} onChange={(e) => setConn(Number(e.target.value) as 6 | 18 | 26)}><option value={6}>6</option><option value={18}>18</option><option value={26}>26</option></select></label>
        <button className="btn btn-primary" disabled={!file || problems.length > 0 || state.busy} onClick={run}>Analyse mask</button>
        {state.busy && <button className="btn" onClick={() => ac.current?.abort()}>Cancel</button>}</div>
      {state.busy && <div role="status" aria-live="polite"><p className="small"><strong>{phase}</strong> <span className="muted">{elapsed.toFixed(1)} s</span></p><ProgressBar value={up !== null && up < 1 ? up * 100 : null} label="Geometry analysis progress" /></div>}
      {state.error ? <ErrorState error={state.error} title="Geometry analysis failed" /> : null}
      {state.audit && <div className="external-result"><h3 className="sub">Result for uploaded mask</h3><GeometryView a={state.audit} mask3d={file} label3d="Uploaded mask" /></div>}
    </Panel>
  );
}

function CaseGeometry({ id, a }: { id: string; a: GeometryAudit }) {
  const { session } = useCases();
  return <GeometryView a={a} mask3d={session(id)?.volumes.tumor_mask ?? null} label3d="Predicted mask" />;
}

export default function GeometryLab() {
  return (
    <>
      <CaseGate title="Geometry Lab" subtitle="Physical and spatial measurements of the predicted mask, independent of image intensities.">
        {(c) => c.report.geometry_audit ? <CaseGeometry id={c.id} a={c.report.geometry_audit} /> : <Panel><p className="muted">The geometry audit is not present in this case’s report (disabled or failed). See the report’s findings.</p></Panel>}
      </CaseGate>
      <ExternalMask />
    </>
  );
}
