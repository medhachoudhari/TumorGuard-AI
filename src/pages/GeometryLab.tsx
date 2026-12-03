import { useState } from 'react';
import type { GeometryAudit } from '../api/types';
import { analyzeGeometry } from '../api/client';
import { BarChart, CaseGate, Definition, ErrorState, FileSlot, KV, Metric, MetricGrid, Note, ObservationList, Panel, Loading } from '../components/ui';
import { dash, num, pct, vec } from '../lib/format';
import { validateFile } from '../lib/niftiHeader';

export function GeometryView({ a }: { a: GeometryAudit }) {
  const s = a.summary;
  const largest = a.components[0];
  const bars = a.components.slice(0, 10).map((c) => ({ label: `#${c.id}`, value: c.volume_mm3 }));
  const sh = a.components.filter((c) => c.shape.assessed);
  const concern = a.observations.filter((o) => o.category.startsWith('potential'));
  const unavail = a.observations.filter((o) => o.category === 'unable_to_assess');
  const computed = a.observations.filter((o) => !o.category.startsWith('potential') && o.category !== 'unable_to_assess');
  return (
    <>
      <Note>Geometric measurements describe the <em>predicted mask</em> only. A regular or irregular shape does not establish that the segmentation is correct or incorrect, and none of these values is a diagnosis. Thresholds below are provisional measurement settings, not clinical values.</Note>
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
          <KV rows={[['Centroid (voxel i,j,k)', vec(a.spatial.centroid_voxel, 2)], ['Centroid (world mm)', vec(a.spatial.centroid_world_mm, 2)], ['Axial span', `${a.spatial.axial_distribution.first_slice}–${a.spatial.axial_distribution.last_slice} (${num(a.spatial.axial_distribution.span_mm, 1)} mm)`], ['Occupied axial slices', a.spatial.axial_distribution.occupied_slices], ['Largest empty gap inside span', `${a.spatial.axial_distribution.max_gap_slices} slice(s)`]]} />
          <p className="muted small">{a.spatial.coordinate_note}. {a.orientation.note}</p>
        </Panel>
        <Panel title="Bounding box and dimensions">
          <KV rows={[['Voxel box min', vec(a.spatial.bbox_voxel.min, 0)], ['Voxel box max (inclusive)', vec(a.spatial.bbox_voxel.max_inclusive, 0)], ['World box min (mm)', vec(a.spatial.bbox_world_mm.min, 1)], ['World box max (mm)', vec(a.spatial.bbox_world_mm.max, 1)], ['Voxel-aligned extent (mm)', vec(a.spatial.extent_mm_voxel_aligned_box, 1)]]} />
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
  const pick = async (f: File | null) => { setFile(f); setState({ busy: false, error: null, audit: null }); setProblems(f ? (await validateFile(f)).problems : []); };
  const run = async () => {
    if (!file) return;
    setState({ busy: true, error: null, audit: null });
    try { setState({ busy: false, error: null, audit: (await analyzeGeometry(file, conn)).audit }); } catch (e) { setState({ busy: false, error: e, audit: null }); }
  };
  return (
    <Panel title="Analyse an external mask" aside={<code className="small">POST /geometry/analyze</code>}>
      <p className="muted small">Upload any binary mask (values 0/1). It is analysed on its own grid; multi-label masks are rejected, not binarised.</p>
      <FileSlot id="geo-mask" label="Binary mask" file={file} onFile={pick} error={problems} />
      <div className="inline-form"><label>Connectivity<select value={conn} onChange={(e) => setConn(Number(e.target.value) as 6 | 18 | 26)}><option value={6}>6</option><option value={18}>18</option><option value={26}>26</option></select></label>
        <button className="btn btn-primary" disabled={!file || problems.length > 0 || state.busy} onClick={run}>Analyse mask</button></div>
      {state.busy && <Loading label="Analysing mask" />}
      {state.error ? <ErrorState error={state.error} title="Geometry analysis failed" /> : null}
      {state.audit && <div className="external-result"><h3 className="sub">Result for uploaded mask</h3><GeometryView a={state.audit} /></div>}
    </Panel>
  );
}

export default function GeometryLab() {
  return (
    <>
      <CaseGate title="Geometry Lab" subtitle="Physical and spatial measurements of the predicted mask, independent of image intensities.">
        {(c) => c.report.geometry_audit ? <GeometryView a={c.report.geometry_audit} /> : <Panel><p className="muted">The geometry audit is not present in this case’s report (disabled or failed). See the report’s findings.</p></Panel>}
      </CaseGate>
      <ExternalMask />
    </>
  );
}
