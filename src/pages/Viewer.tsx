import { useCallback, useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { ChevronLeft, ChevronRight, Move, RotateCcw, ZoomIn, ZoomOut } from 'lucide-react';
import { MODALITIES, MODALITY_LABEL, type Modality } from '../api/types';
import { useCases } from '../state/cases';
import { CaseSelector, EmptyState, ErrorState, KV, Note, PageHeader, Panel, ResearchNotice } from '../components/ui';
import { NiivuePane, type LayerSpec } from '../components/NiivuePane';
import { dash, num, vec } from '../lib/format';
import { peakDisplaySlice } from '../lib/slices';

export default function Viewer() {
  const { current, session } = useCases();
  const [modality, setModality] = useState<Modality>('flair');
  const [mode, setMode] = useState<'overlay' | 'compare'>('overlay');
  const [showMask, setShowMask] = useState(true);
  const [opacity, setOpacity] = useState(0.5);
  const [slice, setSlice] = useState(0);
  const [count, setCount] = useState(0);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState(false);
  const [radiological, setRadiological] = useState(false);
  const [crosshair, setCrosshair] = useState(false);
  const [error, setError] = useState<Error | null>(null);

  const s = current ? session(current.id) : undefined;
  const src = s?.files[modality];
  const mask = s?.volumes.tumor_mask;
  const report = current?.report;

  const step = useCallback((d: number) => setSlice((k) => Math.min(Math.max(k + d, 0), Math.max(count - 1, 0))), [count]);
  useEffect(() => { setError(null); setSlice(peakDisplaySlice(report) ?? 0); setZoom(1); }, [current?.id, modality]); // eslint-disable-line react-hooks/exhaustive-deps

  const base: LayerSpec | null = src ? { key: `src-${current!.id}-${modality}-${src.name}-${src.size}`, data: src, name: src.name, colormap: 'gray', opacity: 1, visible: true } : null;
  const overlay: LayerSpec | null = mask ? { key: `mask-${current!.id}`, data: mask, name: 'tumor_mask.nii', colormap: 'red', opacity, visible: showMask, calMin: 0, calMax: 1 } : null;
  const withMask = useMemo(() => [base, overlay].filter(Boolean) as LayerSpec[], [base?.key, overlay?.key, opacity, showMask]); // eslint-disable-line react-hooks/exhaustive-deps
  const plain = useMemo(() => (base ? [base] : []), [base?.key]); // eslint-disable-line react-hooks/exhaustive-deps

  const skipped = report?.slices.skipped ?? [];
  const onKey = (e: React.KeyboardEvent) => {
    if (e.target instanceof HTMLInputElement && e.target.type === 'range') return;
    if (e.key === 'ArrowUp' || e.key === 'ArrowRight' || e.key === 'PageUp') { step(1); e.preventDefault(); }
    if (e.key === 'ArrowDown' || e.key === 'ArrowLeft' || e.key === 'PageDown') { step(-1); e.preventDefault(); }
  };

  let body;
  if (!current) body = <Panel><EmptyState title="No case selected" action={<Link className="btn btn-primary" to="/cases">Open cases</Link>}>Select a case that has a completed analysis.</EmptyState></Panel>;
  else if (current.status !== 'complete' || !report) body = <Panel><EmptyState title={current.status === 'analysing' ? 'Analysis in progress' : 'No analysis available for this case'} action={<Link className="btn btn-primary" to="/analysis/new">New analysis</Link>}>The viewer shows only volumes and masks returned by the backend.</EmptyState></Panel>;
  else if (!src || !mask) body = <Panel><EmptyState title="Voxel data is not in memory" action={<Link className="btn btn-primary" to="/analysis/new">Re-run analysis</Link>}>The report for {current.id} was restored from browser storage, but MRI volumes and masks are never persisted. Attach the files again and re-run to view them.</EmptyState></Panel>;
  else body = (
    <div className="viewer-grid">
      <aside className="viewer-rail">
        <Panel title="Case">
          <KV rows={[
            ['Case ID', current.id], ['Grid (voxels)', report.geometry.shape.join(' × ')], ['Voxel size (mm)', vec(report.geometry.voxel_sizes_mm, 2)],
            ['Source orientation', report.geometry.source_axcodes.join('')], ['Model orientation (assumed)', `${report.metadata.preprocessing.model_orientation}${report.metadata.preprocessing.model_orientation_verified ? '' : ' · unverified'}`],
            ['Processed slices', `${report.slices.processed.length} of ${report.slices.n_axial_slices}`], ['Predicted voxels', num(report.summary.mask_voxels, 0)],
            ['MC passes', report.metadata.inference.num_passes || 'off'], ['Seed', report.metadata.inference.seed ?? 'unseeded'],
          ]} />
          <p className="muted small">The model produces a single binary whole-tumour mask. No WT / TC / ET sub-regions exist in this output.</p>
        </Panel>
        <Panel title="Current slice">
          <p className="mono">Axial {count ? slice + 1 : dash} / {count || dash}</p>
          <button className="btn btn-sm" onClick={() => { const k = peakDisplaySlice(report); if (k !== null) setSlice(k); }} disabled={peakDisplaySlice(report) === null}>Go to slice with most predicted voxels</button>
          <p className="muted small">Display index counts from the inferior end. {skipped.includes(slice) ? <strong className="warn-text">The model did not process this slice (ineligible under its brain-fraction rule); any overlay here is not a prediction.</strong> : 'This slice was processed by the model.'}</p>
          {skipped.length > 0 && <p className="muted small">Unprocessed model slice indices: <span className="mono">{skipped.length > 12 ? `${skipped.slice(0, 12).join(', ')}, … (${skipped.length})` : skipped.join(', ')}</span></p>}
        </Panel>
      </aside>

      <section className="viewer-main" onKeyDown={onKey}>
        <div className={`viewer-panes ${mode}`} tabIndex={0} aria-label="Image area. Use arrow keys or Page Up/Down to change slice.">
          {mode === 'compare' && <figure><NiivuePane layers={plain} slice={slice} onSliceCount={setCount} onSliceChange={setSlice} zoom={zoom} pan={pan} radiological={radiological} crosshair={crosshair} label={`${MODALITY_LABEL[modality]} source`} onError={setError} /><figcaption>Source · {MODALITY_LABEL[modality]}</figcaption></figure>}
          <figure><NiivuePane layers={withMask} slice={slice} onSliceCount={setCount} onSliceChange={setSlice} zoom={zoom} pan={pan} radiological={radiological} crosshair={crosshair} label={`${MODALITY_LABEL[modality]} with prediction overlay`} onError={setError} /><figcaption>{mode === 'compare' ? 'Prediction overlay' : `${MODALITY_LABEL[modality]}${showMask ? ' + predicted whole-tumour mask' : ''}`}</figcaption></figure>
        </div>
        {error && <ErrorState error={error} title="Viewer error" />}
        <div className="slice-bar">
          <button className="btn btn-icon" onClick={() => step(-1)} aria-label="Previous slice"><ChevronLeft size={16} aria-hidden /></button>
          <input type="range" min={0} max={Math.max(count - 1, 0)} value={slice} onChange={(e) => setSlice(Number(e.target.value))} aria-label="Axial slice" />
          <button className="btn btn-icon" onClick={() => step(1)} aria-label="Next slice"><ChevronRight size={16} aria-hidden /></button>
          <span className="mono slice-readout">{count ? slice + 1 : dash}/{count || dash}</span>
        </div>
      </section>

      <aside className="viewer-rail">
        <Panel title="Display">
          <fieldset><legend>Source modality</legend>
            <div className="seg" role="radiogroup" aria-label="Source modality">{MODALITIES.map((m) => <button key={m} role="radio" aria-checked={modality === m} className={modality === m ? 'on' : ''} disabled={!s?.files[m]} onClick={() => setModality(m)}>{MODALITY_LABEL[m]}</button>)}</div></fieldset>
          <fieldset><legend>Layout</legend>
            <div className="seg" role="radiogroup" aria-label="Layout"><button role="radio" aria-checked={mode === 'overlay'} className={mode === 'overlay' ? 'on' : ''} onClick={() => setMode('overlay')}>Overlay</button><button role="radio" aria-checked={mode === 'compare'} className={mode === 'compare' ? 'on' : ''} onClick={() => setMode('compare')}>Source vs prediction</button></div></fieldset>
          <label className="check"><input type="checkbox" checked={showMask} onChange={(e) => setShowMask(e.target.checked)} /> Show segmentation overlay</label>
          <label>Overlay opacity <span className="mono">{Math.round(opacity * 100)}%</span><input type="range" min={0} max={1} step={0.05} value={opacity} onChange={(e) => setOpacity(Number(e.target.value))} disabled={!showMask} /></label>
          <label className="check"><input type="checkbox" checked={crosshair} onChange={(e) => setCrosshair(e.target.checked)} /> Crosshair</label>
          <label className="check"><input type="checkbox" checked={radiological} onChange={(e) => setRadiological(e.target.checked)} /> Radiological convention (left on right)</label>
        </Panel>
        <Panel title="Zoom and pan">
          <div className="btn-row">
            <button className="btn btn-icon" onClick={() => setZoom((z) => Math.max(0.5, +(z / 1.25).toFixed(3)))} aria-label="Zoom out"><ZoomOut size={16} aria-hidden /></button>
            <span className="mono">{Math.round(zoom * 100)}%</span>
            <button className="btn btn-icon" onClick={() => setZoom((z) => Math.min(8, +(z * 1.25).toFixed(3)))} aria-label="Zoom in"><ZoomIn size={16} aria-hidden /></button>
            <button className="btn btn-icon" onClick={() => { setZoom(1); setPan(false); }} aria-label="Reset zoom and pan"><RotateCcw size={16} aria-hidden /></button>
          </div>
          <label className="check"><input type="checkbox" checked={pan} onChange={(e) => setPan(e.target.checked)} /> <Move size={14} aria-hidden /> Drag to pan (otherwise drag adjusts contrast)</label>
        </Panel>
        <Note>Voxel values shown are the uploaded images and the backend’s mask. The mask is nearest-neighbour from a 128×128 model grid and is not established to be accurate at native resolution.</Note>
      </aside>
    </div>
  );

  return (
    <>
      <PageHeader title="MRI viewer" subtitle="Axial slices of the uploaded volumes with the backend’s predicted whole-tumour mask." actions={<CaseSelector onlyComplete />} />
      <ResearchNotice />
      {body}
    </>
  );
}
