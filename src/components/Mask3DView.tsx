import { useCallback, useEffect, useRef, useState } from 'react';
import { Box, RotateCcw, Camera } from 'lucide-react';
import type { Niivue } from '@niivue/niivue';
import { Note, ProgressBar } from './ui';
import { cachedViz, prepareViz, type VizProgress } from '../lib/vizClient';
import type { VizResult } from '../lib/vizVolume';

/** Longest axis of the preview, in voxels. 96 keeps WebGL texture and GPU work small even for 512-class grids. */
const MAX_DIM = 96;
const STAGE_LABEL = { read: 'Reading file', decode: 'Decompressing and checking header', downsample: 'Building reduced-resolution preview' } as const;
const DEFAULT_VIEW: [number, number] = [120, 15];

type State =
  | { k: 'idle' }
  | { k: 'working'; p: VizProgress | null; since: number }
  | { k: 'empty'; r: VizResult }
  | { k: 'ready'; r: VizResult }
  | { k: 'error'; message: string };

/**
 * Interactive 3D view of a binary mask.
 * DISPLAY ONLY: it renders a separate reduced-resolution copy (block-max pooled, same physical extent and orientation).
 * No value shown by this component is a measurement; every reported geometry number comes from the backend on the
 * original mask. The source file is read, never modified or resampled.
 */
export function Mask3DView({ source, label }: { source: Blob | null; label: string }) {
  const [state, setState] = useState<State>(() => {
    const hit = source ? cachedViz(source, MAX_DIM) : undefined;
    return hit ? (hit.sourceForegroundVoxels === 0 ? { k: 'empty', r: hit } : { k: 'ready', r: hit }) : { k: 'idle' };
  });
  const abort = useRef<AbortController | null>(null);

  // A different mask (new case / new upload) resets the view; a cached preview for the same Blob is reused instantly.
  useEffect(() => {
    abort.current?.abort();
    const hit = source ? cachedViz(source, MAX_DIM) : undefined;
    setState(hit ? (hit.sourceForegroundVoxels === 0 ? { k: 'empty', r: hit } : { k: 'ready', r: hit }) : { k: 'idle' });
    return () => abort.current?.abort();
  }, [source]);

  const start = useCallback(async () => {
    if (!source) return;
    abort.current?.abort();
    const ac = new AbortController(); abort.current = ac;
    setState({ k: 'working', p: null, since: performance.now() });
    try {
      const r = await prepareViz(source, MAX_DIM, (p) => setState((s) => (s.k === 'working' ? { ...s, p } : s)), ac.signal);
      setState(r.sourceForegroundVoxels === 0 ? { k: 'empty', r } : { k: 'ready', r });
    } catch (e) {
      if (e instanceof DOMException && e.name === 'AbortError') { setState({ k: 'idle' }); return; }
      setState({ k: 'error', message: e instanceof Error ? e.message : String(e) });
    }
  }, [source]);

  return (
    <div className="mask3d">
      {!source && <p className="muted">No mask is held in this browser session for this case, so no 3D view is available. Run the analysis again in this session, or use the external-mask panel below.</p>}
      {source && state.k === 'idle' && (
        <div className="mask3d-idle">
          <button type="button" className="btn btn-primary" onClick={start}><Box size={15} aria-hidden /> Show 3D view</button>
          <span className="muted small">Builds a reduced-resolution display copy in a background thread; nothing is sent to the server and the original mask is untouched.</span>
        </div>
      )}
      {state.k === 'working' && <Working s={state} onCancel={() => abort.current?.abort()} />}
      {state.k === 'error' && (
        <div><Note tone="bad"><strong>3D preview unavailable.</strong> {state.message} The geometry measurements on this page are unaffected.</Note>
          <button type="button" className="btn" onClick={start}>Try again</button></div>
      )}
      {state.k === 'empty' && <Note>The mask contains no foreground voxels, so there is nothing to draw. This describes this prediction only; it does not indicate the absence of tumour.</Note>}
      {state.k === 'ready' && <Scene r={state.r} label={label} />}
    </div>
  );
}

function Working({ s, onCancel }: { s: Extract<State, { k: 'working' }>; onCancel: () => void }) {
  const [, tick] = useState(0);
  useEffect(() => { const t = setInterval(() => tick((n) => n + 1), 500); return () => clearInterval(t); }, []);
  const stage = s.p ? STAGE_LABEL[s.p.stage] : 'Starting background worker';
  const frac = s.p && s.p.stage === 'downsample' ? s.p.fraction * 100 : null;
  return (
    <div role="status" aria-live="polite">
      <p className="small"><strong>{stage}…</strong> <span className="muted">{((performance.now() - s.since) / 1000).toFixed(1)} s</span></p>
      <ProgressBar value={frac} label="Preparing 3D preview" />
      <button type="button" className="btn" onClick={onCancel}>Cancel</button>
    </div>
  );
}

function Scene({ r, label }: { r: VizResult; label: string }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const nvRef = useRef<Niivue | null>(null);
  const [phase, setPhase] = useState<'loading' | 'ready' | 'error'>('loading');
  const [err, setErr] = useState('');

  useEffect(() => {
    let dead = false;
    let url: string | null = null;
    (async () => {
      try {
        const { Niivue, SLICE_TYPE } = await import('@niivue/niivue'); // WebGL library loaded only when a 3D view is requested
        if (dead || !canvas.current) return;
        const nv = new Niivue({ backColor: [0.03, 0.04, 0.04, 1], isColorbar: false, show3Dcrosshair: false, dragAndDropEnabled: false });
        nvRef.current = nv;
        await nv.attachToCanvas(canvas.current);
        if (dead) return;
        nv.setSliceType(SLICE_TYPE.RENDER);
        url = URL.createObjectURL(new Blob([r.buffer], { type: 'application/octet-stream' }));
        await nv.loadVolumes([{ url, name: 'mask_preview.nii', colormap: 'red', opacity: 1, cal_min: 0, cal_max: 255 }]);
        if (dead) return;
        nv.setRenderAzimuthElevation(DEFAULT_VIEW[0], DEFAULT_VIEW[1]);
        nv.drawScene();
        setPhase('ready');
      } catch (e) {
        if (!dead) { setErr(e instanceof Error ? e.message : String(e)); setPhase('error'); }
      }
    })();
    return () => {
      dead = true;
      if (url) URL.revokeObjectURL(url);
      // release the GPU context now; browsers cap the number of live WebGL contexts
      nvRef.current?.gl?.getExtension('WEBGL_lose_context')?.loseContext();
      nvRef.current = null;
    };
  }, [r]);

  return (
    <div>
      {phase === 'error' && <Note tone="bad"><strong>3D rendering failed.</strong> {err} This usually means WebGL2 is unavailable in this browser. The geometry measurements on this page are unaffected.</Note>}
      {phase === 'loading' && <p className="small muted" role="status">Starting 3D renderer…</p>}
      <canvas ref={canvas} className="mask3d-canvas" role="img" aria-label={`${label}: interactive 3D view of the mask`} style={phase === 'error' ? { display: 'none' } : undefined} />
      <div className="mask3d-bar">
        <button type="button" className="btn" disabled={phase !== 'ready'} onClick={() => { const nv = nvRef.current; if (nv) { nv.setRenderAzimuthElevation(...DEFAULT_VIEW); nv.drawScene(); } }}><RotateCcw size={14} aria-hidden /> Reset view</button>
        <button type="button" className="btn" disabled={phase !== 'ready'} onClick={() => nvRef.current?.saveScene(`${label.replace(/\W+/g, '_')}_3d.png`)}><Camera size={14} aria-hidden /> Save image</button>
        <span className="muted small">Drag to rotate · scroll to zoom</span>
      </div>
      <p className="small muted mask3d-note" data-testid="mask3d-note">
        Display copy: {r.vizDims.join(' × ')} voxels showing the mask's bounding box plus a margin ({r.cropSize.join(' × ')} voxels cut from the {r.sourceDims.join(' × ')} grid),
        {r.factor === 1 ? ' at full resolution (no reduction needed)' : ` reduced by a factor of ${r.factor} per axis (a coarse voxel is shown if any voxel in its block is set)`};
        same orientation and voxel proportions. Source mask: <span data-testid="mask3d-voxels">{r.sourceForegroundVoxels}</span> non-zero voxels. Prepared in {(r.stageMs.decode + r.stageMs.downsample).toFixed(0)} ms in a background thread.
        <strong> Used for drawing only: every measurement on this page comes from the original, full-resolution mask.</strong>
      </p>
    </div>
  );
}
