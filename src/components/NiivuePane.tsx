import { useEffect, useImperativeHandle, useRef, forwardRef, useState } from 'react';
import { DRAG_MODE, Niivue, SLICE_TYPE } from '@niivue/niivue';
import { ApiError } from '../api/client';

export interface LayerSpec {
  key: string;                 // stable identity; a changed key or blob rebuilds the volume list
  data: Blob | File;
  name: string;                // must end in .nii / .nii.gz (format detection)
  colormap: string;
  opacity: number;             // 0..1
  visible: boolean;
  calMin?: number;
  calMax?: number;
}
export interface PaneProps {
  layers: LayerSpec[];
  /** axial slice index (0-based, display orientation, inferior → superior) */
  slice: number;
  onSliceCount?: (n: number) => void;
  onSliceChange?: (k: number) => void;
  zoom: number;
  pan: boolean;
  radiological: boolean;
  crosshair: boolean;
  label: string;
  onError?: (e: Error) => void;
}
export interface PaneHandle { screenshot: () => void }

/** One Niivue canvas, axial view only. Controlled by `slice`, `zoom`, `pan`, `radiological`, `crosshair` and per-layer opacity. */
export const NiivuePane = forwardRef<PaneHandle, PaneProps>(function NiivuePane(p, ref) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const nvRef = useRef<Niivue | null>(null);
  const urls = useRef<string[]>([]);
  const dims = useRef<number>(0);
  const [ready, setReady] = useState(false);
  const cb = useRef(p); cb.current = p;
  const sig = p.layers.map((l) => l.key).join('|');

  useImperativeHandle(ref, () => ({ screenshot: () => nvRef.current?.saveScene(`${p.label.replace(/\W+/g, '_')}.png`) }), [p.label]);

  // create once
  useEffect(() => {
    const nv = new Niivue({ backColor: [0.03, 0.04, 0.04, 1], show3Dcrosshair: false, isColorbar: false, crosshairWidth: 1, crosshairColor: [0.85, 0.75, 0.3, 0.8], dragAndDropEnabled: false });
    nvRef.current = nv;
    let dead = false;
    nv.attachToCanvas(canvas.current!).then(() => {
      if (dead) return;
      nv.setSliceType(SLICE_TYPE.AXIAL);
      nv.onLocationChange = (loc: unknown) => {
        const frac = (loc as { frac?: number[] }).frac;
        if (frac && dims.current > 0) cb.current.onSliceChange?.(Math.min(dims.current - 1, Math.max(0, Math.floor(frac[2] * dims.current))));
      };
      setReady(true);
    }).catch((e) => cb.current.onError?.(e instanceof Error ? e : new Error(String(e))));
    return () => { dead = true; urls.current.forEach(URL.revokeObjectURL); urls.current = []; nvRef.current = null; };
  }, []);

  // (re)load volumes when the set of layers changes
  useEffect(() => {
    const nv = nvRef.current; if (!ready || !nv) return;
    let dead = false;
    urls.current.forEach(URL.revokeObjectURL);
    urls.current = cb.current.layers.map((l) => URL.createObjectURL(l.data));
    nv.loadVolumes(cb.current.layers.map((l, i) => ({ url: urls.current[i], name: l.name, colormap: l.colormap, opacity: l.visible ? l.opacity : 0, cal_min: l.calMin, cal_max: l.calMax })))
      .then(() => {
        if (dead) return;
        nv.setSliceType(SLICE_TYPE.AXIAL);
        const d = nv.volumes[0]?.dimsRAS; dims.current = d ? d[3] : 0;
        cb.current.onSliceCount?.(dims.current);
        applySlice(nv, cb.current.slice, dims.current);
      })
      .catch((e) => cb.current.onError?.(e instanceof ApiError ? e : new Error(`Could not render volume: ${e instanceof Error ? e.message : String(e)}`)));
    return () => { dead = true; };
  }, [ready, sig]); // eslint-disable-line react-hooks/exhaustive-deps

  // opacity / visibility
  useEffect(() => {
    const nv = nvRef.current; if (!ready || !nv || nv.volumes.length !== p.layers.length) return;
    p.layers.forEach((l, i) => nv.setOpacity(i, l.visible ? l.opacity : 0));
  });
  useEffect(() => { const nv = nvRef.current; if (ready && nv && dims.current) applySlice(nv, p.slice, dims.current); }, [ready, p.slice]);
  useEffect(() => {
    const nv = nvRef.current; if (!ready || !nv) return;
    nv.scene.pan2Dxyzmm = [0, 0, 0, p.zoom] as typeof nv.scene.pan2Dxyzmm;
    nv.drawScene();
  }, [ready, p.zoom]);
  useEffect(() => { const nv = nvRef.current; if (ready && nv) { nv.opts.dragMode = p.pan ? DRAG_MODE.pan : DRAG_MODE.contrast; } }, [ready, p.pan]);
  useEffect(() => { const nv = nvRef.current; if (ready && nv) nv.setRadiologicalConvention(p.radiological); }, [ready, p.radiological]);
  useEffect(() => { const nv = nvRef.current; if (ready && nv) { nv.setCrosshairWidth(p.crosshair ? 1 : 0); } }, [ready, p.crosshair]);

  return <canvas ref={canvas} className="niivue-canvas" role="img" aria-label={`${p.label}: axial MRI view`} />;
});

function applySlice(nv: Niivue, k: number, n: number) {
  if (!n) return;
  const pos = nv.scene.crosshairPos;
  nv.scene.crosshairPos = [pos[0], pos[1], (Math.min(Math.max(k, 0), n - 1) + 0.5) / n] as typeof pos;
  nv.updateGLVolume();
}
