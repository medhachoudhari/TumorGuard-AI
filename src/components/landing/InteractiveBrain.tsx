import { useCallback, useEffect, useRef, useState } from 'react';
import { Minus, MousePointerClick, Pause, Play, Plus, RotateCcw } from 'lucide-react';
import { REGIONS, REGION_BY_ID, type RegionId } from './regions';
import { BrainInfoPanel } from './BrainInfoPanel';
import type { BrainScene } from './brainScene';

const MODEL_URL = '/assets/landing/brain-icbm152.glb';
const POSTER_URL = '/assets/landing/brain-poster.webp';

type Phase = 'waiting' | 'loading' | 'ready' | 'fallback';

/**
 * Educational 3D brain (MNI ICBM152 template surface). The three.js module is imported only after first paint, so it
 * never delays the headline, and only when WebGL exists; otherwise a still render is shown and the region list,
 * information panel and keyboard access keep working. Nothing here is connected to TumorGuard's MRI analysis.
 */
export function InteractiveBrain({ reducedMotion }: { reducedMotion: boolean }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const root = useRef<HTMLDivElement>(null);
  const scene = useRef<BrainScene | null>(null);
  const [phase, setPhase] = useState<Phase>('waiting');
  const [progress, setProgress] = useState<number | null>(null);
  const [selected, setSelected] = useState<RegionId | null>(null);
  const [hovered, setHovered] = useState<RegionId | null>(null);
  const [spinning, setSpinning] = useState(!reducedMotion);

  useEffect(() => {
    let dead = false;
    const start = async () => {
      const mod = await import('./brainScene');
      if (dead || !canvas.current) return;
      if (!mod.webglAvailable()) { setPhase('fallback'); return; }
      setPhase('loading');
      try {
        const s = await mod.createBrainScene(canvas.current, {
          url: MODEL_URL, reducedMotion,
          getOverlap: () => {
            const panel = root.current?.querySelector<HTMLElement>('.lp-panel');
            if (!panel || !canvas.current || getComputedStyle(panel).position !== 'absolute') return 0;
            return Math.max(0, canvas.current.getBoundingClientRect().right - panel.getBoundingClientRect().left + 20);
          },
          onProgress: (f) => !dead && setProgress(f),
          onHover: (id) => !dead && setHovered(id),
          onSelect: (id) => !dead && setSelected((cur) => (cur === id ? cur : id)),
          onSlow: () => !dead && setSpinning(false),
        });
        if (dead) { s.dispose(); return; }
        scene.current = s; setPhase('ready');
      } catch (e) {
        console.warn('3D brain unavailable, showing still image.', e);
        if (!dead) setPhase('fallback');
      }
    };
    // Wait for the first paint and an idle moment so the hero text renders first.
    const w = window as Window & { requestIdleCallback?: (cb: () => void, o?: { timeout: number }) => number };
    const kick = () => { if (!dead) void start(); };
    const t = w.requestIdleCallback ? w.requestIdleCallback(kick, { timeout: 900 }) : window.setTimeout(kick, 200);
    return () => {
      dead = true;
      if (!w.requestIdleCallback) clearTimeout(t);
      scene.current?.dispose(); scene.current = null;
    };
  }, [reducedMotion]);

  // Selection drives the camera; the panel and list are the single source of truth.
  useEffect(() => {
    if (!scene.current) return;
    if (selected) { scene.current.select(selected, REGION_BY_ID[selected].view); setSpinning(false); }
    else scene.current.select(null);
  }, [selected, phase]);

  const reset = useCallback(() => { setSelected(null); scene.current?.reset(); setSpinning(!reducedMotion); }, [reducedMotion]);
  const toggleSpin = () => setSpinning((on) => { scene.current?.setAutoRotate(!on); return !on; });

  const onKey = (e: React.KeyboardEvent) => {
    const s = scene.current; if (!s) return;
    const step = e.shiftKey ? 0.35 : 0.15;
    const k = e.key;
    if (k === 'ArrowLeft') s.rotate(-step, 0);
    else if (k === 'ArrowRight') s.rotate(step, 0);
    else if (k === 'ArrowUp') s.rotate(0, -step);
    else if (k === 'ArrowDown') s.rotate(0, step);
    else if (k === '+' || k === '=') s.zoom(0.88);
    else if (k === '-' || k === '_') s.zoom(1.14);
    else if (k === 'r' || k === 'R' || k === 'Escape') reset();
    else if (/^[1-6]$/.test(k)) setSelected(REGIONS[Number(k) - 1].id);
    else return;
    e.preventDefault(); setSpinning(false);
  };

  return (
    <div className="lp-brain" data-phase={phase} ref={root}>
      <div className="lp-stage">
        <div className="lp-stage-glow" aria-hidden />
        {phase === 'fallback' ? (
          <img className="lp-brain-still" src={POSTER_URL} width={900} height={900} alt="Still render of the template brain model, seen from the front left, with the cerebrum, cerebellum and brainstem." />
        ) : (
          <canvas
            ref={canvas} className="lp-canvas" tabIndex={0} onKeyDown={onKey}
            role="application"
            aria-roledescription="interactive 3D model"
            aria-label="Template brain model. Drag or use the arrow keys to rotate, scroll or press plus and minus to zoom, press 1 to 6 to select a region, R to reset."
            aria-describedby="lp-brain-help"
          />
        )}
        {(phase === 'waiting' || phase === 'loading') && (
          <div className="lp-stage-loading" role="status">
            <span className="lp-spinner" aria-hidden />
            <span>{progress != null && progress < 1 ? `Loading 3D model ${Math.round(progress * 100)}%` : 'Preparing 3D model'}</span>
          </div>
        )}
        <div className="lp-stage-hud">
          <p className="lp-hero-hint"><MousePointerClick size={15} aria-hidden /> Select a brain region to explore</p>
          <p id="lp-brain-help" className="lp-stage-help">
            {phase === 'fallback'
              ? 'Interactive 3D is unavailable in this browser (WebGL is off or unsupported). The region list still works.'
              : 'Drag to rotate · scroll or pinch to zoom · click a region'}
          </p>
          <span className="lp-hover-tag" aria-hidden data-on={hovered && hovered !== selected ? '' : undefined}>{hovered ? REGION_BY_ID[hovered].name : ''}</span>
        </div>
        {phase === 'ready' && (
          <div className="lp-stage-tools" role="toolbar" aria-label="3D view controls">
            <button type="button" onClick={() => { scene.current?.zoom(0.85); setSpinning(false); }} aria-label="Zoom in"><Plus size={16} aria-hidden /></button>
            <button type="button" onClick={() => { scene.current?.zoom(1.18); setSpinning(false); }} aria-label="Zoom out"><Minus size={16} aria-hidden /></button>
            {!reducedMotion && <button type="button" onClick={toggleSpin} aria-pressed={spinning} aria-label={spinning ? 'Pause rotation' : 'Resume rotation'}>{spinning ? <Pause size={16} aria-hidden /> : <Play size={16} aria-hidden />}</button>}
            <button type="button" onClick={reset} aria-label="Reset view"><RotateCcw size={16} aria-hidden /><span>Reset</span></button>
          </div>
        )}
      </div>
      <BrainInfoPanel selected={selected} onSelect={setSelected} onClear={reset} />
    </div>
  );
}
