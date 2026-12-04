import type { VizResult } from './vizVolume';

export type VizStage = 'read' | 'decode' | 'downsample';
export interface VizProgress { stage: VizStage; fraction: number }
export class VizFailure extends Error { constructor(public code: string, message: string) { super(message); this.name = 'VizFailure'; } }

/** Finished previews only, keyed by the Blob object itself (a new upload is a new Blob, so a changed mask can never hit a stale entry)
 *  and by resolution. In-flight work is not shared: cancelling always really cancels. Entries die with their Blob. */
const done = new WeakMap<Blob, Map<number, VizResult>>();

export function cachedViz(blob: Blob, maxDim: number): VizResult | undefined { return done.get(blob)?.get(maxDim); }

/** Builds the display-only preview in a dedicated Web Worker. Rejects with AbortError when `signal` fires (the worker is terminated). */
export function prepareViz(blob: Blob, maxDim: number, onProgress?: (p: VizProgress) => void, signal?: AbortSignal): Promise<VizResult> {
  const hit = cachedViz(blob, maxDim);
  if (hit) return Promise.resolve(hit);
  return new Promise<VizResult>((resolve, reject) => {
    if (signal?.aborted) return reject(new DOMException('cancelled', 'AbortError'));
    let w: Worker;
    try { w = new Worker(new URL('./vizWorker.ts', import.meta.url), { type: 'module' }); }
    catch (e) { return reject(new VizFailure('no_worker', `Web Workers are unavailable in this browser, so the 3D preview cannot be prepared without freezing the page (${e instanceof Error ? e.message : String(e)}).`)); }
    const cleanup = () => { signal?.removeEventListener('abort', onAbort); w.terminate(); };
    const onAbort = () => { cleanup(); reject(new DOMException('cancelled', 'AbortError')); };
    signal?.addEventListener('abort', onAbort, { once: true });
    w.onmessage = (e: MessageEvent) => {
      const m = e.data;
      if (m.type === 'progress') onProgress?.({ stage: m.stage, fraction: m.fraction });
      else if (m.type === 'done') {
        const r = m.result as VizResult;
        let per = done.get(blob); if (!per) done.set(blob, (per = new Map()));
        per.set(maxDim, r);
        cleanup(); resolve(r);
      } else { cleanup(); reject(new VizFailure(m.code ?? 'failed', m.message ?? 'The 3D preview could not be prepared.')); }
    };
    w.onerror = (e) => { cleanup(); reject(new VizFailure('worker_error', e.message || 'The preview worker crashed.')); };
    w.postMessage({ file: blob, maxDim });
  });
}
