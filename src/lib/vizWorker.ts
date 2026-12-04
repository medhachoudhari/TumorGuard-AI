/// Web Worker: decompress + parse + block-max pool a mask OFF the main thread. Display data only (see vizVolume.ts).
import { buildVizVolume, VizError } from './vizVolume';

const ctx = self as unknown as { postMessage(m: unknown, t?: Transferable[]): void; onmessage: ((e: MessageEvent) => void) | null };

ctx.onmessage = async (e: MessageEvent<{ file: Blob; maxDim: number }>) => {
  try {
    ctx.postMessage({ type: 'progress', stage: 'read', fraction: 0 });
    const raw = new Uint8Array(await e.data.file.arrayBuffer());
    ctx.postMessage({ type: 'progress', stage: 'read', fraction: 1 });
    const res = buildVizVolume(raw, { maxDim: e.data.maxDim, onProgress: (stage, fraction) => ctx.postMessage({ type: 'progress', stage, fraction }) });
    ctx.postMessage({ type: 'done', result: res }, [res.buffer]); // transfer, no copy
  } catch (err) {
    ctx.postMessage({ type: 'error', code: err instanceof VizError ? err.code : 'failed', message: err instanceof Error ? err.message : String(err) });
  }
};
