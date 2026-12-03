/** Helpers for the float32 NIfTI-1 volumes the backend returns (uncompressed .nii, datatype 16). */
export interface MapStats { blob: Blob; nanCount: number; finiteCount: number; max: number; p995: number }

/** Returns a copy with NaN/Inf voxels (slices the model did not process) replaced by 0, plus display statistics over finite voxels.
 *  The original blob is untouched. Unavailable voxels are therefore drawn as "no value", never as measured zero uncertainty:
 *  the viewer also keeps the slice_available information in its metadata panel. */
export async function prepareFloatMap(blob: Blob): Promise<MapStats> {
  const buf = await blob.arrayBuffer();
  const v = new DataView(buf);
  const le = v.getInt32(0, true) === 348;
  const datatype = v.getInt16(70, le);
  const off = Math.max(348, Math.round(v.getFloat32(108, le)));
  if (datatype !== 16) return { blob, nanCount: 0, finiteCount: 0, max: 1, p995: 1 };
  const n = Math.floor((buf.byteLength - off) / 4);
  const copy = buf.slice(0);
  const a = new Float32Array(copy, off, n);
  let nan = 0, max = 0;
  const sample: number[] = [];
  const stride = Math.max(1, Math.floor(n / 200000));
  for (let i = 0; i < n; i++) {
    const x = a[i];
    if (!Number.isFinite(x)) { a[i] = 0; nan++; continue; }
    if (x > max) max = x;
    if (x > 0 && i % stride === 0) sample.push(x);
  }
  sample.sort((p, q) => p - q);
  const p995 = sample.length ? sample[Math.min(sample.length - 1, Math.floor(sample.length * 0.995))] : max;
  return { blob: new Blob([copy], { type: 'application/octet-stream' }), nanCount: nan, finiteCount: n - nan, max, p995 };
}
