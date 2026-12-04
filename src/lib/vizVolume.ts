/**
 * Visualisation-only volume builder for the Geometry Lab 3D view.
 *
 * HARD RULE: the output of this module is for DRAWING ONLY. No number shown as a measurement is ever derived from it;
 * all geometry metrics come from the backend, computed on the original mask at its original resolution.
 *
 * What it does: reads a binary-ish NIfTI-1 mask (.nii or .nii.gz), and builds a SEPARATE, smaller uint8 NIfTI by
 * block-max pooling (a coarse voxel is "on" if any voxel in its block is non-zero, so thin structures and small
 * disconnected components are not erased). The source buffer is never modified. The header of the preview keeps
 * the original orientation: the affine columns are scaled by the pooling factor and the origin is moved to the
 * centre of the first block, so the preview occupies the same physical space as the original.
 *
 * Pure functions, no DOM: runs inside a Web Worker (see vizWorker.ts) and under Node for tests.
 */
import { gunzipSync } from 'fflate';

export class VizError extends Error {
  constructor(public code: string, message: string) { super(message); this.name = 'VizError'; }
}

export interface VizResult {
  /** a complete, valid NIfTI-1 file (uint8, 0 or 255) for the renderer */
  buffer: ArrayBuffer;
  sourceDims: [number, number, number];
  vizDims: [number, number, number];
  /** integer block size applied to every axis (uniform, so aspect ratio is preserved) */
  factor: number;
  /** source-grid index of the first voxel of the displayed crop, and its size (the preview shows the mask's bounding box plus a margin) */
  cropStart: [number, number, number];
  cropSize: [number, number, number];
  sourceForegroundVoxels: number;
  vizForegroundVoxels: number;
  stageMs: { decode: number; downsample: number };
}

export interface VizOptions {
  /** the longest axis of the preview is at most this many voxels */
  maxDim: number;
  /** refuse inputs whose decompressed size exceeds this (decompression-bomb / memory guard) */
  maxDecodedBytes?: number;
  /** show only the mask's bounding box plus `padding` source voxels (default true) so the object fills the view and gets the resolution */
  crop?: boolean;
  padding?: number;
  onProgress?: (stage: 'decode' | 'downsample', fraction: number) => void;
}

const BYTES: Record<number, number> = { 2: 1, 256: 1, 4: 2, 512: 2, 8: 4, 768: 4, 16: 4, 64: 8 };
export const DEFAULT_MAX_DECODED_BYTES = 1 << 30; // 1 GiB

const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());

function decode(raw: Uint8Array, maxBytes: number): Uint8Array {
  if (raw.length >= 2 && raw[0] === 0x1f && raw[1] === 0x8b) {
    if (raw.length < 18) throw new VizError('bad_gzip', 'The gzip stream is truncated.');
    // ISIZE (last 4 bytes) is the uncompressed size mod 2^32: a cheap pre-check against absurd allocations.
    const isize = new DataView(raw.buffer, raw.byteOffset + raw.length - 4, 4).getUint32(0, true);
    if (isize > maxBytes) throw new VizError('too_large', `The decompressed mask would be ${(isize / 1048576).toFixed(0)} MiB, above the ${(maxBytes / 1048576).toFixed(0)} MiB limit for the 3D preview.`);
    try { return gunzipSync(raw); } catch (e) { throw new VizError('bad_gzip', `Could not decompress the file: ${e instanceof Error ? e.message : String(e)}`); }
  }
  return raw;
}

interface Hdr { le: boolean; nx: number; ny: number; nz: number; datatype: number; bytes: number; off: number; pixdim: number[]; }

function parseHeader(b: Uint8Array): Hdr {
  if (b.length < 348) throw new VizError('not_nifti', 'File is too short to contain a NIfTI-1 header.');
  const v = new DataView(b.buffer, b.byteOffset, b.byteLength);
  if (v.getInt32(0, true) !== 348) {
    if (v.getInt32(0, false) === 348) throw new VizError('big_endian', 'Big-endian NIfTI files are not supported by the 3D preview (the backend measurements are not affected).');
    throw new VizError('not_nifti', 'Not a NIfTI-1 file (header size is not 348).');
  }
  const ndim = v.getInt16(40, true);
  if (ndim < 3 || ndim > 4 || (ndim === 4 && v.getInt16(48, true) > 1)) throw new VizError('not_3d', `The 3D preview needs a single 3D volume (found ${ndim} dimensions).`);
  const nx = v.getInt16(42, true), ny = v.getInt16(44, true), nz = v.getInt16(46, true);
  if (nx < 1 || ny < 1 || nz < 1) throw new VizError('bad_dims', `Invalid dimensions ${nx}×${ny}×${nz}.`);
  const datatype = v.getInt16(70, true);
  const bytes = BYTES[datatype];
  if (!bytes) throw new VizError('bad_datatype', `Unsupported NIfTI datatype code ${datatype} for the 3D preview.`);
  const off = Math.max(348, Math.round(v.getFloat32(108, true)));
  const pixdim = [0, 1, 2, 3].map((i) => v.getFloat32(76 + 4 * i, true));
  if (b.length < off + nx * ny * nz * bytes) throw new VizError('truncated', 'The file is shorter than its header says (voxel data is truncated).');
  return { le: true, nx, ny, nz, datatype, bytes, off, pixdim };
}

/** Quaternion-derived rotation*scale (3x3, row-major) as nifti qform defines it. */
function qformLinear(v: DataView, pixdim: number[]): number[] {
  const b = v.getFloat32(256, true), c = v.getFloat32(260, true), d = v.getFloat32(264, true);
  const a = Math.sqrt(Math.max(0, 1 - (b * b + c * c + d * d)));
  const R = [
    a * a + b * b - c * c - d * d, 2 * b * c - 2 * a * d, 2 * b * d + 2 * a * c,
    2 * b * c + 2 * a * d, a * a + c * c - b * b - d * d, 2 * c * d - 2 * a * b,
    2 * b * d - 2 * a * c, 2 * c * d + 2 * a * b, a * a + d * d - c * c - b * b,
  ];
  const qfac = pixdim[0] < 0 ? -1 : 1;
  const s = [pixdim[1], pixdim[2], pixdim[3] * qfac];
  return R.map((r, i) => r * s[i % 3]);
}

function makeNifti(src: Uint8Array, h: Hdr, dims: [number, number, number], f: number, data: Uint8Array, lo: [number, number, number]): ArrayBuffer {
  const out = new Uint8Array(352 + data.length);
  out.set(src.subarray(0, 348), 0); // keep every original header field (orientation, units, codes) ...
  const v = new DataView(out.buffer);
  const shift = (f - 1) / 2; // ... then adjust only what pooling/cropping changes
  const o = [lo[0] + shift, lo[1] + shift, lo[2] + shift]; // source index (fractional) that coarse voxel (0,0,0) is centred on
  v.setInt16(40, 3, true); v.setInt16(42, dims[0], true); v.setInt16(44, dims[1], true); v.setInt16(46, dims[2], true); v.setInt16(48, 1, true);
  for (let i = 4; i < 8; i++) v.setInt16(40 + 2 * i, 1, true);
  v.setInt16(70, 2, true); v.setInt16(72, 8, true); // uint8
  for (let i = 1; i <= 3; i++) v.setFloat32(76 + 4 * i, h.pixdim[i] * f, true);
  v.setFloat32(108, 352, true); v.setFloat32(112, 1, true); v.setFloat32(116, 0, true); // vox_offset, scl_slope, scl_inter
  v.setFloat32(124, 255, true); v.setFloat32(128, 0, true); // cal_max, cal_min
  const sform = v.getInt16(254, true), qform = v.getInt16(252, true);
  if (sform > 0) {
    for (let r = 0; r < 3; r++) {
      const r0 = 280 + 16 * r;
      const m = [0, 1, 2, 3].map((k) => v.getFloat32(r0 + 4 * k, true));
      v.setFloat32(r0, m[0] * f, true); v.setFloat32(r0 + 4, m[1] * f, true); v.setFloat32(r0 + 8, m[2] * f, true);
      v.setFloat32(r0 + 12, m[3] + m[0] * o[0] + m[1] * o[1] + m[2] * o[2], true);
    }
  }
  if (qform > 0) {
    const sv = new DataView(src.buffer, src.byteOffset, src.byteLength);
    const M0 = qformLinear(sv, h.pixdim); // from the ORIGINAL header/pixdim, not the rescaled copy
    for (let r = 0; r < 3; r++) {
      const q = sv.getFloat32(268 + 4 * r, true);
      v.setFloat32(268 + 4 * r, q + M0[3 * r] * o[0] + M0[3 * r + 1] * o[1] + M0[3 * r + 2] * o[2], true);
    }
  }
  out.set(data, 352);
  return out.buffer;
}

export function buildVizVolume(raw: Uint8Array, opts: VizOptions): VizResult {
  const maxDim = Math.max(8, Math.floor(opts.maxDim));
  const t0 = now();
  opts.onProgress?.('decode', 0);
  const src = decode(raw, opts.maxDecodedBytes ?? DEFAULT_MAX_DECODED_BYTES);
  const h = parseHeader(src);
  opts.onProgress?.('decode', 1);
  const t1 = now();

  const { nx, ny, nz, datatype, bytes, off } = h;
  const bufOff = src.byteOffset + off;
  const aligned = bufOff % bytes === 0;
  const body = aligned ? src.buffer : src.buffer.slice(bufOff, bufOff + nx * ny * nz * bytes); // copy only if misaligned
  const base = aligned ? bufOff : 0;
  const n = nx * ny * nz;
  let T: ArrayLike<number>;
  switch (datatype) {
    case 2: T = new Uint8Array(body, base, n); break;
    case 256: T = new Int8Array(body, base, n); break;
    case 4: T = new Int16Array(body, base, n); break;
    case 512: T = new Uint16Array(body, base, n); break;
    case 8: T = new Int32Array(body, base, n); break;
    case 768: T = new Uint32Array(body, base, n); break;
    case 16: T = new Float32Array(body, base, n); break;
    default: T = new Float64Array(body, base, n);
  }
  const plane = nx * ny;

  // pass 1: foreground count and bounding box (NaN is not foreground)
  let fg = 0, bx0 = nx, by0 = ny, bz0 = nz, bx1 = -1, by1 = -1, bz1 = -1;
  for (let z = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      const row = z * plane + y * nx;
      for (let x = 0; x < nx; x++) {
        const val = T[row + x];
        if (val !== 0 && val === val) {
          fg++;
          if (x < bx0) bx0 = x; if (x > bx1) bx1 = x; if (y < by0) by0 = y; if (y > by1) by1 = y; if (z < bz0) bz0 = z; if (z > bz1) bz1 = z;
        }
      }
    }
    if ((z & 31) === 31) opts.onProgress?.('downsample', 0.5 * (z + 1) / nz);
  }
  if (fg === 0) { // nothing to draw: a minimal valid volume, flagged by sourceForegroundVoxels = 0
    opts.onProgress?.('downsample', 1);
    return { buffer: makeNifti(src, h, [1, 1, 1], 1, new Uint8Array(1), [0, 0, 0]), sourceDims: [nx, ny, nz], vizDims: [1, 1, 1], factor: 1, cropStart: [0, 0, 0], cropSize: [nx, ny, nz],
      sourceForegroundVoxels: 0, vizForegroundVoxels: 0, stageMs: { decode: t1 - t0, downsample: now() - t1 } };
  }

  // crop to the bounding box + margin, then choose ONE integer factor for the cropped box (uniform on all axes: aspect ratio preserved)
  const crop = opts.crop !== false, pad = Math.max(0, Math.floor(opts.padding ?? 2));
  const lo: [number, number, number] = crop ? [Math.max(0, bx0 - pad), Math.max(0, by0 - pad), Math.max(0, bz0 - pad)] : [0, 0, 0];
  const hi: [number, number, number] = crop ? [Math.min(nx - 1, bx1 + pad), Math.min(ny - 1, by1 + pad), Math.min(nz - 1, bz1 + pad)] : [nx - 1, ny - 1, nz - 1];
  const size: [number, number, number] = [hi[0] - lo[0] + 1, hi[1] - lo[1] + 1, hi[2] - lo[2] + 1];
  const f = Math.max(1, Math.ceil(Math.max(size[0], size[1], size[2]) / maxDim));
  const vx = Math.ceil(size[0] / f), vy = Math.ceil(size[1] / f), vz = Math.ceil(size[2] / f);
  const out = new Uint8Array(vx * vy * vz);

  // pass 2: block-max pooling inside the box (a coarse voxel is on if ANY voxel of its block is on)
  for (let z = bz0; z <= bz1; z++) {
    const zo = Math.floor((z - lo[2]) / f) * vx * vy;
    for (let y = by0; y <= by1; y++) {
      const row = z * plane + y * nx, yo = zo + Math.floor((y - lo[1]) / f) * vx;
      for (let x = bx0; x <= bx1; x++) {
        const val = T[row + x];
        if (val !== 0 && val === val) out[yo + (((x - lo[0]) / f) | 0)] = 255;
      }
    }
    if (((z - bz0) & 15) === 15) opts.onProgress?.('downsample', 0.5 + 0.5 * (z - bz0 + 1) / (bz1 - bz0 + 1));
  }
  opts.onProgress?.('downsample', 1);
  let vfg = 0; for (let i = 0; i < out.length; i++) if (out[i]) vfg++;
  const t2 = now();
  return {
    buffer: makeNifti(src, h, [vx, vy, vz], f, out, lo),
    sourceDims: [nx, ny, nz], vizDims: [vx, vy, vz], factor: f, cropStart: lo, cropSize: size,
    sourceForegroundVoxels: fg, vizForegroundVoxels: vfg,
    stageMs: { decode: t1 - t0, downsample: t2 - t1 },
  };
}
