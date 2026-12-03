import { Gunzip } from 'fflate';
import { MODALITIES, MODALITY_LABEL, type Modality } from '../api/types';

/** Subset of the NIfTI-1 header read client-side as an advisory pre-check. The backend validation is authoritative. */
export interface NiftiHeaderInfo {
  dims: number[];            // spatial dims (3)
  spacing: number[];         // pixdim[1..3] in header units
  datatype: number;
  sformCode: number;
  qformCode: number;
  sformRows: number[][] | null; // srow_x/y/z when sform_code > 0
}

export interface FileValidation {
  name: string;
  size: number;
  ok: boolean;
  problems: string[];
  header: NiftiHeaderInfo | null;
}

async function firstBytes(file: File, n: number): Promise<Uint8Array> {
  const gz = /\.nii\.gz$/i.test(file.name);
  const raw = new Uint8Array(await file.slice(0, gz ? 1 << 16 : n).arrayBuffer());
  if (!gz) return raw;
  const out: Uint8Array[] = [];
  let len = 0;
  const g = new Gunzip((chunk) => { if (len < n) { out.push(chunk); len += chunk.length; } });
  try { g.push(raw, false); } catch (e) { throw new Error(`not a valid gzip stream (${e instanceof Error ? e.message : String(e)})`); }
  const all = new Uint8Array(len);
  let o = 0; for (const c of out) { all.set(c, o); o += c.length; }
  return all;
}

export async function readNiftiHeader(file: File): Promise<NiftiHeaderInfo> {
  const b = await firstBytes(file, 352);
  if (b.length < 348) throw new Error('file is too short to contain a NIfTI-1 header');
  const v = new DataView(b.buffer, b.byteOffset, b.byteLength);
  let le = true;
  if (v.getInt32(0, true) !== 348) {
    if (v.getInt32(0, false) !== 348) throw new Error('not a NIfTI-1 file (header size is not 348)');
    le = false;
  }
  const ndim = v.getInt16(40, le);
  if (ndim < 3 || ndim > 4) throw new Error(`expected a 3D volume, found ${ndim} dimensions`);
  const dims = [1, 2, 3].map((i) => v.getInt16(40 + 2 * i, le));
  const spacing = [1, 2, 3].map((i) => v.getFloat32(76 + 4 * i, le));
  const sformCode = v.getInt16(254, le);
  const qformCode = v.getInt16(252, le);
  const rows = sformCode > 0 ? [280, 296, 312].map((o) => [0, 1, 2, 3].map((k) => v.getFloat32(o + 4 * k, le))) : null;
  return { dims, spacing, datatype: v.getInt16(70, le), sformCode, qformCode, sformRows: rows };
}

export async function validateFile(file: File): Promise<FileValidation> {
  const problems: string[] = [];
  if (!/\.nii(\.gz)?$/i.test(file.name)) problems.push('File name must end in .nii or .nii.gz.');
  if (file.size === 0) problems.push('File is empty.');
  let header: NiftiHeaderInfo | null = null;
  if (!problems.length) {
    try {
      header = await readNiftiHeader(file);
      if (header.dims.some((d) => d < 1)) problems.push('Header reports a non-positive dimension.');
      if (header.spacing.some((s) => !(s > 0) || !Number.isFinite(s))) problems.push('Header reports a non-positive or non-finite voxel spacing.');
    } catch (e) {
      problems.push(e instanceof Error ? e.message[0].toUpperCase() + e.message.slice(1) + '.' : 'Unreadable header.');
    }
  }
  return { name: file.name, size: file.size, ok: problems.length === 0, problems, header };
}

const AFFINE_TOL = 1e-3;

/** Cross-file compatibility pre-check. Never resamples or "fixes" anything; it only reports. */
export function compatibility(v: Partial<Record<Modality, FileValidation>>): string[] {
  const present = MODALITIES.filter((m) => v[m]?.header);
  if (present.length < 2) return [];
  const ref = v[present[0]]!.header!;
  const out: string[] = [];
  for (const m of present.slice(1)) {
    const h = v[m]!.header!;
    if (h.dims.join('x') !== ref.dims.join('x')) out.push(`${MODALITY_LABEL[m]} has dimensions ${h.dims.join('×')} but ${MODALITY_LABEL[present[0]]} has ${ref.dims.join('×')}.`);
    if (h.spacing.some((s, i) => Math.abs(s - ref.spacing[i]) > 1e-3)) out.push(`${MODALITY_LABEL[m]} voxel spacing ${h.spacing.map((s) => s.toFixed(3)).join('×')} differs from ${MODALITY_LABEL[present[0]]} ${ref.spacing.map((s) => s.toFixed(3)).join('×')}.`);
    if (h.sformRows && ref.sformRows) {
      const d = Math.max(...h.sformRows.flatMap((r, i) => r.map((x, k) => Math.abs(x - ref.sformRows![i][k]))));
      if (d > AFFINE_TOL) out.push(`${MODALITY_LABEL[m]} sform affine differs from ${MODALITY_LABEL[present[0]]} (max element difference ${d.toPrecision(3)}).`);
    } else if (!h.sformRows !== !ref.sformRows) out.push(`${MODALITY_LABEL[m]} and ${MODALITY_LABEL[present[0]]} differ in whether an sform affine is set; the backend will compare the effective affines.`);
  }
  return out;
}
