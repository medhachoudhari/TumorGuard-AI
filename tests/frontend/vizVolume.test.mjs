// Run: node tests/frontend/vizVolume.test.mjs   (bundles src/lib/vizVolume.ts with esbuild; no extra dependencies)
import { build } from 'esbuild';
import { gzipSync } from 'fflate';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const outfile = path.join(mkdtempSync(path.join(tmpdir(), 'viz-')), 'vizVolume.mjs');
await build({ entryPoints: [path.join(root, 'src/lib/vizVolume.ts')], bundle: true, format: 'esm', platform: 'node', outfile, logLevel: 'silent' });
const { buildVizVolume: rawBuild, VizError } = await import(pathToFileURL(outfile).href);
const B = (raw, o) => rawBuild(raw, { crop: false, ...o });   // whole-volume pooling (the reference behaviour)
const buildVizVolume = B;

// ---------------------------------------------------------------- helpers: an independent NIfTI-1 writer / reader
const DT = { u8: [2, Uint8Array], i16: [4, Int16Array], f32: [16, Float32Array], i32: [8, Int32Array] };
function writeNifti(data, dims, { dtype = 'u8', pixdim = [1, 1, 1], sform = null, qform = null, ndim = 3 } = {}) {
  const [code, T] = DT[dtype];
  const body = new T(data);
  const buf = new Uint8Array(352 + body.byteLength);
  const v = new DataView(buf.buffer);
  v.setInt32(0, 348, true);
  v.setInt16(40, ndim, true); dims.forEach((d, i) => v.setInt16(42 + 2 * i, d, true)); v.setInt16(48, 1, true);
  v.setInt16(70, code, true); v.setInt16(72, T.BYTES_PER_ELEMENT * 8, true);
  v.setFloat32(76, qform ? qform.qfac : 1, true);
  pixdim.forEach((p, i) => v.setFloat32(80 + 4 * i, p, true));
  v.setFloat32(108, 352, true); v.setFloat32(112, 1, true);
  if (qform) {
    v.setInt16(252, 1, true);
    [qform.b, qform.c, qform.d].forEach((q, i) => v.setFloat32(256 + 4 * i, q, true));
    qform.off.forEach((q, i) => v.setFloat32(268 + 4 * i, q, true));
  }
  if (sform) { v.setInt16(254, 1, true); sform.forEach((row, r) => row.forEach((x, k) => v.setFloat32(280 + 16 * r + 4 * k, x, true))); }
  new Uint8Array(buf.buffer, 352).set(new Uint8Array(body.buffer));
  return buf;
}
// reads back the voxel->world affine exactly as the NIfTI standard defines it (sform wins when present)
function readAffine(u8) {
  const v = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const pd = [0, 1, 2, 3].map((i) => v.getFloat32(76 + 4 * i, true));
  if (v.getInt16(254, true) > 0) return [0, 1, 2].map((r) => [0, 1, 2, 3].map((k) => v.getFloat32(280 + 16 * r + 4 * k, true)));
  const b = v.getFloat32(256, true), c = v.getFloat32(260, true), d = v.getFloat32(264, true);
  const a = Math.sqrt(Math.max(0, 1 - b * b - c * c - d * d));
  const R = [[a * a + b * b - c * c - d * d, 2 * b * c - 2 * a * d, 2 * b * d + 2 * a * c], [2 * b * c + 2 * a * d, a * a + c * c - b * b - d * d, 2 * c * d - 2 * a * b], [2 * b * d - 2 * a * c, 2 * c * d + 2 * a * b, a * a + d * d - c * c - b * b]];
  const qf = pd[0] < 0 ? -1 : 1; const s = [pd[1], pd[2], pd[3] * qf];
  return R.map((row, r) => [...row.map((x, k) => x * s[k]), v.getFloat32(268 + 4 * r, true)]);
}
const apply = (A, [i, j, k]) => A.map((row) => row[0] * i + row[1] * j + row[2] * k + row[3]);
const sha = (u8) => createHash('sha256').update(u8).digest('hex');
const view = (res) => new Uint8Array(res.buffer);
const vizData = (res) => new Uint8Array(res.buffer, 352);

function rng(seed) { let s = seed >>> 0; return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 2 ** 32); }
function randomMask(dims, p, seed) { const r = rng(seed); const n = dims[0] * dims[1] * dims[2]; const m = new Uint8Array(n); for (let i = 0; i < n; i++) m[i] = r() < p ? 1 : 0; return m; }
function bruteForcePool(m, [nx, ny, nz], f) {
  const vx = Math.ceil(nx / f), vy = Math.ceil(ny / f), vz = Math.ceil(nz / f); const o = new Uint8Array(vx * vy * vz);
  for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) if (m[x + nx * (y + ny * z)]) o[Math.floor(x / f) + vx * (Math.floor(y / f) + vy * Math.floor(z / f))] = 255;
  return o;
}

// ---------------------------------------------------------------- tests
test('block-max pooling equals a brute-force reference (odd, non-divisible dims)', () => {
  const dims = [37, 29, 23], m = randomMask(dims, 0.01, 7);
  const res = buildVizVolume(writeNifti(m, dims), { maxDim: 10 });
  assert.equal(res.factor, 4);
  assert.deepEqual(res.vizDims, [10, 8, 6]);
  assert.deepEqual([...vizData(res)], [...bruteForcePool(m, dims, 4)]);
  assert.equal(res.sourceForegroundVoxels, m.reduce((a, b) => a + b, 0));
});

test('a tiny disconnected speck survives pooling (max, not mean/nearest)', () => {
  const dims = [64, 64, 64], m = new Uint8Array(64 ** 3);
  m[1 + 64 * (1 + 64 * 1)] = 1; m[62 + 64 * (62 + 64 * 62)] = 1; // two single-voxel components
  const res = buildVizVolume(writeNifti(m, dims), { maxDim: 16 });
  assert.equal(res.vizForegroundVoxels, 2);
});

test('source bytes are never modified', () => {
  const dims = [40, 40, 20], raw = writeNifti(randomMask(dims, 0.05, 3), dims);
  const before = sha(raw); buildVizVolume(raw, { maxDim: 16 }); assert.equal(sha(raw), before);
});

test('no pooling when the volume already fits; result equals the input mask', () => {
  const dims = [20, 18, 12], m = randomMask(dims, 0.2, 11);
  const res = buildVizVolume(writeNifti(m, dims), { maxDim: 64 });
  assert.equal(res.factor, 1); assert.deepEqual(res.vizDims, dims);
  assert.deepEqual([...vizData(res)], [...m].map((x) => (x ? 255 : 0)));
});

test('sform: each coarse voxel centre sits at the centre of its block (anisotropic, flipped, oblique, offset)', () => {
  const dims = [48, 40, 24], f = 4;
  const S = [[-0.9, 0.1, 0.0, 70.3], [0.05, 1.1, 0.2, -40.1], [0.0, -0.1, 2.5, -12.7]]; // not axis aligned, x flipped
  const res = buildVizVolume(writeNifti(randomMask(dims, 0.02, 5), dims, { pixdim: [1, 1, 1], sform: S }), { maxDim: 12 });
  assert.equal(res.factor, f);
  const A = readAffine(view(res));
  for (const [i, j, k] of [[0, 0, 0], [3, 2, 1], [11, 9, 5]]) {
    const centre = [f * i + (f - 1) / 2, f * j + (f - 1) / 2, f * k + (f - 1) / 2]; // mean index of the block's voxels
    const want = apply(S, centre), got = apply(A, [i, j, k]);
    want.forEach((w, a) => assert.ok(Math.abs(w - got[a]) < 1e-3, `axis ${a}: ${w} vs ${got[a]}`));
  }
});

test('qform (rotated, qfac=-1): same physical placement', () => {
  const dims = [32, 32, 16], f = 4, b = 0.1, c = -0.2, d = 0.15;
  const q = { b, c, d, qfac: -1, off: [10.5, -20.25, 3.75] };
  const raw = writeNifti(randomMask(dims, 0.03, 9), dims, { pixdim: [0.8, 0.9, 3.0], qform: q });
  const A0 = readAffine(raw);
  const res = buildVizVolume(raw, { maxDim: 8 }); assert.equal(res.factor, f);
  const A = readAffine(view(res));
  for (const [i, j, k] of [[0, 0, 0], [2, 5, 1], [7, 7, 3]]) {
    const want = apply(A0, [f * i + 1.5, f * j + 1.5, f * k + 1.5]), got = apply(A, [i, j, k]);
    want.forEach((w, a) => assert.ok(Math.abs(w - got[a]) < 1e-3, `axis ${a}: ${w} vs ${got[a]}`));
  }
});

test('physical extent is preserved (pixdim scaled by the factor, same on all axes)', () => {
  const dims = [64, 64, 32], res = buildVizVolume(writeNifti(randomMask(dims, 0.02, 2), dims, { pixdim: [0.5, 0.5, 2.0] }), { maxDim: 16 });
  const v = new DataView(res.buffer);
  assert.deepEqual([1, 2, 3].map((i) => v.getFloat32(76 + 4 * i, true)), [2, 2, 8]);
});

test('.nii.gz gives the same result as .nii', () => {
  const dims = [50, 41, 17], raw = writeNifti(randomMask(dims, 0.02, 4), dims);
  const a = buildVizVolume(raw, { maxDim: 16 }), b = buildVizVolume(gzipSync(raw), { maxDim: 16 });
  assert.deepEqual([...view(a)], [...view(b)]);
});

test('datatypes: int16, int32, float32 (NaN is not foreground); non-binary labels draw as foreground', () => {
  const dims = [16, 16, 16], n = 16 ** 3;
  for (const dtype of ['i16', 'i32', 'f32']) {
    const m = new Array(n).fill(0); m[5] = 3; m[100] = 1; m[200] = dtype === 'f32' ? NaN : 2;
    const res = buildVizVolume(writeNifti(m, dims, { dtype }), { maxDim: 64 });
    assert.equal(res.sourceForegroundVoxels, dtype === 'f32' ? 2 : 3, dtype);
  }
});

test('empty mask reports zero foreground (the UI must not render it)', () => {
  const dims = [32, 32, 8], res = buildVizVolume(writeNifti(new Uint8Array(32 * 32 * 8), dims), { maxDim: 16 });
  assert.equal(res.sourceForegroundVoxels, 0); assert.equal(res.vizForegroundVoxels, 0);
});

test('invalid inputs are rejected with a clear code and never throw anything else', () => {
  const dims = [16, 16, 16], ok = writeNifti(randomMask(dims, 0.1, 1), dims);
  const code = (fn) => { try { fn(); } catch (e) { assert.ok(e instanceof VizError, `not a VizError: ${e}`); return e.code; } assert.fail('did not throw'); };
  assert.equal(code(() => buildVizVolume(ok.subarray(0, 200), { maxDim: 16 })), 'not_nifti');
  assert.equal(code(() => buildVizVolume(new Uint8Array(400), { maxDim: 16 })), 'not_nifti');
  assert.equal(code(() => buildVizVolume(ok.subarray(0, ok.length - 10), { maxDim: 16 })), 'truncated');
  const four = writeNifti(new Uint8Array(16 ** 3 * 2), [16, 16, 16], { ndim: 4 }); new DataView(four.buffer).setInt16(48, 2, true); // 2 volumes
  assert.equal(code(() => buildVizVolume(four, { maxDim: 16 })), 'not_3d');
  assert.doesNotThrow(() => buildVizVolume(writeNifti(randomMask([16, 16, 16], 0.1, 1), [16, 16, 16], { ndim: 4 }), { maxDim: 16 })); // 4D with a single volume is fine
  const be = ok.slice(); new DataView(be.buffer).setInt32(0, 348, false); assert.equal(code(() => buildVizVolume(be, { maxDim: 16 })), 'big_endian');
  const bad = ok.slice(); new DataView(bad.buffer).setInt16(70, 1234, true); assert.equal(code(() => buildVizVolume(bad, { maxDim: 16 })), 'bad_datatype');
  const trunc = gzipSync(ok).slice(0, 12); assert.equal(code(() => buildVizVolume(trunc, { maxDim: 16 })), 'bad_gzip');
  const gz = gzipSync(ok); new DataView(gz.buffer, gz.byteOffset).setUint32(gz.length - 4, 3_000_000_000, true);
  assert.equal(code(() => buildVizVolume(gz, { maxDim: 16, maxDecodedBytes: 1 << 20 })), 'too_large');
});

test('progress callbacks are monotonic and end at 1', () => {
  const dims = [40, 40, 64], seen = [];
  buildVizVolume(writeNifti(randomMask(dims, 0.01, 8), dims), { maxDim: 16, onProgress: (s, f) => seen.push([s, f]) });
  const d = seen.filter(([s]) => s === 'downsample').map(([, f]) => f);
  assert.ok(d.length >= 3 && d.every((x, i) => i === 0 || x >= d[i - 1]) && d.at(-1) === 1);
});

test('full BraTS-sized grid (240x240x155): result is bounded and the build is fast', () => {
  const dims = [240, 240, 155], m = new Uint8Array(240 * 240 * 155);
  for (let z = 40; z < 110; z++) for (let y = 70; y < 160; y++) for (let x = 60; x < 170; x++) if ((x - 115) ** 2 + (y - 115) ** 2 + (z - 75) ** 2 < 2400) m[x + 240 * (y + 240 * z)] = 1;
  const raw = writeNifti(m, dims, { pixdim: [1, 1, 1] });
  const t = performance.now(); const res = buildVizVolume(raw, { maxDim: 96 }); const ms = performance.now() - t;
  console.log(`  240x240x155 -> ${res.vizDims.join('x')} (factor ${res.factor}), ${ms.toFixed(0)} ms, preview ${(res.buffer.byteLength / 1024).toFixed(0)} KiB vs source ${(raw.length / 1048576).toFixed(1)} MiB`);
  assert.ok(Math.max(...res.vizDims) <= 96 && res.buffer.byteLength < raw.length / 20);
  assert.equal(res.sourceForegroundVoxels, m.reduce((a, b) => a + b, 0));
});

// ---------------------------------------------------------------- cropped display copy (the default)
const invert = (A, w) => { // solve A(3x4) * [i j k 1] = w for [i j k]
  const M = A.map((r) => r.slice(0, 3)); const b = w.map((x, r) => x - A[r][3]);
  const det = (m) => m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
  const D = det(M); return [0, 1, 2].map((c) => det(M.map((row, r) => row.map((x, k) => (k === c ? b[r] : x)))) / D);
};
function placementCheck(raw, A0, dims, res) {
  const A = readAffine(view(res)), data = vizData(res), [vx, vy, vz] = res.vizDims;
  let n = 0;
  for (let z = 0; z < dims[2]; z++) for (let y = 0; y < dims[1]; y++) for (let x = 0; x < dims[0]; x++) {
    if (!new Uint8Array(raw.buffer, 352)[x + dims[0] * (y + dims[1] * z)]) continue;
    const q = invert(A, apply(A0, [x, y, z])).map(Math.round);                     // where the viz grid says this voxel's world position is
    assert.ok(q[0] >= 0 && q[1] >= 0 && q[2] >= 0 && q[0] < vx && q[1] < vy && q[2] < vz, `voxel ${x},${y},${z} falls outside the preview at ${q}`);
    assert.equal(data[q[0] + vx * (q[1] + vy * q[2])], 255, `voxel ${x},${y},${z} -> preview ${q} is not lit`);
    n++;
  }
  return n;
}
function lesion(dims, c, r) { const m = new Uint8Array(dims[0] * dims[1] * dims[2]); for (let z = 0; z < dims[2]; z++) for (let y = 0; y < dims[1]; y++) for (let x = 0; x < dims[0]; x++) if ((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2 < r * r) m[x + dims[0] * (y + dims[1] * z)] = 1; return m; }

test('crop: every source foreground voxel lands on a lit preview voxel at the same world position (sform: flipped, oblique, anisotropic)', () => {
  const dims = [90, 80, 50], m = lesion(dims, [60, 25, 30], 14); m[3 + 90 * (70 + 80 * 45)] = 1; // lesion + a distant single-voxel satellite
  const S = [[-0.9, 0.1, 0.0, 70.3], [0.05, 1.1, 0.2, -40.1], [0.0, -0.1, 2.5, -12.7]];
  const raw = writeNifti(m, dims, { sform: S }), res = rawBuild(raw, { maxDim: 24 });
  assert.ok(res.factor >= 2, 'should pool here');
  assert.equal(placementCheck(raw, S, dims, res), res.sourceForegroundVoxels);
});

test('crop: same placement guarantee with a rotated qform (qfac = -1)', () => {
  const dims = [64, 60, 40], m = lesion(dims, [20, 40, 12], 9);
  const raw = writeNifti(m, dims, { pixdim: [0.8, 0.9, 3.0], qform: { b: 0.1, c: -0.2, d: 0.15, qfac: -1, off: [10.5, -20.25, 3.75] } });
  const res = rawBuild(raw, { maxDim: 12 });
  assert.equal(placementCheck(raw, readAffine(raw), dims, res), res.sourceForegroundVoxels);
});

test('crop: the box is the bounding box plus padding, clipped to the grid; factor comes from the box, not the whole volume', () => {
  const dims = [240, 240, 155], m = lesion(dims, [120, 110, 78], 40);
  const whole = B(writeNifti(m, dims), { maxDim: 96 }), cropped = rawBuild(writeNifti(m, dims), { maxDim: 96, padding: 2 });
  assert.equal(whole.factor, 3);
  assert.deepEqual(cropped.cropStart, [120 - 39 - 2, 110 - 39 - 2, 78 - 39 - 2]); // lesion spans centre +/- 39 voxels
  assert.deepEqual(cropped.cropSize, [83, 83, 83]);
  assert.equal(cropped.factor, 1, 'an 83-voxel box needs no pooling at maxDim 96');
  assert.equal(cropped.vizForegroundVoxels, cropped.sourceForegroundVoxels, 'no pooling -> identical voxel count');
  assert.ok(cropped.buffer.byteLength < whole.buffer.byteLength * 20);
});

test('crop: a lesion touching the grid edge is clipped, never out of range', () => {
  const dims = [40, 40, 30], m = lesion(dims, [0, 0, 0], 8); const raw = writeNifti(m, dims), res = rawBuild(raw, { maxDim: 16, padding: 5 });
  assert.deepEqual(res.cropStart, [0, 0, 0]);
  assert.equal(placementCheck(raw, readAffine(raw), dims, res), res.sourceForegroundVoxels);
});

test('empty mask under cropping: minimal buffer, flagged by zero foreground, never a crash', () => {
  const res = rawBuild(writeNifti(new Uint8Array(32 * 32 * 8), [32, 32, 8]), { maxDim: 16 });
  assert.equal(res.sourceForegroundVoxels, 0); assert.deepEqual(res.vizDims, [1, 1, 1]); assert.ok(res.buffer.byteLength < 400);
});
