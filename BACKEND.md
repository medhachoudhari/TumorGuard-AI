# TumorGuard Python backend (Phases A–F)

Independent FastAPI + PyTorch service. The React frontend is **not** connected to it and does **not** support 3D output.

> **Model scope:** a 2D U-Net taking 3 channels (FLAIR, T1ce, T2; 128×128 axial slice) and producing **one** output
> channel: binary whole-tumour (any BraTS label > 0) probability. It does **not** output WT/TC/ET. Volume inference
> runs this 2D model slice by slice. Research prototype, **not clinically validated**.

## Setup
Python 3.10+ (tested on 3.13). CPU is sufficient; set `TUMORGUARD_DEVICE=cuda` to use a GPU (untested here).
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
```

## Checkpoint (not committed)
`models/tumorguard_model.pt` (1,896,485 bytes) is git-ignored (`*.pt`) and must not go into normal history. Restore the
original, unmodified file from history and verify it:
```bash
git show ceca4f1:models/tumorguard_model.pt > models/tumorguard_model.pt
sha256sum models/tumorguard_model.pt   # eb50ced634beb064e10d44d8586f555a0207a2b1915157819137c3b268c636fe
```
The repo has no Git LFS tracking configured; set that up deliberately if you want the file versioned.

## Run
```bash
uvicorn server:app --host 127.0.0.1 --port 8000      # API
pytest                                               # tests
python -m tumorguard.cli --flair F.nii.gz --t1ce C.nii.gz --t2 T.nii.gz --out outdir [--num-passes 10] [--batch-size 8] [--seed 0]
    [--no-signal] [--no-uncertainty] [--stability-runs N] [--no-report]
```
The CLI writes `tumor_mask`, `probability`, `slice_available` and (if MC is on) `mc_mean_probability`, `mc_variance`,
`mc_entropy` as `.nii.gz` on the **input grid and affine**, plus `report.json`. Exit code 2 = input rejected (nothing written).

## 3D inference workflow (`tumorguard/volume.py`)
1. **Per-file validation** (`inference.validate_image`): NIfTI-1 signature, readable, exactly 3D, in-plane ≥ 32, voxel cap,
   finite affine of rank 3, positive finite voxel sizes, **no NaN/Inf**, not empty, not constant.
2. **Study validation** (`spatial.validate_study`): same shape → same orientation → same affine (tolerance
   `TUMORGUARD_AFFINE_ATOL`, default 1e-3). **Mismatches are rejected, never resampled or resized independently.**
3. **Reorientation** to the model orientation by axis permutation/flips only (no interpolation).
4. **Eligible slices**: axial slices where *every* modality has ≥ `TUMORGUARD_MIN_BRAIN_FRACTION` (default 0.05) non-zero
   in-plane voxels. Image content only; no ground truth. Others are *unavailable* (not zero).
5. **Historical preprocessing** per slice (resize to 128×128 with anti-aliasing, per-slice z-score over voxels > 0),
   batched (`batch_size`), then a deterministic eval-mode pass and `num_passes` MC Dropout passes (0 disables MC).
6. **Restoration** to the native grid (pixel-centre aligned; linear for probability/MC maps, nearest neighbour for the mask),
   inverse reorientation, reassembly, and a geometry self-check (`output_geometry_check`; failure aborts the request).

### Orientation (important, unverified assumption)
The model was trained on arrays read with `nib.load().get_fdata()` without reorientation. We assume BraTS-native `LPS`
(`TUMORGUARD_MODEL_ORIENTATION`, default `LPS`). This **cannot be verified without the training data**. RAS+
(`as_closest_canonical`) is deliberately *not* used: it would rotate every slice 180° relative to training.
BraTS-style inputs need no reorientation. If the assumption is wrong, predictions on non-LPS data degrade silently.

### Validation error codes
`missing_modality`, `invalid_file_type`, `empty_file`, `file_too_large`, `corrupt_gzip`, `not_nifti1`, `unreadable_nifti`,
`bad_dimensions`, `volume_too_large`, `invalid_affine`, `bad_voxel_spacing`, `non_finite_values`, `empty_volume`,
`constant_volume`, `shape_mismatch`, `orientation_mismatch`, `affine_mismatch`, `no_eligible_slices`,
`segmentation_not_allowed`, `invalid_parameter`, `model_unavailable` (503). Warnings (non-fatal): `oblique_affine`,
`non_square_inplane`, `non_reference_geometry`; info: `reoriented_to_model_space`, `slices_skipped`, `mc_dropout_disabled`;
`empty_prediction` (warning: a model output, not evidence of absence).

## API
- `GET /health`, `GET /model/info` – status; checkpoint hash/metadata and limitations.
- `POST /predict/volume` – multipart `flair`, `t1ce`, `t2`. Query: `num_passes` (0 or ≥2), `batch_size`, `seed`, `format=json|zip`, `geometry=true|false` (default true), `geometry_connectivity=6|18|26` (default 26),
  `signal=true|false`, `uncertainty=true|false` (needs `num_passes>=2`), `stability_runs=0|2..5` (each extra run is a full inference; needs `num_passes>=2`), `report=true|false`.
  Phase D/E/F blocks (`signal_audit`, `uncertainty_audit`, `stability`, `audit_report`) are **additive** response keys; all earlier keys are unchanged.
  `json` returns geometry, processed/skipped slice indices, summary, findings, metadata (checkpoint hash, preprocessing
  config, seed, device, versions, timings), provenance and `output_geometry_check`. `zip` returns the NIfTI volumes above
  (`.nii`) plus `report.json`. A `seg` upload is always rejected. Errors: `{"status":"error","errors":[{code,message,field,severity,details}]}`.
- `POST /geometry/analyze` – multipart `mask` (.nii/.nii.gz, values 0/1; BraTS multi-label masks are rejected, not binarised).
  Query: `connectivity=6|18|26`, `config` (JSON object overriding provisional thresholds; unknown keys are rejected).
  Returns `{"status","audit","disclaimer"}`. Needs no model/checkpoint. The mask is analysed on its own grid and affine.
- `POST /signal/analyze` – multipart `mask` plus any subset of `flair`/`t1ce`/`t2` (same grid; never resampled). Query: `config` (JSON, provisional settings).
- `POST /evaluate/ground-truth` – multipart `prediction`, `ground_truth`, optional `mc_variance` (unbiased form, needs `num_passes>=2`), `mc_mean_probability`, `slice_available`.
  Query: `binarize_ground_truth` (explicit opt-in for BraTS multi-label), `config`. The only endpoint that accepts ground truth; never used for inference.
- `POST /audit/report` – JSON body of previously computed evidence blocks; returns the `AuditReport` (nothing is recomputed).
- `POST /predict` – legacy single-slice endpoint (Phase A). Now shares the volume path's validation and orientation:
  affine mismatches, NaN/Inf and constant volumes are rejected; `slice_index` refers to the axial index in the **model
  orientation**; returned maps are 128×128 model-grid arrays.

## Output structure (`VolumeResult`, native grid, original affine)
| field | type | unavailable slices |
|---|---|---|
| `mask` | uint8 {0,1} | 0 (use `available`) |
| `probability` | float32 [0,1], deterministic eval pass | NaN |
| `mc_mean_probability`, `mc_variance`, `mc_entropy` (nats) | float32, only if `num_passes ≥ 2` | NaN |
| `available` | uint8, 1 = processed slice | 0 |
Also: shape, affine, voxel sizes, source/model axcodes, native axial axis and direction, processed/skipped slice indices
(model-orientation axial index), findings, metadata, raw uncertainty summary. `provenance` separates **model outputs**
(128×128 probabilities and MC statistics) from **post-processing** (reorientation, resampling, 0.5 threshold) and lists what
is *not* applied (smoothing, hole filling, component filtering, calibration, WT/TC/ET). The mask is the 128×128 thresholded
mask upsampled by nearest neighbour; it is not a threshold of the interpolated native probability.

## Performance, memory, concurrency, reproducibility
- Measured here (4 CPU cores, torch 2.15, synthetic 240×240×155, 155 eligible slices): deterministic pass only ≈ 5 s;
  10 MC passes ≈ 64–67 s (Phase D/E/F analyses add ≈ 1–2 s; see `PHASE_DEF_REPORT.md`) (batch 1 and 8), ≈ 85 s (batch 32). Larger batches do **not** help on CPU. Peak RSS ≈ 0.9–1.3 GB.
  GPU performance not measured. MC cost scales linearly with `num_passes`.
- Memory ≈ 4 float32 native volumes per modality-sized array plus 5 model-grid stacks; `TUMORGUARD_MAX_VOXELS` (default 64 M)
  rejects decompression bombs before data is read.
- The model is loaded once at startup; volume work runs in a worker thread under a lock (dropout mode is shared state), so
  concurrent requests are serialised, not interleaved.
- Deterministic prediction is bit-identical across runs for a fixed batch size (verified; across batch sizes only to float
  tolerance). A `seed` fixes MC dropout masks for a fixed `batch_size` and leaves the global RNG untouched; unseeded runs differ.

## Geometry audit (Phase C, `tumorguard/geometry.py`)
Read-only measurements and observations about the **geometry of the predicted mask**. Independent of the model, never modifies,
reorients, resamples or thresholds the mask; every physical quantity comes from the supplied 4x4 affine (anisotropic, flipped,
permuted and oblique grids work; isotropy is never assumed). Entry point: `analyze_mask(mask, affine, config, available, context)`.
Integrated into `run_volume_inference` (`VolumeOptions.geometry`, default on; result in `VolumeResult.geometry_audit` and
`report.json["geometry_audit"]`; a failure becomes a `geometry_audit_failed` warning finding and never aborts inference) and exposed
standalone via `POST /geometry/analyze` and the CLI (`--no-geometry`, `--geometry-connectivity`).

**Not a diagnosis.** No diagnosis, stage, grade or treatment statement; geometric observations are not proof of segmentation error
or correctness; no combined reliability score; MRI-signal and MC-Dropout uncertainty evidence are deliberately kept out of this
module (they will be separate evidence blocks later). **All thresholds are provisional engineering defaults, not clinically
validated** (`GeometryConfig`, listed with `provisional: true, clinically_validated: false` in every report). Severity/priority is
deliberately not assigned (no validated basis). Nothing here has been validated on real BraTS data.

Report keys: `input`, `orientation`, `summary`, `components` (largest first, ids 1..n by voxel count), `spatial`, `observations`
(categories: `normal_geometric_observation`, `potential_geometry_concern`, `unable_to_assess`; each has code, title, explanation,
numeric `evidence`, the provisional `thresholds` used), `observation_counts`, `thresholds`, `limitations`, `timing_s`, `disclaimer`.
Voxel quantities are array indices; mm quantities are affine world coordinates (nibabel convention); the two are never mixed.

| Metric | Definition (V = n·v, v = abs det of affine[:3,:3]) |
|---|---|
| volume | V = n·v mm³ (cm³ = mm³/1000); per component and as fraction of total |
| components | `scipy.ndimage.label`, connectivity 6/18/26 (default 26); ranked by voxel count (ties: scan order) |
| centroid | mean voxel index; world = affine·[index,1] |
| bbox / extent | inclusive voxel bbox; extent_mm = box voxel count × column norm of the affine per axis; world bbox from the 8 box corners (encloses all voxel centres) |
| axial distribution | per-slice voxel count and area along the slice axis derived from the **affine** (not assumed to be the last axis); occupied span, empty gaps |
| distances | centroid-to-centroid (mm); minimum voxel-centre-to-voxel-centre distance to the largest component via boundary voxels (k-d tree) |
| surface area A | marching-cubes (level 0.5) on the zero-padded component crop, vertices mapped to mm by the affine linear part |
| voxel-face area | #fg/bg face transitions × face area `|col_b × col_c|`; staircase upper bound, reported only for transparency |
| surface/volume | A/V (1/mm) |
| sphericity | π^(1/3)(6V)^(2/3)/A; 1 for a sphere. Measured on voxelised ideal shapes: sphere r=15 voxels 0.918, cube 0.831 (ideal 0.806), so values are biased by discretisation and reported unclipped |
| surface ratio | A/A_sphere(V) = 1/sphericity (boundary irregularity indicator) |
| principal axes | covariance C = L(C_idx + I/12)Lᵀ (I/12 = variance of one voxel; keeps 1-voxel-thick objects finite); full axis length 2√(5λᵢ) (equivalent ellipsoid); elongation = major/intermediate, flatness = intermediate/minor, aspect = major/minor |
| extent | n / voxels in the voxel-aligned bbox |
| solidity | V / V_hull; hull of the voxel corners of boundary voxels (≤ 1 by construction) |
| boundary fraction | #boundary voxels (6-neighbour outside) / n |

Provisional indicator defaults (all configurable): small component < 100 mm³ (not the largest); fragmentation ≥ 5 components or largest
fraction < 0.7; extreme shape when elongation ≥ 3, aspect ≥ 5, sphericity ≤ 0.35 or solidity ≤ 0.6; separated component when its
nearest voxel is > 30 mm from the largest; axial discontinuity when ≥ 3 empty slices lie inside the occupied span; shape analysis only for
components with ≥ 30 voxels and ≥ 3 voxels thick. Other flags: component touching the grid edge, component next to a slice the model did
not process (possible truncation by the eligibility rule). `multiple_components` is a *potential concern* only because geometry alone
cannot tell multifocal disease from a fragmented prediction.

Cost guards (reported, never silent): per-component analysis covers the 100 largest components (totals and counts remain exact for all);
shape/surface/distance analysis covers the 20 largest; components with a boundary > 400 000 voxels skip surface/hull/distance.
Measured (4 CPUs): 240×240×155 mask with 150 specks 0.46 s / 52 MiB Python allocations; inside the real pipeline +0.28 s on a 4.4 s run
(peak RSS unchanged, ≈ 0.9 GB); adversarial checkerboard over the whole volume: 4.46 M components 0.4 s / 350 MB (connectivity 6),
one 4.46 M-voxel component 1.3 s / 495 MB (connectivity 26, boundary guard).

Geometry-specific limitations: derived from the binary mask only; no reference distribution exists; masks upsampled from the 128×128 model
grid have staircase edges that inflate surface/boundary measures and make small components resolution-sensitive; connectivity changes
component membership; PCA axes describe an equivalent ellipsoid; the orientation assumed for model inference (LPS) is **unverified** and
no laterality/anatomical-location claim is made; world coordinates describe the supplied affine only.

### Profile and cache of `POST /geometry/analyze`
Profiled before changing anything (4 CPUs, synthetic masks, 240×240×155): `analyze_mask` takes 0.2–0.5 s (largest case: an irregular
20-component lesion, 0.48 s); an uploaded `.nii.gz` costs ≈ 0.7 s end to end (`load_mask` ≈ 0.02 s). It is already vectorised
(`scipy.ndimage.label`, `bincount` moments, one cropped marching-cubes call and one convex hull per analysed component), and the remaining
time is inside C code, so the metric code was **not** rewritten. Responses are ≤ 94 KB. What was added is a bounded in-process LRU cache
(`tumorguard/geometry_cache.py`, 16 finished reports, never masks or MRI data) keyed by SHA-256 of the uploaded file bytes + connectivity +
every resolved config field + filename + voxel limit; failures are never cached. A repeat identical request skips parsing and analysis
(0.79 s → 0.005 s measured in-process) and is flagged by the `X-TumorGuard-Cache: hit|miss` header; the body is byte-identical, and the
`timing_s` inside a cached report describes the original computation. The cache is per process (not shared between workers) and is lost on restart.

## Phases D–F (signal, uncertainty, evidence report)
Full detail, formulas and status labels: **`PHASE_DEF_REPORT.md`**. Summary:
- `tumorguard/signal.py` (D): per-modality intensity of inside / ring (`ring_mm`) / far-field tissue and contrast metrics (median difference, Cohen's d, robust MAD effect, AUC, separation). Read-only; rejects shape/affine/orientation mismatch; never resamples.
- `tumorguard/uncertainty.py`, `stability.py`, `evaluation.py` (E): region-wise MC Dropout statistics (population variance `U=(1/T)Σ(Pₜ−P̄)²`, stored maps use the unbiased form), indecisive fraction, deterministic-vs-MC mask Dice, repeated-run stability, and a separate ground-truth module. Variance is **not** a calibrated error probability.
- `tumorguard/audit_report.py` (F): `AuditReport` of warnings with stable ids, evidence source, measured value, provisional threshold, explanation and limitations; categories `observed_evidence` / `potential_concern` / `unavailable_evidence`. No combined score, no verdict, the mask is never changed.
- Frontend: untouched (it contains no network calls; see the contract in `PHASE_DEF_REPORT.md`).

## Configuration (environment variables)
`TUMORGUARD_CHECKPOINT`, `TUMORGUARD_CHECKPOINT_SHA256` (empty disables the check), `TUMORGUARD_DEVICE`,
`TUMORGUARD_MC_PASSES` (10), `TUMORGUARD_MC_PASSES_MAX` (50), `TUMORGUARD_BATCH_SIZE` (8), `TUMORGUARD_MAX_UPLOAD_MB` (100/file),
`TUMORGUARD_MAX_VOXELS`, `TUMORGUARD_MODEL_ORIENTATION` (LPS), `TUMORGUARD_MIN_BRAIN_FRACTION` (0.05), `TUMORGUARD_AFFINE_ATOL` (1e-3).

## Known limitations
- Binary whole-tumour only; 2D slices are processed independently (no cross-slice context, no 3D consistency).
- Outputs are upsampled from 128×128 predictions; matching dimensions do **not** imply native-resolution accuracy.
- Training orientation (LPS) and training geometry (240×240, 1 mm) are assumptions; non-square or non-BraTS grids are warned about, not corrected.
- The model saw only tumour-containing slices; behaviour on tumour-free slices is unknown. The eligibility threshold is a heuristic.
- Oblique acquisitions use the closest array axes. Modalities are never co-registered.
- The patient split used to train the checkpoint is unknown; no accuracy claim is made. Synthetic tests check geometry and
  plumbing only, not segmentation quality.
- MC Dropout statistics are raw and uncalibrated; stability measures Monte-Carlo noise of the estimator, not correctness.
- All Phase D–F thresholds are provisional measurement settings, not clinical values; nothing has been run on real MRI.

## Not implemented yet
WT/TC/ET labels, calibration (needs a separate validation set), familiarity/OOD, any combined reliability verdict, patient-level evaluation,
frontend integration, validation of the geometry thresholds or of the LPS orientation assumption on real data.
