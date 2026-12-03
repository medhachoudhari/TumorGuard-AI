# TumorGuard – Phase D / E / F implementation report

Research prototype. **Not clinically validated. Nothing here has been run on real MRI data.** All tests use synthetic
phantoms (analytic masks, a stub network, or the real checkpoint on phantoms). Thresholds are provisional measurement
settings, never clinical values. No combined reliability score exists and no prediction is labelled correct or incorrect.

Status labels: **[T]** implemented and tested · **[NV]** implemented but not validated on real MRI data · **[P]** partially implemented · **[PL]** planned · **[NI]** not implemented.

## 1. Architecture

| Module | Phase | Role |
|---|---|---|
| `tumorguard/signal.py`, `_regions.py` | D | Read-only signal analysis of a mask against FLAIR/T1ce/T2 |
| `tumorguard/uncertainty.py` | E | Region-wise MC Dropout analysis, stability analysis (pure functions) |
| `tumorguard/stability.py` | E | Orchestrates repeated seeded MC runs (extra runs disable the audits) |
| `tumorguard/evaluation.py` | E | Ground-truth comparison; separate from inference-time uncertainty |
| `tumorguard/audit_report.py` | F | Builds the `AuditReport` from evidence blocks (no recomputation) |
| `tumorguard/schemas.py`, `server.py`, `cli.py`, `volume.py` | integration | Additive response keys, endpoints, flags |

Pipeline order inside `run_volume_inference`: inference → geometry audit → signal audit → uncertainty audit → report.
Each audit is wrapped: a failure becomes a `*_audit_failed` warning finding and never changes the mask or probabilities
(tested: outputs are bit-identical with audits on and off). The checkpoint, the model architecture and the
input/output contract are unchanged (SHA-256 `eb50ced6…c636fe`, verified).

## 2. Formulas

- MC mean `P̄(v)=(1/T)ΣPₜ(v)`; population variance `U(v)=(1/T)Σ(Pₜ(v)−P̄(v))²`. The stored `mc_variance` maps are the
  unbiased form `U_unb=T/(T−1)·U`; Phase E converts exactly with `U=U_unb·(T−1)/T`. Entropy = binary entropy of `P̄` (nats).
- Regions: inside = mask; ring = tissue within `ring_mm` outside the mask (spacing-aware EDT); far field = tissue beyond.
  Uncertainty regions: core, inner band, outer band (width `boundary_band_mm`), far field.
- Indecisive fraction: share of mask voxels with `|P̄−0.5| < decision_halfwidth`.
- Signal contrast (x = inside, y = reference): median/mean difference, ratio of medians, Cohen's d (pooled, ddof=1),
  robust effect `(med_x−med_y)/(1.4826·MAD_y)`, AUC `P(x>y)+½P(x=y)` (average ranks), separation `|2·AUC−1|`.
- Stability: pairwise Dice of per-run mean-probability masks, volume CV, voxels in some-but-not-all runs, between-run std, AUROC of variance vs instability.
- Evaluation: Dice, IoU, precision/recall, volumes, HD95 (95th percentile of pooled symmetric surface distances), Hausdorff, ASSD, AUROC of variance vs error in an ROI; Brier and reliability bins are **descriptive, not calibration**.

## 3. Endpoints

`POST /predict/volume` (new query params `signal`, `uncertainty`, `stability_runs`, `report`; new additive keys
`signal_audit`, `uncertainty_audit`, `stability`, `audit_report`; zip `report.json` gains `audit_report`),
`POST /signal/analyze`, `POST /evaluate/ground-truth`, `POST /audit/report`. Earlier endpoints and keys are unchanged
(regression-tested).

## 4. Feature status

| Feature | Status |
|---|---|
| Signal analysis, contrast metrics, subsampling guard, input rejection (shape/affine/orientation/NaN/empty/all-zero) | [T] [NV] |
| MC Dropout stochasticity verified real (dropout train mode, BatchNorm eval, seeded reproducibility for fixed batch size) | [T] |
| Region-wise uncertainty, indecisive fraction, deterministic-vs-MC Dice | [T] [NV] |
| Stability across seeds (≤5 runs) | [T] [NV] |
| Ground-truth evaluation module and endpoint (incl. explicit multi-label binarisation) | [T] [NV] |
| Audit report: 52 stable warning ids, evidence/threshold/limitations per warning, cross-source rules, missing-evidence section | [T] [NV] |
| Backward-compatible API integration and CLI flags | [T] |
| Documentation of batch-size/seed/config influence | [T] (BACKEND.md, §Performance) |
| Calibration of uncertainty | [NI] – requires a separate validation dataset |
| Validation of any threshold, or of the LPS model-orientation assumption, on real BraTS data | [NI] – user-side check still outstanding |
| WT/TC/ET labels, OOD/familiarity detection, patient-level evaluation | [NI] |
| Frontend integration | [PL] – contract below; frontend untouched |

## 5. Frontend contract (no frontend change was made)

`src/` contains no network calls: the UI is a browser-only simulation and is not connected to this backend. A future
integration should: call `POST /predict/volume?format=json`; render `audit_report` sections as lists grouped by
`category`, show `id`, `title`, `measured`, `thresholds` (labelled provisional) and `limitations` for every warning;
never display a single score or a correct/incorrect label; show `missing_evidence` and `disclaimer` whenever results are shown.

## 6. Tests (247 collected; all pass)

| File | Tests |
|---|---|
| test_signal.py | 25 |
| test_uncertainty.py | 22 |
| test_evaluation.py | 12 |
| test_audit_report.py | 16 |
| test_api_audit.py (pipeline, stability, `/predict/volume`, `/signal/analyze`, `/evaluate/ground-truth`, `/audit/report`) | 16 |
| Earlier phases A–C (api 17, api_geometry 17, api_volume 19, geometry 38, model 12, spatial 25, volume 28) | 156 |

Techniques: analytic phantoms, brute-force references (cKDTree distances, pair-counting AUC), axis-flip/permutation
equivariance, no-mutation hash checks, reproducibility, schema round-trip, id-stability (`KNOWN_IDS`), wording checks
(no score / grade / diagnosis terms). Mutation testing: 15 deliberate bugs injected into the new modules, all caught
(two initial survivors – MAD scaling and HD95 percentile – led to new tests).

## 7. Performance (4 CPU cores, synthetic 240×240×155, real checkpoint, batch 16)

| Configuration | Wall time | Peak RSS |
|---|---|---|
| `num_passes=0` (audits: geometry 0.25 s, signal 0.36 s) | 5.1 s | ≈ 1.0 GB |
| `num_passes=5` (geometry 0.4 s, signal 0.6 s, uncertainty analysis 1.3 s) | 44.8 s | ≈ 1.16 GB |
| `num_passes=5` + `stability_runs=2` | 42.9 s + 41.6 s extra run | ≈ 1.19 GB |

The Phase D/E/F analyses add ≈ 2 s; MC inference dominates. Report assembly ≈ 4 ms. Each extra stability run costs one full MC inference.

## 8. Limitations

- No real-MRI validation; synthetic phantoms test plumbing and arithmetic, not clinical behaviour.
- The LPS model orientation is an unverified assumption; all orientation-dependent output inherits it.
- Provisional thresholds are not clinical or empirically derived; cross-source rules are tallies of provisional observations.
- MC variance is raw and uncalibrated; stability measures Monte-Carlo noise of the estimator, not correctness; seeded results depend on batch size and device.
- Signal metrics assume the modalities are already co-registered; they are never resampled or registered.
- Whole-tumour binary output only; 2D slice-wise inference.
- Evaluation metrics are per case and descriptive; Brier/reliability bins are not a calibration claim.
