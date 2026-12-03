"""3D volume inference with the historical 2D U-Net, applied slice by slice.

Pipeline: validate study -> reorient to model orientation (permute/flip only) -> pick eligible
axial slices (brain-content rule, no ground truth) -> batched deterministic + MC Dropout
inference on 128x128 slices -> restore to the native grid -> reassemble in 3D -> self-check
output geometry.

Provenance (what is a model prediction vs. post-processing) is recorded in every result:
  MODEL OUTPUTS   : per-slice 128x128 sigmoid probability (eval mode), MC mean/variance/entropy.
  POST-PROCESSING : reorientation, bilinear/nearest resampling to the native grid, 0.5 threshold.
  NOT DONE        : smoothing, hole filling, connected-component filtering, calibration.
"""
from __future__ import annotations

import platform
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Mapping

import nibabel as nib
import numpy as np
import torch

from . import __version__
from .config import (
    DEFAULT_AFFINE_ATOL, DEFAULT_MIN_BRAIN_FRACTION, DEFAULT_MODEL_AXCODES, MODALITIES, MODEL_INPUT_SIZE,
)
from .errors import InputValidationError, ValidationIssue
from .geometry import GeometryConfig, analyze_mask
from .signal import SignalConfig, analyze_signal
from .uncertainty import UncertaintyConfig, analyze_uncertainty
from .inference import LoadedVolume, preprocess_slice, validate_model_input
from .mc_dropout import deterministic_predict, run_mc_dropout
from .spatial import OrientationPlan, restore_planes, to_model_space, to_native_space, validate_study

DISCLAIMER = (
    "Research prototype. Slice-by-slice 2D binary whole-tumour segmentation resampled to the input grid; "
    "output dimensions matching the MRI do not imply native-resolution accuracy. Not clinically validated. "
    "MC Dropout statistics are raw and uncalibrated."
)
PROVENANCE = {
    "model_outputs": [
        "probability: deterministic eval-mode sigmoid output of the U-Net per 128x128 slice (before resampling)",
        "mc_mean_probability / mc_variance / mc_entropy: statistics over stochastic MC Dropout forward passes (128x128, before resampling)",
    ],
    "post_processing": [
        "reorientation of the input into the model orientation by axis permutation/flips (no interpolation), inverted on output",
        "probability and MC maps: linear interpolation (pixel-centre aligned) from 128x128 to the native in-plane grid",
        "mask: (128x128 probability >= 0.5) resampled to the native grid by nearest neighbour; it is NOT a threshold of the interpolated native probability",
        "slices rejected by the brain-content rule are unavailable: float volumes are NaN there, mask is 0, available=0",
    ],
    "analysis": [
        "geometry_audit: read-only measurements of the thresholded mask on the native grid (tumorguard.geometry); the mask is not modified",
        "signal_audit: read-only measurements of the unmodified native MRI intensities inside/around the mask (tumorguard.signal)",
        "uncertainty_audit: region-wise statistics of the MC Dropout maps (tumorguard.uncertainty); raw, uncalibrated, not a probability of error",
    ],
    "not_applied": ["smoothing", "hole filling", "connected-component filtering", "calibration", "WT/TC/ET labels"],
}


@dataclass(frozen=True)
class VolumeOptions:
    num_passes: int = 10  # 0 disables MC Dropout; otherwise >= 2
    batch_size: int = 8
    seed: int | None = None  # reproducible dropout masks (for a fixed batch_size)
    min_brain_fraction: float = DEFAULT_MIN_BRAIN_FRACTION
    model_axcodes: tuple = tuple(DEFAULT_MODEL_AXCODES)
    affine_atol: float = DEFAULT_AFFINE_ATOL
    geometry: bool = True  # run the read-only 3D geometry audit on the finished mask
    geometry_config: GeometryConfig = GeometryConfig()
    signal: bool = True  # read-only MRI signal analysis of the finished mask (Phase D)
    signal_config: SignalConfig = SignalConfig()
    uncertainty: bool = True  # region-wise MC Dropout analysis (Phase E); needs num_passes >= 2
    uncertainty_config: UncertaintyConfig = UncertaintyConfig()

    def validate(self) -> None:
        if self.num_passes == 1 or self.num_passes < 0:
            raise ValueError("num_passes must be 0 (MC Dropout disabled) or >= 2.")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        if not 0 <= self.min_brain_fraction < 1:
            raise ValueError("min_brain_fraction must be in [0, 1).")
        self.geometry_config.validate()
        self.signal_config.validate()
        self.uncertainty_config.validate()


@dataclass
class VolumeResult:
    # --- arrays on the NATIVE input grid -------------------------------------------------
    mask: np.ndarray  # uint8 {0,1}; 0 on unavailable slices
    probability: np.ndarray  # float32 in [0,1]; NaN where unavailable
    available: np.ndarray  # uint8 {0,1}: voxels belonging to processed slices
    mc_mean_probability: np.ndarray | None
    mc_variance: np.ndarray | None  # NaN where unavailable
    mc_entropy: np.ndarray | None  # NaN where unavailable
    # --- geometry --------------------------------------------------------------------------
    shape: tuple
    affine: np.ndarray
    voxel_sizes: tuple
    xyzt_units: tuple
    plan: OrientationPlan
    # --- slices (axial indices in the MODEL orientation, ascending) -----------------------
    processed_slices: list
    skipped_slices: list
    # --- evidence --------------------------------------------------------------------------
    findings: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    uncertainty_summary: dict | None = None
    output_geometry_check: dict = field(default_factory=dict)
    geometry_audit: dict | None = None  # see tumorguard.geometry; None if disabled or failed (see findings)
    signal_audit: dict | None = None  # see tumorguard.signal; None if disabled or failed (see findings)
    uncertainty_audit: dict | None = None  # see tumorguard.uncertainty; None if disabled, MC off, or failed
    stability: dict | None = None  # see tumorguard.stability; only when repeated runs were requested

    def to_report(self) -> dict:
        """JSON-safe description (no voxel arrays)."""
        return {
            "geometry": {
                "shape": list(self.shape),
                "affine": np.asarray(self.affine).tolist(),
                "voxel_sizes_mm": [float(z) for z in self.voxel_sizes],
                "source_axcodes": list(self.plan.source_axcodes),
                "model_axcodes": list(self.plan.model_axcodes),
                "native_axial_axis": self.plan.native_axial_axis,
                "axial_index_increases_toward_inferior": self.plan.axial_flipped,
            },
            "slices": {
                "index_space": "axial index in the model orientation (0 = most inferior for LPS); see native_axial_axis for the "
                               "corresponding native array axis and axial_index_increases_toward_inferior for its direction",
                "n_axial_slices": int(self.plan.model_shape[2]),
                "processed": [int(k) for k in self.processed_slices],
                "skipped": [int(k) for k in self.skipped_slices],
            },
            "summary": {
                "mask_voxels": int(self.mask.sum()),
                "processed_slice_count": len(self.processed_slices),
                "mc_dropout_enabled": self.mc_variance is not None,
                "uncertainty": self.uncertainty_summary,
            },
            "findings": [vars(f) for f in self.findings],
            "metadata": self.metadata,
            "provenance": PROVENANCE,
            "output_geometry_check": self.output_geometry_check,
            "geometry_audit": self.geometry_audit,
            "signal_audit": self.signal_audit,
            "uncertainty_audit": self.uncertainty_audit,
            "stability": self.stability,
            "disclaimer": DISCLAIMER,
        }


@contextmanager
def _rng_scope(seed: int | None, device: str):
    """Seeded block with the global RNG state restored afterwards; no-op when seed is None."""
    if seed is None:
        yield
        return
    dev = torch.device(device)
    with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
        torch.manual_seed(seed)
        yield


def eligible_slice_indices(arrays: Mapping[str, np.ndarray], min_brain_fraction: float) -> np.ndarray:
    """Axial slices where EVERY modality has >= min_brain_fraction non-zero in-plane voxels.

    Uses image content only (never a segmentation). The threshold is an engineering heuristic;
    note the model only saw tumour-containing slices during training.
    """
    nx, ny, _ = arrays["flair"].shape
    need = max(1.0, min_brain_fraction * nx * ny)
    counts = np.stack([(arrays[m] > 0).sum(axis=(0, 1)) for m in MODALITIES])
    return np.flatnonzero((counts >= need).all(axis=0))


def check_output_geometry(res: "VolumeResult", ref_shape: tuple, ref_affine: np.ndarray) -> dict:
    """Self-consistency checks of the assembled outputs against the reference MRI grid."""
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    arrays = {"mask": res.mask, "probability": res.probability, "available": res.available}
    for n, a in (("mc_mean_probability", res.mc_mean_probability), ("mc_variance", res.mc_variance), ("mc_entropy", res.mc_entropy)):
        if a is not None:
            arrays[n] = a
    for n, a in arrays.items():
        add(f"{n}.shape == input shape", tuple(a.shape) == tuple(ref_shape), f"{a.shape} vs {tuple(ref_shape)}")
    add("affine identical to input affine", np.array_equal(res.affine, ref_affine))
    av = res.available.astype(bool)
    add("mask is binary", set(np.unique(res.mask)) <= {0, 1})
    add("mask is 0 where unavailable", not res.mask[~av].any())
    p = res.probability
    add("probability in [0,1] and finite where available", bool(np.isfinite(p[av]).all() and p[av].min() >= 0 and p[av].max() <= 1) if av.any() else True)
    for n in ("probability", "mc_mean_probability", "mc_variance", "mc_entropy"):
        a = arrays.get(n)
        if a is not None:
            add(f"{n} is NaN exactly where unavailable", bool(np.isnan(a[~av]).all() and np.isfinite(a[av]).all()))
    if res.mc_variance is not None and av.any():
        add("mc_variance >= 0 where available", bool(res.mc_variance[av].min() >= 0))
    return {"passed": all(c["ok"] for c in checks), "checks": checks}


def run_volume_inference(
    model: torch.nn.Module,
    vols: Mapping[str, LoadedVolume],
    options: VolumeOptions | None = None,
    device: str = "cpu",
    model_identity: Mapping[str, Any] | None = None,
) -> VolumeResult:
    """Run the model over all eligible axial slices. The caller must serialise concurrent use of
    `model` (dropout mode is shared state); server.py does so with a lock."""
    options = options or VolumeOptions()
    options.validate()
    t0 = time.perf_counter()

    plan, findings = validate_study(vols, model_axcodes=options.model_axcodes, affine_atol=options.affine_atol)
    ref = vols["flair"]
    arrays = {m: to_model_space(vols[m].data, plan) for m in MODALITIES}  # views, no copy for flips
    nx, ny, nz = plan.model_shape

    idx = eligible_slice_indices(arrays, options.min_brain_fraction)
    if idx.size == 0:
        raise InputValidationError([ValidationIssue(
            "no_eligible_slices",
            f"No axial slice has >= {options.min_brain_fraction:.0%} non-zero in-plane voxels in all of {list(MODALITIES)}.",
            None, "error", {"min_brain_fraction": options.min_brain_fraction})])
    skipped = [int(k) for k in range(nz) if k not in set(idx.tolist())]
    if skipped:
        findings.append(ValidationIssue(
            "slices_skipped", f"{len(skipped)} of {nz} axial slices have too little brain content and are marked unavailable.",
            None, "info", {"skipped": skipped[:50], "total": len(skipped)}))

    S, H = int(idx.size), MODEL_INPUT_SIZE
    mc_on = options.num_passes >= 2
    P = np.empty((S, H, H), np.float32)
    MK = np.empty((S, H, H), np.uint8)
    MP = np.empty((S, H, H), np.float32) if mc_on else None
    VA = np.empty((S, H, H), np.float32) if mc_on else None
    EN = np.empty((S, H, H), np.float32) if mc_on else None
    sums = {"brain_n": 0, "brain_var": 0.0, "brain_ent": 0.0, "tumor_n": 0, "tumor_var": 0.0, "tumor_ent": 0.0}

    with _rng_scope(options.seed, device):
        for s in range(0, S, options.batch_size):
            ks = idx[s:s + options.batch_size]
            x = torch.cat([preprocess_slice(arrays, int(k)) for k in ks], dim=0)
            validate_model_input(x)
            x = x.to(device)
            prob = deterministic_predict(model, x)[:, 0]  # (B,H,W)
            tumor = prob >= 0.5
            e = s + len(ks)
            P[s:e] = prob.cpu().numpy()
            MK[s:e] = tumor.to(torch.uint8).cpu().numpy()
            if mc_on:
                r = run_mc_dropout(model, x, num_passes=options.num_passes)
                var, ent = r.variance[:, 0], r.entropy[:, 0]
                MP[s:e], VA[s:e], EN[s:e] = (t.cpu().numpy() for t in (r.mean_prob[:, 0], var, ent))
                brain = x[:, 0] != 0
                for tag, m in (("brain", brain), ("tumor", tumor)):
                    sums[f"{tag}_n"] += int(m.sum())
                    sums[f"{tag}_var"] += float(var[m].double().sum())
                    sums[f"{tag}_ent"] += float(ent[m].double().sum())
    t_infer = time.perf_counter()

    def assemble(planes: np.ndarray, order: int, fill, dtype) -> np.ndarray:
        up = restore_planes(planes, (nx, ny), order)
        vol = np.full((nx, ny, nz), fill, dtype=dtype)
        vol[:, :, idx] = np.moveaxis(up, 0, 2).astype(dtype, copy=False)
        return to_native_space(vol, plan)

    mask = assemble(MK, 0, 0, np.uint8)  # nearest neighbour on the binary model-space mask
    prob_n = np.clip(assemble(P, 1, np.nan, np.float32), 0, 1)  # NaN stays NaN under clip
    avail = np.zeros((nx, ny, nz), np.uint8)
    avail[:, :, idx] = 1
    avail = to_native_space(avail, plan)
    mc_mean = np.clip(assemble(MP, 1, np.nan, np.float32), 0, 1) if mc_on else None
    mc_var = assemble(VA, 1, np.nan, np.float32) if mc_on else None
    mc_ent = assemble(EN, 1, np.nan, np.float32) if mc_on else None
    if mc_var is not None:
        mc_var = np.maximum(mc_var, 0)  # interpolation of non-negative values; guards float rounding

    unc = None
    if mc_on:
        def mean(total, n):
            return total / n if n else None
        unc = {
            "scope": "raw, uncalibrated MC Dropout statistics on the 128x128 model grid of processed slices",
            "mean_variance_brain_voxels": mean(sums["brain_var"], sums["brain_n"]),
            "mean_entropy_nats_brain_voxels": mean(sums["brain_ent"], sums["brain_n"]),
            "mean_variance_predicted_tumor_voxels": mean(sums["tumor_var"], sums["tumor_n"]),
            "mean_entropy_nats_predicted_tumor_voxels": mean(sums["tumor_ent"], sums["tumor_n"]),
            "brain_voxels": sums["brain_n"], "predicted_tumor_voxels_128": sums["tumor_n"],
        }

    if not mask.any():
        findings.append(ValidationIssue(
            "empty_prediction", "The model predicted no tumour voxels in any processed slice. This is a model output, "
            "not evidence that no tumour is present.", None, "warning"))
    if not mc_on:
        findings.append(ValidationIssue("mc_dropout_disabled", "num_passes=0: no uncertainty volumes were computed.", None, "info"))

    result = VolumeResult(
        mask=mask, probability=prob_n, available=avail, mc_mean_probability=mc_mean, mc_variance=mc_var, mc_entropy=mc_ent,
        shape=tuple(ref.shape), affine=np.array(ref.affine, dtype=float), voxel_sizes=tuple(ref.zooms), xyzt_units=ref.xyzt_units,
        plan=plan, processed_slices=[int(k) for k in idx], skipped_slices=skipped, findings=findings,
        uncertainty_summary=unc,
    )
    result.output_geometry_check = check_output_geometry(result, ref.shape, np.asarray(ref.affine, dtype=float))
    if not result.output_geometry_check["passed"]:
        failed = [c for c in result.output_geometry_check["checks"] if not c["ok"]]
        raise RuntimeError(f"Output geometry self-check failed: {failed}")

    t_geo0 = time.perf_counter()
    if options.geometry:
        try:
            result.geometry_audit = analyze_mask(
                result.mask, result.affine, options.geometry_config, available=result.available,
                context={"source": "mask predicted by the 2D U-Net, nearest-neighbour upsampled from 128x128 per slice, "
                                   "on the native input grid",
                         "unprocessed_slices": list(result.skipped_slices)})
        except Exception as exc:  # the audit must never take down a finished inference; the failure stays visible
            result.findings.append(ValidationIssue(
                "geometry_audit_failed", f"Geometry audit could not be computed: {exc}", None, "warning"))
    t_sig0 = time.perf_counter()
    if options.signal:
        try:
            result.signal_audit = analyze_signal(
                {m: vols[m].data for m in MODALITIES}, result.mask, result.affine, options.signal_config,
                modality_affines={m: vols[m].affine for m in MODALITIES}, available=result.available,
                context={"source": "native-grid MRI intensities as loaded (not normalised) against the predicted mask"})
        except Exception as exc:
            result.findings.append(ValidationIssue(
                "signal_audit_failed", f"MRI signal analysis could not be computed: {exc}", None, "warning"))
    t_unc0 = time.perf_counter()
    if options.uncertainty and result.mc_variance is not None:
        try:
            result.uncertainty_audit = analyze_uncertainty(
                result.mask, result.affine, result.mc_mean_probability, result.mc_variance, options.num_passes,
                mc_entropy=result.mc_entropy, deterministic_probability=result.probability, available=result.available,
                config=options.uncertainty_config,
                run_info={"num_passes": options.num_passes, "batch_size": options.batch_size, "seed": options.seed,
                          "device": device, "reproducibility": "seeded runs are reproducible for a fixed batch size and device; "
                                                               "unseeded runs are not"})
        except Exception as exc:
            result.findings.append(ValidationIssue(
                "uncertainty_audit_failed", f"Uncertainty analysis could not be computed: {exc}", None, "warning"))
    t_end = time.perf_counter()
    result.metadata = {
        "pipeline_version": __version__,
        "model": dict(model_identity or {"checkpoint_sha256": None}),
        "preprocessing": {
            "channel_order": list(MODALITIES),
            "model_input_size": MODEL_INPUT_SIZE,
            "resize": "skimage.transform.resize(mode='constant', anti_aliasing=True, order=1) per axial slice",
            "normalization": "per-slice z-score over voxels > 0; background set to 0 (historical)",
            "source_orientation": "".join(plan.source_axcodes),
            "model_orientation": "".join(plan.model_axcodes),
            "model_orientation_verified": False,
            "model_orientation_note": "assumed LPS (BraTS-native array convention); not verifiable without the training data",
            "slice_eligibility": f"all modalities >= {options.min_brain_fraction} non-zero in-plane fraction (heuristic, not validated)",
        },
        "restoration": {
            "convention": "pixel-centre aligned: native u <-> model (u+0.5)*128/n - 0.5",
            "continuous_maps": "linear interpolation, edge clamped",
            "mask": "nearest neighbour from the 128x128 binary mask",
            "native_resolution_accuracy": "not established; maps are upsampled from 128x128 predictions",
        },
        "inference": {
            "num_passes": options.num_passes, "batch_size": options.batch_size, "seed": options.seed,
            "device": device, "threshold": 0.5, "torch_version": torch.__version__, "nibabel_version": nib.__version__,
            "python": platform.python_version(),
            "seconds_inference": round(t_infer - t0, 3), "seconds_geometry": round(t_sig0 - t_geo0, 3), "seconds_signal": round(t_unc0 - t_sig0, 3),
            "seconds_uncertainty_analysis": round(t_end - t_unc0, 3),
            "seconds_total": round(t_end - t0, 3),
        },
    }
    return result


def to_nifti_images(res: VolumeResult) -> dict[str, nib.Nifti1Image]:
    """NIfTI images on the original grid/affine. Unavailable float voxels are NaN."""
    def mk(a, dtype):
        img = nib.Nifti1Image(np.asarray(a, dtype=dtype), res.affine)
        img.header.set_xyzt_units(*res.xyzt_units)
        return img
    out = {
        "tumor_mask": mk(res.mask, np.uint8),
        "probability": mk(res.probability, np.float32),
        "slice_available": mk(res.available, np.uint8),
    }
    if res.mc_variance is not None:
        out["mc_mean_probability"] = mk(res.mc_mean_probability, np.float32)
        out["mc_variance"] = mk(res.mc_variance, np.float32)
        out["mc_entropy"] = mk(res.mc_entropy, np.float32)
    return out
