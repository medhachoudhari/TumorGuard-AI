"""Ground-truth evaluation of a predicted mask (Phase E, separate from inference-time uncertainty).

This module is the ONLY place where a ground-truth segmentation is used, and it never feeds back into inference.
It computes per-case overlap/surface metrics and (optionally) descriptive relations between MC Dropout statistics
and actual voxel errors for that single case.

IMPORTANT: Nothing here is a calibration. Calibration would require fitting on one dataset and evaluating on a separate
one; no such dataset exists in this project. The per-case Brier score / reliability bins are descriptive measurements.

Definitions (P = predicted mask, G = ground truth, both binary):
  Dice = 2|P&G| / (|P|+|G|) (undefined if both empty);  IoU = |P&G| / |P|G|;  precision = |P&G|/|P|;  recall = |P&G|/|G|
  surface distance: distances (mm) from each surface voxel of one mask to the nearest surface voxel of the other,
    symmetric; HD95 = 95th percentile of the pooled distances; ASSD = their mean
  error voxels = P xor G;  ROI = voxels within roi_mm of P|G on processed slices
  AUROC(variance -> error) inside the ROI;  Brier = mean (Pbar - G)^2;  reliability bins: observed frequency vs mean Pbar
"""
from __future__ import annotations

import time
from dataclasses import dataclass, fields
from typing import Any, Mapping

import numpy as np
from nibabel import orientations as nio
from scipy import ndimage as ndi

from ._regions import auc, crop_box, dist_to_mask
from .config import DEFAULT_AFFINE_ATOL, DEFAULT_MAX_VOXELS
from .errors import issue as _issue
from .geometry import _vec, validate_mask_and_affine
from .uncertainty import dice

SCHEMA = "tumorguard.ground_truth_evaluation/1"
DISCLAIMER = ("Per-case comparison with a supplied ground-truth mask. Descriptive metrics for this single case; not a calibration, "
              "not a validation of the model, and not clinical performance.")


@dataclass(frozen=True)
class EvaluationConfig:
    roi_mm: float = 10.0
    bins: int = 10
    max_rank_samples: int = 200_000
    sample_seed: int = 0
    affine_atol: float = DEFAULT_AFFINE_ATOL

    def validate(self) -> "EvaluationConfig":
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
                raise _issue("bad_evaluation_config", f"{f.name} must be a finite number, got {v!r}.", f.name)
        if self.roi_mm <= 0 or self.bins < 2 or self.max_rank_samples < 2 or self.affine_atol < 0:
            raise _issue("bad_evaluation_config", "roi_mm>0, bins>=2, max_rank_samples>=2, affine_atol>=0 required.", "config")
        return self

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> "EvaluationConfig":
        d = dict(d or {})
        known = {f.name: f for f in fields(cls)}
        unknown = sorted(set(d) - set(known))
        if unknown:
            raise _issue("bad_evaluation_config", f"Unknown evaluation setting(s): {unknown}. Known: {sorted(known)}.", "config")
        kw = {}
        for k, v in d.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise _issue("bad_evaluation_config", f"{k} must be a number, got {v!r}.", k)
            kw[k] = int(v) if known[k].type in ("int", int) else float(v)
        return cls(**kw).validate()


def _surface(m: np.ndarray) -> np.ndarray:
    return m & ~ndi.binary_erosion(m, structure=ndi.generate_binary_structure(3, 1), border_value=0)


def surface_distances(p: np.ndarray, g: np.ndarray, spacing, pad_mm: float = 1.0) -> dict | None:
    """Symmetric surface distances in mm; None if either mask is empty."""
    if not p.any() or not g.any():
        return None
    box = crop_box(p | g, np.asarray(spacing), pad_mm)
    pc, gc = p[box], g[box]
    sp, sg = _surface(pc), _surface(gc)
    d_to_g = dist_to_mask(sg, spacing)[sp]
    d_to_p = dist_to_mask(sp, spacing)[sg]
    both = np.concatenate([d_to_g, d_to_p])
    return {"hd95_mm": float(np.percentile(both, 95)), "hausdorff_mm": float(both.max()), "assd_mm": float(both.mean())}


def evaluate_against_ground_truth(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    affine,
    gt_affine=None,
    mc_variance_unbiased: np.ndarray | None = None,
    num_passes: int | None = None,
    mc_mean_probability: np.ndarray | None = None,
    available: np.ndarray | None = None,
    gt_binarize_positive: bool = False,
    config: EvaluationConfig | None = None,
    max_voxels: int = DEFAULT_MAX_VOXELS,
) -> dict:
    """Compare `pred_mask` with `gt_mask` on the same grid. A BraTS multi-label ground truth must be binarised EXPLICITLY
    (gt_binarize_positive=True means label > 0, the historical training target); otherwise non-binary values are rejected."""
    t0 = time.perf_counter()
    cfg = (config or EvaluationConfig()).validate()
    pm, aff = validate_mask_and_affine(pred_mask, affine, max_voxels)
    shape = pm.shape
    if not isinstance(gt_mask, np.ndarray) or gt_mask.shape != shape:
        raise _issue("shape_mismatch", f"ground-truth shape {getattr(gt_mask, 'shape', None)} != prediction shape {tuple(shape)}; nothing is resampled.", "ground_truth")
    if gt_affine is not None:
        ga = np.asarray(gt_affine, dtype=float)
        if ga.shape != (4, 4) or not np.all(np.isfinite(ga)):
            raise _issue("invalid_affine", "ground-truth affine must be a finite 4x4 matrix.", "ground_truth")
        if nio.aff2axcodes(ga) != nio.aff2axcodes(aff):
            raise _issue("orientation_mismatch", "ground-truth orientation differs from the prediction; nothing is reoriented.", "ground_truth")
        if not np.allclose(ga, aff, atol=cfg.affine_atol, rtol=0):
            raise _issue("affine_mismatch", "ground-truth affine differs from the prediction affine; nothing is resampled.", "ground_truth")
    if gt_binarize_positive:
        if gt_mask.dtype.kind == "f" and not np.isfinite(gt_mask).all():
            raise _issue("non_finite_values", "ground truth contains NaN/Inf.", "ground_truth")
        gm = gt_mask > 0
    else:
        gm, _ = validate_mask_and_affine(gt_mask, aff, max_voxels)
    if available is not None:
        if not isinstance(available, np.ndarray) or available.shape != shape:
            raise _issue("bad_available_shape", "'available' must match the mask shape.", "available")
        av = available != 0
    else:
        av = np.ones(shape, bool)
    L = aff[:3, :3]
    spacing = np.linalg.norm(L, axis=0)
    voxvol = float(abs(np.linalg.det(L)))
    p = pm & av
    g = gm & av
    ns_p, ns_g = int(p.sum()), int(g.sum())
    tp = int((p & g).sum())
    fp, fn = ns_p - tp, ns_g - tp
    union = ns_p + ns_g - tp
    rep: dict = {
        "schema": SCHEMA, "disclaimer": DISCLAIMER,
        "input": {"shape": list(shape), "ground_truth_binarised_label_gt_0": bool(gt_binarize_positive),
                  "prediction_voxels_outside_processed_slices": int(pm.sum()) - ns_p,
                  "ground_truth_voxels_outside_processed_slices": int(gm.sum()) - ns_g,
                  "evaluated_on": "voxels in processed slices only" if available is not None else "all voxels"},
        "overlap": {
            "dice": dice(p, g), "iou": tp / union if union else None,
            "precision": tp / ns_p if ns_p else None, "recall": tp / ns_g if ns_g else None,
            "true_positive_voxels": tp, "false_positive_voxels": fp, "false_negative_voxels": fn,
            "note": "Dice/IoU are undefined (None) when both masks are empty; precision/recall are None when their denominator is 0"},
        "volume": {"prediction_mm3": ns_p * voxvol, "ground_truth_mm3": ns_g * voxvol, "difference_mm3": (ns_p - ns_g) * voxvol,
                   "relative_difference": (ns_p - ns_g) / ns_g if ns_g else None},
        "surface": surface_distances(p, g, spacing), "limitations": [
            "A single case: no population statistics, confidence intervals or calibration follow from it.",
            "Ground-truth masks carry their own inter-rater variability; they are a reference, not absolute truth.",
            "Surface distances use per-axis voxel sizes from the affine (approximate for oblique affines).",
            "Not a clinical performance claim."],
    }
    if rep["surface"] is None:
        rep["surface_note"] = "surface distances need both masks non-empty"
    if mc_variance_unbiased is not None:
        if num_passes is None or num_passes < 2:
            raise _issue("bad_num_passes", "num_passes (>=2) is required with an MC variance map.", "num_passes")
        if not isinstance(mc_variance_unbiased, np.ndarray) or mc_variance_unbiased.shape != shape:
            raise _issue("shape_mismatch", "mc_variance must match the mask shape.", "mc_variance")
        valid = np.isfinite(mc_variance_unbiased) & av
        err = (p ^ g)
        box = crop_box(p | g, spacing, cfg.roi_mm)
        rng = np.random.default_rng(cfg.sample_seed)
        if box is None:
            rep["uncertainty_vs_error"] = {"status": "both masks empty: no error region"}
        else:
            u = (mc_variance_unbiased[box] * np.float32((num_passes - 1) / num_passes))
            d = dist_to_mask((p | g)[box], spacing)
            roi = valid[box] & (d <= cfg.roi_mm)
            e, c = err[box] & roi, (~err[box]) & roi
            rep["uncertainty_vs_error"] = {
                "roi_mm": cfg.roi_mm, "roi_voxels": int(roi.sum()), "error_voxels": int(e.sum()),
                "mean_variance_at_error_voxels": float(u[e].mean()) if e.any() else None,
                "mean_variance_at_correct_voxels": float(u[c].mean()) if c.any() else None,
                "mean_variance_at_false_positive_voxels": float(u[(p & ~g)[box] & roi].mean()) if fp else None,
                "mean_variance_at_false_negative_voxels": float(u[(g & ~p)[box] & roi].mean()) if fn else None,
                "auroc_variance_detects_error": auc(u[e], u[c], cfg.max_rank_samples, rng),
                "note": ("Descriptive for this case within a region around the masks. An AUROC near 0.5 means variance does not separate error "
                         "voxels from correct ones here; a high AUROC would still not make variance a calibrated error probability."),
                "variance_form": "population (U_unb (T-1)/T)"}
    if mc_mean_probability is not None:
        if not isinstance(mc_mean_probability, np.ndarray) or mc_mean_probability.shape != shape:
            raise _issue("shape_mismatch", "mc_mean_probability must match the mask shape.", "mc_mean_probability")
        ok = np.isfinite(mc_mean_probability) & av
        box = crop_box(p | g, spacing, cfg.roi_mm)

        def curve(sel, pr, gt):
            if not sel.any():
                return None
            x, y = pr[sel].astype(np.float64), gt[sel].astype(np.float64)
            edges = np.linspace(0, 1, cfg.bins + 1)
            b = np.clip(np.digitize(x, edges[1:-1]), 0, cfg.bins - 1)
            bins = []
            ece = 0.0
            for k in range(cfg.bins):
                s = b == k
                if s.any():
                    mp, of = float(x[s].mean()), float(y[s].mean())
                    bins.append({"bin": k, "n": int(s.sum()), "mean_predicted": mp, "observed_frequency": of})
                    ece += s.mean() * abs(mp - of)
            return {"n": int(sel.sum()), "brier": float(np.mean((x - y) ** 2)), "reliability_bins": bins, "ece_descriptive": float(ece)}
        rep["probability_agreement"] = {
            "all_processed_voxels": curve(ok, mc_mean_probability, g),
            "roi_around_masks": None if box is None else curve(
                (ok[box] & (dist_to_mask((p | g)[box], spacing) <= cfg.roi_mm)), mc_mean_probability[box], g[box]),
            "note": ("Per-case descriptive measurements of the MC mean probability against this ground truth. This is NOT a calibration: nothing "
                     "is fitted, and the ROI curve depends on how the ROI was chosen; the all-voxel curve is dominated by easy background."),
        }
    rep["timing_s"] = {"total": time.perf_counter() - t0}
    return rep
