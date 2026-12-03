"""Inference-time MC Dropout uncertainty analysis (Phase E).

Everything here is derived from the stochastic passes of the model itself and needs NO ground truth. The numbers
describe how much the network's predictions vary under dropout. They are NOT a probability of error, NOT
calibrated, and NOT validated against segmentation error (see evaluation.py for ground-truth comparison, which
is deliberately a separate module and a separate input).

Definitions (T = number of stochastic passes, P_t(v) = sigmoid probability of voxel v in pass t):
  mean probability       Pbar(v) = (1/T) sum_t P_t(v)
  predictive variance    U(v)    = (1/T) sum_t (P_t(v) - Pbar(v))^2                  [population form, used for all reports]
  unbiased variance      U_unb   = T/(T-1) * U                                       [what mc_dropout.py / the volume maps store]
  conversion             U = U_unb (T-1)/T                                           [applied exactly; T=2 halves the stored value]
  predictive entropy     H(v) = -Pbar ln Pbar - (1-Pbar) ln(1-Pbar)  (nats, of the mean)
Regions (mm distances use per-axis voxel sizes; mask = deterministic predicted mask):
  core = inside mask farther than w from the mask surface; inner band = inside within w; outer band = outside within w.
Native-grid maps are linear interpolations of 128x128 model-grid outputs, so neighbouring voxels are not
independent evidence; sample sizes count voxels, not independent observations.
All thresholds are PROVISIONAL engineering defaults, not clinically validated, and not calibrated.
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, fields
from typing import Any, Mapping, Sequence

import numpy as np
from nibabel import orientations as nio

from ._regions import auc, crop_box, dist_to_background, dist_to_mask, region_stats
from .config import DEFAULT_MAX_VOXELS
from .errors import issue as _issue
from .geometry import _f, _obs, _vec, validate_mask_and_affine

SCHEMA = "tumorguard.uncertainty_audit/1"
OBSERVED, CONCERN, UNAVAILABLE = "observed_evidence", "potential_concern", "unavailable_evidence"

DISCLAIMER = (
    "Raw MC Dropout statistics from this model. Variance and entropy describe prediction variability under dropout; they are "
    "not a probability of error, not calibrated, and not validated against segmentation error. Thresholds are provisional."
)

_THRESHOLD_DOCS = {
    "boundary_band_mm": "half-width of the boundary band (measurement setting, not a clinical value)",
    "decision_halfwidth": "a voxel is 'indecisive' when |mean probability - 0.5| < this",
    "indecisive_fraction_above": "fraction of mask voxels that are indecisive above which a concern is raised",
    "det_mc_dice_below": "Dice between the deterministic and MC-mean masks below this raises a concern",
    "min_passes_recommended": "fewer passes than this give noisy variance estimates",
    "stability_dice_below": "minimum pairwise Dice between repeated MC runs below this raises a concern",
    "stability_volume_cv_above": "coefficient of variation of the MC-mask volume across runs above this raises a concern",
}


@dataclass(frozen=True)
class UncertaintyConfig:
    """Settings. Every threshold is a PROVISIONAL default with no clinical validation or calibration."""
    boundary_band_mm: float = 3.0
    decision_halfwidth: float = 0.2
    indecisive_fraction_above: float = 0.30
    det_mc_dice_below: float = 0.90
    min_passes_recommended: int = 10
    stability_dice_below: float = 0.95
    stability_volume_cv_above: float = 0.10
    far_max_samples: int = 1_000_000
    max_rank_samples: int = 200_000
    sample_seed: int = 0

    def validate(self) -> "UncertaintyConfig":
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
                raise _issue("bad_uncertainty_config", f"{f.name} must be a finite number, got {v!r}.", f.name)
        if self.boundary_band_mm <= 0:
            raise _issue("bad_uncertainty_config", "boundary_band_mm must be > 0.", "boundary_band_mm")
        if not 0 < self.decision_halfwidth <= 0.5:
            raise _issue("bad_uncertainty_config", "decision_halfwidth must be in (0, 0.5].", "decision_halfwidth")
        for n in ("indecisive_fraction_above", "det_mc_dice_below", "stability_dice_below"):
            if not 0 < getattr(self, n) <= 1:
                raise _issue("bad_uncertainty_config", f"{n} must be in (0, 1].", n)
        if self.stability_volume_cv_above <= 0 or self.min_passes_recommended < 2 or self.max_rank_samples < 2 or self.far_max_samples < 2:
            raise _issue("bad_uncertainty_config", "stability_volume_cv_above>0, min_passes_recommended>=2, sample caps>=2 required.", "config")
        return self

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> "UncertaintyConfig":
        d = dict(d or {})
        known = {f.name: f for f in fields(cls)}
        unknown = sorted(set(d) - set(known))
        if unknown:
            raise _issue("bad_uncertainty_config", f"Unknown uncertainty setting(s): {unknown}. Known: {sorted(known)}.", "config")
        kw = {}
        for k, v in d.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise _issue("bad_uncertainty_config", f"{k} must be a number, got {v!r}.", k)
            kw[k] = int(v) if known[k].type in ("int", int) else float(v)
        return cls(**kw).validate()

    def thresholds_report(self) -> dict:
        return {k: {"value": getattr(self, k), "provisional": True, "clinically_validated": False, "calibrated": False, "meaning": doc}
                for k, doc in _THRESHOLD_DOCS.items()}


def population_variance(variance_unbiased: np.ndarray, num_passes: int) -> np.ndarray:
    """U = U_unb (T-1)/T. Returns a new array; the input is not modified."""
    if num_passes < 2:
        raise _issue("bad_num_passes", "MC Dropout needs num_passes >= 2.", "num_passes")
    return variance_unbiased * np.float32((num_passes - 1) / num_passes)


def dice(a: np.ndarray, b: np.ndarray) -> float | None:
    sa, sb = int(np.count_nonzero(a)), int(np.count_nonzero(b))
    if sa + sb == 0:
        return None  # undefined for two empty masks (not reported as 1.0)
    return 2.0 * int(np.count_nonzero(a & b)) / (sa + sb)


def _check_map(name, arr, shape):
    if not isinstance(arr, np.ndarray) or arr.dtype.kind != "f":
        raise _issue("bad_map_type", f"'{name}' must be a float numpy array.", name)
    if arr.shape != tuple(shape):
        raise _issue("shape_mismatch", f"'{name}' shape {arr.shape} != mask shape {tuple(shape)}; maps are never resized.", name)


def analyze_uncertainty(
    mask: np.ndarray,
    affine,
    mc_mean_probability: np.ndarray,
    mc_variance_unbiased: np.ndarray,
    num_passes: int,
    mc_entropy: np.ndarray | None = None,
    deterministic_probability: np.ndarray | None = None,
    available: np.ndarray | None = None,
    config: UncertaintyConfig | None = None,
    run_info: Mapping[str, Any] | None = None,
    max_voxels: int = DEFAULT_MAX_VOXELS,
) -> dict:
    """Region-wise analysis of MC Dropout maps on the mask's native grid. NaN marks voxels the model did not process.
    Inputs are only read. `run_info` (seed, batch_size, ...) is echoed under report["inference_configuration"]."""
    t0 = time.perf_counter()
    cfg = (config or UncertaintyConfig()).validate()
    mb, aff = validate_mask_and_affine(mask, affine, max_voxels)
    shape = mb.shape
    if isinstance(num_passes, bool) or not isinstance(num_passes, int) or num_passes < 2:
        raise _issue("bad_num_passes", "num_passes must be an integer >= 2.", "num_passes")
    _check_map("mc_mean_probability", mc_mean_probability, shape)
    _check_map("mc_variance", mc_variance_unbiased, shape)
    for n_, a_ in (("mc_entropy", mc_entropy), ("deterministic_probability", deterministic_probability)):
        if a_ is not None:
            _check_map(n_, a_, shape)
    if available is not None and (not isinstance(available, np.ndarray) or available.shape != tuple(shape)):
        raise _issue("bad_available_shape", f"'available' must be an array of shape {tuple(shape)}.", "available")
    valid = np.isfinite(mc_variance_unbiased) & np.isfinite(mc_mean_probability)
    if available is not None:
        valid &= available != 0
    if valid.any():
        pv = mc_mean_probability[valid]
        vv = mc_variance_unbiased[valid]
        if pv.min() < 0 or pv.max() > 1 or vv.min() < 0:
            raise _issue("invalid_probability_range", "mean probability must be in [0,1] and variance >= 0 on valid voxels.", "mc_mean_probability")
        del pv, vv
    L = aff[:3, :3]
    spacing = np.linalg.norm(L, axis=0)
    U = population_variance(np.where(valid, mc_variance_unbiased, 0).astype(np.float32), num_passes)
    inside = mb & valid
    n_in = int(np.count_nonzero(inside))
    n_valid = int(np.count_nonzero(valid))
    rng = np.random.default_rng(cfg.sample_seed)

    report: dict = {
        "schema": SCHEMA,
        "input": {"shape": list(shape), "affine": aff.tolist(), "voxel_spacing_mm_by_array_axis": _vec(spacing),
                  "axis_codes_from_affine": list(nio.aff2axcodes(aff)), "valid_voxels": n_valid, "mask_voxels": n_in,
                  "mask_voxels_outside_valid_slices": int(np.count_nonzero(mb)) - n_in},
        "definitions": {
            "num_passes_T": num_passes,
            "mean_probability": "Pbar(v) = (1/T) sum_t P_t(v)",
            "predictive_variance": "U(v) = (1/T) sum_t (P_t(v) - Pbar(v))^2  (population form; all reported variances)",
            "stored_variance_form": "volume maps store the unbiased form U_unb = T/(T-1) U; converted exactly by U = U_unb (T-1)/T",
            "conversion_factor_applied": (num_passes - 1) / num_passes,
            "entropy": "binary entropy (nats) of Pbar",
            "not_a_probability_of_error": True, "calibrated": False,
        },
        "inference_configuration": dict(run_info) if run_info else None,
        "thresholds": cfg.thresholds_report(), "disclaimer": DISCLAIMER,
    }
    limitations = [
        "MC Dropout variance measures variability of the network's prediction under dropout. It is not the probability that a voxel is wrong, "
        "is not calibrated, and has not been validated against segmentation error on real data.",
        "Low uncertainty does not imply a correct prediction (a network can be confidently wrong); high uncertainty does not imply error.",
        "Variance estimates from few passes are noisy; results depend on num_passes, the random seed, and (for seeded runs) the batch size, "
        "because the dropout masks are drawn per batch.",
        "Native-grid maps are linear interpolations of 128x128 model-grid outputs; neighbouring voxels are not independent and sample sizes "
        "count voxels, not independent observations.",
        "Voxels in slices the model did not process have no estimate and are excluded.",
        "Region distances use per-axis voxel sizes from the affine; for oblique affines they are approximate.",
        "All thresholds are provisional engineering defaults.",
    ]
    obs = []
    if num_passes < cfg.min_passes_recommended:
        obs.append(_obs("few_passes", CONCERN, "Few MC Dropout passes",
                        "Variance estimated from few stochastic passes is noisy, so region-wise differences may be sampling noise.",
                        {"num_passes": num_passes}, {"min_passes_recommended": cfg.min_passes_recommended}))
    if n_valid == 0:
        obs.append(_obs("no_valid_voxels", UNAVAILABLE, "No voxels with an MC estimate", "No processed slice contributed.", {}))
        report.update(status="no_valid_voxels", regions={}, observations=obs, limitations=limitations,
                      observation_counts=_counts(obs), timing_s={"total": time.perf_counter() - t0})
        return report

    Hmap = mc_entropy if mc_entropy is not None else None
    stride = int(np.ceil(n_valid / cfg.far_max_samples)) if n_valid > cfg.far_max_samples else 1

    def reg(sel_full=None, sel_crop=None, box=None):
        """stats of the three maps over a selection"""
        if sel_full is not None:
            return {"variance": region_stats(U[sel_full]), "mean_probability": region_stats(mc_mean_probability[sel_full]),
                    **({"entropy_nats": region_stats(Hmap[sel_full & np.isfinite(Hmap)])} if Hmap is not None else {})}
        u, p = U[box][sel_crop], mc_mean_probability[box][sel_crop]
        out = {"variance": region_stats(u), "mean_probability": region_stats(p)}
        if Hmap is not None:
            h = Hmap[box][sel_crop]
            out["entropy_nats"] = region_stats(h[np.isfinite(h)])
        return out

    regions: dict = {"all_valid_voxels": {**reg(sel_full=valid), "note": "dominated by background; shown for scale"}}
    core_n = band_in_n = 0
    ratio = None
    flips = None
    if n_in == 0:
        obs.append(_obs("empty_mask", UNAVAILABLE, "Empty mask", "No predicted region; region-wise uncertainty statistics were not computed. "
                        "This does not indicate the absence of tumour.", {"mask_voxels": 0}))
    else:
        box = crop_box(inside, spacing, cfg.boundary_band_mm)
        in_c = inside[box]
        v_c = valid[box]
        d_in = dist_to_background(in_c, spacing)         # inside voxels: distance to the mask surface
        d_out = dist_to_mask(in_c, spacing)              # outside voxels: distance to the mask
        band_in = in_c & (d_in <= cfg.boundary_band_mm)
        core = in_c & ~band_in
        band_out = (~in_c) & v_c & (d_out <= cfg.boundary_band_mm)
        far_c = (~in_c) & v_c & (d_out > cfg.boundary_band_mm)
        del d_in
        core_n, band_in_n = int(core.sum()), int(band_in.sum())
        regions["inside_mask"] = reg(sel_crop=in_c, box=box)
        regions["core"] = reg(sel_crop=core, box=box)
        regions["inner_boundary_band"] = reg(sel_crop=band_in, box=box)
        regions["outer_boundary_band"] = reg(sel_crop=band_out, box=box)
        boundary_c = band_in | band_out
        regions["boundary_band_union"] = reg(sel_crop=boundary_c, box=box)
        far_all = valid.copy(); far_all[box] = False
        far_vals = np.concatenate([U[box][far_c], U[far_all]])
        del far_all
        regions["far_field"] = {"variance": region_stats(far_vals[::max(1, int(np.ceil(far_vals.size / cfg.far_max_samples)))]),
                                "n_total": int(far_vals.size)}
        del far_vals
        regions["definition"] = {"boundary_band_mm": cfg.boundary_band_mm,
                                 "sizes_voxels": {"core": core_n, "inner_band": band_in_n, "outer_band": int(band_out.sum())}}
        uc = U[box]
        core_mean = regions["core"]["variance"].get("mean")
        bnd_mean = regions["boundary_band_union"]["variance"].get("mean")
        ratio = (bnd_mean / core_mean) if core_mean and bnd_mean is not None and core_mean > 0 else None
        pc = mc_mean_probability[box]
        indec = in_c & (np.abs(pc - 0.5) < cfg.decision_halfwidth)
        ind_frac = float(indec.sum() / in_c.sum())
        ind_core = float((core & indec).sum() / core.sum()) if core.sum() else None
        report["decisiveness"] = {"definition": f"|mean probability - 0.5| < {cfg.decision_halfwidth}",
                                  "indecisive_fraction_of_mask": ind_frac, "indecisive_fraction_of_core": ind_core,
                                  "indecisive_fraction_of_boundary_band_inside": float((band_in & indec).sum() / max(1, band_in.sum()))}
        report["boundary_vs_core"] = {"mean_variance_boundary_band_over_core": ratio,
                                      "note": "descriptive ratio; uncertainty concentrated at the edge is expected for many segmentations and is not an error indicator by itself"}
        obs.append(_obs("uncertainty_summary", OBSERVED, "Uncertainty inside, around and away from the predicted region",
                        "Raw MC Dropout statistics per region. Descriptive only; not a probability of error and not calibrated.",
                        {"mean_variance_inside": regions["inside_mask"]["variance"]["mean"],
                         "mean_variance_core": core_mean, "mean_variance_boundary_band": bnd_mean,
                         "mean_variance_boundary_over_core": ratio,
                         "mean_variance_far_field": regions["far_field"]["variance"].get("mean")}))
        if ind_frac > cfg.indecisive_fraction_above:
            obs.append(_obs("high_indecisive_fraction", CONCERN, "Many predicted voxels have a mean probability close to 0.5",
                            "A large share of the predicted region is near the decision threshold across dropout passes. "
                            "That marks an indecisive prediction, not a confirmed error.",
                            {"indecisive_fraction_of_mask": ind_frac, "decision_halfwidth": cfg.decision_halfwidth},
                            {"indecisive_fraction_above": cfg.indecisive_fraction_above}))
        # deterministic vs MC-mean mask (both thresholded from interpolated probability maps: like with like)
        if deterministic_probability is not None:
            dp = deterministic_probability
            det = (np.where(valid, dp, 0) >= 0.5) & valid
            mcm = (np.where(valid, mc_mean_probability, 0) >= 0.5) & valid
            flip = det ^ mcm
            n_flip = int(np.count_nonzero(flip))
            dsc = dice(det, mcm)
            roi_box = crop_box(det | mcm, spacing, cfg.boundary_band_mm)
            comp = {"dice_deterministic_vs_mc_mean_mask": dsc, "voxels_deterministic": int(det.sum()), "voxels_mc_mean": int(mcm.sum()),
                    "voxels_changed": n_flip, "construction": "both masks are 0.5-thresholds of linearly interpolated native-grid probability maps"}
            if roi_box is not None and n_flip:
                fl_c, un_c = flip[roi_box], (det | mcm)[roi_box] & ~flip[roi_box]
                u_roi = U[roi_box]
                comp["mean_variance_at_changed_voxels"] = float(u_roi[fl_c].mean())
                comp["mean_variance_at_unchanged_mask_voxels"] = float(u_roi[un_c].mean()) if un_c.any() else None
            elif n_flip == 0:
                comp["mean_variance_at_changed_voxels"] = None
            report["deterministic_vs_mc_mask"] = comp
            if dsc is not None and dsc < cfg.det_mc_dice_below:
                obs.append(_obs("det_mc_disagreement", CONCERN, "Deterministic and MC-mean masks differ noticeably",
                                "Averaging dropout passes changes the segmentation more than the provisional limit. "
                                "It shows sensitivity of the prediction to dropout, not which mask is right.",
                                {"dice": dsc, "voxels_changed": n_flip}, {"det_mc_dice_below": cfg.det_mc_dice_below}))
        else:
            obs.append(_obs("deterministic_comparison_unavailable", UNAVAILABLE, "No deterministic probability supplied",
                            "The deterministic-versus-MC mask comparison was not computed.", {}))
    report.update(status="ok" if n_in else "empty_mask", regions=regions, observations=obs, observation_counts=_counts(obs),
                  limitations=limitations, timing_s={"total": time.perf_counter() - t0})
    return report


# ----------------------------------------------------------------------------------------------------
def stability_analysis(
    runs: Sequence[Mapping[str, Any]],
    affine,
    config: UncertaintyConfig | None = None,
    max_voxels: int = DEFAULT_MAX_VOXELS,
) -> dict:
    """Agreement of repeated MC Dropout inference runs on the SAME input with different dropout seeds.

    Each run: {"seed": int|None, "mc_mean_probability": float array (NaN = unprocessed), "mc_variance": float array (unbiased form),
    "num_passes": int}. Measures the Monte-Carlo noise of the estimator itself (more passes reduce it); it is not a measure of
    correctness. Mask of a run = (mean probability >= 0.5)."""
    t0 = time.perf_counter()
    cfg = (config or UncertaintyConfig()).validate()
    if len(runs) < 2:
        raise _issue("too_few_runs", "Stability analysis needs at least 2 runs.", "runs")
    aff = np.asarray(affine, dtype=float)
    spacing = np.linalg.norm(aff[:3, :3], axis=0)
    shape = runs[0]["mc_mean_probability"].shape
    T = {int(r["num_passes"]) for r in runs}
    if len(T) != 1:
        raise _issue("inconsistent_runs", f"runs use different num_passes: {sorted(T)}.", "runs")
    T = T.pop()
    for r in runs:
        _check_map("mc_mean_probability", r["mc_mean_probability"], shape)
        _check_map("mc_variance", r["mc_variance"], shape)
    valid = np.ones(shape, bool)
    for r in runs:
        valid &= np.isfinite(r["mc_mean_probability"])
    masks = [(np.where(valid, r["mc_mean_probability"], 0) >= 0.5) & valid for r in runs]
    vols = np.array([m.sum() for m in masks], dtype=float)
    voxvol = float(abs(np.linalg.det(aff[:3, :3])))
    pair = [{"runs": [i, j], "dice": dice(masks[i], masks[j])} for i, j in itertools.combinations(range(len(runs)), 2)]
    dices = [p["dice"] for p in pair if p["dice"] is not None]
    union = np.logical_or.reduce(masks)
    inter = np.logical_and.reduce(masks)
    out: dict = {
        "schema": "tumorguard.uncertainty_stability/1",
        "n_runs": len(runs), "num_passes_per_run": T, "seeds": [r.get("seed") for r in runs],
        "mask_definition": "mean probability >= 0.5 per run",
        "volumes_mm3": [float(v * voxvol) for v in vols],
        "volume_mean_mm3": float(vols.mean() * voxvol),
        "volume_std_mm3": float(vols.std(ddof=1) * voxvol),
        "volume_cv": float(vols.std(ddof=1) / vols.mean()) if vols.mean() > 0 else None,
        "pairwise_dice": pair, "min_pairwise_dice": min(dices) if dices else None,
        "mean_pairwise_dice": float(np.mean(dices)) if dices else None,
        "voxels_in_union": int(union.sum()), "voxels_in_all_runs": int(inter.sum()),
        "voxels_unstable": int(union.sum() - inter.sum()),
        "definitions": {"unstable_voxel": "in the predicted mask of some but not all runs",
                        "between_run_std": "population std across runs of the per-run mean probability"},
    }
    obs = []
    roi = crop_box(union, spacing, cfg.boundary_band_mm)
    if roi is not None:
        stack = np.stack([r["mc_mean_probability"][roi] for r in runs]).astype(np.float64)
        sd = stack.std(axis=0)
        un_c = (union[roi]) & ~inter[roi]
        st_c = inter[roi]
        out["between_run_std_of_mean_probability"] = {
            "in_unstable_voxels": float(sd[un_c].mean()) if un_c.any() else None,
            "in_stable_mask_voxels": float(sd[st_c].mean()) if st_c.any() else None,
            "max": float(sd.max())}
        mean_var = np.mean([population_variance(np.nan_to_num(r["mc_variance"][roi]), T) for r in runs], axis=0)
        rng = np.random.default_rng(cfg.sample_seed)
        rel = {"mean_within_run_variance_at_unstable_voxels": float(mean_var[un_c].mean()) if un_c.any() else None,
               "mean_within_run_variance_at_stable_mask_voxels": float(mean_var[st_c].mean()) if st_c.any() else None,
               "auc_variance_detects_unstable": auc(mean_var[un_c], mean_var[st_c], cfg.max_rank_samples, rng),
               "note": "relationship between per-run MC variance and disagreement between runs; descriptive, not calibration"}
        out["uncertainty_vs_instability"] = rel
    worst = min(dices) if dices else None
    cv = out["volume_cv"]
    flagged = (worst is not None and worst < cfg.stability_dice_below) or (cv is not None and cv > cfg.stability_volume_cv_above)
    obs.append(_obs("stability_summary", OBSERVED, "Agreement of repeated MC Dropout runs",
                    "Differences between runs that differ only in the dropout random seed.",
                    {"n_runs": len(runs), "num_passes": T, "min_pairwise_dice": worst, "volume_cv": cv,
                     "voxels_unstable": out["voxels_unstable"]}))
    if flagged:
        obs.append(_obs("unstable_across_runs", CONCERN, "Predicted mask changes between repeated dropout runs",
                        "The segmentation differs across runs that only differ in the dropout seed, so the MC estimate itself is noisy "
                        "(more passes would reduce this). This is not evidence about correctness.",
                        {"min_pairwise_dice": worst, "volume_cv": cv},
                        {"stability_dice_below": cfg.stability_dice_below, "stability_volume_cv_above": cfg.stability_volume_cv_above}))
    out.update(observations=obs, observation_counts=_counts(obs), timing_s={"total": time.perf_counter() - t0},
               limitations=["Runs share the input and weights and differ only in dropout masks: agreement measures Monte-Carlo noise of the estimator, "
                            "not correctness or calibration.",
                            "Seeded runs are reproducible only for a fixed batch size; the seed list is reported.",
                            "Thresholds are provisional engineering defaults."])
    return out


def _counts(obs: list) -> dict:
    return {c: sum(o["category"] == c for o in obs) for c in (OBSERVED, CONCERN, UNAVAILABLE)}
