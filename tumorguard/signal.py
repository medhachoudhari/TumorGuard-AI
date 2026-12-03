"""MRI signal analysis of a predicted tumour mask (Phase D).

Measures how the intensities of each MRI sequence inside the predicted region relate to (a) a ring of tissue
around it and (b) the far field. It reports MEASUREMENTS plus caveats. It never infers tumour presence/absence,
grade, stage or enhancement meaning from intensity, never normalises or modifies the MRI, and never resamples:
volumes must share the mask's shape/affine/orientation or the call is rejected.

Intensities are relative (scanner, sequence parameters, preprocessing). No universal intensity threshold is used;
contrast is described with scale-free quantities. All indicator thresholds are PROVISIONAL engineering defaults.

Quantities (x = intensities inside the mask, y = ring, z = far field; finite tissue voxels only):
  tissue            voxel value > background_value (BraTS-style skull-stripped data: 0 = background)
  ring              tissue voxels outside the mask within ring_mm (Euclidean, voxel-spacing aware) of the mask
  far field         tissue voxels outside the mask farther than ring_mm
  median/mean/std   plain; std uses ddof=1;  MAD = median(|v - median|)
  median difference median(x) - median(y);   ratio = median(x)/median(y) if median(y) > 0
  Cohen's d         (mean x - mean y) / sqrt(((nx-1)sx^2 + (ny-1)sy^2)/(nx+ny-2))
  robust effect     (median x - median y) / (1.4826 MAD_y)
  AUC               P(x > y) + 0.5 P(x = y) (Mann-Whitney, average ranks; each group capped at max_rank_samples)
  separation        |2 AUC - 1|  (0 = identical distributions, 1 = fully separated), sign of (AUC - 0.5) = direction
"""
from __future__ import annotations

import time
from dataclasses import dataclass, fields
from typing import Any, Mapping

import numpy as np
from nibabel import orientations as nio
from scipy import ndimage as ndi
from scipy.stats import rankdata

from .config import DEFAULT_AFFINE_ATOL, DEFAULT_MAX_VOXELS, MODALITIES
from .errors import issue as _issue
from .geometry import _f, _obs, _vec, validate_mask_and_affine

SCHEMA = "tumorguard.signal_audit/1"
OBSERVED, CONCERN, UNAVAILABLE = "observed_evidence", "potential_concern", "unavailable_evidence"
PERCENTILES = (1, 5, 25, 50, 75, 95, 99)

DISCLAIMER = (
    "Measured MRI intensity characteristics of a predicted region. Intensities are relative and acquisition-dependent; "
    "they do not prove or exclude tumour, say nothing about grade or stage, and are not clinically validated. "
    "Thresholds are provisional."
)

_THRESHOLD_DOCS = {
    "ring_mm": "width of the surrounding tissue ring (measurement setting, not a clinical value)",
    "min_region_voxels": "fewer voxels than this in the mask or the ring: statistics are reported but flagged as unreliable",
    "low_separation_below": "separation (|2AUC-1|) below this means the distributions overlap strongly",
    "mask_background_fraction_above": "fraction of mask voxels with no signal (<= background) above which a concern is raised",
    "direction_disagreement_min_separation": "both FLAIR and T2 need at least this separation, in opposite directions, to raise the FLAIR/T2 disagreement concern",
}


@dataclass(frozen=True)
class SignalConfig:
    """Settings. Every threshold is a PROVISIONAL default with no clinical validation."""
    ring_mm: float = 5.0
    min_region_voxels: int = 50
    background_value: float = 0.0
    low_separation_below: float = 0.2
    mask_background_fraction_above: float = 0.05
    direction_disagreement_min_separation: float = 0.3
    hist_bins: int = 32
    max_rank_samples: int = 200_000
    far_max_samples: int = 1_000_000  # far field is systematically subsampled (every k-th voxel) above this
    sample_seed: int = 0  # fixed: subsampling for AUC is deterministic
    affine_atol: float = DEFAULT_AFFINE_ATOL

    def validate(self) -> "SignalConfig":
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
                raise _issue("bad_signal_config", f"{f.name} must be a finite number, got {v!r}.", f.name)
        if self.ring_mm <= 0 or self.affine_atol < 0:
            raise _issue("bad_signal_config", "ring_mm must be > 0 and affine_atol >= 0.", "ring_mm")
        if self.min_region_voxels < 1 or self.hist_bins < 2 or self.max_rank_samples < 2:
            raise _issue("bad_signal_config", "min_region_voxels>=1, hist_bins>=2, max_rank_samples>=2 required.", "min_region_voxels")
        for n in ("low_separation_below", "direction_disagreement_min_separation"):
            if not 0 < getattr(self, n) <= 1:
                raise _issue("bad_signal_config", f"{n} must be in (0, 1].", n)
        if not 0 <= self.mask_background_fraction_above < 1:
            raise _issue("bad_signal_config", "mask_background_fraction_above must be in [0, 1).", "mask_background_fraction_above")
        return self

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> "SignalConfig":
        d = dict(d or {})
        known = {f.name: f for f in fields(cls)}
        unknown = sorted(set(d) - set(known))
        if unknown:
            raise _issue("bad_signal_config", f"Unknown signal setting(s): {unknown}. Known: {sorted(known)}.", "config")
        kw = {}
        for k, v in d.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise _issue("bad_signal_config", f"{k} must be a number, got {v!r}.", k)
            kw[k] = int(v) if known[k].type in ("int", int) else float(v)
        return cls(**kw).validate()

    def thresholds_report(self) -> dict:
        return {k: {"value": getattr(self, k), "provisional": True, "clinically_validated": False, "meaning": doc}
                for k, doc in _THRESHOLD_DOCS.items()}


# ----------------------------------------------------------------------------------------------------
def _stats(v: np.ndarray) -> dict:
    n = int(v.size)
    if n == 0:
        return {"n": 0}
    f = v.astype(np.float64, copy=False)
    med = float(np.median(f))
    return {"n": n, "mean": float(f.mean()), "std": float(f.std(ddof=1)) if n > 1 else None, "median": med,
            "mad": float(np.median(np.abs(f - med))), "min": float(f.min()), "max": float(f.max()),
            "percentiles": {str(q): float(x) for q, x in zip(PERCENTILES, np.percentile(f, PERCENTILES))}}


def _contrast(x: np.ndarray, y: np.ndarray, cfg: SignalConfig, rng) -> dict | None:
    if x.size == 0 or y.size == 0:
        return None
    xf, yf = x.astype(np.float64, copy=False), y.astype(np.float64, copy=False)
    sampled = x.size > cfg.max_rank_samples or y.size > cfg.max_rank_samples
    xs = xf if xf.size <= cfg.max_rank_samples else rng.choice(xf, cfg.max_rank_samples, replace=False)
    ys = yf if yf.size <= cfg.max_rank_samples else rng.choice(yf, cfg.max_rank_samples, replace=False)
    r = rankdata(np.concatenate([xs, ys]), method="average")
    auc = float((r[: xs.size].sum() - xs.size * (xs.size + 1) / 2) / (xs.size * ys.size))
    mx, my = float(np.median(xf)), float(np.median(yf))
    mad_y = float(np.median(np.abs(yf - my)))
    pooled = None
    if xf.size > 1 and yf.size > 1:
        pooled = float(np.sqrt(((xf.size - 1) * xf.var(ddof=1) + (yf.size - 1) * yf.var(ddof=1)) / (xf.size + yf.size - 2)))
    return {
        "median_difference": mx - my, "mean_difference": float(xf.mean() - yf.mean()),
        "ratio_of_medians": mx / my if my > 0 else None,
        "cohens_d": (float(xf.mean() - yf.mean()) / pooled) if pooled else None,
        "robust_effect_mad_units": (mx - my) / (1.4826 * mad_y) if mad_y > 0 else None,
        "auc_inside_greater": auc, "separation": abs(2 * auc - 1),
        "direction": "inside_higher" if auc > 0.5 else "inside_lower" if auc < 0.5 else "equal",
        "auc_subsampled": bool(sampled),
    }


def _hist(x: np.ndarray, y: np.ndarray, bins: int) -> dict | None:
    if x.size == 0 and y.size == 0:
        return None
    allv = np.concatenate([x, y]).astype(np.float64)
    lo, hi = np.percentile(allv, [1, 99])
    if not hi > lo:
        lo, hi = float(allv.min()), float(allv.max())
    if not hi > lo:
        hi = lo + 1.0
    edges = np.linspace(lo, hi, bins + 1)
    def h(v):
        v = v.astype(np.float64)
        return {"counts": np.histogram(v, bins=edges)[0].astype(int).tolist(),
                "below_range": int((v < lo).sum()), "above_range": int((v > hi).sum())}
    return {"range": "1st-99th percentile of inside+ring values", "bin_edges": _vec(edges), "inside": h(x), "ring": h(y)}


def _compat(affine, other, name, atol):
    other = np.asarray(other, dtype=float)
    if other.shape != (4, 4) or not np.all(np.isfinite(other)):
        raise _issue("invalid_affine", f"'{name}' affine must be a finite 4x4 matrix.", name)
    if nio.aff2axcodes(other) != nio.aff2axcodes(affine):
        raise _issue("orientation_mismatch", f"'{name}' orientation {''.join(nio.aff2axcodes(other))} differs from the mask "
                     f"{''.join(nio.aff2axcodes(affine))}; volumes are never reoriented or resampled silently.", name)
    if not np.allclose(other, affine, atol=atol, rtol=0):
        raise _issue("affine_mismatch", f"'{name}' affine differs from the mask affine by "
                     f"{float(np.abs(other - affine).max()):.3g} (> {atol}); volumes are never resampled silently.", name)


def analyze_signal(
    volumes: Mapping[str, np.ndarray],
    mask: np.ndarray,
    affine,
    config: SignalConfig | None = None,
    modality_affines: Mapping[str, Any] | None = None,
    available: np.ndarray | None = None,
    expected: tuple = MODALITIES,
    context: Mapping[str, Any] | None = None,
    max_voxels: int = DEFAULT_MAX_VOXELS,
) -> dict:
    """Signal analysis of `mask` against each volume in `volumes` (native arrays on the mask's grid).

    Inputs are only read. Raises InputValidationError on shape/affine/orientation mismatch or invalid arguments;
    reports (does not raise) all-zero/constant volumes, non-finite voxels and tiny regions."""
    t0 = time.perf_counter()
    cfg = (config or SignalConfig()).validate()
    mb, aff = validate_mask_and_affine(mask, affine, max_voxels)
    shape = mb.shape
    if not volumes:
        raise _issue("no_modalities", "At least one MRI volume is required.", "volumes")
    for name, v in volumes.items():
        if not isinstance(v, np.ndarray) or v.dtype.kind not in "biuf":
            raise _issue("bad_volume_type", f"'{name}' must be a numeric numpy array.", name)
        if v.shape != shape:
            raise _issue("shape_mismatch", f"'{name}' shape {tuple(v.shape)} != mask shape {tuple(shape)}; volumes are never resized.", name)
        if modality_affines is not None and name in modality_affines:
            _compat(aff, modality_affines[name], name, cfg.affine_atol)
    if available is not None and (not isinstance(available, np.ndarray) or available.shape != shape):
        raise _issue("bad_available_shape", f"'available' must be an array of shape {tuple(shape)}.", "available")
    avail = None if available is None else (available != 0)
    L = aff[:3, :3]
    spacing = np.linalg.norm(L, axis=0)
    missing = [m for m in expected if m not in volumes]
    inside = mb if avail is None else (mb & avail)
    n_in = int(np.count_nonzero(inside))

    report: dict = {
        "schema": SCHEMA,
        "input": {"shape": list(shape), "affine": aff.tolist(), "voxel_spacing_mm_by_array_axis": _vec(spacing),
                  "axis_codes_from_affine": list(nio.aff2axcodes(aff)), "modalities_provided": sorted(volumes),
                  "modalities_missing": missing, "mask_voxels": n_in, "context": dict(context) if context else None,
                  "spatial_compatibility": "verified: shapes equal" + ("; affines and orientation equal" if modality_affines else
                                                                       "; affines not supplied, caller must guarantee a shared grid")},
        "thresholds": cfg.thresholds_report(), "disclaimer": DISCLAIMER,
    }
    limitations = [
        "Intensities are relative and acquisition-dependent; no cross-scan normalisation is applied and no universal intensity threshold exists.",
        "These are measurements of the predicted region versus surrounding tissue; they do not show that a tumour is present or absent, "
        "and a tumour need not differ from its surroundings in every sequence (for example, without enhancement on T1ce).",
        "The surrounding ring mixes tissue types (normal parenchyma, oedema, CSF, vessels); it is not a validated 'normal tissue' reference.",
        "Background is taken as voxels <= background_value (BraTS-style skull-stripped convention); data with another convention is not handled.",
        "Distances use the per-axis voxel sizes from the affine; for oblique affines the ring is approximate.",
        "Modalities are required to share one grid; registration quality is not assessed.",
        "Not validated on real MRI data. Thresholds are provisional engineering defaults.",
        "Statistics describe the pixel values as stored (no NaN/Inf voxels or background are imputed or changed).",
    ]
    obs = []
    if missing:
        obs.append(_obs("modality_missing", UNAVAILABLE, "Expected MRI sequence(s) not provided",
                        "Signal analysis was not performed for these sequences.", {"missing": missing}))
    if n_in == 0:
        obs.append(_obs("empty_mask", UNAVAILABLE, "Empty mask", "No predicted region, so no signal comparison is possible. "
                        "This does not indicate the absence of tumour.", {"mask_voxels": 0}))
        report.update(status="empty_mask", modalities={}, observations=obs, limitations=limitations,
                      observation_counts=_counts(obs), timing_s={"total": time.perf_counter() - t0})
        return report

    # crop around the mask (+ ring) so the distance transform is local
    nzs = [np.flatnonzero(np.count_nonzero(inside, axis=tuple(j for j in range(3) if j != a))) for a in range(3)]
    pad = [int(np.ceil(cfg.ring_mm / spacing[a])) + 1 for a in range(3)]
    lo = [max(0, int(nzs[a][0]) - pad[a]) for a in range(3)]
    hi = [min(shape[a], int(nzs[a][-1]) + 1 + pad[a]) for a in range(3)]
    box = tuple(slice(lo[a], hi[a]) for a in range(3))
    in_c = inside[box]
    d_out = ndi.distance_transform_edt(~in_c, sampling=spacing)
    ring_geom = (~in_c) & (d_out <= cfg.ring_mm)
    far_geom = (~in_c) & (d_out > cfg.ring_mm)
    del d_out
    av_c = None if avail is None else avail[box]
    rng = np.random.default_rng(cfg.sample_seed)

    mods: dict = {}
    for name in sorted(volumes, key=lambda m: (MODALITIES.index(m) if m in MODALITIES else 99, m)):
        vol = volumes[name]
        finite = np.isfinite(vol) if vol.dtype.kind == "f" else None
        n_nan = int(np.isnan(vol).sum()) if finite is not None else 0
        n_inf = int(np.isinf(vol).sum()) if finite is not None else 0
        if finite is not None and finite.any():
            vmin = float(np.min(vol, where=finite, initial=np.inf))  # no full-volume copies
            vmax = float(np.max(vol, where=finite, initial=-np.inf))
        elif finite is None:
            vmin, vmax = float(vol.min()), float(vol.max())
        else:
            vmin = vmax = None  # no finite voxel at all
        validity = {"dtype": str(vol.dtype), "n_nan": n_nan, "n_inf": n_inf, "min_finite": vmin, "max_finite": vmax,
                    "all_zero": bool(vmin == 0 and vmax == 0), "constant": bool(vmin is not None and vmin == vmax)}
        entry: dict = {"validity": validity}
        if vmin is None or validity["constant"]:
            entry.update(status="unable_to_assess", reason="all-zero volume" if validity["all_zero"] else
                         "constant volume" if validity["constant"] else "no finite voxels")
            obs.append(_obs("modality_unusable", UNAVAILABLE, f"{name.upper()} unusable for signal analysis",
                            f"The {name} volume is {entry['reason']}, so no intensity comparison is possible.",
                            {"modality": name, **validity}))
            mods[name] = entry
            continue
        v_c = vol[box]
        ok_c = (v_c > cfg.background_value) if finite is None else ((v_c > cfg.background_value) & finite[box])
        if av_c is not None:
            ok_c = ok_c & av_c
        x = v_c[in_c & ok_c]
        y = v_c[ring_geom & ok_c]
        zc = v_c[far_geom & ok_c]
        outside_box = vol > cfg.background_value
        if finite is not None:
            outside_box &= finite
        if avail is not None:
            outside_box &= avail
        outside_box[box] = False  # the crop box was handled above; everything outside it is farther than ring_mm
        z = np.concatenate([zc, vol[outside_box]])
        del outside_box
        z_total = int(z.size)
        stride = int(np.ceil(z_total / cfg.far_max_samples)) if z_total > cfg.far_max_samples else 1
        z = z[::stride]  # deterministic systematic sample in voxel order; exact count and stride are reported
        bad = in_c & ~(v_c > cfg.background_value) if finite is None else in_c & ~((v_c > cfg.background_value) & finite[box])
        n_void = int(np.count_nonzero(bad))
        warn = []
        if x.size < cfg.min_region_voxels:
            warn.append(f"only {x.size} tissue voxels inside the mask (< {cfg.min_region_voxels}); statistics are unreliable")
        if y.size < cfg.min_region_voxels:
            warn.append(f"only {y.size} tissue voxels in the surrounding ring (< {cfg.min_region_voxels}); contrast is unreliable")
        entry.update(
            status="ok", n_nonfinite_excluded_in_mask=int(np.count_nonzero(in_c & ~np.isfinite(v_c))) if finite is not None else 0,
            regions={"inside": _stats(x), "ring": _stats(y),
                     "far_field": {**_stats(z), "n_total": z_total, "systematic_stride": stride}},
            histogram=_hist(x, y, cfg.hist_bins),
            contrast_vs_ring=_contrast(x, y, cfg, rng), contrast_vs_far_field=_contrast(x, z, cfg, rng),
            mask_in_signal_void={"n_voxels": n_void, "fraction_of_mask": n_void / n_in},
            sample_size_warnings=warn,
        )
        if n_nan or n_inf:
            obs.append(_obs("nonfinite_values", CONCERN, f"{name.upper()} contains NaN/Inf voxels",
                            "Non-finite voxels were excluded from every statistic; the data was not altered.",
                            {"modality": name, "n_nan": n_nan, "n_inf": n_inf}))
        if warn:
            obs.append(_obs("insufficient_samples", UNAVAILABLE, f"{name.upper()}: small sample",
                            "A region has too few voxels for stable statistics.", {"modality": name, "warnings": warn,
                                                                                    "n_inside": int(x.size), "n_ring": int(y.size)},
                            {"min_region_voxels": cfg.min_region_voxels}))
        if n_void / n_in > cfg.mask_background_fraction_above:
            obs.append(_obs("mask_in_signal_void", CONCERN, f"Predicted region includes no-signal voxels in {name.upper()}",
                            "A share of the predicted voxels has no signal (<= background) in this sequence. This can follow from "
                            "skull-stripping, resampling at the brain edge, or a mask extending outside the imaged tissue.",
                            {"modality": name, "voxels": n_void, "fraction_of_mask": n_void / n_in},
                            {"mask_background_fraction_above": cfg.mask_background_fraction_above}))
        mods[name] = entry

    usable = {m: e for m, e in mods.items() if e.get("status") == "ok" and e["contrast_vs_ring"] is not None
              and not e["sample_size_warnings"]}
    summ = {m: {"separation": e["contrast_vs_ring"]["separation"], "direction": e["contrast_vs_ring"]["direction"],
                "auc_inside_greater": e["contrast_vs_ring"]["auc_inside_greater"],
                "median_difference": e["contrast_vs_ring"]["median_difference"]} for m, e in usable.items()}
    if summ:
        obs.append(_obs("signal_separation_summary", OBSERVED, "Inside-versus-ring intensity separation per sequence",
                        "Scale-free overlap between the intensities inside the predicted region and the surrounding ring "
                        "(0 = identical distributions, 1 = fully separated). Measurement only; no tissue interpretation implied.",
                        {"per_modality": summ}))
        if all(s["separation"] < cfg.low_separation_below for s in summ.values()) and len(summ) >= 1:
            obs.append(_obs("low_separation_all_modalities", CONCERN, "Predicted region barely differs from its surroundings in any analysed sequence",
                            "In every assessable sequence the intensity distribution inside the mask overlaps strongly with the ring. "
                            "Tumours can be subtle, so this is not evidence of error by itself; it means the image signal gives little "
                            "independent support for the region's boundary.",
                            {"per_modality_separation": {m: s["separation"] for m, s in summ.items()}},
                            {"low_separation_below": cfg.low_separation_below}))
        if "flair" in summ and "t2" in summ:
            f_, t_ = summ["flair"], summ["t2"]
            m_ = cfg.direction_disagreement_min_separation
            if f_["separation"] >= m_ and t_["separation"] >= m_ and f_["direction"] != t_["direction"]:
                obs.append(_obs("flair_t2_direction_disagreement", CONCERN, "FLAIR and T2 differ in the direction of inside-versus-ring contrast",
                                "FLAIR and T2 often change together in the same direction, so opposite directions are unusual here. "
                                "This is an engineering heuristic, not an established rule, and can have benign causes.",
                                {"flair": f_, "t2": t_}, {"direction_disagreement_min_separation": m_}))
    report.update(status="ok", modalities=mods, observations=obs, observation_counts=_counts(obs), limitations=limitations,
                  regions_definition={"ring_mm": cfg.ring_mm, "background_value": cfg.background_value,
                                      "crop_box_voxel": {"min": lo, "max_exclusive": hi}},
                  timing_s={"total": time.perf_counter() - t0})
    return report


def _counts(obs: list) -> dict:
    return {c: sum(o["category"] == c for o in obs) for c in (OBSERVED, CONCERN, UNAVAILABLE)}
