"""3D geometry audit of a predicted segmentation mask.

Independent of the model: input is a binary 3D mask plus the 4x4 voxel->world affine of the grid the
mask lives on. The mask is never modified, reoriented or resampled; every physical quantity comes from
that affine (anisotropic and oblique grids are handled, isotropy is never assumed).

The audit reports MEASUREMENTS and OBSERVATIONS about the geometry of the mask. It is not a diagnosis,
grade, stage or treatment statement, it is not proof that the segmentation is right or wrong, and it
does not produce a combined reliability score. Indicator thresholds (GeometryConfig) are PROVISIONAL
engineering defaults, not clinically validated. MRI-signal and uncertainty evidence are deliberately kept
out of this module.

Formulas (V = component volume, A = surface area, n = voxel count, v = |det(affine[:3,:3])|):
  volume            V = n * v                         (mm^3; cm^3 = mm^3 / 1000)
  surface area      A = area of the marching-cubes isosurface (level 0.5, run on the zero-padded
                    component crop, vertices mapped to mm by the affine linear part)
  voxel-face area   A_face = sum over axes a of (#fg/bg face transitions along a) * |col_b x col_c|
                    (staircase upper bound, reported for transparency, not used in ratios)
  surface/volume    A / V                              (1/mm)
  sphericity        pi^(1/3) * (6 V)^(2/3) / A         (1 for a sphere; discretisation can push the
                    marching-cubes estimate slightly above 1 for small objects - reported unclipped)
  surface ratio     A / A_sphere(V) = 1 / sphericity   (boundary irregularity indicator)
  covariance        C = L (C_idx + I/12) L^T where C_idx is the voxel-index covariance of the component
                    and I/12 the variance of a unit voxel (keeps 1-voxel-thick objects finite)
  principal axes    full axis length = 2 sqrt(5 lambda_i), lambda_1 >= lambda_2 >= lambda_3 (equivalent ellipsoid)
  elongation        major / intermediate axis length
  flatness          intermediate / minor axis length
  aspect ratio      major / minor axis length
  extent            n / (voxels in the voxel-aligned bounding box)
  solidity          V / V_hull, hull of the voxel corners of boundary voxels (<= 1 by construction)
  boundary fraction (#boundary voxels) / n, boundary = voxel with a 6-neighbour outside the component
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping

import numpy as np
from nibabel import orientations as nio
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull, QhullError, cKDTree
from skimage.measure import marching_cubes, mesh_surface_area

from .config import DEFAULT_MAX_VOXELS
from .errors import issue as _issue

SCHEMA = "tumorguard.geometry_audit/1"
NORMAL, CONCERN, UNABLE = "normal_geometric_observation", "potential_geometry_concern", "unable_to_assess"

DISCLAIMER = (
    "Geometric observations about a predicted mask. They are not a diagnosis, grade, stage or treatment "
    "recommendation, and not proof of segmentation error or correctness. Thresholds are provisional and "
    "not clinically validated; no combined reliability score is computed."
)

_CONN_STRUCT_RANK = {6: 1, 18: 2, 26: 3}

_THRESHOLD_DOCS = {
    "small_component_mm3": "components other than the largest with volume below this are 'small isolated'",
    "fragmentation_min_components": "this many components or more counts as fragmentation",
    "fragmentation_largest_fraction_below": "with >= 2 components, a largest-component volume fraction below this counts as fragmentation",
    "elongation_ratio_above": "major/intermediate axis ratio at or above this is flagged as extreme shape",
    "aspect_ratio_above": "major/minor axis ratio at or above this is flagged as extreme shape",
    "sphericity_below": "sphericity at or below this is flagged as extreme shape",
    "solidity_below": "solidity at or below this is flagged as extreme shape",
    "separation_mm_above": "a component whose nearest voxel is farther than this from the largest component is spatially separated",
    "axial_gap_slices_at_least": "a run of this many empty axial slices inside the occupied axial span is an axial discontinuity",
    "min_voxels_for_shape": "components with fewer voxels get no shape/surface analysis",
    "max_boundary_voxels": "components with a larger boundary skip surface/hull/distance analysis (cost guard, not a clinical limit)",
}


@dataclass(frozen=True)
class GeometryConfig:
    """Analysis settings. Every threshold is a PROVISIONAL default with no clinical validation."""
    connectivity: int = 26  # voxel adjacency for components: 6 (faces), 18 (+edges), 26 (+corners)
    small_component_mm3: float = 100.0
    fragmentation_min_components: int = 5
    fragmentation_largest_fraction_below: float = 0.7
    elongation_ratio_above: float = 3.0
    aspect_ratio_above: float = 5.0
    sphericity_below: float = 0.35
    solidity_below: float = 0.6
    separation_mm_above: float = 30.0
    axial_gap_slices_at_least: int = 3
    min_voxels_for_shape: int = 30
    max_listed_components: int = 100  # components reported individually (largest first); totals cover all
    max_shape_components: int = 20  # largest components that get surface/shape/distance analysis
    max_boundary_voxels: int = 400_000  # larger boundaries (pathological masks) skip surface/hull/distance (cost guard)

    def validate(self) -> "GeometryConfig":
        if self.connectivity not in _CONN_STRUCT_RANK:
            raise _issue("bad_geometry_config", f"connectivity must be 6, 18 or 26, got {self.connectivity}.", "connectivity")
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
                raise _issue("bad_geometry_config", f"{f.name} must be a finite number, got {v!r}.", f.name)
        if not 0 < self.fragmentation_largest_fraction_below <= 1:
            raise _issue("bad_geometry_config", "fragmentation_largest_fraction_below must be in (0, 1].", "fragmentation_largest_fraction_below")
        if not 0 < self.sphericity_below <= 1 or not 0 < self.solidity_below <= 1:
            raise _issue("bad_geometry_config", "sphericity_below and solidity_below must be in (0, 1].", "sphericity_below")
        for name in ("small_component_mm3", "elongation_ratio_above", "aspect_ratio_above", "separation_mm_above"):
            if getattr(self, name) <= 0:
                raise _issue("bad_geometry_config", f"{name} must be > 0.", name)
        for name in ("fragmentation_min_components", "axial_gap_slices_at_least", "min_voxels_for_shape",
                     "max_listed_components", "max_shape_components", "max_boundary_voxels"):
            if getattr(self, name) < 1:
                raise _issue("bad_geometry_config", f"{name} must be >= 1.", name)
        return self

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> "GeometryConfig":
        """Build from a user-supplied mapping; unknown keys are rejected, never ignored."""
        d = dict(d or {})
        known = {f.name: f for f in fields(cls)}
        unknown = sorted(set(d) - set(known))
        if unknown:
            raise _issue("bad_geometry_config", f"Unknown geometry setting(s): {unknown}. Known: {sorted(known)}.", "config")
        kw = {}
        for k, v in d.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise _issue("bad_geometry_config", f"{k} must be a number, got {v!r}.", k)
            kw[k] = int(v) if known[k].type in ("int", int) else float(v)
        return cls(**kw).validate()

    def thresholds_report(self) -> dict:
        return {k: {"value": getattr(self, k), "provisional": True, "clinically_validated": False, "meaning": doc}
                for k, doc in _THRESHOLD_DOCS.items()}


# --------------------------------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------------------------------
def _validate_inputs(mask, affine, max_voxels):
    if not isinstance(mask, np.ndarray):
        raise _issue("bad_mask_type", f"mask must be a numpy array, got {type(mask).__name__}.", "mask")
    if mask.ndim != 3:
        raise _issue("bad_dimensions", f"mask must be 3D, got shape {tuple(mask.shape)}.", "mask")
    if mask.size == 0:
        raise _issue("bad_dimensions", f"mask has an empty axis: shape {tuple(mask.shape)}.", "mask")
    if mask.size > max_voxels:
        raise _issue("volume_too_large", f"mask has {mask.size} voxels (limit {max_voxels}).", "mask")
    if mask.dtype.kind not in "biuf":
        raise _issue("bad_mask_type", f"mask dtype {mask.dtype} is not boolean/integer/float.", "mask")
    try:
        a = np.asarray(affine, dtype=float)
    except (TypeError, ValueError):
        raise _issue("invalid_affine", "affine is not a numeric 4x4 matrix.", "affine")
    if a.shape != (4, 4) or not np.all(np.isfinite(a)):
        raise _issue("invalid_affine", f"affine must be a finite 4x4 matrix, got shape {a.shape}.", "affine")
    if not np.allclose(a[3], [0, 0, 0, 1]):
        raise _issue("invalid_affine", "affine bottom row must be [0, 0, 0, 1].", "affine")
    L = a[:3, :3]
    sp = np.linalg.norm(L, axis=0)
    if np.any(sp <= 0):
        raise _issue("bad_voxel_spacing", f"affine has zero-length voxel axes: {sp.tolist()}.", "affine")
    if np.linalg.matrix_rank(L) < 3:
        raise _issue("invalid_affine", "affine is singular (not a valid voxel-to-space mapping).", "affine")
    if mask.dtype.kind == "b":
        mb = mask
    else:
        if mask.dtype.kind == "f" and not np.isfinite(mask).all():
            raise _issue("non_finite_values", "mask contains NaN/Inf.", "mask")
        mb = mask != 0
        if np.count_nonzero((mask != 0) & (mask != 1)):
            raise _issue("non_binary_mask", "mask must contain only 0 and 1 (it is not thresholded or relabelled silently).", "mask")
    return mb, a


validate_mask_and_affine = _validate_inputs  # shared with the signal and uncertainty modules


def _f(x) -> float:
    return float(x)


def _vec(x) -> list:
    return [float(v) for v in np.asarray(x).ravel()]


def _obs(code, category, title, explanation, evidence=None, threshold=None) -> dict:
    o = {"code": code, "category": category, "title": title, "explanation": explanation, "evidence": evidence or {}}
    if threshold:
        o["thresholds"] = {k: {"value": v, "provisional": True} for k, v in threshold.items()}
    return o


# --------------------------------------------------------------------------------------------------
# per-component shape
# --------------------------------------------------------------------------------------------------
def _boundary(pad: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Global voxel indices of boundary voxels of a zero-padded bool component crop."""
    eroded = ndi.binary_erosion(pad, structure=ndi.generate_binary_structure(3, 1), border_value=0)
    return np.argwhere(pad & ~eroded) - 1 + start


def _shape_metrics(pad: np.ndarray, bnd: np.ndarray, L: np.ndarray, voxvol: float, n: int,
                   cfg: GeometryConfig) -> dict:
    """pad: zero-padded bool component crop; bnd: its boundary voxels (global indices)."""
    out: dict = {"assessed": True, "voxel_face_surface_area_mm2": None, "surface_area_mm2": None}
    # staircase face area (exact for the voxel set)
    face = 0.0
    for a in range(3):
        b, c = [i for i in range(3) if i != a]
        n_tr = int(np.count_nonzero(np.diff(pad.view(np.int8), axis=a)))
        face += n_tr * float(np.linalg.norm(np.cross(L[:, b], L[:, c])))
    out["voxel_face_surface_area_mm2"] = face
    V = n * voxvol
    try:
        verts, faces, _, _ = marching_cubes(pad.astype(np.float32), level=0.5, allow_degenerate=False)
        A = float(mesh_surface_area(verts @ L.T, faces))
    except (RuntimeError, ValueError):
        A = None
    if A and A > 0:
        out["surface_area_mm2"] = A
        out["surface_to_volume_per_mm"] = A / V
        out["sphericity"] = float(np.pi ** (1 / 3) * (6 * V) ** (2 / 3) / A)
        out["surface_area_ratio_to_sphere"] = float(A / (np.pi ** (1 / 3) * (6 * V) ** (2 / 3)))
    else:
        out["surface_note"] = "marching cubes produced no surface"
    out["boundary_voxel_fraction"] = float(len(bnd) / n)
    box = np.array(pad.shape) - 2
    out["extent"] = float(n / np.prod(box))
    # convex hull of boundary voxel corners (index space), volume scaled by |det L|
    try:
        off = np.array([[dx, dy, dz] for dx in (-1, 1) for dy in (-1, 1) for dz in (-1, 1)])
        pts2 = (2 * bnd[:, None, :] + off[None, :, :]).reshape(-1, 3)  # doubled coords: integers
        pts2 -= pts2.min(axis=0)
        s = pts2.max(axis=0) + 1
        key = (pts2[:, 0] * s[1] + pts2[:, 1]) * s[2] + pts2[:, 2]
        _, first = np.unique(key, return_index=True)
        hull = ConvexHull(pts2[first].astype(float) / 2.0)
        out["convex_hull_volume_mm3"] = float(hull.volume * voxvol)
        out["solidity"] = float(min(1.0, V / (hull.volume * voxvol)))
    except (QhullError, ValueError):
        out["solidity"] = None
    return out


def _axes_from_cov(cov_world: np.ndarray) -> np.ndarray:
    """(n,3,3) covariance -> (n,3) full principal axis lengths, major first."""
    lam = np.clip(np.linalg.eigvalsh(cov_world), 0, None)[:, ::-1]
    return 2.0 * np.sqrt(5.0 * lam)


# --------------------------------------------------------------------------------------------------
# main entry point
# --------------------------------------------------------------------------------------------------
def analyze_mask(
    mask: np.ndarray,
    affine,
    config: GeometryConfig | None = None,
    available: np.ndarray | None = None,
    context: Mapping[str, Any] | None = None,
    max_voxels: int = DEFAULT_MAX_VOXELS,
) -> dict:
    """Geometry audit of a binary 3D mask on the grid described by `affine` (voxel index -> world mm).

    `available` (optional, same shape): voxels belonging to slices the model actually processed; used only to
    flag components that touch an unprocessed slice (possible truncation). `context` is echoed under
    report["input"]["context"]. Returns a JSON-safe dict; the input arrays are not modified.
    """
    t0 = time.perf_counter()
    cfg = (config or GeometryConfig()).validate()
    mb, aff = _validate_inputs(mask, affine, max_voxels)
    shape = tuple(int(s) for s in mb.shape)
    L, t = aff[:3, :3], aff[:3, 3]
    spacing = np.linalg.norm(L, axis=0)
    voxvol = float(abs(np.linalg.det(L)))
    axcodes = nio.aff2axcodes(aff)
    ornt = nio.io_orientation(aff)
    axial = int(np.flatnonzero(ornt[:, 0] == 2)[0])
    others = [i for i in range(3) if i != axial]
    inplane_area = float(np.linalg.norm(np.cross(L[:, others[0]], L[:, others[1]])))

    avail_slices = None
    if available is not None:
        if not isinstance(available, np.ndarray) or available.shape != shape:
            raise _issue("bad_available_shape", f"'available' must be an array of shape {shape}.", "available")
        avail_slices = np.any(available != 0, axis=tuple(others))

    report: dict = {
        "schema": SCHEMA,
        "input": {
            "shape": list(shape), "affine": aff.tolist(),
            "voxel_spacing_mm_by_array_axis": _vec(spacing), "voxel_volume_mm3": voxvol,
            "axis_codes_from_affine": list(axcodes), "connectivity": cfg.connectivity,
            "mask_voxels": int(np.count_nonzero(mb)),
            "context": dict(context) if context else None,
        },
        "orientation": {
            "axial_array_axis": axial,
            "axial_axis_code_index_increases_toward": axcodes[axial],
            "note": ("Coordinates are in the world frame defined by the supplied affine (nibabel convention: x right, "
                     "y anterior, z superior positive). The orientation assumed for model inference is unverified "
                     "against real data; no anatomical-location, laterality or other orientation-dependent claim is made."),
        },
        "thresholds": cfg.thresholds_report(),
        "disclaimer": DISCLAIMER,
    }
    limitations = [
        "Derived only from the binary mask geometry; no image intensity or uncertainty evidence is used.",
        "Indicator thresholds are provisional engineering defaults and are not clinically validated; they may flag "
        "legitimate anatomy (e.g. multifocal disease) and may miss real errors.",
        "Geometric observations are not proof of segmentation error or correctness; they are not a diagnosis, grade, "
        "stage or treatment statement.",
        "No reference distribution exists for these metrics and none has been validated on real BraTS data.",
        "Surface area, sphericity and boundary indicators depend on voxel size and on how the mask was produced; masks "
        "upsampled from a coarser grid (e.g. the 128x128 model grid) carry staircase edges that inflate surface measures.",
        f"Component membership depends on the voxel connectivity setting ({cfg.connectivity}).",
        "Principal-axis lengths describe the equivalent ellipsoid (second moments), not the exact object extent.",
        "Orientation of the input is taken from the supplied affine; whether the model's orientation assumption (LPS) "
        "is correct has not been verified on real data.",
    ]
    aniso = float(spacing.max() / spacing.min())
    if aniso > 1.5:
        limitations.append(f"Voxels are anisotropic (spacing ratio {aniso:.2f}); staircase effects differ by axis and "
                           "shape descriptors are less reliable along the coarse axis.")
    if not np.allclose(np.abs(L / spacing).max(axis=0), 1.0, atol=1e-3):
        limitations.append("The affine is oblique/non-axis-aligned; distances, areas and covariances use the full affine, "
                           "while voxel bounding boxes remain aligned to the array axes.")

    n_fg = report["input"]["mask_voxels"]
    if n_fg == 0:
        report.update(
            status="empty",
            summary={"n_components": 0, "total_voxels": 0, "total_volume_mm3": 0.0, "total_volume_cm3": 0.0,
                     "largest_component_id": None, "largest_component_fraction": None},
            components=[], components_not_listed=0, spatial=None,
            observations=[_obs("empty_mask", UNABLE, "Empty mask",
                               "The mask contains no foreground voxels, so no geometry can be assessed. This does not "
                               "indicate the absence of tumour; it only describes this prediction.", {"mask_voxels": 0})],
        )
        report["limitations"] = limitations
        report["observation_counts"] = _counts(report["observations"])
        report["timing_s"] = {"total": time.perf_counter() - t0}
        return report

    # ---- connected components ----------------------------------------------------------------
    # Cost control: totals are exact for ALL components (vectorised counts), but per-component work (moments,
    # boxes, shape) is done only for the K = max_listed_components largest ones, so a hostile/fragmented mask
    # with millions of specks cannot blow up time or memory.
    t1 = time.perf_counter()
    labels, n = ndi.label(mb, structure=ndi.generate_binary_structure(3, _CONN_STRUCT_RANK[cfg.connectivity]),
                          output=np.int32)
    t_label = time.perf_counter() - t1
    counts_all = np.bincount(labels.ravel(), minlength=n + 1)[1:]
    order = np.argsort(-counts_all, kind="stable")  # rank r -> label order[r]+1 (ties: scan order)
    K = int(min(n, cfg.max_listed_components))
    rank_of = np.empty(n, dtype=np.int64)
    rank_of[order] = np.arange(n)
    faces = np.concatenate([f.ravel() for f in (labels[0], labels[-1], labels[:, 0], labels[:, -1],
                                                labels[:, :, 0], labels[:, :, -1])])
    edge_labels = np.unique(faces); edge_labels = edge_labels[edge_labels > 0]
    edge_ranks = np.sort(rank_of[edge_labels - 1]) + 1  # component ids (1-based ranks) touching the grid edge
    del faces
    lookup = np.zeros(n + 1, dtype=np.int32)
    lookup[order[:K] + 1] = np.arange(1, K + 1, dtype=np.int32)
    rel = lookup[labels]  # labels of the K largest components renumbered by rank (1..K); 0 elsewhere
    del labels, lookup

    t2 = time.perf_counter()
    nz = np.nonzero(rel)
    lab = rel[nz]
    cnt = counts_all[order[:K]].astype(np.float64)
    mean_idx = np.stack([np.bincount(lab, weights=nz[a], minlength=K + 1)[1:] / cnt for a in range(3)], axis=1)
    d = [nz[a] - mean_idx[lab - 1, a] for a in range(3)]
    cov_idx = np.empty((K, 3, 3))
    for a in range(3):
        for b in range(a, 3):
            cov_idx[:, a, b] = cov_idx[:, b, a] = np.bincount(lab, weights=d[a] * d[b], minlength=K + 1)[1:] / cnt
    del d, lab, nz
    cov_world = L @ (cov_idx + np.eye(3) / 12.0) @ L.T
    axes_len = _axes_from_cov(cov_world)  # (K,3)
    cent_world = mean_idx @ L.T + t
    t_moments = time.perf_counter() - t2
    boxes = ndi.find_objects(rel, max_label=K)

    # whole-mask projections (exact, no per-voxel copies)
    proj = [np.count_nonzero(mb, axis=tuple(i for i in range(3) if i != a)).astype(np.int64) for a in range(3)]
    all_start = np.array([int(np.flatnonzero(p)[0]) for p in proj])
    all_stop = np.array([int(np.flatnonzero(p)[-1]) + 1 for p in proj])
    tot_idx = np.array([float((np.arange(shape[a]) * proj[a]).sum() / n_fg) for a in range(3)])

    vol_all = counts_all * voxvol
    total_vox = int(counts_all.sum())
    total_mm3 = total_vox * voxvol
    frac_largest = float(counts_all[order[0]] / total_vox)
    n_small_total = int(np.count_nonzero(vol_all < cfg.small_component_mm3)) - int(vol_all[order[0]] < cfg.small_component_mm3)
    edge_set = set(int(x) for x in edge_ranks)

    comps, small_ids, far_ids, shape_flag_ids, unassessed, dist_skipped = [], [], [], [], [], []
    trunc_ids = []
    largest_tree, largest_cent = None, cent_world[0]
    t_shape = 0.0
    n_shape = min(cfg.max_shape_components, K)
    for rank in range(K):
        li = int(order[rank])
        sl = boxes[rank]
        start = np.array([x.start for x in sl]); stop = np.array([x.stop for x in sl])
        nvox = int(counts_all[li])
        cid = rank + 1
        touches_edge = cid in edge_set
        touches_unavail = False
        if avail_slices is not None:
            lo, hi = int(start[axial]), int(stop[axial]) - 1
            touches_unavail = bool((lo > 0 and not avail_slices[lo - 1]) or (hi < shape[axial] - 1 and not avail_slices[hi + 1]))
        corners = np.array([[x, y, z] for x in (start[0], stop[0] - 1) for y in (start[1], stop[1] - 1)
                            for z in (start[2], stop[2] - 1)], dtype=float)
        cw = corners @ L.T + t
        dims = stop - start
        rec = {
            "id": cid, "voxels": nvox, "volume_mm3": _f(vol_all[li]), "volume_cm3": _f(vol_all[li] / 1000.0),
            "fraction_of_total_volume": _f(counts_all[li] / total_vox),
            "centroid_voxel": _vec(mean_idx[rank]), "centroid_world_mm": _vec(cent_world[rank]),
            "bbox_voxel": {"min": [int(v) for v in start], "max_inclusive": [int(v) - 1 for v in stop]},
            "extent_mm_voxel_aligned_box": _vec(dims * spacing),
            "bbox_world_mm": {"min": _vec(cw.min(axis=0)), "max": _vec(cw.max(axis=0))},
            "principal_axis_lengths_mm": _vec(axes_len[rank]),
            "axial_slices": {"first": int(start[axial]), "last": int(stop[axial]) - 1, "count_spanned": int(dims[axial])},
            "touches_volume_edge": touches_edge, "touches_unprocessed_slice": touches_unavail,
            "centroid_distance_to_largest_mm": _f(np.linalg.norm(cent_world[rank] - largest_cent)),
            "min_voxel_distance_to_largest_mm": None,
        }
        if touches_unavail:
            trunc_ids.append(cid)
        if rank > 0 and vol_all[li] < cfg.small_component_mm3:
            small_ids.append(cid)
        detailed = rank < n_shape
        reason = None
        if not detailed:
            reason = f"not analysed: only the {n_shape} largest components get shape analysis"
        elif nvox < cfg.min_voxels_for_shape:
            reason = f"fewer than {cfg.min_voxels_for_shape} voxels"
        elif int(dims.min()) < 3:
            reason = "thinner than 3 voxels along at least one axis; surface/shape descriptors would be resolution-limited"
        if detailed:
            ts = time.perf_counter()
            pad = np.pad(rel[sl] == cid, 1)
            bnd = _boundary(pad, start)
            too_big = len(bnd) > cfg.max_boundary_voxels
            if too_big:
                reason = (f"boundary has {len(bnd)} voxels (> max_boundary_voxels={cfg.max_boundary_voxels}); surface, "
                          "hull and distance analysis skipped as a cost guard")
                dist_skipped.append(cid)
            if reason is None:
                shp = _shape_metrics(pad, bnd, L, voxvol, nvox, cfg)
                ax = axes_len[rank]
                shp.update(elongation_ratio=_f(ax[0] / ax[1]), flatness_ratio=_f(ax[1] / ax[2]), aspect_ratio=_f(ax[0] / ax[2]))
                rec["shape"] = shp
            else:
                rec["shape"] = {"assessed": False, "reason": reason}
            if not too_big:
                bw = bnd @ L.T + t
                if rank == 0:
                    largest_tree = cKDTree(bw)
                elif largest_tree is not None:
                    dmin = float(largest_tree.query(bw, k=1)[0].min())
                    rec["min_voxel_distance_to_largest_mm"] = dmin
                    if dmin > cfg.separation_mm_above:
                        far_ids.append((cid, dmin))
            del pad, bnd
            t_shape += time.perf_counter() - ts
        else:
            rec["shape"] = {"assessed": False, "reason": reason}
        if not rec["shape"]["assessed"]:
            unassessed.append((cid, reason))
        else:
            sh = rec["shape"]
            crit = []
            if sh["elongation_ratio"] >= cfg.elongation_ratio_above:
                crit.append(("elongation_ratio", sh["elongation_ratio"], cfg.elongation_ratio_above))
            if sh["aspect_ratio"] >= cfg.aspect_ratio_above:
                crit.append(("aspect_ratio", sh["aspect_ratio"], cfg.aspect_ratio_above))
            if sh.get("sphericity") is not None and sh["sphericity"] <= cfg.sphericity_below:
                crit.append(("sphericity", sh["sphericity"], cfg.sphericity_below))
            if sh.get("solidity") is not None and sh["solidity"] <= cfg.solidity_below:
                crit.append(("solidity", sh["solidity"], cfg.solidity_below))
            if crit:
                shape_flag_ids.append((cid, crit))
        comps.append(rec)
    del rel

    # ---- spatial distribution -----------------------------------------------------------------
    per_slice = proj[axial]
    occ = np.flatnonzero(per_slice)
    first, last = int(occ[0]), int(occ[-1])
    gaps, run = [], 0
    for k in range(first, last + 1):
        if per_slice[k] == 0:
            run += 1
        elif run:
            gaps.append({"start_slice": k - run, "length_slices": run}); run = 0
    max_gap = max((g["length_slices"] for g in gaps), default=0)
    corners = np.array([[x, y, z] for x in (all_start[0], all_stop[0] - 1) for y in (all_start[1], all_stop[1] - 1)
                        for z in (all_start[2], all_stop[2] - 1)], dtype=float) @ L.T + t
    spatial = {
        "coordinate_note": "voxel = array index (i,j,k, array order); world/mm = affine world coordinates",
        "centroid_voxel": _vec(tot_idx), "centroid_world_mm": _vec(tot_idx @ L.T + t),
        "bbox_voxel": {"min": [int(v) for v in all_start], "max_inclusive": [int(v) - 1 for v in all_stop]},
        "extent_mm_voxel_aligned_box": _vec((all_stop - all_start) * spacing),
        "bbox_world_mm": {"min": _vec(corners.min(axis=0)), "max": _vec(corners.max(axis=0))},
        "max_listed_centroid_distance_to_largest_mm": _f(np.linalg.norm(cent_world - largest_cent, axis=1).max()),
        "axial_distribution": {
            "axial_array_axis": axial, "slice_voxel_counts": [int(v) for v in per_slice],
            "slice_area_mm2": [float(v * inplane_area) for v in per_slice],
            "first_slice": first, "last_slice": last, "occupied_slices": int(len(occ)),
            "span_slices": last - first + 1, "span_mm": float((last - first + 1) * spacing[axial]),
            "peak_slice": int(per_slice.argmax()), "peak_slice_fraction": _f(per_slice.max() / n_fg),
            "empty_gaps_inside_span": gaps, "max_gap_slices": int(max_gap),
        },
    }

    summary = {
        "n_components": int(n), "total_voxels": total_vox, "total_volume_mm3": _f(total_mm3),
        "total_volume_cm3": _f(total_mm3 / 1000.0), "largest_component_id": 1,
        "largest_component_voxels": int(counts_all[order[0]]),
        "largest_component_volume_mm3": _f(vol_all[order[0]]),
        "largest_component_fraction": frac_largest,
        "fragmentation_index_1_minus_largest_fraction": 1.0 - frac_largest,
        "small_isolated_component_count": n_small_total,
        "edge_touching_component_count": int(len(edge_ranks)),
        "components_listed": len(comps), "ranking": "components are numbered 1..n by descending voxel count",
    }

    # ---- observations -----------------------------------------------------------------------
    obs = []
    lf = frac_largest
    if n == 1:
        obs.append(_obs("single_component", NORMAL, "Single connected component",
                        "The mask forms one connected component.", {"n_components": 1}))
    else:
        obs.append(_obs("multiple_components", CONCERN, "Multiple connected components",
                        "The mask has more than one connected component. This can reflect multifocal disease or a "
                        "fragmented prediction; geometry alone cannot tell which.",
                        {"n_components": int(n), "largest_component_fraction": lf}))
    if n_small_total:
        obs.append(_obs("small_isolated_components", CONCERN, "Small isolated components",
                        f"{n_small_total} component(s) other than the largest are below the provisional size threshold; "
                        "such fragments are often prediction noise but this is not established here.",
                        {"count": n_small_total, "ids_first_20": small_ids[:20],
                         "volumes_mm3_first_20": [_f(vol_all[order[i - 1]]) for i in small_ids[:20]],
                         "note": "ids are listed only among the largest components; the count covers all components"},
                        {"small_component_mm3": cfg.small_component_mm3}))
    if n >= cfg.fragmentation_min_components or (n >= 2 and lf < cfg.fragmentation_largest_fraction_below):
        obs.append(_obs("fragmentation", CONCERN, "Fragmented mask",
                        "The mask is split into many pieces or the largest piece holds a modest share of the total volume.",
                        {"n_components": int(n), "largest_component_fraction": lf,
                         "fragmentation_index": 1.0 - lf},
                        {"fragmentation_min_components": cfg.fragmentation_min_components,
                         "fragmentation_largest_fraction_below": cfg.fragmentation_largest_fraction_below}))
    if shape_flag_ids:
        obs.append(_obs("extreme_shape", CONCERN, "Extreme shape descriptors",
                        "At least one component has shape descriptors beyond the provisional limits (very elongated, "
                        "flat, non-compact or non-convex). Real lesions can also be irregular; this is only a flag.",
                        {"components": [{"id": cid, "criteria": [{"metric": m, "value": v, "limit": lim} for m, v, lim in crit]}
                                        for cid, crit in shape_flag_ids[:20]]},
                        {k: getattr(cfg, k) for k in ("elongation_ratio_above", "aspect_ratio_above",
                                                        "sphericity_below", "solidity_below")}))
    dist_reasons = {}
    if far_ids:
        dist_reasons["separated_components"] = {"ids": [i for i, _ in far_ids[:20]],
                                                "min_distances_mm": [d for _, d in far_ids[:20]]}
    if max_gap >= cfg.axial_gap_slices_at_least:
        dist_reasons["axial_gaps"] = {"max_gap_slices": int(max_gap), "gaps": gaps[:20]}
    if dist_reasons:
        obs.append(_obs("unusual_spatial_distribution", CONCERN, "Spatially separated parts",
                        "Parts of the mask are far from the largest component or separated by empty axial slices.",
                        dist_reasons, {"separation_mm_above": cfg.separation_mm_above,
                                       "axial_gap_slices_at_least": cfg.axial_gap_slices_at_least}))
    if len(edge_ranks):
        obs.append(_obs("touches_volume_edge", CONCERN, "Component touches the volume boundary",
                        "A component reaches the edge of the image grid, so its true extent may be cut off.",
                        {"count": int(len(edge_ranks)), "component_ids_first_20": [int(x) for x in edge_ranks[:20]]}))
    if trunc_ids:
        obs.append(_obs("adjacent_to_unprocessed_slice", CONCERN, "Component adjacent to an unprocessed slice",
                        "A component ends next to an axial slice the model did not process, so it may be truncated by "
                        "the slice-eligibility rule rather than by anatomy.", {"component_ids_first_20": trunc_ids[:20]}))
    n_unlisted = int(n) - K
    if unassessed or n_unlisted:
        by = {}
        for cid, r in unassessed:
            by.setdefault(r, []).append(cid)
        reasons = [{"reason": r, "count": len(v), "ids_first_20": v[:20]} for r, v in by.items()]
        if n_unlisted:
            reasons.append({"reason": f"not analysed: only the {K} largest components are processed individually",
                            "count": n_unlisted, "ids_first_20": []})
        obs.append(_obs("shape_not_assessed", UNABLE, "Shape not assessed for some components",
                        "Surface and shape descriptors are not meaningful (or not computed) for these components.",
                        {"reasons": reasons},
                        {"min_voxels_for_shape": cfg.min_voxels_for_shape}))
    if not any(o["category"] == CONCERN for o in obs):
        obs.append(_obs("no_geometry_concerns_flagged", NORMAL, "No geometric concern flagged",
                        "None of the provisional geometric checks fired. This does not show the segmentation is correct.",
                        {"n_components": int(n)}))
    if comps and comps[0]["shape"].get("assessed"):
        s0 = comps[0]["shape"]
        obs.append(_obs("largest_component_shape", NORMAL, "Largest component shape summary",
                        "Descriptive shape values of the largest component (no interpretation implied).",
                        {k: s0.get(k) for k in ("sphericity", "solidity", "extent", "surface_to_volume_per_mm")}
                        | {"elongation_ratio": s0["elongation_ratio"], "aspect_ratio": s0["aspect_ratio"]}))

    if dist_skipped:
        limitations.append(f"Surface/shape/distance analysis was skipped for component(s) {dist_skipped[:10]} because their "
                           f"boundary exceeds max_boundary_voxels={cfg.max_boundary_voxels} (cost guard); distances to the "
                           "largest component are unavailable if the largest component was skipped.")
    if n_small_total > 0 or n > 1:
        limitations.append("Small components near the 128x128-grid resolution limit are particularly sensitive to resampling.")
    report.update(
        status="ok", summary=summary, components=comps, components_not_listed=max(0, int(n) - len(comps)),
        spatial=spatial, observations=obs, observation_counts=_counts(obs), limitations=limitations,
        timing_s={"total": time.perf_counter() - t0, "labeling": t_label, "moments": t_moments, "shape_and_distance": t_shape},
    )
    return report


def _counts(obs: list) -> dict:
    return {NORMAL: sum(o["category"] == NORMAL for o in obs),
            CONCERN: sum(o["category"] == CONCERN for o in obs),
            UNABLE: sum(o["category"] == UNABLE for o in obs)}
