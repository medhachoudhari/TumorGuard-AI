"""Spatial validation, orientation handling and model-space <-> native-space mapping.

Conventions
-----------
* "native" = the voxel grid of the uploaded NIfTI files (shape, affine untouched).
* "model orientation" = the axis orientation the 2D model was trained on (config
  DEFAULT_MODEL_AXCODES). Native arrays are only permuted/flipped into it (no resampling), so
  axial slices are arrays[:, :, k] exactly as in the historical training pipeline.
* Within an axial slice the model works on a 128x128 grid obtained with
  skimage.transform.resize (pixel-centre aligned). Predictions are mapped back with the exact
  inverse coordinate convention: native pixel u <-> model coordinate (u + 0.5) * 128 / n - 0.5.

Modalities whose shape, orientation or affine differ are REJECTED: they are never resampled
or resized independently of one another.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import nibabel as nib
import numpy as np
from nibabel import orientations as nio

from .config import (
    DEFAULT_AFFINE_ATOL, DEFAULT_MODEL_AXCODES, MODALITIES, MODEL_INPUT_SIZE,
    REFERENCE_INPLANE_SHAPE, REFERENCE_SPACING_MM,
)
from .errors import InputValidationError, ValidationIssue

OBLIQUE_WARN_DEGREES = 1.0


@dataclass(frozen=True)
class OrientationPlan:
    source_axcodes: tuple
    model_axcodes: tuple
    to_model: np.ndarray  # nibabel orientation transform: native array -> model-oriented array
    to_native: np.ndarray  # inverse transform
    native_shape: tuple
    model_shape: tuple
    model_affine: np.ndarray  # affine of the reoriented (model-oriented) grid
    native_axial_axis: int  # which native array axis is the superior-inferior (slice) axis
    axial_flipped: bool  # True if native slice index increases toward inferior


def plan_orientation(affine: np.ndarray, shape: Sequence[int], model_axcodes: Sequence[str] = tuple(DEFAULT_MODEL_AXCODES)) -> OrientationPlan:
    src = nio.io_orientation(affine)
    dst = nio.axcodes2ornt(tuple(model_axcodes))
    to_model = nio.ornt_transform(src, dst)
    to_native = nio.ornt_transform(dst, src)
    native_axial_axis = int(np.flatnonzero(to_model[:, 0] == 2)[0])
    model_shape = tuple(int(shape[int(to_native[i, 0])]) for i in range(3))
    return OrientationPlan(
        source_axcodes=tuple(nib.aff2axcodes(affine)),
        model_axcodes=tuple(model_axcodes),
        to_model=to_model,
        to_native=to_native,
        native_shape=tuple(int(s) for s in shape),
        model_shape=model_shape,
        model_affine=np.asarray(affine, dtype=float) @ nio.inv_ornt_aff(to_model, tuple(shape)),
        native_axial_axis=native_axial_axis,
        axial_flipped=bool(to_model[native_axial_axis, 1] < 0),
    )


def to_model_space(arr: np.ndarray, plan: OrientationPlan) -> np.ndarray:
    """Permute/flip a native 3D array into the model orientation (a view when possible)."""
    return nio.apply_orientation(arr, plan.to_model)


def to_native_space(arr: np.ndarray, plan: OrientationPlan) -> np.ndarray:
    """Inverse of to_model_space; result has exactly the native shape."""
    out = nio.apply_orientation(arr, plan.to_native)
    if tuple(out.shape) != plan.native_shape:
        raise RuntimeError(f"Internal error: restored shape {out.shape} != native {plan.native_shape}")
    return np.ascontiguousarray(out)


# --------------------------------------------------------------------------- validation
def _axis_spacing(affine: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.asarray(affine, dtype=float)[:3, :3], axis=0)


def validate_study(
    vols: Mapping[str, Any],
    *,
    model_axcodes: Sequence[str] = tuple(DEFAULT_MODEL_AXCODES),
    affine_atol: float = DEFAULT_AFFINE_ATOL,
) -> tuple[OrientationPlan, list[ValidationIssue]]:
    """Cross-modality spatial validation. `vols` values need .shape and .affine.

    Raises InputValidationError (all errors) or returns (plan, warnings/infos).
    """
    missing = [m for m in MODALITIES if m not in vols]
    if missing:
        raise InputValidationError([
            ValidationIssue("missing_modality", f"Missing required modality '{m}'.", m) for m in missing
        ])
    ref = vols["flair"]
    errors: list[ValidationIssue] = []

    shapes = {m: tuple(vols[m].shape) for m in MODALITIES}
    if len(set(shapes.values())) > 1:
        errors.append(ValidationIssue(
            "shape_mismatch", f"All modalities must have identical shape; got {shapes}. "
            "Volumes are never resized independently.", None, "error", {"shapes": {k: list(v) for k, v in shapes.items()}}))
    else:
        codes = {m: tuple(nib.aff2axcodes(vols[m].affine)) for m in MODALITIES}
        if len(set(codes.values())) > 1:
            errors.append(ValidationIssue(
                "orientation_mismatch", f"Modalities have different orientations: {codes}. "
                "Co-register / reorient them to a common space before upload.", None, "error",
                {"axcodes": {k: list(v) for k, v in codes.items()}}))
        else:
            for m in MODALITIES:
                if m == "flair":
                    continue
                diff = float(np.max(np.abs(np.asarray(vols[m].affine) - np.asarray(ref.affine))))
                if diff > affine_atol:
                    errors.append(ValidationIssue(
                        "affine_mismatch",
                        f"'{m}' affine differs from 'flair' (max abs difference {diff:.4g} > {affine_atol}). "
                        "Same array shape does not imply the same anatomical coordinates; modalities are not resampled.",
                        m, "error", {"max_abs_difference": diff, "tolerance": affine_atol}))
    if errors:
        raise InputValidationError(errors)

    plan = plan_orientation(ref.affine, ref.shape, model_axcodes)
    findings: list[ValidationIssue] = []

    if plan.source_axcodes != plan.model_axcodes:
        findings.append(ValidationIssue(
            "reoriented_to_model_space",
            f"Input orientation {''.join(plan.source_axcodes)} was permuted/flipped to the model orientation "
            f"{''.join(plan.model_axcodes)} (no resampling). Outputs are restored to the input grid.",
            None, "info", {"source": list(plan.source_axcodes), "model": list(plan.model_axcodes)}))

    cols = np.asarray(ref.affine, dtype=float)[:3, :3]
    cols = cols / np.linalg.norm(cols, axis=0)
    max_angle = float(np.degrees(np.arccos(np.clip(np.abs(cols).max(axis=0), 0, 1))).max())
    if max_angle > OBLIQUE_WARN_DEGREES:
        findings.append(ValidationIssue(
            "oblique_affine",
            f"Affine is oblique ({max_angle:.1f} deg from the nearest axes). Axial slices are taken along the closest "
            "array axes, which only approximates true axial planes.", None, "warning", {"max_angle_deg": max_angle}))

    sp = _axis_spacing(plan.model_affine)
    inplane = tuple(plan.model_shape[:2])
    if inplane[0] != inplane[1]:
        findings.append(ValidationIssue(
            "non_square_inplane",
            f"In-plane size {inplane} is not square; resizing to {MODEL_INPUT_SIZE}x{MODEL_INPUT_SIZE} changes the aspect ratio "
            "(as in the historical pipeline).", None, "warning", {"inplane_shape": list(inplane)}))
    if inplane != REFERENCE_INPLANE_SHAPE or not np.allclose(sp[:2], REFERENCE_SPACING_MM, atol=0.05):
        findings.append(ValidationIssue(
            "non_reference_geometry",
            f"In-plane shape {inplane} / spacing {tuple(round(float(x), 3) for x in sp[:2])} mm differs from the assumed "
            f"BraTS-style training geometry {REFERENCE_INPLANE_SHAPE} / {REFERENCE_SPACING_MM} mm. Anatomy is scaled "
            "differently when resized to the model grid; behaviour on such inputs has not been assessed.",
            None, "warning", {"inplane_shape": list(inplane), "inplane_spacing_mm": [float(x) for x in sp[:2]]}))
    return plan, findings


# ---------------------------------------------------------------- model <-> native grid
def interp_matrix(n_native: int, n_model: int = MODEL_INPUT_SIZE, order: int = 1) -> np.ndarray:
    """(n_native, n_model) matrix mapping a model-grid line onto the native grid.

    Pixel-centre aligned, i.e. the inverse of skimage.transform.resize's coordinate convention:
    native pixel u samples model coordinate (u + 0.5) * n_model / n_native - 0.5.
    order=0 -> nearest neighbour (exactly one 1 per row); order=1 -> linear with edge clamping.
    """
    u = np.arange(n_native)
    W = np.zeros((n_native, n_model), dtype=np.float32)
    if order == 0:
        idx = np.clip(np.floor((u + 0.5) * n_model / n_native).astype(int), 0, n_model - 1)
        W[u, idx] = 1.0
    elif order == 1:
        c = np.clip((u + 0.5) * n_model / n_native - 0.5, 0, n_model - 1)
        i0 = np.floor(c).astype(int)
        i1 = np.minimum(i0 + 1, n_model - 1)
        w = (c - i0).astype(np.float32)
        W[u, i0] += 1.0 - w
        W[u, i1] += w
    else:
        raise ValueError("order must be 0 (nearest) or 1 (linear)")
    return W


def restore_planes(planes: np.ndarray, native_inplane: Sequence[int], order: int) -> np.ndarray:
    """(S, 128, 128) model-grid planes -> (S, nx, ny) native in-plane grid."""
    nx, ny = int(native_inplane[0]), int(native_inplane[1])
    wx = interp_matrix(nx, planes.shape[1], order)
    wy = interp_matrix(ny, planes.shape[2], order)
    return np.matmul(np.matmul(wx[None], planes.astype(np.float32, copy=False)), wy.T[None])
