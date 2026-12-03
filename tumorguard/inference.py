"""NIfTI validation, historical 2D preprocessing, and single-slice prediction.

Preprocessing is identical to the historical pipeline, applied to the axial slice
arrays[:, :, k] of a volume in the MODEL orientation (see spatial.py):
  axial slice -> skimage resize to 128x128 (mode=constant, anti_aliasing=True)
  -> per-slice z-score over voxels > 0, background set to 0.
The 128x128 resize is part of that historical preprocessing and is reported in
the output metadata; it never hides incompatible inputs (modalities must share
shape, orientation and affine).

Volume inference lives in volume.py; predict_slice() here backs the legacy
single-slice endpoint.
"""
from __future__ import annotations

import gzip
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import nibabel as nib
import numpy as np
import torch
from nibabel import orientations as nio
from skimage.transform import resize

from .config import (
    DEFAULT_AFFINE_ATOL, DEFAULT_MAX_VOXELS, DEFAULT_MODEL_AXCODES, MODALITIES, MODEL_INPUT_SIZE,
)
from .errors import InputValidationError, ValidationIssue, issue as _issue
from .mc_dropout import MCDropoutResult, deterministic_predict, run_mc_dropout
from .spatial import to_model_space, validate_study

__all__ = [
    "InputValidationError", "ValidationIssue", "LoadedVolume", "load_volume", "validate_image",
    "check_header", "load_mask", "preprocess_slice", "validate_model_input", "predict_slice", "PredictionResult",
]

MIN_INPLANE = 32  # reject volumes too small to be a plausible axial MRI


def check_nifti_signature(path: Path, field: str) -> None:
    """Cheap magic-number check so garbage files get a clear error before nibabel."""
    try:
        with open(path, "rb") as f:
            head = f.read(2)
            f.seek(0)
            if head == b"\x1f\x8b":
                try:
                    with gzip.open(f) as g:
                        hdr = g.read(4)
                except (OSError, EOFError) as exc:
                    raise _issue("corrupt_gzip", f"'{field}' is not a readable gzip file: {exc}", field)
            else:
                hdr = f.read(4)
    except OSError as exc:
        raise _issue("unreadable_file", f"Cannot read '{field}': {exc}", field)
    if len(hdr) < 4 or (int.from_bytes(hdr, "little") != 348 and int.from_bytes(hdr, "big") != 348):
        raise _issue("not_nifti1", f"'{field}' does not look like a NIfTI-1 file (header size field != 348).", field)


@dataclass
class LoadedVolume:
    name: str
    data: np.ndarray = field(repr=False)  # float32, 3D, finite, native orientation
    shape: tuple
    zooms: tuple
    affine: np.ndarray
    xyzt_units: tuple = ("mm", "unknown")


def check_header(img, name: str, max_voxels: int = DEFAULT_MAX_VOXELS) -> tuple:
    """Header-only checks shared by images and masks. Returns (shape, affine, zooms)."""
    shape = tuple(int(s) for s in img.shape)
    if len(shape) != 3:
        raise _issue("bad_dimensions", f"'{name}' must be a 3D volume, got shape {shape}.", name)
    if min(shape) < 1:
        raise _issue("bad_dimensions", f"'{name}' has an empty axis: shape {shape}.", name)
    n_vox = int(np.prod(shape, dtype=np.int64))
    if n_vox > max_voxels:
        raise _issue("volume_too_large", f"'{name}' has {n_vox} voxels (limit {max_voxels}).", name)
    affine = np.asarray(img.affine, dtype=float)
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    if not np.all(np.isfinite(affine)):
        raise _issue("invalid_affine", f"'{name}' has a non-finite affine.", name)
    aff_sp = np.linalg.norm(affine[:3, :3], axis=0)
    if (not np.all(np.isfinite(zooms)) or any(z <= 0 for z in zooms) or np.any(aff_sp <= 0)):
        raise _issue("bad_voxel_spacing",
                     f"'{name}' has non-positive or non-finite voxel sizes (header {zooms}, affine "
                     f"{tuple(float(a) for a in aff_sp)}).", name)
    if np.linalg.matrix_rank(affine[:3, :3]) < 3:
        raise _issue("invalid_affine", f"'{name}' affine is singular (not a valid voxel-to-space mapping).", name)
    # In-plane = the two array axes that are not the superior-inferior axis (volumes may be stored
    # with the slice axis first), so the size rule must not assume axes 0/1.
    axial = int(np.flatnonzero(nio.io_orientation(affine)[:, 0] == 2)[0])
    inplane = [shape[i] for i in range(3) if i != axial]
    if min(inplane) < MIN_INPLANE:
        raise _issue("bad_dimensions", f"'{name}' shape {shape} is too small (in-plane >= {MIN_INPLANE}).", name)
    return shape, affine, zooms


def validate_image(img, name: str, max_voxels: int = DEFAULT_MAX_VOXELS, allow_degenerate: bool = False) -> LoadedVolume:
    """Per-file validation of an in-memory nibabel image. Header checks run before data is read.
    allow_degenerate=True lets all-zero/constant volumes through (the signal endpoint reports them instead of rejecting)."""
    shape, affine, zooms = check_header(img, name, max_voxels)
    try:
        data = np.asarray(img.dataobj, dtype=np.float32)
    except Exception as exc:  # corrupt/truncated gzip stream, bad scaling, ...
        raise _issue("unreadable_nifti", f"Could not read voxel data of '{name}': {exc}", name)
    bad = ~np.isfinite(data)
    if bad.any():
        n_nan, n_inf = int(np.isnan(data).sum()), int(np.isinf(data).sum())
        raise _issue("non_finite_values", f"'{name}' contains {n_nan} NaN and {n_inf} Inf voxels.", name,
                     {"nan": n_nan, "inf": n_inf})
    lo, hi = float(data.min()), float(data.max())
    if lo == hi and not allow_degenerate:
        code = "empty_volume" if lo == 0 else "constant_volume"
        raise _issue(code, f"'{name}' is {'entirely zero' if lo == 0 else f'constant ({lo})'}.", name)
    return LoadedVolume(name=name, data=data, shape=shape, zooms=zooms, affine=affine,
                        xyzt_units=tuple(img.header.get_xyzt_units()))


def load_volume(path: Path, name: str, max_voxels: int = DEFAULT_MAX_VOXELS, allow_degenerate: bool = False) -> LoadedVolume:
    check_nifti_signature(path, name)
    try:
        img = nib.load(str(path))
    except Exception as exc:  # nibabel raises many types for corrupt files
        raise _issue("unreadable_nifti", f"Could not read NIfTI '{name}': {exc}", name)
    return validate_image(img, name, max_voxels, allow_degenerate)


def load_mask(path: Path, name: str = "mask", max_voxels: int = DEFAULT_MAX_VOXELS) -> tuple:
    """Load a segmentation mask NIfTI for geometry analysis. Returns (array, affine, zooms) in the file's native
    orientation: nothing is reoriented, resampled or thresholded. Binary-ness is checked by the geometry module."""
    check_nifti_signature(path, name)
    try:
        img = nib.load(str(path))
    except Exception as exc:
        raise _issue("unreadable_nifti", f"Could not read NIfTI '{name}': {exc}", name)
    shape, affine, zooms = check_header(img, name, max_voxels)
    try:
        data = np.asanyarray(img.dataobj)
    except Exception as exc:
        raise _issue("unreadable_nifti", f"Could not read voxel data of '{name}': {exc}", name)
    if data.dtype.kind not in "biuf":
        raise _issue("bad_mask_type", f"'{name}' has unsupported dtype {data.dtype}.", name)
    return data, affine, zooms


def load_study(paths: Mapping[str, Path], max_voxels: int = DEFAULT_MAX_VOXELS) -> dict[str, LoadedVolume]:
    """Load all modalities, reporting errors for every bad file at once."""
    vols, errors = {}, []
    for name in MODALITIES:
        if name not in paths:
            errors.append(ValidationIssue("missing_modality", f"Missing required modality '{name}'.", name))
            continue
        try:
            vols[name] = load_volume(Path(paths[name]), name, max_voxels)
        except InputValidationError as exc:
            errors.extend(exc.issues)
    if errors:
        raise InputValidationError(errors)
    return vols


def normalize_slice(sl: np.ndarray) -> np.ndarray:
    mask = sl > 0
    if mask.sum() == 0:
        return sl
    mean, std = sl[mask].mean(), sl[mask].std()
    if std > 0:
        sl = (sl - mean) / std
    sl[~mask] = 0.0
    return sl


def preprocess_slice(arrays: Mapping[str, np.ndarray], slice_index: int) -> torch.Tensor:
    """arrays: model-oriented 3D arrays per modality. Returns float32 (1, 3, 128, 128)
    in channel order FLAIR, T1ce, T2."""
    chans = []
    for name in MODALITIES:
        sl = np.asarray(arrays[name][:, :, slice_index], dtype=np.float32)
        sl = resize(sl, (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), mode="constant", anti_aliasing=True)
        chans.append(normalize_slice(sl.astype(np.float32)))
    return torch.from_numpy(np.stack(chans, axis=0)).unsqueeze(0).float()


def validate_model_input(x: torch.Tensor) -> None:
    if x.ndim != 4 or tuple(x.shape[1:]) != (len(MODALITIES), MODEL_INPUT_SIZE, MODEL_INPUT_SIZE) or x.shape[0] < 1:
        raise ValueError(
            f"Model input must have shape (B>=1, {len(MODALITIES)}, {MODEL_INPUT_SIZE}, {MODEL_INPUT_SIZE}), got {tuple(x.shape)}.")
    if not torch.isfinite(x).all():
        raise ValueError("Model input contains non-finite values.")


def select_inference_slice(flair_model_space: np.ndarray) -> int:
    """Historical live-inference rule: axial slice with most non-zero FLAIR voxels."""
    return int(np.argmax((flair_model_space > 0).sum(axis=(0, 1))))


@dataclass
class PredictionResult:
    slice_index: int  # axial index in the MODEL orientation (see BACKEND.md)
    slice_selection: str
    original_shape: tuple
    n_axial_slices: int
    voxel_sizes: dict
    probability: np.ndarray  # (128,128) model-grid, deterministic eval-mode probability
    mask: np.ndarray  # (128,128) uint8, probability >= 0.5
    mc: MCDropoutResult
    mc_mask: np.ndarray
    input_tensor: torch.Tensor = field(repr=False, default=None)


def predict_slice(
    model: torch.nn.Module,
    vols: Mapping[str, LoadedVolume],
    num_passes: int,
    slice_index: int | None = None,
    seed: int | None = None,
    device: str = "cpu",
    model_axcodes=tuple(DEFAULT_MODEL_AXCODES),
    affine_atol: float = DEFAULT_AFFINE_ATOL,
) -> PredictionResult:
    plan, _ = validate_study(vols, model_axcodes=model_axcodes, affine_atol=affine_atol)
    arrays = {n: to_model_space(vols[n].data, plan) for n in MODALITIES}
    n_axial = arrays["flair"].shape[2]
    if slice_index is None:
        k, how = select_inference_slice(arrays["flair"]), "auto_max_flair_brain_area"
    else:
        if not 0 <= slice_index < n_axial:
            raise _issue("bad_slice_index", f"slice_index {slice_index} out of range [0, {n_axial - 1}].")
        k, how = int(slice_index), "user_specified"
    x = preprocess_slice(arrays, k)
    validate_model_input(x)
    x = x.to(device)
    prob = deterministic_predict(model, x)
    mc = run_mc_dropout(model, x, num_passes=num_passes, seed=seed)
    return PredictionResult(
        slice_index=k, slice_selection=how, original_shape=vols["flair"].shape, n_axial_slices=n_axial,
        voxel_sizes={n: v.zooms for n, v in vols.items()},
        probability=prob[0, 0].cpu().numpy(),
        mask=(prob[0, 0] >= 0.5).to(torch.uint8).cpu().numpy(),
        mc=mc, mc_mask=(mc.mean_prob[0, 0] >= 0.5).to(torch.uint8).cpu().numpy(), input_tensor=x,
    )
