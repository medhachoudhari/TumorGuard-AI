"""Runtime configuration, read from environment variables (no hardcoded paths)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# SHA-256 of the historical checkpoint (commit ceca4f1: models/tumorguard_model.pt).
HISTORICAL_CHECKPOINT_SHA256 = (
    "eb50ced634beb064e10d44d8586f555a0207a2b1915157819137c3b268c636fe"
)

# Fixed by the trained weights; not configurable.
MODALITIES = ("flair", "t1ce", "t2")  # channel order used in training
MODEL_INPUT_SIZE = 128  # model was trained on 128x128 axial slices
DROPOUT_RATE = 0.3


# Orientation (nibabel axis codes) of the arrays the model was trained on. ASSUMPTION: the
# training code used BraTS 2020 NIfTIs read with nib.load().get_fdata() and no reorientation;
# BraTS files use an LPS-type affine (diag(-1,-1,1)). This cannot be verified from the repo
# (no data / training metadata), so it is configurable. NOT RAS: reorienting to RAS+ would
# rotate every slice by 180 degrees relative to training.
DEFAULT_MODEL_AXCODES = "LPS"
# Reference geometry of BraTS 2020 volumes (assumed training geometry; used for warnings only).
REFERENCE_INPLANE_SHAPE = (240, 240)
REFERENCE_SPACING_MM = 1.0
DEFAULT_AFFINE_ATOL = 1e-3
DEFAULT_MIN_BRAIN_FRACTION = 0.05  # engineering heuristic, not validated
DEFAULT_MAX_VOXELS = 64_000_000  # per modality; guards against decompression bombs


def validate_axcodes(code: str) -> tuple[str, str, str]:
    code = code.strip().upper()
    pairs = [("L", "R"), ("A", "P"), ("S", "I")]
    if len(code) != 3 or any(c not in "LRAPSI" for c in code) or any(
        sum(c in pair for c in code) != 1 for pair in pairs
    ):
        raise ValueError(f"Invalid orientation {code!r}: need one letter from each of L/R, A/P, S/I.")
    return tuple(code)  # type: ignore[return-value]


def _float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}") from exc


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


@dataclass(frozen=True)
class Settings:
    checkpoint_path: Path
    expected_checkpoint_sha256: str | None
    device: str
    mc_passes_default: int
    mc_passes_max: int
    max_upload_bytes_per_file: int
    model_axcodes: tuple = ("L", "P", "S")
    min_brain_fraction: float = DEFAULT_MIN_BRAIN_FRACTION
    batch_size_default: int = 8
    batch_size_max: int = 64
    affine_atol: float = DEFAULT_AFFINE_ATOL
    max_voxels: int = DEFAULT_MAX_VOXELS

    @property
    def max_upload_bytes_total(self) -> int:
        return self.max_upload_bytes_per_file * len(MODALITIES)

    @classmethod
    def from_env(cls) -> "Settings":
        ckpt = os.environ.get("TUMORGUARD_CHECKPOINT")
        sha = os.environ.get("TUMORGUARD_CHECKPOINT_SHA256", HISTORICAL_CHECKPOINT_SHA256)
        return cls(
            checkpoint_path=Path(ckpt) if ckpt else REPO_ROOT / "models" / "tumorguard_model.pt",
            # Set TUMORGUARD_CHECKPOINT_SHA256="" to disable hash enforcement (e.g. a new model).
            expected_checkpoint_sha256=sha.lower() or None,
            device=os.environ.get("TUMORGUARD_DEVICE", "cpu"),
            mc_passes_default=_int_env("TUMORGUARD_MC_PASSES", 10),
            mc_passes_max=_int_env("TUMORGUARD_MC_PASSES_MAX", 50),
            max_upload_bytes_per_file=_int_env("TUMORGUARD_MAX_UPLOAD_MB", 100) * 1024 * 1024,
            model_axcodes=validate_axcodes(os.environ.get("TUMORGUARD_MODEL_ORIENTATION", DEFAULT_MODEL_AXCODES)),
            min_brain_fraction=_float_env("TUMORGUARD_MIN_BRAIN_FRACTION", DEFAULT_MIN_BRAIN_FRACTION),
            batch_size_default=_int_env("TUMORGUARD_BATCH_SIZE", 8),
            affine_atol=_float_env("TUMORGUARD_AFFINE_ATOL", DEFAULT_AFFINE_ATOL),
            max_voxels=_int_env("TUMORGUARD_MAX_VOXELS", DEFAULT_MAX_VOXELS),
        )
