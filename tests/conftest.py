import gzip
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tumorguard.config import Settings  # noqa: E402

SETTINGS = Settings.from_env()
CKPT = SETTINGS.checkpoint_path
needs_ckpt = pytest.mark.skipif(
    not CKPT.is_file(),
    reason=f"BLOCKER: checkpoint not found at {CKPT}; restore it (see BACKEND.md). Test NOT run.",
)


def make_volume(shape=(64, 64, 8), seed=0, zeros=False, voxel=(1.0, 1.0, 1.0)):
    """Synthetic volume. Says nothing about clinical performance."""
    rng = np.random.default_rng(seed)
    data = np.zeros(shape, dtype=np.float32)
    if not zeros:
        yy, xx = np.mgrid[: shape[0], : shape[1]]
        brain = ((xx - shape[0] / 2) ** 2 + (yy - shape[1] / 2) ** 2) < (shape[0] * 0.4) ** 2
        for k in range(shape[2]):
            data[:, :, k] = brain * (100 + 20 * rng.standard_normal(brain.shape))
        data[data < 0] = 0
    aff = np.diag([*voxel, 1.0])
    return nib.Nifti1Image(data, aff)


def write_nii(img, path: Path):
    nib.save(img, str(path))
    return path


@pytest.fixture
def nii_files(tmp_path):
    paths = {}
    for i, n in enumerate(("flair", "t1ce", "t2")):
        paths[n] = write_nii(make_volume(seed=i), tmp_path / f"{n}.nii.gz")
    return paths


def post_files(client, url, paths, params=None):
    """POST NIfTI paths ({field: Path}) as multipart form fields."""
    handles = {k: open(p, "rb") for k, p in paths.items()}
    try:
        return client.post(url, files={k: (paths[k].name, h) for k, h in handles.items()}, params=params)
    finally:
        for h in handles.values():
            h.close()
