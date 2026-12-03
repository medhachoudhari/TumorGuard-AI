"""Synthetic phantoms + a stub network for GEOMETRY tests only.

Nothing here says anything about segmentation accuracy: the stub 'model' is a fixed analytic
function of the FLAIR channel so that the expected output location is known exactly.
"""
import numpy as np
import nibabel as nib
import torch
import torch.nn as nn
from nibabel import orientations as nio

from tumorguard.inference import validate_image

LPS_ZOOMS = (1.0, 1.0, 2.5)
# Voxel ranges in the LPS phantom grid. Deliberately off-centre on ALL three axes (centres 31.5 / 29.5 / 4.5 vs
# grid centres 35.5 / 31.5 / 5.5) so that a flip of any single axis moves the lesion and is detected.
LESION = ((26, 38), (24, 36), (3, 7))


def lps_affine(shape, zooms=LPS_ZOOMS):
    a = np.diag([-zooms[0], -zooms[1], zooms[2], 1.0])
    a[:3, 3] = [5.0, zooms[1] * (shape[1] - 1) + 3.0, -12.0]
    return a


def reorient_image(img, code):
    t = nio.ornt_transform(nio.io_orientation(img.affine), nio.axcodes2ornt(tuple(code)))
    return img.as_reoriented(t)


def make_phantom(shape=(72, 64, 12), lesion=LESION, empty_slices=(), code="LPS"):
    """Returns ({modality: Nifti1Image}, truth_image) in orientation `code`."""
    nx, ny, nz = shape
    xx, yy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    brain = (((xx - (nx - 1) / 2) / (nx * 0.42)) ** 2 + ((yy - (ny - 1) / 2) / (ny * 0.42)) ** 2) < 1
    ramp = 0.02 * xx
    arrs = {m: np.repeat((brain * (base + ramp))[:, :, None], nz, axis=2).astype(np.float32)
            for m, base in (("flair", 100.0), ("t1ce", 80.0), ("t2", 90.0))}
    truth = np.zeros(shape, np.uint8)
    (x0, x1), (y0, y1), (z0, z1) = lesion
    truth[x0:x1, y0:y1, z0:z1] = 1
    for m, v in (("flair", 200.0), ("t1ce", 150.0), ("t2", 160.0)):
        arrs[m][truth > 0] = v
    for k in empty_slices:
        for m in arrs:
            arrs[m][:, :, k] = 0
    aff = lps_affine(shape)
    imgs = {m: reorient_image(nib.Nifti1Image(a, aff), code) for m, a in arrs.items()}
    return imgs, reorient_image(nib.Nifti1Image(truth, aff), code)


def to_volumes(imgs):
    return {m: validate_image(img, m) for m, img in imgs.items()}


def write_images(imgs, directory, suffix=".nii.gz"):
    paths = {}
    for m, img in imgs.items():
        paths[m] = directory / f"{m}{suffix}"
        nib.save(img, str(paths[m]))
    return paths


class StubModel(nn.Module):
    """logit = gain * (dropout(FLAIR z-score) - thr). Deterministic in eval mode; stochastic with
    dropout enabled; zero input -> constant output, so uncertainty is exactly 0 off-brain."""

    def __init__(self, p=0.3, thr=1.5, gain=6.0):
        super().__init__()
        self.drop, self.thr, self.gain = nn.Dropout(p), thr, gain

    def forward(self, x):
        return self.gain * (self.drop(x[:, 0:1]) - self.thr)


def world_centroid(arr, affine):
    idx = np.argwhere(np.asarray(arr) > 0)
    return (affine @ np.r_[idx.mean(axis=0), 1.0])[:3]


class FakeImg:
    """Duck-typed stand-in for a nibabel image, to test header-level validation."""

    def __init__(self, data, affine=None, zooms=(1.0, 1.0, 1.0)):
        self.dataobj = data
        self.shape = data.shape
        self.affine = np.eye(4) if affine is None else affine

        class H:
            def get_zooms(s):
                return zooms

            def get_xyzt_units(s):
                return ("mm", "unknown")
        self.header = H()
