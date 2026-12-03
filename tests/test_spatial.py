"""Analytical tests of orientation handling, resampling maths and spatial validation."""
import numpy as np
import nibabel as nib
import pytest
from nibabel import orientations as nio
from skimage.transform import resize

from phantom import FakeImg, make_phantom, reorient_image, to_volumes
from tumorguard.errors import InputValidationError
from tumorguard.inference import validate_image
from tumorguard.spatial import (
    interp_matrix, plan_orientation, restore_planes, to_model_space, to_native_space, validate_study,
)

CODES = ["LPS", "RAS", "LAS", "RPI", "PLS", "SLA", "IRP"]


def codes(exc):
    return [i.code for i in exc.value.issues]


# ------------------------------------------------------------------ orientation maths
@pytest.mark.parametrize("code", CODES)
def test_orientation_roundtrip_and_world_preserved(code):
    rng = np.random.default_rng(1)
    aff = np.diag([2.0, 1.5, 3.0, 1.0]); aff[:3, 3] = [4, -7, 11]
    img = reorient_image(nib.Nifti1Image(rng.random((5, 6, 7)).astype(np.float32), aff), code)
    arr = np.asarray(img.dataobj)
    plan = plan_orientation(img.affine, arr.shape, "LPS")
    model = to_model_space(arr, plan)
    assert model.shape == plan.model_shape
    assert np.array_equal(to_native_space(model, plan), arr)
    # a marker voxel keeps its world position through the reorientation
    p = np.array([1, 3, 2]) % np.array(arr.shape)
    marked = np.zeros(arr.shape, np.float32); marked[tuple(p)] = 1
    q = np.argwhere(to_model_space(marked, plan) == 1)[0]
    assert np.allclose((img.affine @ np.r_[p, 1])[:3], (plan.model_affine @ np.r_[q, 1])[:3])
    assert nib.aff2axcodes(plan.model_affine) == ("L", "P", "S")


def test_axial_axis_and_flip_reported():
    for code, axis, flipped in [("LPS", 2, False), ("LPI", 2, True), ("SLA", 0, False), ("ILA", 0, True)]:
        aff = reorient_image(nib.Nifti1Image(np.zeros((4, 5, 6), np.float32), np.diag([1, 1, 1, 1.])), code).affine
        shape = reorient_image(nib.Nifti1Image(np.zeros((4, 5, 6), np.float32), np.eye(4)), code).shape
        plan = plan_orientation(aff, shape, "LPS")
        assert (plan.native_axial_axis, plan.axial_flipped) == (axis, flipped), code


# ------------------------------------------------------ model <-> native grid mapping
def test_nearest_neighbour_matrix_is_exact():
    W = interp_matrix(256, 128, 0)
    assert np.array_equal(W.sum(axis=1), np.ones(256)) and np.array_equal(W.argmax(axis=1), np.arange(256) // 2)
    W = interp_matrix(100, 128, 0)  # downsampling direction also picks the covering model pixel
    assert np.array_equal(W.argmax(axis=1), np.floor((np.arange(100) + 0.5) * 1.28).astype(int))


def test_linear_matrix_reproduces_ramp_exactly():
    n = 240
    ramp = np.tile(np.arange(128, dtype=np.float32)[:, None], (1, 128))  # value = row index
    out = restore_planes(ramp[None], (n, n), 1)[0]
    expected = np.clip((np.arange(n) + 0.5) * 128 / n - 0.5, 0, 127)
    assert np.allclose(out[:, 0], expected, atol=1e-4)
    assert np.allclose(W := interp_matrix(n).sum(axis=1), 1.0, atol=1e-6) and W.shape == (n,)


def test_restoration_is_inverse_of_historical_resize_convention():
    """Linear ramp on a non-square native grid -> skimage resize to 128 -> restore == original."""
    nx, ny = 240, 200
    native = np.add.outer(np.arange(nx, dtype=np.float32), 2.0 * np.arange(ny, dtype=np.float32))
    small = resize(native, (128, 128), order=1, mode="edge", anti_aliasing=False).astype(np.float32)
    back = restore_planes(small[None], (nx, ny), 1)[0]
    inner = (slice(3, nx - 3), slice(3, ny - 3))
    assert np.max(np.abs(back[inner] - native[inner])) < 1e-2  # float32 round-off only


def test_mask_nearest_neighbour_keeps_binary_and_location():
    m = np.zeros((1, 128, 128), np.float32); m[0, 40:60, 20:30] = 1
    up = restore_planes(m, (240, 200), 0)[0]
    assert set(np.unique(up)) == {0.0, 1.0}
    xs, ys = np.nonzero(up)
    assert xs.min() == int(np.ceil(40 * 240 / 128 - 0.5)) or abs(xs.min() - 40 * 240 / 128) < 1.5
    assert abs(xs.max() + 1 - 60 * 240 / 128) < 1.5 and abs(ys.min() - 20 * 200 / 128) < 1.5


# ------------------------------------------------------------- study-level validation
def test_valid_study_passes_and_warns_about_geometry():
    imgs, _ = make_phantom()
    plan, findings = validate_study(to_volumes(imgs))
    assert plan.model_shape == (72, 64, 12)
    assert "non_reference_geometry" in [f.code for f in findings] and all(f.severity != "error" for f in findings)


def test_missing_modality():
    imgs, _ = make_phantom()
    vols = to_volumes(imgs); del vols["t2"]
    with pytest.raises(InputValidationError) as e:
        validate_study(vols)
    assert codes(e) == ["missing_modality"] and e.value.issues[0].field == "t2"


def test_mismatched_dimensions():
    a, _ = make_phantom(); b, _ = make_phantom(shape=(80, 64, 12), lesion=((26, 38), (24, 36), (3, 7)))
    vols = to_volumes(a); vols["t2"] = validate_image(b["t2"], "t2")
    with pytest.raises(InputValidationError) as e:
        validate_study(vols)
    assert codes(e) == ["shape_mismatch"]


def test_mismatched_affine_same_shape_is_rejected_not_resampled():
    imgs, _ = make_phantom()
    aff = imgs["t2"].affine.copy(); aff[0, 3] += 5.0
    vols = to_volumes(imgs); vols["t2"] = validate_image(nib.Nifti1Image(np.asarray(imgs["t2"].dataobj), aff), "t2")
    with pytest.raises(InputValidationError) as e:
        validate_study(vols)
    assert codes(e) == ["affine_mismatch"] and e.value.issues[0].field == "t2"
    # sub-tolerance differences are accepted
    aff[0, 3] -= 5.0 - 1e-5
    vols["t2"] = validate_image(nib.Nifti1Image(np.asarray(imgs["t2"].dataobj), aff), "t2")
    validate_study(vols)


def test_incompatible_orientation_with_identical_shape():
    imgs, _ = make_phantom()
    flipped = reorient_image(imgs["t2"], "RPS")  # x flipped: same shape, different orientation
    assert flipped.shape == imgs["t2"].shape
    vols = to_volumes(imgs); vols["t2"] = validate_image(flipped, "t2")
    with pytest.raises(InputValidationError) as e:
        validate_study(vols)
    assert codes(e) == ["orientation_mismatch"]


def test_oblique_affine_warns():
    imgs, _ = make_phantom()
    th = np.radians(10); R = np.eye(4); R[:2, :2] = [[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]
    vols = {m: validate_image(nib.Nifti1Image(np.asarray(i.dataobj), R @ i.affine), m) for m, i in imgs.items()}
    _, findings = validate_study(vols)
    assert "oblique_affine" in [f.code for f in findings]


# ----------------------------------------------------------------- per-file validation
def test_invalid_voxel_spacing():
    d = np.random.default_rng(0).random((40, 40, 5)).astype(np.float32) + 1
    for zooms in [(0.0, 1.0, 1.0), (float("nan"), 1.0, 1.0), (1.0, -1.0, 1.0)]:
        with pytest.raises(InputValidationError) as e:
            validate_image(FakeImg(d, zooms=zooms), "flair")
        assert codes(e) == ["bad_voxel_spacing"], zooms
    with pytest.raises(InputValidationError) as e:  # affine with a zero-length axis
        validate_image(FakeImg(d, affine=np.diag([1.0, 0.0, 1.0, 1.0])), "flair")
    assert codes(e) == ["bad_voxel_spacing"]


def test_invalid_affine():
    d = np.random.default_rng(0).random((40, 40, 5)).astype(np.float32) + 1
    sing = np.array([[1, 0, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0], [0, 0, 0, 1.0]])  # rank 2, all columns non-zero
    with pytest.raises(InputValidationError) as e:
        validate_image(FakeImg(d, affine=sing), "flair")
    assert codes(e) == ["invalid_affine"]
    bad = np.eye(4); bad[0, 3] = np.inf
    with pytest.raises(InputValidationError) as e:
        validate_image(FakeImg(d, affine=bad), "flair")
    assert codes(e) == ["invalid_affine"]


@pytest.mark.parametrize("bad,detail", [(np.nan, "nan"), (np.inf, "inf"), (-np.inf, "inf")])
def test_nan_and_inf_voxels_rejected(bad, detail):
    d = np.random.default_rng(0).random((40, 40, 5)).astype(np.float32) + 1
    d[3, 4, 2] = bad
    with pytest.raises(InputValidationError) as e:
        validate_image(nib.Nifti1Image(d, np.eye(4)), "t1ce")
    assert codes(e) == ["non_finite_values"] and e.value.issues[0].details[detail] == 1


def test_empty_and_constant_volumes_rejected():
    for val, code in [(0.0, "empty_volume"), (7.0, "constant_volume")]:
        with pytest.raises(InputValidationError) as e:
            validate_image(nib.Nifti1Image(np.full((40, 40, 5), val, np.float32), np.eye(4)), "t2")
        assert codes(e) == [code]


def test_dimension_limits():
    ok = np.random.default_rng(0).random((40, 40, 5)).astype(np.float32) + 1
    for arr in (ok[:, :, 0], ok[..., None].repeat(2, axis=3), ok[:8, :8]):
        with pytest.raises(InputValidationError) as e:
            validate_image(nib.Nifti1Image(arr, np.eye(4)), "flair")
        assert codes(e) == ["bad_dimensions"]
    with pytest.raises(InputValidationError) as e:
        validate_image(nib.Nifti1Image(ok, np.eye(4)), "flair", max_voxels=100)
    assert codes(e) == ["volume_too_large"]
