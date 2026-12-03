"""Volume pipeline tests. Geometry/stochasticity are checked with a stub network and with the
real checkpoint on synthetic phantoms. None of this establishes segmentation accuracy."""
import numpy as np
import nibabel as nib
import pytest
import torch

from conftest import CKPT, needs_ckpt
from phantom import StubModel, make_phantom, to_volumes, world_centroid
from tumorguard.config import HISTORICAL_CHECKPOINT_SHA256
from tumorguard.errors import InputValidationError
from tumorguard.model import load_checkpoint
from tumorguard.spatial import to_model_space
from tumorguard.volume import VolumeOptions, run_volume_inference, to_nifti_images

ORIENTATIONS = ["LPS", "RAS", "LAS", "RPI", "PLS", "SLA", "IRP"]
OPTS = VolumeOptions(num_passes=6, batch_size=4, seed=1)


def run(code="LPS", opts=OPTS, model=None, **ph):
    imgs, truth = make_phantom(code=code, **ph)
    model = model or StubModel().eval()
    return run_volume_inference(model, to_volumes(imgs), opts), imgs, truth


def arrays(res):
    return {k: getattr(res, k) for k in ("mask", "probability", "available", "mc_mean_probability", "mc_variance", "mc_entropy")}


@pytest.fixture(scope="module")
def baseline():
    return run("LPS")[0]


# ------------------------------------------------------------- output contract / geometry
@pytest.mark.parametrize("code", ORIENTATIONS)
def test_valid_volume_geometry_and_world_location(code):
    res, imgs, truth = run(code)
    ref = imgs["flair"]
    # dimensions + affine + spacing preserved
    for name, a in arrays(res).items():
        assert a.shape == ref.shape, name
    assert np.array_equal(res.affine, ref.affine) and res.shape == ref.shape
    assert np.allclose(res.voxel_sizes, ref.header.get_zooms()[:3])
    # ranges and binary mask
    assert res.mask.dtype == np.uint8 and set(np.unique(res.mask)) <= {0, 1}
    for n in ("probability", "mc_mean_probability"):
        a = arrays(res)[n]
        assert a.min() >= 0 and a.max() <= 1 and np.isfinite(a).all()
    assert res.mc_variance.min() >= 0 and res.mc_entropy.min() >= 0 and res.mc_entropy.max() <= np.log(2) + 1e-6
    # the predicted lesion sits where the lesion is in WORLD coordinates, for any input orientation
    t = np.asarray(truth.dataobj)
    d = np.linalg.norm(world_centroid(res.mask, res.affine) - world_centroid(t, truth.affine))
    assert d < 1.5, f"centroid off by {d:.2f} mm"
    inter = ((res.mask > 0) & (t > 0)).sum(); union = ((res.mask > 0) | (t > 0)).sum()
    assert inter / union > 0.6  # coarse overlap with the phantom lesion (geometry sanity, not accuracy)
    assert res.output_geometry_check["passed"]


@pytest.mark.parametrize("code", ORIENTATIONS[1:])
def test_orientation_equivariance_vs_lps_baseline(code, baseline):
    """Same anatomy stored in another orientation => identical results after mapping back to the
    model orientation (same seed, same batch size)."""
    res, _, _ = run(code)
    for name, a in arrays(res).items():
        assert np.allclose(to_model_space(a, res.plan), arrays(baseline)[name], atol=1e-6, equal_nan=True), name


# ---------------------------------------------------------- slice ordering / unavailability
@pytest.mark.parametrize("code", ["LPS", "LPI", "SLA", "ILA"])
def test_slice_ordering_and_unavailable_slices(code):
    res, _, _ = run(code, empty_slices=(0, 1, 10, 11))
    assert res.processed_slices == list(range(2, 10)) and res.skipped_slices == [0, 1, 10, 11]
    m = lambda a: to_model_space(a, res.plan)
    avail, mask, prob, var = m(res.available), m(res.mask), m(res.probability), m(res.mc_variance)
    for k in range(12):
        in_range = 2 <= k <= 9
        assert bool(avail[:, :, k].all()) == in_range and bool(avail[:, :, k].any()) == in_range
        assert np.isnan(prob[:, :, k]).all() != in_range and np.isnan(var[:, :, k]).all() != in_range
        assert not mask[:, :, k].any() or in_range
        assert bool(mask[:, :, k].any()) == (3 <= k <= 6)  # lesion lives in axial slices 3..6 only
    # NaN (unavailable) is never confused with zero uncertainty
    assert (var[avail > 0] >= 0).all() and np.isnan(var[avail == 0]).all()
    assert any(f.code == "slices_skipped" for f in res.findings)


def test_no_eligible_slices_is_an_error():
    imgs, _ = make_phantom()
    with pytest.raises(InputValidationError) as e:
        run_volume_inference(StubModel().eval(), to_volumes(imgs), VolumeOptions(min_brain_fraction=0.99))
    assert e.value.issues[0].code == "no_eligible_slices"


# ----------------------------------------------------------- uncertainty alignment & MC
def test_uncertainty_is_aligned_with_predictions(baseline):
    res = baseline
    t = np.asarray(make_phantom()[1].dataobj) > 0
    assert res.mc_variance[t].mean() > 0.05  # dropout flips the lesion prediction -> high variance
    corner = np.zeros(res.shape, bool); corner[:3, :3, :] = True  # off-brain: constant input -> exactly 0
    assert res.mc_variance[corner].max() == 0
    p0 = 1 / (1 + np.exp(6.0 * 1.5))  # stub: constant logit -gain*thr off-brain -> analytic binary entropy
    assert np.allclose(res.mc_entropy[corner], -(p0 * np.log(p0) + (1 - p0) * np.log(1 - p0)), rtol=1e-3)
    assert (res.mc_mean_probability[t].mean() > 0.5)  # predictive mean agrees with the deterministic lesion
    assert not np.isnan(res.mc_variance).any()  # every slice processed here


def test_mc_disabled_returns_no_uncertainty_arrays():
    res, *_ = run(opts=VolumeOptions(num_passes=0, batch_size=4))
    assert res.mc_variance is None and res.mc_entropy is None and res.mc_mean_probability is None
    assert res.probability is not None and set(to_nifti_images(res)) == {"tumor_mask", "probability", "slice_available"}
    assert any(f.code == "mc_dropout_disabled" for f in res.findings)


def test_invalid_options():
    imgs, _ = make_phantom()
    for bad in (VolumeOptions(num_passes=1), VolumeOptions(batch_size=0), VolumeOptions(num_passes=-2)):
        with pytest.raises(ValueError):
            run_volume_inference(StubModel().eval(), to_volumes(imgs), bad)


def test_seeded_and_unseeded_stochastic_behaviour(baseline):
    again, *_ = run("LPS")
    assert np.array_equal(again.mc_variance, baseline.mc_variance)  # same seed -> same dropout masks
    other, *_ = run("LPS", opts=VolumeOptions(num_passes=6, batch_size=4, seed=2))
    assert not np.array_equal(other.mc_variance, baseline.mc_variance)
    u1, *_ = run("LPS", opts=VolumeOptions(num_passes=6, batch_size=4))
    u2, *_ = run("LPS", opts=VolumeOptions(num_passes=6, batch_size=4))
    assert not np.array_equal(u1.mc_variance, u2.mc_variance)  # unseeded runs differ
    assert np.array_equal(u1.probability, u2.probability)  # deterministic prediction does not


def test_seed_does_not_touch_global_rng_and_model_mode_restored():
    model = StubModel().eval()
    torch.manual_seed(5); expect = torch.rand(1)
    torch.manual_seed(5)
    imgs, _ = make_phantom()
    run_volume_inference(model, to_volumes(imgs), VolumeOptions(num_passes=3, seed=9))
    assert torch.equal(torch.rand(1), expect)
    assert not any(m.training for m in model.modules())


def test_deterministic_prediction_independent_of_mc_and_batch_size(baseline):
    a, *_ = run(opts=VolumeOptions(num_passes=0, batch_size=1))
    b, *_ = run(opts=VolumeOptions(num_passes=3, batch_size=12))
    for r in (a, b):
        assert np.allclose(r.probability, baseline.probability, atol=1e-6) and np.array_equal(r.mask, baseline.mask)


# ------------------------------------------------------------------ export / metadata
def test_nifti_export_roundtrip_preserves_affine_and_dtype(tmp_path, baseline):
    imgs = to_nifti_images(baseline)
    for name, img in imgs.items():
        p = tmp_path / f"{name}.nii.gz"; nib.save(img, str(p)); back = nib.load(p)
        assert back.shape == baseline.shape and np.allclose(back.affine, baseline.affine)
        assert np.allclose(back.header.get_zooms()[:3], baseline.voxel_sizes)
    assert np.asarray(nib.load(tmp_path / "tumor_mask.nii.gz").dataobj).dtype == np.uint8


def test_report_is_json_serialisable_and_separates_provenance(baseline):
    import json
    rep = json.loads(json.dumps(baseline.to_report()))
    assert rep["provenance"]["model_outputs"] and rep["provenance"]["post_processing"] and rep["provenance"]["not_applied"]
    md = rep["metadata"]
    assert md["preprocessing"]["model_orientation_verified"] is False and md["inference"]["seed"] == 1
    assert md["preprocessing"]["channel_order"] == ["flair", "t1ce", "t2"]
    assert rep["summary"]["uncertainty"]["scope"].startswith("raw, uncalibrated")
    assert "WT/TC/ET labels" in rep["provenance"]["not_applied"]


# --------------------------------------------------------------- real checkpoint (synthetic data)
@pytest.fixture(scope="module")
def real():
    if not CKPT.is_file():
        pytest.skip(f"BLOCKER: checkpoint missing at {CKPT}")
    return load_checkpoint(CKPT, HISTORICAL_CHECKPOINT_SHA256)


@needs_ckpt
def test_real_model_volume_run_contract_and_state(real):
    imgs, _ = make_phantom(code="RAS")
    bns = [m for m in real.model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    before = [(m.running_mean.clone(), m.running_var.clone(), m.num_batches_tracked.clone()) for m in bns]
    ident = {"checkpoint_sha256": real.sha256, "checkpoint_epoch": real.metadata["epoch"]}
    o = VolumeOptions(num_passes=4, batch_size=5, seed=7)
    a = run_volume_inference(real.model, to_volumes(imgs), o, model_identity=ident)
    b = run_volume_inference(real.model, to_volumes(imgs), o, model_identity=ident)
    assert a.metadata["model"]["checkpoint_sha256"] == HISTORICAL_CHECKPOINT_SHA256
    assert a.processed_slices == list(range(12)) and a.output_geometry_check["passed"]
    assert a.probability.min() >= 0 and a.probability.max() <= 1 and a.mc_variance.max() > 0  # real stochastic passes
    assert np.array_equal(a.probability, b.probability) and np.array_equal(a.mc_variance, b.mc_variance)
    for m, (rm, rv, nb) in zip(bns, before):  # BatchNorm untouched by volume MC inference
        assert torch.equal(m.running_mean, rm) and torch.equal(m.running_var, rv) and torch.equal(m.num_batches_tracked, nb)
    assert not any(m.training for m in real.model.modules())


@needs_ckpt
def test_real_model_equivariance_across_orientations(real):
    o = VolumeOptions(num_passes=3, batch_size=6, seed=3)
    base = run_volume_inference(real.model, to_volumes(make_phantom(code="LPS")[0]), o)
    alt = run_volume_inference(real.model, to_volumes(make_phantom(code="PRI")[0]), o)
    for name, a in arrays(alt).items():
        assert np.allclose(to_model_space(a, alt.plan), arrays(base)[name], atol=1e-5, equal_nan=True), name
