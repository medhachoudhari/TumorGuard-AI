import asyncio
import io
import json
import zipfile
from dataclasses import replace

import httpx
import nibabel as nib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from conftest import SETTINGS, needs_ckpt, post_files
from phantom import make_phantom, reorient_image, write_images
from server import create_app

URL = "/predict/volume"


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(SETTINGS)) as c:
        yield c


@pytest.fixture
def study(tmp_path):
    imgs, truth = make_phantom()
    return imgs, truth, write_images(imgs, tmp_path)


def code_of(r):
    return [e["code"] for e in r.json()["errors"]]


def replace_modality(imgs, name, img, tmp_path, suffix=".nii.gz"):
    imgs = dict(imgs); imgs[name] = img
    return write_images(imgs, tmp_path, suffix)


# ---------------------------------------------------------------- success paths
@needs_ckpt
def test_volume_json_summary(client, study):
    imgs, truth, paths = study
    r = post_files(client, URL, paths, {"num_passes": 4, "batch_size": 5, "seed": 3})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["geometry"]["shape"] == [72, 64, 12] and np.allclose(j["geometry"]["affine"], imgs["flair"].affine)
    assert j["geometry"]["source_axcodes"] == ["L", "P", "S"] and j["slices"]["processed"] == list(range(12))
    assert j["metadata"]["model"]["checkpoint_sha256"] == SETTINGS.expected_checkpoint_sha256
    assert j["metadata"]["inference"]["seed"] == 3 and j["metadata"]["inference"]["num_passes"] == 4
    assert j["output_geometry_check"]["passed"] and j["summary"]["mc_dropout_enabled"]
    assert "non_reference_geometry" in [f["code"] for f in j["findings"]]
    assert j["provenance"]["post_processing"] and "calibrat" in j["summary"]["uncertainty"]["scope"]
    assert "arrays" not in j and "maps" not in j  # JSON mode carries metadata only


@needs_ckpt
def test_volume_zip_matches_input_geometry(client, tmp_path):
    imgs, _ = make_phantom(code="RAS", empty_slices=(0, 11))
    paths = write_images(imgs, tmp_path)
    r = post_files(client, URL, paths, {"num_passes": 3, "seed": 1, "format": "zip"})
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    z = zipfile.ZipFile(io.BytesIO(r.content))
    assert set(z.namelist()) == {"tumor_mask.nii", "probability.nii", "slice_available.nii", "mc_mean_probability.nii",
                                 "mc_variance.nii", "mc_entropy.nii", "report.json"}
    ref = imgs["flair"]
    loaded = {n[:-4]: nib.Nifti1Image.from_bytes(z.read(n)) for n in z.namelist() if n.endswith(".nii")}
    for n, img in loaded.items():
        assert img.shape == ref.shape and np.allclose(img.affine, ref.affine, atol=1e-4), n
    avail = np.asarray(loaded["slice_available"].dataobj).astype(bool)
    prob, var = np.asarray(loaded["probability"].dataobj), np.asarray(loaded["mc_variance"].dataobj)
    assert np.array_equal(np.isnan(prob), ~avail) and np.array_equal(np.isnan(var), ~avail)
    assert avail.any() and not avail.all()
    assert set(np.unique(np.asarray(loaded["tumor_mask"].dataobj))) <= {0, 1}
    assert json.loads(z.read("report.json"))["slices"]["skipped"] == [0, 11]


@needs_ckpt
def test_volume_mc_disabled(client, study):
    j = post_files(client, URL, study[2], {"num_passes": 0}).json()
    assert j["summary"]["mc_dropout_enabled"] is False and j["summary"]["uncertainty"] is None


@needs_ckpt
def test_concurrent_requests_do_not_corrupt_model_state(study):
    """Three simultaneous seeded requests must give identical results (dropout mode is shared state)."""
    paths = study[2]

    async def go():
        app = create_app(SETTINGS)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t", timeout=120) as c:
                async def one():
                    files = {k: (p.name, p.read_bytes()) for k, p in paths.items()}
                    return await c.post(URL, files=files, params={"num_passes": 4, "seed": 5})
                rs = await asyncio.gather(*[one() for _ in range(3)])
                files = {k: (p.name, p.read_bytes()) for k, p in paths.items()}
                eval_after = await c.post("/predict", files=files, params={"num_passes": 2})
                return rs, eval_after
    rs, extra = asyncio.run(go())
    assert all(r.status_code == 200 for r in rs) and extra.status_code == 200
    unc = [r.json()["summary"]["uncertainty"] for r in rs]
    assert unc[0] == unc[1] == unc[2]
    assert [r.json()["summary"]["mask_voxels"] for r in rs] == [rs[0].json()["summary"]["mask_voxels"]] * 3


# ----------------------------------------------------------------- rejection paths
def test_missing_modality_and_seg(client, study):
    _, _, paths = study
    r = post_files(client, URL, {k: v for k, v in paths.items() if k != "t2"})
    assert r.status_code == 400 and code_of(r) == ["missing_modality"]
    seg = write_images({"seg": make_phantom()[1]}, paths["flair"].parent)["seg"]
    r = post_files(client, URL, {**paths, "seg": seg})
    assert r.status_code == 400 and code_of(r) == ["segmentation_not_allowed"]


def test_mismatched_dimensions(client, study, tmp_path):
    imgs, _, _ = study
    other, _ = make_phantom(shape=(80, 64, 12))
    r = post_files(client, URL, replace_modality(imgs, "t2", other["t2"], tmp_path))
    assert r.status_code == 400 and code_of(r) == ["shape_mismatch"]


def test_mismatched_affine(client, study, tmp_path):
    imgs, _, _ = study
    aff = imgs["t2"].affine.copy(); aff[1, 3] += 3.0
    shifted = nib.Nifti1Image(np.asarray(imgs["t2"].dataobj), aff)
    r = post_files(client, URL, replace_modality(imgs, "t2", shifted, tmp_path))
    assert r.status_code == 400 and code_of(r) == ["affine_mismatch"] and r.json()["errors"][0]["field"] == "t2"


def test_incompatible_orientation(client, study, tmp_path):
    imgs, _, _ = study
    r = post_files(client, URL, replace_modality(imgs, "t2", reorient_image(imgs["t2"], "RPS"), tmp_path))
    assert r.status_code == 400 and code_of(r) == ["orientation_mismatch"]


def test_invalid_voxel_spacing_in_file(client, study, tmp_path):
    import struct
    imgs, _, _ = study
    paths = replace_modality(imgs, "flair", imgs["flair"], tmp_path, ".nii")
    raw = bytearray(paths["flair"].read_bytes()); raw[80:84] = struct.pack("<f", float("nan"))
    paths["flair"].write_bytes(raw)
    r = post_files(client, URL, paths)
    assert r.status_code == 400 and code_of(r) == ["bad_voxel_spacing"]


@pytest.mark.parametrize("bad,code", [(np.nan, "non_finite_values"), (np.inf, "non_finite_values")])
def test_nan_inf_in_file(client, study, tmp_path, bad, code):
    imgs, _, _ = study
    a = np.asarray(imgs["t1ce"].dataobj).copy(); a[10, 10, 3] = bad
    r = post_files(client, URL, replace_modality(imgs, "t1ce", nib.Nifti1Image(a, imgs["t1ce"].affine), tmp_path))
    assert r.status_code == 400 and code_of(r) == [code]


def test_empty_and_constant_in_file(client, study, tmp_path):
    imgs, _, _ = study
    for val, code in [(0.0, "empty_volume"), (5.0, "constant_volume")]:
        img = nib.Nifti1Image(np.full(imgs["t2"].shape, val, np.float32), imgs["t2"].affine)
        r = post_files(client, URL, replace_modality(imgs, "t2", img, tmp_path))
        assert r.status_code == 400 and code_of(r) == [code]


def test_all_bad_files_reported_together(client, study):
    _, _, paths = study
    paths["flair"].write_bytes(b"\x1f\x8b" + b"junk" * 10)  # corrupt gzip
    paths["t2"].write_bytes(b"not a nifti" * 100)  # wrong content (.nii.gz name, plain bytes)
    r = post_files(client, URL, paths)
    errs = {e["field"]: e["code"] for e in r.json()["errors"]}
    assert r.status_code == 400 and errs["flair"] == "corrupt_gzip" and errs["t2"] == "not_nifti1"
    assert len(errs) == 2  # both bad files reported in one response


def test_corrupt_inputs(client, study, tmp_path):
    imgs, _, paths = study
    paths["flair"].write_bytes(b"\x1f\x8b" + b"junk" * 10)
    r = post_files(client, URL, paths)
    assert r.status_code == 400 and code_of(r) == ["corrupt_gzip"]
    paths["flair"].write_bytes(b"not a nifti" * 100)
    r = post_files(client, URL, paths)
    assert r.status_code == 400 and code_of(r) == ["not_nifti1"]


def test_no_eligible_slices(study):
    with TestClient(create_app(replace(SETTINGS, min_brain_fraction=0.99))) as c:
        if not c.get("/health").json()["model_loaded"]:
            pytest.skip("BLOCKER: checkpoint missing")
        r = post_files(c, URL, study[2])
    assert r.status_code == 400 and code_of(r) == ["no_eligible_slices"]


def test_invalid_parameters(client, study):
    for params in ({"num_passes": 1}, {"num_passes": 10_000}, {"batch_size": 0}, {"batch_size": 10_000}, {"format": "tar"}):
        assert post_files(client, URL, study[2], params).status_code == 422, params


def test_voxel_limit_enforced(study):
    with TestClient(create_app(replace(SETTINGS, max_voxels=1000))) as c:
        r = post_files(c, URL, study[2])
    assert r.status_code == 400 and set(code_of(r)) == {"volume_too_large"}


def test_model_unavailable_returns_503(study, tmp_path):
    with TestClient(create_app(replace(SETTINGS, checkpoint_path=tmp_path / "missing.pt"))) as c:
        r = post_files(c, URL, study[2])
        assert r.status_code == 503 and code_of(r) == ["model_unavailable"]
        # validation still runs first: bad input is a 400, not a 503
        assert post_files(c, URL, {k: v for k, v in study[2].items() if k != "t2"}).status_code == 400


def test_legacy_single_slice_endpoint_now_checks_affine(client, study, tmp_path):
    imgs, _, _ = study
    aff = imgs["t2"].affine.copy(); aff[0, 3] += 4.0
    shifted = nib.Nifti1Image(np.asarray(imgs["t2"].dataobj), aff)
    r = post_files(client, "/predict", replace_modality(imgs, "t2", shifted, tmp_path))
    assert r.status_code == 400 and code_of(r) == ["affine_mismatch"]
