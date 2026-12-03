"""Phase C integration: geometry audit inside the volume pipeline, /predict/volume and /geometry/analyze."""
import json
import zipfile
import io

import nibabel as nib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from conftest import SETTINGS, needs_ckpt, post_files
from phantom import LESION, StubModel, make_phantom, to_volumes, write_images
from server import create_app
from tumorguard import volume as volume_mod
from tumorguard.geometry import GeometryConfig
from tumorguard.volume import VolumeOptions, run_volume_inference

OPTS = VolumeOptions(num_passes=4, batch_size=4, seed=1)


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(SETTINGS)) as c:
        yield c


def stub_run(opts=OPTS, code="LPS", **ph):
    imgs, truth = make_phantom(code=code, **ph)
    return run_volume_inference(StubModel().eval(), to_volumes(imgs), opts), imgs, truth


def mask_file(tmp_path, arr, affine, name="mask.nii.gz", dtype=np.uint8):
    p = tmp_path / name
    nib.save(nib.Nifti1Image(arr.astype(dtype), affine), str(p))
    return p


def asym_mask():
    m = np.zeros((60, 50, 20), np.uint8)
    m[10:30, 8:20, 3:9] = 1
    m[40:44, 30:34, 12:15] = 1
    aff = np.diag([-1.0, -1.0, 2.5, 1.0]); aff[:3, 3] = [3.0, 47.0, -8.0]
    return m, aff


# ------------------------------------------------------------------ pipeline integration
def test_volume_result_contains_audit_consistent_with_mask():
    res, imgs, _ = stub_run()
    g = res.geometry_audit
    assert g is not None and g["status"] == "ok"
    vox = abs(np.linalg.det(np.asarray(imgs["flair"].affine)[:3, :3]))
    assert g["summary"]["total_voxels"] == int(res.mask.sum())
    assert g["summary"]["total_volume_mm3"] == pytest.approx(res.mask.sum() * vox)
    assert g["input"]["shape"] == list(res.shape) and np.allclose(g["input"]["affine"], res.affine)
    # world centroid of the audit equals the world centroid of the returned mask (native grid, native affine)
    idx = np.argwhere(res.mask)
    assert g["spatial"]["centroid_world_mm"] == pytest.approx((res.affine @ np.r_[idx.mean(axis=0), 1])[:3])
    rep = json.loads(json.dumps(res.to_report()))
    assert rep["geometry_audit"]["summary"] == g["summary"] and "geometry" in rep  # new key, old key intact
    assert "analysis" in rep["provenance"] and "seconds_geometry" in rep["metadata"]["inference"]


@pytest.mark.parametrize("code", ["LPS", "RAS", "PLS", "SLA"])
def test_audit_world_location_matches_truth_in_any_stored_orientation(code):
    res, imgs, truth = stub_run(code=code)
    idx = np.argwhere(np.asarray(truth.dataobj) > 0)
    truth_c = (truth.affine @ np.r_[idx.mean(axis=0), 1])[:3]
    assert res.geometry_audit["spatial"]["centroid_world_mm"] == pytest.approx(truth_c, abs=1.0)


def test_geometry_does_not_alter_the_prediction():
    on, _, _ = stub_run(VolumeOptions(num_passes=4, batch_size=4, seed=1, geometry=True))
    off, _, _ = stub_run(VolumeOptions(num_passes=4, batch_size=4, seed=1, geometry=False))
    assert off.geometry_audit is None and off.to_report()["geometry_audit"] is None
    for k in ("mask", "probability", "available", "mc_mean_probability", "mc_variance", "mc_entropy"):
        a, b = getattr(on, k), getattr(off, k)
        assert np.array_equal(a, b, equal_nan=True), k


def test_geometry_failure_is_a_visible_warning_not_a_crash(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("synthetic failure")
    monkeypatch.setattr(volume_mod, "analyze_mask", boom)
    res, _, _ = stub_run()
    assert res.geometry_audit is None and res.mask.sum() > 0
    f = [x for x in res.findings if x.code == "geometry_audit_failed"]
    assert f and f[0].severity == "warning" and "synthetic failure" in f[0].message


def test_empty_prediction_gives_empty_audit():
    imgs, _ = make_phantom()
    class Zero(StubModel):
        def forward(self, x):
            return x[:, 0:1] * 0 - 9.0
    res = run_volume_inference(Zero().eval(), to_volumes(imgs), OPTS)
    assert res.mask.sum() == 0 and res.geometry_audit["status"] == "empty"


def test_options_geometry_config_validated():
    with pytest.raises(Exception):
        VolumeOptions(geometry_config=GeometryConfig(connectivity=5)).validate()


def test_unprocessed_slices_recorded_and_adjacent_flag():
    # lesion spans slices 3..6; blank out slice 7 so it is skipped right next to the lesion
    res, _, _ = stub_run(empty_slices=(7,))
    g = res.geometry_audit
    assert 7 in res.skipped_slices and g["input"]["context"]["unprocessed_slices"] == res.skipped_slices
    assert g["components"][0]["touches_unprocessed_slice"] is True


# ------------------------------------------------------------------ /geometry/analyze
def test_analyze_endpoint_success_and_values(client, tmp_path):
    m, aff = asym_mask()
    r = client.post("/geometry/analyze", files={"mask": ("m.nii.gz", open(mask_file(tmp_path, m, aff), "rb"))})
    assert r.status_code == 200, r.text
    a = r.json()["audit"]
    assert a["summary"]["n_components"] == 2 and a["summary"]["total_voxels"] == 20 * 12 * 6 + 4 * 4 * 3
    assert a["summary"]["total_volume_mm3"] == pytest.approx((20 * 12 * 6 + 48) * 2.5)
    assert np.allclose(a["input"]["affine"], aff)
    idx = np.argwhere(m)
    assert a["spatial"]["centroid_world_mm"] == pytest.approx((aff @ np.r_[idx.mean(axis=0), 1])[:3])
    assert r.json()["disclaimer"] and a["thresholds"]["small_component_mm3"]["provisional"] is True
    assert a["input"]["context"]["filename"] == "m.nii.gz"


def test_analyze_endpoint_options(client, tmp_path):
    m = np.zeros((40, 40, 40), np.uint8); m[5:10, 5:10, 5:10] = 1; m[10:15, 10:15, 10:15] = 1  # corner contact
    p = mask_file(tmp_path, m, np.eye(4))
    def go(params):
        with open(p, "rb") as h:
            return client.post("/geometry/analyze", files={"mask": ("m.nii.gz", h)}, params=params)
    r26 = go({"connectivity": 26}); assert r26.status_code == 200, r26.text
    assert r26.json()["audit"]["summary"]["n_components"] == 1
    assert go({"connectivity": 6}).json()["audit"]["summary"]["n_components"] == 2
    r = go({"config": json.dumps({"small_component_mm3": 7.0})})
    assert r.json()["audit"]["thresholds"]["small_component_mm3"]["value"] == 7.0


def test_analyze_endpoint_errors(client, tmp_path):
    m, aff = asym_mask()
    good = mask_file(tmp_path, m, aff)
    def go(path=None, params=None, name=None):
        if path is None:
            return client.post("/geometry/analyze", params=params)
        with open(path, "rb") as h:
            return client.post("/geometry/analyze", files={"mask": (name or path.name, h)}, params=params)
    r = go(); assert r.status_code == 400 and r.json()["errors"][0]["code"] == "missing_mask"
    multi = m.copy(); multi[11, 9, 4] = 4  # BraTS-style label 4: never silently binarised
    r = go(mask_file(tmp_path, multi, aff, "multi.nii.gz")); assert r.status_code == 400 and r.json()["errors"][0]["code"] == "non_binary_mask"
    bad = tmp_path / "bad.nii.gz"; bad.write_bytes(b"not a nifti file at all")
    assert go(bad).status_code == 400
    r = go(good, name="m.txt"); assert r.status_code == 400 and r.json()["errors"][0]["code"] == "invalid_file_type"
    r = go(good, {"config": "{not json"}); assert r.status_code == 422 and r.json()["errors"][0]["field"] == "config"
    r = go(good, {"config": json.dumps({"bogus": 1})}); assert r.status_code == 400 and r.json()["errors"][0]["code"] == "bad_geometry_config"
    r = go(good, {"connectivity": 7}); assert r.status_code == 422
    r = go(good, {"config": "[1,2]"}); assert r.status_code == 422
    two_d = tmp_path / "flat.nii.gz"; nib.save(nib.Nifti1Image(np.zeros((64, 64), np.uint8), np.eye(4)), str(two_d))
    assert go(two_d).status_code == 400
    nan = mask_file(tmp_path, m, aff, "nan.nii.gz", dtype=np.float32)
    arr = nib.load(str(nan)).get_fdata().astype(np.float32); arr[0, 0, 0] = np.nan
    nib.save(nib.Nifti1Image(arr, aff), str(nan)); r = go(nan); assert r.status_code == 400
    assert r.json()["errors"][0]["code"] == "non_finite_values"


def test_analyze_endpoint_empty_mask_ok(client, tmp_path):
    p = mask_file(tmp_path, np.zeros((40, 40, 12), np.uint8), np.eye(4))
    r = client.post("/geometry/analyze", files={"mask": ("z.nii.gz", open(p, "rb"))})
    assert r.status_code == 200 and r.json()["audit"]["status"] == "empty"


def test_analyze_endpoint_does_not_need_model_and_works_without_checkpoint(tmp_path):
    from dataclasses import replace
    s = replace(SETTINGS, checkpoint_path=tmp_path / "missing.pt")
    with TestClient(create_app(s)) as c:
        assert c.get("/health").json()["model_loaded"] is False
        m, aff = asym_mask()
        r = c.post("/geometry/analyze", files={"mask": ("m.nii", open(mask_file(tmp_path, m, aff, "m.nii"), "rb"))})
        assert r.status_code == 200


# ------------------------------------------------------------------ /predict/volume (real checkpoint on a phantom)
@needs_ckpt
def test_predict_volume_json_includes_audit_and_flag_disables(client, tmp_path):
    imgs, _ = make_phantom()
    paths = write_images(imgs, tmp_path)
    r = post_files(client, "/predict/volume", paths, {"num_passes": 2, "batch_size": 6, "seed": 1})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["geometry_audit"] is not None and j["geometry_audit"]["schema"].startswith("tumorguard.geometry_audit")
    assert j["geometry_audit"]["summary"]["total_voxels"] == j["summary"]["mask_voxels"]
    assert j["geometry_audit"]["input"]["connectivity"] == 26
    r2 = post_files(client, "/predict/volume", paths, {"num_passes": 0, "geometry": "false"})
    assert r2.status_code == 200 and r2.json()["geometry_audit"] is None
    r3 = post_files(client, "/predict/volume", paths, {"num_passes": 0, "geometry_connectivity": 6})
    assert r3.json()["geometry_audit"]["input"]["connectivity"] == 6
    r4 = post_files(client, "/predict/volume", paths, {"geometry_connectivity": 9})
    assert r4.status_code == 422


@needs_ckpt
def test_predict_volume_zip_report_has_audit(client, tmp_path):
    imgs, _ = make_phantom()
    r = post_files(client, "/predict/volume", write_images(imgs, tmp_path), {"num_passes": 0, "format": "zip"})
    assert r.status_code == 200
    rep = json.loads(zipfile.ZipFile(io.BytesIO(r.content)).read("report.json"))
    assert rep["geometry_audit"]["status"] in ("ok", "empty")
