import base64
import gzip

import numpy as np
import pytest
from fastapi.testclient import TestClient

from server import create_app
from conftest import SETTINGS, make_volume, needs_ckpt, write_nii


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(SETTINGS)) as c:
        yield c


def post(client, tmp_path, paths, **extra):
    handles = {k: open(p, "rb") for k, p in paths.items()}
    try:
        return client.post("/predict", files={k: (p.name, h) for (k, p), h in zip(paths.items(), handles.values())}, **extra)
    finally:
        for h in handles.values():
            h.close()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] in ("ok", "degraded")
    if SETTINGS.checkpoint_path.is_file():
        assert r.json() == {"status": "ok", "model_loaded": True, "detail": None}


@needs_ckpt
def test_model_info(client):
    j = client.get("/model/info").json()
    assert j["model_loaded"] and j["checkpoint_sha256_verified"] and j["input_channels"] == ["flair", "t1ce", "t2"]
    assert "not clinically validated" in " ".join(j["limitations"]).lower()


def test_missing_modality_rejected(client, nii_files, tmp_path):
    r = post(client, tmp_path, {k: v for k, v in nii_files.items() if k != "t2"})
    assert r.status_code == 400
    e = r.json()["errors"][0]
    assert e["code"] == "missing_modality" and e["field"] == "t2"


def test_no_files_rejected(client):
    r = client.post("/predict")
    assert r.status_code == 400 and len(r.json()["errors"]) == 3


def test_segmentation_input_rejected(client, nii_files, tmp_path):
    seg = write_nii(make_volume(), tmp_path / "seg.nii.gz")
    r = post(client, tmp_path, {**nii_files, "seg": seg})
    assert r.status_code == 400 and r.json()["errors"][0]["code"] == "segmentation_not_allowed"


def test_wrong_extension_rejected(client, nii_files, tmp_path):
    bad = tmp_path / "flair.jpg"; bad.write_bytes(b"fake")
    r = post(client, tmp_path, {**nii_files, "flair": bad})
    assert r.status_code == 400 and r.json()["errors"][0]["code"] == "invalid_file_type"


def test_garbage_nifti_rejected(client, nii_files, tmp_path):
    bad = tmp_path / "flair.nii"; bad.write_bytes(b"this is not a nifti file" * 50)
    r = post(client, tmp_path, {**nii_files, "flair": bad})
    assert r.status_code == 400 and r.json()["errors"][0]["code"] == "not_nifti1"


def test_corrupt_gzip_rejected(client, nii_files, tmp_path):
    bad = tmp_path / "flair.nii.gz"; bad.write_bytes(b"\x1f\x8b" + b"junkjunk")
    r = post(client, tmp_path, {**nii_files, "flair": bad})
    assert r.status_code == 400 and r.json()["errors"][0]["code"] == "corrupt_gzip"


def test_empty_file_rejected(client, nii_files, tmp_path):
    bad = tmp_path / "flair.nii"; bad.write_bytes(b"")
    r = post(client, tmp_path, {**nii_files, "flair": bad})
    assert r.status_code == 400 and r.json()["errors"][0]["code"] == "empty_file"


def test_shape_mismatch_rejected_not_resized(client, nii_files, tmp_path):
    other = write_nii(make_volume(shape=(80, 80, 8)), tmp_path / "t2b.nii.gz")
    r = post(client, tmp_path, {**nii_files, "t2": other})
    assert r.status_code == 400 and r.json()["errors"][0]["code"] == "shape_mismatch"


def test_2d_and_tiny_and_empty_volumes_rejected(client, nii_files, tmp_path):
    import nibabel as nib
    cases = {
        "bad_dimensions": nib.Nifti1Image(np.ones((64, 64), np.float32), np.eye(4)),
        "bad_dimensions ": make_volume(shape=(8, 8, 4)),
        "empty_volume": make_volume(zeros=True),
    }
    for code, img in cases.items():
        p = write_nii(img, tmp_path / "flair.nii.gz")
        r = post(client, tmp_path, {**nii_files, "flair": p})
        assert r.status_code == 400 and r.json()["errors"][0]["code"] == code.strip(), code


def test_invalid_voxel_spacing_rejected(client, nii_files, tmp_path):
    import struct
    p = write_nii(make_volume(), tmp_path / "flair.nii")
    raw = bytearray(p.read_bytes())
    raw[80:84] = struct.pack("<f", float("nan"))  # pixdim[1] = NaN (header byte offset 80)
    p.write_bytes(raw)
    r = post(client, tmp_path, {**nii_files, "flair": p})
    assert r.status_code == 400 and r.json()["errors"][0]["code"] == "bad_voxel_spacing"


def test_invalid_parameters_rejected(client, nii_files, tmp_path):
    assert post(client, tmp_path, nii_files, params={"num_passes": 1}).status_code == 422
    assert post(client, tmp_path, nii_files, params={"num_passes": 10_000}).status_code == 422


def test_upload_size_limit(nii_files, tmp_path):
    from dataclasses import replace
    c = TestClient(create_app(replace(SETTINGS, max_upload_bytes_per_file=1000)))
    r = post(c, tmp_path, nii_files)
    assert r.status_code == 413 and r.json()["errors"][0]["code"] == "file_too_large"


@needs_ckpt
def test_predict_structure_on_synthetic_input(client, nii_files, tmp_path):
    """Checks plumbing/shape/range only. Synthetic data: no clinical meaning."""
    r = post(client, tmp_path, nii_files, params={"num_passes": 4})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["total_slices"] == 8 and j["model_input_size"] == 128 and j["mc_dropout"]["num_passes"] == 4
    prob = np.frombuffer(base64.b64decode(j["maps"]["probability"]["data"]), "<f4").reshape(128, 128)
    var = np.frombuffer(base64.b64decode(j["maps"]["mc_variance"]["data"]), "<f4").reshape(128, 128)
    mask = np.frombuffer(base64.b64decode(j["maps"]["mask"]["data"]), "u1").reshape(128, 128)
    assert prob.min() >= 0 and prob.max() <= 1 and var.min() >= 0 and set(np.unique(mask)) <= {0, 1}
    assert j["tumor_pixels_128"] == int(mask.sum())
    assert "not clinically validated" in j["disclaimer"]


@needs_ckpt
def test_predict_slice_index_and_range(client, nii_files, tmp_path):
    ok = post(client, tmp_path, nii_files, params={"num_passes": 2, "slice_index": 3})
    assert ok.status_code == 200 and ok.json()["slice_index"] == 3
    bad = post(client, tmp_path, nii_files, params={"slice_index": 99})
    assert bad.status_code == 400 and bad.json()["errors"][0]["code"] == "bad_slice_index"


def test_model_unavailable_returns_503(nii_files, tmp_path):
    from dataclasses import replace
    s = replace(SETTINGS, checkpoint_path=tmp_path / "missing.pt")
    with TestClient(create_app(s)) as c:
        assert c.get("/health").json()["status"] == "degraded"
        r = post(c, tmp_path, nii_files)
        assert r.status_code == 503 and r.json()["errors"][0]["code"] == "model_unavailable"
