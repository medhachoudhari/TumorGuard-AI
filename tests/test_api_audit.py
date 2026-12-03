"""Phase D/E/F integration: pipeline + API with the stub model and (where available) the real checkpoint on phantoms.
Nothing here validates segmentation or uncertainty on real MRI."""
import hashlib
import io
import json
import zipfile

import nibabel as nib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from conftest import CKPT, SETTINGS, needs_ckpt, post_files
from phantom import StubModel, make_phantom, to_volumes, write_images
from server import create_app
from tumorguard.audit_report import KNOWN_IDS, report_from_result
from tumorguard.config import HISTORICAL_CHECKPOINT_SHA256
from tumorguard.errors import InputValidationError
from tumorguard.schemas import AuditReport
from tumorguard.stability import run_stability
from tumorguard.volume import VolumeOptions, run_volume_inference


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(SETTINGS)) as c:
        yield c


@pytest.fixture
def study(tmp_path):
    imgs, truth = make_phantom()
    return imgs, truth, write_images(imgs, tmp_path)


def run(opts, code="LPS", **ph):
    imgs, truth = make_phantom(code=code, **ph)
    return run_volume_inference(StubModel().eval(), to_volumes(imgs), opts), imgs, truth


def strip_timing(o):
    """Wall-clock timings legitimately differ between runs; everything else must match exactly."""
    if isinstance(o, dict):
        return {k: strip_timing(v) for k, v in o.items() if k != "timing_s" and not k.startswith("seconds")}
    if isinstance(o, list):
        return [strip_timing(v) for v in o]
    return o


def warning_ids(rep):
    return {w["id"] for s in ("input_validation", "geometry", "mri_signal", "uncertainty") for w in rep[s]["observations"]} \
        | {w["id"] for w in rep["inconsistencies"] + rep["missing_evidence"]}


# --------------------------------------------------------------------------- pipeline (stub model)
def test_pipeline_populates_all_audits_and_report():
    res, *_ = run(VolumeOptions(num_passes=6, batch_size=4, seed=1))
    assert res.geometry_audit and res.signal_audit and res.uncertainty_audit and res.stability is None
    rep = res.to_report()
    assert set(rep["signal_audit"]["modalities"]) == {"flair", "t1ce", "t2"}
    assert rep["uncertainty_audit"]["status"] == "ok"
    ar = AuditReport.model_validate(report_from_result(res).model_dump())
    assert warning_ids(ar.model_dump()) <= KNOWN_IDS
    assert all(x.status == "available" for x in (ar.geometry, ar.mri_signal, ar.uncertainty))
    assert ar.provenance["evidence_blocks_present"] == ["geometry_audit", "signal_audit", "uncertainty_audit"]


def test_audits_do_not_change_model_outputs():
    on, *_ = run(VolumeOptions(num_passes=6, batch_size=4, seed=1))
    off, *_ = run(VolumeOptions(num_passes=6, batch_size=4, seed=1, geometry=False, signal=False, uncertainty=False))
    for k in ("mask", "probability", "available", "mc_mean_probability", "mc_variance", "mc_entropy"):
        assert np.array_equal(getattr(on, k), getattr(off, k), equal_nan=True), k
    assert off.signal_audit is None and off.uncertainty_audit is None and off.geometry_audit is None


def test_mc_off_gives_explicit_unavailable_uncertainty():
    res, *_ = run(VolumeOptions(num_passes=0, batch_size=4))
    assert res.uncertainty_audit is None
    ar = report_from_result(res)
    assert ar.uncertainty.status == "unavailable" and ar.uncertainty.observations[0].id == "UNC-MC-DISABLED"


def test_same_seed_and_batch_gives_identical_audits():
    o = VolumeOptions(num_passes=5, batch_size=4, seed=3)
    a, *_ = run(o); b, *_ = run(o)
    for k in ("geometry_audit", "signal_audit", "uncertainty_audit"):
        assert strip_timing(getattr(a, k)) == strip_timing(getattr(b, k)), k
    assert strip_timing(report_from_result(a).model_dump()) == strip_timing(report_from_result(b).model_dump())


def test_unavailable_slices_excluded_from_audits():
    res, *_ = run(VolumeOptions(num_passes=4, batch_size=4, seed=1), empty_slices=(0, 1, 10, 11))
    assert res.skipped_slices == [0, 1, 10, 11]
    assert res.uncertainty_audit["status"] != "failed"
    assert any(f.code == "slices_skipped" for f in res.findings)
    assert "PRC-SLICES-SKIPPED" in warning_ids(report_from_result(res).model_dump())


def test_stability_runs_use_distinct_seeds_and_do_not_disturb_primary():
    opts = VolumeOptions(num_passes=4, batch_size=4, seed=5)
    imgs, _ = make_phantom()
    vols = to_volumes(imgs)
    model = StubModel().eval()
    primary = run_volume_inference(model, vols, opts)
    st = run_stability(model, vols, opts, primary, 3, "cpu", None)
    assert st["n_runs"] == 3 and st["seeds"] == [5, 6, 7]
    assert len(st["pairwise_dice"]) == 3 and st["min_pairwise_dice"] <= st["mean_pairwise_dice"] <= 1.0
    again = run_volume_inference(model, vols, opts)
    assert np.array_equal(again.mc_variance, primary.mc_variance)  # primary reproducible after stability
    assert not any(m.training for m in model.modules())
    for n in (1, 9):
        with pytest.raises(InputValidationError):
            run_stability(model, vols, opts, primary, n, "cpu", None)
    off = run_volume_inference(model, vols, VolumeOptions(num_passes=0))
    with pytest.raises(InputValidationError):
        run_stability(model, vols, VolumeOptions(num_passes=0), off, 2, "cpu", None)


# --------------------------------------------------------------------------- /predict/volume
@needs_ckpt
def test_volume_json_has_new_blocks_and_keeps_old_keys(client, study):
    _, _, paths = study
    r = post_files(client, "/predict/volume", paths, {"num_passes": 4, "batch_size": 5, "seed": 3})
    assert r.status_code == 200, r.text
    j = r.json()
    for k in ("status", "geometry", "slices", "summary", "findings", "metadata", "provenance", "output_geometry_check", "geometry_audit", "disclaimer"):
        assert k in j  # Phase A/B/C keys preserved
    assert j["signal_audit"] and j["uncertainty_audit"] and j["stability"] is None
    ar = AuditReport.model_validate(j["audit_report"])
    assert warning_ids(ar.model_dump()) <= KNOWN_IDS and ar.provenance["model"]["checkpoint_sha256"] == HISTORICAL_CHECKPOINT_SHA256 \
        if "model" in ar.provenance else True


@needs_ckpt
def test_volume_flags_disable_each_block(client, study):
    _, _, paths = study
    j = post_files(client, "/predict/volume", paths, {"num_passes": 3, "seed": 1, "signal": "false", "uncertainty": "false", "report": "false"}).json()
    assert j["signal_audit"] is None and j["uncertainty_audit"] is None and j["audit_report"] is None and j["geometry_audit"]
    j = post_files(client, "/predict/volume", paths, {"num_passes": 0}).json()
    assert j["uncertainty_audit"] is None and "UNC-MC-DISABLED" in warning_ids(j["audit_report"])


@needs_ckpt
def test_volume_stability_parameter(client, study):
    _, _, paths = study
    j = post_files(client, "/predict/volume", paths, {"num_passes": 3, "seed": 1, "stability_runs": 2}).json()
    assert j["stability"]["n_runs"] == 2
    for bad in ({"stability_runs": 6, "num_passes": 3}, {"stability_runs": 1, "num_passes": 3}, {"stability_runs": 2, "num_passes": 0}):
        r = post_files(client, "/predict/volume", paths, bad)
        assert r.status_code in (400, 422), (bad, r.status_code)


@needs_ckpt
def test_volume_zip_contains_report_with_audit(client, study):
    _, _, paths = study
    r = post_files(client, "/predict/volume", paths, {"num_passes": 3, "seed": 1, "format": "zip"})
    z = zipfile.ZipFile(io.BytesIO(r.content))
    rep = json.loads(z.read("report.json"))
    assert "audit_report" in rep and rep["audit_report"]["schema_version"] == "tumorguard.audit_report/1"
    assert {"tumor_mask.nii", "mc_variance.nii"} <= set(z.namelist())


@needs_ckpt
def test_volume_run_is_reproducible_and_checkpoint_untouched(client, study):
    _, _, paths = study
    p = {"num_passes": 4, "batch_size": 5, "seed": 7}
    a = post_files(client, "/predict/volume", paths, p).json(); b = post_files(client, "/predict/volume", paths, p).json()
    for k in ("geometry_audit", "signal_audit", "uncertainty_audit"):
        assert strip_timing(a[k]) == strip_timing(b[k]), k
    assert hashlib.sha256(CKPT.read_bytes()).hexdigest() == HISTORICAL_CHECKPOINT_SHA256


# --------------------------------------------------------------------------- /signal/analyze
def _mask_path(truth, tmp_path, name="mask.nii.gz"):
    p = tmp_path / name; nib.save(truth, str(p)); return p


def test_signal_endpoint_subset_of_modalities(client, study, tmp_path):
    imgs, truth, paths = study
    f = {"mask": _mask_path(truth, tmp_path), "flair": paths["flair"]}
    r = post_files(client, "/signal/analyze", f)
    assert r.status_code == 200, r.text
    a = r.json()["audit"]
    assert set(a["modalities"]) == {"flair"} and any(o["code"] == "modality_missing" for o in a["observations"])
    fl = a["modalities"]["flair"]
    assert fl["contrast_vs_ring"]["direction"] and r.json()["disclaimer"]


def test_signal_endpoint_errors(client, study, tmp_path):
    imgs, truth, paths = study
    m = _mask_path(truth, tmp_path)
    assert post_files(client, "/signal/analyze", {"flair": paths["flair"]}).status_code == 400
    assert post_files(client, "/signal/analyze", {"mask": m}).status_code == 400
    assert post_files(client, "/signal/analyze", {"mask": m, "flair": paths["flair"]}, {"config": "[1]"}).status_code in (400, 422)
    assert post_files(client, "/signal/analyze", {"mask": m, "flair": paths["flair"]}, {"config": '{"ring_mm": -1}'}).status_code in (400, 422)
    small = nib.Nifti1Image(np.zeros((64, 64, 12), np.uint8), truth.affine); sp = tmp_path / "small.nii.gz"; nib.save(small, str(sp))
    r = post_files(client, "/signal/analyze", {"mask": sp, "flair": paths["flair"]})
    assert r.status_code == 400 and r.json()["errors"][0]["code"] in ("shape_mismatch", "affine_mismatch")


# --------------------------------------------------------------------------- /evaluate/ground-truth
def test_evaluate_perfect_and_shifted(client, study, tmp_path):
    _, truth, _ = study
    t = _mask_path(truth, tmp_path, "t.nii.gz")
    ev = post_files(client, "/evaluate/ground-truth", {"prediction": t, "ground_truth": t}).json()["evaluation"]
    assert ev["overlap"]["dice"] == pytest.approx(1.0)
    sh = np.roll(np.asarray(truth.dataobj), 2, axis=0)
    p = tmp_path / "s.nii.gz"; nib.save(nib.Nifti1Image(sh, truth.affine), str(p))
    ev2 = post_files(client, "/evaluate/ground-truth", {"prediction": p, "ground_truth": t}).json()["evaluation"]
    assert 0 < ev2["overlap"]["dice"] < 1


def test_evaluate_requires_binarize_for_multilabel_and_num_passes(client, study, tmp_path):
    _, truth, _ = study
    t = _mask_path(truth, tmp_path, "t.nii.gz")
    multi = np.asarray(truth.dataobj).astype(np.uint8) * 2; mp = tmp_path / "m.nii.gz"; nib.save(nib.Nifti1Image(multi, truth.affine), str(mp))
    assert post_files(client, "/evaluate/ground-truth", {"prediction": t, "ground_truth": mp}).status_code == 400
    ok = post_files(client, "/evaluate/ground-truth", {"prediction": t, "ground_truth": mp}, {"binarize_ground_truth": "true"})
    assert ok.status_code == 200 and ok.json()["evaluation"]["overlap"]["dice"] == pytest.approx(1.0)
    assert post_files(client, "/evaluate/ground-truth", {"prediction": t}).status_code == 400
    var = tmp_path / "v.nii.gz"; nib.save(nib.Nifti1Image(np.zeros(truth.shape, np.float32), truth.affine), str(var))
    assert post_files(client, "/evaluate/ground-truth", {"prediction": t, "ground_truth": t, "mc_variance": var}).status_code == 422


# --------------------------------------------------------------------------- /audit/report
def test_audit_report_endpoint_from_blocks_and_malformed(client):
    res, *_ = run(VolumeOptions(num_passes=5, batch_size=4, seed=1))
    body = {"findings": [{"code": f.code, "message": f.message, "severity": f.severity} for f in res.findings],
            "geometry_audit": res.geometry_audit, "signal_audit": res.signal_audit, "uncertainty_audit": res.uncertainty_audit}
    r = client.post("/audit/report", content=json.dumps(body, default=str), headers={"content-type": "application/json"})
    assert r.status_code == 200, r.text
    AuditReport.model_validate(r.json())
    assert client.post("/audit/report", json={}).status_code == 200  # nothing supplied -> explicit "not run" report
    bad = client.post("/audit/report", json={"geometry_audit": {"observations": 5}})
    assert bad.status_code in (200, 422)
    assert client.post("/audit/report", json={"findings": "x"}).status_code == 422
