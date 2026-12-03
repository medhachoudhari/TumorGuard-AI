"""Phase D signal-analysis tests. Synthetic volumes with analytically controlled intensities only: they test the
measurements, not clinical validity."""
import hashlib
import json
import time

import numpy as np
import pytest
from scipy.spatial import cKDTree

from tumorguard.errors import InputValidationError
from tumorguard.signal import CONCERN, OBSERVED, UNAVAILABLE, SignalConfig, analyze_signal


def diag(z=(1, 1, 1), t=(0, 0, 0)):
    a = np.diag([*z, 1.0]); a[:3, 3] = t
    return a


def cube(shape, lo, hi):
    m = np.zeros(shape, np.uint8); m[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = 1; return m


def codes(r):
    return {o["code"] for o in r["observations"]}


def obs(r, code):
    return next(o for o in r["observations"] if o["code"] == code)


def err(fn, code):
    with pytest.raises(InputValidationError) as e:
        fn()
    assert code in [i.code for i in e.value.issues], [i.code for i in e.value.issues]


def flat(shape, mask, inside, outside):
    """tissue everywhere (value outside), `inside` where mask."""
    v = np.full(shape, float(outside), np.float32); v[mask > 0] = inside; return v


SHAPE = (40, 40, 24)
M = cube(SHAPE, (12, 12, 8), (22, 22, 16))
AFF = diag((1, 1, 2.5))


# ----------------------------------------------------------------- region geometry (independent brute force)
@pytest.mark.parametrize("spacing", [(1, 1, 1), (1, 1, 2.5), (0.5, 2.0, 3.0)])
def test_ring_and_far_counts_match_bruteforce_distance(spacing):
    r_mm = 2.3
    sp = np.array(spacing, float)
    inside_pts = np.argwhere(M) * sp
    d = cKDTree(inside_pts).query(np.argwhere(M == 0) * sp)[0]
    ring_expected, far_expected = int((d <= r_mm).sum()), int((d > r_mm).sum())
    rep = analyze_signal({"flair": flat(SHAPE, M, 200, 100)}, M, diag(spacing), SignalConfig(ring_mm=r_mm))
    reg = rep["modalities"]["flair"]["regions"]
    assert reg["inside"]["n"] == int(M.sum()) and reg["ring"]["n"] == ring_expected and reg["far_field"]["n_total"] == far_expected


def test_exact_statistics_and_contrast_for_constant_regions():
    rep = analyze_signal({"flair": flat(SHAPE, M, 200, 100)}, M, AFF)
    e = rep["modalities"]["flair"]
    assert e["regions"]["inside"]["median"] == 200 and e["regions"]["ring"]["median"] == 100 and e["regions"]["far_field"]["median"] == 100
    c = e["contrast_vs_ring"]
    assert c["median_difference"] == 100 and c["mean_difference"] == 100 and c["ratio_of_medians"] == 2.0
    assert c["auc_inside_greater"] == 1.0 and c["separation"] == 1.0 and c["direction"] == "inside_higher"
    assert c["cohens_d"] is None and c["robust_effect_mad_units"] is None  # zero spread: undefined, not inf
    lower = analyze_signal({"flair": flat(SHAPE, M, 50, 100)}, M, AFF)["modalities"]["flair"]["contrast_vs_ring"]
    assert lower["direction"] == "inside_lower" and lower["auc_inside_greater"] == 0.0 and lower["median_difference"] == -50


def test_distribution_statistics_known_values():
    v = flat(SHAPE, M, 100, 100)
    idx = np.argwhere(M)
    v[tuple(idx.T)] = np.arange(1, len(idx) + 1, dtype=np.float32)  # inside = 1..1000
    s = analyze_signal({"flair": v}, M, AFF)["modalities"]["flair"]["regions"]["inside"]
    n = len(idx)
    assert s["n"] == n and s["mean"] == pytest.approx((n + 1) / 2) and s["median"] == pytest.approx((n + 1) / 2)
    assert s["std"] == pytest.approx(np.arange(1, n + 1).std(ddof=1)) and s["min"] == 1 and s["max"] == n
    assert s["percentiles"]["25"] == pytest.approx(np.percentile(np.arange(1, n + 1), 25))


def test_robust_effect_uses_normal_consistent_mad_scale():
    """(median_in - median_ring) / (1.4826 * MAD_ring) against hand-computed values."""
    rng = np.random.default_rng(5)
    v = rng.normal(100, 10, SHAPE).astype(np.float32)
    v[M > 0] += 30.0
    r = analyze_signal({"flair": v}, M, AFF)["modalities"]["flair"]
    ring_vals = v[(M == 0) & (v > 0)]
    c = r["contrast_vs_ring"]
    from scipy import ndimage
    d = ndimage.distance_transform_edt(M == 0, sampling=(1, 1, 2.5))
    ring = v[(M == 0) & (d <= 5.0) & (v > 0)]
    mad = np.median(np.abs(ring - np.median(ring)))
    expected = (np.median(v[M > 0]) - np.median(ring)) / (1.4826 * mad)
    assert c["robust_effect_mad_units"] == pytest.approx(expected, rel=1e-3)


def test_auc_symmetric_distributions_gives_zero_separation_and_concern():
    rng = np.random.default_rng(0)
    v = rng.normal(100, 10, SHAPE).astype(np.float32)  # same distribution everywhere
    r = analyze_signal({"flair": v, "t1ce": v.copy(), "t2": v.copy()}, M, AFF)
    for e in r["modalities"].values():
        assert e["contrast_vs_ring"]["separation"] < 0.1
    assert "low_separation_all_modalities" in codes(r)
    assert obs(r, "low_separation_all_modalities")["thresholds"]["low_separation_below"]["provisional"] is True


def test_auc_matches_bruteforce_pair_counting():
    rng = np.random.default_rng(3)
    v = rng.integers(1, 6, SHAPE).astype(np.float32)  # many ties on purpose
    v[M > 0] = rng.integers(2, 8, int(M.sum()))
    c = analyze_signal({"flair": v}, M, AFF, SignalConfig(ring_mm=3.0))["modalities"]["flair"]["contrast_vs_ring"]
    from tumorguard.signal import analyze_signal as _a  # noqa: F401
    sp = np.array([1, 1, 2.5]); d = cKDTree(np.argwhere(M) * sp).query(np.argwhere(M == 0) * sp)[0]
    ring = v[tuple(np.argwhere(M == 0)[d <= 3.0].T)]
    x = v[M > 0]
    gt = (x[:, None] > ring[None, :]).mean(); eq = (x[:, None] == ring[None, :]).mean()
    assert c["auc_inside_greater"] == pytest.approx(gt + 0.5 * eq)


def test_multi_modality_independent_and_disagreement_flag():
    r = analyze_signal({"flair": flat(SHAPE, M, 200, 100), "t1ce": flat(SHAPE, M, 100, 100) + np.random.default_rng(1).normal(0, 1, SHAPE).astype(np.float32),
                        "t2": flat(SHAPE, M, 40, 100)}, M, AFF)
    assert r["modalities"]["flair"]["contrast_vs_ring"]["direction"] == "inside_higher"
    assert r["modalities"]["t2"]["contrast_vs_ring"]["direction"] == "inside_lower"
    assert r["modalities"]["t1ce"]["contrast_vs_ring"]["separation"] < 0.2
    assert "flair_t2_direction_disagreement" in codes(r) and "low_separation_all_modalities" not in codes(r)
    same = analyze_signal({"flair": flat(SHAPE, M, 200, 100), "t2": flat(SHAPE, M, 190, 100)}, M, AFF)
    assert "flair_t2_direction_disagreement" not in codes(same)


# ----------------------------------------------------------------- data integrity / invalid inputs
def test_inputs_are_never_modified():
    v = flat(SHAPE, M, 200, 100); v[0, 0, 0] = np.nan
    mask = M.copy()
    before = (hashlib.sha256(v.tobytes()).hexdigest(), hashlib.sha256(mask.tobytes()).hexdigest())
    v.setflags(write=False); mask.setflags(write=False)
    analyze_signal({"flair": v}, mask, AFF, available=np.ones(SHAPE, np.uint8))
    assert (hashlib.sha256(v.tobytes()).hexdigest(), hashlib.sha256(mask.tobytes()).hexdigest()) == before


def test_missing_modalities_reported_and_no_modality_rejected():
    r = analyze_signal({"flair": flat(SHAPE, M, 200, 100)}, M, AFF)
    assert r["input"]["modalities_missing"] == ["t1ce", "t2"] and obs(r, "modality_missing")["evidence"]["missing"] == ["t1ce", "t2"]
    assert obs(r, "modality_missing")["category"] == UNAVAILABLE
    err(lambda: analyze_signal({}, M, AFF), "no_modalities")


def test_shape_affine_orientation_mismatch_rejected_not_resampled():
    v = flat(SHAPE, M, 200, 100)
    err(lambda: analyze_signal({"flair": v[:, :, :-1]}, M, AFF), "shape_mismatch")
    err(lambda: analyze_signal({"flair": v}, M, AFF, modality_affines={"flair": diag((1, 1, 2.6))}), "affine_mismatch")
    err(lambda: analyze_signal({"flair": v}, M, AFF, modality_affines={"flair": diag((1, 1, 2.5), (0.5, 0, 0))}), "affine_mismatch")
    flipped = diag((-1, 1, 2.5)); flipped[0, 3] = 39
    err(lambda: analyze_signal({"flair": v}, M, AFF, modality_affines={"flair": flipped}), "orientation_mismatch")
    err(lambda: analyze_signal({"flair": v}, M, AFF, modality_affines={"flair": np.eye(3)}), "invalid_affine")
    ok = analyze_signal({"flair": v}, M, AFF, modality_affines={"flair": AFF + 1e-6})
    assert "affines and orientation equal" in ok["input"]["spatial_compatibility"]


def test_invalid_affine_mask_and_types():
    v = flat(SHAPE, M, 200, 100)
    bad = AFF.copy(); bad[0, 0] = np.nan
    err(lambda: analyze_signal({"flair": v}, M, bad), "invalid_affine")
    err(lambda: analyze_signal({"flair": v}, M, diag((1, 1, 0))), "bad_voxel_spacing")
    nb = M.copy(); nb[0, 0, 0] = 3
    err(lambda: analyze_signal({"flair": v}, nb, AFF), "non_binary_mask")
    err(lambda: analyze_signal({"flair": v}, M[0], AFF), "bad_dimensions")
    err(lambda: analyze_signal({"flair": [[1]]}, M, AFF), "bad_volume_type")
    err(lambda: analyze_signal({"flair": v.astype(str)}, M, AFF), "bad_volume_type")
    err(lambda: analyze_signal({"flair": v}, M, AFF, available=np.ones((2, 2, 2))), "bad_available_shape")


def test_nan_and_inf_excluded_and_reported_without_changing_data():
    v = flat(SHAPE, M, 200, 100)
    v[14, 14, 10] = np.nan; v[15, 15, 10] = np.inf; v[0, 0, 0] = -np.inf; v[30, 30, 20] = np.nan
    ref = v.copy()
    r = analyze_signal({"flair": v}, M, AFF)
    e = r["modalities"]["flair"]
    assert e["validity"]["n_nan"] == 2 and e["validity"]["n_inf"] == 2
    assert e["regions"]["inside"]["n"] == int(M.sum()) - 2 and e["n_nonfinite_excluded_in_mask"] == 2
    assert e["regions"]["inside"]["median"] == 200 and e["regions"]["inside"]["max"] == 200  # inf never leaks into statistics
    assert "nonfinite_values" in codes(r) and np.array_equal(v, ref, equal_nan=True)


def test_all_zero_constant_and_all_nan_modalities_are_unusable_not_crashes():
    z = np.zeros(SHAPE, np.float32); c = np.full(SHAPE, 7.0, np.float32); n = np.full(SHAPE, np.nan, np.float32)
    r = analyze_signal({"flair": z, "t1ce": c, "t2": n}, M, AFF)
    assert [r["modalities"][m]["status"] for m in ("flair", "t1ce", "t2")] == ["unable_to_assess"] * 3
    reasons = {m: r["modalities"][m]["reason"] for m in r["modalities"]}
    assert reasons == {"flair": "all-zero volume", "t1ce": "constant volume", "t2": "no finite voxels"}
    assert sum(o["code"] == "modality_unusable" for o in r["observations"]) == 3
    json.dumps(r)


def test_empty_mask_not_an_error():
    r = analyze_signal({"flair": flat(SHAPE, M, 200, 100)}, np.zeros(SHAPE, np.uint8), AFF)
    assert r["status"] == "empty_mask" and obs(r, "empty_mask")["category"] == UNAVAILABLE and r["modalities"] == {}


def test_small_samples_flagged():
    tiny = cube(SHAPE, (10, 10, 10), (13, 13, 12))  # 18 voxels < 50
    r = analyze_signal({"flair": flat(SHAPE, tiny, 200, 100)}, tiny, AFF)
    assert "insufficient_samples" in codes(r) and r["modalities"]["flair"]["sample_size_warnings"]
    assert "signal_separation_summary" not in codes(r)  # unreliable contrast is not summarised as evidence
    # ring starved: mask fills the tissue region
    full = np.ones(SHAPE, np.uint8)
    r2 = analyze_signal({"flair": np.full(SHAPE, 5.0, np.float32) * (1 + np.arange(SHAPE[0])[:, None, None])}, full, AFF)
    assert r2["modalities"]["flair"]["regions"]["ring"]["n"] == 0 and r2["modalities"]["flair"]["contrast_vs_ring"] is None


def test_mask_in_signal_void_flag():
    v = flat(SHAPE, M, 200, 100)
    v[12:22, 12:22, 8:12] = 0  # the mask has 10x10x8 = 800 voxels; half of them (400) have no signal
    r = analyze_signal({"flair": v}, M, AFF)
    o = obs(r, "mask_in_signal_void")
    assert o["evidence"]["fraction_of_mask"] == pytest.approx(0.5) and o["evidence"]["voxels"] == 400
    assert r["modalities"]["flair"]["regions"]["inside"]["n"] == 400  # void voxels are not part of the intensity statistics
    assert "mask_in_signal_void" not in codes(analyze_signal({"flair": flat(SHAPE, M, 200, 100)}, M, AFF))


def test_available_restricts_every_region():
    avail = np.zeros(SHAPE, np.uint8); avail[:, :, 4:20] = 1
    wide = SignalConfig(ring_mm=13.0)  # reaches z=3 (12.5 mm below the mask at z=8), outside the available slices 4..19
    full = analyze_signal({"flair": flat(SHAPE, M, 200, 100)}, M, AFF, wide)["modalities"]["flair"]["regions"]
    part = analyze_signal({"flair": flat(SHAPE, M, 200, 100)}, M, AFF, wide, available=avail)["modalities"]["flair"]["regions"]
    assert part["ring"]["n"] < full["ring"]["n"] and part["far_field"]["n"] < full["far_field"]["n"]
    assert part["inside"]["n"] == int(M.sum())  # the mask lies entirely inside available slices


# ----------------------------------------------------------------- orientation / affine consistency
def test_results_equivariant_under_axis_flip_and_permutation():
    rng = np.random.default_rng(5)
    v = rng.normal(100, 8, SHAPE).astype(np.float32); v[M > 0] += 25 * (np.broadcast_to(np.arange(SHAPE[0])[:, None, None], SHAPE)[M > 0] / 40 + 1)
    A = diag((1.0, 1.5, 2.5), (3, 4, 5))
    base = analyze_signal({"flair": v}, M, A)["modalities"]["flair"]
    v2, m2 = np.flip(np.transpose(v, (2, 0, 1)), 1), np.flip(np.transpose(M, (2, 0, 1)), 1)
    P = np.zeros((4, 4)); P[3, 3] = 1
    for new_ax, old_ax in enumerate((2, 0, 1)):
        P[old_ax, new_ax] = 1
    F = np.eye(4); F[1, 1] = -1; F[1, 3] = m2.shape[1] - 1
    moved = analyze_signal({"flair": np.ascontiguousarray(v2)}, np.ascontiguousarray(m2), A @ P @ F)["modalities"]["flair"]
    for reg in ("inside", "ring", "far_field"):
        for k in ("n", "mean", "median", "std"):
            assert moved["regions"][reg][k] == pytest.approx(base["regions"][reg][k]), (reg, k)
    for k in ("auc_inside_greater", "median_difference", "cohens_d"):
        assert moved["contrast_vs_ring"][k] == pytest.approx(base["contrast_vs_ring"][k])


# ----------------------------------------------------------------- config, determinism, wording, performance
def test_config_validation_and_thresholds_documented():
    err(lambda: SignalConfig(ring_mm=0).validate(), "bad_signal_config")
    err(lambda: SignalConfig.from_dict({"nope": 1}), "bad_signal_config")
    err(lambda: SignalConfig.from_dict({"ring_mm": "x"}), "bad_signal_config")
    err(lambda: SignalConfig(low_separation_below=2).validate(), "bad_signal_config")
    assert SignalConfig.from_dict({"ring_mm": 3, "min_region_voxels": 10}).min_region_voxels == 10
    t = analyze_signal({"flair": flat(SHAPE, M, 200, 100)}, M, AFF)["thresholds"]
    assert all(x["provisional"] is True and x["clinically_validated"] is False and x["meaning"] for x in t.values())


def test_ring_width_changes_ring_size():
    a = analyze_signal({"flair": flat(SHAPE, M, 200, 100)}, M, AFF, SignalConfig(ring_mm=2.0))["modalities"]["flair"]["regions"]["ring"]["n"]
    b = analyze_signal({"flair": flat(SHAPE, M, 200, 100)}, M, AFF, SignalConfig(ring_mm=6.0))["modalities"]["flair"]["regions"]["ring"]["n"]
    assert b > a


def test_deterministic_and_subsampling_is_reproducible_and_close():
    rng = np.random.default_rng(2)
    v = rng.normal(100, 10, SHAPE).astype(np.float32); v[M > 0] += 6
    cfg = SignalConfig(max_rank_samples=300)
    a = analyze_signal({"flair": v}, M, AFF, cfg); b = analyze_signal({"flair": v}, M, AFF, cfg)
    a.pop("timing_s"); b.pop("timing_s")
    assert a == b and a["modalities"]["flair"]["contrast_vs_ring"]["auc_subsampled"] is True
    full = analyze_signal({"flair": v}, M, AFF)["modalities"]["flair"]["contrast_vs_ring"]
    assert full["auc_subsampled"] is False
    assert abs(a["modalities"]["flair"]["contrast_vs_ring"]["auc_inside_greater"] - full["auc_inside_greater"]) < 0.06


def test_report_is_json_native_measured_not_interpreted_and_makes_no_clinical_claims():
    rng = np.random.default_rng(4)
    v = rng.normal(100, 10, SHAPE).astype(np.float32); v[M > 0] += 30
    r = analyze_signal({"flair": v, "t1ce": v.copy(), "t2": v.copy()}, M, AFF)
    assert json.loads(json.dumps(r)) == r
    text = json.dumps({"obs": r["observations"], "mods": r["modalities"]}).lower()
    for banned in ("who ", "grade", "malignan", "benign", "glioma", "necrosis", "edema", "oedema", "treatment", "diagnos"):
        assert banned not in text, banned
    assert any("not validated on real mri" in x.lower() for x in r["limitations"])
    assert any("relative and acquisition-dependent" in x for x in r["limitations"])


def test_performance_full_size_volume():
    shape = (240, 240, 155)
    g = np.indices(shape).astype(np.float32)
    m = ((((g[0] - 120) / 35) ** 2 + ((g[1] - 110) / 30) ** 2 + ((g[2] - 77) / 25) ** 2) <= 1).astype(np.uint8)
    del g
    rng = np.random.default_rng(0)
    vols = {k: (np.full(shape, 100.0, np.float32) + rng.normal(0, 5, shape).astype(np.float32) + 30 * m) for k in ("flair", "t1ce", "t2")}
    t0 = time.perf_counter()
    r = analyze_signal(vols, m, diag())
    dt = time.perf_counter() - t0
    print(f"\n[perf] signal 3 modalities {shape} mask_voxels={int(m.sum())}: {dt:.2f}s")
    assert dt < 30 and r["modalities"]["flair"]["regions"]["inside"]["n"] == int(m.sum())
