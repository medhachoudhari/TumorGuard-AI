"""Phase E inference-time uncertainty tests (analytic maps + the real MC Dropout code path with a stub network).
They verify the arithmetic and plumbing, not that MC variance predicts error."""
import hashlib
import json

import numpy as np
import pytest
import torch
from scipy.spatial import cKDTree

from phantom import StubModel
from tumorguard.errors import InputValidationError
from tumorguard.mc_dropout import run_mc_dropout
from tumorguard.uncertainty import (CONCERN, OBSERVED, UNAVAILABLE, UncertaintyConfig, analyze_uncertainty, dice,
                                    population_variance, stability_analysis)

SHAPE = (40, 40, 24)


def diag(z=(1, 1, 1), t=(0, 0, 0)):
    a = np.diag([*z, 1.0]); a[:3, 3] = t
    return a


def cube(lo, hi, shape=SHAPE):
    m = np.zeros(shape, np.uint8); m[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = 1; return m


M = cube((12, 12, 8), (24, 24, 16))
AFF = diag((1, 1, 2.5))


def err(fn, code):
    with pytest.raises(InputValidationError) as e:
        fn()
    assert code in [i.code for i in e.value.issues], [i.code for i in e.value.issues]


def codes(r):
    return {o["code"] for o in r["observations"]}


def obs(r, c):
    return next(o for o in r["observations"] if o["code"] == c)


def maps(prob=0.9, var_unb=0.01):
    return np.full(SHAPE, prob, np.float32), np.full(SHAPE, var_unb, np.float32)


# ------------------------------------------------------------------ formulas
def test_population_variance_conversion_exact_for_known_passes():
    P = np.array([[0.2, 0.4, 0.9, 0.5]]).T  # T=4 passes for one voxel
    unb = np.array([P.var(ddof=1)], np.float32)
    assert population_variance(unb, 4)[0] == pytest.approx(P.var(ddof=0)) and P.var(ddof=0) == pytest.approx(np.mean((P - P.mean()) ** 2))
    assert population_variance(np.array([0.5], np.float32), 2)[0] == pytest.approx(0.25)  # T=2 halves it
    err(lambda: population_variance(unb, 1), "bad_num_passes")


def test_formula_matches_real_mc_dropout_passes():
    """Reproduce the passes with the same seed, apply the 1/T definitions, compare with the stored unbiased maps."""
    model, x, T = StubModel().eval(), torch.randn(2, 3, 16, 16), 7
    res = run_mc_dropout(model, x, T, seed=11)
    from tumorguard.mc_dropout import enable_dropout
    enable_dropout(model)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        passes = torch.stack([torch.sigmoid(model(x)) for _ in range(T)]).double()
    model.eval()
    pbar = passes.mean(0)
    u_pop = ((passes - pbar) ** 2).mean(0)
    assert torch.allclose(pbar.float(), res.mean_prob, atol=1e-6)
    got = population_variance(res.variance.numpy(), T)
    assert np.allclose(got, u_pop.numpy(), atol=1e-6) and float(u_pop.max()) > 0  # genuinely stochastic


# ------------------------------------------------------------------ regions (brute-force distance reference)
@pytest.mark.parametrize("spacing", [(1, 1, 1), (1, 1, 2.5), (0.5, 2.0, 3.0)])
def test_region_sizes_match_bruteforce_distances(spacing):
    w = 2.3
    sp = np.array(spacing, float)
    pts = np.argwhere(M)
    outside_tree = cKDTree(np.argwhere(M == 0) * sp)
    d_in = outside_tree.query(pts * sp)[0]  # inside voxel -> nearest outside voxel
    d_out = cKDTree(pts * sp).query(np.argwhere(M == 0) * sp)[0]
    exp = {"inner_band": int((d_in <= w).sum()), "core": int((d_in > w).sum()), "outer_band": int((d_out <= w).sum())}
    mean, var = maps()
    r = analyze_uncertainty(M, diag(spacing), mean, var, 10, config=UncertaintyConfig(boundary_band_mm=w))
    got = r["regions"]["definition"]["sizes_voxels"]
    assert got == exp
    assert r["regions"]["inside_mask"]["variance"]["n"] == int(M.sum())


def bf_core_and_band(spacing, w):
    """Independent brute-force split of the mask into core / inner band (voxel index arrays)."""
    sp = np.array(spacing, float)
    pts = np.argwhere(M)
    d_in = cKDTree(np.argwhere(M == 0) * sp).query(pts * sp)[0]
    return pts[d_in > w], pts[d_in <= w]


def test_region_means_are_exact_and_use_population_variance():
    T, w = 10, 1.5
    core, band = bf_core_and_band((1, 1, 2.5), w)
    var = np.full(SHAPE, 0.001, np.float32)
    mean = np.full(SHAPE, 0.02, np.float32)
    var[tuple(core.T)] = 0.02; mean[tuple(core.T)] = 0.95
    r = analyze_uncertainty(M, AFF, mean, var, T, config=UncertaintyConfig(boundary_band_mm=w))
    f = (T - 1) / T
    c = r["regions"]["core"]
    assert c["variance"]["n"] == len(core) > 0 and c["variance"]["mean"] == pytest.approx(0.02 * f)
    assert c["mean_probability"]["mean"] == pytest.approx(0.95)
    assert r["regions"]["inner_boundary_band"]["variance"]["mean"] == pytest.approx(0.001 * f)
    assert r["regions"]["far_field"]["variance"]["mean"] == pytest.approx(0.001 * f)
    assert r["definitions"]["conversion_factor_applied"] == pytest.approx(f)
    o = obs(r, "uncertainty_summary")["evidence"]
    assert o["mean_variance_far_field"] == pytest.approx(0.001 * f) and o["mean_variance_core"] == pytest.approx(0.02 * f)


def test_boundary_to_core_ratio():
    w = 1.5
    core, band = bf_core_and_band((1, 1, 2.5), w)
    var = np.full(SHAPE, 0.002, np.float32)
    var[tuple(band.T)] = 0.010          # inner band 5x the core
    mean, _ = maps()
    r = analyze_uncertainty(M, AFF, mean, var, 10, config=UncertaintyConfig(boundary_band_mm=w))
    f = 0.9
    assert r["regions"]["core"]["variance"]["mean"] == pytest.approx(0.002 * f)
    assert r["regions"]["inner_boundary_band"]["variance"]["mean"] == pytest.approx(0.010 * f)
    union = r["regions"]["boundary_band_union"]["variance"]["mean"]  # inner band (0.010) + outer band (0.002)
    assert r["boundary_vs_core"]["mean_variance_boundary_band_over_core"] == pytest.approx(union / (0.002 * f))
    assert 1.0 < r["boundary_vs_core"]["mean_variance_boundary_band_over_core"] < 5.0


def test_indecisive_fraction_and_observation():
    mean = np.full(SHAPE, 0.97, np.float32)
    mean[M > 0] = 0.95
    half = np.argwhere(M)[: int(M.sum()) // 2]
    mean[tuple(half.T)] = 0.55  # indecisive (|0.55-0.5| < 0.2)
    _, var = maps()
    r = analyze_uncertainty(M, AFF, mean, var, 10)
    assert r["decisiveness"]["indecisive_fraction_of_mask"] == pytest.approx(0.5)
    o = obs(r, "high_indecisive_fraction")
    assert o["category"] == CONCERN and o["thresholds"]["indecisive_fraction_above"]["provisional"] is True
    mean2 = np.full(SHAPE, 0.97, np.float32)
    assert "high_indecisive_fraction" not in codes(analyze_uncertainty(M, AFF, mean2, var, 10))


def test_deterministic_vs_mc_mask_comparison_exact():
    det = np.full(SHAPE, 0.01, np.float32); det[M > 0] = 0.9
    mc = det.copy()
    flipped = np.argwhere(M)[:200]
    mc[tuple(flipped.T)] = 0.4  # these 200 voxels leave the MC mask
    var = np.full(SHAPE, 0.001, np.float32); var[tuple(flipped.T)] = 0.04
    r = analyze_uncertainty(M, AFF, mc, var, 10, deterministic_probability=det)
    c = r["deterministic_vs_mc_mask"]
    n = int(M.sum())
    assert c["voxels_changed"] == 200 and c["voxels_deterministic"] == n and c["voxels_mc_mean"] == n - 200
    assert c["dice_deterministic_vs_mc_mean_mask"] == pytest.approx(2 * (n - 200) / (n + n - 200))
    assert c["mean_variance_at_changed_voxels"] == pytest.approx(0.04 * 0.9)
    assert c["mean_variance_at_unchanged_mask_voxels"] == pytest.approx(0.001 * 0.9)
    assert c["dice_deterministic_vs_mc_mean_mask"] > 0.9 and "det_mc_disagreement" not in codes(r)  # 0.9375: above the provisional 0.9
    big = mc.copy(); big[M > 0] = 0.3
    assert "det_mc_disagreement" in codes(analyze_uncertainty(M, AFF, big, var, 10, deterministic_probability=det))
    assert "deterministic_comparison_unavailable" in codes(analyze_uncertainty(M, AFF, mc, var, 10))


def test_few_passes_flagged():
    mean, var = maps()
    r = analyze_uncertainty(M, AFF, mean, var, 3)
    assert obs(r, "few_passes")["evidence"]["num_passes"] == 3 and "few_passes" not in codes(analyze_uncertainty(M, AFF, mean, var, 10))


# ------------------------------------------------------------------ validity, NaN, availability, empties
def test_unprocessed_slices_nan_are_excluded():
    mean, var = maps()
    avail = np.ones(SHAPE, np.uint8); avail[:, :, 12:] = 0
    mean[:, :, 12:] = np.nan; var[:, :, 12:] = np.nan
    r = analyze_uncertainty(M, AFF, mean, var, 10, available=avail)
    assert r["input"]["mask_voxels"] == int(M[:, :, :12].sum()) and r["input"]["mask_voxels_outside_valid_slices"] == int(M[:, :, 12:].sum())
    assert r["input"]["valid_voxels"] == 40 * 40 * 12
    assert all(np.isfinite(v) for v in (r["regions"]["inside_mask"]["variance"]["mean"],))


def test_empty_mask_and_no_valid_voxels_are_reported_not_errors():
    mean, var = maps()
    r = analyze_uncertainty(np.zeros(SHAPE, np.uint8), AFF, mean, var, 10)
    assert r["status"] == "empty_mask" and obs(r, "empty_mask")["category"] == UNAVAILABLE and "all_valid_voxels" in r["regions"]
    nanm = np.full(SHAPE, np.nan, np.float32)
    r2 = analyze_uncertainty(M, AFF, nanm, nanm.copy(), 10)
    assert r2["status"] == "no_valid_voxels" and "no_valid_voxels" in codes(r2)


def test_invalid_inputs_rejected():
    mean, var = maps()
    err(lambda: analyze_uncertainty(M, AFF, mean, var, 1), "bad_num_passes")
    err(lambda: analyze_uncertainty(M, AFF, mean, var, True), "bad_num_passes")
    err(lambda: analyze_uncertainty(M, AFF, mean, var, 2.5), "bad_num_passes")
    err(lambda: analyze_uncertainty(M, AFF, mean[:, :, :-1], var, 10), "shape_mismatch")
    err(lambda: analyze_uncertainty(M, AFF, mean, var.astype(int), 10), "bad_map_type")
    err(lambda: analyze_uncertainty(M, AFF, mean + 0.2, var, 10), "invalid_probability_range")
    err(lambda: analyze_uncertainty(M, AFF, mean, var - 0.5, 10), "invalid_probability_range")
    err(lambda: analyze_uncertainty(M, np.eye(3), mean, var, 10), "invalid_affine")
    nb = M.copy(); nb[0, 0, 0] = 2
    err(lambda: analyze_uncertainty(nb, AFF, mean, var, 10), "non_binary_mask")
    err(lambda: analyze_uncertainty(M, AFF, mean, var, 10, available=np.ones((2, 2, 2))), "bad_available_shape")
    err(lambda: analyze_uncertainty(M, AFF, mean, var, 10, deterministic_probability=mean[:, :, :-1]), "shape_mismatch")
    err(lambda: UncertaintyConfig(decision_halfwidth=0.9).validate(), "bad_uncertainty_config")
    err(lambda: UncertaintyConfig.from_dict({"zzz": 1}), "bad_uncertainty_config")


def test_inputs_never_modified_json_native_deterministic():
    rng = np.random.default_rng(0)
    mean = rng.uniform(0.05, 0.95, SHAPE).astype(np.float32); var = rng.uniform(0, 0.2, SHAPE).astype(np.float32)
    det = rng.uniform(0, 1, SHAPE).astype(np.float32)
    h = [hashlib.sha256(a.tobytes()).hexdigest() for a in (mean, var, det, M)]
    for a in (mean, var, det, M):
        a.setflags(write=False)
    a = analyze_uncertainty(M, AFF, mean, var, 10, deterministic_probability=det, run_info={"seed": 1, "batch_size": 4})
    b = analyze_uncertainty(M, AFF, mean, var, 10, deterministic_probability=det, run_info={"seed": 1, "batch_size": 4})
    assert h == [hashlib.sha256(x.tobytes()).hexdigest() for x in (mean, var, det, M)]
    a.pop("timing_s"); b.pop("timing_s")
    assert a == b and json.loads(json.dumps(a)) == a and a["inference_configuration"] == {"seed": 1, "batch_size": 4}


def test_results_equivariant_under_flip_and_permutation():
    rng = np.random.default_rng(1)
    mean = rng.uniform(0.05, 0.95, SHAPE).astype(np.float32); var = rng.uniform(0, 0.2, SHAPE).astype(np.float32)
    A = diag((1.0, 1.5, 2.5), (3, 4, 5))
    base = analyze_uncertainty(M, A, mean, var, 8)
    tr = lambda a: np.ascontiguousarray(np.flip(np.transpose(a, (2, 0, 1)), 1))
    P = np.zeros((4, 4)); P[3, 3] = 1
    for new_ax, old_ax in enumerate((2, 0, 1)):
        P[old_ax, new_ax] = 1
    F = np.eye(4); F[1, 1] = -1; F[1, 3] = SHAPE[0] - 1
    moved = analyze_uncertainty(tr(M), A @ P @ F, tr(mean), tr(var), 8)
    for reg in ("inside_mask", "core", "inner_boundary_band", "outer_boundary_band"):
        assert moved["regions"][reg]["variance"]["mean"] == pytest.approx(base["regions"][reg]["variance"]["mean"])
        assert moved["regions"][reg]["variance"]["n"] == base["regions"][reg]["variance"]["n"]


def test_no_probability_of_error_or_reliability_claims():
    mean, var = maps()
    r = analyze_uncertainty(M, AFF, mean, var, 10)
    assert r["definitions"]["not_a_probability_of_error"] is True and r["definitions"]["calibrated"] is False
    assert all(t["calibrated"] is False and t["clinically_validated"] is False for t in r["thresholds"].values())
    assert not any(k in json.dumps(r).lower() for k in ('"reliability_score"', '"confidence_percent"', '"accuracy"'))
    txt = json.dumps(r["observations"]).lower()
    for banned in ("probability that", "is wrong", "is correct", "diagnos", "grade", "treatment"):
        assert banned not in txt, banned


# ------------------------------------------------------------------ stability across repeated runs
def run_of(box_lo, box_hi, seed, var=0.01, T=10, p=0.9):
    m = cube(box_lo, box_hi)
    mean = np.where(m > 0, p, 0.05).astype(np.float32)
    return {"seed": seed, "mc_mean_probability": mean, "mc_variance": np.full(SHAPE, var, np.float32), "num_passes": T}


def test_identical_runs_are_perfectly_stable():
    runs = [run_of((12, 12, 8), (24, 24, 16), s) for s in (1, 2, 3)]
    r = stability_analysis(runs, AFF)
    assert r["min_pairwise_dice"] == 1.0 and r["volume_cv"] == 0.0 and r["voxels_unstable"] == 0 and r["seeds"] == [1, 2, 3]
    assert "unstable_across_runs" not in codes(r) and "stability_summary" in codes(r)


def test_shifted_runs_exact_dice_volume_and_instability():
    a = run_of((12, 12, 8), (24, 24, 16), 1)   # 12x12x8 = 1152
    b = run_of((13, 12, 8), (25, 24, 16), 2)   # shifted by 1 voxel in x: overlap 11x12x8 = 1056
    r = stability_analysis([a, b], AFF)
    assert r["min_pairwise_dice"] == pytest.approx(2 * 1056 / (1152 + 1152))
    assert r["voxels_in_union"] == 1152 + 96 and r["voxels_in_all_runs"] == 1056 and r["voxels_unstable"] == 192
    assert r["volumes_mm3"] == [1152 * 2.5, 1152 * 2.5] and r["volume_cv"] == 0.0
    sd = r["between_run_std_of_mean_probability"]
    assert sd["in_unstable_voxels"] == pytest.approx(0.425) and sd["in_stable_mask_voxels"] == 0.0  # |0.9-0.05|/2 population std
    assert r["min_pairwise_dice"] < 0.95 and "unstable_across_runs" in codes(r)  # 0.917 is below the provisional 0.95


def test_instability_concern_fires_below_threshold_and_volume_cv():
    a = run_of((12, 12, 8), (24, 24, 16), 1)
    b = run_of((15, 12, 8), (27, 24, 16), 2)  # shift by 3: Dice 0.75
    r = stability_analysis([a, b], AFF)
    assert r["min_pairwise_dice"] == pytest.approx(0.75) and "unstable_across_runs" in codes(r)
    assert obs(r, "unstable_across_runs")["thresholds"]["stability_dice_below"]["provisional"] is True
    big = run_of((12, 12, 8), (30, 24, 16), 3)  # larger volume: CV above 0.10
    r2 = stability_analysis([a, a, big], AFF, UncertaintyConfig(stability_dice_below=0.1))
    assert r2["volume_cv"] > 0.1 and "unstable_across_runs" in codes(r2)


def test_uncertainty_vs_instability_relationship_reported():
    a = run_of((12, 12, 8), (24, 24, 16), 1)
    b = run_of((15, 12, 8), (27, 24, 16), 2)
    for run in (a, b):  # make variance high exactly where the runs disagree
        run["mc_variance"][12:15, 12:24, 8:16] = 0.08
        run["mc_variance"][24:27, 12:24, 8:16] = 0.08
    rel = stability_analysis([a, b], AFF)["uncertainty_vs_instability"]
    assert rel["auc_variance_detects_unstable"] == 1.0
    assert rel["mean_within_run_variance_at_unstable_voxels"] > rel["mean_within_run_variance_at_stable_mask_voxels"]


def test_stability_input_validation():
    a = run_of((12, 12, 8), (24, 24, 16), 1)
    err(lambda: stability_analysis([a], AFF), "too_few_runs")
    err(lambda: stability_analysis([a, run_of((12, 12, 8), (24, 24, 16), 2, T=5)], AFF), "inconsistent_runs")
    bad = run_of((12, 12, 8), (24, 24, 16), 2); bad["mc_variance"] = bad["mc_variance"][:, :, :-1]
    err(lambda: stability_analysis([a, bad], AFF), "shape_mismatch")
    assert "Monte-Carlo noise" in " ".join(stability_analysis([a, run_of((12, 12, 8), (24, 24, 16), 2)], AFF)["limitations"])


def test_dice_definition_for_empty_masks():
    z = np.zeros(SHAPE, bool)
    assert dice(z, z) is None and dice(z, M > 0) == 0.0 and dice(M > 0, M > 0) == 1.0
