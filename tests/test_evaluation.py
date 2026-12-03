"""Ground-truth evaluation tests (analytic masks). Per-case descriptive metrics only."""
import json

import numpy as np
import pytest

from tumorguard.errors import InputValidationError
from tumorguard.evaluation import EvaluationConfig, evaluate_against_ground_truth, surface_distances

SHAPE = (50, 40, 24)


def diag(z=(1, 1, 1)):
    return np.diag([*z, 1.0])


def cube(lo, hi):
    m = np.zeros(SHAPE, np.uint8); m[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = 1; return m


def err(fn, code):
    with pytest.raises(InputValidationError) as e:
        fn()
    assert code in [i.code for i in e.value.issues], [i.code for i in e.value.issues]


P = cube((10, 10, 6), (20, 20, 14))      # 10x10x8 = 800
G = cube((13, 10, 6), (23, 20, 14))      # shifted by 3 in x: overlap 7x10x8 = 560


def test_overlap_metrics_exact():
    r = evaluate_against_ground_truth(P, G, diag((1, 1, 2.5)))
    o = r["overlap"]
    assert (o["true_positive_voxels"], o["false_positive_voxels"], o["false_negative_voxels"]) == (560, 240, 240)
    assert o["dice"] == pytest.approx(2 * 560 / 1600) and o["iou"] == pytest.approx(560 / 1040)
    assert o["precision"] == pytest.approx(0.7) and o["recall"] == pytest.approx(0.7)
    v = r["volume"]
    assert v["prediction_mm3"] == 800 * 2.5 and v["ground_truth_mm3"] == 800 * 2.5 and v["difference_mm3"] == 0 and v["relative_difference"] == 0


def test_volume_difference_and_anisotropy():
    big = cube((10, 10, 6), (20, 20, 20))  # 1400 voxels
    v = evaluate_against_ground_truth(big, P, diag((0.5, 0.5, 3.0)))["volume"]
    assert v["difference_mm3"] == pytest.approx(600 * 0.75) and v["relative_difference"] == pytest.approx(600 / 800)


def test_surface_distance_exact_for_shifted_cubes():
    s = evaluate_against_ground_truth(P, G, diag((2.0, 1.0, 1.0)))["surface"]
    assert s["hausdorff_mm"] == pytest.approx(6.0)  # shift of 3 voxels x 2 mm
    assert 0 < s["assd_mm"] < s["hd95_mm"] <= 6.0
    same = evaluate_against_ground_truth(P, P, diag())
    assert same["surface"]["hausdorff_mm"] == 0.0 and same["overlap"]["dice"] == 1.0
    assert surface_distances(P > 0, G > 0, np.array([2.0, 1.0, 1.0]))["hausdorff_mm"] == pytest.approx(
        surface_distances(G > 0, P > 0, np.array([2.0, 1.0, 1.0]))["hausdorff_mm"])  # symmetric


def test_empty_masks_are_not_scored_as_perfect():
    z = np.zeros(SHAPE, np.uint8)
    both = evaluate_against_ground_truth(z, z, diag())
    assert both["overlap"]["dice"] is None and both["overlap"]["iou"] is None and both["surface"] is None
    one = evaluate_against_ground_truth(z, G, diag())
    assert one["overlap"]["dice"] == 0.0 and one["overlap"]["recall"] == 0.0 and one["overlap"]["precision"] is None
    assert one["volume"]["relative_difference"] == -1.0
    other = evaluate_against_ground_truth(P, z, diag())
    assert other["volume"]["relative_difference"] is None and other["overlap"]["recall"] is None


def test_multilabel_ground_truth_requires_explicit_binarisation():
    gt = G.copy(); gt[G > 0] = 2; gt[14:16, 12:14, 8:10] = 4; gt[18, 15, 10] = 1
    err(lambda: evaluate_against_ground_truth(P, gt, diag()), "non_binary_mask")
    r = evaluate_against_ground_truth(P, gt, diag(), gt_binarize_positive=True)
    assert r["overlap"]["dice"] == pytest.approx(2 * 560 / 1600) and r["input"]["ground_truth_binarised_label_gt_0"] is True
    nan = gt.astype(np.float32); nan[0, 0, 0] = np.nan
    err(lambda: evaluate_against_ground_truth(P, nan, diag(), gt_binarize_positive=True), "non_finite_values")


def test_grid_mismatch_rejected_not_resampled():
    err(lambda: evaluate_against_ground_truth(P, G[:, :, :-1], diag()), "shape_mismatch")
    err(lambda: evaluate_against_ground_truth(P, G, diag(), gt_affine=diag((1, 1, 2))), "affine_mismatch")
    flip = diag(); flip[0, 0] = -1; flip[0, 3] = SHAPE[0] - 1
    err(lambda: evaluate_against_ground_truth(P, G, diag(), gt_affine=flip), "orientation_mismatch")
    err(lambda: evaluate_against_ground_truth(P, G, diag(), gt_affine=np.eye(3)), "invalid_affine")
    err(lambda: evaluate_against_ground_truth(P, G, np.eye(3)), "invalid_affine")
    err(lambda: evaluate_against_ground_truth(P, G, diag(), available=np.ones((2, 2, 2))), "bad_available_shape")
    err(lambda: EvaluationConfig(roi_mm=0).validate(), "bad_evaluation_config")


def test_available_restricts_evaluation():
    av = np.zeros(SHAPE, np.uint8); av[:, :, :10] = 1
    r = evaluate_against_ground_truth(P, G, diag(), available=av)
    assert r["input"]["prediction_voxels_outside_processed_slices"] == 10 * 10 * 4
    assert r["overlap"]["true_positive_voxels"] == 7 * 10 * 4


def test_uncertainty_vs_error_auroc_extremes_and_variance_form():
    T = 10
    err_mask = (P ^ G) > 0
    var_hi = np.full(SHAPE, 0.001, np.float32); var_hi[err_mask] = 0.05      # variance marks errors perfectly
    r = evaluate_against_ground_truth(P, G, diag(), mc_variance_unbiased=var_hi, num_passes=T)
    u = r["uncertainty_vs_error"]
    assert u["auroc_variance_detects_error"] == 1.0
    assert u["mean_variance_at_error_voxels"] == pytest.approx(0.05 * 0.9) and u["mean_variance_at_correct_voxels"] == pytest.approx(0.001 * 0.9)
    assert u["mean_variance_at_false_positive_voxels"] == pytest.approx(0.05 * 0.9) and u["error_voxels"] == 480
    flat = evaluate_against_ground_truth(P, G, diag(), mc_variance_unbiased=np.full(SHAPE, 0.02, np.float32), num_passes=T)
    assert flat["uncertainty_vs_error"]["auroc_variance_detects_error"] == pytest.approx(0.5)
    err(lambda: evaluate_against_ground_truth(P, G, diag(), mc_variance_unbiased=var_hi), "bad_num_passes")
    err(lambda: evaluate_against_ground_truth(P, G, diag(), mc_variance_unbiased=var_hi[:, :, :-1], num_passes=T), "shape_mismatch")


def test_probability_agreement_is_descriptive_not_calibration():
    perfect = (G > 0).astype(np.float32)
    r = evaluate_against_ground_truth(P, G, diag(), mc_mean_probability=perfect)
    a = r["probability_agreement"]
    assert a["all_processed_voxels"]["brier"] == 0.0 and a["all_processed_voxels"]["ece_descriptive"] == 0.0
    assert sum(b["n"] for b in a["all_processed_voxels"]["reliability_bins"]) == a["all_processed_voxels"]["n"] == 50 * 40 * 24
    const = evaluate_against_ground_truth(P, G, diag(), mc_mean_probability=np.full(SHAPE, 0.5, np.float32))
    assert const["probability_agreement"]["all_processed_voxels"]["brier"] == pytest.approx(0.25)
    assert "NOT a calibration" in a["note"] and "not a calibration" in r["disclaimer"].lower()


def test_report_is_json_native_and_makes_no_clinical_claims():
    r = evaluate_against_ground_truth(P, G, diag(), mc_variance_unbiased=np.full(SHAPE, 0.02, np.float32), num_passes=10,
                                      mc_mean_probability=np.full(SHAPE, 0.3, np.float32))
    assert json.loads(json.dumps(r)) == r
    assert any("Not a clinical performance claim" in x for x in r["limitations"])
    assert "single case" in " ".join(r["limitations"]).lower()


def test_inputs_not_modified():
    p, g = P.copy(), G.copy(); p.setflags(write=False); g.setflags(write=False)
    evaluate_against_ground_truth(p, g, diag())


def test_hd95_equals_95th_percentile_of_pooled_bruteforce_distances():
    """Independent reference: cKDTree distances between surface voxels (mm), pooled in both directions."""
    from scipy.spatial import cKDTree
    from tumorguard.evaluation import _surface
    rng = np.random.default_rng(1)
    ii = np.indices(SHAPE).astype(float)
    p = ((ii[0] - 25) ** 2 / 100 + (ii[1] - 20) ** 2 / 100 + (ii[2] - 12) ** 2 / 25) < 1       # ellipsoids give a continuous
    g = ((ii[0] - 28) ** 2 / 64 + (ii[1] - 22) ** 2 / 144 + (ii[2] - 12) ** 2 / 16) < 1         # spread of surface distances
    sp = np.array([2.0, 1.0, 1.5])
    pts = lambda m: np.argwhere(_surface(m)) * sp
    a, b = pts(p), pts(g)
    both = np.concatenate([cKDTree(b).query(a)[0], cKDTree(a).query(b)[0]])
    got = surface_distances(p, g, sp)
    assert got["hd95_mm"] == pytest.approx(np.percentile(both, 95), rel=1e-9)
    assert got["hausdorff_mm"] == pytest.approx(both.max()) and got["assd_mm"] == pytest.approx(both.mean())
    assert got["hd95_mm"] != pytest.approx(np.percentile(both, 90)) and got["hd95_mm"] < got["hausdorff_mm"]
