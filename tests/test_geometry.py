"""Geometry audit tests. All phantoms are synthetic with analytically known geometry; nothing here
says anything about real-data validity or segmentation accuracy."""
import copy
import hashlib
import json
import time
import tracemalloc

import numpy as np
import pytest

from tumorguard.errors import InputValidationError
from tumorguard.geometry import CONCERN, NORMAL, UNABLE, GeometryConfig, analyze_mask


def diag(z=(1, 1, 1), t=(0, 0, 0)):
    a = np.diag([*z, 1.0]); a[:3, 3] = t
    return a


def box(shape, *ranges):
    m = np.zeros(shape, np.uint8)
    m[tuple(slice(a, b) for a, b in ranges)] = 1
    return m


def ellipsoid(shape, c, r):
    g = np.indices(shape).astype(float)
    return (sum(((g[i] - c[i]) / r[i]) ** 2 for i in range(3)) <= 1).astype(np.uint8)


def codes(rep):
    return {o["code"] for o in rep["observations"]}


def obs(rep, code):
    return next(o for o in rep["observations"] if o["code"] == code)


def strip_timing(rep):
    rep = copy.deepcopy(rep); rep.pop("timing_s"); return rep


def with_error(fn, code):
    with pytest.raises(InputValidationError) as e:
        fn()
    assert code in [i.code for i in e.value.issues], [i.code for i in e.value.issues]


# =========================================================== A. connected components
def test_two_components_counts_and_ranking():
    m = box((40, 40, 40), (2, 12), (2, 12), (2, 12)) | box((40, 40, 40), (25, 30), (25, 30), (25, 30))
    r = analyze_mask(m, diag())
    s = r["summary"]
    assert s["n_components"] == 2 and s["total_voxels"] == 1000 + 125
    assert [c["voxels"] for c in r["components"]] == [1000, 125]  # ranked by size
    assert s["largest_component_fraction"] == pytest.approx(1000 / 1125)
    assert sum(c["fraction_of_total_volume"] for c in r["components"]) == pytest.approx(1.0)


def test_connectivity_changes_component_count():
    m = box((20, 20, 20), (2, 6), (2, 6), (2, 6)) | box((20, 20, 20), (6, 10), (6, 10), (6, 10))  # touch at one corner
    assert analyze_mask(m, diag(), GeometryConfig(connectivity=26))["summary"]["n_components"] == 1
    assert analyze_mask(m, diag(), GeometryConfig(connectivity=6))["summary"]["n_components"] == 2
    edge = box((20, 20, 20), (2, 6), (2, 6), (2, 6)) | box((20, 20, 20), (6, 10), (6, 10), (2, 6))  # share an edge
    assert analyze_mask(edge, diag(), GeometryConfig(connectivity=18))["summary"]["n_components"] == 1
    assert analyze_mask(edge, diag(), GeometryConfig(connectivity=6))["summary"]["n_components"] == 2


def test_empty_mask_is_not_an_error_and_is_unable_to_assess():
    r = analyze_mask(np.zeros((16, 16, 16), np.uint8), diag())
    assert r["status"] == "empty" and r["summary"]["n_components"] == 0 and r["summary"]["total_volume_mm3"] == 0.0
    assert r["components"] == [] and r["observations"][0]["category"] == UNABLE
    json.dumps(r)


def test_single_voxel_and_full_volume_mask():
    one = np.zeros((10, 10, 10), np.uint8); one[4, 5, 6] = 1
    r = analyze_mask(one, diag((1, 1, 2)))
    c = r["components"][0]
    assert c["voxels"] == 1 and c["volume_mm3"] == 2.0 and c["shape"]["assessed"] is False
    assert UNABLE in {o["category"] for o in r["observations"]}
    full = analyze_mask(np.ones((12, 13, 14), np.uint8), diag())
    assert full["summary"]["n_components"] == 1 and full["components"][0]["touches_volume_edge"] is True
    assert "touches_volume_edge" in codes(full)


def test_unusual_fragmentation_detected():
    rng = np.random.default_rng(0)
    m = box((60, 60, 60), (10, 30), (10, 30), (10, 30))
    for _ in range(8):  # tiny isolated specks far from the main body
        i, j, k = rng.integers(40, 58, 3); m[i:i + 2, j:j + 2, k:k + 2] = 1
    r = analyze_mask(m, diag())
    assert r["summary"]["n_components"] >= 5 and {"fragmentation", "small_isolated_components", "multiple_components"} <= codes(r)
    assert obs(r, "fragmentation")["evidence"]["n_components"] == r["summary"]["n_components"]


# =========================================================== B. physical volume
def test_anisotropic_volume_exact():
    r = analyze_mask(box((30, 30, 30), (5, 15), (5, 15), (5, 10)), diag((0.5, 0.5, 3.0)))
    assert r["input"]["voxel_volume_mm3"] == pytest.approx(0.75)
    assert r["summary"]["total_volume_mm3"] == pytest.approx(500 * 0.75)
    assert r["summary"]["total_volume_cm3"] == pytest.approx(500 * 0.75 / 1000)
    assert r["components"][0]["volume_cm3"] == pytest.approx(0.375)


def test_flipped_and_sheared_affines_use_abs_determinant():
    m = box((30, 30, 30), (5, 15), (5, 15), (5, 15))
    flip = diag((-1.5, -1.5, 1.5)); flip[:3, 3] = [10, 20, -5]
    assert analyze_mask(m, flip)["summary"]["total_volume_mm3"] == pytest.approx(1000 * 1.5 ** 3)
    shear = diag((2, 2, 2)); shear[0, 2] = 1.0  # oblique
    r = analyze_mask(m, shear)
    assert r["summary"]["total_volume_mm3"] == pytest.approx(1000 * abs(np.linalg.det(shear[:3, :3])))
    assert any("oblique" in x for x in r["limitations"])


def test_components_volume_proportions_with_anisotropy():
    m = box((40, 40, 20), (2, 12), (2, 12), (2, 12)) | box((40, 40, 20), (25, 30), (25, 30), (2, 7))
    r = analyze_mask(m, diag((1, 1, 2.5)))
    v = [c["volume_mm3"] for c in r["components"]]
    assert v == [pytest.approx(1000 * 2.5), pytest.approx(125 * 2.5)]
    assert r["components"][1]["fraction_of_total_volume"] == pytest.approx(v[1] / sum(v))


# =========================================================== C. spatial distribution
ASYM = np.array([[0.0, 0.0, 0.8, 30.0],    # world x <- array axis 2 (spacing 0.8)
                 [-1.2, 0.0, 0.0, 10.0],   # world y <- array axis 0, flipped (spacing 1.2)
                 [0.0, 2.5, 0.0, -4.0],    # world z <- array axis 1 (spacing 2.5): the slice axis is NOT last
                 [0, 0, 0, 1.0]])


def test_centroid_bbox_extent_voxel_vs_world_under_permuted_flipped_affine():
    m = box((30, 34, 38), (3, 9), (10, 25), (20, 22))
    r = analyze_mask(m, ASYM)
    c = r["components"][0]
    idx = np.argwhere(m)
    assert c["centroid_voxel"] == pytest.approx(idx.mean(axis=0))
    assert c["centroid_world_mm"] == pytest.approx((ASYM @ np.r_[idx.mean(axis=0), 1])[:3])
    assert c["bbox_voxel"] == {"min": [3, 10, 20], "max_inclusive": [8, 24, 21]}
    assert c["extent_mm_voxel_aligned_box"] == pytest.approx([6 * 1.2, 15 * 2.5, 2 * 0.8])
    w = (ASYM @ np.c_[idx, np.ones(len(idx))].T).T[:, :3]
    assert c["bbox_world_mm"]["min"] == pytest.approx(w.min(axis=0)) and c["bbox_world_mm"]["max"] == pytest.approx(w.max(axis=0))
    assert r["spatial"]["centroid_world_mm"] == pytest.approx(c["centroid_world_mm"])


def test_axial_distribution_follows_the_affine_not_array_order():
    m = np.zeros((30, 34, 38), np.uint8)
    m[3:9, 10:25, 20:22] = 1   # array axis 1 is the superior-inferior axis in ASYM (maps to world z)
    m[3:9, 14:25, 24:26] = 1
    r = analyze_mask(m, ASYM)
    ad = r["spatial"]["axial_distribution"]
    assert ad["axial_array_axis"] == 1 and r["orientation"]["axial_axis_code_index_increases_toward"] == "S"
    counts = np.count_nonzero(m, axis=(0, 2))
    assert ad["slice_voxel_counts"] == counts.tolist()
    assert ad["first_slice"] == 10 and ad["last_slice"] == 24 and ad["span_mm"] == pytest.approx(15 * 2.5)
    assert ad["slice_area_mm2"][14] == pytest.approx(counts[14] * 1.2 * 0.8)


def test_axial_gap_detection():
    m = box((30, 30, 30), (5, 12), (5, 12), (2, 6)) | box((30, 30, 30), (5, 12), (5, 12), (12, 15))
    ad = analyze_mask(m, diag())["spatial"]["axial_distribution"]
    assert ad["empty_gaps_inside_span"] == [{"start_slice": 6, "length_slices": 6}] and ad["max_gap_slices"] == 6


def test_inter_component_distances_exact():
    m = box((60, 30, 30), (2, 12), (5, 15), (5, 15)) | box((60, 30, 30), (30, 36), (5, 15), (5, 15))
    r = analyze_mask(m, diag((2.0, 1.0, 1.0)))
    big, small = r["components"]
    # nearest voxel centres: x = 11 and x = 30 -> 19 index steps * 2 mm
    assert small["min_voxel_distance_to_largest_mm"] == pytest.approx(38.0)
    assert small["centroid_distance_to_largest_mm"] == pytest.approx(abs(32.5 - 6.5) * 2.0)
    assert big["min_voxel_distance_to_largest_mm"] is None
    assert "unusual_spatial_distribution" in codes(r)  # 38 mm > provisional 30 mm


def test_nearby_components_not_flagged_as_separated():
    m = box((40, 30, 30), (2, 12), (5, 15), (5, 15)) | box((40, 30, 30), (16, 22), (5, 15), (5, 15))
    assert "unusual_spatial_distribution" not in codes(analyze_mask(m, diag()))


# =========================================================== D. shape and boundary
def test_cube_metrics():
    r = analyze_mask(box((40, 40, 40), (10, 30), (10, 30), (10, 30)), diag())
    s = r["components"][0]["shape"]
    assert s["voxel_face_surface_area_mm2"] == pytest.approx(6 * 20 * 20)
    assert s["extent"] == 1.0 and s["solidity"] == pytest.approx(1.0)
    assert s["sphericity"] == pytest.approx(0.806, abs=0.04)  # ideal cube 0.806; marching cubes cuts corners
    assert s["elongation_ratio"] == pytest.approx(1.0, abs=1e-6) and s["aspect_ratio"] == pytest.approx(1.0, abs=1e-6)
    assert s["surface_to_volume_per_mm"] == pytest.approx(s["surface_area_mm2"] / 8000)
    assert s["surface_area_ratio_to_sphere"] == pytest.approx(1 / s["sphericity"])


def test_anisotropic_face_area_exact():
    r = analyze_mask(box((40, 40, 40), (10, 20), (10, 25), (10, 14)), diag((1.0, 2.0, 3.0)))
    dx, dy, dz = 10 * 1.0, 15 * 2.0, 4 * 3.0
    assert r["components"][0]["shape"]["voxel_face_surface_area_mm2"] == pytest.approx(2 * (dx * dy + dx * dz + dy * dz))


def test_marching_cubes_area_uses_physical_units():
    # 20x30x40-voxel box at (1, 2, 3) mm: exact box area 2(20*60 + 20*120 + 60*120) = 21600 mm^2.
    # The marching-cubes surface cuts corners slightly, so allow a few percent; ignoring the affine
    # (voxel units) would give 2(20*30 + 20*40 + 30*40) = 5200 mm^2-equivalent and fail by a wide margin.
    r = analyze_mask(box((60, 60, 60), (5, 25), (5, 35), (5, 45)), diag((1.0, 2.0, 3.0)))
    s = r["components"][0]["shape"]
    exact = 2 * (20 * 60 + 20 * 120 + 60 * 120)
    assert s["surface_area_mm2"] == pytest.approx(exact, rel=0.03)
    assert s["voxel_face_surface_area_mm2"] == pytest.approx(exact)
    assert s["sphericity"] == pytest.approx(np.pi ** (1 / 3) * (6 * 20 * 30 * 40 * 6) ** (2 / 3) / s["surface_area_mm2"])


def test_l_shape_solidity_and_extent_exact():
    m = np.zeros((30, 30, 30), np.uint8); m[5:25, 5:25, 5:25] = 1; m[15:25, 15:25, 5:25] = 0
    s = analyze_mask(m, diag())["components"][0]["shape"]
    assert s["extent"] == pytest.approx(0.75) and s["solidity"] == pytest.approx(6000 / 7000)


def test_ellipsoid_principal_axes_and_elongation():
    m = ellipsoid((90, 90, 90), (45, 45, 45), (30, 15, 8))
    c = analyze_mask(m, diag())["components"][0]
    assert c["principal_axis_lengths_mm"] == pytest.approx([60, 30, 16], rel=0.03)
    s = c["shape"]
    assert s["elongation_ratio"] == pytest.approx(2.0, rel=0.05) and s["flatness_ratio"] == pytest.approx(30 / 16, rel=0.06)


def test_principal_axes_use_physical_not_voxel_units():
    m = ellipsoid((60, 60, 60), (30, 30, 30), (12, 12, 12))  # a voxel sphere...
    c = analyze_mask(m, diag((1, 1, 3)))["components"][0]  # ...stretched 3x along z in mm
    assert c["principal_axis_lengths_mm"] == pytest.approx([72, 24, 24], rel=0.04)


def test_sphere_more_spherical_than_spiky_and_ellipsoid():
    sph = ellipsoid((60, 60, 60), (30, 30, 30), (15, 15, 15))
    spiky = sph.copy(); spiky[30, 30, 0:14] = 1; spiky[30, 0:14, 30] = 1; spiky[0:14, 30, 30] = 1
    spiky[30, 30, 46:60] = 1
    s_sph = analyze_mask(sph, diag())["components"][0]["shape"]
    s_spk = analyze_mask(spiky, diag())["components"][0]["shape"]
    s_ell = analyze_mask(ellipsoid((90, 90, 90), (45, 45, 45), (30, 12, 12)), diag())["components"][0]["shape"]
    assert s_sph["sphericity"] > 0.88 > s_ell["sphericity"] and s_sph["sphericity"] > s_spk["sphericity"]
    assert s_spk["surface_area_ratio_to_sphere"] > s_sph["surface_area_ratio_to_sphere"]
    assert s_sph["solidity"] > s_spk["solidity"] + 0.05  # spikes break convexity (measured 0.896 vs 0.800)


def test_shape_equivariant_under_axis_flip_and_permutation():
    m = ellipsoid((70, 60, 50), (25, 30, 20), (20, 10, 7)); m[40:48, 35:40, 22:30] = 1  # asymmetric
    base = analyze_mask(m, diag((1.0, 1.5, 2.5), (3, 4, 5)))
    # same physical object, array transposed + flipped, affine adjusted accordingly
    m2 = np.flip(np.transpose(m, (2, 0, 1)), axis=1)
    A = diag((1.0, 1.5, 2.5), (3, 4, 5))
    P = np.zeros((4, 4)); P[3, 3] = 1
    for new_ax, old_ax in enumerate((2, 0, 1)):
        P[old_ax, new_ax] = 1  # new array axis -> old axis
    F = np.eye(4); F[1, 1] = -1; F[1, 3] = m2.shape[1] - 1
    A2 = A @ P @ F
    moved = analyze_mask(m2, A2)
    c1, c2 = base["components"][0], moved["components"][0]
    assert c2["volume_mm3"] == pytest.approx(c1["volume_mm3"])
    assert c2["centroid_world_mm"] == pytest.approx(c1["centroid_world_mm"])
    assert c2["principal_axis_lengths_mm"] == pytest.approx(c1["principal_axis_lengths_mm"], rel=1e-9)
    for k in ("sphericity", "solidity", "surface_area_mm2", "voxel_face_surface_area_mm2", "extent"):
        assert c2["shape"][k] == pytest.approx(c1["shape"][k], rel=1e-6), k
    assert moved["spatial"]["bbox_world_mm"]["min"] == pytest.approx(base["spatial"]["bbox_world_mm"]["min"])


def test_tiny_and_thin_components_are_not_shape_assessed_and_say_why():
    thin = box((40, 40, 40), (5, 30), (5, 30), (10, 11))  # 1 voxel thick
    tiny = box((40, 40, 40), (5, 8), (5, 8), (5, 8))  # 27 voxels
    r1, r2 = analyze_mask(thin, diag()), analyze_mask(tiny, diag())
    assert r1["components"][0]["shape"]["assessed"] is False and "thinner than 3 voxels" in r1["components"][0]["shape"]["reason"]
    assert r2["components"][0]["shape"]["assessed"] is False and "fewer than" in r2["components"][0]["shape"]["reason"]
    assert "shape_not_assessed" in codes(r1) and obs(r1, "shape_not_assessed")["category"] == UNABLE


# =========================================================== E. indicators
def test_clean_blob_has_no_concerns_and_says_it_proves_nothing():
    r = analyze_mask(ellipsoid((60, 60, 60), (30, 30, 30), (14, 12, 11)), diag())
    assert r["observation_counts"][CONCERN] == 0 and "no_geometry_concerns_flagged" in codes(r) and "single_component" in codes(r)
    assert "does not show the segmentation is correct" in obs(r, "no_geometry_concerns_flagged")["explanation"]


def test_extreme_shape_flagged_with_numeric_evidence():
    rod = box((60, 60, 60), (20, 24), (20, 24), (5, 55))  # 4x4x50 rod
    r = analyze_mask(rod, diag())
    o = obs(r, "extreme_shape")
    crit = {c["metric"]: c for c in o["evidence"]["components"][0]["criteria"]}
    assert set(crit) == {"elongation_ratio", "aspect_ratio"}  # sphericity/solidity of a rod stay within limits here
    assert crit["aspect_ratio"]["value"] == pytest.approx(12.5, rel=0.02)  # 50 / 4
    for c in crit.values():
        assert isinstance(c["value"], float) and isinstance(c["limit"], float)
    assert o["category"] == CONCERN and o["thresholds"]["aspect_ratio_above"]["provisional"] is True


def test_non_convex_shape_flagged_by_solidity():
    plus = np.zeros((50, 50, 20), np.uint8)
    plus[5:45, 22:26, 5:15] = 1; plus[22:26, 5:45, 5:15] = 1  # thin cross: hull is a diamond, mostly empty
    r = analyze_mask(plus, diag())
    s = r["components"][0]["shape"]
    assert s["solidity"] < 0.5
    assert any(c["metric"] == "solidity" for c in obs(r, "extreme_shape")["evidence"]["components"][0]["criteria"])


def test_thresholds_are_configurable_documented_and_provisional():
    m = box((40, 40, 40), (2, 12), (2, 12), (2, 12)) | box((40, 40, 40), (20, 24), (20, 24), (20, 24))  # 64 voxel speck
    assert "small_isolated_components" in codes(analyze_mask(m, diag()))  # default 100 mm3
    assert "small_isolated_components" not in codes(analyze_mask(m, diag(), GeometryConfig(small_component_mm3=50.0)))
    r = analyze_mask(m, diag())
    assert set(r["thresholds"]) >= {"small_component_mm3", "aspect_ratio_above", "separation_mm_above"}
    for t in r["thresholds"].values():
        assert t["provisional"] is True and t["clinically_validated"] is False and t["meaning"]


def test_config_validation():
    with_error(lambda: GeometryConfig(connectivity=7).validate(), "bad_geometry_config")
    with_error(lambda: GeometryConfig.from_dict({"nonsense": 1}), "bad_geometry_config")
    with_error(lambda: GeometryConfig.from_dict({"small_component_mm3": "a"}), "bad_geometry_config")
    with_error(lambda: GeometryConfig.from_dict({"small_component_mm3": -1}), "bad_geometry_config")
    with_error(lambda: GeometryConfig.from_dict({"sphericity_below": 1.5}), "bad_geometry_config")
    assert GeometryConfig.from_dict({"connectivity": 6, "small_component_mm3": 5}).small_component_mm3 == 5.0


def test_edge_touching_and_unprocessed_slice_adjacency_flags():
    m = box((30, 30, 12), (5, 15), (5, 15), (4, 8))
    avail = np.ones(m.shape, np.uint8); avail[:, :, 8:] = 0  # slices 8.. were not processed
    r = analyze_mask(m, diag(), available=avail)
    assert r["components"][0]["touches_unprocessed_slice"] is True and "adjacent_to_unprocessed_slice" in codes(r)
    assert analyze_mask(m, diag(), available=np.ones(m.shape, np.uint8))["components"][0]["touches_unprocessed_slice"] is False
    with_error(lambda: analyze_mask(m, diag(), available=np.ones((3, 3, 3))), "bad_available_shape")
    edge = analyze_mask(box((30, 30, 12), (0, 8), (5, 15), (4, 8)), diag())
    assert edge["components"][0]["touches_volume_edge"] is True


# =========================================================== F. report content / honesty
def test_report_structure_categories_and_limits():
    m = box((40, 40, 40), (2, 12), (2, 12), (2, 12)) | box((40, 40, 40), (30, 33), (30, 33), (30, 33))
    r = analyze_mask(m, diag())
    assert {"schema", "input", "orientation", "summary", "components", "spatial", "observations", "observation_counts",
            "thresholds", "limitations", "disclaimer", "timing_s", "status"} <= set(r)
    for o in r["observations"]:
        assert o["category"] in (NORMAL, CONCERN, UNABLE) and o["title"] and o["explanation"] and isinstance(o["evidence"], dict)
        assert "severity" not in o and "priority" not in o  # deliberately not assigned (no validated basis)
    assert sum(r["observation_counts"].values()) == len(r["observations"])
    assert any("not validated on real" in x or "none has been validated" in x for x in r["limitations"])
    assert any("LPS" in x and "not been verified" in x for x in r["limitations"])
    assert "unverified" in r["orientation"]["note"]
    assert json.loads(json.dumps(r)) == r  # strictly JSON-native


def test_no_diagnosis_grade_or_combined_score_and_no_signal_or_uncertainty_evidence():
    r = analyze_mask(ellipsoid((50, 50, 50), (25, 25, 25), (12, 12, 12)), diag())
    text = json.dumps({k: v for k, v in r.items() if k not in ("disclaimer", "limitations", "thresholds", "observations")}).lower()
    for banned in ("reliab", "score", "diagnos", "grade", "stage", "treatment", "uncertaint", "entropy", "intensity", "who "):
        assert banned not in text, banned
    # wording rule for observations: no claim that the segmentation is wrong or right
    obs_text = json.dumps(r["observations"]).lower()
    for banned in ("malignan", "benign", "grade", "treatment", "is wrong", "is incorrect"):
        assert banned not in obs_text, banned


def test_deterministic_and_dtype_independent():
    m = ellipsoid((50, 50, 50), (25, 25, 25), (12, 9, 7)); m[3:6, 3:6, 3:6] = 1
    a = strip_timing(analyze_mask(m, ASYM))
    assert a == strip_timing(analyze_mask(m, ASYM))
    for dt in (bool, np.int16, np.int64, np.float32, np.float64):
        assert strip_timing(analyze_mask(m.astype(dt), ASYM)) == a, dt


def test_input_mask_is_never_modified():
    m = ellipsoid((50, 50, 50), (25, 25, 25), (12, 9, 7)); m[3:6, 3:6, 3:6] = 1
    before = hashlib.sha256(m.tobytes()).hexdigest()
    m.setflags(write=False)  # any in-place write would raise
    analyze_mask(m, ASYM, available=np.ones(m.shape, np.uint8))
    assert hashlib.sha256(m.tobytes()).hexdigest() == before and m.dtype == np.uint8


# =========================================================== input validation
def test_invalid_inputs_rejected_with_codes():
    ok = box((20, 20, 20), (2, 6), (2, 6), (2, 6))
    with_error(lambda: analyze_mask(ok[0], diag()), "bad_dimensions")
    with_error(lambda: analyze_mask(ok[None], diag()), "bad_dimensions")
    with_error(lambda: analyze_mask(np.zeros((0, 4, 4)), diag()), "bad_dimensions")
    with_error(lambda: analyze_mask([[[1]]], diag()), "bad_mask_type")
    with_error(lambda: analyze_mask(ok.astype(str), diag()), "bad_mask_type")
    nb = ok.copy(); nb[0, 0, 0] = 2
    with_error(lambda: analyze_mask(nb, diag()), "non_binary_mask")  # no silent thresholding / relabelling
    soft = ok.astype(np.float32); soft[0, 0, 0] = 0.5
    with_error(lambda: analyze_mask(soft, diag()), "non_binary_mask")
    nan = ok.astype(np.float32); nan[0, 0, 0] = np.nan
    with_error(lambda: analyze_mask(nan, diag()), "non_finite_values")
    with_error(lambda: analyze_mask(ok, np.eye(3)), "invalid_affine")
    bad = diag(); bad[0, 0] = np.nan
    with_error(lambda: analyze_mask(ok, bad), "invalid_affine")
    with_error(lambda: analyze_mask(ok, diag((1, 1, 0))), "bad_voxel_spacing")
    sing = diag(); sing[:3, 2] = sing[:3, 0]  # rank 2, non-zero columns
    with_error(lambda: analyze_mask(ok, sing), "invalid_affine")
    bot = diag(); bot[3] = [1, 0, 0, 1]
    with_error(lambda: analyze_mask(ok, bot), "invalid_affine")
    with_error(lambda: analyze_mask(ok, diag(), max_voxels=100), "volume_too_large")


def test_multi_label_brats_style_mask_is_rejected_not_binarised():
    m = box((20, 20, 20), (2, 6), (2, 6), (2, 6)); m[3, 3, 3] = 4
    with_error(lambda: analyze_mask(m, diag()), "non_binary_mask")


# =========================================================== performance
def test_performance_and_memory_on_full_brats_sized_volume():
    shape = (240, 240, 155)
    m = ellipsoid(shape, (120, 110, 77), (40, 32, 28))
    rng = np.random.default_rng(1)
    for _ in range(150):  # many small isolated components
        i, j, k = rng.integers(5, [235, 235, 150]); m[i:i + 2, j:j + 2, k:k + 2] = 1
    tracemalloc.start()
    t0 = time.perf_counter()
    r = analyze_mask(m, diag((1, 1, 1)))
    dt = time.perf_counter() - t0
    peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    print(f"\n[perf] {shape} mask_voxels={r['input']['mask_voxels']} components={r['summary']['n_components']} "
          f"{dt:.2f}s peak_py_alloc={peak / 2 ** 20:.0f} MiB")
    assert r["summary"]["n_components"] > 100 and r["components_not_listed"] == max(0, r["summary"]["n_components"] - 100)
    assert dt < 20 and peak < 450 * 2 ** 20
    assert len(r["components"]) == 100 and sum(c["shape"]["assessed"] for c in r["components"]) <= 20
    assert json.dumps(r)


def test_hostile_many_component_mask_is_bounded():
    # checkerboard: ~half of 90^3 voxels, every one an isolated component under 6-connectivity
    m = (np.indices((90, 90, 90)).sum(axis=0) % 2).astype(np.uint8)
    t0 = time.perf_counter()
    r = analyze_mask(m, diag(), GeometryConfig(connectivity=6))
    dt = time.perf_counter() - t0
    assert r["summary"]["n_components"] == int(m.sum()) and r["summary"]["total_voxels"] == int(m.sum())  # exact totals
    assert len(r["components"]) == 100 and r["components_not_listed"] == r["summary"]["n_components"] - 100
    assert r["summary"]["small_isolated_component_count"] == r["summary"]["n_components"] - 1
    assert dt < 20 and len(json.dumps(r)) < 600_000  # report size does not scale with component count
    reasons = [x["reason"] for x in obs(r, "shape_not_assessed")["evidence"]["reasons"]]
    assert any("only the 100 largest" in x for x in reasons)


def test_boundary_size_guard_skips_expensive_analysis_and_says_so():
    big = ellipsoid((60, 60, 60), (30, 30, 30), (15, 15, 15))
    r = analyze_mask(big, diag(), GeometryConfig(max_boundary_voxels=100))
    sh = r["components"][0]["shape"]
    assert sh["assessed"] is False and "max_boundary_voxels" in sh["reason"]
    assert any("cost guard" in x for x in r["limitations"])
    two = big.copy(); two[0:3, 0:3, 0:3] = 1
    r2 = analyze_mask(two, diag(), GeometryConfig(max_boundary_voxels=100))
    assert r2["components"][1]["min_voxel_distance_to_largest_mm"] is None  # largest skipped -> no distance reference
    # default limit leaves ordinary masks fully analysed
    assert analyze_mask(big, diag())["components"][0]["shape"]["assessed"] is True


def test_edge_touching_ids_follow_size_rank_not_scan_order():
    # the small edge-touching speck is scanned FIRST (low array index) but is ranked 2nd by size
    m = box((40, 40, 40), (0, 4), (5, 9), (5, 9)) | box((40, 40, 40), (15, 30), (15, 30), (15, 30))
    r = analyze_mask(m, diag())
    big, small = r["components"]
    assert big["voxels"] > small["voxels"] and big["touches_volume_edge"] is False and small["touches_volume_edge"] is True
    assert obs(r, "touches_volume_edge")["evidence"] == {"count": 1, "component_ids_first_20": [2]}
    assert r["summary"]["edge_touching_component_count"] == 1
