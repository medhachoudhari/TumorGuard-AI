"""Cache for POST /geometry/analyze: a hit must be indistinguishable from a recompute, and the key must cover
everything that can change the result. Synthetic masks only."""
import copy
import json

import nibabel as nib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from conftest import SETTINGS
from server import create_app
from tumorguard.geometry import GeometryConfig, analyze_mask
from tumorguard.geometry_cache import GeometryCache, cache_key, file_sha256


def mask_and_affine():
    m = np.zeros((60, 50, 20), np.uint8)
    m[10:30, 8:20, 3:9] = 1
    m[40:44, 30:34, 12:15] = 1
    aff = np.diag([-1.0, -1.0, 2.5, 1.0]); aff[:3, 3] = [3.0, 47.0, -8.0]
    return m, aff


def write(tmp_path, arr, aff, name="mask.nii.gz"):
    p = tmp_path / name
    nib.save(nib.Nifti1Image(arr.astype(np.uint8), aff), str(p))
    return p


@pytest.fixture()
def client():
    # a fresh app per test => a fresh cache
    with TestClient(create_app(SETTINGS)) as c:
        yield c


def post(client, path, name=None, **params):
    with open(path, "rb") as h:
        return client.post("/geometry/analyze", files={"mask": (name or path.name, h)}, params=params or None)


def strip(d):
    d = copy.deepcopy(d); d["audit"].pop("timing_s", None); return d


# ------------------------------------------------------------------ unit
def test_lru_eviction_and_order():
    c = GeometryCache(max_entries=2)
    c.put("a", {"v": 1}); c.put("b", {"v": 2})
    assert c.get("a") == {"v": 1}          # a becomes most recent
    c.put("c", {"v": 3})                   # evicts b (least recent)
    assert c.get("b") is None and c.get("a") == {"v": 1} and c.get("c") == {"v": 3}
    assert len(c) == 2


def test_cache_returns_isolated_copies():
    c = GeometryCache()
    src = {"x": {"y": [1, 2]}}
    c.put("k", src)
    src["x"]["y"].append(99)                # mutating the original must not reach the cache
    got = c.get("k"); got["x"]["y"].append(7)  # mutating a returned copy must not either
    assert c.get("k") == {"x": {"y": [1, 2]}}


def test_disabled_cache_stores_nothing():
    c = GeometryCache(max_entries=0)
    c.put("k", {"a": 1})
    assert c.get("k") is None and len(c) == 0


def test_key_covers_every_input():
    base = dict(file_digest="f" * 64, cfg=GeometryConfig(), filename="m.nii.gz", max_voxels=10**8)
    k0 = cache_key(**base)
    assert cache_key(**base) == k0
    assert cache_key(**{**base, "file_digest": "e" * 64}) != k0
    assert cache_key(**{**base, "cfg": GeometryConfig(connectivity=6)}) != k0
    assert cache_key(**{**base, "cfg": GeometryConfig(small_component_mm3=50.0)}) != k0   # any threshold counts
    assert cache_key(**{**base, "filename": "other.nii.gz"}) != k0
    assert cache_key(**{**base, "max_voxels": 10**7}) != k0


def test_file_sha256_changes_with_one_voxel(tmp_path):
    m, aff = mask_and_affine()
    a = file_sha256(write(tmp_path, m, aff, "a.nii"))
    m2 = m.copy(); m2[0, 0, 0] = 1
    assert a != file_sha256(write(tmp_path, m2, aff, "b.nii"))
    assert a == file_sha256(tmp_path / "a.nii")


# ------------------------------------------------------------------ API
def test_second_identical_request_is_a_hit_with_identical_body(client, tmp_path):
    m, aff = mask_and_affine()
    p = write(tmp_path, m, aff)
    r1, r2 = post(client, p), post(client, p)
    assert r1.status_code == r2.status_code == 200
    assert r1.headers["x-tumorguard-cache"] == "miss" and r2.headers["x-tumorguard-cache"] == "hit"
    assert r1.json() == r2.json()  # byte-for-byte the same report, including the timing of the original run


def test_hit_equals_direct_computation(client, tmp_path):
    m, aff = mask_and_affine()
    p = write(tmp_path, m, aff)
    post(client, p)
    hit = post(client, p).json()
    assert post(client, p).headers["x-tumorguard-cache"] == "hit"
    direct = analyze_mask(m, aff, GeometryConfig(), context={"source": "uploaded mask, analysed on its own grid", "filename": p.name},
                          max_voxels=SETTINGS.max_voxels)
    direct = json.loads(json.dumps(direct)); direct.pop("timing_s"); hit["audit"].pop("timing_s")
    assert hit["audit"] == direct


def test_different_connectivity_config_filename_or_content_miss(client, tmp_path):
    m, aff = mask_and_affine()
    p = write(tmp_path, m, aff)
    assert post(client, p).headers["x-tumorguard-cache"] == "miss"
    assert post(client, p, connectivity=6).headers["x-tumorguard-cache"] == "miss"
    assert post(client, p, connectivity=6).headers["x-tumorguard-cache"] == "hit"
    assert post(client, p, name="renamed.nii.gz").headers["x-tumorguard-cache"] == "miss"   # filename is echoed in the report
    with open(p, "rb") as h:
        r = client.post("/geometry/analyze", files={"mask": ("mask.nii.gz", h)}, params={"config": json.dumps({"small_component_mm3": 5.0})})
    assert r.headers["x-tumorguard-cache"] == "miss"
    m2 = m.copy(); m2[0, 0, 0] = 1
    assert post(client, write(tmp_path, m2, aff, "mask.nii.gz")).headers["x-tumorguard-cache"] == "miss"  # same name, changed voxel


def test_changed_affine_is_a_miss_and_changes_the_result(client, tmp_path):
    m, aff = mask_and_affine()
    r1 = post(client, write(tmp_path, m, aff, "mask.nii.gz"))
    aff2 = aff.copy(); aff2[2, 2] = 5.0   # different slice thickness -> different physical volume
    r2 = post(client, write(tmp_path, m, aff2, "mask.nii.gz"))
    assert r2.headers["x-tumorguard-cache"] == "miss"
    assert r2.json()["audit"]["summary"]["total_volume_mm3"] == pytest.approx(2 * r1.json()["audit"]["summary"]["total_volume_mm3"])


def test_failures_are_never_cached(client, tmp_path):
    m, aff = mask_and_affine()
    bad = m.copy(); bad[0, 0, 0] = 2    # non-binary mask is rejected, not relabelled
    p = write(tmp_path, bad, aff)
    r1, r2 = post(client, p), post(client, p)
    assert r1.status_code == r2.status_code == 400
    assert "x-tumorguard-cache" not in r1.headers and "x-tumorguard-cache" not in r2.headers
    assert r1.json() == r2.json()


def test_empty_mask_is_cached_and_stays_empty(client, tmp_path):
    p = write(tmp_path, np.zeros((40, 40, 10), np.uint8), np.eye(4))
    r1, r2 = post(client, p), post(client, p)
    assert r1.headers["x-tumorguard-cache"] == "miss" and r2.headers["x-tumorguard-cache"] == "hit"
    assert r2.json()["audit"]["status"] == "empty" and r2.json()["audit"]["components"] == []
