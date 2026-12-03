"""Phase F report tests: structure, stable ids, evidence contract, cross-source rules, honesty constraints.
Evidence blocks are produced by the real analysis modules on synthetic masks, or hand-built to control one rule."""
import copy
import json
import re

import numpy as np
import pytest

from tumorguard.audit_report import KNOWN_IDS, build_audit_report
from tumorguard.geometry import analyze_mask
from tumorguard.schemas import AuditReport
from tumorguard.signal import analyze_signal
from tumorguard.uncertainty import analyze_uncertainty

SHAPE = (48, 48, 24)
AFF = np.diag([1.0, 1.0, 2.5, 1.0])
ID_RE = re.compile(r"^[A-Z]+(-[A-Z0-9]+)+$")


def cube(lo, hi):
    m = np.zeros(SHAPE, np.uint8); m[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = 1; return m


def evidence(mask, contrast=60.0, mean_p=0.95, var=0.002, T=10):
    rng = np.random.default_rng(0)
    vols = {k: (100 + rng.normal(0, 5, SHAPE) + contrast * mask).astype(np.float32) for k in ("flair", "t1ce", "t2")}
    mean = np.where(mask > 0, mean_p, 0.02).astype(np.float32)
    v = np.full(SHAPE, var, np.float32)
    return dict(geometry_audit=analyze_mask(mask, AFF), signal_audit=analyze_signal(vols, mask, AFF),
                uncertainty_audit=analyze_uncertainty(mask, AFF, mean, v, T, deterministic_probability=mean))


def all_warnings(rep):
    return [*rep.input_validation.observations, *rep.geometry.observations, *rep.mri_signal.observations,
            *rep.uncertainty.observations, *rep.inconsistencies, *rep.missing_evidence]


def obs_block(code, category, evidence=None, thresholds=None, status="ok"):
    return {"status": status, "summary": {}, "components": [], "limitations": [], "input": {"modalities_provided": [], "modalities_missing": []},
            "definitions": {"num_passes_T": 10}, "thresholds": {},
            "observations": [{"code": code, "category": category, "title": code, "explanation": "x", "evidence": evidence or {},
                              **({"thresholds": thresholds} if thresholds else {})}]}


GEO_C, SIG_C, UNC_C = "potential_geometry_concern", "potential_concern", "potential_concern"


# --------------------------------------------------------------------------- structure and contract
def test_report_validates_against_schema_and_round_trips_json():
    rep = build_audit_report([], **evidence(cube((10, 10, 6), (30, 30, 16))))
    d = rep.model_dump()
    assert AuditReport.model_validate(json.loads(json.dumps(d))).model_dump() == d
    assert d["schema_version"] == "tumorguard.audit_report/1" and d["report_type"] == "prediction_audit_evidence"
    for k in ("input_validation", "available_modalities", "geometry", "mri_signal", "uncertainty", "inconsistencies", "missing_evidence",
              "review_considerations", "counts", "provenance", "limitations", "scoring_policy", "disclaimer"):
        assert k in d


def test_every_warning_carries_the_required_evidence_fields():
    ev = evidence(cube((10, 10, 6), (30, 30, 16)) | cube((40, 40, 20), (43, 43, 22)))
    rep = build_audit_report([{"code": "oblique_affine", "message": "m", "severity": "warning", "details": {"x": 1}}], **ev)
    ws = all_warnings(rep)
    assert ws
    for w in ws:
        assert ID_RE.match(w.id), w.id
        assert w.source in ("input_integrity", "processing", "geometry", "mri_signal", "uncertainty", "cross_source")
        assert w.category in ("observed_evidence", "potential_concern", "unavailable_evidence")
        assert w.title and w.explanation and w.limitations and all(isinstance(x, str) and x for x in w.limitations)
        assert isinstance(w.measured, dict)
        for t in w.thresholds:
            assert t.provisional is True and t.clinically_validated is False
    for w in rep.geometry.observations + rep.mri_signal.observations + rep.uncertainty.observations:
        assert w.evidence_paths and w.evidence_paths[0].split(".")[0] in ("geometry_audit", "signal_audit", "uncertainty_audit")


def test_measured_values_and_thresholds_are_carried_through_exactly():
    ev = evidence(cube((10, 10, 6), (30, 30, 16)) | cube((40, 40, 20), (43, 43, 22)))
    rep = build_audit_report([], **ev)
    w = next(x for x in rep.geometry.observations if x.id == "GEO-SMALL-ISOLATED-COMPONENTS")
    assert w.category == "potential_concern" and w.measured["count"] == ev["geometry_audit"]["summary"]["small_isolated_component_count"]
    assert [(t.name, t.value) for t in w.thresholds] == [("small_component_mm3", ev["geometry_audit"]["thresholds"]["small_component_mm3"]["value"])]
    assert rep.geometry.summary["n_components"] == 2
    idx = int(w.evidence_paths[0].split("[")[1].rstrip("]"))
    assert ev["geometry_audit"]["observations"][idx]["code"] == "small_isolated_components"  # the path really points at the source


def test_stable_ids_for_the_known_checks():
    m = cube((10, 10, 6), (30, 30, 16)) | cube((40, 40, 20), (43, 43, 22))
    fnd = [{"code": c, "message": "m", "severity": s} for c, s in (
        ("oblique_affine", "warning"), ("non_square_inplane", "warning"), ("non_reference_geometry", "warning"),
        ("reoriented_to_model_space", "info"), ("slices_skipped", "warning"), ("empty_prediction", "warning"))]
    ids = {w.id for w in all_warnings(build_audit_report(fnd, **evidence(m)))}
    ids |= {w.id for w in all_warnings(build_audit_report([{"code": "mc_dropout_disabled", "message": "m", "severity": "info"}]))}
    ids |= {w.id for w in all_warnings(build_audit_report([{"code": f"{x}_audit_failed", "message": "m", "severity": "warning"} for x in ("geometry", "signal", "uncertainty")]))}
    ids |= {w.id for w in all_warnings(build_audit_report([], **evidence(np.zeros(SHAPE, np.uint8))))}
    assert ids <= KNOWN_IDS, sorted(ids - KNOWN_IDS)
    assert {"GEO-MULTIPLE-COMPONENTS", "INP-OBLIQUE-AFFINE", "PRC-SLICES-SKIPPED", "UNC-MC-DISABLED", "GEO-EMPTY-MASK", "PRC-GEOMETRY-AUDIT-FAILED"} <= ids
    assert len(KNOWN_IDS) == 52 and all(ID_RE.match(i) for i in KNOWN_IDS)  # changing/removing an id is a breaking change


def test_findings_map_to_categories_and_sources():
    rep = build_audit_report([{"code": "oblique_affine", "message": "m", "severity": "warning"},
                              {"code": "reoriented_to_model_space", "message": "m", "severity": "info"},
                              {"code": "slices_skipped", "message": "m", "severity": "warning", "details": {"n": 3}}])
    by = {w.id: w for w in rep.input_validation.observations}
    assert by["INP-OBLIQUE-AFFINE"].category == "potential_concern" and by["INP-OBLIQUE-AFFINE"].source == "input_integrity"
    assert by["INP-REORIENTED-TO-MODEL-SPACE"].category == "observed_evidence"
    assert by["PRC-SLICES-SKIPPED"].source == "processing" and by["PRC-SLICES-SKIPPED"].measured == {"n": 3}


# --------------------------------------------------------------------------- sections that did not run
def test_unavailable_sections_are_explicit_not_silent():
    rep = build_audit_report([])
    assert (rep.geometry.status, rep.mri_signal.status, rep.uncertainty.status) == ("not_run",) * 3
    assert {"GEO-NOT-RUN", "SIG-NOT-RUN", "UNC-NOT-RUN"} <= {w.id for w in rep.missing_evidence}
    failed = build_audit_report([{"code": "signal_audit_failed", "message": "boom", "severity": "warning"}])
    assert failed.mri_signal.status == "failed" and "SIG-NOT-RUN" in {w.id for w in failed.mri_signal.observations}
    mc = build_audit_report([{"code": "mc_dropout_disabled", "message": "m", "severity": "info"}])
    assert mc.uncertainty.status == "unavailable" and mc.uncertainty.observations[0].id == "UNC-MC-DISABLED"


def test_generic_missing_evidence_is_always_listed():
    ids = {w.id for w in build_audit_report([], **evidence(cube((10, 10, 6), (30, 30, 16)))).missing_evidence}
    assert {"PRC-ORIENTATION-ASSUMPTION-UNVERIFIED", "PRC-NO-CALIBRATION", "PRC-NO-GROUND-TRUTH", "PRC-WHOLE-TUMOUR-ONLY",
            "PRC-THRESHOLDS-NOT-VALIDATED"} <= ids
    rep = build_audit_report([], **evidence(cube((10, 10, 6), (30, 30, 16))))
    assert all(w.category == "unavailable_evidence" for w in rep.missing_evidence)
    orient = next(w for w in rep.missing_evidence if w.id == "PRC-ORIENTATION-ASSUMPTION-UNVERIFIED")
    assert "LPS" in orient.explanation and "not been verified" in orient.explanation


# --------------------------------------------------------------------------- cross-source rules
def test_fragments_with_unstable_prediction_rule():
    geo = obs_block("fragmentation", GEO_C, {"n_components": 6}, {"fragmentation_min_components": {"value": 5}})
    unc = obs_block("high_indecisive_fraction", UNC_C, {"indecisive_fraction_of_mask": 0.5})
    rep = build_audit_report([], geometry_audit=geo, uncertainty_audit=unc)
    x = next(w for w in rep.inconsistencies if w.id == "XSRC-FRAGMENTS-WITH-UNSTABLE-PREDICTION")
    assert x.source == "cross_source" and x.category == "potential_concern" and x.related_ids == ["GEO-FRAGMENTATION", "UNC-HIGH-INDECISIVE-FRACTION"]
    only_geo = build_audit_report([], geometry_audit=geo, uncertainty_audit=obs_block("uncertainty_summary", "observed_evidence"))
    assert not only_geo.inconsistencies
    only_unc = build_audit_report([], geometry_audit=obs_block("single_component", "normal_geometric_observation"), uncertainty_audit=unc)
    assert not only_unc.inconsistencies


def test_low_signal_support_with_uncertainty_rule_and_all_families_rule():
    sig = obs_block("low_separation_all_modalities", SIG_C, {"per_modality_separation": {"flair": 0.05}})
    unc = obs_block("unstable_across_runs", UNC_C, {"min_pairwise_dice": 0.8})
    geo = obs_block("multiple_components", GEO_C, {"n_components": 2})
    two = build_audit_report([], signal_audit=sig, uncertainty_audit=unc)
    assert [w.id for w in two.inconsistencies] == ["XSRC-LOW-SIGNAL-SUPPORT-WITH-UNCERTAINTY"]
    three = build_audit_report([], geometry_audit=geo, signal_audit=sig, uncertainty_audit=unc)
    ids = [w.id for w in three.inconsistencies]
    assert "XSRC-CONCERNS-FROM-ALL-ANALYSIS-FAMILIES" in ids
    fam = next(w for w in three.inconsistencies if w.id.endswith("ALL-ANALYSIS-FAMILIES"))
    assert fam.measured == {"families": ["geometry", "mri_signal", "uncertainty"]} and "tally, not a score" in fam.explanation
    assert not build_audit_report([], geometry_audit=geo, signal_audit=sig).inconsistencies  # two families only


def test_observed_evidence_alone_never_creates_inconsistencies():
    rep = build_audit_report([], **evidence(cube((10, 10, 6), (30, 30, 16))))
    assert rep.counts["potential_concern"] == 0 or not rep.inconsistencies
    assert rep.counts["cross_source_inconsistencies"] == len(rep.inconsistencies)


# --------------------------------------------------------------------------- honesty constraints
def test_no_score_no_verdict_no_clinical_claims():
    ev = evidence(cube((10, 10, 6), (30, 30, 16)) | cube((40, 40, 20), (43, 43, 22)), contrast=0.0, mean_p=0.55)
    d = build_audit_report([{"code": "oblique_affine", "message": "m", "severity": "warning"}], **ev).model_dump()
    keys = json.dumps(sorted(_all_keys(d))).lower()
    for banned in ("score", "reliability", "probability_of", "confidence", "grade", "verdict", "accuracy", "correct"):
        assert banned not in keys.replace("scoring_policy", ""), banned
    assert "No combined reliability score" in d["scoring_policy"]
    texts = [w["title"] + " " + w["explanation"] for sec in ("geometry", "mri_signal", "uncertainty") for w in d[sec]["observations"]]
    texts += [w["title"] + " " + w["explanation"] for w in d["inconsistencies"]]
    texts += [c["text"] for c in d["review_considerations"]]
    low = " ".join(texts).lower()
    for banned in ("who grade", "glioblastoma", "malignan", "benign", "treat", "surgery", "chemotherapy", "diagnos", "prognos", "is wrong", "is incorrect", "stage "):
        assert banned not in low, banned
    assert "does not replace specialist interpretation" in " ".join(c["text"] for c in d["review_considerations"])
    assert "not a medical device" in d["disclaimer"] and "not clinically validated" in d["disclaimer"]


def _all_keys(o):
    if isinstance(o, dict):
        for k, v in o.items():
            yield k
            yield from _all_keys(v)
    elif isinstance(o, list):
        for v in o:
            yield from _all_keys(v)


def test_review_considerations_reference_real_warnings():
    ev = evidence(cube((10, 10, 6), (30, 30, 16)) | cube((40, 40, 20), (43, 43, 22)))
    rep = build_audit_report([], **ev)
    ids = {w.id for w in all_warnings(rep)}
    assert rep.review_considerations[-1].id == "REVIEW-GENERAL"
    for c in rep.review_considerations[:-1]:
        assert set(c.related_warning_ids) <= ids and c.id == f"REVIEW-{c.related_warning_ids[0]}"
        w = next(x for x in all_warnings(rep) if x.id == c.related_warning_ids[0])
        assert w.category == "potential_concern"
    concerns = {w.id for w in all_warnings(rep) if w.category == "potential_concern"}
    assert {c.related_warning_ids[0] for c in rep.review_considerations[:-1]} <= concerns


def test_builder_never_modifies_its_inputs_and_is_deterministic():
    ev = evidence(cube((10, 10, 6), (30, 30, 16)) | cube((40, 40, 20), (43, 43, 22)))
    fnd = [{"code": "oblique_affine", "message": "m", "severity": "warning"}]
    before = copy.deepcopy((ev, fnd))
    a, b = build_audit_report(fnd, **ev), build_audit_report(fnd, **ev)
    assert (ev, fnd) == before and a.model_dump() == b.model_dump()


def test_empty_mask_everywhere_builds_a_report():
    rep = build_audit_report([], **evidence(np.zeros(SHAPE, np.uint8)))
    codes = {w.id for w in all_warnings(rep)}
    assert {"GEO-EMPTY-MASK", "SIG-EMPTY-MASK", "UNC-EMPTY-MASK"} <= codes and rep.counts["potential_concern"] == 0
    assert rep.review_considerations[-1].id == "REVIEW-GENERAL"


def test_counts_are_tallies_that_add_up():
    rep = build_audit_report([{"code": "slices_skipped", "message": "m", "severity": "warning"}],
                             **evidence(cube((10, 10, 6), (30, 30, 16)) | cube((40, 40, 20), (43, 43, 22))))
    n = len(rep.input_validation.observations) + len(rep.geometry.observations) + len(rep.mri_signal.observations) + len(rep.uncertainty.observations) \
        + len(rep.inconsistencies) + sum(1 for w in rep.missing_evidence if w.id.startswith("PRC-") and w.id in (
            "PRC-ORIENTATION-ASSUMPTION-UNVERIFIED", "PRC-NO-CALIBRATION", "PRC-NO-GROUND-TRUTH", "PRC-WHOLE-TUMOUR-ONLY", "PRC-THRESHOLDS-NOT-VALIDATED"))
    assert sum(rep.counts[c] for c in ("observed_evidence", "potential_concern", "unavailable_evidence")) == n
    assert sum(v for k, v in rep.counts.items() if k.startswith("source:")) == n


def test_provenance_records_thresholds_and_blocks_used():
    ev = evidence(cube((10, 10, 6), (30, 30, 16)))
    rep = build_audit_report([], provenance={"model": {"checkpoint_sha256": "abc"}}, **ev)
    p = rep.provenance
    assert p["model"] == {"checkpoint_sha256": "abc"} and p["evidence_blocks_present"] == ["geometry_audit", "signal_audit", "uncertainty_audit"]
    assert set(p["thresholds_used"]) == {"geometry_audit", "signal_audit", "uncertainty_audit"}
    assert p["thresholds_used"]["uncertainty_audit"]["indecisive_fraction_above"]["calibrated"] is False
