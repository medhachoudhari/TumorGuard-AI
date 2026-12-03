"""Explainable audit report (Phase F): assembles the evidence blocks into one structured, schema-validated document.

It explains WHY a prediction may deserve closer examination by listing what was measured, against which (provisional)
threshold, where the numbers live, and what each observation cannot tell. It does NOT:
  * compute a combined reliability score, probability or percentage,
  * label the prediction correct or incorrect, or change the mask,
  * state a diagnosis, WHO grade, stage or treatment advice.
Cross-source items are simple rules over other observation ids (provisional, not validated). Counts are tallies of
reported items only.
"""
from __future__ import annotations

import platform
from typing import Any, Iterable, Mapping

from . import __version__
from .schemas import (AuditReport, AuditSection, AuditThreshold, AuditWarning, ReviewConsideration)

SCHEMA_VERSION = "tumorguard.audit_report/1"
SCORING_POLICY = ("No combined reliability score, probability or percentage is computed. Observations are reported separately with "
                  "their evidence; counts are tallies of reported items and are not a measure of reliability.")
DISCLAIMER = ("Research prototype, not a medical device and not clinically validated. This report lists evidence that may "
              "warrant manual review of an AI prediction; it does not establish that the prediction is right or wrong, and it does "
              "not provide a diagnosis, grade, stage or treatment recommendation. Thresholds are provisional engineering defaults.")

_INP_CODES = {"oblique_affine", "non_square_inplane", "non_reference_geometry", "reoriented_to_model_space"}
_GEO_CAT = {"normal_geometric_observation": "observed_evidence", "potential_geometry_concern": "potential_concern",
            "unable_to_assess": "unavailable_evidence"}

# every id this module can emit for the known checks (a test pins this list so ids stay stable)
KNOWN_IDS = frozenset(
    [f"GEO-{c}" for c in ("SINGLE-COMPONENT", "MULTIPLE-COMPONENTS", "SMALL-ISOLATED-COMPONENTS", "FRAGMENTATION", "EXTREME-SHAPE",
                          "UNUSUAL-SPATIAL-DISTRIBUTION", "TOUCHES-VOLUME-EDGE", "ADJACENT-TO-UNPROCESSED-SLICE", "SHAPE-NOT-ASSESSED",
                          "NO-GEOMETRY-CONCERNS-FLAGGED", "LARGEST-COMPONENT-SHAPE", "EMPTY-MASK", "NOT-RUN")]
    + [f"SIG-{c}" for c in ("MODALITY-MISSING", "EMPTY-MASK", "MODALITY-UNUSABLE", "NONFINITE-VALUES", "INSUFFICIENT-SAMPLES",
                            "MASK-IN-SIGNAL-VOID", "SIGNAL-SEPARATION-SUMMARY", "LOW-SEPARATION-ALL-MODALITIES",
                            "FLAIR-T2-DIRECTION-DISAGREEMENT", "NOT-RUN")]
    + [f"UNC-{c}" for c in ("FEW-PASSES", "NO-VALID-VOXELS", "EMPTY-MASK", "UNCERTAINTY-SUMMARY", "HIGH-INDECISIVE-FRACTION",
                            "DET-MC-DISAGREEMENT", "DETERMINISTIC-COMPARISON-UNAVAILABLE", "STABILITY-SUMMARY",
                            "UNSTABLE-ACROSS-RUNS", "MC-DISABLED", "NOT-RUN")]
    + [f"INP-{c}" for c in ("OBLIQUE-AFFINE", "NON-SQUARE-INPLANE", "NON-REFERENCE-GEOMETRY", "REORIENTED-TO-MODEL-SPACE")]
    + [f"PRC-{c}" for c in ("SLICES-SKIPPED", "EMPTY-PREDICTION", "MC-DROPOUT-DISABLED", "GEOMETRY-AUDIT-FAILED", "SIGNAL-AUDIT-FAILED",
                            "UNCERTAINTY-AUDIT-FAILED", "ORIENTATION-ASSUMPTION-UNVERIFIED", "NO-CALIBRATION", "NO-GROUND-TRUTH",
                            "WHOLE-TUMOUR-ONLY", "THRESHOLDS-NOT-VALIDATED")]
    + [f"XSRC-{c}" for c in ("FRAGMENTS-WITH-UNSTABLE-PREDICTION", "LOW-SIGNAL-SUPPORT-WITH-UNCERTAINTY",
                             "CONCERNS-FROM-ALL-ANALYSIS-FAMILIES")]
)

# what each observation CANNOT tell (specific limitations; generic block limitations are the fallback)
_LIMITS: dict[str, list[str]] = {
    "GEO-MULTIPLE-COMPONENTS": ["Multifocal disease and a fragmented prediction look the same in the mask geometry.",
                                "Component count depends on the voxel connectivity setting."],
    "GEO-SMALL-ISOLATED-COMPONENTS": ["The size threshold is provisional and in physical volume; small real lesions would also be flagged.",
                                      "Masks upsampled from 128x128 make the smallest components resolution-sensitive."],
    "GEO-FRAGMENTATION": ["Provisional thresholds on component count and largest-component fraction; legitimate multifocal masks can exceed them."],
    "GEO-EXTREME-SHAPE": ["Real lesions can be elongated, flat or irregular.", "Surface-based descriptors are inflated by staircase edges of upsampled masks."],
    "GEO-UNUSUAL-SPATIAL-DISTRIBUTION": ["Separation distances and gap lengths are provisional limits, not anatomical facts."],
    "GEO-TOUCHES-VOLUME-EDGE": ["Shows only that the mask reaches the image border, not that anything is missing."],
    "GEO-ADJACENT-TO-UNPROCESSED-SLICE": ["The slice-eligibility rule is a heuristic; the mask may continue into unprocessed slices."],
    "GEO-SHAPE-NOT-ASSESSED": ["Shape metrics are unreliable for tiny or very thin components."],
    "SIG-LOW-SEPARATION-ALL-MODALITIES": ["Tumours can be subtle and need not differ from surroundings in every sequence.",
                                          "The ring around the mask mixes tissue types and is not a validated normal-tissue reference.",
                                          "Intensities are relative and acquisition-dependent."],
    "SIG-FLAIR-T2-DIRECTION-DISAGREEMENT": ["Engineering heuristic (FLAIR and T2 often move together), not an established rule."],
    "SIG-MASK-IN-SIGNAL-VOID": ["No-signal voxels can come from skull stripping or resampling at the brain edge."],
    "SIG-NONFINITE-VALUES": ["Non-finite voxels were excluded from statistics and not repaired."],
    "SIG-INSUFFICIENT-SAMPLES": ["Statistics from very few voxels are unreliable."],
    "SIG-SIGNAL-SEPARATION-SUMMARY": ["A measurement, not a tissue classification; no interpretation of enhancement or grade is implied."],
    "UNC-HIGH-INDECISIVE-FRACTION": ["Indecisive predictions are not necessarily wrong; confident predictions can be wrong.",
                                     "MC Dropout statistics are uncalibrated and not validated against error."],
    "UNC-DET-MC-DISAGREEMENT": ["Shows sensitivity to dropout, not which mask is right."],
    "UNC-UNSTABLE-ACROSS-RUNS": ["Measures Monte-Carlo noise of the estimator (reducible with more passes), not correctness."],
    "UNC-FEW-PASSES": ["Variance from few passes is noisy; region differences may be sampling noise."],
    "UNC-UNCERTAINTY-SUMMARY": ["Raw variability under dropout; not a probability of error and not calibrated."],
    "UNC-STABILITY-SUMMARY": ["Runs differ only in the dropout seed; seeded results depend on the batch size."],
    "XSRC-FRAGMENTS-WITH-UNSTABLE-PREDICTION": ["Rule over provisional observations; neither source is validated against real errors."],
    "XSRC-LOW-SIGNAL-SUPPORT-WITH-UNCERTAINTY": ["Rule over provisional observations; low image contrast is common for real findings."],
    "XSRC-CONCERNS-FROM-ALL-ANALYSIS-FAMILIES": ["A count of analysis families that raised a provisional concern; not a score and not a verdict."],
}
_GENERIC_LIMIT = {
    "geometry": "Derived from the binary mask geometry only; provisional thresholds, not clinically validated.",
    "mri_signal": "Intensities are relative; measurements, not interpretation; provisional thresholds, not clinically validated.",
    "uncertainty": "Raw MC Dropout statistics: not a probability of error, not calibrated, not validated against segmentation error.",
    "input_integrity": "Describes the input files and their spatial metadata, not image quality or clinical suitability.",
    "processing": "Describes how the pipeline ran, not the correctness of its output.",
    "cross_source": "Rule over other provisional observations.",
}
_REVIEW: dict[str, str] = {
    "GEO-MULTIPLE-COMPONENTS": "Consider checking whether the separate predicted components correspond to distinct findings on the source images or to fragmentation of one finding.",
    "GEO-SMALL-ISOLATED-COMPONENTS": "Consider checking the small isolated predicted components against the source images.",
    "GEO-FRAGMENTATION": "Consider viewing the predicted mask slice by slice to see where it breaks into pieces.",
    "GEO-EXTREME-SHAPE": "Consider checking the flagged component's outline on the source images, in particular its thin or elongated parts.",
    "GEO-UNUSUAL-SPATIAL-DISTRIBUTION": "Consider checking the parts of the prediction that are far from, or separated by empty slices from, the main component.",
    "GEO-TOUCHES-VOLUME-EDGE": "Consider checking whether the finding continues beyond the image border.",
    "GEO-ADJACENT-TO-UNPROCESSED-SLICE": "Consider checking the neighbouring slices that the model did not process.",
    "SIG-LOW-SEPARATION-ALL-MODALITIES": "Consider comparing the predicted region with the source sequences directly, since image contrast gives little independent support for its boundary.",
    "SIG-FLAIR-T2-DIRECTION-DISAGREEMENT": "Consider comparing the FLAIR and T2 appearance of the predicted region.",
    "SIG-MASK-IN-SIGNAL-VOID": "Consider checking where the predicted region extends into voxels without signal.",
    "SIG-NONFINITE-VALUES": "Consider checking the integrity of the flagged MRI file.",
    "UNC-HIGH-INDECISIVE-FRACTION": "Consider reviewing the parts of the predicted region where the model is indecisive (mean probability near 0.5).",
    "UNC-DET-MC-DISAGREEMENT": "Consider comparing the deterministic and MC-averaged masks where they differ.",
    "UNC-UNSTABLE-ACROSS-RUNS": "Consider repeating inference with more MC passes, or reviewing the unstable region boundary.",
    "UNC-FEW-PASSES": "Consider repeating inference with more MC Dropout passes before relying on the uncertainty maps.",
    "XSRC-FRAGMENTS-WITH-UNSTABLE-PREDICTION": "Consider a closer manual review: fragmentation and an unstable prediction were observed together.",
    "XSRC-LOW-SIGNAL-SUPPORT-WITH-UNCERTAINTY": "Consider a closer manual review: weak image contrast and an uncertain prediction were observed together.",
    "XSRC-CONCERNS-FROM-ALL-ANALYSIS-FAMILIES": "Consider a closer manual review: geometry, image signal and uncertainty each raised a provisional concern.",
}


def _wid(prefix: str, code: str) -> str:
    return f"{prefix}-{code.upper().replace('_', '-')}"


def _thr(o: Mapping[str, Any]) -> list[AuditThreshold]:
    t = o.get("thresholds") or {}
    return [AuditThreshold(name=k, value=v["value"] if isinstance(v, Mapping) else v) for k, v in t.items()]


def _from_obs(prefix: str, source: str, block: str, idx: int, o: Mapping[str, Any]) -> AuditWarning:
    wid = _wid(prefix, o["code"])
    cat = _GEO_CAT.get(o["category"], o["category"])
    return AuditWarning(
        id=wid, source=source, category=cat, title=o["title"], explanation=o["explanation"],
        measured=dict(o.get("evidence") or {}), thresholds=_thr(o),
        limitations=_LIMITS.get(wid) or [_GENERIC_LIMIT[source]],
        evidence_paths=[f"{block}.observations[{idx}]"])


def _generic(wid: str, source: str, title: str, expl: str, lim: list[str], measured: dict | None = None) -> AuditWarning:
    return AuditWarning(id=wid, source=source, category="unavailable_evidence", title=title, explanation=expl, measured=measured or {},
                        limitations=lim)


def _section_from_block(block: dict | None, name: str, prefix: str, source: str, failed: bool, summary_fn) -> AuditSection:
    if block is None:
        status = "failed" if failed else "not_run"
        w = _generic(f"{prefix}-NOT-RUN", source, f"{name} analysis {'failed' if failed else 'was not run'}",
                     f"No {name} evidence is available in this report" + (" because the analysis raised an error (see input_validation findings)." if failed else "."),
                     [_GENERIC_LIMIT[source]])
        return AuditSection(status=status, summary={}, observations=[w])
    obs = [_from_obs(prefix, source, name_to_block[name], i, o) for i, o in enumerate(block.get("observations", []))]
    return AuditSection(status="available", summary=summary_fn(block), observations=obs)


name_to_block = {"geometry": "geometry_audit", "mri_signal": "signal_audit", "uncertainty": "uncertainty_audit"}


def _geo_summary(b: dict) -> dict:
    return {"status": b.get("status"), **(b.get("summary") or {}), "n_components_listed": len(b.get("components") or [])}


def _sig_summary(b: dict) -> dict:
    sep = next((o["evidence"].get("per_modality") for o in b.get("observations", []) if o["code"] == "signal_separation_summary"), None)
    return {"status": b.get("status"), "modalities_provided": b["input"]["modalities_provided"],
            "modalities_missing": b["input"]["modalities_missing"], "separation_per_modality": sep}


def _unc_summary(b: dict) -> dict:
    return {"status": b.get("status"), "num_passes": b["definitions"]["num_passes_T"], "variance_form": "population (1/T)",
            "decisiveness": b.get("decisiveness"), "boundary_vs_core": b.get("boundary_vs_core"),
            "deterministic_vs_mc_mask": b.get("deterministic_vs_mc_mask"),
            "inside_mask_variance": ((b.get("regions") or {}).get("inside_mask") or {}).get("variance")}


def _concern_ids(items: Iterable[AuditWarning]) -> set[str]:
    return {w.id for w in items if w.category == "potential_concern"}


def build_audit_report(
    findings: Iterable[Mapping[str, Any]] = (),
    geometry_audit: dict | None = None,
    signal_audit: dict | None = None,
    uncertainty_audit: dict | None = None,
    stability: dict | None = None,
    input_summary: Mapping[str, Any] | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> AuditReport:
    """Assemble the report from already computed evidence blocks. Nothing is recomputed and no block is modified."""
    findings = [dict(f) for f in findings]
    fcodes = {f["code"] for f in findings}
    # ---- input / processing findings -------------------------------------------------------------
    inp: list[AuditWarning] = []
    for f in findings:
        code, sev = f["code"], f.get("severity", "info")
        is_inp = code in _INP_CODES
        prefix, source = ("INP", "input_integrity") if is_inp else ("PRC", "processing")
        wid = _wid(prefix, code)
        if code.endswith("_audit_failed") or code == "mc_dropout_disabled":
            cat = "unavailable_evidence"
        else:
            cat = "observed_evidence" if sev == "info" else "potential_concern"
        inp.append(AuditWarning(id=wid, source=source, category=cat, title=code.replace("_", " ").capitalize(), explanation=f["message"],
                                measured=dict(f.get("details") or {}), limitations=[_GENERIC_LIMIT[source]],
                                evidence_paths=["input_validation.summary"]))
    # ---- evidence sections -------------------------------------------------------------------------
    geo = _section_from_block(geometry_audit, "geometry", "GEO", "geometry", "geometry_audit_failed" in fcodes, _geo_summary)
    sig = _section_from_block(signal_audit, "mri_signal", "SIG", "mri_signal", "signal_audit_failed" in fcodes, _sig_summary)
    if uncertainty_audit is None and "mc_dropout_disabled" in fcodes:
        unc = AuditSection(status="unavailable", observations=[_generic(
            "UNC-MC-DISABLED", "uncertainty", "MC Dropout was disabled", "num_passes=0: no stochastic passes were run, so no uncertainty evidence exists.",
            [_GENERIC_LIMIT["uncertainty"]])])
    else:
        unc = _section_from_block(uncertainty_audit, "uncertainty", "UNC", "uncertainty", "uncertainty_audit_failed" in fcodes, _unc_summary)
    if stability is not None:
        extra = [_from_obs("UNC", "uncertainty", "stability", i, o) for i, o in enumerate(stability.get("observations", []))]
        unc = AuditSection(status="available", observations=unc.observations + extra,
                           summary={**unc.summary, "stability": {k: stability.get(k) for k in (
                               "n_runs", "num_passes_per_run", "seeds", "min_pairwise_dice", "mean_pairwise_dice", "volume_cv", "voxels_unstable")}})
    summary_in = dict(input_summary or {})
    input_section = AuditSection(status="available", summary=summary_in, observations=inp)

    # ---- cross-source rules (provisional) --------------------------------------------------------------
    c_geo, c_sig, c_unc = _concern_ids(geo.observations), _concern_ids(sig.observations), _concern_ids(unc.observations)
    unstable = {"UNC-HIGH-INDECISIVE-FRACTION", "UNC-UNSTABLE-ACROSS-RUNS", "UNC-DET-MC-DISAGREEMENT"}
    cross: list[AuditWarning] = []

    def add(wid, title, expl, related, measured=None):
        cross.append(AuditWarning(id=wid, source="cross_source", category="potential_concern", title=title, explanation=expl,
                                  measured=measured or {}, limitations=_LIMITS[wid], related_ids=sorted(related),
                                  evidence_paths=[]))
    frag = c_geo & {"GEO-FRAGMENTATION", "GEO-SMALL-ISOLATED-COMPONENTS"}
    if frag and (c_unc & unstable):
        add("XSRC-FRAGMENTS-WITH-UNSTABLE-PREDICTION", "Fragmented mask together with an unstable or indecisive prediction",
            "Geometry and uncertainty evidence both point to a prediction that breaks into pieces and is sensitive to dropout. "
            "Two independent analyses agreeing makes the pattern more notable, but neither is validated against real errors.", frag | (c_unc & unstable))
    if "SIG-LOW-SEPARATION-ALL-MODALITIES" in c_sig and (c_unc & unstable):
        add("XSRC-LOW-SIGNAL-SUPPORT-WITH-UNCERTAINTY", "Weak image contrast together with an unstable or indecisive prediction",
            "The image intensities give little independent support for the region boundary while the network's prediction is itself indecisive or unstable.",
            {"SIG-LOW-SEPARATION-ALL-MODALITIES"} | (c_unc & unstable))
    families = [n for n, c in (("geometry", c_geo), ("mri_signal", c_sig), ("uncertainty", c_unc)) if c]
    if len(families) == 3:
        add("XSRC-CONCERNS-FROM-ALL-ANALYSIS-FAMILIES", "Geometry, image signal and uncertainty each raised a provisional concern",
            "Each of the three independent analysis families raised at least one provisional concern. This is a tally, not a score.",
            c_geo | c_sig | c_unc, {"families": families})

    # ---- always-listed missing evidence ----------------------------------------------------------------
    generic = [
        _generic("PRC-ORIENTATION-ASSUMPTION-UNVERIFIED", "processing", "Model orientation assumption not verified on real data",
                 "The model input orientation (LPS) is an assumption about the training arrays and has not been verified against real BraTS data; "
                 "no laterality or anatomical-location statement is made.", ["Affects how slices are presented to the model."]),
        _generic("PRC-NO-CALIBRATION", "processing", "Uncertainty is not calibrated",
                 "No calibration dataset or procedure exists in this project; MC Dropout variance is not a probability of error.", [_GENERIC_LIMIT["uncertainty"]]),
        _generic("PRC-NO-GROUND-TRUTH", "processing", "No ground truth used",
                 "This inference-time audit did not compare the prediction with any reference segmentation, so its accuracy is not assessed.",
                 ["Use the separate evaluation endpoint when a reference exists; one case does not establish performance."]),
        _generic("PRC-WHOLE-TUMOUR-ONLY", "processing", "Binary whole-tumour output only",
                 "The model outputs one binary mask; no enhancing, necrotic or oedema sub-region evidence exists.", ["Sub-region questions cannot be addressed."]),
        _generic("PRC-THRESHOLDS-NOT-VALIDATED", "processing", "Thresholds are provisional",
                 "Every threshold used in this report is a provisional engineering default that has not been validated on real MRI data.", ["Observations may over- or under-flag."]),
    ]
    missing = [w for w in inp + geo.observations + sig.observations + unc.observations if w.category == "unavailable_evidence"] + generic

    # ---- review considerations ------------------------------------------------------------------------
    cons: list[ReviewConsideration] = []
    seen = set()
    for w in [*geo.observations, *sig.observations, *unc.observations, *cross, *inp]:
        if w.category == "potential_concern" and w.id in _REVIEW and w.id not in seen:
            seen.add(w.id)
            cons.append(ReviewConsideration(id=f"REVIEW-{w.id}", text=_REVIEW[w.id], related_warning_ids=[w.id]))
    cons.append(ReviewConsideration(
        id="REVIEW-GENERAL", related_warning_ids=[],
        text="This report does not replace specialist interpretation. Compare the predicted region with the source images directly; "
             "the absence of a flagged concern does not mean the prediction is correct."))

    allw = inp + geo.observations + sig.observations + unc.observations + cross + generic
    counts = {c: sum(w.category == c for w in allw) for c in ("observed_evidence", "potential_concern", "unavailable_evidence")}
    for s in ("input_integrity", "processing", "geometry", "mri_signal", "uncertainty", "cross_source"):
        counts[f"source:{s}"] = sum(w.source == s for w in allw)
    counts["cross_source_inconsistencies"] = len(cross)

    blocks = {"geometry_audit": geometry_audit, "signal_audit": signal_audit, "uncertainty_audit": uncertainty_audit, "stability": stability}
    limits = ["This is an evidence report, not a verdict: no reliability score exists and the prediction is neither confirmed nor refuted.",
              "Each analysis family has its own limitations (listed per warning); they are not independent of the same single prediction.",
              "None of the observation rules or thresholds has been validated on real MRI data."]
    for b in blocks.values():
        for x in (b or {}).get("limitations", []):
            if x not in limits:
                limits.append(x)
    prov = dict(provenance or {})
    prov.update({
        "report_builder_version": __version__, "python": platform.python_version(),
        "evidence_blocks_present": [k for k, v in blocks.items() if v is not None],
        "thresholds_used": {k: (v or {}).get("thresholds") for k, v in blocks.items() if v is not None and v.get("thresholds")},
        "unc_input_note": "uncertainty variances in this report use the population form U = U_unb (T-1)/T",
    })
    mods = {"provided": (signal_audit or {}).get("input", {}).get("modalities_provided") or summary_in.get("modalities") or [],
            "missing": (signal_audit or {}).get("input", {}).get("modalities_missing") or [],
            "required_by_model": ["flair", "t1ce", "t2"]}
    return AuditReport(
        schema_version=SCHEMA_VERSION, input_validation=input_section, available_modalities=mods, geometry=geo, mri_signal=sig,
        uncertainty=unc, inconsistencies=cross, missing_evidence=missing, review_considerations=cons, counts=counts,
        provenance=prov, limitations=limits, scoring_policy=SCORING_POLICY, disclaimer=DISCLAIMER)


def report_from_result(res, extra_provenance: Mapping[str, Any] | None = None) -> AuditReport:
    """Convenience wrapper for a VolumeResult (read-only)."""
    rep = res.to_report()
    summary = {
        "shape": rep["geometry"]["shape"], "affine": rep["geometry"]["affine"], "voxel_sizes_mm": rep["geometry"]["voxel_sizes_mm"],
        "source_axcodes": rep["geometry"]["source_axcodes"], "model_axcodes": rep["geometry"]["model_axcodes"],
        "model_orientation_verified": False, "n_axial_slices": rep["slices"]["n_axial_slices"],
        "processed_slice_count": len(rep["slices"]["processed"]), "skipped_slices": rep["slices"]["skipped"],
        "modalities": ["flair", "t1ce", "t2"], "mask_voxels": rep["summary"]["mask_voxels"],
        "mc_dropout_enabled": rep["summary"]["mc_dropout_enabled"]}
    prov = {"model": rep["metadata"].get("model"), "preprocessing": rep["metadata"].get("preprocessing"),
            "restoration": rep["metadata"].get("restoration"), "inference": rep["metadata"].get("inference"),
            "pipeline_version": rep["metadata"].get("pipeline_version"), "output_geometry_check_passed": rep["output_geometry_check"].get("passed")}
    prov.update(extra_provenance or {})
    return build_audit_report(rep["findings"], rep["geometry_audit"], rep["signal_audit"], rep["uncertainty_audit"], rep["stability"], summary, prov)
