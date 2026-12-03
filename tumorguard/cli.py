"""Command-line volume inference:  python -m tumorguard.cli --flair F --t1ce C --t2 T --out DIR"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import nibabel as nib

from .config import Settings
from .errors import InputValidationError
from .geometry import GeometryConfig
from .inference import load_study
from .model import load_checkpoint
from .audit_report import report_from_result
from .stability import run_stability
from .volume import VolumeOptions, run_volume_inference, to_nifti_images


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="TumorGuard 3D volume inference (research prototype).")
    for m in ("flair", "t1ce", "t2"):
        ap.add_argument(f"--{m}", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path, help="output directory (created)")
    ap.add_argument("--num-passes", type=int, default=None, help="MC Dropout passes; 0 disables")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-geometry", action="store_true", help="skip the 3D geometry audit")
    ap.add_argument("--no-signal", action="store_true", help="skip the MRI signal analysis")
    ap.add_argument("--no-uncertainty", action="store_true", help="skip the region-wise uncertainty analysis")
    ap.add_argument("--stability-runs", type=int, default=0, help="0=off; 2..5 total MC runs for the stability analysis (each extra run is a full inference)")
    ap.add_argument("--no-report", action="store_true", help="skip the explainable audit report")
    ap.add_argument("--geometry-connectivity", type=int, choices=(6, 18, 26), default=26)
    a = ap.parse_args(argv)

    s = Settings.from_env()
    opts = VolumeOptions(
        num_passes=s.mc_passes_default if a.num_passes is None else a.num_passes,
        batch_size=a.batch_size or s.batch_size_default, seed=a.seed,
        min_brain_fraction=s.min_brain_fraction, model_axcodes=s.model_axcodes, affine_atol=s.affine_atol,
        geometry=not a.no_geometry, signal=not a.no_signal, uncertainty=not a.no_uncertainty, geometry_config=GeometryConfig(connectivity=a.geometry_connectivity))
    try:
        loaded = load_checkpoint(s.checkpoint_path, s.expected_checkpoint_sha256, s.device)
        vols = load_study({"flair": a.flair, "t1ce": a.t1ce, "t2": a.t2}, s.max_voxels)
        res = run_volume_inference(loaded.model, vols, opts, s.device, {
            "checkpoint_sha256": loaded.sha256, "checkpoint_sha256_verified": loaded.sha256_verified,
            "checkpoint_epoch": loaded.metadata.get("epoch"), "parameter_count": loaded.parameter_count})
        if a.stability_runs:
            res.stability = run_stability(loaded.model, vols, opts, res, a.stability_runs, s.device)
    except InputValidationError as exc:
        for i in exc.issues:
            print(f"[{i.severity}] {i.code}: {i.message}", file=sys.stderr)
        return 2
    a.out.mkdir(parents=True, exist_ok=True)
    for name, img in to_nifti_images(res).items():
        nib.save(img, str(a.out / f"{name}.nii.gz"))
    full = res.to_report()
    if not a.no_report:
        audit = report_from_result(res).model_dump()
        full["audit_report"] = audit
        (a.out / "audit_report.json").write_text(json.dumps(audit, indent=2))
    (a.out / "report.json").write_text(json.dumps(full, indent=2))
    print(f"processed {len(res.processed_slices)}/{res.plan.model_shape[2]} slices, "
          f"{int(res.mask.sum())} mask voxels, {res.metadata['inference']['seconds_total']} s -> {a.out}")
    if res.geometry_audit:
        g, c = res.geometry_audit["summary"], res.geometry_audit["observation_counts"]
        print(f"geometry audit: {g['n_components']} component(s), {g['total_volume_cm3']:.3f} cm3; observations: "
              f"{c['normal_geometric_observation']} normal, {c['potential_geometry_concern']} potential concern(s), "
              f"{c['unable_to_assess']} unable to assess (provisional, not clinically validated)")
    if res.signal_audit:
        c = res.signal_audit["observation_counts"]
        print(f"signal audit: {c['observed_evidence']} observed, {c['potential_concern']} potential concern(s), {c['unavailable_evidence']} unavailable (provisional)")
    if res.uncertainty_audit:
        c = res.uncertainty_audit["observation_counts"]
        print(f"uncertainty audit: {c['observed_evidence']} observed, {c['potential_concern']} potential concern(s), {c['unavailable_evidence']} unavailable "
              "(raw MC Dropout statistics; not calibrated, not a probability of error)")
    if not a.no_report:
        c = audit["counts"]
        print(f"audit report: {c['potential_concern']} potential concern(s), {c['observed_evidence']} observed, {c['unavailable_evidence']} unavailable "
              f"({c['cross_source_inconsistencies']} cross-source); no reliability score is computed -> audit_report.json")
    for f in res.findings:
        print(f"[{f.severity}] {f.code}: {f.message}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
