"""Repeated-run stability of MC Dropout inference (Phase E, opt-in because every extra run is a full inference).

Run 0 is the primary result; extra runs repeat inference on the SAME inputs with different dropout seeds
(primary_seed + i, or 0 + i when the primary run was unseeded). Seeds are reported. The caller must serialise
model use (server.py holds the model lock)."""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping

import numpy as np

from .errors import issue as _issue
from .inference import LoadedVolume
from .uncertainty import UncertaintyConfig, stability_analysis
from .volume import VolumeOptions, VolumeResult, run_volume_inference

MAX_STABILITY_RUNS = 5


def run_stability(
    model,
    vols: Mapping[str, LoadedVolume],
    options: VolumeOptions,
    primary: VolumeResult,
    n_runs: int,
    device: str = "cpu",
    model_identity: Mapping[str, Any] | None = None,
    config: UncertaintyConfig | None = None,
) -> dict:
    if options.num_passes < 2 or primary.mc_variance is None:
        raise _issue("mc_dropout_disabled", "Stability analysis needs MC Dropout (num_passes >= 2).", "num_passes")
    if not 2 <= n_runs <= MAX_STABILITY_RUNS:
        raise _issue("bad_stability_runs", f"stability_runs must be between 2 and {MAX_STABILITY_RUNS} (total runs including the primary).", "stability_runs")
    base = options.seed if options.seed is not None else 0
    runs = [{"seed": options.seed, "mc_mean_probability": primary.mc_mean_probability, "mc_variance": primary.mc_variance,
             "num_passes": options.num_passes}]
    for i in range(1, n_runs):
        seed = base + i
        r = run_volume_inference(model, vols, replace(options, seed=seed, geometry=False, signal=False, uncertainty=False),
                                 device, model_identity)
        runs.append({"seed": seed, "mc_mean_probability": r.mc_mean_probability, "mc_variance": r.mc_variance,
                     "num_passes": options.num_passes})
        r.mask = r.probability = r.available = r.mc_entropy = None  # drop the arrays we do not need
    out = stability_analysis(runs, primary.affine, config)
    out["inference_configuration"] = {
        "num_passes": options.num_passes, "batch_size": options.batch_size, "primary_seed": options.seed, "extra_run_seeds": [r["seed"] for r in runs[1:]],
        "primary_run_reproducible": options.seed is not None,
        "note": "seeded runs are reproducible for a fixed batch size and device; changing batch_size changes the realised dropout masks"}
    return out
