"""FastAPI service for TumorGuard. Run: uvicorn server:app"""
from __future__ import annotations

import base64
import io
import json
import logging
import shutil
import tempfile
import threading
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, File, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from tumorguard import __version__
from tumorguard.config import DROPOUT_RATE, MODALITIES, MODEL_INPUT_SIZE, Settings
from tumorguard.audit_report import build_audit_report, report_from_result
from tumorguard.evaluation import EvaluationConfig, evaluate_against_ground_truth
from tumorguard.geometry import GeometryConfig, analyze_mask
from tumorguard.geometry_cache import GeometryCache, cache_key, file_sha256
from tumorguard.signal import SignalConfig, analyze_signal
from tumorguard.stability import MAX_STABILITY_RUNS, run_stability
from tumorguard.inference import InputValidationError, load_mask, load_study, load_volume, predict_slice
from tumorguard.model import CheckpointError, LoadedModel, load_checkpoint
from tumorguard.schemas import (
    ArrayPayload, AuditReport, AuditReportRequest, ErrorItem, ErrorResponse, EvaluationResponse, GeometryAuditResponse,
    HealthResponse, MCDropoutEvidence, SignalAuditResponse,
    ModelInfoResponse, PredictResponse, VolumeResponse,
)
from tumorguard.volume import VolumeOptions, run_volume_inference, to_nifti_images

log = logging.getLogger("tumorguard")

DISCLAIMER = (
    "Research prototype. 2D binary whole-tumour segmentation of a single axial slice; "
    "not clinically validated and not a diagnostic device. MC Dropout statistics are raw "
    "model outputs, not calibrated reliability."
)
LIMITATIONS = [
    "2D model applied slice by slice (/predict/volume) or to one slice (/predict); not a native 3D network.",
    "Binary whole-tumour output only (BraTS labels >0 merged); no WT/TC/ET sub-regions.",
    "Trained/evaluated on BraTS 2020 slices; patient split of the checkpoint is not recorded.",
    "Model-space orientation (LPS) is an unverified assumption about the training arrays.",
    "Volume outputs are upsampled from 128x128 predictions; native-resolution accuracy is not established.",
    "MC Dropout uncertainty is uncalibrated and not validated against segmentation error.",
    "Geometry audit (components, volume, shape, provisional indicators) is implemented; its thresholds are provisional and not clinically validated.",
    "MRI signal analysis, inference-time uncertainty analysis and an evidence report are implemented; none is validated on real MRI data.",
    "No calibration, familiarity/OOD detection or combined reliability score is implemented (by design for the score).",
    "Not clinically validated.",
]


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    state: dict = {"loaded": None, "error": None, "lock": threading.Lock()}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            state["loaded"] = load_checkpoint(
                settings.checkpoint_path, settings.expected_checkpoint_sha256, settings.device
            )
            log.info("Loaded checkpoint %s", settings.checkpoint_path)
        except CheckpointError as exc:
            state["error"] = str(exc)
            log.error("Model not loaded: %s", exc)
        yield

    app = FastAPI(title="TumorGuard backend", version=__version__, lifespan=lifespan)
    app.state.tg = state
    app.state.settings = settings

    def err(status: int, *items: ErrorItem) -> JSONResponse:
        return JSONResponse(status_code=status, content=ErrorResponse(errors=list(items)).model_dump())

    def err_from(exc: InputValidationError, status: int = 400) -> JSONResponse:
        return err(status, *[ErrorItem(**i.__dict__) for i in exc.issues])

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError):
        items = [ErrorItem(code="invalid_parameter", message=e["msg"], field=".".join(map(str, e["loc"][1:])) or None)
                 for e in exc.errors()]
        return err(422, *items)

    @app.get("/health", response_model=HealthResponse)
    def health():
        loaded = state["loaded"] is not None
        return HealthResponse(status="ok" if loaded else "degraded", model_loaded=loaded, detail=state["error"])

    @app.get("/model/info", response_model=ModelInfoResponse)
    def model_info():
        lm: LoadedModel | None = state["loaded"]
        return ModelInfoResponse(
            model_loaded=lm is not None,
            architecture="2D U-Net with MC Dropout (TumorGuardUNet)",
            task="binary whole-tumour segmentation (2D; single slice or slice-by-slice volume)",
            input_channels=list(MODALITIES),
            input_size=MODEL_INPUT_SIZE,
            output="1 channel: tumour probability (sigmoid); label>0 vs background",
            dropout_rate=DROPOUT_RATE,
            parameter_count=lm.parameter_count if lm else None,
            checkpoint_path=str(lm.checkpoint_path) if lm else str(settings.checkpoint_path),
            checkpoint_sha256=lm.sha256 if lm else None,
            checkpoint_sha256_verified=lm.sha256_verified if lm else False,
            checkpoint_metadata=lm.metadata if lm else None,
            limitations=LIMITATIONS,
        )

    # ------------------------------------------------------------------ upload handling
    async def _save_upload(up: UploadFile, field: str, dest: Path) -> ErrorItem | None:
        name = (up.filename or "").lower()
        if not name:
            return ErrorItem(code="empty_filename", message=f"Empty file submitted for '{field}'.", field=field)
        if not (name.endswith(".nii") or name.endswith(".nii.gz")):
            return ErrorItem(code="invalid_file_type", message=f"'{field}' must be .nii or .nii.gz.", field=field)
        size = 0
        with open(dest, "wb") as out:
            while chunk := await up.read(1 << 20):
                size += len(chunk)
                if size > settings.max_upload_bytes_per_file:
                    return ErrorItem(code="file_too_large", field=field,
                                     message=f"'{field}' exceeds {settings.max_upload_bytes_per_file >> 20} MB limit.")
                out.write(chunk)
        if size == 0:
            return ErrorItem(code="empty_file", message=f"'{field}' is empty.", field=field)
        return None

    def _precheck(request: Request, files: dict, seg) -> JSONResponse | None:
        if seg is not None:  # ground truth must never be an inference input
            return err(400, ErrorItem(code="segmentation_not_allowed", field="seg",
                                      message="Ground-truth segmentation must not be supplied for inference."))
        clen = request.headers.get("content-length")
        if clen and clen.isdigit() and int(clen) > settings.max_upload_bytes_total + (1 << 20):
            return err(413, ErrorItem(code="request_too_large", message="Request body exceeds upload limit."))
        missing = [n for n, f in files.items() if f is None]
        if missing:
            return err(400, *[ErrorItem(code="missing_modality", field=n,
                                        message=f"Missing required modality '{n}'. Expected: {list(MODALITIES)}.")
                              for n in missing])
        return None

    async def _stage(files: dict, tmp: Path) -> tuple[dict, JSONResponse | None]:
        paths, errors = {}, []
        for name, up in files.items():
            suffix = ".nii.gz" if (up.filename or "").lower().endswith(".nii.gz") else ".nii"
            paths[name] = tmp / f"{name}{suffix}"
            e = await _save_upload(up, name, paths[name])
            if e:
                errors.append(e)
        if errors:
            return paths, err(413 if any(e.code == "file_too_large" for e in errors) else 400, *errors)
        return paths, None

    def _encode(arr: np.ndarray, dtype) -> ArrayPayload:
        a = np.ascontiguousarray(arr.astype(dtype))
        return ArrayPayload(shape=list(a.shape), dtype=a.dtype.str,
                            data=base64.b64encode(a.tobytes()).decode("ascii"))

    # ------------------------------------------------------------- single slice (Phase A)
    @app.post("/predict", response_model=PredictResponse, responses={400: {"model": ErrorResponse}})
    async def predict(
        request: Request,
        flair: UploadFile | None = File(None),
        t1ce: UploadFile | None = File(None),
        t2: UploadFile | None = File(None),
        seg: UploadFile | None = File(None),
        num_passes: int | None = Query(None, ge=2),
        slice_index: int | None = Query(None, ge=0),
    ):
        """Single axial slice. For whole volumes use POST /predict/volume."""
        files = {"flair": flair, "t1ce": t1ce, "t2": t2}
        if (r := _precheck(request, files, seg)) is not None:
            return r
        passes = num_passes if num_passes is not None else settings.mc_passes_default
        if passes > settings.mc_passes_max:
            return err(422, ErrorItem(code="invalid_parameter", field="num_passes",
                                      message=f"num_passes must be <= {settings.mc_passes_max}."))

        tmp = Path(tempfile.mkdtemp(prefix="tumorguard_"))
        try:
            paths, bad = await _stage(files, tmp)
            if bad is not None:
                return bad
            lm: LoadedModel | None = state["loaded"]

            def work():
                vols = load_study(paths, settings.max_voxels)
                if lm is None:
                    return None
                with state["lock"]:  # dropout mode is shared model state
                    return predict_slice(lm.model, vols, passes, slice_index, device=settings.device,
                                         model_axcodes=settings.model_axcodes, affine_atol=settings.affine_atol)

            try:
                res = await run_in_threadpool(work)
            except InputValidationError as exc:
                return err_from(exc)
            if res is None:
                return err(503, ErrorItem(code="model_unavailable", message=state["error"] or "Model not loaded."))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

        return PredictResponse(
            slice_index=res.slice_index,
            slice_selection=res.slice_selection,
            total_slices=res.n_axial_slices,
            original_shape=list(res.original_shape),
            model_input_size=MODEL_INPUT_SIZE,
            voxel_sizes={k: list(v) for k, v in res.voxel_sizes.items()},
            tumor_pixels_128=int(res.mask.sum()),
            mc_dropout=MCDropoutEvidence(
                num_passes=res.mc.num_passes,
                mean_variance=res.mc.mean_variance,
                mean_predictive_entropy_nats=res.mc.mean_entropy,
                max_pass_range=res.mc.max_pass_range,
                mc_mean_mask_pixels=int(res.mc_mask.sum()),
                note="Raw, uncalibrated statistics over the whole 128x128 slice (background included).",
            ),
            maps={
                "probability": _encode(res.probability, "<f4"),
                "mask": _encode(res.mask, "u1"),
                "mc_mean_probability": _encode(res.mc.mean_prob[0, 0].cpu().numpy(), "<f4"),
                "mc_variance": _encode(res.mc.variance[0, 0].cpu().numpy(), "<f4"),
                "mc_entropy": _encode(res.mc.entropy[0, 0].cpu().numpy(), "<f4"),
            },
            disclaimer=DISCLAIMER,
        )

    # ------------------------------------------------------------------ volume (Phase B)
    @app.post(
        "/predict/volume",
        response_model=VolumeResponse,
        responses={400: {"model": ErrorResponse}, 200: {"content": {"application/zip": {}}}},
    )
    async def predict_volume(
        request: Request,
        flair: UploadFile | None = File(None),
        t1ce: UploadFile | None = File(None),
        t2: UploadFile | None = File(None),
        seg: UploadFile | None = File(None),
        num_passes: int | None = Query(None, ge=0, description="MC Dropout passes; 0 disables, 1 is invalid"),
        batch_size: int | None = Query(None, ge=1),
        seed: int | None = Query(None, ge=0),
        format: Literal["json", "zip"] = Query("json", description="json: metadata only; zip: NIfTI volumes + report.json"),
        geometry: bool = Query(True, description="include the read-only 3D geometry audit of the predicted mask"),
        geometry_connectivity: int = Query(26, description="voxel connectivity for connected components: 6, 18 or 26"),
        signal: bool = Query(True, description="include the MRI signal analysis of the predicted mask (Phase D)"),
        uncertainty: bool = Query(True, description="include region-wise MC Dropout analysis when num_passes >= 2 (Phase E)"),
        stability_runs: int = Query(0, ge=0, description="0 = off; 2..5 = total MC runs (including the primary) for the stability analysis; each extra run is a full inference"),
        report: bool = Query(True, description="include the explainable audit report (Phase F)"),
    ):
        """Slice-by-slice 3D inference with spatial validation. Outputs are on the input grid/affine."""
        files = {"flair": flair, "t1ce": t1ce, "t2": t2}
        if (r := _precheck(request, files, seg)) is not None:
            return r
        passes = num_passes if num_passes is not None else settings.mc_passes_default
        if passes == 1 or passes > settings.mc_passes_max:
            return err(422, ErrorItem(code="invalid_parameter", field="num_passes",
                                      message=f"num_passes must be 0 (disabled) or between 2 and {settings.mc_passes_max}."))
        if geometry_connectivity not in (6, 18, 26):
            return err(422, ErrorItem(code="invalid_parameter", field="geometry_connectivity",
                                      message="geometry_connectivity must be 6, 18 or 26."))
        if stability_runs and (stability_runs < 2 or stability_runs > MAX_STABILITY_RUNS or passes < 2):
            return err(422, ErrorItem(code="invalid_parameter", field="stability_runs",
                                      message=f"stability_runs must be 0 or between 2 and {MAX_STABILITY_RUNS}, and needs num_passes >= 2."))
        bs = batch_size if batch_size is not None else settings.batch_size_default
        if bs > settings.batch_size_max:
            return err(422, ErrorItem(code="invalid_parameter", field="batch_size",
                                      message=f"batch_size must be <= {settings.batch_size_max}."))

        tmp = Path(tempfile.mkdtemp(prefix="tumorguard_"))
        try:
            paths, bad = await _stage(files, tmp)
            if bad is not None:
                return bad
            lm: LoadedModel | None = state["loaded"]
            opts = VolumeOptions(num_passes=passes, batch_size=bs, seed=seed, min_brain_fraction=settings.min_brain_fraction,
                                 model_axcodes=settings.model_axcodes, affine_atol=settings.affine_atol,
                                 geometry=geometry, geometry_config=GeometryConfig(connectivity=geometry_connectivity),
                                 signal=signal, uncertainty=uncertainty)

            def work():
                vols = load_study(paths, settings.max_voxels)  # validation before touching the model
                if lm is None:
                    return None
                identity = {
                    "architecture": "TumorGuardUNet (2D, 3-channel in, 1-channel out)",
                    "checkpoint_sha256": lm.sha256, "checkpoint_sha256_verified": lm.sha256_verified,
                    "checkpoint_epoch": lm.metadata.get("epoch"), "parameter_count": lm.parameter_count,
                }
                with state["lock"]:  # dropout mode is shared model state; one volume at a time
                    res = run_volume_inference(lm.model, vols, opts, settings.device, identity)
                    if stability_runs:
                        res.stability = run_stability(lm.model, vols, opts, res, stability_runs, settings.device, identity)
                full = res.to_report()
                if report:
                    full["audit_report"] = report_from_result(res).model_dump()
                if format == "zip":
                    buf = io.BytesIO()
                    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                        for n, img in to_nifti_images(res).items():
                            z.writestr(f"{n}.nii", img.to_bytes())
                        z.writestr("report.json", json.dumps(full, indent=2))
                    return buf.getvalue()
                return full

            try:
                out = await run_in_threadpool(work)
            except InputValidationError as exc:
                return err_from(exc)
            except Exception as exc:  # e.g. output geometry self-check failure
                log.exception("Volume inference failed")
                return err(500, ErrorItem(code="inference_failed", message=f"Volume inference failed: {exc}"))
            if out is None:
                return err(503, ErrorItem(code="model_unavailable", message=state["error"] or "Model not loaded."))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

        if format == "zip":
            return Response(content=out, media_type="application/zip",
                            headers={"Content-Disposition": 'attachment; filename="tumorguard_volume_outputs.zip"'})
        return VolumeResponse(**{**out, "findings": [ErrorItem(**f) for f in out["findings"]]})

    # ------------------------------------------------------------------ geometry (Phase C)
    geometry_cache = GeometryCache(max_entries=16)

    @app.post(
        "/geometry/analyze",
        response_model=GeometryAuditResponse,
        responses={400: {"model": ErrorResponse}},
    )
    async def geometry_analyze(
        request: Request,
        response: Response,
        mask: UploadFile | None = File(None, description="binary segmentation mask, .nii/.nii.gz (values 0/1)"),
        connectivity: int = Query(26, description="voxel connectivity for connected components: 6, 18 or 26"),
        config: str | None = Query(None, description="optional JSON object overriding PROVISIONAL geometry thresholds"),
    ):
        """Read-only geometry audit of an uploaded mask on its own grid/affine (no reorientation, resampling or model)."""
        if connectivity not in (6, 18, 26):
            return err(422, ErrorItem(code="invalid_parameter", field="connectivity",
                                      message="connectivity must be 6, 18 or 26."))
        if mask is None:
            return err(400, ErrorItem(code="missing_mask", field="mask", message="Upload a binary mask as 'mask'."))
        clen = request.headers.get("content-length")
        if clen and clen.isdigit() and int(clen) > settings.max_upload_bytes_per_file + (1 << 20):
            return err(413, ErrorItem(code="request_too_large", message="Request body exceeds upload limit."))
        try:
            overrides = json.loads(config) if config else {}
            if not isinstance(overrides, dict):
                raise ValueError("config must be a JSON object")
        except ValueError as exc:
            return err(422, ErrorItem(code="invalid_parameter", field="config", message=f"config is not a JSON object: {exc}"))
        tmp = Path(tempfile.mkdtemp(prefix="tumorguard_"))
        try:
            paths, bad = await _stage({"mask": mask}, tmp)
            if bad is not None:
                return bad

            def work():
                cfg = GeometryConfig.from_dict({"connectivity": connectivity, **overrides})
                key = cache_key(file_sha256(paths["mask"]), cfg, mask.filename, settings.max_voxels)
                hit = geometry_cache.get(key)
                if hit is not None:
                    return hit, True
                data, affine, zooms = load_mask(paths["mask"], "mask", settings.max_voxels)
                rep = analyze_mask(data, affine, cfg, context={"source": "uploaded mask, analysed on its own grid", "filename": mask.filename},
                                   max_voxels=settings.max_voxels)
                geometry_cache.put(key, rep)
                return rep, False

            try:
                audit, from_cache = await run_in_threadpool(work)
                response.headers["X-TumorGuard-Cache"] = "hit" if from_cache else "miss"
            except InputValidationError as exc:
                return err_from(exc)
            except Exception as exc:
                log.exception("Geometry analysis failed")
                return err(500, ErrorItem(code="geometry_failed", message=f"Geometry analysis failed: {exc}"))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        return GeometryAuditResponse(audit=audit, disclaimer=audit["disclaimer"])

    # ------------------------------------------------------------------ signal / evaluation / report (Phases D-F)
    def _too_large(request: Request):
        clen = request.headers.get("content-length")
        if clen and clen.isdigit() and int(clen) > settings.max_upload_bytes_total + (1 << 20):
            return err(413, ErrorItem(code="request_too_large", message="Request body exceeds upload limit."))
        return None

    def _json_obj(text: str | None, field: str):
        try:
            d = json.loads(text) if text else {}
            if not isinstance(d, dict):
                raise ValueError("must be a JSON object")
            return d, None
        except ValueError as exc:
            return None, err(422, ErrorItem(code="invalid_parameter", field=field, message=f"{field} is not a JSON object: {exc}"))

    @app.post("/signal/analyze", response_model=SignalAuditResponse, responses={400: {"model": ErrorResponse}})
    async def signal_analyze(
        request: Request,
        mask: UploadFile | None = File(None, description="binary predicted mask, .nii/.nii.gz (values 0/1)"),
        flair: UploadFile | None = File(None),
        t1ce: UploadFile | None = File(None),
        t2: UploadFile | None = File(None),
        config: str | None = Query(None, description="optional JSON object overriding PROVISIONAL signal settings"),
    ):
        """Read-only signal analysis of a mask against any subset of FLAIR/T1ce/T2 on a shared grid (no resampling)."""
        if (r := _too_large(request)) is not None:
            return r
        if mask is None:
            return err(400, ErrorItem(code="missing_mask", field="mask", message="Upload a binary mask as 'mask'."))
        mods = {k: v for k, v in (("flair", flair), ("t1ce", t1ce), ("t2", t2)) if v is not None}
        if not mods:
            return err(400, ErrorItem(code="no_modalities", message="Upload at least one of flair, t1ce, t2."))
        overrides, bad = _json_obj(config, "config")
        if bad is not None:
            return bad
        tmp = Path(tempfile.mkdtemp(prefix="tumorguard_"))
        try:
            paths, bad = await _stage({"mask": mask, **mods}, tmp)
            if bad is not None:
                return bad

            def work():
                cfg = SignalConfig.from_dict(overrides)
                m, m_aff, _ = load_mask(paths["mask"], "mask", settings.max_voxels)
                vols = {k: load_volume(paths[k], k, settings.max_voxels, allow_degenerate=True) for k in mods}
                return analyze_signal({k: v.data for k, v in vols.items()}, m, m_aff, cfg,
                                      modality_affines={k: v.affine for k, v in vols.items()},
                                      context={"source": "uploaded mask and MRI volumes, analysed as supplied"}, max_voxels=settings.max_voxels)

            try:
                audit = await run_in_threadpool(work)
            except InputValidationError as exc:
                return err_from(exc)
            except Exception as exc:
                log.exception("Signal analysis failed")
                return err(500, ErrorItem(code="signal_failed", message=f"Signal analysis failed: {exc}"))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        return SignalAuditResponse(audit=audit, disclaimer=audit["disclaimer"])

    @app.post("/evaluate/ground-truth", response_model=EvaluationResponse, responses={400: {"model": ErrorResponse}})
    async def evaluate_ground_truth(
        request: Request,
        prediction: UploadFile | None = File(None, description="predicted binary mask (e.g. tumor_mask.nii from /predict/volume zip)"),
        ground_truth: UploadFile | None = File(None, description="reference segmentation on the same grid"),
        mc_variance: UploadFile | None = File(None, description="optional mc_variance.nii (unbiased form) from /predict/volume"),
        mc_mean_probability: UploadFile | None = File(None, description="optional mc_mean_probability.nii"),
        slice_available: UploadFile | None = File(None, description="optional slice_available.nii (processed-slice mask)"),
        num_passes: int | None = Query(None, ge=2, description="MC passes T used for mc_variance (required with mc_variance)"),
        binarize_ground_truth: bool = Query(False, description="treat ground-truth labels > 0 as tumour (explicit opt-in for BraTS multi-label masks)"),
        config: str | None = Query(None, description="optional JSON object overriding evaluation settings"),
    ):
        """Per-case comparison with a reference mask. The ONLY endpoint that accepts ground truth; never used for inference."""
        if (r := _too_large(request)) is not None:
            return r
        files = {"prediction": prediction, "ground_truth": ground_truth, "mc_variance": mc_variance,
                 "mc_mean_probability": mc_mean_probability, "slice_available": slice_available}
        missing = [k for k in ("prediction", "ground_truth") if files[k] is None]
        if missing:
            return err(400, *[ErrorItem(code="missing_file", field=k, message=f"Upload '{k}'.") for k in missing])
        if mc_variance is not None and num_passes is None:
            return err(422, ErrorItem(code="invalid_parameter", field="num_passes", message="num_passes (>= 2) is required with mc_variance."))
        overrides, bad = _json_obj(config, "config")
        if bad is not None:
            return bad
        given = {k: v for k, v in files.items() if v is not None}
        tmp = Path(tempfile.mkdtemp(prefix="tumorguard_"))
        try:
            paths, bad = await _stage(given, tmp)
            if bad is not None:
                return bad

            def work():
                cfg = EvaluationConfig.from_dict(overrides)
                p, p_aff, _ = load_mask(paths["prediction"], "prediction", settings.max_voxels)
                g, g_aff, _ = load_mask(paths["ground_truth"], "ground_truth", settings.max_voxels)
                kw = {}
                if "mc_variance" in paths:
                    kw["mc_variance_unbiased"] = load_mask(paths["mc_variance"], "mc_variance", settings.max_voxels)[0].astype("float32")
                    kw["num_passes"] = num_passes
                if "mc_mean_probability" in paths:
                    kw["mc_mean_probability"] = load_mask(paths["mc_mean_probability"], "mc_mean_probability", settings.max_voxels)[0].astype("float32")
                if "slice_available" in paths:
                    kw["available"] = load_mask(paths["slice_available"], "slice_available", settings.max_voxels)[0]
                return evaluate_against_ground_truth(p, g, p_aff, gt_affine=g_aff, gt_binarize_positive=binarize_ground_truth, config=cfg,
                                                     max_voxels=settings.max_voxels, **kw)

            try:
                ev = await run_in_threadpool(work)
            except InputValidationError as exc:
                return err_from(exc)
            except Exception as exc:
                log.exception("Evaluation failed")
                return err(500, ErrorItem(code="evaluation_failed", message=f"Evaluation failed: {exc}"))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        return EvaluationResponse(evaluation=ev, disclaimer=ev["disclaimer"])

    @app.post("/audit/report", response_model=AuditReport)
    def audit_report(body: AuditReportRequest):
        """Assemble the explainable audit report from previously computed evidence blocks. Nothing is recomputed."""
        try:
            return build_audit_report([f.model_dump() for f in body.findings], body.geometry_audit, body.signal_audit,
                                      body.uncertainty_audit, body.stability, body.input_summary, body.provenance)
        except (KeyError, TypeError) as exc:  # malformed evidence block
            return err(422, ErrorItem(code="invalid_evidence_block", message=f"An evidence block is malformed: {exc!r}"))

    return app


app = create_app()
