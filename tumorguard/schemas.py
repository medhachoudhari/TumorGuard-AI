"""Pydantic response models."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel


class ErrorItem(BaseModel):
    code: str
    message: str
    field: str | None = None
    severity: str = "error"
    details: dict | None = None


class ErrorResponse(BaseModel):
    status: Literal["error"] = "error"
    errors: list[ErrorItem]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    detail: str | None = None


class ModelInfoResponse(BaseModel):
    model_loaded: bool
    architecture: str
    task: str
    input_channels: list[str]
    input_size: int
    output: str
    dropout_rate: float
    parameter_count: int | None
    checkpoint_path: str | None
    checkpoint_sha256: str | None
    checkpoint_sha256_verified: bool
    checkpoint_metadata: dict | None
    limitations: list[str]


class ArrayPayload(BaseModel):
    shape: list[int]
    dtype: str
    encoding: Literal["base64-little-endian"] = "base64-little-endian"
    data: str


class MCDropoutEvidence(BaseModel):
    num_passes: int
    mean_variance: float
    mean_predictive_entropy_nats: float
    max_pass_range: float
    mc_mean_mask_pixels: int
    note: str


class PredictResponse(BaseModel):
    status: Literal["success"] = "success"
    slice_index: int
    slice_selection: str
    total_slices: int
    original_shape: list[int]
    model_input_size: int
    voxel_sizes: dict[str, list[float]]
    tumor_pixels_128: int
    mc_dropout: MCDropoutEvidence
    maps: dict[str, ArrayPayload]
    disclaimer: str


class VolumeResponse(BaseModel):
    """Metadata/summary for /predict/volume (format=json). Voxel arrays are delivered with format=zip."""

    status: Literal["success"] = "success"
    geometry: dict
    slices: dict
    summary: dict
    findings: list[ErrorItem]
    metadata: dict
    provenance: dict
    output_geometry_check: dict
    geometry_audit: dict | None = None  # additive (Phase C); null when disabled/failed
    signal_audit: dict | None = None  # additive (Phase D)
    uncertainty_audit: dict | None = None  # additive (Phase E); null when MC Dropout is off
    stability: dict | None = None  # additive (Phase E); only with stability_runs >= 2
    audit_report: dict | None = None  # additive (Phase F): AuditReport as a dict
    disclaimer: str


class GeometryAuditResponse(BaseModel):
    """POST /geometry/analyze: audit of an uploaded binary mask (see tumorguard.geometry for the schema)."""

    status: Literal["success"] = "success"
    audit: dict
    disclaimer: str


# ----------------------------------------------------------------------------------------------------
# Phase F: explainable audit report (evidence only; no combined reliability score, no clinical verdict)
# ----------------------------------------------------------------------------------------------------
Source = Literal["input_integrity", "processing", "geometry", "mri_signal", "uncertainty", "cross_source"]
Category = Literal["observed_evidence", "potential_concern", "unavailable_evidence"]


class AuditThreshold(BaseModel):
    name: str
    value: float | int | str
    provisional: bool = True
    clinically_validated: bool = False


class AuditWarning(BaseModel):
    """One observation with the evidence behind it. `id` is stable across versions for a given check."""

    id: str  # e.g. GEO-MULTIPLE-COMPONENTS, SIG-LOW-SEPARATION-ALL-MODALITIES
    source: Source
    category: Category
    title: str
    explanation: str
    measured: dict[str, Any] = {}  # measured values; empty when nothing was measured
    thresholds: list[AuditThreshold] = []  # configured thresholds used (all provisional), empty if none
    limitations: list[str]  # what this observation cannot tell
    evidence_paths: list[str] = []  # where the underlying numbers live in this report's sections
    related_ids: list[str] = []  # for cross-source items: the warnings combined


class AuditSection(BaseModel):
    status: Literal["available", "not_run", "failed", "unavailable"]
    summary: dict[str, Any] = {}
    observations: list[AuditWarning] = []


class ReviewConsideration(BaseModel):
    id: str
    text: str
    related_warning_ids: list[str]


class AuditReport(BaseModel):
    schema_version: str
    report_type: Literal["prediction_audit_evidence"] = "prediction_audit_evidence"
    input_validation: AuditSection
    available_modalities: dict[str, Any]
    geometry: AuditSection
    mri_signal: AuditSection
    uncertainty: AuditSection
    inconsistencies: list[AuditWarning]
    missing_evidence: list[AuditWarning]
    review_considerations: list[ReviewConsideration]
    counts: dict[str, int]  # tallies per category and source; deliberately NOT a score
    provenance: dict[str, Any]
    limitations: list[str]
    scoring_policy: str
    disclaimer: str


class AuditReportRequest(BaseModel):
    """Body of POST /audit/report: previously computed evidence blocks (each optional). Nothing is recomputed."""

    findings: list[ErrorItem] = []
    geometry_audit: dict | None = None
    signal_audit: dict | None = None
    uncertainty_audit: dict | None = None
    stability: dict | None = None
    input_summary: dict | None = None
    provenance: dict | None = None


class SignalAuditResponse(BaseModel):
    status: Literal["success"] = "success"
    audit: dict
    disclaimer: str


class EvaluationResponse(BaseModel):
    status: Literal["success"] = "success"
    evaluation: dict
    disclaimer: str
