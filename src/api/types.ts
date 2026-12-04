/** TypeScript mirrors of the FastAPI/Pydantic schemas (tumorguard/schemas.py) and the audit blocks they carry.
 *  Shapes were taken from real responses of the running backend. Fields the UI does not read are typed loosely. */

export type Modality = 'flair' | 't1ce' | 't2';
export const MODALITIES: readonly Modality[] = ['flair', 't1ce', 't2'] as const;
export const MODALITY_LABEL: Record<Modality, string> = { flair: 'FLAIR', t1ce: 'T1ce', t2: 'T2' };

export interface ErrorItem {
  code: string;
  message: string;
  field?: string | null;
  severity: string;
  details?: Record<string, unknown> | null;
}

export interface HealthResponse { status: 'ok' | 'degraded'; model_loaded: boolean; detail: string | null }

export interface ModelInfo {
  model_loaded: boolean;
  architecture: string;
  task: string;
  input_channels: string[];
  input_size: number;
  output: string;
  dropout_rate: number;
  parameter_count: number | null;
  checkpoint_path: string | null;
  checkpoint_sha256: string | null;
  checkpoint_sha256_verified: boolean;
  checkpoint_metadata: Record<string, unknown> | null;
  limitations: string[];
}

export type Matrix4 = number[][];
export interface Threshold { value: number | string; provisional: boolean; clinically_validated: boolean; meaning?: string }

// ---- audit blocks -----------------------------------------------------------------------------------------
export interface Observation {
  code: string;
  category: string;
  title: string;
  explanation: string;
  evidence: Record<string, unknown>;
  thresholds?: Record<string, Threshold>;
}
export interface BlockBase {
  schema: string;
  status: string;
  disclaimer: string;
  observations: Observation[];
  observation_counts: Record<string, number>;
  limitations: string[];
  thresholds: Record<string, Threshold>;
}

export interface GeometryComponent {
  id: number; voxels: number; volume_mm3: number; volume_cm3: number; fraction_of_total_volume: number;
  centroid_voxel: number[]; centroid_world_mm: number[];
  bbox_voxel: { min: number[]; max_inclusive: number[] };
  extent_mm_voxel_aligned_box: number[];
  bbox_world_mm: { min: number[]; max: number[] };
  principal_axis_lengths_mm?: number[];
  axial_slices: { first: number; last: number; count_spanned: number };
  touches_volume_edge: boolean; touches_unprocessed_slice: boolean;
  centroid_distance_to_largest_mm: number | null; min_voxel_distance_to_largest_mm: number | null;
  shape: {
    assessed: boolean; reason?: string; surface_area_mm2?: number; sphericity?: number; solidity?: number;
    elongation_ratio?: number; flatness_ratio?: number; aspect_ratio?: number; convex_hull_volume_mm3?: number;
    surface_to_volume_per_mm?: number; extent?: number; boundary_voxel_fraction?: number;
  };
}
export interface GeometryAudit extends BlockBase {
  input: { shape: number[]; affine: Matrix4; voxel_spacing_mm_by_array_axis: number[]; voxel_volume_mm3: number; axis_codes_from_affine: string[]; connectivity: number; mask_voxels: number };
  orientation: { note: string; axial_axis_code_index_increases_toward?: string };
  summary: {
    n_components: number; total_voxels: number; total_volume_mm3: number; total_volume_cm3: number;
    /** Absent when the mask is empty (status "empty"): the backend reports only the totals above. */
    largest_component_voxels: number; largest_component_volume_mm3: number; largest_component_fraction: number | null;
    fragmentation_index_1_minus_largest_fraction: number; small_isolated_component_count: number;
    edge_touching_component_count: number; components_listed: number;
  };
  components: GeometryComponent[];
  components_not_listed: number;
  /** null when the mask is empty (status "empty"). */
  spatial: {
    coordinate_note: string; centroid_voxel: number[]; centroid_world_mm: number[];
    bbox_voxel: { min: number[]; max_inclusive: number[] }; extent_mm_voxel_aligned_box: number[];
    bbox_world_mm: { min: number[]; max: number[] };
    axial_distribution: { slice_voxel_counts: number[]; first_slice: number; last_slice: number; occupied_slices: number; span_mm: number; max_gap_slices: number };
  } | null;
}

export interface RegionStats { n: number; mean?: number; median?: number; std?: number | null; mad?: number; min?: number; max?: number; p95?: number; percentiles?: Record<string, number>; n_total?: number; systematic_stride?: number }
export interface Contrast {
  median_difference: number; mean_difference: number; ratio_of_medians: number | null; cohens_d: number | null;
  robust_effect_mad_units: number | null; auc_inside_greater: number; separation: number; direction: string; auc_subsampled: boolean;
}
export interface ModalitySignal {
  status: string;
  validity: Record<string, unknown>;
  regions: { inside: RegionStats; ring: RegionStats; far_field: RegionStats };
  histogram?: { range: string; bin_edges: number[]; inside: { counts: number[] }; ring: { counts: number[] } };
  contrast_vs_ring: Contrast | null;
  contrast_vs_far_field: Contrast | null;
  mask_in_signal_void?: Record<string, unknown>;
  sample_size_warnings?: string[];
}
export interface SignalAudit extends BlockBase {
  input: { modalities_provided: string[]; modalities_missing: string[]; mask_voxels: number; spatial_compatibility: string };
  modalities: Partial<Record<Modality, ModalitySignal>>;
  regions_definition: { ring_mm: number; background_value: number };
}

export interface UncRegionStats { variance: RegionStats; mean_probability: RegionStats; entropy_nats: RegionStats }
export interface UncertaintyAudit extends BlockBase {
  definitions: { num_passes_T: number; mean_probability: string; predictive_variance: string; stored_variance_form: string; entropy: string; not_a_probability_of_error: boolean; calibrated: boolean };
  decisiveness?: { definition: string; indecisive_fraction_of_mask: number | null; indecisive_fraction_of_core: number | null; indecisive_fraction_of_boundary_band_inside: number | null };
  boundary_vs_core?: { mean_variance_boundary_band_over_core: number | null; note: string };
  deterministic_vs_mc_mask?: { dice_deterministic_vs_mc_mean_mask: number | null; voxels_deterministic: number; voxels_mc_mean: number; voxels_changed: number; construction: string; mean_variance_at_changed_voxels?: number | null; mean_variance_at_unchanged_mask_voxels?: number | null } | null;
  regions: Record<string, UncRegionStats | Record<string, unknown>>;
}
export interface StabilityAudit {
  schema: string; n_runs: number; num_passes_per_run: number; seeds: (number | null)[]; mask_definition: string;
  volumes_mm3: number[]; volume_mean_mm3: number; volume_std_mm3: number; volume_cv: number | null;
  pairwise_dice: { runs: number[]; dice: number | null }[]; min_pairwise_dice: number | null; mean_pairwise_dice: number | null;
  voxels_in_union: number; voxels_in_all_runs: number; voxels_unstable: number;
  uncertainty_vs_instability?: { auc_variance_detects_unstable: number | null; note: string };
  observations: Observation[]; limitations: string[];
  inference_configuration: { note: string };
}

// ---- Phase F report ----------------------------------------------------------------------------------------
export type WarningCategory = 'observed_evidence' | 'potential_concern' | 'unavailable_evidence';
export interface AuditThreshold { name: string; value: number | string; provisional: boolean; clinically_validated: boolean }
export interface AuditWarning {
  id: string; source: string; category: WarningCategory; title: string; explanation: string;
  measured: Record<string, unknown>; thresholds: AuditThreshold[]; limitations: string[]; evidence_paths: string[]; related_ids: string[];
}
export interface ReportSection { status: string; summary: Record<string, unknown>; observations: AuditWarning[] }
export interface AuditReport {
  schema_version: string; report_type: string;
  input_validation: ReportSection;
  available_modalities: { provided: string[]; missing: string[]; required_by_model: string[] };
  geometry: ReportSection; mri_signal: ReportSection; uncertainty: ReportSection;
  inconsistencies: AuditWarning[]; missing_evidence: AuditWarning[];
  review_considerations: { id: string; text: string; related_warning_ids: string[] }[];
  counts: Record<string, number>;
  provenance: Record<string, unknown>;
  limitations: string[]; scoring_policy: string; disclaimer: string;
}

// ---- /predict/volume report.json ---------------------------------------------------------------------------
export interface VolumeReport {
  geometry: { shape: number[]; affine: Matrix4; voxel_sizes_mm: number[]; source_axcodes: string[]; model_axcodes: string[]; axial_index_increases_toward_inferior: boolean };
  slices: { index_space: string; n_axial_slices: number; processed: number[]; skipped: number[] };
  summary: { mask_voxels: number; processed_slice_count: number; mc_dropout_enabled: boolean; uncertainty?: Record<string, unknown> };
  findings: ErrorItem[];
  metadata: {
    pipeline_version: string;
    model: { architecture: string; checkpoint_sha256: string | null; checkpoint_sha256_verified: boolean; checkpoint_epoch?: number; parameter_count?: number };
    preprocessing: { channel_order: string[]; model_orientation: string; model_orientation_verified: boolean; model_orientation_note: string };
    inference: { num_passes: number; batch_size: number; seed: number | null; device: string; threshold: number; seconds_total?: number };
  };
  provenance: { model_outputs: string[]; post_processing: string[]; analysis: string[]; not_applied: string[] };
  output_geometry_check: { passed: boolean };
  geometry_audit: GeometryAudit | null;
  signal_audit: SignalAudit | null;
  uncertainty_audit: UncertaintyAudit | null;
  stability: StabilityAudit | null;
  audit_report: AuditReport | null;
  disclaimer: string;
}

export interface AnalysisOptions { numPasses: number; seed: number | null; stabilityRuns: number; batchSize: number | null }

/** NIfTI volumes returned in the zip. Held in memory for the session only. */
export type OutputName = 'tumor_mask' | 'probability' | 'slice_available' | 'mc_mean_probability' | 'mc_variance' | 'mc_entropy';

export interface EvaluationResponse { status: 'success'; evaluation: Record<string, any>; disclaimer: string }
export interface GeometryResponse { status: 'success'; audit: GeometryAudit; disclaimer: string }
export interface SignalResponse { status: 'success'; audit: SignalAudit; disclaimer: string }
