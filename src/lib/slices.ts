import type { VolumeReport } from '../api/types';

/** Display slice index (0-based, inferior → superior, as drawn by the viewer) at which the predicted mask has the most voxels.
 *  Derived from the geometry audit: `peak_slice` indexes the mask's own axial array axis, and the audit states whether that
 *  index grows toward S or I, so it is flipped when it grows toward I. Returns null when there is no mask or no audit. */
export function peakDisplaySlice(r: VolumeReport | undefined): number | null {
  const g = r?.geometry_audit;
  if (!g || !g.summary.total_voxels) return null;
  const n = g.spatial.axial_distribution.slice_voxel_counts.length;
  const counts = g.spatial.axial_distribution.slice_voxel_counts;
  if (!n) return null;
  let peak = 0;
  for (let i = 1; i < n; i++) if (counts[i] > counts[peak]) peak = i;
  const towards = g.orientation.axial_axis_code_index_increases_toward;
  return towards === 'I' ? n - 1 - peak : peak;
}
