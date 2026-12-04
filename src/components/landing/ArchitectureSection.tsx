import { FileCheck2, Layers3 } from 'lucide-react';
import { Status } from './Status';

const INPUT_CHECKS = [
  ['NIfTI file validation', 'Gzip integrity, NIfTI-1 header and readable voxel data are checked for every file.'],
  ['Required modalities', 'FLAIR, T1ce and T2 must all be present; every missing file is reported at once.'],
  ['Dimensions and values', 'Each volume must be 3D, non-empty, within the size limit and free of NaN or infinite voxels.'],
  ['Voxel spacing and affine', 'Spacing must be positive and finite, and the voxel-to-world affine must be valid.'],
  ['Spatial consistency', 'Shapes, orientations and affines must agree across modalities. Nothing is silently resampled.'],
  ['Before inference', 'Errors stop the run; warnings (oblique or non-reference geometry) travel with the result.'],
];
const PREDICTION_CHECKS: [string, string, React.ComponentProps<typeof Status>['kind'], string?][] = [
  ['U-Net segmentation', '2D U-Net, FLAIR + T1ce + T2 in, one binary whole-tumour mask out, restored to the original grid.', 'implemented'],
  ['MC Dropout variability', 'Repeated stochastic passes give mean probability, variance and entropy maps.', 'implemented'],
  ['3D geometric examination', 'Connected components, physical volumes and shape measures from the mask’s own affine.', 'tested-synthetic', 'Implemented · synthetic tests only, not validated on real MRI'],
  ['Evidence-based audit report', 'Findings grouped by source with the threshold and caveat behind each. No combined score.', 'developing', 'Prototype · in development'],
];

export function ArchitectureSection() {
  return (
    <section className="lp-section lp-arch" aria-labelledby="lp-arch-title">
      <div className="lp-wrap">
        <div className="lp-section-head lp-center" data-reveal>
          <p className="lp-eyebrow">Architecture</p>
          <h2 id="lp-arch-title">Two layers of <em>independent examination</em></h2>
          <p className="lp-sub">The input is checked before the model runs. The prediction is examined after it does. Each layer reports its own evidence.</p>
        </div>
        <div className="lp-pillars">
          <article className="lp-pillar" data-reveal>
            <div className="lp-pillar-top">
              <span className="lp-pillar-icon"><FileCheck2 size={22} strokeWidth={1.6} aria-hidden /></span>
              <div><p className="lp-pillar-n">Pillar 01</p><h3>MRI Input Integrity</h3></div>
              <Status kind="implemented" />
            </div>
            <p className="lp-pillar-lede">Is this the input the model was built for?</p>
            <dl className="lp-checks">
              {INPUT_CHECKS.map(([t, d]) => <div key={t}><dt>{t}</dt><dd>{d}</dd></div>)}
            </dl>
          </article>
          <div className="lp-pillar-link" aria-hidden><span /><i>then</i><span /></div>
          <article className="lp-pillar" data-reveal style={{ ['--d' as string]: '90ms' }}>
            <div className="lp-pillar-top">
              <span className="lp-pillar-icon"><Layers3 size={22} strokeWidth={1.6} aria-hidden /></span>
              <div><p className="lp-pillar-n">Pillar 02</p><h3>Prediction Verification</h3></div>
            </div>
            <p className="lp-pillar-lede">What does the evidence say about this prediction?</p>
            <ul className="lp-checks lp-checks-status">
              {PREDICTION_CHECKS.map(([t, d, k, label]) => (
                <li key={t}><div><strong>{t}</strong><span>{d}</span></div><Status kind={k}>{label}</Status></li>
              ))}
            </ul>
          </article>
        </div>
      </div>
    </section>
  );
}
