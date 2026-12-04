import { useState } from 'react';
import { Status, type StatusKind } from './Status';

interface Step { title: string; short: string; detail: string; status: StatusKind; label?: string }
const STEPS: Step[] = [
  { title: 'MRI Input', short: 'FLAIR, T1ce, T2', status: 'implemented',
    detail: 'Three co-registered NIfTI volumes of one study are uploaded: FLAIR, T1-weighted post-contrast (T1ce) and T2. These are the three sequences the model was trained on.' },
  { title: 'Input Integrity Validation', short: 'Before the model runs', status: 'implemented',
    detail: 'Every file is checked for readability, dimensions, finite values, spacing and a valid affine; the three modalities must agree in shape, orientation and affine. Errors stop the run with every problem listed; warnings are carried into the report.' },
  { title: 'Preprocessing', short: 'Orientation and scaling', status: 'implemented',
    detail: 'Volumes are permuted or flipped (never resampled) into the model orientation. Axial slices containing brain are selected, intensity-normalised per slice over non-zero voxels and resized to 128 × 128.' },
  { title: 'U-Net Segmentation', short: 'Binary whole tumour', status: 'implemented',
    detail: 'A 2D U-Net predicts one channel per slice: a binary whole-tumour mask. It does not separate tumour sub-regions. Slices are reassembled and restored to the original voxel grid.' },
  { title: 'MC Dropout Analysis', short: 'Repeated stochastic passes', status: 'implemented',
    detail: 'Dropout stays active during inference and the model is run several times (10 by default). The spread of the outputs gives mean probability, variance and entropy maps. Variability is not calibration: low uncertainty does not prove the prediction is correct.' },
  { title: 'Geometric Examination', short: 'Shape in physical units', status: 'tested-synthetic', label: 'Implemented · synthetic tests only',
    detail: 'The final mask is examined in 3D on its own grid: connected components, volumes in mm³, surface area and shape measures, all from the affine. Tested on synthetic masks; not yet validated on real MRI. Signal analysis and region-wise uncertainty modules sit alongside it and are in development.' },
  { title: 'Audit Report', short: 'Evidence, not a verdict', status: 'developing', label: 'Prototype · in development',
    detail: 'A structured report lists each observation with its source, the provisional threshold that raised it and what it cannot tell. It computes no combined reliability score and never labels a prediction right or wrong. Fuller explanatory reasoning is in development.' },
  { title: 'Specialist Review', short: 'A person decides', status: 'human',
    detail: 'The mask, the uncertainty maps and the report go to a qualified specialist. TumorGuard does not diagnose; it helps decide where to look more closely.' },
];

export function WorkflowSection() {
  const [active, setActive] = useState(0);
  const s = STEPS[active];
  const onKey = (e: React.KeyboardEvent) => {
    const k = e.key; let n = active;
    if (k === 'ArrowRight' || k === 'ArrowDown') n = (active + 1) % STEPS.length;
    else if (k === 'ArrowLeft' || k === 'ArrowUp') n = (active + STEPS.length - 1) % STEPS.length;
    else if (k === 'Home') n = 0; else if (k === 'End') n = STEPS.length - 1; else return;
    e.preventDefault(); setActive(n);
    (document.getElementById(`lp-step-${n}`) as HTMLButtonElement | null)?.focus();
  };
  return (
    <section className="lp-section lp-flow" id="how-it-works" aria-labelledby="lp-flow-title">
      <div className="lp-wrap">
        <div className="lp-section-head" data-reveal>
          <p className="lp-eyebrow">How it works</p>
          <h2 id="lp-flow-title">From MRI input to <em>evidence-based review</em></h2>
          <p className="lp-sub">Eight stages, from upload to a specialist’s decision. Select a stage for detail.</p>
        </div>
        <div className="lp-flow-body" data-reveal>
          <div className="lp-steps" role="tablist" aria-label="Pipeline stages" aria-orientation="horizontal" onKeyDown={onKey}>
            {STEPS.map((x, i) => (
              <button key={x.title} id={`lp-step-${i}`} type="button" role="tab" aria-selected={i === active} aria-controls="lp-step-panel"
                tabIndex={i === active ? 0 : -1} className={`lp-step lp-step-${x.status} ${i < active ? 'is-past' : ''}`} onClick={() => setActive(i)}>
                <span className="lp-step-n">{i + 1}</span>
                <span className="lp-step-t">{x.title}</span>
                <span className="lp-step-s">{x.short}</span>
              </button>
            ))}
          </div>
          <div className="lp-step-panel" id="lp-step-panel" role="tabpanel" aria-labelledby={`lp-step-${active}`}>
            <div key={active} className="lp-step-detail">
              <p className="lp-step-count">Stage {active + 1} of {STEPS.length}</p>
              <h3>{s.title}</h3>
              <p>{s.detail}</p>
              <Status kind={s.status}>{s.label}</Status>
            </div>
            <ul className="lp-legend" aria-label="Status legend">
              <li><Status kind="implemented" /> working in the current prototype</li>
              <li><Status kind="tested-synthetic">Synthetic tests only</Status> implemented, not validated on real MRI</li>
              <li><Status kind="developing" /> partial prototype, still changing</li>
            </ul>
          </div>
        </div>
      </div>
    </section>
  );
}
