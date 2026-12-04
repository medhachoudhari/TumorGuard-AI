const LENSES = [
  { q: 'How much does it overlap?', t: 'Segmentation overlap', d: 'Agreement with a reference mask drawn by an expert. Only possible when such a reference exists.' },
  { q: 'Where did the model hesitate?', t: 'Prediction uncertainty', d: 'Voxel-wise variance and entropy across MC Dropout passes. Variability, not calibrated confidence.' },
  { q: 'Does it hold when repeated?', t: 'Prediction stability', d: 'Agreement between repeated seeded runs. Stable is not the same as correct.' },
  { q: 'Is the shape plausible?', t: 'Geometric evidence', d: 'Components, volumes and shape measures in physical units. Evidence, not proof of clinical correctness.' },
  { q: 'What does an expert conclude?', t: 'Specialist review', d: 'The final judgement. Every other lens exists to inform it.' },
];
const METRICS: { n: string; f: string; d: string }[] = [
  { n: 'Dice score', f: '2 |P ∩ G| ⁄ (|P| + |G|)', d: 'Overlap between prediction P and reference G, from 0 (none) to 1 (identical). The most common segmentation metric.' },
  { n: 'IoU', f: '|P ∩ G| ⁄ |P ∪ G|', d: 'Intersection over union (Jaccard). Stricter than Dice for the same masks.' },
  { n: 'Precision', f: 'TP ⁄ (TP + FP)', d: 'Of the voxels predicted as tumour, the share that the reference also marks. Low precision means over-segmentation.' },
  { n: 'Recall', f: 'TP ⁄ (TP + FN)', d: 'Of the reference tumour voxels, the share the model found. Low recall means missed tumour.' },
  { n: 'HD95', f: '95th percentile surface distance', d: 'How far, in millimetres, the predicted boundary strays from the reference boundary, ignoring the worst 5 % of points.' },
];

export function ReliabilitySection() {
  return (
    <section className="lp-section lp-rel" aria-labelledby="lp-rel-title">
      <div className="lp-wrap">
        <div className="lp-section-head lp-center" data-reveal>
          <p className="lp-eyebrow">Reliability &amp; evaluation</p>
          <h2 id="lp-rel-title">Beyond a <em>segmentation mask</em></h2>
          <p className="lp-sub">A mask answers one question. Reviewing a prediction needs several, and each lens answers a different one.</p>
        </div>
        <ol className="lp-lenses" data-reveal>
          {LENSES.map((l, i) => (
            <li key={l.t} style={{ ['--d' as string]: `${i * 60}ms` }}>
              <span className="lp-lens-ring" aria-hidden />
              <p className="lp-lens-q">{l.q}</p>
              <h3>{l.t}</h3>
              <p>{l.d}</p>
            </li>
          ))}
        </ol>
        <div className="lp-metrics" data-reveal>
          <div className="lp-metrics-head">
            <h3>Segmentation evaluation metrics</h3>
            <p>Used when a prediction is compared with an expert reference mask.</p>
          </div>
          <dl>
            {METRICS.map((m) => (
              <div key={m.n} className="lp-metric">
                <dt>{m.n}</dt>
                <dd><code>{m.f}</code><span>{m.d}</span></dd>
              </div>
            ))}
          </dl>
          <p className="lp-honest">
            <strong>No performance figures are shown here, deliberately.</strong> TumorGuard’s evaluation module computes these
            metrics whenever a reference mask is supplied, but an independent patient-level evaluation of the current pipeline on
            real MRI has not been completed. Until it has, any headline score would be unsupported.
          </p>
        </div>
      </div>
    </section>
  );
}
