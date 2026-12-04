import { ShieldAlert } from 'lucide-react';

const LIMITS = [
  ['Not a clinically validated diagnostic system', 'It is a research prototype and not a medical device.'],
  ['Does not replace specialist judgement', 'It informs review; a qualified person decides.'],
  ['Does not guarantee every error is detected', 'Absence of warnings is not evidence that a prediction is correct.'],
  ['Does not establish a diagnosis', 'No diagnosis, grade, stage or treatment advice is produced.'],
];
const PRINCIPLES = [
  'No combined “reliability score” that hides its inputs',
  'Every observation carries its source, threshold and caveat',
  'Thresholds are labelled provisional, not clinical',
  'Analyses never alter the mask or the probabilities',
];

export function ResearchSection() {
  return (
    <section className="lp-section lp-research" id="research" aria-labelledby="lp-research-title">
      <div className="lp-wrap">
        <div className="lp-research-card" data-reveal>
          <div className="lp-research-intro">
            <p className="lp-eyebrow">Research integrity</p>
            <h2 id="lp-research-title">Designed for evidence. <em>Not unsupported certainty.</em></h2>
            <p>
              TumorGuard is a research prototype that provides additional technical evidence when examining AI-generated brain MRI
              segmentation. It is designed to be honest about what it measures and about what it cannot know.
            </p>
            <ul className="lp-principles">{PRINCIPLES.map((p) => <li key={p}>{p}</li>)}</ul>
          </div>
          <div className="lp-limits">
            <p className="lp-limits-title"><ShieldAlert size={18} aria-hidden /> What TumorGuard is not</p>
            <ul>{LIMITS.map(([t, d]) => <li key={t}><strong>{t}</strong><span>{d}</span></li>)}</ul>
          </div>
        </div>
      </div>
    </section>
  );
}
