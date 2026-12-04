import { CircleDashed, FileWarning, Focus, MessageSquareWarning, ScanSearch } from 'lucide-react';

const ISSUES = [
  { icon: FileWarning, title: 'Incorrect or mismatched inputs', body: 'A missing sequence, a misaligned modality or an unexpected orientation can change what the model sees before it predicts anything.' },
  { icon: CircleDashed, title: 'Potentially missed tumour regions', body: 'A clean-looking mask can still leave parts of the abnormality out. Absence in the mask is not evidence of absence in the scan.' },
  { icon: Focus, title: 'Boundary errors', body: 'Edges are where segmentations most often disagree with experts, and small boundary shifts can change measured volume noticeably.' },
  { icon: ScanSearch, title: 'Hidden uncertainty', body: 'A single binary mask shows no doubt at all. The model’s own variability stays invisible unless it is measured.' },
  { icon: MessageSquareWarning, title: 'No reviewable evidence', body: 'Specialists need to see why a prediction deserves a closer look, not a score they cannot trace back to anything.' },
];

export function ProblemSection() {
  return (
    <section className="lp-section lp-problem" id="overview" aria-labelledby="lp-problem-title">
      <div className="lp-wrap">
        <div className="lp-split">
          <div className="lp-section-head" data-reveal>
            <p className="lp-eyebrow">The problem</p>
            <h2 id="lp-problem-title">AI can predict. <em>But can we trust every prediction?</em></h2>
          </div>
          <div className="lp-problem-lede" data-reveal>
            <p>
              Segmentation networks produce a confident-looking outline for every scan they receive, including scans
              they were never designed for. The output does not say when the input was wrong, where the model hesitated,
              or which part of the outline deserves a second look.
            </p>
            <p className="lp-muted">
              TumorGuard is built to examine these situations. It surfaces evidence that may warrant review; it cannot
              guarantee that every failure is caught.
            </p>
          </div>
        </div>
        <ol className="lp-issues">
          {ISSUES.map(({ icon: Icon, title, body }, i) => (
            <li key={title} className="lp-issue" data-reveal style={{ ['--d' as string]: `${i * 70}ms` }}>
              <span className="lp-issue-n" aria-hidden>{String(i + 1).padStart(2, '0')}</span>
              <Icon size={22} strokeWidth={1.6} aria-hidden />
              <h3>{title}</h3>
              <p>{body}</p>
            </li>
          ))}
        </ol>
      </div>
    </section>
  );
}
