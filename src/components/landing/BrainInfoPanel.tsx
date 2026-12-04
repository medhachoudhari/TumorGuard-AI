import { X } from 'lucide-react';
import { REGIONS, REGION_BY_ID, type RegionId } from './regions';

export function BrainInfoPanel({ selected, onSelect, onClear }: { selected: RegionId | null; onSelect: (id: RegionId) => void; onClear: () => void }) {
  const r = selected ? REGION_BY_ID[selected] : null;
  return (
    <aside className="lp-panel" aria-label="Brain region information">
      <div className="lp-panel-head">
        <span className="lp-eyebrow">Anatomy explorer</span>
        <span className="lp-panel-tag">Educational</span>
      </div>
      <div className="lp-regions" role="group" aria-label="Brain regions">
        {REGIONS.map((x, i) => (
          <button key={x.id} type="button" className="lp-region-btn" aria-pressed={selected === x.id} onClick={() => onSelect(x.id)}>
            <span className="lp-region-key" aria-hidden>{i + 1}</span><span>{x.short}</span>
          </button>
        ))}
      </div>
      <div className="lp-panel-body" aria-live="polite" tabIndex={selected ? 0 : -1}>
        {r ? (
          <article key={r.id} className="lp-region-card">
            <header>
              <h3>{r.name}</h3>
              <button type="button" className="lp-icon-btn" onClick={onClear} aria-label="Clear selection and reset view"><X size={16} aria-hidden /></button>
            </header>
            <p className="lp-region-loc">{r.location}</p>
            <h4>Key functions</h4>
            <ul>{r.functions.map((f) => <li key={f}>{f}</li>)}</ul>
            <h4>Did you know</h4>
            <p>{r.science}</p>
            <h4>On MRI</h4>
            <p>{r.mri}</p>
          </article>
        ) : (
          <div className="lp-panel-empty">
            <p className="lp-hint"><span className="lp-pulse" aria-hidden />No region selected</p>
            <p>Click the model, or choose one of the six regions above, to see where it lies, what it does and how it appears on MRI.</p>
          </div>
        )}
      </div>
      <p className="lp-panel-note">
        Average adult brain (MNI ICBM152 template), not a patient scan. Region boundaries are approximate. This explorer is for
        education only and is not connected to TumorGuard’s analysis.
      </p>
    </aside>
  );
}
