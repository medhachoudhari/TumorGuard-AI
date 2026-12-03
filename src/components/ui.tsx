import { useId, useRef, useState, type ChangeEvent, type DragEvent, type ReactNode } from 'react';
import { AlertTriangle, CheckCircle2, CircleDashed, Info, Loader2, Upload, XCircle } from 'lucide-react';
import { Link } from 'react-router-dom';
import type { AuditWarning, ErrorItem, Observation, WarningCategory } from '../api/types';
import { useCases, type CaseRecord } from '../state/cases';
import { bytes, dash, humanize, num } from '../lib/format';

// ------------------------------------------------------------------------------------------- status
export type Tone = 'ok' | 'warn' | 'bad' | 'idle' | 'info';
export function StatusDot({ tone, label }: { tone: Tone; label: string }) {
  return <span className={`status-dot tone-${tone}`}><i aria-hidden />{label}</span>;
}
export function Badge({ tone = 'idle', children }: { tone?: Tone; children: ReactNode }) { return <span className={`badge tone-${tone}`}>{children}</span>; }

export const CATEGORY: Record<WarningCategory, { label: string; tone: Tone }> = {
  observed_evidence: { label: 'Observed evidence', tone: 'info' },
  potential_concern: { label: 'Potential concern', tone: 'warn' },
  unavailable_evidence: { label: 'Unavailable evidence', tone: 'idle' },
};
/** Phase C–E observation categories use their own vocabulary; map them onto the three report categories. */
export function categoryOf(raw: string): WarningCategory {
  if (raw.startsWith('potential')) return 'potential_concern';
  if (raw === 'unable_to_assess' || raw.startsWith('unavailable')) return 'unavailable_evidence';
  return 'observed_evidence';
}

// ------------------------------------------------------------------------------------------- layout
export function PageHeader({ title, subtitle, actions }: { title: string; subtitle?: ReactNode; actions?: ReactNode }) {
  return (
    <header className="page-header">
      <div><h1>{title}</h1>{subtitle && <p className="muted">{subtitle}</p>}</div>
      {actions && <div className="page-actions">{actions}</div>}
    </header>
  );
}
export function Panel({ title, aside, children, className = '' }: { title?: ReactNode; aside?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={`panel ${className}`}>
      {(title || aside) && <div className="panel-head"><h2>{title}</h2>{aside && <div className="panel-aside">{aside}</div>}</div>}
      <div className="panel-body">{children}</div>
    </section>
  );
}
export function Note({ children, tone = 'info' }: { children: ReactNode; tone?: Tone }) {
  const Icon = tone === 'warn' ? AlertTriangle : tone === 'bad' ? XCircle : Info;
  return <div className={`note tone-${tone}`} role={tone === 'bad' ? 'alert' : undefined}><Icon size={16} aria-hidden /><div>{children}</div></div>;
}
export const ResearchNotice = () => (
  <Note tone="warn"><strong>Research prototype.</strong> Not a medical device and not clinically validated. Nothing on this screen is a diagnosis, a tumour grade or a statement that a segmentation is correct or incorrect.</Note>
);

// ------------------------------------------------------------------------------------------- states
export function EmptyState({ title, children, action }: { title: string; children?: ReactNode; action?: ReactNode }) {
  return <div className="empty"><CircleDashed size={26} aria-hidden /><h3>{title}</h3>{children && <p className="muted">{children}</p>}{action}</div>;
}
export function ErrorState({ error, title = 'Request failed', onRetry }: { error: unknown; title?: string; onRetry?: () => void }) {
  const items: ErrorItem[] = (error as { items?: ErrorItem[] } | null)?.items ?? [];
  const message = error instanceof Error ? error.message : String(error);
  return (
    <div className="error-state" role="alert">
      <XCircle size={18} aria-hidden />
      <div><strong>{title}</strong><p>{message}</p>
        {items.length > 1 && <ul>{items.map((i, k) => <li key={k}><code>{i.code}</code> {i.message}</li>)}</ul>}
        {onRetry && <button className="btn btn-sm" onClick={onRetry}>Retry</button>}</div>
    </div>
  );
}
export function Loading({ label = 'Loading' }: { label?: string }) { return <div className="loading" role="status"><Loader2 className="spin" size={18} aria-hidden />{label}…</div>; }
export function ProgressBar({ value, label }: { value: number | null; label: string }) {
  return (
    <div className="progress" role="progressbar" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={value === null ? undefined : Math.round(value)}>
      <div className={value === null ? 'bar indeterminate' : 'bar'} style={value === null ? undefined : { width: `${Math.min(100, Math.max(0, value))}%` }} />
    </div>
  );
}

// ------------------------------------------------------------------------------------------- metrics
export function Metric({ label, value, unit, hint }: { label: string; value: ReactNode; unit?: string; hint?: string }) {
  return (
    <div className="metric" title={hint}>
      <dt>{label}</dt>
      <dd><span className="mono">{value}</span>{unit && <span className="unit">{unit}</span>}</dd>
      {hint && <small className="muted">{hint}</small>}
    </div>
  );
}
export const MetricGrid = ({ children }: { children: ReactNode }) => <dl className="metric-grid">{children}</dl>;
export function KV({ rows }: { rows: [string, ReactNode][] }) {
  return <table className="kv"><tbody>{rows.map(([k, v]) => <tr key={k}><th scope="row">{k}</th><td className="mono">{v}</td></tr>)}</tbody></table>;
}
export function Definition({ term, children }: { term: string; children: ReactNode }) {
  return <details className="definition"><summary>{term}</summary><div>{children}</div></details>;
}

// ------------------------------------------------------------------------------------------- warnings
type AnyWarning = Pick<AuditWarning, 'title' | 'explanation'> & { id?: string; category: WarningCategory; measured?: Record<string, unknown>; thresholds?: AuditWarning['thresholds']; limitations?: string[]; evidence_paths?: string[]; related_ids?: string[] };

export function toWarning(o: Observation): AnyWarning {
  const th = Object.entries(o.thresholds ?? {}).map(([name, t]) => ({ name, value: t.value, provisional: t.provisional, clinically_validated: t.clinically_validated }));
  return { id: o.code, category: categoryOf(o.category), title: o.title, explanation: o.explanation, measured: o.evidence, thresholds: th };
}

export function Warning({ w }: { w: AnyWarning }) {
  const c = CATEGORY[w.category];
  const measured = Object.entries(w.measured ?? {});
  return (
    <li className={`warning cat-${w.category}`}>
      <div className="warning-head">
        <Badge tone={c.tone}>{c.label}</Badge>
        <strong>{w.title}</strong>
        {w.id && <code className="wid">{w.id}</code>}
      </div>
      <p>{w.explanation}</p>
      {measured.length > 0 && (
        <details><summary>Measured evidence</summary>
          <table className="kv compact"><tbody>{measured.map(([k, v]) => <tr key={k}><th scope="row">{humanize(k)}</th><td className="mono">{renderValue(v)}</td></tr>)}</tbody></table>
        </details>
      )}
      {w.thresholds && w.thresholds.length > 0 && (
        <p className="thresholds">Configured threshold{w.thresholds.length > 1 ? 's' : ''}: {w.thresholds.map((t) => <span key={t.name} className="chip">{t.name} = <span className="mono">{String(t.value)}</span>{t.provisional && ' · provisional'}{!t.clinically_validated && ' · not clinically validated'}</span>)}</p>
      )}
      {w.limitations && w.limitations.length > 0 && <details><summary>Limitations of this evidence</summary><ul>{w.limitations.map((l, i) => <li key={i}>{l}</li>)}</ul></details>}
      {w.evidence_paths && w.evidence_paths.length > 0 && <p className="muted small">Source: {w.evidence_paths.map((p) => <code key={p}>{p}</code>)}</p>}
    </li>
  );
}
export function WarningList({ items, empty }: { items: AnyWarning[]; empty: string }) {
  if (!items.length) return <p className="muted">{empty}</p>;
  return <ul className="warning-list">{items.map((w, i) => <Warning key={(w.id ?? '') + i} w={w} />)}</ul>;
}
export function ObservationList({ obs, empty = 'No observations were produced.' }: { obs: Observation[]; empty?: string }) { return <WarningList items={obs.map(toWarning)} empty={empty} />; }

export function renderValue(v: unknown): ReactNode {
  if (v === null || v === undefined) return dash;
  if (typeof v === 'number') return num(v, 4);
  if (typeof v === 'boolean') return v ? 'yes' : 'no';
  if (typeof v === 'string') return v;
  if (Array.isArray(v) && v.every((x) => typeof x !== 'object' || x === null)) return `[${v.map((x) => (typeof x === 'number' ? num(x, 3) : String(x))).join(', ')}]`;
  return <pre className="json">{JSON.stringify(v, null, 1)}</pre>;
}

// ------------------------------------------------------------------------------------------- cases
export function CaseStatusBadge({ status }: { status: CaseRecord['status'] }) {
  const m: Record<CaseRecord['status'], [Tone, string]> = { draft: ['idle', 'Awaiting MRI input'], files_ready: ['info', 'Files ready'], analysing: ['warn', 'Analysing'], complete: ['ok', 'Analysis complete'], failed: ['bad', 'Failed'] };
  return <Badge tone={m[status][0]}>{m[status][1]}</Badge>;
}
export function CaseSelector({ onlyComplete = false }: { onlyComplete?: boolean }) {
  const { cases, current, setCurrent } = useCases();
  const list = onlyComplete ? cases.filter((c) => c.status === 'complete') : cases;
  const id = useId();
  return (
    <label className="case-select" htmlFor={id}>
      <span>Case</span>
      <select id={id} value={current?.id ?? ''} onChange={(e) => setCurrent(e.target.value || null)}>
        <option value="">{list.length ? 'Select a case…' : 'No cases'}</option>
        {list.map((c) => <option key={c.id} value={c.id}>{c.id}</option>)}
      </select>
    </label>
  );
}
/** Wraps a lab page: shows the selector and an honest empty state until a case with a completed analysis is selected. */
export function CaseGate({ title, subtitle, children, need = 'analysis' }: { title: string; subtitle?: ReactNode; need?: 'analysis' | 'volumes'; children: (c: CaseRecord & { report: NonNullable<CaseRecord['report']> }) => ReactNode }) {
  const { current, cases } = useCases();
  const ready = current && current.status === 'complete' && current.report ? (current as CaseRecord & { report: NonNullable<CaseRecord['report']> }) : null;
  return (
    <>
      <PageHeader title={title} subtitle={subtitle} actions={<CaseSelector onlyComplete />} />
      <ResearchNotice />
      {ready ? children(ready) : (
        <Panel>
          <EmptyState title={!cases.length ? 'No cases yet' : !current ? 'No case selected' : current.status === 'failed' ? 'The analysis for this case failed' : current.status === 'analysing' ? 'Analysis in progress' : 'No analysis available for this case'}
            action={<Link className="btn btn-primary" to={current && current.status !== 'complete' ? '/analysis/new' : '/analysis/new'}>New analysis</Link>}>
            {need === 'analysis' ? 'Run an analysis on FLAIR, T1ce and T2 volumes to populate this workspace. No results are shown until the backend returns them.' : ''}
          </EmptyState>
        </Panel>
      )}
    </>
  );
}

// ------------------------------------------------------------------------------------------- file input
export function FileSlot({ label, hint, file, onFile, error, id, accept = '.nii,.nii.gz', required }: { label: string; hint?: string; file: File | null; onFile: (f: File | null) => void; error?: string[]; id: string; accept?: string; required?: boolean }) {
  const ref = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const pick = (e: ChangeEvent<HTMLInputElement>) => { onFile(e.target.files?.[0] ?? null); e.target.value = ''; };
  const drop = (e: DragEvent) => { e.preventDefault(); setOver(false); const f = e.dataTransfer.files?.[0]; if (f) onFile(f); };
  const bad = !!error?.length;
  return (
    <div className={`slot ${over ? 'over' : ''} ${bad ? 'bad' : file ? 'filled' : ''}`} onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)} onDrop={drop}>
      <label htmlFor={id}><span className="slot-label">{label}{required && <abbr title="required"> *</abbr>}</span>{hint && <small className="muted">{hint}</small>}</label>
      <input ref={ref} id={id} className="sr-only" type="file" accept={accept} onChange={pick} />
      {file ? (
        <div className="slot-file">
          {bad ? <XCircle size={16} aria-hidden /> : <CheckCircle2 size={16} aria-hidden />}
          <span className="slot-name" title={file.name}>{file.name}</span><span className="muted mono">{bytes(file.size)}</span>
          <button type="button" className="btn btn-sm" onClick={() => onFile(null)}>Remove</button>
        </div>
      ) : (
        <button type="button" className="btn slot-pick" onClick={() => ref.current?.click()}><Upload size={15} aria-hidden /> Choose file or drop here</button>
      )}
      {bad && <ul className="slot-errors" role="alert">{error!.map((e, i) => <li key={i}>{e}</li>)}</ul>}
    </div>
  );
}

// ------------------------------------------------------------------------------------------- charts (real data only)
export interface Bar { label: string; value: number | null | undefined; note?: string }
/** Horizontal bar chart on a linear axis from 0; bars with no value render as "not available" rather than zero. */
export function BarChart({ bars, unit, title, format = (v: number) => num(v, 4) }: { bars: Bar[]; unit?: string; title: string; format?: (v: number) => string }) {
  const max = Math.max(...bars.map((b) => (typeof b.value === 'number' && Number.isFinite(b.value) ? b.value : 0)), 0);
  return (
    <figure className="chart" aria-label={title}>
      <figcaption>{title}{unit && <span className="muted"> ({unit})</span>}</figcaption>
      {bars.map((b) => {
        const ok = typeof b.value === 'number' && Number.isFinite(b.value);
        return (
          <div className="bar-row" key={b.label}>
            <span className="bar-label">{b.label}</span>
            <span className="bar-track">{ok && <span className="bar-fill" style={{ width: max > 0 ? `${Math.max(0.5, (b.value! / max) * 100)}%` : '0%' }} />}</span>
            <span className="bar-value mono">{ok ? format(b.value!) : 'not available'}</span>
          </div>
        );
      })}
    </figure>
  );
}
/** Overlaid histogram of two groups from backend-supplied bin edges and counts (shown as proportions of each group). */
export function Histogram({ edges, a, b, aLabel, bLabel, title }: { edges: number[]; a: number[]; b: number[]; aLabel: string; bLabel: string; title: string }) {
  const W = 360, H = 110, n = a.length;
  const sa = a.reduce((x, y) => x + y, 0) || 1, sb = b.reduce((x, y) => x + y, 0) || 1;
  const peak = Math.max(...a.map((v) => v / sa), ...b.map((v) => v / sb), 1e-9);
  const bw = W / n;
  return (
    <figure className="chart" aria-label={title}>
      <figcaption>{title}</figcaption>
      <svg viewBox={`0 0 ${W} ${H + 16}`} role="img" aria-label={title} className="hist">
        {a.map((v, i) => <rect key={`a${i}`} x={i * bw} width={bw - 0.5} y={H - (v / sa / peak) * H} height={(v / sa / peak) * H} className="h-a" />)}
        {b.map((v, i) => <rect key={`b${i}`} x={i * bw} width={bw - 0.5} y={H - (v / sb / peak) * H} height={(v / sb / peak) * H} className="h-b" />)}
        <line x1="0" x2={W} y1={H} y2={H} className="axis" />
        <text x="0" y={H + 12} className="tick">{num(edges[0], 1)}</text>
        <text x={W} y={H + 12} className="tick" textAnchor="end">{num(edges[edges.length - 1], 1)}</text>
      </svg>
      <div className="legend"><span><i className="sw h-a" />{aLabel}</span><span><i className="sw h-b" />{bLabel}</span><span className="muted">proportion of each group per bin</span></div>
    </figure>
  );
}
