export const dash = '—';
export function num(x: unknown, digits = 3): string {
  if (typeof x !== 'number' || !Number.isFinite(x)) return dash;
  if (x === 0) return '0';
  if (digits === 0) return Math.round(x).toLocaleString('en-US');
  const a = Math.abs(x);
  if (a >= 1e5 || a < 1e-3) return x.toExponential(2);
  return Number(x.toFixed(digits)).toLocaleString('en-US', { maximumFractionDigits: digits });
}
export const pct = (x: unknown, d = 1) => (typeof x === 'number' && Number.isFinite(x) ? `${(x * 100).toFixed(d)} %` : dash);
export const vec = (v: unknown, d = 1) => (Array.isArray(v) ? `(${v.map((x) => (typeof x === 'number' ? x.toFixed(d) : String(x))).join(', ')})` : dash);
export function bytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1 << 20) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1 << 20)).toFixed(1)} MB`;
}
export function when(iso: string | undefined): string {
  if (!iso) return dash;
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? dash : d.toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' });
}
export const humanize = (s: string) => s.replace(/[_-]+/g, ' ').replace(/^\w/, (c) => c.toUpperCase());
