import { unzipSync } from 'fflate';
import type {
  AnalysisOptions, AuditReport, ErrorItem, EvaluationResponse, GeometryResponse, HealthResponse, Modality, ModelInfo,
  OutputName, SignalResponse, VolumeReport,
} from './types';

/** Base URL of the TumorGuard API. "/api" (default) goes through the Vite dev/preview proxy. */
export const API_BASE: string = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/+$/, '') || '/api';

export type ApiErrorKind = 'network' | 'http' | 'aborted' | 'parse';

/** Every failure of the service layer is an ApiError; nothing is swallowed. */
export class ApiError extends Error {
  constructor(public kind: ApiErrorKind, message: string, public status: number | null = null, public items: ErrorItem[] = []) {
    super(message);
    this.name = 'ApiError';
  }
}

function describe(kind: ApiErrorKind, items: ErrorItem[], fallback: string): string {
  if (items.length) return items.map((i) => (i.field ? `${i.field}: ${i.message}` : i.message)).join(' ');
  if (kind === 'network') return `Cannot reach the TumorGuard backend at ${API_BASE}. Is it running?`;
  return fallback;
}

function itemsFrom(body: unknown): ErrorItem[] {
  if (body && typeof body === 'object') {
    const b = body as { errors?: ErrorItem[]; detail?: unknown };
    if (Array.isArray(b.errors)) return b.errors;
    if (typeof b.detail === 'string') return [{ code: 'http_error', message: b.detail, severity: 'error' }];
  }
  return [];
}

interface RequestOpts { signal?: AbortSignal; onUploadProgress?: (loaded: number, total: number) => void; query?: Record<string, string | number | boolean | undefined | null> }

function url(path: string, query?: RequestOpts['query']): string {
  const q = Object.entries(query ?? {}).filter(([, v]) => v !== undefined && v !== null && v !== '').map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(String(v))}`);
  return `${API_BASE}${path}${q.length ? `?${q.join('&')}` : ''}`;
}

/** XMLHttpRequest rather than fetch only because fetch cannot report upload progress. */
function xhr(method: 'GET' | 'POST', path: string, body: FormData | string | null, responseType: 'json' | 'arraybuffer', opts: RequestOpts = {}, headers: Record<string, string> = {}): Promise<{ status: number; data: unknown; type: string }> {
  return new Promise((resolve, reject) => {
    const req = new XMLHttpRequest();
    req.open(method, url(path, opts.query));
    req.responseType = responseType;
    for (const [k, v] of Object.entries(headers)) req.setRequestHeader(k, v);
    if (opts.onUploadProgress) req.upload.onprogress = (e) => e.lengthComputable && opts.onUploadProgress!(e.loaded, e.total);
    req.onerror = () => reject(new ApiError('network', describe('network', [], ''), null));
    req.onabort = () => reject(new ApiError('aborted', 'The request was cancelled.'));
    req.ontimeout = () => reject(new ApiError('network', 'The request timed out.'));
    req.onload = () => {
      const type = req.getResponseHeader('content-type') ?? '';
      const ok = req.status >= 200 && req.status < 300;
      let data: unknown = req.response;
      if (!ok) {
        // error bodies are JSON even when a zip was requested
        try {
          data = responseType === 'arraybuffer' ? JSON.parse(new TextDecoder().decode(req.response as ArrayBuffer)) : req.response;
        } catch { data = null; }
        const items = itemsFrom(data);
        // The backend always answers errors with structured items. A bare 5xx therefore comes from the proxy/gateway: nothing is listening.
        const unreachable = items.length === 0 && req.status >= 500;
        const message = unreachable ? `Cannot reach the TumorGuard backend at ${API_BASE} (the proxy returned HTTP ${req.status}). Is it running?` : describe('http', items, `The backend answered HTTP ${req.status}.`);
        reject(new ApiError(unreachable ? 'network' : 'http', message, req.status, items));
        return;
      }
      resolve({ status: req.status, data, type });
    };
    if (opts.signal) {
      if (opts.signal.aborted) { reject(new ApiError('aborted', 'The request was cancelled.')); return; }
      opts.signal.addEventListener('abort', () => req.abort(), { once: true });
    }
    req.send(body);
  });
}

async function getJson<T>(path: string, opts?: RequestOpts): Promise<T> {
  const r = await xhr('GET', path, null, 'json', opts);
  if (r.data === null || typeof r.data !== 'object') throw new ApiError('parse', `Unexpected response from ${path}.`, r.status);
  return r.data as T;
}

async function postForm<T>(path: string, form: FormData, opts?: RequestOpts): Promise<T> {
  const r = await xhr('POST', path, form, 'json', opts);
  if (r.data === null || typeof r.data !== 'object') throw new ApiError('parse', `Unexpected response from ${path}.`, r.status);
  return r.data as T;
}

// ---------------------------------------------------------------------------------------------- endpoints
export const getHealth = (signal?: AbortSignal) => getJson<HealthResponse>('/health', { signal });
export const getModelInfo = (signal?: AbortSignal) => getJson<ModelInfo>('/model/info', { signal });

/** Route list from the backend's own OpenAPI document: used to show which evidence modules the server really exposes. */
export async function getRoutes(signal?: AbortSignal): Promise<string[]> {
  const spec = await getJson<{ paths?: Record<string, unknown> }>('/openapi.json', { signal });
  return Object.keys(spec.paths ?? {});
}

export interface VolumeOutputs { report: VolumeReport; volumes: Partial<Record<OutputName, Blob>> }

/** POST /predict/volume?format=zip. One inference returns the NIfTI volumes and report.json (all audits). */
export async function predictVolume(files: Record<Modality, File>, o: AnalysisOptions, opts?: RequestOpts): Promise<VolumeOutputs> {
  const form = new FormData();
  (Object.keys(files) as Modality[]).forEach((m) => form.append(m, files[m], files[m].name));
  const r = await xhr('POST', '/predict/volume', form, 'arraybuffer', {
    ...opts,
    query: { format: 'zip', num_passes: o.numPasses, seed: o.seed, batch_size: o.batchSize, stability_runs: o.stabilityRuns || undefined },
  });
  let entries: Record<string, Uint8Array>;
  try {
    entries = unzipSync(new Uint8Array(r.data as ArrayBuffer));
  } catch (e) {
    throw new ApiError('parse', `The backend returned an unreadable archive: ${e instanceof Error ? e.message : String(e)}`, r.status);
  }
  const rep = entries['report.json'];
  if (!rep) throw new ApiError('parse', 'The archive from the backend has no report.json.', r.status);
  let report: VolumeReport;
  try { report = JSON.parse(new TextDecoder().decode(rep)) as VolumeReport; } catch { throw new ApiError('parse', 'report.json is not valid JSON.', r.status); }
  const volumes: Partial<Record<OutputName, Blob>> = {};
  for (const [name, bytes] of Object.entries(entries)) {
    if (name.endsWith('.nii')) volumes[name.slice(0, -4) as OutputName] = new Blob([bytes as BlobPart], { type: 'application/octet-stream' });
  }
  return { report, volumes };
}

export function analyzeGeometry(mask: File, connectivity: 6 | 18 | 26, opts?: RequestOpts) {
  const f = new FormData(); f.append('mask', mask, mask.name);
  return postForm<GeometryResponse>('/geometry/analyze', f, { ...opts, query: { connectivity } });
}

export function analyzeSignal(mask: File, mods: Partial<Record<Modality, File>>, opts?: RequestOpts) {
  const f = new FormData(); f.append('mask', mask, mask.name);
  (Object.keys(mods) as Modality[]).forEach((m) => mods[m] && f.append(m, mods[m]!, mods[m]!.name));
  return postForm<SignalResponse>('/signal/analyze', f, opts);
}

export interface EvaluationInput {
  prediction: File; groundTruth: File; mcVariance?: File | null; mcMeanProbability?: File | null; sliceAvailable?: File | null;
  numPasses?: number | null; binarizeGroundTruth: boolean;
}
export function evaluateGroundTruth(i: EvaluationInput, opts?: RequestOpts) {
  const f = new FormData();
  f.append('prediction', i.prediction, i.prediction.name); f.append('ground_truth', i.groundTruth, i.groundTruth.name);
  if (i.mcVariance) f.append('mc_variance', i.mcVariance, i.mcVariance.name);
  if (i.mcMeanProbability) f.append('mc_mean_probability', i.mcMeanProbability, i.mcMeanProbability.name);
  if (i.sliceAvailable) f.append('slice_available', i.sliceAvailable, i.sliceAvailable.name);
  return postForm<EvaluationResponse>('/evaluate/ground-truth', f, { ...opts, query: { num_passes: i.numPasses ?? undefined, binarize_ground_truth: i.binarizeGroundTruth ? 'true' : undefined } });
}

/** POST /audit/report takes previously computed evidence blocks as JSON and recomputes nothing. */
export async function buildAuditReport(body: { findings: unknown[]; geometry_audit: unknown; signal_audit: unknown; uncertainty_audit: unknown; stability: unknown }, opts?: RequestOpts): Promise<AuditReport> {
  const r = await xhr('POST', '/audit/report', JSON.stringify(body), 'json', opts, { 'Content-Type': 'application/json' });
  if (r.data === null || typeof r.data !== 'object') throw new ApiError('parse', 'Unexpected response from /audit/report.', r.status);
  return r.data as AuditReport;
}
