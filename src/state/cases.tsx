import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { ApiError, predictVolume } from '../api/client';
import { MODALITIES, type AnalysisOptions, type ErrorItem, type Modality, type OutputName, type VolumeReport } from '../api/types';

export type CaseStatus = 'draft' | 'files_ready' | 'analysing' | 'complete' | 'failed';
export interface FileMeta { name: string; size: number }
export interface CaseRecord {
  id: string;
  createdAt: string;
  updatedAt: string;
  status: CaseStatus;
  files: Partial<Record<Modality, FileMeta>>;
  options: AnalysisOptions;
  analysedAt?: string;
  durationSeconds?: number;
  error?: { message: string; items: ErrorItem[] };
  report?: VolumeReport;
}

/** Voxel data is deliberately NOT persisted (privacy, storage size): it lives in memory until the tab closes. */
export interface Session { files: Partial<Record<Modality, File>>; volumes: Partial<Record<OutputName, Blob>> }
export interface JobState { phase: 'uploading' | 'processing'; loaded: number; total: number; startedAt: number }

export const DEFAULT_OPTIONS: AnalysisOptions = { numPasses: 10, seed: 0, stabilityRuns: 0, batchSize: null };
const KEY = 'tumorguard.cases.v1';
const CURRENT = 'tumorguard.currentCase.v1';
export const CASE_ID_RE = /^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$/;

function load(): CaseRecord[] {
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    // a case persisted mid-analysis cannot still be running after a reload
    return (parsed as CaseRecord[]).map((c) => (c.status === 'analysing' ? { ...c, status: 'failed', error: { message: 'The page was reloaded during analysis; the result was not received. Re-upload the files and start again.', items: [] } } : c));
  } catch { return []; }
}

interface Store {
  cases: CaseRecord[];
  current: CaseRecord | null;
  setCurrent: (id: string | null) => void;
  createCase: (id: string) => string | null; // returns an error message, or null on success
  deleteCase: (id: string) => void;
  clearAll: () => void;
  session: (id: string) => Session | undefined;
  attachFiles: (id: string, files: Partial<Record<Modality, File>>, options?: AnalysisOptions) => void;
  runAnalysis: (id: string, options: AnalysisOptions) => Promise<boolean>;
  cancelAnalysis: (id: string) => void;
  jobs: Record<string, JobState>;
  storageWarning: string | null;
}

const Ctx = createContext<Store | null>(null);
export const useCases = (): Store => { const c = useContext(Ctx); if (!c) throw new Error('CaseProvider missing'); return c; };

export function CaseProvider({ children }: { children: ReactNode }) {
  const [cases, setCases] = useState<CaseRecord[]>(load);
  const [currentId, setCurrentId] = useState<string | null>(() => localStorage.getItem(CURRENT));
  const [jobs, setJobs] = useState<Record<string, JobState>>({});
  const [storageWarning, setStorageWarning] = useState<string | null>(null);
  const sessions = useRef(new Map<string, Session>());
  const aborts = useRef(new Map<string, AbortController>());

  useEffect(() => {
    try { localStorage.setItem(KEY, JSON.stringify(cases)); setStorageWarning(null); }
    catch (e) { setStorageWarning(`Browser storage rejected the case list (${e instanceof Error ? e.message : 'quota'}). Cases stay available until this tab is closed; download reports you need to keep.`); }
  }, [cases]);
  useEffect(() => { if (currentId) localStorage.setItem(CURRENT, currentId); else localStorage.removeItem(CURRENT); }, [currentId]);

  const patch = useCallback((id: string, p: Partial<CaseRecord>) => setCases((cs) => cs.map((c) => (c.id === id ? { ...c, ...p, updatedAt: new Date().toISOString() } : c))), []);

  const createCase = useCallback((rawId: string) => {
    const id = rawId.trim();
    if (!CASE_ID_RE.test(id)) return 'Case ID must be 1–40 characters: letters, digits, "-" or "_", starting with a letter or digit.';
    if (cases.some((c) => c.id === id)) return `A case with ID "${id}" already exists.`;
    const now = new Date().toISOString();
    setCases((cs) => [{ id, createdAt: now, updatedAt: now, status: 'draft', files: {}, options: DEFAULT_OPTIONS }, ...cs]);
    setCurrentId(id);
    return null;
  }, [cases]);

  const deleteCase = useCallback((id: string) => {
    aborts.current.get(id)?.abort(); aborts.current.delete(id); sessions.current.delete(id);
    setCases((cs) => cs.filter((c) => c.id !== id));
    setCurrentId((cur) => (cur === id ? null : cur));
  }, []);
  const clearAll = useCallback(() => { aborts.current.forEach((a) => a.abort()); aborts.current.clear(); sessions.current.clear(); setCases([]); setCurrentId(null); }, []);

  const attachFiles = useCallback((id: string, files: Partial<Record<Modality, File>>, options?: AnalysisOptions) => {
    const prev = sessions.current.get(id);
    sessions.current.set(id, { files, volumes: prev?.volumes ?? {} });
    const meta: Partial<Record<Modality, FileMeta>> = {};
    for (const m of MODALITIES) if (files[m]) meta[m] = { name: files[m]!.name, size: files[m]!.size };
    const ready = MODALITIES.every((m) => files[m]);
    setCases((cs) => cs.map((c) => (c.id === id ? { ...c, files: meta, options: options ?? c.options, status: c.status === 'complete' || c.status === 'analysing' ? c.status : ready ? 'files_ready' : 'draft', updatedAt: new Date().toISOString() } : c)));
  }, []);

  const runAnalysis = useCallback(async (id: string, options: AnalysisOptions): Promise<boolean> => {
    const s = sessions.current.get(id);
    if (!s || !MODALITIES.every((m) => s.files[m])) { patch(id, { status: 'failed', error: { message: 'All three modality files (FLAIR, T1ce, T2) must be attached in this browser session.', items: [] } }); return false; }
    const ctl = new AbortController(); aborts.current.set(id, ctl);
    const startedAt = Date.now();
    setJobs((j) => ({ ...j, [id]: { phase: 'uploading', loaded: 0, total: 1, startedAt } }));
    patch(id, { status: 'analysing', options, error: undefined });
    try {
      const out = await predictVolume(s.files as Record<Modality, File>, options, {
        signal: ctl.signal,
        onUploadProgress: (loaded, total) => setJobs((j) => ({ ...j, [id]: { phase: loaded >= total ? 'processing' : 'uploading', loaded, total, startedAt } })),
      });
      s.volumes = out.volumes;
      patch(id, { status: 'complete', report: out.report, analysedAt: new Date().toISOString(), durationSeconds: (Date.now() - startedAt) / 1000, error: undefined });
      return true;
    } catch (e) {
      const err = e instanceof ApiError ? e : new ApiError('network', e instanceof Error ? e.message : String(e));
      patch(id, { status: 'failed', error: { message: err.kind === 'aborted' ? 'Analysis was cancelled.' : err.message, items: err.items } });
      return false;
    } finally {
      aborts.current.delete(id);
      setJobs((j) => { const n = { ...j }; delete n[id]; return n; });
    }
  }, [patch]);
  const cancelAnalysis = useCallback((id: string) => aborts.current.get(id)?.abort(), []);

  const value = useMemo<Store>(() => ({
    cases, current: cases.find((c) => c.id === currentId) ?? null, setCurrent: setCurrentId, createCase, deleteCase, clearAll,
    session: (id) => sessions.current.get(id), attachFiles, runAnalysis, cancelAnalysis, jobs, storageWarning,
  }), [cases, currentId, createCase, deleteCase, clearAll, attachFiles, runAnalysis, cancelAnalysis, jobs, storageWarning]);
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}
