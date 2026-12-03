import { createContext, useContext, useEffect, useState, type ReactNode } from 'react';
import { ApiError, getHealth, getModelInfo, getRoutes } from '../api/client';
import type { HealthResponse, ModelInfo } from '../api/types';

export type Connection = 'checking' | 'connected' | 'degraded' | 'disconnected';
export interface BackendState {
  connection: Connection;
  health: HealthResponse | null;
  model: ModelInfo | null;
  routes: string[] | null;
  error: string | null;
  lastChecked: Date | null;
  refresh: () => void;
}
const Ctx = createContext<BackendState | null>(null);
export const useBackend = (): BackendState => { const c = useContext(Ctx); if (!c) throw new Error('BackendProvider missing'); return c; };

/** Polls /health (and, when reachable, /model/info and the OpenAPI route list). Never fabricates a status. */
export function BackendProvider({ children, intervalMs = 15000 }: { children: ReactNode; intervalMs?: number }) {
  const [s, setS] = useState<Omit<BackendState, 'refresh'>>({ connection: 'checking', health: null, model: null, routes: null, error: null, lastChecked: null });
  const [tick, setTick] = useState(0);
  useEffect(() => {
    const ctl = new AbortController();
    (async () => {
      try {
        const health = await getHealth(ctl.signal);
        const [model, routes] = await Promise.all([getModelInfo(ctl.signal).catch(() => null), getRoutes(ctl.signal).catch(() => null)]);
        setS({ connection: health.model_loaded ? 'connected' : 'degraded', health, model, routes, error: health.detail, lastChecked: new Date() });
      } catch (e) {
        if (e instanceof ApiError && e.kind === 'aborted') return;
        setS({ connection: 'disconnected', health: null, model: null, routes: null, error: e instanceof Error ? e.message : String(e), lastChecked: new Date() });
      }
    })();
    return () => ctl.abort();
  }, [tick]);
  useEffect(() => { const t = setInterval(() => setTick((x) => x + 1), intervalMs); return () => clearInterval(t); }, [intervalMs]);
  return <Ctx.Provider value={{ ...s, refresh: () => setTick((x) => x + 1) }}>{children}</Ctx.Provider>;
}
