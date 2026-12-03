import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { api, ApiError, urls, type Analysis, type ModelInfo, type SlideMeta, type SystemInfo, type Tile } from "../lib/api";

export type Theme = "dark" | "light";
export type Explain = "simple" | "technical";

export interface Toast {
  id: number;
  kind: "success" | "error" | "info";
  title: string;
  body?: string;
}

interface Store {
  theme: Theme;
  setTheme: (t: Theme) => void;
  explain: Explain;
  setExplain: (e: Explain) => void;
  collapsed: boolean;
  setCollapsed: (c: boolean) => void;
  system: SystemInfo | null;
  systemError: ApiError | null;
  models: ModelInfo[] | null;
  defaultModel: string | null;
  refreshModels: () => void;
  slide: SlideMeta | null;
  setSlide: (s: SlideMeta | null) => void;
  analysis: Analysis | null;
  tiles: Tile[] | null;
  startAnalysis: (params: Record<string, unknown>) => Promise<Analysis | null>;
  cancelAnalysis: () => Promise<void>;
  running: boolean;
  toasts: Toast[];
  toast: (t: Omit<Toast, "id">) => void;
  dismiss: (id: number) => void;
}

const Ctx = createContext<Store | null>(null);

function load<T>(key: string, fallback: T): T {
  try {
    const v = localStorage.getItem("patholens." + key);
    return v === null ? fallback : (JSON.parse(v) as T);
  } catch {
    return fallback;
  }
}

function save(key: string, value: unknown) {
  try {
    localStorage.setItem("patholens." + key, JSON.stringify(value));
  } catch {
    /* storage unavailable (private mode): preferences are kept for this tab only */
  }
}

export function StoreProvider({ children }: { children: ReactNode }) {
  // Dark is the product default; the user's choice is remembered.
  const [theme, setThemeState] = useState<Theme>(() => load<Theme>("theme", "dark"));
  const [explain, setExplainState] = useState<Explain>(() => load<Explain>("explain", "simple"));
  const [collapsed, setCollapsedState] = useState<boolean>(() => load("collapsed", false));
  const [system, setSystem] = useState<SystemInfo | null>(null);
  const [systemError, setSystemError] = useState<ApiError | null>(null);
  const [models, setModels] = useState<ModelInfo[] | null>(null);
  const [defaultModel, setDefaultModel] = useState<string | null>(null);
  const [slide, setSlideState] = useState<SlideMeta | null>(null);
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [tiles, setTiles] = useState<Tile[] | null>(null);
  const [toasts, setToasts] = useState<Toast[]>([]);
  const esRef = useRef<EventSource | null>(null);
  const toastId = useRef(0);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    save("theme", theme);
  }, [theme]);
  useEffect(() => save("explain", explain), [explain]);
  useEffect(() => save("collapsed", collapsed), [collapsed]);

  const toast = useCallback((t: Omit<Toast, "id">) => {
    const id = ++toastId.current;
    setToasts((xs) => [...xs.slice(-3), { ...t, id }]);
    setTimeout(() => setToasts((xs) => xs.filter((x) => x.id !== id)), t.kind === "error" ? 9000 : 5000);
  }, []);
  const dismiss = useCallback((id: number) => setToasts((xs) => xs.filter((x) => x.id !== id)), []);

  const refreshModels = useCallback(() => {
    api
      .models()
      .then((m) => {
        setModels(m.models);
        setDefaultModel(m.default);
      })
      .catch(() => setModels([]));
  }, []);

  const finish = useCallback(async (aid: string) => {
    try {
      const [snap, t] = await Promise.all([api.analysis(aid), api.tiles(aid)]);
      setAnalysis(snap);
      setTiles(t.tiles);
      return snap;
    } catch (e) {
      return null;
    }
  }, []);

  const subscribe = useCallback(
    (aid: string, after: number) => {
      esRef.current?.close();
      const es = new EventSource(urls.events(aid, after));
      esRef.current = es;
      const applyStage = (ev: MessageEvent) => {
        const d = JSON.parse(ev.data);
        setAnalysis((a) => {
          if (!a || a.id !== aid) return a;
          const stages = a.stages.map((s) =>
            s.key === d.stage
              ? {
                  ...s,
                  status: d.status ?? s.status,
                  message: d.message ?? s.message,
                  seconds: d.seconds ?? s.seconds,
                  metrics: d.metrics ?? s.metrics,
                }
              : s,
          );
          return { ...a, stages, status: a.status === "queued" ? "running" : a.status };
        });
        if (d.stage === "qc" && d.status === "completed") {
          api.tiles(aid).then((t) => setTiles(t.tiles)).catch(() => undefined);
        }
      };
      es.addEventListener("stage", applyStage);
      es.addEventListener("progress", (ev) => {
        const d = JSON.parse((ev as MessageEvent).data);
        setAnalysis((a) =>
          a && a.id === aid
            ? { ...a, stages: a.stages.map((s) => (s.key === d.stage ? { ...s, progress: { done: d.done, total: d.total } } : s)) }
            : a,
        );
      });
      es.addEventListener("done", async () => {
        es.close();
        const snap = await finish(aid);
        if (snap) {
          if (snap.status === "completed")
            toast({ kind: "success", title: "Analysis complete", body: `${snap.slide.name}: ${snap.summary?.patches_extracted ?? 0} patches processed.` });
          else if (snap.status === "failed") toast({ kind: "error", title: snap.error?.title ?? "Analysis failed", body: snap.error?.hint });
          else if (snap.status === "cancelled") toast({ kind: "info", title: "Analysis cancelled" });
        }
      });
      es.onerror = () => {
        // Connection lost: fall back to polling until the run finishes.
        es.close();
        const poll = async () => {
          try {
            const snap = await api.analysis(aid);
            setAnalysis(snap);
            if (["completed", "failed", "cancelled"].includes(snap.status)) await finish(aid);
            else setTimeout(poll, 1000);
          } catch {
            /* server gone; the top bar shows it */
          }
        };
        setTimeout(poll, 800);
      };
    },
    [finish, toast],
  );

  useEffect(() => {
    api
      .system()
      .then(setSystem)
      .catch((e) => setSystemError(e));
    refreshModels();
    const sid = load<string | null>("slide", null);
    const aid = load<string | null>("analysis", null);
    if (sid)
      api
        .slide(sid)
        .then((s) => {
          setSlideState(s);
          if (aid)
            api
              .analysis(aid)
              .then((a) => {
                if (a.slide.id !== s.id) return;
                setAnalysis(a);
                if (["queued", "running"].includes(a.status)) subscribe(a.id, a.event_seq - 1);
                else api.tiles(a.id).then((t) => setTiles(t.tiles));
              })
              .catch(() => save("analysis", null));
        })
        .catch(() => save("slide", null));
    return () => esRef.current?.close();
  }, [refreshModels, subscribe]);

  const setSlide = useCallback((s: SlideMeta | null) => {
    setSlideState(s);
    save("slide", s?.id ?? null);
    setAnalysis((a) => (a && s && a.slide.id === s.id ? a : null));
    setTiles((t) => t);
  }, []);

  const startAnalysis = useCallback(
    async (params: Record<string, unknown>) => {
      if (!slide) return null;
      try {
        const snap = await api.startAnalysis({ slide_id: slide.id, ...params });
        setAnalysis(snap);
        setTiles(null);
        save("analysis", snap.id);
        subscribe(snap.id, -1);
        return snap;
      } catch (e) {
        const err = e as ApiError;
        toast({ kind: "error", title: err.body?.title ?? "Could not start", body: [err.body?.detail, err.body?.hint].filter(Boolean).join(" ") });
        return null;
      }
    },
    [slide, subscribe, toast],
  );

  const cancelAnalysis = useCallback(async () => {
    if (!analysis) return;
    try {
      await api.cancel(analysis.id);
    } catch (e) {
      toast({ kind: "error", title: "Could not cancel", body: (e as ApiError).body?.detail });
    }
  }, [analysis, toast]);

  const value = useMemo<Store>(
    () => ({
      theme,
      setTheme: setThemeState,
      explain,
      setExplain: setExplainState,
      collapsed,
      setCollapsed: setCollapsedState,
      system,
      systemError,
      models,
      defaultModel,
      refreshModels,
      slide,
      setSlide,
      analysis,
      tiles,
      startAnalysis,
      cancelAnalysis,
      running: !!analysis && ["queued", "running"].includes(analysis.status),
      toasts,
      toast,
      dismiss,
    }),
    [theme, explain, collapsed, system, systemError, models, defaultModel, refreshModels, slide, setSlide, analysis, tiles, startAnalysis, cancelAnalysis, toasts, toast, dismiss],
  );
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useStore(): Store {
  const s = useContext(Ctx);
  if (!s) throw new Error("useStore outside provider");
  return s;
}

export const stageOf = (a: Analysis | null, key: string) => a?.stages.find((s) => s.key === key) ?? null;
