// Typed client for the PathoLens API. Every number the UI shows comes from here.

export type StageStatus = "pending" | "running" | "completed" | "failed" | "skipped";
export type RunStatus = "queued" | "running" | "completed" | "failed" | "cancelled";

export interface ApiErrorBody {
  code: string;
  title: string;
  detail: string;
  hint?: string;
  retryable?: boolean;
}

export class ApiError extends Error {
  body: ApiErrorBody;
  status: number;
  constructor(status: number, body: ApiErrorBody) {
    super(body.detail || body.title);
    this.status = status;
    this.body = body;
  }
}

export interface SlideMeta {
  id: string;
  name: string;
  source: "bundled" | "local" | "upload";
  kind: "slide" | "image";
  format: string;
  size_bytes: number;
  width: number;
  height: number;
  megapixels: number;
  vendor: string | null;
  mpp: number | null;
  mpp_assumed: boolean;
  objective_power: number | null;
  levels: { width: number; height: number; downsample: number }[];
  properties: Record<string, string>;
  viewer: { tile_size: number; levels: { downsample: number; width: number; height: number }[] };
}

export interface Sample {
  name: string;
  title: string;
  size_mb: number;
  url: string;
  note: string;
  status: "bundled" | "local" | "remote";
  available: boolean;
  local_size_bytes: number | null;
  download_command: string | null;
  survey: Record<string, number | string | null> | null;
}

export interface Stage {
  key: string;
  title: string;
  status: StageStatus;
  started: number | null;
  ended: number | null;
  seconds: number | null;
  message: string;
  progress: { done: number; total: number } | null;
  metrics: Record<string, any>;
}

export interface ModelInfo {
  key: string;
  label: string;
  path: string;
  available: boolean;
  reason?: string | null;
  provenance?: string;
  is_real?: boolean;
  is_synthetic?: boolean;
  arch?: string;
  input_size?: number;
  mean?: number[];
  std?: number[];
  size_mb?: number;
  sha256?: string;
  sha256_verified?: boolean;
  precision?: string;
  runtime?: string;
  threshold?: number;
  threshold_source?: string;
  tta_views?: number;
}

export interface Analysis {
  id: string;
  slide: { id: string; name: string };
  status: RunStatus;
  created: number;
  request: {
    slide_id: string;
    max_tiles: number;
    stain_method: string;
    model_key: string | null;
    run_inference: boolean;
    tta: boolean;
    tissue: Record<string, any> | null;
  };
  stages: Stage[];
  notices: string[];
  error: ApiErrorBody | null;
  tiling: {
    available?: number;
    sampled?: number;
    capped?: boolean;
    cap?: number;
    tile_size?: number;
    read_size?: number | null;
    level?: number;
    downsample?: number;
    mpp?: number;
    target_mpp?: number;
    tissue_threshold?: number;
    seed?: number;
  };
  tissue: {
    fraction?: number;
    background_fraction?: number;
    regions?: number;
    otsu_threshold?: number;
    scale_x?: number;
    scale_y?: number;
    mask_shape?: number[];
    config?: Record<string, any>;
  };
  model: (Partial<ModelInfo> & { tta?: boolean }) | null;
  summary: Record<string, any>;
  thresholds: Thresholds;
  event_seq: number;
}

export interface Thresholds {
  lap_var_min: number;
  tenengrad_min: number;
  fft_hf_ratio_min: number;
  gray_std_min: number;
  max_ink_fraction: number;
  max_fold_fraction: number;
  min_tissue_fraction: number;
}

export interface Tile {
  tile_id: string;
  x: number;
  y: number;
  level: number;
  size: number;
  read_size: number;
  mpp: number;
  tissue_fraction: number;
  lap_var: number | null;
  tenengrad: number | null;
  fft_hf_ratio: number | null;
  gray_std: number | null;
  ink_fraction: number | null;
  fold_fraction: number | null;
  passed: boolean;
  reasons: string;
  prob: number | null;
}

export interface SystemInfo {
  version: string;
  engine: string;
  disclaimer: string;
  python: string;
  platform: string;
  cpu_count: number;
  supported_formats: string[];
  max_upload_mb: number;
  max_tiles_default: number;
  max_tiles_limit: number;
  web_built: boolean;
  openslide: { available: boolean; version?: string | null; error?: string };
  onnxruntime: { available: boolean; version?: string; providers?: string[]; error?: string };
  pipeline_defaults: {
    target_mpp: number;
    tile_size_px: number;
    tissue_threshold: number;
    stain_method: string;
    qc_thresholds: Thresholds;
    tissue: Record<string, any>;
    seed: number;
  };
}

async function parse(res: Response) {
  const text = await res.text();
  let data: any = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = null;
  }
  if (!res.ok) {
    const body: ApiErrorBody = data?.error ?? {
      code: "http_" + res.status,
      title: res.status >= 500 ? "Server error" : "Request failed",
      detail: `The server answered ${res.status} ${res.statusText}.`,
      hint: res.status === 0 || res.status >= 500 ? "Check that the PathoLens server is running." : "",
    };
    throw new ApiError(res.status, body);
  }
  return data;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, init);
  } catch {
    throw new ApiError(0, {
      code: "network",
      title: "Cannot reach the PathoLens server",
      detail: "The request did not reach the server.",
      hint: "Start it with `python -m patholens` and reload this page.",
      retryable: true,
    });
  }
  return parse(res) as Promise<T>;
}

const post = <T>(path: string, body?: unknown) =>
  request<T>(path, {
    method: "POST",
    headers: body === undefined ? undefined : { "content-type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });

export const api = {
  system: () => request<SystemInfo>("/api/system"),
  samples: () => request<Sample[]>("/api/samples"),
  openSample: (name: string) => post<SlideMeta>(`/api/samples/${encodeURIComponent(name)}/open`),
  slide: (id: string) => request<SlideMeta>(`/api/slides/${id}`),
  removeSlide: (id: string) => request(`/api/slides/${id}`, { method: "DELETE" }),
  models: () => request<{ models: ModelInfo[]; default: string | null; weights_dir: string }>("/api/models"),
  results: () => request<any>("/api/results"),
  recent: () => request<{ live: Analysis[]; saved: any[] }>("/api/recent"),
  startAnalysis: (body: Record<string, unknown>) => post<Analysis>("/api/analyses", body),
  analysis: (id: string) => request<Analysis>(`/api/analyses/${id}`),
  cancel: (id: string) => post<Analysis>(`/api/analyses/${id}/cancel`),
  tiles: (id: string) => request<{ tiles: Tile[]; tiling: Analysis["tiling"] }>(`/api/analyses/${id}/tiles`),
  exploreQc: (id: string, t: Thresholds) => post<any>(`/api/analyses/${id}/qc/explore`, t),
  stain: (id: string, index: number) => request<any>(`/api/analyses/${id}/stain/${index}`),
};

export const urls = {
  thumbnail: (slideId: string, max = 512) => `/api/slides/${slideId}/thumbnail.jpg?max=${max}`,
  tile: (slideId: string, k: number, tx: number, ty: number) => `/api/slides/${slideId}/tiles/${k}/${tx}/${ty}.jpg`,
  patch: (aid: string, index: number) => `/api/analyses/${aid}/tiles/${index}.jpg`,
  image: (aid: string, name: string) => `/api/analyses/${aid}/images/${name}.png`,
  events: (aid: string, after = -1) => `/api/analyses/${aid}/events?after=${after}`,
  exportCsv: (aid: string) => `/api/analyses/${aid}/export/patches.csv`,
  exportJson: (aid: string) => `/api/analyses/${aid}/export/summary.json`,
};

/** Upload with real byte-level progress (XHR exposes upload progress; fetch does not). */
export function uploadSlide(
  file: File,
  onProgress: (loaded: number, total: number) => void,
): { promise: Promise<SlideMeta>; abort: () => void } {
  const xhr = new XMLHttpRequest();
  const promise = new Promise<SlideMeta>((resolve, reject) => {
    xhr.open("POST", `/api/slides/upload?filename=${encodeURIComponent(file.name)}`);
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded, e.total);
    xhr.onload = () => {
      let data: any = null;
      try {
        data = JSON.parse(xhr.responseText);
      } catch {
        /* non-JSON */
      }
      if (xhr.status >= 200 && xhr.status < 300) resolve(data);
      else
        reject(
          new ApiError(xhr.status, data?.error ?? { code: "upload_failed", title: "Upload failed", detail: `HTTP ${xhr.status}` }),
        );
    };
    xhr.onerror = () =>
      reject(new ApiError(0, { code: "network", title: "Upload interrupted", detail: "The connection was lost.", retryable: true }));
    xhr.onabort = () => reject(new ApiError(0, { code: "aborted", title: "Upload cancelled", detail: "You cancelled the upload." }));
    xhr.send(file);
  });
  return { promise, abort: () => xhr.abort() };
}
