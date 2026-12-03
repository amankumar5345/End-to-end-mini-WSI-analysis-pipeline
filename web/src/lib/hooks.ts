import { useCallback, useEffect, useState } from "react";
import { api, ApiError } from "./api";

export function useAsync<T>(fn: () => Promise<T>, deps: unknown[]) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [loading, setLoading] = useState(true);
  const [nonce, setNonce] = useState(0);
  useEffect(() => {
    let alive = true;
    setLoading(true);
    setError(null);
    fn()
      .then((d) => alive && setData(d))
      .catch((e) => alive && setError(e instanceof ApiError ? e : new ApiError(0, { code: "error", title: "Error", detail: String(e) })))
      .finally(() => alive && setLoading(false));
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, nonce]);
  const retry = useCallback(() => setNonce((n) => n + 1), []);
  return { data, error, loading, retry };
}

let resultsCache: Promise<any> | null = null;
export function useResults() {
  return useAsync(() => {
    if (!resultsCache) resultsCache = api.results().catch((e) => {
      resultsCache = null;
      throw e;
    });
    return resultsCache;
  }, []);
}
