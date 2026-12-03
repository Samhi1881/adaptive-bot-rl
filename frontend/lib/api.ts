// In Codespaces, the browser must call the forwarded backend port rather than
// localhost (which would refer to the user's own machine).
const codespacesApi = typeof window !== "undefined" && window.location.hostname.endsWith("-3000.app.github.dev")
  ? `${window.location.protocol}//${window.location.hostname.replace("-3000.app.github.dev", "-8000.app.github.dev")}`
  : "http://localhost:8000";

export const API = process.env.NEXT_PUBLIC_API_URL ?? codespacesApi;
export const WS = API.replace(/^http/, "ws");

export class ApiError extends Error { status: number; constructor(m: string, s: number) { super(m); this.status = s; } }

export async function api<T = any>(path: string, opts: { method?: string; body?: unknown } = {}): Promise<T> {
  let res: Response;
  try {
    res = await fetch(API + path, { method: opts.method ?? (opts.body ? "POST" : "GET"),
      headers: opts.body ? { "Content-Type": "application/json" } : undefined, body: opts.body ? JSON.stringify(opts.body) : undefined });
  } catch {
    throw new ApiError(`Cannot reach the backend at ${API}. Start it with: uvicorn backend.main:app --host 0.0.0.0 --port 8000`, 0);
  }
  if (!res.ok) {
    let detail = res.statusText;
    try { const j = await res.json(); detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch {}
    throw new ApiError(detail, res.status);
  }
  return res.json();
}

export const fmt = (v: number | null | undefined, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? "n/a" : v.toFixed(d));
export const SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"];
export const ACTION_COLORS: Record<string, string> = { ALLOW: "#00a888", RATE_LIMIT: "#d28e05", BLOCK: "#e24d8b", CHALLENGE: "#338ced", THROTTLE: "#e76624" };
