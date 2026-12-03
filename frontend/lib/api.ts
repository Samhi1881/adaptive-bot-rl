const configuredApi = process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "");

function resolveApiUrl(): string {
  if (typeof window !== "undefined") {
    const { protocol, hostname } = window.location;
    // In GitHub Codespaces, the frontend and backend share the same forwarded
    // hostname; only the port segment differs (3000 -> 8000).
    if (hostname.endsWith(".app.github.dev") && /-3000\./.test(hostname)) {
      return `${protocol}//${hostname.replace(/-3000\./, "-8000.")}`;
    }
  }
  return configuredApi ?? "http://localhost:8000";
}

export const API = resolveApiUrl();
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
