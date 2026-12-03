"use client";
import { useCallback, useEffect, useRef, useState } from "react";
import { api, WS } from "./api";

export function useConfig() {
  const [cfg, setCfg] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { api("/api/config").then(setCfg).catch((e) => setError(e.message)); }, []);
  return { cfg, error };
}

export function useAsync<T>(fn: () => Promise<T>, deps: unknown[] = []) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const reload = useCallback(() => { setLoading(true); fn().then((d) => { setData(d); setError(null); }).catch((e) => setError(e.message)).finally(() => setLoading(false)); }, deps); // eslint-disable-line
  useEffect(reload, [reload]);
  return { data, error, loading, reload };
}

/** Follow a run over WebSocket; replays history first. */
export function useRunStream(runId: string | null) {
  const [events, setEvents] = useState<any[]>([]);
  const [status, setStatus] = useState<string>("idle");
  const ref = useRef<WebSocket | null>(null);
  useEffect(() => {
    setEvents([]);
    if (!runId) { setStatus("idle"); return; }
    setStatus("connecting");
    const ws = new WebSocket(`${WS}/ws/runs/${runId}`);
    ref.current = ws;
    ws.onmessage = (m) => {
      const ev = JSON.parse(m.data);
      if (ev.type === "end") { setStatus(ev.status); return; }
      if (ev.type === "status") setStatus(ev.status);
      setEvents((e) => [...e, ev]);
    };
    ws.onerror = () => setStatus("connection error");
    return () => ws.close();
  }, [runId]);
  return { events, status };
}
