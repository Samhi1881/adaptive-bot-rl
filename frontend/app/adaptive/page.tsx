"use client";
import { useState } from "react";
import { api, fmt } from "@/lib/api";
import { useAsync, useRunStream } from "@/lib/hooks";
import { Badge, Btn, Card, ErrorBox, Field, Lines, Note, NumberField, Page, statusTone } from "@/components/ui";

const STRATS = ["static", "continued", "recent_replay", "per", "adaptive_exploration"];
export default function Adaptive() {
  const saved = useAsync(() => api("/api/results/adaptation"));
  const [pre, setPre] = useState(60);
  const [post, setPost] = useState(40);
  const [sev, setSev] = useState(0.3);
  const [scale, setScale] = useState(1);
  const [strats, setStrats] = useState<string[]>(["static", "continued"]);
  const [runId, setRunId] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const { events, status } = useRunStream(runId);
  const start = async () => { setErr(null); try { const r = await api("/api/adaptation/run", { body: { pre_episodes: pre, post_episodes: post, severity: sev, attack_volume_scale: scale, strategies: strats } }); setRunId(r.id); } catch (e: any) { setErr(e.message); } };
  const stop = async () => { try { await api(`/api/runs/${runId}/stop`, { method: "POST" }); } catch (e: any) { setErr(e.message); } };
  const toggle = (s: string) => setStrats(strats.includes(s) ? strats.filter((x) => x !== s) : [...strats, s]);
  const curves = (src: Record<string, { episodes: number[]; score?: number[]; mean?: number[] }>) => {
    const xs = Array.from(new Set(Object.values(src).flatMap((c) => c.episodes))).sort((a, b) => a - b);
    return xs.map((x) => { const row: any = { episode: x }; for (const [k, c] of Object.entries(src)) { const i = c.episodes.indexOf(x); if (i >= 0) row[k] = (c.score ?? c.mean)![i]; } return row; });
  };
  const d = saved.data;
  const liveCurves: any = {}; events.filter((e) => e.type === "adaptation").forEach((e) => { liveCurves[e.strategy] = e; });
  const pretrain = events.filter((e) => e.type === "episode" && e.phase === "pretrain");
  const phase = [...events].reverse().find((e) => e.type === "phase");
  return (
    <Page title="Adaptive Learning Experiments" subtitle="Performance before and after a traffic distribution shift (volumetric attacks → stealthy mimicry attacks). Score: 0 = random policy, 1 = one-step oracle, measured greedily on held-out episodes.">
      <ErrorBox error={err ?? saved.error} />
      <Card title="Saved 5-seed experiment (results/adaptive)">
        {d?.available ? <>
          <Lines data={curves(d.strategies)} x="episode" yLabel="normalized score" lines={Object.keys(d.strategies).map((k) => ({ key: k }))} height={280} domain={[0, 1.1]} />
          <Note>Pre-shift score {fmt(d.pre_score_mean)} (mean of {d.n_seeds} seeds). Episode 0 is the moment of the shift: the frozen policy (static) drops and never recovers; learners recover to about 0.75–0.81.</Note>
          <table className="mt-3"><thead><tr><th>strategy</th><th>initial</th><th>final</th><th>AUC</th><th>online return</th></tr></thead><tbody>
            {Object.entries(d.summary.strategies).map(([k, v]: any) => <tr key={k}><td>{k}</td><td>{v.initial}</td><td>{v.final}</td><td>{v.auc}</td><td>{v.online_return}</td></tr>)}
          </tbody></table>
        </> : <Note>{d?.reason ?? "loading…"}</Note>}
      </Card>
      <div className="grid lg:grid-cols-3 gap-4">
        <Card title="Run your own (small, single seed)" className="space-y-3">
          <div className="grid grid-cols-2 gap-3">
            <NumberField label="Pre-shift episodes" value={pre} min={10} max={1000} onChange={setPre} /><NumberField label="Post-shift episodes" value={post} min={5} max={500} onChange={setPost} />
            <NumberField label="Mimicry severity (0–1)" value={sev} min={0} max={1} step={0.1} onChange={setSev} /><NumberField label="Attack volume scale" value={scale} min={0.1} max={5} step={0.1} onChange={setScale} />
          </div>
          <Field label="Strategies"><div className="flex flex-wrap gap-2">{STRATS.map((s) => <label key={s} className="flex items-center gap-1 text-xs text-ink"><input type="checkbox" className="!w-auto" checked={strats.includes(s)} onChange={() => toggle(s)} />{s}</label>)}</div></Field>
          <div className="flex gap-2"><Btn onClick={start} disabled={status === "running"}>Run experiment</Btn><Btn kind="danger" onClick={stop} disabled={status !== "running"}>Stop</Btn></div>
          {runId && <div className="text-sm">{runId} <Badge tone={statusTone(status)}>{status}</Badge> {phase && status === "running" && <span className="text-mute">{phase.phase}{phase.strategy ? `: ${phase.strategy}` : ""}</span>}</div>}
          <Note>A single short run is noisy and is not comparable to the 5-seed result above.</Note>
        </Card>
        <Card title="Your run" className="lg:col-span-2">
          {Object.keys(liveCurves).length ? <Lines data={curves(liveCurves)} x="episode" yLabel="normalized score" lines={Object.keys(liveCurves).map((k) => ({ key: k }))} height={240} /> :
            pretrain.length ? <Lines data={pretrain} x="episode" lines={[{ key: "reward_ma", name: "pre-shift return (MA)" }]} height={240} /> : <Note>Results appear here as each strategy finishes.</Note>}
        </Card>
      </div>
    </Page>
  );
}
