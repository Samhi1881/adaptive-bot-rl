"use client";
import { useEffect, useRef, useState } from "react";
import { api, ACTION_COLORS, fmt, WS } from "@/lib/api";
import { useConfig } from "@/lib/hooks";
import EnvForm, { defaultEnv } from "@/components/EnvForm";
import AgentPicker, { subjectBody } from "@/components/AgentPicker";
import { Badge, Btn, Card, ErrorBox, Lines, Note, NumberField, Page, Stat } from "@/components/ui";

export default function Simulator() {
  const { cfg, error: cfgErr } = useConfig();
  const [env, setEnv] = useState(defaultEnv);
  const [subject, setSubject] = useState("baseline:rule_based");
  const [seed, setSeed] = useState(0);
  const [delay, setDelay] = useState(150);
  const [preview, setPreview] = useState<any[] | null>(null);
  const [sid, setSid] = useState<string | null>(null);
  const [steps, setSteps] = useState<any[]>([]);
  const [live, setLive] = useState(false);
  const [paused, setPaused] = useState(false);
  const [manual, setManual] = useState<string>("agent");
  const [err, setErr] = useState<string | null>(null);
  const ws = useRef<WebSocket | null>(null);
  useEffect(() => () => ws.current?.close(), []);
  if (!cfg) return <Page title="Traffic Simulator"><ErrorBox error={cfgErr} /></Page>;

  const doPreview = async () => {
    setErr(null);
    try { const r = await api(`/api/scenarios/generate?seed=${seed}&split=train`, { body: env }); setPreview(r.windows.map((w: any) => ({ ...w, name: r.scenario }))); }
    catch (e: any) { setErr(e.message); }
  };
  const begin = async () => {
    setErr(null); ws.current?.close(); setSteps([]); setPaused(false); setManual("agent");
    try {
      const r = await api("/api/simulate/start", { body: { ...subjectBody(subject), env, split: "train", seed } });
      setSid(r.session_id);
      const s = new WebSocket(`${WS}/ws/simulate/${r.session_id}?delay_ms=${delay}`);
      ws.current = s; setLive(true);
      s.onmessage = (m) => { const d = JSON.parse(m.data); if (d.type === "step") setSteps((p) => [...p, d]); else setLive(false); };
      s.onclose = () => setLive(false);
    } catch (e: any) { setErr(e.message); }
  };
  const send = (msg: object) => ws.current?.readyState === 1 && ws.current.send(JSON.stringify(msg));
  const pickManual = (v: string) => { setManual(v); send({ action: v === "agent" ? null : Number(v) }); };
  const togglePause = () => { send({ cmd: paused ? "resume" : "pause" }); setPaused(!paused); };

  const last = steps[steps.length - 1];
  const chart = steps.map((s) => ({ t: s.t, reward: s.reward, ret: s.return_so_far, cpu: s.state.cpu_util, queue: s.state.queue_util, mal_blocked: s.outcome.malicious_blocked, legit_blocked: s.outcome.legit_blocked }));
  return (
    <Page title="Traffic Simulator" subtitle="Pick a traffic pattern and attack intensity, preview the generated ground-truth timeline, then watch an agent mitigate it live. You can take over with a manual action at any time.">
      <ErrorBox error={err} />
      <div className="grid lg:grid-cols-3 gap-4">
        <Card title="Scenario" className="space-y-3">
          <EnvForm cfg={cfg} env={env} setEnv={setEnv} />
          <NumberField label="Seed" value={seed} min={0} onChange={setSeed} />
          <AgentPicker value={subject} onChange={setSubject} />
          <NumberField label="Step delay (ms)" value={delay} min={0} max={5000} onChange={setDelay} />
          <div className="flex gap-2 flex-wrap"><Btn kind="ghost" onClick={doPreview} disabled={env.source !== "synthetic"}>Preview traffic</Btn><Btn onClick={begin}>Start simulation</Btn></div>
          <Note>Preview shows ground truth for display only; the agent never sees it.</Note>
        </Card>
        <div className="lg:col-span-2 space-y-4">
          {preview && <Card title={`Generated traffic: ${preview[0]?.name}`}><Lines data={preview} x="t" yLabel="requests" lines={[{ key: "legit", name: "legitimate" }, { key: "malicious", name: "malicious" }]} height={200} /></Card>}
          <Card title="Live control" right={<Badge tone={live ? "warn" : "mute"}>{live ? (paused ? "paused" : "running") : sid ? "finished" : "idle"}</Badge>}>
            <div className="flex flex-wrap gap-2 items-end">
              <Btn kind="ghost" onClick={togglePause} disabled={!live}>{paused ? "Resume" : "Pause"}</Btn>
              <div className="w-48"><label>Action override</label>
                <select value={manual} disabled={!live} onChange={(e) => pickManual(e.target.value)}><option value="agent">agent decides</option>{cfg.actions.map((a: string, i: number) => <option key={a} value={i}>{a}</option>)}</select></div>
            </div>
            <div className="grid grid-cols-4 gap-4 mt-4">
              <Stat label="Step" value={last ? last.t + 1 : "–"} /><Stat label="Return" value={fmt(last?.return_so_far)} />
              <Stat label="Action" value={<span style={{ color: ACTION_COLORS[last?.action] }}>{last?.action ?? "–"}</span>} sub={last?.manual ? "manual" : undefined} /><Stat label="Latency" value={last ? `${fmt(last.latency_ms, 0)} ms` : "–"} />
            </div>
          </Card>
          {steps.length > 0 && <>
            <div className="grid md:grid-cols-2 gap-4">
              <Card title="Server load"><Lines data={chart} x="t" lines={[{ key: "cpu" }, { key: "queue" }]} height={180} domain={[0, 1]} /></Card>
              <Card title="Cumulative return"><Lines data={chart} x="t" lines={[{ key: "ret", name: "return" }]} height={180} /></Card>
            </div>
            <Card title="Mitigation outcome per window (requests)"><Lines data={chart} x="t" lines={[{ key: "mal_blocked", name: "malicious blocked" }, { key: "legit_blocked", name: "legitimate blocked" }]} height={180} /></Card>
          </>}
        </div>
      </div>
    </Page>
  );
}
