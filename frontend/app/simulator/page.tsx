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
  const actionNames = cfg.actions as string[];
  const actionTotals: Record<string, number> = Object.fromEntries(actionNames.map((a) => [a, 0]));
  const chart = steps.map((s) => {
    actionTotals[s.action] = (actionTotals[s.action] ?? 0) + 1;
    const totalActions = s.t + 1;
    const o = s.outcome ?? {};
    const offeredMal = Number(o.mal_offered ?? 0);
    const offeredLegit = Number(o.legit_offered ?? 0);
    const blockedMal = Number(o.mal_blocked ?? 0);
    return {
      t: s.t, reward: s.reward, ret: s.return_so_far,
      reward_ma: steps.slice(Math.max(0, s.t - 9), s.t + 1).reduce((v, x) => v + Number(x.reward ?? 0), 0) / Math.min(s.t + 1, 10),
      cpu: s.next_state?.cpu_util ?? s.state?.cpu_util,
      queue: s.next_state?.queue_util ?? s.state?.queue_util,
      malicious_offered: offeredMal, malicious_mitigated: blockedMal,
      legitimate_offered: offeredLegit, legitimate_served: Number(o.legit_served ?? 0),
      attack_intensity: offeredMal / Math.max(1, offeredMal + offeredLegit),
      mitigation_response: blockedMal / Math.max(1, offeredMal),
      latency_ms: s.latency_ms, inference_ms: s.inference_ms,
      ...Object.fromEntries(actionNames.map((a) => [a, actionTotals[a] / totalActions]))
    };
  });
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
              <Card title="1. Live reward and moving average"><Lines data={chart} x="t" yLabel="Reward units" lines={[{ key: "reward", name: "step reward" }, { key: "reward_ma", name: "10-step moving average" }]} height={190} /></Card>
              <Card title="2. Malicious volume offered vs mitigated"><Lines data={chart} x="t" yLabel="Traffic volume / window" lines={[{ key: "malicious_offered", name: "offered" }, { key: "malicious_mitigated", name: "mitigated" }]} height={190} /></Card>
              <Card title="3. Cumulative action distribution"><Lines data={chart} x="t" yLabel="Fraction of decisions" domain={[0, 1]} lines={actionNames.map((a: string) => ({ key: a, name: a, color: ACTION_COLORS[a] }))} height={190} /></Card>
              <Card title="4. Shared backend resource utilization"><Lines data={chart} x="t" yLabel="Utilization (0–1)" domain={[0, 1]} lines={[{ key: "cpu", name: "CPU" }, { key: "queue", name: "queue" }]} height={190} /></Card>
              <Card title="5. Legitimate vs malicious traffic"><Lines data={chart} x="t" yLabel="Traffic volume / window" lines={[{ key: "legitimate_offered", name: "legitimate offered" }, { key: "malicious_offered", name: "malicious offered" }, { key: "legitimate_served", name: "legitimate served" }]} height={190} /></Card>
              <Card title="6. Multi-agent gateway rewards"><Note>This single-agent simulator does not emit per-gateway rewards. Use the <a className="underline" href="/multi-agent">Multi-Agent Lab</a> for QMIX/IQL team training and gateway-wise action traces. No gateway rewards are fabricated here.</Note></Card>
              <Card title="7. Attack intensity vs mitigation response"><Lines data={chart} x="t" yLabel="Fraction (0–1)" domain={[0, 1]} lines={[{ key: "attack_intensity", name: "malicious share of offered volume" }, { key: "mitigation_response", name: "fraction of malicious volume mitigated" }]} height={190} /></Card>
              <Card title="8. Agent inference latency"><Lines data={chart} x="t" yLabel="Inference time (ms / decision)" lines={[{ key: "inference_ms", name: "agent act() wall-clock time" }]} height={190} /><Note>Measured around the agent's action-selection call; the environment's simulated service latency is shown separately in evaluation reports.</Note></Card>
            </div>
          </>}
        </div>
      </div>
    </Page>
  );
}
