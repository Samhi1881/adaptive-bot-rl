"use client";
import { useState } from "react";
import { api, ACTION_COLORS, fmt } from "@/lib/api";
import { useConfig } from "@/lib/hooks";
import EnvForm, { defaultEnv } from "@/components/EnvForm";
import AgentPicker, { subjectBody } from "@/components/AgentPicker";
import { Btn, Card, ErrorBox, Lines, Note, NumberField, Page, Select } from "@/components/ui";

export default function Replay() {
  const { cfg, error: cfgErr } = useConfig();
  const [env, setEnv] = useState(defaultEnv);
  const [subject, setSubject] = useState("baseline:rule_based");
  const [split, setSplit] = useState("val");
  const [seed, setSeed] = useState(0);
  const [ep, setEp] = useState<any>(null);
  const [i, setI] = useState(0);
  const [err, setErr] = useState<string | null>(null);
  if (!cfg) return <Page title="Episode Replay"><ErrorBox error={cfgErr} /></Page>;
  const load = async () => { setErr(null); try { const r = await api("/api/replay", { body: { ...subjectBody(subject), env, split, seed } }); setEp(r); setI(0); } catch (e: any) { setErr(e.message); } };
  const s = ep?.steps[i];
  const row = (k: string, a: any, b: any) => <tr key={k}><td>{k}</td><td>{fmt(a, 3)}</td><td>{fmt(b, 3)}</td><td className={b - a > 0.005 ? "text-warn" : b - a < -0.005 ? "text-s1" : "text-mute"}>{(b - a >= 0 ? "+" : "") + fmt(b - a, 3)}</td></tr>;
  return (
    <Page title="Episode Replay" subtitle="Step through one episode as State → Action → Reward → Next state, with the Q-values the agent saw and the reward components.">
      <ErrorBox error={err} />
      <Card className="grid grid-cols-2 md:grid-cols-4 gap-3 items-end">
        <AgentPicker value={subject} onChange={setSubject} />
        <Select label="Split" value={split} onChange={setSplit} options={["train", "val", "test"]} />
        <NumberField label="Seed" value={seed} min={0} onChange={setSeed} />
        <Btn onClick={load}>Run episode</Btn>
        <div className="col-span-2 md:col-span-4"><EnvForm cfg={cfg} env={env} setEnv={setEnv} includeTestOnly={split === "test"} /></div>
      </Card>
      {ep && s && <>
        <Card title={`Episode: ${ep.length} steps, return ${fmt(ep.return)}${ep.scenario ? ` · ${ep.scenario}` : ""}`}>
          <Lines data={ep.steps.map((x: any) => ({ t: x.t, reward: x.reward }))} x="t" lines={[{ key: "reward" }]} height={140} />
          <div className="flex items-center gap-3 mt-2">
            <Btn kind="ghost" disabled={i === 0} onClick={() => setI(i - 1)}>◀ Prev</Btn>
            <input type="range" min={0} max={ep.length - 1} value={i} onChange={(e) => setI(Number(e.target.value))} aria-label="step" />
            <Btn kind="ghost" disabled={i >= ep.length - 1} onClick={() => setI(i + 1)}>Next ▶</Btn>
            <span className="text-sm tabular-nums w-20">step {i + 1}/{ep.length}</span>
          </div>
        </Card>
        <div className="grid lg:grid-cols-3 gap-4">
          <Card title="State → Next state" className="lg:col-span-2">
            <table><thead><tr><th>feature</th><th>state</th><th>next state</th><th>Δ</th></tr></thead><tbody>
              {Object.keys(s.state).map((k) => row(k, s.state[k], s.next_state[k]))}
            </tbody></table>
          </Card>
          <div className="space-y-4">
            <Card title="Action">
              <div className="text-2xl font-semibold" style={{ color: ACTION_COLORS[s.action] }}>{s.action}</div>
              {s.q_values ? <table className="mt-2"><tbody>{cfg.actions.map((a: string, k: number) => <tr key={a}><td>{a}</td><td>{fmt(s.q_values[k], 3)}</td></tr>)}</tbody></table> : <Note>This agent has no Q-values.</Note>}
            </Card>
            <Card title={`Reward ${fmt(s.reward, 3)}`}>
              <table><tbody>{Object.entries(s.reward_components).map(([k, v]: any) => <tr key={k}><td>{k}</td><td>{fmt(v, 3)}</td></tr>)}</tbody></table>
              <Note>Ground truth (display only, never observed): {s.truth.attack_type} attack, {s.truth.legit_class} legitimate traffic. Malicious blocked {fmt(s.outcome.mal_blocked, 0)} / {fmt(s.outcome.mal_offered, 0)}; legitimate blocked {fmt(s.outcome.legit_blocked, 0)} / {fmt(s.outcome.legit_offered, 0)}.</Note>
            </Card>
          </div>
        </div>
      </>}
    </Page>
  );
}
