"use client";
import { useEffect, useState } from "react";
import { api, ACTION_COLORS, fmt } from "@/lib/api";
import { useAsync, useConfig, useRunStream } from "@/lib/hooks";
import EnvForm, { defaultEnv } from "@/components/EnvForm";
import { Badge, Btn, Card, ErrorBox, Field, Lines, Note, NumberField, Page, Select, Stat, statusTone } from "@/components/ui";

export default function Training() {
  const { cfg, error: cfgErr } = useConfig();
  const [phase, setPhase] = useState("phase4");
  const [agent, setAgent] = useState("dueling_double_dqn_per");
  const [episodes, setEpisodes] = useState(100);
  const [seed, setSeed] = useState(42);
  const [env, setEnv] = useState(defaultEnv);
  const [hp, setHp] = useState<Record<string, string>>({});
  const [evalEvery, setEvalEvery] = useState(20);
  const [runId, setRunId] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const runs = useAsync(() => api("/api/runs?kind=train"));
  const { events, status } = useRunStream(runId);
  useEffect(() => {
    if (runId || !runs.data?.runs?.length) return;
    const latest = runs.data.runs.find((r: any) => r.status === "running" || r.status === "queued") ?? runs.data.runs[0];
    if (latest) setRunId(latest.id);
  }, [runs.data, runId]);
  if (!cfg) return <Page title="RL Training Lab"><ErrorBox error={cfgErr} /></Page>;

  const phase2Configs = [
    { value: "q_learning", label: "Q-Learning", agent: "q_learning", reward: "security_fp", hyperparams: {} },
    { value: "sarsa", label: "SARSA", agent: "sarsa", reward: "security_fp", hyperparams: {} },
    { value: "dqn", label: "DQN", agent: "dqn", reward: "security_fp", hyperparams: {} },
    { value: "double_dqn", label: "Double DQN", agent: "double_dqn", reward: "security_fp", hyperparams: {} },
    { value: "double_dqn_per", label: "Double DQN + PER", agent: "double_dqn_per", reward: "security_fp", hyperparams: {} },
    { value: "dueling_dqn", label: "Dueling DQN", agent: "dueling_dqn", reward: "security_fp", hyperparams: {} },
  ];
  const phase4Configs = cfg.training_configs ?? [];
  const trainingConfigs = phase === "phase2" ? phase2Configs : phase4Configs;
  const eps = events.filter((e) => e.type === "episode");
  const last = eps[eps.length - 1];
  const selectedConfig = trainingConfigs.find((item: any) => item.value === agent) ?? trainingConfigs[0];
  const hyper = () => {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(hp)) {
      if (v === "") continue;
      if ((selectedConfig?.agent === "q_learning" || selectedConfig?.agent === "sarsa") && !["lr", "gamma", "exploration"].includes(k)) continue;
      out[k] = k === "exploration" ? v : Number(v);
    }
    return out;
  };
  const start = async () => {
    setErr(null);
    try {
      const hyperparams = hyper();
      Object.assign(hyperparams, selectedConfig.hyperparams ?? {});
      const trainingEnv = { ...env, reward: selectedConfig.reward };
      const r = await api("/api/train", { body: { agent: selectedConfig.agent, episodes, seed, env: trainingEnv, hyperparams, eval_every: evalEvery, note: `Experiment config: ${selectedConfig.value}` } });
      setRunId(r.id);
      runs.reload();
    } catch (e: any) { setErr(e.message); }
  };
  const startMentorDemo = async () => {
    setErr(null);
    const demoEnv = {
      source: "synthetic",
      scenarios: ["normal", "high_volume_attack", "distributed_attack", "credential_stuffing", "mixed"],
      reward: "security_qos_cost",
      length: 120,
      attack_volume_scale: 1,
      dataset_mode: "mixed",
    };
    try {
      const r = await api("/api/train", { body: {
        agent: "dueling_double_dqn_per", episodes: 100, seed: 42, env: demoEnv,
        hyperparams: {}, eval_every: 20,
        note: "Mentor demo - Dueling Double DQN with prioritized replay",
      } });
      setAgent("dueling_double_dqn_per");
      setEpisodes(100);
      setSeed(42);
      setEvalEvery(20);
      setEnv(demoEnv as any);
      setRunId(r.id);
      runs.reload();
    } catch (e: any) { setErr(e.message); }
  };
  const stop = async () => { try { await api(`/api/runs/${runId}/stop`, { method: "POST" }); } catch (e: any) { setErr(e.message); } };
  const del = async (id: string) => { try { await api(`/api/runs/${id}`, { method: "DELETE" }); if (id === runId) setRunId(null); runs.reload(); } catch (e: any) { setErr(e.message); } };
  const hpField = (k: string, label: string, ph: string) => <Field label={label}><input placeholder={ph} value={hp[k] ?? ""} onChange={(e) => setHp({ ...hp, [k]: e.target.value })} /></Field>;
  const running = status === "running" || status === "connecting";
  const actionData = eps.map((e) => ({ episode: e.episode, ...e.action_dist }));

  return (
    <Page title="RL Training Lab" subtitle="One-click mentor demo plus live reward, loss, exploration and action-mix metrics. Existing active runs reconnect automatically.">
      <ErrorBox error={err} />
      <div className="grid lg:grid-cols-3 gap-4">
        <Card title="Experiment setup" className="lg:col-span-1 space-y-3">
          <Select label="Training phase" value={phase} onChange={(v) => { setPhase(v); setAgent(v === "phase2" ? "q_learning" : "double_dqn_per"); }} options={[{ value: "phase2", label: "Phase 2 · Single-Agent RL" }, { value: "phase4", label: "Phase 4 · Advanced Experiments" }]} />
          <Select label="Algorithm / experiment" value={agent} onChange={setAgent} options={trainingConfigs.map(({ value, label }: any) => ({ value, label }))} />
          <div className="grid grid-cols-3 gap-3">
            <NumberField label="Episodes" value={episodes} min={1} max={5000} onChange={setEpisodes} />
            <NumberField label="Seed" value={seed} min={0} onChange={setSeed} />
            <NumberField label="Val every" value={evalEvery} min={0} onChange={setEvalEvery} />
          </div>
          <EnvForm cfg={cfg} env={env} setEnv={setEnv} multi />
          <div className="grid grid-cols-2 gap-3">
            {hpField("lr", "Learning rate", String(cfg.dqn_defaults.lr))}{hpField("gamma", "Discount γ", String(cfg.dqn_defaults.gamma))}
            {hpField("batch_size", "Batch size", String(cfg.dqn_defaults.batch_size))}{hpField("per_alpha", "PER α", String(cfg.dqn_defaults.per_alpha))}
            <Field label="Exploration"><select value={hp.exploration ?? ""} onChange={(e) => setHp({ ...hp, exploration: e.target.value })}><option value="">default</option><option>epsilon_greedy</option><option>softmax</option></select></Field>
          </div>
          <Note>Blank fields use agent defaults. Q-Learning and SARSA use tabular updates; neural-network-only settings are ignored for these agents. Phase 4 entries apply their registered reward and exploration overrides.</Note>
          <div className="flex flex-wrap gap-2"><Btn onClick={startMentorDemo} disabled={running}>Start mentor demo</Btn><Btn kind="ghost" onClick={start} disabled={running}>Start custom training</Btn><Btn kind="danger" onClick={stop} disabled={!running || !runId}>Stop</Btn></div>
        </Card>
        <div className="lg:col-span-2 space-y-4">
          <Card title={runId ? `Run ${runId}` : "No active run"} right={<Badge tone={statusTone(status)}>{status}</Badge>}>
            <div className="grid grid-cols-4 gap-4">
              <Stat label="Episode" value={last ? `${last.episode}/${episodes}` : "–"} />
              <Stat label="Return (MA)" value={fmt(last?.reward_ma)} />
              <Stat label="Loss" value={fmt(last?.loss, 4)} />
              <Stat label={cfg.dqn_defaults && last ? "Exploration" : "Exploration"} value={fmt(last?.exploration, 3)} />
            </div>
          </Card>
          <Card title="Episode return"><Lines data={eps} x="episode" lines={[{ key: "reward", name: "return" }, { key: "reward_ma", name: "moving avg" }]} /></Card>
          <div className="grid md:grid-cols-2 gap-4">
            <Card title="Training loss"><Lines data={eps.filter((e) => e.loss !== null)} x="episode" lines={[{ key: "loss" }]} height={180} /></Card>
            <Card title="Action mix per episode"><Lines data={actionData} x="episode" height={180} lines={cfg.actions.map((a: string) => ({ key: a, color: ACTION_COLORS[a] }))} /></Card>
          </div>
        </div>
      </div>
      <Card title="Training runs">
        <table><thead><tr><th>id</th><th>agent</th><th>status</th><th>episodes</th><th></th></tr></thead><tbody>
          {runs.data?.runs.map((r: any) => (
            <tr key={r.id}><td><button className="underline" onClick={() => setRunId(r.id)}>{r.id}</button></td><td>{r.params.agent}</td><td><Badge tone={statusTone(r.status)}>{r.status}</Badge></td><td>{r.episodes_done}/{r.params.episodes}</td>
              <td><Btn kind="ghost" disabled={r.status === "running" || r.status === "queued"} onClick={() => del(r.id)}>Delete</Btn></td></tr>
          ))}
        </tbody></table>
        {!runs.data?.runs.length && <Note>No runs yet.</Note>}
      </Card>
    </Page>
  );
}
