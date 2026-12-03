"use client";
import { useState } from "react";
import { api, ACTION_COLORS, fmt } from "@/lib/api";
import { useAsync, useConfig, useRunStream } from "@/lib/hooks";
import { Badge, Btn, Card, ErrorBox, Lines, Note, NumberField, Page, Select, statusTone } from "@/components/ui";

export default function MultiAgent() {
  const { cfg, error: cfgErr } = useConfig();
  const status = useAsync(() => api("/api/multi-agent/status"));
  const saved = useAsync(() => api("/api/results/multi-agent"));
  const [algo, setAlgo] = useState("qmix");
  const [episodes, setEpisodes] = useState(60);
  const [gw, setGw] = useState(3);
  const [scenario, setScenario] = useState("mixed");
  const [seed, setSeed] = useState(0);
  const [runId, setRunId] = useState<string | null>(null);
  const [subject, setSubject] = useState("baseline:rule_based");
  const [roll, setRoll] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const { events, status: runStatus } = useRunStream(runId);
  if (!cfg) return <Page title="Multi-Agent RL Lab"><ErrorBox error={cfgErr} /></Page>;

  const eps = events.filter((e) => e.type === "episode");
  const last = eps[eps.length - 1];
  const train = async () => { setErr(null); try { const r = await api("/api/multi-agent/train", { body: { algo, episodes, n_gateways: gw, scenarios: [scenario], seed } }); setRunId(r.id); } catch (e: any) { setErr(e.message); } };
  const stop = async () => { try { await api(`/api/runs/${runId}/stop`, { method: "POST" }); } catch (e: any) { setErr(e.message); } };
  const rollout = async () => {
    setErr(null);
    try { const body: any = { n_gateways: gw, scenarios: [scenario], seed, split: "val" }; if (subject.startsWith("model:")) body.model_id = subject.slice(6); else body.baseline = subject.slice(9); setRoll(await api("/api/multi-agent/rollout", { body })); }
    catch (e: any) { setErr(e.message); }
  };
  const models = status.data?.models ?? [];
  const sd = saved.data;
  const chart = roll?.steps.map((s: any) => ({
    t: s.t, cpu: s.cpu, team: s.team_reward,
    ...Object.fromEntries(s.gateways.map((g: any) => [g.name, g.mal_offered])),
    ...Object.fromEntries(s.gateways.map((g: any) => [`${g.name}_shared_reward`, s.team_reward]))
  }));
  return (
    <Page title="Multi-Agent RL Lab" subtitle="Cooperative gateways in front of one shared backend (PettingZoo). QMIX mixes per-gateway utilities with a monotonic network; IQL is the independent-learner baseline. Simulator only.">
      <ErrorBox error={err ?? status.error} />
      <Card title="Saved multi-seed results (results/phase6)">
        {sd?.available ? (<>
          <table><thead><tr><th>policy</th><th>seeds</th><th>val return</th><th>test return</th><th>unseen return</th><th>test mitigation</th><th>test FPR</th><th>test collapse</th></tr></thead><tbody>
            {Object.entries(sd.learners).map(([k, v]: any) => <tr key={k}><td>{k}</td><td>{v.seeds.length}</td>{["val", "test_seen", "test_unseen"].map((sp) => <td key={sp}>{fmt(v.splits[sp].mean_episode_reward.mean)} ± {fmt(v.splits[sp].mean_episode_reward.sd)}</td>)}<td>{fmt(v.splits.test_seen.mitigation_rate.mean, 3)}</td><td>{fmt(v.splits.test_seen.false_positive_rate.mean, 3)}</td><td>{fmt(v.splits.test_seen.collapse_rate.mean, 2)}</td></tr>)}
            {sd.references && Object.entries(sd.references).map(([k, v]: any) => <tr key={k} className="text-mute"><td>{k} (untrained)</td><td>–</td>{["val", "test_seen", "test_unseen"].map((sp) => <td key={sp}>{fmt(v[sp].mean_episode_reward)}</td>)}<td>{fmt(v.test_seen.mitigation_rate, 3)}</td><td>{fmt(v.test_seen.false_positive_rate, 3)}</td><td>{fmt(v.test_seen.collapse_rate, 2)}</td></tr>)}
          </tbody></table>
          {sd.paired?.test_seen && <Note>QMIX − IQL (paired, test seen, n={sd.paired.test_seen.n}): {fmt(sd.paired.test_seen.mean_diff)} [{fmt(sd.paired.test_seen.lo)}, {fmt(sd.paired.test_seen.hi)}], Wilcoxon p = {fmt(sd.paired.test_seen.wilcoxon_p, 3)}. Few seeds: wide intervals.</Note>}
        </>) : <Note>{sd?.reason ?? "loading…"}</Note>}
      </Card>
      <div className="grid lg:grid-cols-3 gap-4">
        <Card title="Train / roll out" className="space-y-3">
          <div className="grid grid-cols-2 gap-3">
            <Select label="Algorithm" value={algo} onChange={setAlgo} options={["qmix", "iql"]} />
            <NumberField label="Gateways" value={gw} min={2} max={6} onChange={setGw} />
            <NumberField label="Episodes" value={episodes} min={1} max={2000} onChange={setEpisodes} />
            <NumberField label="Seed" value={seed} min={0} onChange={setSeed} />
          </div>
          <Select label="Traffic pattern" value={scenario} onChange={setScenario} options={cfg.scenarios} />
          <div className="flex gap-2"><Btn onClick={train} disabled={runStatus === "running"}>Train</Btn><Btn kind="danger" onClick={stop} disabled={runStatus !== "running"}>Stop</Btn></div>
          {runId && <div className="text-sm">{runId} <Badge tone={statusTone(runStatus)}>{runStatus}</Badge></div>}
          <hr className="border-line" />
          <div><label>Policy to roll out (validation split)</label>
            <select value={subject} onChange={(e) => setSubject(e.target.value)}>
              <optgroup label="Decentralised baselines">{status.data?.baselines.map((b: string) => <option key={b} value={`baseline:${b}`}>{b}</option>)}</optgroup>
              <optgroup label="Trained joint agents">{models.map((m: any) => <option key={m.id} value={`model:${m.id}`}>{m.id} ({m.algo}, {m.n_gateways} gw)</option>)}</optgroup>
            </select></div>
          <Btn kind="ghost" onClick={rollout}>Run episode</Btn>
          <Note>Gateways see the same scenario with different attack shares (0.6–1.4×) and share one backend, so one gateway's choice changes the load all others face.</Note>
        </Card>
        <div className="lg:col-span-2 space-y-4">
          {eps.length > 0 && <Card title="Training" right={<span className="text-xs text-mute">ε {fmt(last?.epsilon, 2)} · loss {fmt(last?.loss, 4)}</span>}>
            <Lines data={eps} x="episode" lines={[{ key: "reward", name: "team return" }, { key: "reward_ma", name: "moving avg" }]} height={200} />
          </Card>}
          {roll && <>
            <Card title={`Episode: ${roll.subject}, return ${fmt(roll.return)}${roll.collapsed ? " (service collapsed)" : ""}`}>
              <div className="space-y-1">
                {roll.steps[0].gateways.map((g: any, gi: number) => (
                  <div key={g.name} className="flex items-center gap-2"><span className="text-xs text-mute w-24">{g.name} ×{fmt(roll.shares[gi], 1)}</span>
                    <div className="flex flex-1 h-5">{roll.steps.map((s: any) => <div key={s.t} title={`t=${s.t} ${s.gateways[gi].action}`} style={{ background: ACTION_COLORS[s.gateways[gi].action], flex: 1 }} />)}</div></div>
                ))}
              </div>
              <div className="flex flex-wrap gap-3 mt-2 text-xs">{Object.entries(ACTION_COLORS).map(([k, c]) => <span key={k} className="flex items-center gap-1"><i style={{ background: c }} className="inline-block w-2.5 h-2.5 rounded-sm" />{k}</span>)}</div>
              <Note>Each row is one gateway's action per window; the label shows its attack share.</Note>
            </Card>
            <div className="grid md:grid-cols-2 gap-4">
              <Card title="Malicious requests offered per gateway"><Lines data={chart} x="t" lines={roll.steps[0].gateways.map((g: any) => ({ key: g.name }))} height={180} /></Card>
              <Card title="Shared backend CPU and team reward"><Lines data={chart} x="t" lines={[{ key: "cpu", name: "shared CPU" }, { key: "team", name: "team reward" }]} height={180} /></Card>
              <Card title="Gateway reward comparison (shared cooperative reward)">
                <Lines data={chart} x="t" lines={roll.steps[0].gateways.map((g: any) => ({ key: `${g.name}_shared_reward`, name: g.name }))} height={180} />
                <Note>QMIX/IQL are fully cooperative: every gateway receives the same team reward by design. The overlapping lines are expected, not independent local rewards.</Note>
              </Card>
            </div>
          </>}
        </div>
      </div>
    </Page>
  );
}
