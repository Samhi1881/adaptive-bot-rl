"use client";
import { useState } from "react";
import { Bar, BarChart, CartesianGrid, ErrorBar, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, fmt, SERIES } from "@/lib/api";
import { useAsync } from "@/lib/hooks";
import { Card, ErrorBox, Note, Page, Select } from "@/components/ui";

const SPLITS = ["val", "test_seen", "test_unseen"];
export default function Comparison() {
  const { data, error } = useAsync(() => api("/api/results/comparison"));
  const [study, setStudy] = useState("compare");
  const [split, setSplit] = useState("test_seen");
  if (!data) return <Page title="Algorithm Comparison"><ErrorBox error={error} /></Page>;
  if (!data.available) return <Page title="Algorithm Comparison"><Card><Note>{data.reason}</Note></Card></Page>;
  const s = data.studies[study];
  const rows = Object.entries(s.agents).map(([name, a]: any) => ({ name, ...a.splits[split].mean_episode_reward, err: a.splits[split].mean_episode_reward.hi !== null ? a.splits[split].mean_episode_reward.hi - a.splits[split].mean_episode_reward.mean : 0, a }));
  const m = (a: any, k: string, d: number) => `${fmt(a.splits[split][k].mean, d)} ± ${fmt(a.splits[split][k].sd, d)}`;
  return (
    <Page title="Algorithm Comparison" subtitle="Real multi-seed evaluation results from results/phase4 (synthetic simulator). Mean ± sd across independently trained seeds; bars show 95% t-intervals.">
      <div className="grid grid-cols-2 gap-3 max-w-md"><Select label="Study" value={study} onChange={setStudy} options={Object.keys(data.studies)} /><Select label="Split" value={split} onChange={setSplit} options={SPLITS} /></div>
      <Card title={`Mean episode return · ${split}`}>
        <ResponsiveContainer width="100%" height={260}>
          <BarChart data={rows}><CartesianGrid stroke="#2e2e2e" vertical={false} /><XAxis dataKey="name" stroke="#9c9c9c" tick={{ fontSize: 11 }} /><YAxis stroke="#9c9c9c" tick={{ fontSize: 11 }} />
            <Tooltip contentStyle={{ background: "#222", border: "1px solid #2e2e2e", fontSize: 12 }} />
            <Bar dataKey="mean" fill={SERIES[0]} radius={[4, 4, 0, 0]} isAnimationActive={false}><ErrorBar dataKey="err" stroke="#efefef" /></Bar></BarChart>
        </ResponsiveContainer>
      </Card>
      <Card title="Outcome metrics">
        <table><thead><tr><th>agent</th><th>n</th><th>return</th><th>mitigation</th><th>FPR</th><th>latency ms</th><th>collapse</th></tr></thead><tbody>
          {rows.map((r) => <tr key={r.name}><td>{r.name}</td><td>{r.n}</td><td>{m(r.a, "mean_episode_reward", 2)}</td><td>{m(r.a, "mitigation_rate", 3)}</td><td>{m(r.a, "false_positive_rate", 3)}</td><td>{m(r.a, "mean_latency_ms", 1)}</td><td>{m(r.a, "collapse_rate", 2)}</td></tr>)}
        </tbody></table>
      </Card>
      <Card title={`Paired differences vs ${s.baseline} (same seeds)`}>
        <table><thead><tr><th>agent − {s.baseline}</th><th>n</th><th>mean diff [95% CI]</th><th>Cohen dz</th><th>seeds better</th><th>t p</th><th>Wilcoxon p</th></tr></thead><tbody>
          {Object.entries(s.paired_vs_baseline).map(([k, v]: any) => { const c = v[split]; return <tr key={k}><td>{k}</td><td>{c.n}</td><td>{fmt(c.mean_diff)} [{fmt(c.lo)}, {fmt(c.hi)}]</td><td>{fmt(c.cohens_dz)}</td><td>{fmt(c.frac_a_better * 100, 0)}%</td><td>{fmt(c.t_p, 3)}</td><td>{fmt(c.wilcoxon_p, 3)}</td></tr>; })}
        </tbody></table>
        <Note>Raw p-values, not corrected for multiplicity (the Holm-adjusted values are in the README). With 6–8 seeds the minimum two-sided Wilcoxon p is 0.031 (n=6) or 0.008 (n=8). Reward-ablation returns use the security_fp reward, which favours the agent trained on it; compare outcome metrics there.</Note>
      </Card>
    </Page>
  );
}
