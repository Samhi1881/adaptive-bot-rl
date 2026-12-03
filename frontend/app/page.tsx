"use client";
import Link from "next/link";
import { api, fmt } from "@/lib/api";
import { useAsync } from "@/lib/hooks";
import { Badge, Card, ErrorBox, Note, Page, Stat, statusTone } from "@/components/ui";

export default function Overview() {
  const ov = useAsync(() => api("/api/results/overview"));
  const runs = useAsync(() => api("/api/runs"));
  const models = useAsync(() => api("/api/models"));
  const ds = useAsync(() => api("/api/dataset/status"));
  const ref = ov.data?.references;
  return (
    <Page title="Overview" subtitle="Real experiment metrics read from saved results. Nothing on this page is placeholder data: where results do not exist, it says so.">
      <ErrorBox error={ov.error ?? runs.error} />
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <Card><Stat label="Phase-4 trained agents" value={ov.data?.phase4_runs ?? "…"} sub="simulator, multi-seed" /></Card>
        <Card><Stat label="Best on test (seen)" value={ov.data?.best_on_test_seen ? fmt(ov.data.best_on_test_seen.reward) : "n/a"} sub={ov.data?.best_on_test_seen?.agent} /></Card>
        <Card><Stat label="Rule-based (test)" value={ref ? fmt(ref.rule_based.mean_episode_reward) : "n/a"} sub="reference policy" /></Card>
        <Card><Stat label="Your training runs" value={runs.data?.runs.filter((r: any) => r.kind === "train").length ?? "…"} sub={`${models.data?.models.length ?? 0} checkpoints`} /></Card>
      </div>
      <div className="grid md:grid-cols-2 gap-4">
        <Card title="Reference policies (test, seen families)">
          {ref ? (
            <table><thead><tr><th>policy</th><th>return</th><th>mitigation</th><th>FPR</th></tr></thead><tbody>
              {Object.entries(ref).map(([k, m]: any) => <tr key={k}><td>{k}</td><td>{fmt(m.mean_episode_reward)}</td><td>{fmt(m.mitigation_rate, 3)}</td><td>{fmt(m.false_positive_rate, 3)}</td></tr>)}
            </tbody></table>
          ) : <Note>No reference results found. Run <code>python -m experiments.phase4 run</code>.</Note>}
          <Note>Simulator results; action effects are modelling assumptions. The one-step oracle is a diagnostic, not an upper bound.</Note>
        </Card>
        <Card title="Dataset (IoT-SFC v8)">
          {ds.data && <div className="space-y-2 text-sm">
            <div>{ds.data.dataset.title}</div>
            <div className="flex gap-2"><Badge tone={ds.data.processed ? "good" : "warn"}>{ds.data.processed ? "preprocessed" : "not preprocessed"}</Badge><Badge>{ds.data.raw_csv_present ? "raw CSV present" : "raw CSV absent"}</Badge></div>
            <Note>All experiments shown so far used the synthetic simulator. <Link className="underline" href="/reports">Dataset actions</Link></Note>
          </div>}
        </Card>
      </div>
      <Card title="Recent runs">
        {runs.data?.runs.length ? (
          <table><thead><tr><th>id</th><th>kind</th><th>status</th><th>episodes</th></tr></thead><tbody>
            {runs.data.runs.slice(0, 8).map((r: any) => <tr key={r.id}><td>{r.id}</td><td>{r.kind}</td><td><Badge tone={statusTone(r.status)}>{r.status}</Badge></td><td>{r.episodes_done}</td></tr>)}
          </tbody></table>
        ) : <Note>No runs yet. Start one in the <Link className="underline" href="/training">RL Training Lab</Link>.</Note>}
      </Card>
    </Page>
  );
}
