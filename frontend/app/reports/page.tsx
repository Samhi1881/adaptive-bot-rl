"use client";
import { useState } from "react";
import { api, API, fmt } from "@/lib/api";
import { useAsync, useConfig } from "@/lib/hooks";
import EnvForm, { defaultEnv } from "@/components/EnvForm";
import AgentPicker, { subjectBody } from "@/components/AgentPicker";
import { Badge, Btn, Card, ErrorBox, Note, NumberField, Page, Select, statusTone } from "@/components/ui";
import { useRunStream } from "@/lib/hooks";

export default function Reports() {
  const { cfg, error: cfgErr } = useConfig();
  const [subject, setSubject] = useState("baseline:rule_based");
  const [split, setSplit] = useState("val");
  const [episodes, setEpisodes] = useState(10);
  const [seed, setSeed] = useState(5000);
  const [env, setEnv] = useState(defaultEnv);
  const [results, setResults] = useState<any[]>([]);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const ds = useAsync(() => api("/api/dataset/status"));
  const [maxRows, setMaxRows] = useState(0);
  const [prepId, setPrepId] = useState<string | null>(null);
  const prep = useRunStream(prepId);
  if (!cfg) return <Page title="Evaluation & Reports"><ErrorBox error={cfgErr} /></Page>;
  const run = async () => { setErr(null); setBusy(true); try { const r = await api("/api/evaluate", { body: { ...subjectBody(subject), split, env, episodes, seed } }); setResults([r, ...results]); } catch (e: any) { setErr(e.message); } finally { setBusy(false); } };
  const preprocess = async () => { setErr(null); try { const r = await api("/api/dataset/preprocess", { body: maxRows ? { max_rows: maxRows } : {} }); setPrepId(r.id); } catch (e: any) { setErr(e.message); } };
  return (
    <Page title="Evaluation & Reports" subtitle="Evaluate any model or baseline on a split, and export the saved comparison results.">
      <ErrorBox error={err} />
      <Card title="Evaluate" className="space-y-3">
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3 items-end">
          <AgentPicker value={subject} onChange={setSubject} /><Select label="Split" value={split} onChange={setSplit} options={["train", "val", "test"]} />
          <NumberField label="Episodes" value={episodes} min={1} max={100} onChange={setEpisodes} /><NumberField label="Seed" value={seed} min={0} onChange={setSeed} />
        </div>
        <EnvForm cfg={cfg} env={env} setEnv={setEnv} includeTestOnly={split === "test"} />
        <Btn onClick={run} disabled={busy}>{busy ? "Evaluating…" : "Run evaluation"}</Btn>
        {results.length > 0 && <table><thead><tr><th>subject</th><th>split</th><th>n</th><th>return</th><th>mitigation</th><th>FPR</th><th>precision</th><th>latency ms</th><th>collapse</th></tr></thead><tbody>
          {results.map((r, i) => { const m = r.metrics; return <tr key={i}><td>{r.subject}</td><td>{r.split}</td><td>{r.episodes}</td><td>{fmt(m.mean_episode_reward)}</td><td>{fmt(m.mitigation_rate, 3)}</td><td>{fmt(m.false_positive_rate, 3)}</td><td>{fmt(m.precision, 3)}</td><td>{fmt(m.mean_latency_ms, 1)}</td><td>{fmt(m.collapse_rate, 2)}</td></tr>; })}
        </tbody></table>}
      </Card>
      <Card title="Export saved comparison results">
        <div className="flex gap-2">{["json", "csv", "md"].map((f) => <a key={f} href={`${API}/api/results/export?format=${f}`} download><span className="inline-block px-3 py-1.5 rounded-md text-sm border border-line hover:bg-raised">Download .{f}</span></a>)}</div>
        <Note>Exports contain only saved experiment results; if none exist the download returns an error message instead of a file.</Note>
      </Card>
      <Card title="IoT-SFC dataset" right={ds.data && <Badge tone={ds.data.processed ? "good" : "warn"}>{ds.data.processed ? "preprocessed" : "not preprocessed"}</Badge>}>
        {ds.data && <div className="space-y-2 text-sm">
          <div>{ds.data.dataset.citation}</div>
          <div className="text-mute text-xs">{ds.data.dataset.url} · licence {ds.data.dataset.license}</div>
          <div>Raw CSV in <code>{ds.data.raw_dir}</code>: {ds.data.raw_csv_present ? "found" : "not found"}</div>
          {ds.data.summary && <pre className="text-xs bg-raised p-2 rounded overflow-auto">{JSON.stringify(ds.data.summary, null, 1)}</pre>}
          <div className="flex gap-2 items-end max-w-md"><NumberField label="Max rows (0 = all)" value={maxRows} min={0} onChange={setMaxRows} /><Btn onClick={preprocess} disabled={prep.status === "running"}>Preprocess</Btn></div>
          {prepId && <div>Job {prepId} <Badge tone={statusTone(prep.status)}>{prep.status}</Badge></div>}
          <Note>The CSV (12.6 GB) is not bundled and not committed. Place iot_dataset_v7.csv in the folder above, then preprocess.</Note>
        </div>}
      </Card>
    </Page>
  );
}
