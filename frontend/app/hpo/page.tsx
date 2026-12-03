"use client";
import { useState } from "react";
import { api, fmt } from "@/lib/api";
import { useAsync, useRunStream } from "@/lib/hooks";
import { Badge, Btn, Card, ErrorBox, Lines, Note, NumberField, Page, statusTone } from "@/components/ui";

export default function HPO() {
  const saved = useAsync(() => api("/api/results/optuna"));
  const [trials, setTrials] = useState(4);
  const [episodes, setEpisodes] = useState(40);
  const [runId, setRunId] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const { events, status } = useRunStream(runId);
  const live = events.filter((e) => e.type === "trial");
  const start = async () => { setErr(null); try { const r = await api("/api/tune/run", { body: { trials, episodes } }); setRunId(r.id); } catch (e: any) { setErr(e.message); } };
  const stop = async () => { try { await api(`/api/runs/${runId}/stop`, { method: "POST" }); } catch (e: any) { setErr(e.message); } };
  const d = saved.data;
  return (
    <Page title="Hyperparameter Optimization" subtitle="Optuna (TPE) over learning rate, γ, batch size and PER α for Double DQN + PER. Objective: validation return only; test data is never used for tuning.">
      <ErrorBox error={err ?? saved.error} />
      <div className="grid lg:grid-cols-3 gap-4">
        <Card title="Run a study" className="space-y-3">
          <NumberField label="Trials" value={trials} min={1} max={50} onChange={setTrials} />
          <NumberField label="Episodes per trial" value={episodes} min={10} max={500} onChange={setEpisodes} />
          <div className="flex gap-2"><Btn onClick={start} disabled={status === "running"}>Start study</Btn><Btn kind="danger" onClick={stop} disabled={status !== "running"}>Stop</Btn></div>
          <Note>Quick studies here are small by design (one seed per trial) and noisy; they are for exploration. The saved study on the right used 2 seeds per trial.</Note>
          {runId && <div className="text-sm">Run {runId} <Badge tone={statusTone(status)}>{status}</Badge></div>}
        </Card>
        <Card title="Live trials" className="lg:col-span-2">
          {live.length ? <><Lines data={live} x="number" yLabel="val return" lines={[{ key: "value" }]} height={180} />
            <table><thead><tr><th>#</th><th>val return</th><th>params</th></tr></thead><tbody>{live.map((t) => <tr key={t.number}><td>{t.number}</td><td>{fmt(t.value)}</td><td className="text-xs">{Object.entries(t.params).map(([k, v]: any) => `${k}=${typeof v === "number" ? Number(v.toPrecision(3)) : v}`).join(" · ")}</td></tr>)}</tbody></table></> : <Note>No trials yet in this session.</Note>}
        </Card>
      </div>
      <Card title="Saved study (results/phase4/optuna.json)">
        {d?.available ? <div className="space-y-4">
          <table><thead><tr><th>#</th><th>val return</th><th>lr</th><th>γ</th><th>batch</th><th>target upd.</th><th>α</th><th>hidden</th></tr></thead><tbody>
            {d.trials.map((t: any) => <tr key={t.number}><td>{t.number}</td><td>{fmt(t.value)}</td><td>{Number(t.params.lr).toExponential(1)}</td><td>{fmt(t.params.gamma, 3)}</td><td>{t.params.batch_size}</td><td>{t.params.target_update_every}</td><td>{fmt(t.params.per_alpha, 2)}</td><td>{t.params.hidden}</td></tr>)}
          </tbody></table>
          <div><div className="text-sm mb-1">Tuned vs default, 6 fresh seeds (paired)</div>
            <table><thead><tr><th>split</th><th>default</th><th>tuned</th><th>diff [95% CI]</th><th>t p</th><th>Wilcoxon p</th></tr></thead><tbody>
              {["val", "test_seen", "test_unseen"].map((sp) => { const p = d.paired_tuned_minus_default[sp]; return <tr key={sp}><td>{sp}</td><td>{fmt(d.mean_ci.default[sp].mean)}</td><td>{fmt(d.mean_ci.tuned[sp].mean)}</td><td>{fmt(p.mean_diff)} [{fmt(p.lo)}, {fmt(p.hi)}]</td><td>{fmt(p.t_p, 3)}</td><td>{fmt(p.wilcoxon_p, 3)}</td></tr>; })}
            </tbody></table></div>
        </div> : <Note>{d?.reason ?? "loading…"}</Note>}
      </Card>
    </Page>
  );
}
