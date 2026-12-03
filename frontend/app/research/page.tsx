"use client";

import {
  Bar, BarChart, CartesianGrid, Cell, Legend, Pie, PieChart,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { Card, Note, Page, Stat, Badge } from "@/components/ui";

const algorithms = [
  { name: "DQN", f1: 0.9071, f1Sd: 0.0134, fpr: 0.0466, reward: 2.4327, latency: 37.18 },
  { name: "Dueling DQN", f1: 0.9064, f1Sd: 0.0063, fpr: 0.0479, reward: 2.6155, latency: 32.51 },
  { name: "Double DQN", f1: 0.8972, f1Sd: 0.0213, fpr: 0.0587, reward: 2.1962, latency: 42.04 },
  { name: "Double DQN + PER", f1: 0.8950, f1Sd: 0.0379, fpr: 0.0388, reward: 1.7401, latency: 38.87 },
  { name: "Q-Learning", f1: 0.7359, f1Sd: 0.1167, fpr: 0.0541, reward: -0.4332, latency: 30.82 },
  { name: "SARSA", f1: 0.6899, f1Sd: 0.1575, fpr: 0.0679, reward: -1.4777, latency: 44.44 },
];
const generalisation = [
  { metric: "F1", validation: 0.9064, test: 0.7484 },
  { metric: "Precision", validation: 0.9138, test: 0.7173 },
  { metric: "Recall", validation: 0.9001, test: 0.7956 },
  { metric: "FPR", validation: 0.0479, test: 0.0425 },
];
const actions = [
  { action: "Allow", share: 58.19 },
  { action: "Rate limit", share: 15.44 },
  { action: "Block", share: 20.19 },
  { action: "Challenge", share: 5.69 },
  { action: "Throttle", share: 0.50 },
];
const palette = ["#16a085", "#d69e2e", "#e05a78", "#4d8de0", "#e47b37"];

const pct = (v: number) => (v * 100).toFixed(2) + "%";
const fixed = (v: number, d = 4) => v.toFixed(d);

export default function ResearchResults() {
  return (
    <Page title="Research Results & Diagnostics" subtitle="Phase 3 multi-seed validation, Phase 4 held-out test evaluation, and Phase 5 diagnostic analysis. All displayed figures are from saved experiment records.">
      <div className="flex flex-wrap gap-2">
        <Badge tone="good">Phase 3 · 5 training seeds</Badge>
        <Badge tone="good">Phase 4 · held-out test</Badge>
        <Badge tone="good">Phase 5 · diagnostics complete</Badge>
        <Badge tone="warn">Simulator-based mitigation outcomes</Badge>
      </div>

      <div className="grid grid-cols-2 xl:grid-cols-4 gap-3">
        <Card><Stat label="Selected policy" value="Dueling DQN" sub="Chosen using validation results" /></Card>
        <Card><Stat label="Validation mean F1" value="0.9064" sub="5 independent training seeds" /></Card>
        <Card><Stat label="Held-out test mean F1" value="0.7484" sub="5 checkpoints · 10 episode seeds each" /></Card>
        <Card><Stat label="Test mean FPR" value="4.25%" sub="Mean across training seeds" /></Card>
      </div>

      <div className="grid xl:grid-cols-2 gap-4">
        <Card title="Phase 3 · Algorithm comparison (validation)">
          <div className="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={algorithms} margin={{ top: 8, right: 8, bottom: 38, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#30343b" vertical={false} />
                <XAxis dataKey="name" angle={-20} textAnchor="end" interval={0} height={66} tick={{ fill: "#aab2bf", fontSize: 10 }} />
                <YAxis domain={[0, 1]} tick={{ fill: "#aab2bf", fontSize: 11 }} />
                <Tooltip contentStyle={{ background: "#171b22", border: "1px solid #343a46" }} />
                <Bar dataKey="f1" name="Mean F1" fill="#4d8de0" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <Note>Bars show mean F1 over five independent training seeds. Standard deviations are listed in the table below.</Note>
          <div className="overflow-x-auto mt-3">
            <table><thead><tr><th>Algorithm</th><th>F1 mean ± SD</th><th>FPR</th><th>Reward</th><th>Latency</th></tr></thead>
              <tbody>{algorithms.map(a => <tr key={a.name}><td>{a.name}</td><td>{fixed(a.f1)} ± {fixed(a.f1Sd)}</td><td>{pct(a.fpr)}</td><td>{fixed(a.reward, 3)}</td><td>{a.latency.toFixed(2)} ms</td></tr>)}</tbody>
            </table>
          </div>
        </Card>

        <Card title="Generalisation · validation vs held-out test">
          <div className="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={generalisation} margin={{ top: 8, right: 12, bottom: 8, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#30343b" vertical={false} />
                <XAxis dataKey="metric" tick={{ fill: "#aab2bf", fontSize: 11 }} />
                <YAxis domain={[0, 1]} tick={{ fill: "#aab2bf", fontSize: 11 }} />
                <Tooltip contentStyle={{ background: "#171b22", border: "1px solid #343a46" }} />
                <Legend />
                <Bar dataKey="validation" name="Validation" fill="#4d8de0" radius={[4, 4, 0, 0]} />
                <Bar dataKey="test" name="Held-out test" fill="#d69e2e" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <Note>Validation values are Phase 3 means; test values are Phase 4 means. FPR is lower-is-better, unlike the other metrics.</Note>
          <div className="mt-3 rounded-lg border border-line p-3">
            <div className="text-xs text-mute">F1 difference</div>
            <div className="text-2xl font-semibold tabular-nums">−15.80 percentage points</div>
            <p className="text-xs text-mute mt-1">Validation 0.9064 → test 0.7484. This is a generalisation gap; its cause requires further analysis.</p>
          </div>
        </Card>
      </div>

      <div className="grid xl:grid-cols-2 gap-4">
        <Card title="Selected policy · validation action distribution">
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie data={actions} dataKey="share" nameKey="action" cx="50%" cy="50%" outerRadius={100} label={({ name, percent }) => `${name}: ${(Number(percent) * 100).toFixed(1)}%`}>
                  {actions.map((a, i) => <Cell key={a.action} fill={palette[i]} />)}
                </Pie>
                <Tooltip formatter={(v: any) => `${Number(v).toFixed(2)}%`} contentStyle={{ background: "#171b22", border: "1px solid #343a46" }} />
              </PieChart>
            </ResponsiveContainer>
          </div>
          <Note>Phase 3 Dueling DQN mean action fractions across five training seeds, expressed as percentages.</Note>
        </Card>
        <Card title="Held-out test · selected policy metrics">
          <div className="grid grid-cols-2 gap-4">
            <Stat label="Precision" value="0.7173" sub="SD 0.1139" />
            <Stat label="Recall" value="0.7956" sub="SD 0.0404" />
            <Stat label="F1" value="0.7484" sub="SD 0.0562" />
            <Stat label="FPR" value="4.25%" sub="SD 2.59 pp" />
            <Stat label="Mean reward" value="1.2530" sub="SD 0.4056" />
            <Stat label="Mean latency" value="32.80 ms" sub="SD 10.06 ms" />
          </div>
          <Note>Aggregated over five independently trained checkpoints. Each checkpoint was evaluated using the same ten held-out test episode seeds.</Note>
        </Card>
      </div>

      <Card title="Phase 5 · diagnostic outputs">
        <p className="text-sm text-ink">Phase 5 completed on validation and test using the same locked episode seeds. It generated per-episode metrics, per-seed split summaries, pooled confusion counts, attack-type diagnostics and step-level action traces.</p>
        <div className="grid md:grid-cols-2 gap-2 text-sm mt-3">
          {["per_episode_metrics.csv", "per_seed_split_summary.csv", "pooled_confusion_by_seed.csv", "attack_type_diagnostics.csv", "step_action_trace.csv", "protocol.json"].map(name => <div key={name} className="border border-line rounded-md px-3 py-2 font-mono text-xs">{name}</div>)}
        </div>
        <Note>These diagnostic files are generated in your Codespaces workspace at results/real_data/phase5_diagnostics. Commit them to the branch before wiring interactive replay and confusion-matrix drill-down to the saved records.</Note>
      </Card>

      <Card title="Interpretation and limitations">
        <ul className="list-disc pl-5 text-sm space-y-2">
          <li>DQN has the highest Phase 3 mean F1 (0.9071), while Dueling DQN is nearly identical (0.9064) and has the lowest F1 standard deviation (0.0063) among the six algorithms.</li>
          <li>Double DQN + PER has the lowest Phase 3 mean FPR (3.88%), but a lower mean F1 (0.8950).</li>
          <li>Test results are reported for the validation-selected Dueling DQN policy; test data was not used for tuning or model selection.</li>
          <li>Mitigation outcomes depend on counterfactual action-effect assumptions in the simulator. They are not measured production traffic responses.</li>
          <li>The mixed environment overlays recorded malicious portions onto benign background windows; it is a simulated composition, not a directly observed mixed traffic stream.</li>
        </ul>
      </Card>
    </Page>
  );
}
