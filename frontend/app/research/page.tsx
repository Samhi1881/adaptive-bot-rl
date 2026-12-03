"use client";

import { useMemo, useState } from "react";
import {
  Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, Pie, PieChart,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { Card, Note, Page, Stat, Badge } from "@/components/ui";
import diagnosticData from "@/lib/phase5Diagnostics.json";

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
  { action: "Allow", share: 58.19 }, { action: "Rate limit", share: 15.44 },
  { action: "Block", share: 20.19 }, { action: "Challenge", share: 5.69 },
  { action: "Throttle", share: 0.50 },
];
const palette = ["#16a085", "#d69e2e", "#e05a78", "#4d8de0", "#e47b37"];
const pct = (v: number) => (v * 100).toFixed(2) + "%";
const fixed = (v: number, d = 4) => v.toFixed(d);
const seeds = [42, 123, 2026, 3407, 5678];
const episodeSeeds = [2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009];

export default function ResearchResults() {
  const [split, setSplit] = useState<"val" | "test">("test");
  const [trainingSeed, setTrainingSeed] = useState(42);
  const [episodeSeed, setEpisodeSeed] = useState(2000);
  const selectedConfusion = diagnosticData.confusion.find(r => r.split === split && r.trainingSeed === trainingSeed);
  const selectedEpisodes = diagnosticData.episodes.filter(r => r.split === split && r.trainingSeed === trainingSeed);
  const episode = selectedEpisodes.find(r => r.episodeSeed === (split === "test" ? episodeSeed : 1000 + (episodeSeed - 2000)));
  const trace = split === "test" && trainingSeed === 42 && episodeSeed === 2000 ? diagnosticData.trace.steps : [];
  const attackData = useMemo(() => diagnosticData.attacks
    .filter(a => a.attackType !== "none")
    .map(a => ({ name: a.attackType.replaceAll("_", " "), recall: a.recall == null ? 0 : a.recall * 100, fpr: a.fpr * 100, windows: a.windows }))
    .sort((a, b) => b.windows - a.windows), []);

  return (
    <Page title="Research Results & Diagnostics" subtitle="Phase 3 multi-seed validation, Phase 4 held-out test evaluation, and Phase 5 error and policy-behaviour diagnostics.">
      <div className="flex flex-wrap gap-2">
        <Badge tone="good">Phase 3 · 5 training seeds</Badge>
        <Badge tone="good">Phase 4 · held-out test</Badge>
        <Badge tone="good">Phase 5 · diagnostics connected</Badge>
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
          <div className="h-80"><ResponsiveContainer width="100%" height="100%">
            <BarChart data={algorithms} margin={{ top: 8, right: 8, bottom: 38, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#30343b" vertical={false} />
              <XAxis dataKey="name" angle={-20} textAnchor="end" interval={0} height={66} tick={{ fill: "#aab2bf", fontSize: 10 }} />
              <YAxis domain={[0, 1]} tick={{ fill: "#aab2bf", fontSize: 11 }} />
              <Tooltip contentStyle={{ background: "#171b22", border: "1px solid #343a46" }} />
              <Bar dataKey="f1" name="Mean F1" fill="#4d8de0" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer></div>
          <Note>Bars show mean F1 over five independent training seeds. Standard deviations are shown below.</Note>
          <div className="overflow-x-auto mt-3"><table><thead><tr><th>Algorithm</th><th>F1 mean ± SD</th><th>FPR</th><th>Reward</th><th>Latency</th></tr></thead>
            <tbody>{algorithms.map(a => <tr key={a.name}><td>{a.name}</td><td>{fixed(a.f1)} ± {fixed(a.f1Sd)}</td><td>{pct(a.fpr)}</td><td>{fixed(a.reward, 3)}</td><td>{a.latency.toFixed(2)} ms</td></tr>)}</tbody></table></div>
        </Card>
        <Card title="Generalisation · validation vs held-out test">
          <div className="h-80"><ResponsiveContainer width="100%" height="100%">
            <BarChart data={generalisation} margin={{ top: 8, right: 12, bottom: 8, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#30343b" vertical={false} />
              <XAxis dataKey="metric" tick={{ fill: "#aab2bf", fontSize: 11 }} /><YAxis domain={[0, 1]} tick={{ fill: "#aab2bf", fontSize: 11 }} />
              <Tooltip contentStyle={{ background: "#171b22", border: "1px solid #343a46" }} /><Legend />
              <Bar dataKey="validation" name="Validation" fill="#4d8de0" radius={[4, 4, 0, 0]} />
              <Bar dataKey="test" name="Held-out test" fill="#d69e2e" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer></div>
          <Note>Validation values are Phase 3 means; test values are Phase 4 means. FPR is lower-is-better.</Note>
          <div className="mt-3 rounded-lg border border-line p-3"><div className="text-xs text-mute">F1 difference</div>
            <div className="text-2xl font-semibold tabular-nums">−15.80 percentage points</div>
            <p className="text-xs text-mute mt-1">Validation 0.9064 → test 0.7484. The cause of this generalisation gap requires further analysis.</p>
          </div>
        </Card>
      </div>

      <div className="grid xl:grid-cols-2 gap-4">
        <Card title="Selected policy · validation action distribution">
          <div className="h-72"><ResponsiveContainer width="100%" height="100%"><PieChart>
            <Pie data={actions} dataKey="share" nameKey="action" cx="50%" cy="50%" outerRadius={100} label={({ name, percent }) => `${name}: ${(Number(percent) * 100).toFixed(1)}%`}>
              {actions.map((a, i) => <Cell key={a.action} fill={palette[i]} />)}
            </Pie>
            <Tooltip formatter={(v: any) => `${Number(v).toFixed(2)}%`} contentStyle={{ background: "#171b22", border: "1px solid #343a46" }} />
          </PieChart></ResponsiveContainer></div>
          <Note>Phase 3 Dueling DQN mean action fractions across five training seeds.</Note>
        </Card>
        <Card title="Held-out test · selected policy metrics">
          <div className="grid grid-cols-2 gap-4">
            <Stat label="Precision" value="0.7173" sub="SD 0.1139" /><Stat label="Recall" value="0.7956" sub="SD 0.0404" />
            <Stat label="F1" value="0.7484" sub="SD 0.0562" /><Stat label="FPR" value="4.25%" sub="SD 2.59 pp" />
            <Stat label="Mean reward" value="1.2530" sub="SD 0.4056" /><Stat label="Mean latency" value="32.80 ms" sub="SD 10.06 ms" />
          </div>
          <Note>Aggregated over five independently trained checkpoints, each evaluated on ten held-out test episode seeds.</Note>
        </Card>
      </div>

      <Card title="Phase 5 · interactive error analysis">
        <div className="grid sm:grid-cols-3 gap-3">
          <div><label htmlFor="diag-split">Evaluation split</label><select id="diag-split" value={split} onChange={e => {setSplit(e.target.value as "val" | "test");setEpisodeSeed(e.target.value === "test" ? 2000 : 1000);}}><option value="val">Validation (10 episodes)</option><option value="test">Held-out test (10 episodes)</option></select></div>
          <div><label htmlFor="diag-training-seed">Training seed</label><select id="diag-training-seed" value={trainingSeed} onChange={e => setTrainingSeed(Number(e.target.value))}>{seeds.map(s=><option key={s} value={s}>{s}</option>)}</select></div>
          <div><label htmlFor="diag-episode-seed">Episode seed</label><select id="diag-episode-seed" value={episodeSeed} onChange={e=>setEpisodeSeed(Number(e.target.value))}>{(split === "test" ? episodeSeeds : episodeSeeds.map(s=>s-1000+1000)).map(s=><option key={s} value={s}>{s}</option>)}</select></div>
        </div>
        {selectedConfusion && <div className="grid grid-cols-2 xl:grid-cols-4 gap-3 mt-4">
          <Card><Stat label="TP · malicious blocked" value={Math.round(selectedConfusion.tp).toLocaleString()} /></Card>
          <Card><Stat label="FP · legitimate blocked" value={Math.round(selectedConfusion.fp).toLocaleString()} /></Card>
          <Card><Stat label="FN · malicious passed" value={Math.round(selectedConfusion.fn).toLocaleString()} /></Card>
          <Card><Stat label="TN · legitimate served" value={Math.round(selectedConfusion.tn).toLocaleString()} /></Card>
        </div>}
        {selectedConfusion && <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mt-3">
          <Stat label="Precision" value={fixed(selectedConfusion.precision,3)} /><Stat label="Recall" value={fixed(selectedConfusion.recall,3)} />
          <Stat label="F1" value={fixed(selectedConfusion.f1,3)} /><Stat label="False-positive rate" value={pct(selectedConfusion.fpr)} />
        </div>}
        <div className="mt-4">
          <h3 className="text-sm font-medium mb-2">Episode-level F1 · selected training seed</h3>
          <div className="h-56"><ResponsiveContainer width="100%" height="100%"><LineChart data={selectedEpisodes}>
            <CartesianGrid strokeDasharray="3 3" stroke="#30343b" vertical={false} /><XAxis dataKey="episodeSeed" tick={{fill:"#aab2bf",fontSize:10}} /><YAxis domain={[0,1]} tick={{fill:"#aab2bf",fontSize:10}} />
            <Tooltip contentStyle={{background:"#171b22",border:"1px solid #343a46"}} /><Line type="monotone" dataKey="f1" name="Episode F1" stroke="#4d8de0" strokeWidth={2} connectNulls dot={{r:3}} />
          </LineChart></ResponsiveContainer></div>
        </div>
        {episode && <div className="text-xs text-mute mt-2">Selected episode {episode.episodeSeed}: F1 {episode.f1 == null ? "undefined (no positive predictions)" : fixed(episode.f1,3)}, reward {fixed(episode.reward,3)}, latency {fixed(episode.latency,1)} ms.</div>}
        <Note>Confusion counts are traffic-volume weighted and can be fractional because the simulator models offered and served traffic volumes.</Note>
      </Card>

      <Card title="Phase 5 · attack-type diagnostics">
        <p className="text-xs text-mute mb-3">Pooled across the saved validation and test diagnostic records and all five training seeds. Attack labels are reported as recorded in the mixed-window diagnostic output.</p>
        <div className="h-80"><ResponsiveContainer width="100%" height="100%"><BarChart data={attackData} margin={{bottom:36,left:0,right:8}}>
          <CartesianGrid strokeDasharray="3 3" stroke="#30343b" vertical={false}/><XAxis dataKey="name" angle={-25} textAnchor="end" interval={0} height={65} tick={{fill:"#aab2bf",fontSize:10}}/><YAxis domain={[0,100]} tick={{fill:"#aab2bf",fontSize:10}}/>
          <Tooltip contentStyle={{background:"#171b22",border:"1px solid #343a46"}}/><Legend/><Bar dataKey="recall" name="Recall (%)" fill="#4d8de0"/><Bar dataKey="fpr" name="FPR (%)" fill="#d69e2e"/>
        </BarChart></ResponsiveContainer></div>
        <div className="overflow-x-auto mt-3"><table><thead><tr><th>Attack label</th><th>Windows</th><th>Recall</th><th>FPR</th></tr></thead><tbody>
          {attackData.map(a=><tr key={a.name}><td className="capitalize">{a.name}</td><td>{a.windows.toLocaleString()}</td><td>{a.recall.toFixed(2)}%</td><td>{a.fpr.toFixed(2)}%</td></tr>)}
        </tbody></table></div>
        <Note>These are descriptive pooled diagnostics, not a causal comparison of attack difficulty. The "none" category is excluded from the attack-type chart.</Note>
      </Card>

      <Card title="Phase 5 · policy decision trace">
        <div className="flex flex-wrap items-center gap-2 mb-3"><Badge tone="good">Saved test trace</Badge><Badge>Training seed 42 · episode seed 2000</Badge><Badge>32 steps</Badge></div>
        <p className="text-sm text-mute mb-3">A recorded held-out test episode showing the selected action, reward and five action-value estimates at each step. This trace is currently one reproducible example, not a live simulation.</p>
        {trace.length ? <>
          <div className="h-64"><ResponsiveContainer width="100%" height="100%"><LineChart data={trace.map(s=>({step:s.step,reward:s.reward,...Object.fromEntries(s.qValues.map((v,i)=>[`q${i}`,v]))}))}>
            <CartesianGrid strokeDasharray="3 3" stroke="#30343b" vertical={false}/><XAxis dataKey="step" tick={{fill:"#aab2bf",fontSize:10}}/><YAxis tick={{fill:"#aab2bf",fontSize:10}}/><Tooltip contentStyle={{background:"#171b22",border:"1px solid #343a46"}}/><Legend/>
            {[0,1,2,3,4].map((i)=><Line key={i} type="monotone" dataKey={`q${i}`} name={["Q Allow","Q Rate limit","Q Block","Q Challenge","Q Throttle"][i]} stroke={palette[i]} dot={false} strokeWidth={1.7}/>)}
          </LineChart></ResponsiveContainer></div>
          <div className="overflow-x-auto max-h-72"><table><thead><tr><th>Step</th><th>Attack label</th><th>Action</th><th>Reward</th><th>Chosen action Q</th></tr></thead><tbody>
            {trace.map(s=><tr key={s.step}><td>{s.step}</td><td>{s.attackType}</td><td>{s.action}</td><td>{s.reward.toFixed(3)}</td><td>{s.qValues[s.action === "ALLOW" ? 0 : s.action === "RATE_LIMIT" ? 1 : s.action === "BLOCK" ? 2 : s.action === "CHALLENGE" ? 3 : 4].toFixed(3)}</td></tr>)}
          </tbody></table></div>
        </> : <Note>The committed trace currently contains the test episode for training seed 42 and episode seed 2000. Select that combination to inspect its 32 decisions.</Note>}
      </Card>

      <Card title="Interpretation and limitations">
        <ul className="list-disc pl-5 text-sm space-y-2">
          <li>DQN has the highest Phase 3 mean F1 (0.9071); Dueling DQN is nearly identical (0.9064) and has the lowest F1 standard deviation (0.0063) among the six algorithms.</li>
          <li>Double DQN + PER has the lowest Phase 3 mean FPR (3.88%), but a lower mean F1 (0.8950).</li>
          <li>Test results are reported for the validation-selected Dueling DQN policy; test data was not used for tuning or model selection.</li>
          <li>Mitigation outcomes depend on counterfactual action-effect assumptions in the simulator. They are not measured production traffic responses.</li>
          <li>The mixed environment overlays recorded malicious portions onto benign background windows; it is a simulated composition, not a directly observed mixed traffic stream.</li>
          <li>Episode precision/F1 can be undefined when an episode has no positive predictions; the dashboard displays that as undefined rather than silently treating it as zero.</li>
        </ul>
      </Card>
    </Page>
  );
}
