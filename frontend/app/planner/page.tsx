"use client";
import Link from "next/link";
import { useAsync, useConfig } from "@/lib/hooks";
import { api } from "@/lib/api";
import { Badge, Card, ErrorBox, Note, Page } from "@/components/ui";

const phase2 = [
  { id: "q_learning", name: "Q-Learning", family: "Tabular RL", detail: "Off-policy tabular value-learning baseline." },
  { id: "sarsa", name: "SARSA", family: "Tabular RL", detail: "On-policy baseline that learns from the action actually taken." },
  { id: "dqn", name: "DQN", family: "Deep RL", detail: "Neural Q-function with replay and a target network." },
  { id: "double_dqn", name: "Double DQN", family: "Deep RL", detail: "Separates action selection from value estimation." },
  { id: "double_dqn_per", name: "Double DQN + PER", family: "Deep RL", detail: "Prioritizes informative transitions during replay." },
  { id: "dueling_dqn", name: "Dueling DQN", family: "Deep RL", detail: "Separates state value and action advantage streams." },
];
const phase4Notes: Record<string, string> = {
  dqn: "Reference baseline for the advanced comparison.",
  double_dqn: "Tests reduced Q-value overestimation.",
  double_dqn_per: "Tests prioritized replay against the baseline.",
  dueling_double_dqn_per: "Combines Double DQN, dueling streams and prioritized replay.",
  ddqn_per_softmax: "Exploration-strategy ablation using softmax action selection.",
  ddqn_per_reward_security_only: "Reward ablation focused on security outcomes.",
  ddqn_per_reward_security_qos_cost: "Multi-objective reward ablation across security, QoS and cost.",
};
const phase6 = [
  { id: "iql", name: "Independent Q-Learning (IQL)", detail: "Each gateway learns its own policy independently." },
  { id: "qmix", name: "QMIX", detail: "Cooperative value mixing for decentralized gateway policies." },
];
function State({ ready }: { ready: boolean }) {
  return <Badge tone={ready ? "good" : "warn"}>{ready ? "Implemented" : "Not detected"}</Badge>;
}
export default function Planner() {
  const { cfg, error: cfgError } = useConfig();
  const marl = useAsync(() => api("/api/multi-agent/status"));
  const phase4 = cfg?.training_configs ?? [];
  const implemented = new Set(cfg?.learning_agents ?? []);
  const multiIds = new Set(marl.data?.algorithms ?? []);
  return (
    <Page title="RL Experiment Planner" subtitle="A phased research plan for tabular, deep and cooperative multi-agent reinforcement learning. Choose an experiment family, train it in the appropriate lab, then compare results on consistent evaluation workloads.">
      <ErrorBox error={cfgError ?? marl.error} />
      <div className="grid grid-cols-2 xl:grid-cols-4 gap-3">
        <Card><div className="text-xs text-mute">Phase 2 · Single-agent</div><div className="text-3xl font-semibold mt-1">6</div><div className="text-xs text-mute mt-1">Tabular + deep RL agents</div></Card>
        <Card><div className="text-xs text-mute">Phase 4 · Advanced</div><div className="text-3xl font-semibold mt-1">7</div><div className="text-xs text-mute mt-1">Architecture, exploration and reward</div></Card>
        <Card><div className="text-xs text-mute">Phase 6 · Multi-agent</div><div className="text-3xl font-semibold mt-1">2</div><div className="text-xs text-mute mt-1">Independent + cooperative RL</div></Card>
        <Card><div className="text-xs text-mute">Unique configurations</div><div className="text-3xl font-semibold mt-1">12</div><div className="text-xs text-mute mt-1">Shared baselines counted once</div></Card>
      </div>
      <Card title="Recommended execution order">
        <div className="grid md:grid-cols-5 gap-3">
          {[["01","Tabular baselines","Q-Learning · SARSA"],["02","Deep RL baselines","DQN · Double DQN · PER · Dueling"],["03","Advanced ablations","Architecture · exploration · reward"],["04","Multi-agent learning","IQL · QMIX"],["05","Final evaluation","Held-out tests · seeds · leaderboard"]].map(([n,t,d]) => <div key={n} className="rounded-lg border border-line bg-raised p-3"><div className="text-xs text-s1 font-semibold">{n}</div><div className="font-medium text-sm mt-2">{t}</div><div className="text-xs text-mute mt-1">{d}</div></div>)}
        </div>
      </Card>
      <Card title="Phase 2 · Single-Agent RL" right={<Badge tone="info">6 agents</Badge>}>
        <p className="text-sm text-mute mb-3">Establish tabular and deep-learning baselines before introducing advanced variants.</p>
        <div className="grid md:grid-cols-2 xl:grid-cols-3 gap-3">
          {phase2.map((a,i) => <div key={a.id} className="rounded-lg border border-line bg-raised p-3 flex flex-col gap-2"><div className="flex items-start justify-between gap-2"><div><div className="text-xs text-mute">P2 · {String(i+1).padStart(2,"0")}</div><div className="font-semibold mt-1">{a.name}</div></div><State ready={implemented.has(a.id)}/></div><div className="text-xs text-s1">{a.family}</div><p className="text-sm text-mute flex-1">{a.detail}</p><Link href="/training?phase=phase2" className="text-sm text-s1 hover:underline">Open training lab →</Link></div>)}
        </div>
      </Card>
      <Card title="Phase 4 · Advanced experiments" right={<Badge tone="discovery">7 configurations</Badge>}>
        <p className="text-sm text-mute mb-3">Reuse Phase 2 baselines. Additional entries isolate architecture, exploration and reward-design effects.</p>
        <div className="grid md:grid-cols-2 xl:grid-cols-3 gap-3">
          {phase4.map((a:any,i:number) => <div key={a.value} className="rounded-lg border border-line bg-raised p-3 flex flex-col gap-2"><div className="flex items-start justify-between gap-2"><div><div className="text-xs text-mute">P4 · {String(i+1).padStart(2,"0")}</div><div className="font-semibold mt-1">{a.label}</div></div><State ready={true}/></div><p className="text-sm text-mute flex-1">{phase4Notes[a.value] ?? "Registered Phase 4 experiment configuration."}</p><div className="text-xs text-mute">Agent: {a.agent} · Reward: {a.reward}</div><Link href="/training?phase=phase4" className="text-sm text-s1 hover:underline">Open training lab →</Link></div>)}
        </div>
        {!phase4.length && <Note>Waiting for the backend experiment registry.</Note>}
      </Card>
      <Card title="Phase 6 · Multi-Agent RL" right={<Badge tone="success">2 agents</Badge>}>
        <p className="text-sm text-mute mb-3">Train gateway agents in the shared-backend PettingZoo environment using the dedicated multi-agent API.</p>
        <div className="grid md:grid-cols-2 gap-3">
          {phase6.map(a => <div key={a.id} className="rounded-lg border border-line bg-raised p-3 flex flex-col gap-2"><div className="flex items-start justify-between gap-2"><div className="font-semibold">{a.name}</div><State ready={multiIds.has(a.id)}/></div><p className="text-sm text-mute flex-1">{a.detail}</p><Link href="/multi-agent" className="text-sm text-s1 hover:underline">Open multi-agent lab →</Link></div>)}
        </div>
        <Note>QMIX and IQL require the multi-agent environment. Compare them with the same gateway count, scenario, seeds and shared-backend conditions.</Note>
      </Card>
      <Card title="Fair-comparison protocol">
        <div className="grid md:grid-cols-3 gap-4 text-sm">
          <div><div className="font-medium">Common workload</div><p className="text-mute mt-1">Use the IoT-SFC v8 dataset and consistent train, validation and test partitions where supported.</p></div>
          <div><div className="font-medium">Repeated seeds</div><p className="text-mute mt-1">Run independent seeds and report mean ± standard deviation, not only the best run.</p></div>
          <div><div className="font-medium">Shared metrics</div><p className="text-mute mt-1">Compare reward, detection, false positives, SLA violations, latency, resource use, cost and energy.</p></div>
        </div>
      </Card>
    </Page>
  );
}
