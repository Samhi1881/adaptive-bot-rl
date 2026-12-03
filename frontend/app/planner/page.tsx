"use client";
import Link from "next/link";
import { useConfig } from "@/lib/hooks";
import { Badge, Card, ErrorBox, Note, Page } from "@/components/ui";

const phases = [
  { n:"01", title:"Environment & Dataset Pipeline", status:"partial", summary:"MDP formulation, traffic generation, Gymnasium environment, mitigation actions, reward presets and IoT-SFC v8 preprocessing pipeline.", deliverables:["Seeded synthetic traffic and train/validation/test scenarios","14 attack traits, 5 mitigation actions and reward components","Dataset download, schema inspection, chunked preprocessing and dataset-backed environment"], evidence:"Synthetic environment is tested. IoT-SFC pipeline is fixture-tested; the real 12.6 GB CSV has not yet been processed." },
  { n:"02", title:"Single-Agent RL Algorithms", status:"done", summary:"Implement and validate tabular and deep value-based agents against reference policies.", deliverables:["Q-Learning and SARSA","DQN, Double DQN, Double DQN + PER and Dueling DQN","Exploration strategies, checkpoints, trainer and common evaluation metrics"], evidence:"Learning validation completed on the synthetic simulator. Results use 3 seeds; differences between deep variants are not established at this sample size." },
  { n:"03", title:"Adaptive Learning Under Distribution Shift", status:"done", summary:"Test whether policies recover when traffic changes from a volumetric regime to a stealth regime.", deliverables:["Static, continued-training, recent-replay, PER and adaptive-exploration strategies","Five-seed controlled experiment from a shared pre-shift snapshot","Recovery score, AUC, adaptation time and stability analysis"], evidence:"Completed on the simulator with 5 seeds. Severity sweeps, other shift types and real-data adaptation remain open." },
  { n:"04", title:"Multi-Seed Comparison, Ablations & Tuning", status:"done", summary:"Compare architecture, exploration and reward variants with paired statistical analysis.", deliverables:["DQN, Double DQN, Double DQN + PER and Dueling + Double + PER","Epsilon-greedy vs softmax and three reward presets","Validation, seen-test and unseen-test splits; paired tests, confidence intervals and Holm correction","Optuna tuning on validation only, followed by fresh-seed re-evaluation"], evidence:"50 Phase 4 agents plus Optuna study completed on the simulator. No test data used for tuning. Real IoT-SFC experiments remain open." },
  { n:"05", title:"Application & Interactive Dashboard", status:"done", summary:"Expose the environment, training, simulation and experiment results through FastAPI and Next.js.", deliverables:["Overview, simulator, training, HPO, comparison, replay, adaptation and reports","Live training and simulation WebSockets, stop/resume controls and model checkpoints","Dataset status/preprocessing, results export and API validation"], evidence:"Backend tests and browser smoke tests are documented as passing. Frontend unit tests, authentication and mobile verification are not complete." },
  { n:"06", title:"Multi-Agent RL & LLM Threat Analysis", status:"partial", summary:"Extend mitigation to multiple gateways and add advisory-only threat explanations.", deliverables:["PettingZoo shared-backend gateway environment","Independent Q-Learning (IQL) and QMIX with five-seed comparison","Evidence → retrieval → draft → guardrails LLM pipeline; advisory-only output"], evidence:"Simulator experiments completed. QMIX did not outperform IQL. Real LLM-provider quality and further multi-agent tuning are unverified." },
  { n:"07", title:"Final Validation, Reproducibility & Reporting", status:"partial", summary:"Run the full test suite, preserve reproducible protocols, report limitations and validate on the primary real dataset.", deliverables:["Full test suite and clean-copy verification","Reproducibility commands, output locations, figures and limitations","Real IoT-SFC v8 preprocessing and repeat core experiments on real sessions"], evidence:"214 tests passed and reproducibility documentation exists. Real-dataset download, preprocessing and real-data experiments are still outstanding." }
];
const statusLabel: Record<string,string> = { done:"Implemented & tested", partial:"Partially validated", open:"Not started" };
function Status({ value }: { value:string }) {
  return <Badge tone={value === "done" ? "good" : "warn"}>{statusLabel[value]}</Badge>;
}
export default function Planner() {
  const { cfg, error } = useConfig();
  const agents = cfg?.learning_agents ?? [];
  return <Page title="All Project Phases" subtitle="Complete, sequential project roadmap — Phase 1 through Phase 7. Each phase shows its rubric-aligned deliverables, evidence and remaining validation work.">
    <ErrorBox error={error}/>
    <div className="grid grid-cols-2 xl:grid-cols-4 gap-3">
      <Card><div className="text-xs text-mute">Project phases</div><div className="text-3xl font-semibold mt-1">7</div><div className="text-xs text-mute mt-1">Sequential roadmap</div></Card>
      <Card><div className="text-xs text-mute">Implemented & tested</div><div className="text-3xl font-semibold mt-1">4</div><div className="text-xs text-mute mt-1">Core simulator evidence</div></Card>
      <Card><div className="text-xs text-mute">Partially validated</div><div className="text-3xl font-semibold mt-1">3</div><div className="text-xs text-mute mt-1">Real-data / provider gaps</div></Card>
      <Card><div className="text-xs text-mute">Registered RL agents</div><div className="text-3xl font-semibold mt-1">{agents.length}</div><div className="text-xs text-mute mt-1">Backend configuration</div></Card>
    </div>
    <Card title="Project execution sequence">
      <div className="grid md:grid-cols-7 gap-2">
        {phases.map(p=><a key={p.n} href={"#phase-"+p.n} className="rounded-lg border border-line bg-raised p-3 hover:border-s1"><div className="text-xs text-s1 font-semibold">PHASE {p.n}</div><div className="text-xs font-medium mt-1">{p.title}</div></a>)}
      </div>
    </Card>
    {phases.map(p=><div id={"phase-"+p.n} key={p.n}>
      <Card title={"Phase "+Number(p.n)+" · "+p.title} right={<Status value={p.status}/>}>
        <p className="text-sm text-mute mb-3">{p.summary}</p>
        <div className="grid lg:grid-cols-2 gap-4">
          <div><div className="text-xs uppercase tracking-wide text-s1 font-semibold mb-2">Rubric deliverables</div><ul className="space-y-2">{p.deliverables.map(d=><li key={d} className="text-sm flex gap-2"><span className="text-s1">•</span><span>{d}</span></li>)}</ul></div>
          <div className="rounded-lg bg-raised border border-line p-3"><div className="text-xs uppercase tracking-wide text-s1 font-semibold mb-2">Evidence & remaining work</div><p className="text-sm text-mute">{p.evidence}</p></div>
        </div>
        {p.n==="02" && <div className="flex flex-wrap gap-2 mt-3"><Link className="text-sm text-s1 hover:underline" href="/training">Open RL Training Lab →</Link></div>}
        {p.n==="03" && <div className="flex flex-wrap gap-2 mt-3"><Link className="text-sm text-s1 hover:underline" href="/adaptive">Open Adaptive Learning →</Link></div>}
        {p.n==="04" && <div className="flex flex-wrap gap-3 mt-3"><Link className="text-sm text-s1 hover:underline" href="/comparison">Algorithm Comparison →</Link><Link className="text-sm text-s1 hover:underline" href="/hpo">Hyperparameter Optimization →</Link></div>}
        {p.n==="05" && <div className="flex flex-wrap gap-3 mt-3"><Link className="text-sm text-s1 hover:underline" href="/">Open Overview →</Link><Link className="text-sm text-s1 hover:underline" href="/simulator">Open Traffic Simulator →</Link><Link className="text-sm text-s1 hover:underline" href="/reports">Evaluation & Reports →</Link></div>}
        {p.n==="06" && <div className="flex flex-wrap gap-3 mt-3"><Link className="text-sm text-s1 hover:underline" href="/multi-agent">Multi-Agent RL Lab →</Link><Link className="text-sm text-s1 hover:underline" href="/llm">LLM Threat Analysis →</Link></div>}
      </Card>
    </div>)}
    <Card title="Cross-phase evaluation requirements">
      <div className="grid md:grid-cols-3 gap-4 text-sm">
        <div><div className="font-medium">Learning & reliability</div><p className="text-mute mt-1">Episode reward, loss, convergence, exploration, action distribution, seed-wise mean and standard deviation.</p></div>
        <div><div className="font-medium">Security & service quality</div><p className="text-mute mt-1">Precision, recall, F1, mitigation, false-positive rate, legitimate acceptance, SLA violations and latency.</p></div>
        <div><div className="font-medium">Operational efficiency</div><p className="text-mute mt-1">CPU, inference time, resource use, energy, cost, stability and multi-agent per-gateway outcomes.</p></div>
      </div>
      <Note>Keep validation separate from test. Select checkpoints on validation only, evaluate on held-out seen and unseen attacks, report seed-wise uncertainty, and clearly label simulator assumptions versus real traffic measurements.</Note>
    </Card>
    <Card title="Critical project-wide gap">
      <div className="text-sm text-mute">The primary IoT-SFC v8 dataset pipeline is implemented and fixture-tested, but the real 12.6 GB dataset has not yet been downloaded, preprocessed or used for experiments. The dashboard must display this as pending validation rather than presenting simulator results as real-data results.</div>
    </Card>
  </Page>;
}
