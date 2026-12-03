"use client";
import Link from "next/link";
import { useAsync } from "@/lib/hooks";
import { api, fmt } from "@/lib/api";
import { Badge, Card, ErrorBox, Note, Page, Stat } from "@/components/ui";

const stages = [
  { n: "01", time: "0:00–1:00", title: "Research problem", purpose: "Explain why fixed thresholds struggle when legitimate and malicious traffic overlap.", route: "/", label: "Open overview", talk: "Our goal is not simply to block traffic. It is to learn a context-aware defense policy that balances attack mitigation with legitimate-user experience and backend cost." },
  { n: "02", time: "1:00–3:30", title: "Live traffic and defense", purpose: "Create a mixed or distributed-attack scenario and let the policy respond.", route: "/simulator", label: "Launch simulator", talk: "The environment generates traffic windows. The agent observes only the defined state features, chooses one of five actions, and receives feedback from the environment. Ground truth is for evaluation and visualization, not an input to the policy." },
  { n: "03", time: "3:30–4:30", title: "Inspect one decision", purpose: "Show the exact state → action → reward → next-state transition.", route: "/replay", label: "Open decision replay", talk: "Here we can inspect why a decision matters: the observation, selected action, reward components, and how the next state changes. This makes the policy's behaviour auditable rather than a black box." },
  { n: "04", time: "4:30–6:00", title: "Train the agent", purpose: "Show reward, moving average, loss, exploration, and action mix as training progresses.", route: "/training", label: "Open training lab", talk: "Training is streamed live. We track return and its moving average, optimization loss, exploration, and action distribution. A rising reward alone is not enough, so we also evaluate operational outcomes later." },
  { n: "05", time: "6:00–7:15", title: "Adapt to changing traffic", purpose: "Demonstrate performance when the traffic distribution shifts.", route: "/adaptive", label: "Open adaptation", talk: "A robust defense must respond when the traffic pattern changes. We compare a frozen policy with learning strategies after a shift, and distinguish a multi-seed saved experiment from a new single-seed live run." },
  { n: "06", time: "7:15–9:00", title: "Compare algorithms", purpose: "Use validation, seen-test, and unseen-test results; discuss false positives and service impact.", route: "/comparison", label: "Open comparison", talk: "We compare learned policies against baselines using held-out scenarios and multiple seeds. We report mitigation together with false-positive rate, latency, and collapse, because maximizing blocking alone can harm legitimate users." },
  { n: "07", time: "9:00–10:00", title: "Collaborative defense", purpose: "Show how multiple gateways coordinate over a shared backend.", route: "/multi-agent", label: "Open multi-agent lab", talk: "The multi-agent extension models cooperative gateways sharing one backend. QMIX learns coordinated joint behaviour, while IQL provides an independent-learning comparison." },
  { n: "08", time: "10:00–11:00", title: "Evidence and conclusion", purpose: "Finish with reproducibility, limitations, and the research contribution.", route: "/reports", label: "Open reports", talk: "We use controlled seeds, held-out scenarios, and statistical summaries. These are simulator-based results, not production deployment claims. The contribution is an inspectable experimental framework for adaptive RL-based bot-traffic mitigation." },
];

export default function GuidedDemo() {
  const ov = useAsync(() => api("/api/results/overview"));
  const cfg = useAsync(() => api("/api/config"));
  const [unused] = [0];
  return (
    <Page title="Guided research demonstration" subtitle="A presentation-first route through the system. Follow the sequence in order; each stage opens the working module rather than a mock screen.">
      <ErrorBox error={ov.error ?? cfg.error} />
      <section className="relative overflow-hidden rounded-2xl border border-line bg-gradient-to-br from-surface via-surface to-s1/10 p-6 md:p-8">
        <div className="text-[10px] tracking-[.22em] uppercase text-s1 font-semibold">Adaptive Bot-Traffic RL · Live system</div>
        <h2 className="text-3xl md:text-4xl font-semibold tracking-tight mt-3 max-w-3xl">Learning to defend dynamic traffic — without sacrificing legitimate users.</h2>
        <p className="text-sm md:text-base text-mute mt-3 max-w-2xl">An end-to-end demonstration of traffic generation, state-aware decisions, reward feedback, online adaptation, and multi-scenario evaluation.</p>
        <div className="flex flex-wrap gap-2 mt-6"><Badge tone="good">Backend connected</Badge><Badge>{cfg.data?.agents?.length ?? 11} available policies</Badge><Badge>{cfg.data?.actions?.length ?? 5} defense actions</Badge><Badge>{cfg.data?.scenarios?.length ?? 10} traffic scenarios</Badge></div>
        <div className="flex flex-wrap gap-3 mt-6"><Link href="/simulator" className="rounded-lg bg-s1 text-white px-4 py-2 text-sm font-semibold">Start live demonstration →</Link><Link href="/comparison" className="rounded-lg border border-line px-4 py-2 text-sm font-medium hover:bg-raised">View research evidence</Link></div>
      </section>
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <Card><Stat label="Saved Phase-4 runs" value={ov.data?.phase4_runs ?? "…"} sub="multi-seed experiments"/></Card>
        <Card><Stat label="Best seen-test return" value={ov.data?.best_on_test_seen ? fmt(ov.data.best_on_test_seen.reward, 2) : "n/a"} sub={ov.data?.best_on_test_seen?.agent ?? "saved evaluation"}/></Card>
        <Card><Stat label="Defense actions" value={cfg.data?.actions?.length ?? "…"} sub="allow · rate-limit · block · challenge · throttle"/></Card>
        <Card><Stat label="Unseen test family" value={cfg.data?.test_only_scenarios?.[0] ?? "…"} sub="held-out evaluation"/></Card>
      </div>
      <div className="flex items-end justify-between gap-3"><div><div className="text-xs tracking-[.16em] text-mute uppercase">11-minute run of show</div><h2 className="text-xl font-semibold mt-1">The evaluator's journey</h2></div><span className="text-xs text-mute">8 stages · live modules</span></div>
      <div className="grid lg:grid-cols-2 gap-3">
        {stages.map((s) => <Card key={s.n} className="!p-4">
          <div className="flex items-start justify-between gap-3"><div className="flex gap-3"><div className="text-xl font-semibold text-s1 tabular-nums">{s.n}</div><div><div className="text-[10px] uppercase tracking-wider text-mute">{s.time}</div><h3 className="font-semibold mt-1">{s.title}</h3></div></div><Link href={s.route} className="text-xs text-s1 hover:underline whitespace-nowrap">{s.label} ↗</Link></div>
          <p className="text-sm text-mute mt-3">{s.purpose}</p>
          <details className="mt-3 border-t border-line pt-3"><summary className="text-xs cursor-pointer text-ink">Presenter notes</summary><p className="text-xs leading-relaxed text-mute mt-2">{s.talk}</p></details>
        </Card>)}
      </div>
      <Card title="Before the evaluator arrives">
        <div className="grid md:grid-cols-2 gap-3 text-sm">
          <div><div className="font-medium mb-2">Live demo checklist</div><ul className="list-disc pl-5 space-y-1 text-mute"><li>Keep both Codespaces ports 3000 and 8000 forwarded and accessible.</li><li>Open the simulator once and verify the WebSocket stream.</li><li>Preload saved comparison and adaptation results.</li><li>Use a short live training run; do not wait for a long training job.</li><li>Keep one known-good scenario and seed ready as a fallback.</li></ul></div>
          <div><div className="font-medium mb-2">Research integrity</div><ul className="list-disc pl-5 space-y-1 text-mute"><li>Label synthetic simulator results clearly.</li><li>Do not present the one-step oracle as a learned agent.</li><li>Explain that ground truth is hidden from the policy.</li><li>Discuss false positives and QoS alongside mitigation.</li><li>State limitations and avoid production-performance claims.</li></ul></div>
        </div>
        <Note>Suggested order is designed for an 11-minute review. If time is short, shorten the training stage and preserve the live decision trace, adaptation, and held-out comparison.</Note>
      </Card>
    </Page>
  );
}
