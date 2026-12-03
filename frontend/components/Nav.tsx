"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useAsync } from "@/lib/hooks";
import { api } from "@/lib/api";

const groups = [
  { title: "DEMONSTRATION", pages: [["/demo", "Guided Demo"], ["/", "Research Overview"]] },
  { title: "LIVE ENVIRONMENT", pages: [["/simulator", "Traffic Simulator"], ["/replay", "Decision Replay"]] },
  { title: "LEARNING & ADAPTATION", pages: [["/training", "RL Training Lab"], ["/adaptive", "Adaptive Learning"], ["/hpo", "Hyperparameter Optimization"], ["/multi-agent", "Multi-Agent RL"]] },
  { title: "EVALUATION", pages: [["/comparison", "Algorithm Comparison"], ["/reports", "Evaluation & Reports"], ["/llm", "LLM Threat Analysis"]] },
] as const;

export default function Nav() {
  const path = usePathname();
  const { data, error } = useAsync(() => api("/api/health"), []);
  return (
    <aside className="w-64 shrink-0 border-r border-line bg-surface min-h-screen p-4 hidden md:flex md:flex-col">
      <Link href="/demo" className="flex items-center gap-3 px-2 py-3 mb-5">
        <div className="h-9 w-9 rounded-xl bg-s1/20 border border-s1/40 flex items-center justify-center text-s1 font-bold">RL</div>
        <div><div className="text-sm font-semibold tracking-tight text-ink">Adaptive Bot-Traffic</div><div className="text-[10px] tracking-[.18em] text-mute uppercase">Research Console</div></div>
      </Link>
      <div className="space-y-5">
        {groups.map((g) => <div key={g.title}>
          <div className="px-2 mb-2 text-[10px] font-semibold tracking-[.16em] text-mute">{g.title}</div>
          <nav className="space-y-1">{g.pages.map(([href, label]) => <Link key={href} href={href} className={`flex items-center gap-2 px-3 py-2 rounded-lg text-[13px] transition-colors ${path === href ? "bg-s1/15 text-ink border border-s1/30" : "text-mute border border-transparent hover:text-ink hover:bg-raised"}`}><span className={`h-1.5 w-1.5 rounded-full ${path === href ? "bg-s1" : "bg-line"}`}/>{label}</Link>)}</nav>
        </div>)}
      </div>
      <div className="mt-auto pt-6 px-2">
        <div className="rounded-xl border border-line bg-raised/60 p-3">
          <div className="flex items-center gap-2 text-xs font-medium">{error ? <span className="h-2 w-2 rounded-full bg-bad"/> : <span className="h-2 w-2 rounded-full bg-good"/>}{error ? "Backend offline" : data ? "Backend connected" : "Connecting…"}</div>
          <div className="text-[11px] text-mute mt-1">{data ? `Dataset ${data.dataset_ready ? "ready" : "not loaded"}` : "Checking service health"}</div>
        </div>
        <div className="text-[10px] text-mute mt-3 px-1">Adaptive defense · RL research prototype</div>
      </div>
    </aside>
  );
}
