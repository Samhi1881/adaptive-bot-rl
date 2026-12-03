"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useAsync } from "@/lib/hooks";
import { api } from "@/lib/api";

export const PAGES = [
  ["/", "Overview"], ["/planner", "Experiment Planner"], ["/training", "RL Training Lab"], ["/simulator", "Traffic Simulator"], ["/hpo", "Hyperparameter Optimization"],
  ["/comparison", "Algorithm Comparison"], ["/replay", "Episode Replay"], ["/adaptive", "Adaptive Learning"],
  ["/multi-agent", "Multi-Agent RL Lab"], ["/llm", "LLM Threat Analysis"], ["/reports", "Evaluation & Reports"], ["/research", "Research Results"],
] as const;

export default function Nav() {
  const path = usePathname();
  const { data, error } = useAsync(() => api("/api/health"), []);
  return (
    <aside className="w-64 shrink-0 border-r border-line bg-surface min-h-screen p-4 hidden md:block sticky top-0 h-screen">
      <div className="px-2 py-4 mb-2"><div className="text-[11px] uppercase tracking-[0.18em] text-s1 font-semibold">Research workspace</div><div className="text-base font-semibold mt-1">Adaptive RL Lab</div><div className="text-xs text-mute mt-1">Bot traffic · Security · QoS</div></div>
      <nav className="space-y-0.5">
        {PAGES.map(([href, label]) => (
          <Link key={href} href={href} className={`block px-3 py-2 rounded-lg text-sm transition-colors ${path === href ? "bg-s1/15 text-ink border border-s1/30" : "text-mute hover:text-ink hover:bg-raised"}` }>{label}</Link>
        ))}
      </nav>
      <div className="px-2 pt-6 text-xs text-mute">
        {error ? <span className="text-bad">backend offline</span> : data ? <>backend ok · dataset {data.dataset_ready ? "ready" : "not loaded"}</> : "connecting…"}
      </div>
    </aside>
  );
}
