"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useAsync } from "@/lib/hooks";
import { api } from "@/lib/api";

export const PAGES = [
  ["/", "Overview"], ["/simulator", "Traffic Simulator"], ["/training", "RL Training Lab"], ["/hpo", "Hyperparameter Optimization"],
  ["/comparison", "Algorithm Comparison"], ["/replay", "Episode Replay"], ["/adaptive", "Adaptive Learning"],
  ["/multi-agent", "Multi-Agent RL Lab"], ["/llm", "LLM Threat Analysis"], ["/reports", "Evaluation & Reports"],
] as const;

export default function Nav() {
  const path = usePathname();
  const { data, error } = useAsync(() => api("/api/health"), []);
  return (
    <aside className="w-60 shrink-0 border-r border-line bg-surface min-h-screen p-3 hidden md:block">
      <div className="px-2 py-3 text-sm font-semibold">Adaptive Bot-Traffic RL</div>
      <nav className="space-y-0.5">
        {PAGES.map(([href, label]) => (
          <Link key={href} href={href} className={`block px-2 py-1.5 rounded-md text-sm ${path === href ? "bg-raised text-ink" : "text-mute hover:text-ink hover:bg-raised"}`}>{label}</Link>
        ))}
      </nav>
      <div className="px-2 pt-6 text-xs text-mute">
        {error ? <span className="text-bad">backend offline</span> : data ? <>backend ok · dataset {data.dataset_ready ? "ready" : "not loaded"}</> : "connecting…"}
      </div>
    </aside>
  );
}
