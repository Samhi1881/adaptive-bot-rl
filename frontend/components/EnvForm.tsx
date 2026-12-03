"use client";
import { Field, NumberField, Select } from "./ui";

export type EnvSpec = { source: "synthetic" | "dataset"; scenarios: string[]; reward: string; length: number; attack_volume_scale: number; dataset_mode: "natural" | "mixed" };
export const defaultEnv: EnvSpec = { source: "synthetic", scenarios: ["mixed"], reward: "security_fp", length: 120, attack_volume_scale: 1, dataset_mode: "mixed" };

export default function EnvForm({ cfg, env, setEnv, multi = false, includeTestOnly = false }: { cfg: any; env: EnvSpec; setEnv: (e: EnvSpec) => void; multi?: boolean; includeTestOnly?: boolean }) {
  const set = (p: Partial<EnvSpec>) => setEnv({ ...env, ...p });
  const scen: string[] = [...cfg.scenarios, ...(includeTestOnly ? cfg.test_only_scenarios : [])];
  return (
    <div className="grid grid-cols-2 gap-3">
      <Select label="Data source" value={env.source} onChange={(v) => set({ source: v as any })} options={["synthetic", "dataset"]} />
      {env.source === "dataset" ? <Select label="Dataset mode" value={env.dataset_mode} onChange={(v) => set({ dataset_mode: v as any })} options={["mixed", "natural"]} /> :
        multi ? (
          <Field label="Traffic patterns (multi-select)">
            <select multiple size={4} value={env.scenarios} onChange={(e) => set({ scenarios: Array.from(e.target.selectedOptions).map((o) => o.value) })}>
              {scen.map((s) => <option key={s}>{s}</option>)}
            </select>
          </Field>
        ) : <Select label="Traffic pattern" value={env.scenarios[0]} onChange={(v) => set({ scenarios: [v] })} options={scen} />}
      <Select label="Reward preset" value={env.reward} onChange={(v) => set({ reward: v })} options={Object.keys(cfg.reward_presets)} />
      <NumberField label="Episode length (windows)" value={env.length} min={20} max={1000} onChange={(v) => set({ length: v })} />
      {env.source === "synthetic" && <NumberField label="Attack intensity (volume scale)" value={env.attack_volume_scale} min={0.1} max={5} step={0.1} onChange={(v) => set({ attack_volume_scale: v })} />}
    </div>
  );
}
