"use client";
import { Field, NumberField, Select } from "./ui";

export type EnvSpec = { source: "dataset"; scenarios: string[]; reward: string; length: number; attack_volume_scale: number; dataset_mode: "natural" | "mixed" };
export const defaultEnv: EnvSpec = { source: "dataset", scenarios: ["mixed"], reward: "security_fp", length: 120, attack_volume_scale: 1, dataset_mode: "mixed" };

export default function EnvForm({ cfg, env, setEnv }: { cfg: any; env: EnvSpec; setEnv: (e: EnvSpec) => void; multi?: boolean; includeTestOnly?: boolean }) {
  const set = (p: Partial<EnvSpec>) => setEnv({ ...env, ...p });
  return (
    <div className="grid grid-cols-2 gap-3">
      <Select label="Data source" value="dataset" onChange={() => set({ source: "dataset" })} options={[{ label: "IoT-SFC v8 Dataset", value: "dataset" }]} />
      <Select label="Dataset mode" value={env.dataset_mode} onChange={(v) => set({ dataset_mode: v as any })} options={["mixed", "natural"]} />
      <Select label="Reward preset" value={env.reward} onChange={(v) => set({ reward: v })} options={Object.keys(cfg.reward_presets)} />
      <NumberField label="Episode length (windows)" value={env.length} min={20} max={1000} onChange={(v) => set({ length: v })} />
    </div>
  );
}
