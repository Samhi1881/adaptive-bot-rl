"use client";
import { api } from "@/lib/api";
import { useAsync } from "@/lib/hooks";
import { Field } from "./ui";

export const BASELINES = ["rule_based", "random", "always_allow", "always_block", "oracle"];
/** subject string "baseline:x" | "model:id" -> request fields */
export const subjectBody = (s: string) => (s.startsWith("model:") ? { model_id: s.slice(6) } : { baseline: s.slice(9) });

export default function AgentPicker({ value, onChange }: { value: string; onChange: (v: string) => void }) {
  const models = useAsync(() => api("/api/models"));
  return (
    <Field label="Agent">
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        <optgroup label="Baselines">{BASELINES.map((b) => <option key={b} value={`baseline:${b}`}>{b}</option>)}</optgroup>
        <optgroup label="Your trained models">{models.data?.models.map((m: any) => <option key={m.id} value={`model:${m.id}`}>{m.id} ({m.agent})</option>)}</optgroup>
      </select>
    </Field>
  );
}
