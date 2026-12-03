"use client";
import React from "react";
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { SERIES } from "@/lib/api";

export function Card({ title, children, right, className = "" }: { title?: string; children: React.ReactNode; right?: React.ReactNode; className?: string }) {
  return (
    <section className={`bg-surface border border-line rounded-lg p-4 ${className}`}>
      {(title || right) && <div className="flex items-center justify-between mb-3"><h2 className="text-sm font-medium">{title}</h2>{right}</div>}
      {children}
    </section>
  );
}
export function Stat({ label, value, sub }: { label: string; value: React.ReactNode; sub?: string }) {
  return <div><div className="text-xs text-mute">{label}</div><div className="text-2xl font-semibold tabular-nums">{value}</div>{sub && <div className="text-xs text-mute">{sub}</div>}</div>;
}
export function Btn({ children, onClick, disabled, kind = "primary", type = "button" }: { children: React.ReactNode; onClick?: () => void; disabled?: boolean; kind?: "primary" | "ghost" | "danger"; type?: "button" | "submit" }) {
  const k = { primary: "bg-s1 text-white hover:brightness-110", ghost: "border border-line text-ink hover:bg-raised", danger: "bg-bad text-white hover:brightness-110" }[kind];
  return <button type={type} onClick={onClick} disabled={disabled} className={`px-3 py-1.5 rounded-md text-sm font-medium disabled:opacity-40 disabled:cursor-not-allowed ${k}`}>{children}</button>;
}
export function Field({ label, children }: { label: string; children: React.ReactNode }) { return <div><label>{label}</label>{children}</div>; }
export function NumberField({ label, value, onChange, min, max, step }: { label: string; value: number; onChange: (v: number) => void; min?: number; max?: number; step?: number }) {
  return <Field label={label}><input type="number" value={value} min={min} max={max} step={step ?? 1} onChange={(e) => onChange(Number(e.target.value))} /></Field>;
}
type SelectOption = string | { value: string; label: string };
export function Select({ label, value, onChange, options }: { label: string; value: string; onChange: (v: string) => void; options: SelectOption[] }) {
  return <Field label={label}><select value={value} onChange={(e) => onChange(e.target.value)}>{options.map((option) => {
    const optionValue = typeof option === "string" ? option : option.value;
    const optionLabel = typeof option === "string" ? option : option.label;
    return <option key={optionValue} value={optionValue}>{optionLabel}</option>;
  })}</select></Field>;
}
export function ErrorBox({ error }: { error: string | null }) {
  return error ? <div role="alert" className="border border-bad/60 bg-bad/10 text-sm rounded-md px-3 py-2 my-2">{error}</div> : null;
}
export function Note({ children }: { children: React.ReactNode }) { return <p className="text-xs text-mute leading-relaxed">{children}</p>; }
export function Page({ title, subtitle, children }: { title: string; subtitle?: string; children: React.ReactNode }) {
  return <div className="space-y-4"><header><h1 className="text-xl font-semibold">{title}</h1>{subtitle && <p className="text-sm text-mute mt-1 max-w-3xl">{subtitle}</p>}</header>{children}</div>;
}
export function Badge({ children, tone = "mute" }: { children: React.ReactNode; tone?: "good" | "bad" | "warn" | "mute" }) {
  const c = { good: "text-good border-good/50", bad: "text-bad border-bad/50", warn: "text-warn border-warn/50", mute: "text-mute border-line" }[tone];
  return <span className={`text-xs border rounded px-1.5 py-0.5 ${c}`}>{children}</span>;
}
export const statusTone = (s: string) => (s === "completed" ? "good" : s === "failed" ? "bad" : s === "running" ? "warn" : "mute") as any;

export function Lines({ data, x, lines, height = 240, yLabel, domain }: { data: any[]; x: string; lines: { key: string; name?: string; color?: string; dash?: string }[]; height?: number; yLabel?: string; domain?: [number | "auto", number | "auto"] }) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={data} margin={{ top: 8, right: 12, bottom: 4, left: 0 }}>
        <CartesianGrid stroke="#2e2e2e" vertical={false} />
        <XAxis dataKey={x} stroke="#9c9c9c" tick={{ fontSize: 11 }} />
        <YAxis stroke="#9c9c9c" tick={{ fontSize: 11 }} width={44} domain={domain ?? ["auto", "auto"]} label={yLabel ? { value: yLabel, angle: -90, position: "insideLeft", fill: "#9c9c9c", fontSize: 11 } : undefined} />
        <Tooltip contentStyle={{ background: "#222", border: "1px solid #2e2e2e", fontSize: 12 }} />
        {lines.length > 1 && <Legend wrapperStyle={{ fontSize: 12 }} />}
        {lines.map((l, i) => <Line key={l.key} type="monotone" dataKey={l.key} name={l.name ?? l.key} stroke={l.color ?? SERIES[i % SERIES.length]} strokeWidth={2} dot={false} strokeDasharray={l.dash} isAnimationActive={false} connectNulls />)}
      </LineChart>
    </ResponsiveContainer>
  );
}
