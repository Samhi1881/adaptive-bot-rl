"use client";
import { useState } from "react";
import { api, fmt } from "@/lib/api";
import { useAsync, useConfig } from "@/lib/hooks";
import EnvForm, { defaultEnv } from "@/components/EnvForm";
import AgentPicker, { subjectBody } from "@/components/AgentPicker";
import { Badge, Btn, Card, ErrorBox, Lines, Note, NumberField, Page } from "@/components/ui";

export default function LLM() {
  const { cfg, error: cfgErr } = useConfig();
  const st = useAsync(() => api("/api/llm/status"));
  const [env, setEnv] = useState({ ...defaultEnv, scenarios: ["high_volume_attack"] });
  const [subject, setSubject] = useState("baseline:rule_based");
  const [seed, setSeed] = useState(0);
  const [ep, setEp] = useState<any>(null);
  const [step, setStep] = useState(0);
  const [useLlm, setUseLlm] = useState(false);
  const [res, setRes] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  if (!cfg) return <Page title="LLM Threat Analysis"><ErrorBox error={cfgErr} /></Page>;
  const load = async () => { setErr(null); setRes(null); try { const r = await api("/api/replay", { body: { ...subjectBody(subject), env, split: "val", seed } }); setEp(r); setStep(Math.min(25, r.length - 1)); } catch (e: any) { setErr(e.message); } };
  const analyze = async () => {
    setErr(null); setBusy(true);
    try { setRes(await api("/api/llm/analyze", { body: { ...subjectBody(subject), env, split: "val", seed, step, use_llm: useLlm } })); }
    catch (e: any) { setErr(e.message); } finally { setBusy(false); }
  };
  const a = res?.analysis;
  return (
    <Page title="LLM Threat Analysis" subtitle="Evidence → retrieval → explanation → guardrails (LangGraph). The module is advisory: it cannot execute actions, and its output type fixes executed = false.">
      <ErrorBox error={err ?? st.error} />
      <div className="flex gap-2 text-xs">
        <Badge tone="good">advisory only</Badge>
        <Badge tone={st.data?.llm_configured ? "good" : "mute"}>{st.data?.llm_configured ? "LLM configured" : "offline template (no LLM configured)"}</Badge>
      </div>
      <div className="grid lg:grid-cols-3 gap-4">
        <Card title="Pick a decision point" className="space-y-3">
          <AgentPicker value={subject} onChange={setSubject} />
          <EnvForm cfg={cfg} env={env} setEnv={setEnv} />
          <NumberField label="Seed" value={seed} min={0} onChange={setSeed} />
          <Btn kind="ghost" onClick={load}>Run episode</Btn>
          {ep && <>
            <Lines data={ep.steps.map((s: any) => ({ t: s.t, reward: s.reward }))} x="t" lines={[{ key: "reward" }]} height={120} />
            <div><label>Step {step + 1} / {ep.length}</label><input type="range" min={0} max={ep.length - 1} value={step} onChange={(e) => setStep(Number(e.target.value))} aria-label="step" /></div>
            <label className="flex items-center gap-2 text-xs text-ink"><input type="checkbox" className="!w-auto" checked={useLlm} disabled={!st.data?.llm_configured} onChange={(e) => setUseLlm(e.target.checked)} />Draft with the configured LLM {!st.data?.llm_configured && <span className="text-mute">(set LLM_MODEL + provider key on the server)</span>}</label>
            <Btn onClick={analyze} disabled={busy}>{busy ? "Analyzing…" : "Analyze this step"}</Btn>
          </>}
        </Card>
        <div className="lg:col-span-2 space-y-4">
          {a ? <>
            <Card title={a.likely_pattern} right={<span className="flex gap-2"><Badge tone={a.confidence === "high" ? "good" : a.confidence === "low" ? "warn" : "mute"}>{a.confidence} confidence</Badge><Badge>{a.generator}</Badge></span>}>
              <p className="text-sm">{a.summary}</p>
              <div className="grid grid-cols-2 gap-4 mt-3 text-sm">
                <div><div className="text-xs text-mute">Agent chose</div><div className="text-lg font-semibold">{a.agent_action ?? "–"}</div></div>
                <div><div className="text-xs text-mute">Advisory suggestion (not executed)</div><div className="text-lg font-semibold">{a.suggested_action}</div></div>
              </div>
              <p className="text-sm text-mute mt-3">{a.rationale}</p>
            </Card>
            <div className="grid md:grid-cols-2 gap-4">
              <Card title="Evidence (observable features only)">
                {a.evidence.length ? <table><thead><tr><th>feature</th><th>value</th><th>reading</th></tr></thead><tbody>{a.evidence.map((e: any) => <tr key={e.feature} title={e.indicates}><td>{e.feature}</td><td>{fmt(e.value, 2)}</td><td>{e.reading}</td></tr>)}</tbody></table> : <Note>No feature stands out.</Note>}
              </Card>
              <Card title="Grounding and caveats">
                <div className="text-xs text-mute mb-1">Retrieved context</div>
                <div className="flex flex-wrap gap-1 mb-3">{a.retrieved_context.map((c: string) => <Badge key={c}>{c}</Badge>)}</div>
                <ul className="text-xs list-disc pl-4 space-y-1">{a.caveats.map((c: string, i: number) => <li key={i}>{c}</li>)}</ul>
                {a.guardrail_notes.length > 0 && <div className="mt-3 text-xs text-warn">Guardrails: {a.guardrail_notes.join("; ")}</div>}
              </Card>
            </div>
            <Note>For comparison only (never given to the analyzer): the simulator's ground truth at this step was {res.step_context.ground_truth_display_only?.attack_type} attack traffic / {res.step_context.ground_truth_display_only?.legit_class} legitimate traffic.</Note>
          </> : <Card><Note>Run an episode, choose a step and analyze it. Offline mode uses a deterministic, evidence-grounded template; no API key is needed.</Note></Card>}
        </div>
      </div>
    </Page>
  );
}
