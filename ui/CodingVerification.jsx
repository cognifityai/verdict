import React, { useEffect, useRef, useState } from "react";

const green = "#4ee1aa", amber = "#f2b84b", red = "#ff8484", muted = "#a6b9af";
const box = "min-w-0 mt-3 p-3 border border-[#304139] rounded space-y-2 text-xs [overflow-wrap:anywhere]";
const button = "border border-[#476057] px-3 py-2 rounded text-xs disabled:opacity-50";
const select = "block w-full min-w-0 mt-1 p-2 bg-[#111715] border border-[#476057] rounded";
const endpoint = "/api/experiments/coding";
const short = (value) => value?.slice(0, 12) || "unavailable";
const labels = { pass: "Passed", fail: "Failed", error: "Execution error", unavailable: "Evidence unavailable", unverified: "Unverified" };
const tone = (state) => state === "pass" ? green : state === "fail" ? red : amber;

async function request(url, signal, method = "GET", body, token) {
  const response = await fetch(url, { method, signal, credentials: "same-origin",
    ...(body ? { headers: { "Content-Type": "application/json", "X-Verdict-Setup": token }, body: JSON.stringify(body) } : {}) });
  const value = await response.json();
  if (!response.ok) throw new Error(value.error || "Unable to read verification data.");
  return value;
}

function useLoad() {
  const current = useRef(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const stop = () => { current.current?.abort(); current.current = null; setBusy(false); };
  useEffect(() => () => current.current?.abort(), []);
  const load = async (fn, accept) => {
    current.current?.abort();
    const controller = new AbortController();
    current.current = controller;
    setBusy(true); setError("");
    try {
      const result = await fn(controller.signal);
      if (!controller.signal.aborted) accept(result);
    } catch (failure) {
      if (!controller.signal.aborted) setError(failure.message);
    } finally {
      if (!controller.signal.aborted) setBusy(false);
    }
  };
  return { load, stop, busy, error };
}

function Source({ source }) {
  const judge = source.conversationJudge;
  return <>
    <p className="font-medium">{source.request}</p>
    <div className="border-l-2 border-[#476057] pl-3" style={{ color: muted }}>
      <div className="font-medium text-white">Agent’s recorded response{source.claimTruncated && " · excerpt"}</div>
      <p className="whitespace-pre-wrap">{source.claim || "No response captured."}</p>
    </div>
    <p style={{ color: muted }}>Turn {source.turnId} · {source.startedAt} {source.endedAt && "to " + source.endedAt}</p>
    {source.usage?.basis && <p>Reported tokens · {source.usage.input ?? "?"} input · {source.usage.output ?? "?"} output · {source.usage.basis}
      {source.estimatedUsd != null && ` · Estimated list price $${source.estimatedUsd.toFixed(5)}`}</p>}
    <p style={{ color: muted }}>Conversation judge · {judge
      ? `${judge.status} · ${judge.dimensions.map(d => d.name + " " + d.verdict).join(" · ")} · evaluator ${short(judge.evaluatorFingerprint)}`
      : "No current assessment"}. Only the protected checks below test the code.</p>
  </>;
}

function Artifacts({ plan }) {
  const change = plan.changeScope;
  return <>
    <p>Result <code>{short(plan.resultDigest)}</code> · Base <code>{short(plan.case.baseDigest)}</code> · Check set {plan.case.version}</p>
    {change ? <>
      <p>{change.added} added · {change.modified} modified · {change.deleted} deleted. Review scope and possible test changes.</p>
      <p style={{ color: muted }}>{change.paths.join(", ") || "No changed paths"}{change.otherPaths > 0 && ` and ${change.otherPaths} more`}</p>
      {change.checkFilesChanged && <p style={{ color: amber }}>Possible check files changed or removed. Inspect the diff for weaker coverage.</p>}
    </> : <p style={{ color: amber }}>No base snapshot. Change scope and regression attribution are unverified.</p>}
    {plan.omittedChecks.length > 0 && <p style={{ color: amber }}>Excluded checks · {plan.omittedChecks.join(", ")}</p>}
    <details>
      <summary className="cursor-pointer">Snapshot, environment and check identities</summary>
      <div className="space-y-1 mt-2 font-mono break-all" style={{ color: muted }}>
        <p>Result · {plan.resultDigest}</p><p>Base · {plan.case.baseDigest || "unavailable"}</p>
        <p>Snapshot excludes root .git only. Untracked and ignored files are included.</p>
        <p>Turn evidence · {plan.source.sourceFingerprint}</p>
        {plan.source.conversationJudge && <p>Conversation evaluator · {plan.source.conversationJudge.evaluatorFingerprint || "unavailable"} · {plan.source.conversationJudge.definitionStatus}</p>}
        <p>Task · {plan.case.taskFingerprint}</p>
        <p>Case · {plan.caseId}</p><p>Check set · {plan.checkFingerprint}</p>
        {plan.case.checks.map(c => <p key={c.id}>{c.id} · {c.digest}</p>)}
        <p>Environment · {plan.environmentFingerprint}</p><p>{JSON.stringify(plan.case.environment)}</p>
        {plan.evidenceFingerprint && <p>Result evidence · {plan.evidenceFingerprint}</p>}
      </div>
    </details>
  </>;
}

function Outcome({ name, value }) {
  return <div><span style={{ color: muted }}>{name} · </span><strong style={{ color: tone(value?.status) }}>
    {labels[value?.status] || "Unverified"}</strong>
    {value?.executed != null && ` · ${value.executed} executed · ${value.skipped} skipped`}
    {value?.diagnostic && <p className="mt-1">{value.diagnostic}</p>}</div>;
}

export function CodingReport({ report }) {
  const failures = report.results.filter(r => r.result.status === "fail");
  const unknown = report.results.filter(r => ["error", "unavailable"].includes(r.result.status));
  return <article className={box} aria-label="Coding verification report">
    <h3 className="text-sm font-semibold">Saved verification · {report.attemptId}</h3>
    <p style={{ color: muted }}>{report.verifiedAt} · Report {short(report.reportId)}</p>
    {report.sourceCurrent === true && <p style={{ color: muted }}>Captured turn still matches this report. Snapshot digests identify the files checked at verification time.</p>}
    {report.sourceCurrent === false && <p role="alert" style={{ color: amber }}>Captured evidence changed. This report describes the earlier turn only.</p>}
    <Source source={report.source} />
    <Artifacts plan={report} />
    <h4 className="text-sm font-semibold pt-2">Protected acceptance checks · <span style={{ color: tone(report.acceptance) }}>{labels[report.acceptance]}</span></h4>
    {report.results.map((row, i) => <div className="border-t border-[#304139] pt-2" key={row.id}>
      <p>{row.id} · {row.kind} · {report.case.checks[i].criterion}</p>
      <div className="grid sm:grid-cols-2 gap-2 mt-1"><Outcome name="Base" value={row.base} /><Outcome name="Result" value={row.result} /></div>
      <p className="mt-1" style={{ color: row.attribution === "new_regression" ? red : muted }}>Comparison · {row.attribution.replaceAll("_", " ")}</p>
    </div>)}
    <p className="pt-2" style={{ color: failures.length ? red : unknown.length ? amber : green }}>
      {failures.length ? `Review the failed checks and verify a corrected snapshot · ${failures.map(r => r.id).join(", ")}.`
        : unknown.length ? "Resolve missing evidence or adapter errors and preview again."
        : "Selected checks passed. Review uncovered requirements and any unrelated edits."}
    </p>
    <p style={{ color: muted }}>Only the listed checks were run. Broader completion and testing claims remain unverified. Compare saved attempts in Saved Cases.</p>
  </article>;
}

export function VerifyCodingTask({ root, runId, turnId }) {
  const { load, stop, busy, error } = useLoad();
  const [open, setOpen] = useState(false);
  const [task, setTask] = useState(null);
  const [token, setToken] = useState(null);
  const [attemptId, setAttempt] = useState("");
  const [checkIds, choose] = useState([]);
  const [preview, setPreview] = useState(null);
  const [confirmed, confirm] = useState(false);
  const [report, setReport] = useState(null);
  const [running, setRunning] = useState(false);
  const reset = () => { setPreview(null); confirm(false); setReport(null); };
  const inspect = () => {
    setOpen(true); setTask(null); reset();
    load(async signal => {
      const { setupToken } = await request(root + "/api/setup/token", signal);
      const value = await request(root + endpoint + "/task", signal, "POST", { runId, turnId }, setupToken);
      if (value.runId !== runId || value.turnId !== turnId) throw new Error("Selection changed. Refresh the task.");
      return { value, setupToken };
    }, ({ value, setupToken }) => {
      setToken(setupToken); setTask(value); setAttempt(value.attempts[0] || "");
      choose(value.checks.map(c => c.id));
    });
  };
  const selection = { runId, turnId, attemptId, checkIds };
  const review = () => {
    reset();
    load(signal => request(root + endpoint + "/preview", signal, "POST", selection, token), next => {
      const selected = task.checks.filter(c => checkIds.includes(c.id));
      const matches = next.source.sourceFingerprint === task.sourceFingerprint &&
        next.attemptId === attemptId && next.case.version === task.version &&
        selected.length === next.case.checks.length && selected.every((c, i) =>
          ["id", "kind", "criterion", "digest"].every(k => c[k] === next.case.checks[i][k]));
      if (matches) setPreview(next);
      else inspect();
    });
  };
  const run = () => {
    setRunning(true); confirm(false);
    load(signal => request(root + endpoint + "/run", signal, "POST", {
      ...selection, requestId: preview.requestId, planFingerprint: preview.planFingerprint, confirmExecution: true,
    }, token), saved => { setPreview(null); setReport(saved); }).finally(() => setRunning(false));
  };
  return <section className="mt-3 min-w-0">
    <button className={button} style={{ color: green }} disabled={busy} onClick={open ? () => setOpen(false) : inspect}>
      {open ? "Hide coding verification" : "Verify this coding task"}
    </button>
    {open && <div className={box}>
      <div className="flex items-center justify-between"><h3 className="text-sm font-semibold">Verify captured work</h3>
        <button disabled={busy} className="underline" onClick={inspect}>Refresh task</button></div>
      {error && <p role="alert" style={{ color: red }}>{error}</p>}
      {busy && <p role="status">{running ? "Running protected checks…" : "Reading task evidence…"}</p>}
      {running && <button className={button} onClick={() => { stop(); reset(); setRunning(false); }}>Cancel verification</button>}
      {task && !report && <>
        <Source source={task} />
        {task.unverified && <><p style={{ color: amber }}>{task.unverified}</p>
          <p className="break-all">Host source fingerprint · {task.sourceFingerprint}</p></>}
        {task.attempts.length > 0 && <fieldset className="space-y-2 min-w-0" disabled={busy}>
          <label className="block">Host-approved attempt<select className={select} value={attemptId} onChange={e => { setAttempt(e.target.value); reset(); }}>
            {task.attempts.map(id => <option key={id}>{id}</option>)}</select></label>
          <p>Choose protected checks · {task.version}</p>
          {task.checks.map(c => <label className="flex gap-2 items-start" key={c.id}>
            <input type="checkbox" checked={checkIds.includes(c.id)} onChange={e => { reset(); choose(e.target.checked ? [...checkIds, c.id] : checkIds.filter(id => id !== c.id)); }} />
            <span>{c.id} · {c.kind} · {c.criterion}</span>
          </label>)}
          <button className={button} disabled={!checkIds.length} onClick={review}>Preview snapshots and checks</button>
          {preview && <>
            <Artifacts plan={preview} />
            <p style={{ color: amber }}>Trusted local execution with host access. Temporary directories provide no security sandbox. Each check can run for up to {preview.case.environment.timeoutSeconds} seconds per snapshot.</p>
            <label className="flex gap-2 items-start"><input type="checkbox" checked={confirmed} onChange={e => confirm(e.target.checked)} />
              I trust this code and approve these local checks and the saved case.</label>
            <button className={button} style={{ color: green }} disabled={!confirmed} onClick={run}>Run checks and save report</button>
          </>}
        </fieldset>}
      </>}
      {report && <CodingReport report={report} />}
    </div>}
  </section>;
}


export function CodingHistory({ data, root, token, refresh }) {
  const { load, busy, error } = useLoad();
  const [report, setReport] = useState(null);
  const [chosen, setChosen] = useState({ baseline: [], candidate: [] });
  const [comparison, setComparison] = useState(null);
  const reports = data?.codingReports?.map(item => item.payload) || [];
  if (!reports.length && !data?.invalidCodingReports && !data?.invalidCodingComparisons) return null;
  const read = id => {
    setReport(null);
    load(signal => request(root + endpoint + "/reports/" + id, signal), setReport);
  };
  const compare = () => {
    setComparison(null);
    load(signal => request(root + endpoint + "/compare", signal, "POST", chosen, token),
      result => { setComparison(result); refresh(); });
  };
  const change = (id, side) => {
    setComparison(null);
    const next = {};
    for (const key of ["baseline", "candidate"]) {
      next[key] = chosen[key].filter(value => value !== id);
      if (side === key) next[key].push(id);
    }
    setChosen(next);
  };
  return <section className={box} aria-label="Saved coding cases">
    <h3 className="text-sm font-semibold">Saved coding cases</h3>
    {data.invalidCodingComparisons > 0 && <p role="alert" style={{ color: amber }}>{data.invalidCodingComparisons} saved comparisons could not be verified against their trials.</p>}
    {data.invalidCodingReports > 0 && <p role="alert" style={{ color: amber }}>{data.invalidCodingReports} inconsistent saved reports withheld. Review the stored evidence.</p>}
    <p style={{ color: muted }}>Choose up to three trials per side with the same task, base, checks and environment. Disagreeing trials stay unverified. This comparison runs no code.</p>
    {reports.map(r => <div key={r.reportId} className="border-t border-[#304139] pt-2 grid gap-2 sm:grid-cols-[1fr_10rem] items-center">
      <button className="text-left min-w-0" disabled={busy} onClick={() => read(r.reportId)}>
        <span className="underline" style={{ color: green }}>{r.attemptId} · {short(r.reportId)}</span> · Acceptance only · {labels[r.acceptance]}<br />
        {r.case.task.slice(0, 100)}<br /><span style={{ color: muted }}>Case {short(r.caseId)} · {r.case.version} · {r.verifiedAt}</span>
      </button>
      <select className={select} aria-label={`Compare ${r.attemptId} ${short(r.reportId)}`} disabled={busy || !r.case.baseDigest}
        value={Object.keys(chosen).find(key => chosen[key].includes(r.reportId)) || ""} onChange={e => change(r.reportId, e.target.value)}>
        <option value="">{r.case.baseDigest ? "Omit" : "No base"}</option>
        {Object.keys(chosen).map(key => <option key={key} value={key} disabled={chosen[key].length >= 3}>{key}</option>)}
      </select>
    </div>)}
    {data.codingReportsTruncated && <p>Showing the latest 40 coding attempts.</p>}
    <button className={button} disabled={busy || !token || !chosen.baseline.length || !chosen.candidate.length} onClick={compare}>Compare saved attempts</button>
    {error && <p role="alert" style={{ color: red }}>{error}</p>}
    {data.codingComparisons?.length > 0 && <label className="block">Saved coding comparison
      <select disabled={busy} className={select} value={comparison?.comparisonId || ""} onChange={e => setComparison(data.codingComparisons.find(item => item.documentId === e.target.value)?.payload)}>
        <option value="">Choose comparison</option>
        {data.codingComparisons.map(item => <option key={item.documentId} value={item.documentId}>{short(item.payload.caseId)} · {item.createdAt}</option>)}
      </select></label>}
    {comparison && <article className={box}>
      <h4 className="font-semibold">Observed differences · case {short(comparison.caseId)}</h4>
      {["baseline", "candidate"].map(side => <p key={side}>{side} · {comparison[side].map(id => <button key={id} onClick={() => read(id)} className="underline mr-2">{short(id)}</button>)}</p>)}
      {Object.entries(comparison.comparison).map(([group, ids]) => <p key={group} className="capitalize">{group.replace(/[A-Z]/g, c => " " + c.toLowerCase())} · {ids.join(", ") || "none"}</p>)}
      {comparison.comparableMetrics ? Object.entries(comparison.comparableMetrics).map(([side, values]) =>
        <p key={side}>{side} · Turn seconds {values.turnSeconds?.join(", ") ?? "unavailable"} · Estimated USD {values.estimatedUsd?.join(", ") ?? "unavailable"}</p>)
        : <p style={{ color: muted }}>No comparable time or cost evidence for these outcomes.</p>}
    </article>}
    {report && <CodingReport report={report} />}
  </section>;
}
