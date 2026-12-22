import assert from "node:assert/strict";
import { createRequire } from "node:module";
import test from "node:test";

import * as esbuild from "esbuild";

async function evaluate(expression) {
  const built = await esbuild.build({
    stdin: {
      contents: `
        import { canRunActiveMonitor, monitorStateParts, referenceReadyForActivation } from "./Monitor.jsx";
        export default ${expression};
      `,
      resolveDir: new URL("..", import.meta.url).pathname,
    },
    bundle: true, format: "cjs", platform: "node", write: false, jsx: "automatic",
  });
  const module = { exports: {} };
  Function("require", "module", "exports", built.outputFiles[0].text)(
    createRequire(import.meta.url), module, module.exports,
  );
  return module.exports.default;
}

async function render(component) {
  const built = await esbuild.build({
    stdin: {
      contents: `
        import React from "react";
        import { renderToStaticMarkup } from "react-dom/server";
        import { AgentEvaluatorDiscoveryNote, LogicalSessionPreview, Monitor, MonitorComparisonMetrics, RunComparisonPreview } from "./Monitor.jsx";
        export default renderToStaticMarkup(${component});
      `,
      resolveDir: new URL("..", import.meta.url).pathname,
    },
    bundle: true, format: "cjs", platform: "node", write: false, jsx: "automatic",
  });
  const module = { exports: {} };
  Function("require", "module", "exports", built.outputFiles[0].text)(
    createRequire(import.meta.url), module, module.exports,
  );
  return module.exports.default;
}

test("monitor offers existing evaluators but defaults to deterministic checks", async () => {
  const html = await render(`React.createElement(Monitor, {
    configUrl: "/api/config",
    evaluation: {
      selectedIdentity: { complete: true, fingerprint: "${"a".repeat(64)}" },
      availableIdentities: [{
        complete: true, fingerprint: "${"a".repeat(64)}", label: "judge · quality v1",
      }],
    },
  })`);
  assert.match(html, /Measurement/);
  assert.match(html, /judge · quality v1/);
  assert.match(html, /<option value="" selected="">Deterministic trace checks only<\/option>/);
  assert.match(html, /provider errors, blank replies, and refusal-like language/);
  assert.match(html, /Preview comparison/);
  assert.doesNotMatch(html, /Preview candidate/);
});

test("model drift setup requires genuine calls even when agent sessions exist", async () => {
  const html = await render(`React.createElement(Monitor, {
    configUrl: "/api/config", view: "history", traceCount: 0, agentRunCount: 3,
    onSetup: () => {},
  })`);
  assert.match(html, /No eligible provider model calls/);
  assert.match(html, /Set up model-call capture/);
  assert.match(html, /Capture genuine completed provider calls before previewing a statistical comparison/);
  assert.doesNotMatch(html, /Worker and delivery status verified/);
  assert.doesNotMatch(html, /Compare sessions/);
  assert.doesNotMatch(html, /Preview all-call check/);
});

test("drift setup does not display static readiness checks as verified facts", async () => {
  const html = await render(`React.createElement(Monitor, {
    configUrl: "/api/config", view: "history", traceCount: 43, totalTraces: 50,
    onPlan: () => {}, onGroups: () => {},
  })`);
  assert.match(html, /Preview a comparison to see its actual cohort counts and sample readiness/);
  assert.match(html, /Destination: in-app Monitoring/);
  assert.match(html, /A saved policy does not start the separate worker/);
  assert.match(html, /43 of 50 stored traces eligible · 7 excluded/);
  assert.match(html, /Review worker and delivery setup/);
  assert.doesNotMatch(html, /○ Reviewed sample floor|○ Worker and delivery status verified/);
});

test("drift eligibility omits an invalid total instead of inventing exclusions", async () => {
  const html = await render(`React.createElement(Monitor, {
    configUrl: "/api/config", view: "history", traceCount: 43, totalTraces: 40,
  })`);
  assert.doesNotMatch(html, /stored traces eligible · .*excluded/);
});

test("one eligible provider call is labeled in the singular", async () => {
  const html = await render(`React.createElement(Monitor, {
    configUrl: "/api/config", view: "history", traceCount: 1, totalTraces: 2,
  })`);
  assert.match(html, /1 eligible completed model call</);
  assert.match(html, /includes ended calls with errors or partial replies/);
});

test("logical-session preview is explicitly descriptive and has no alert claim", async () => {
  const html = await render(`React.createElement(LogicalSessionPreview, { preview: {
    reference: { unitCount: 4 }, current: { unitCount: 5 },
    metrics: [{ metric: "agent.execution_completed", referenceValue: 1,
      currentValue: 0.8, effect: -0.2, referenceEvaluable: 4, currentEvaluable: 5,
      referenceUnclear: 0, currentUnclear: 0, referenceMissing: 0,
      currentMissing: 0, referenceError: 0, currentError: 0,
      pValue: null, alert: null }],
    coverage: { runsMissingLogicalSession: 1, sessionsInProgress: 2 },
  } })`);
  assert.match(html, /DESCRIPTIVE LOGICAL-SESSION COMPARISON/);
  assert.match(html, /4 reference → 5 current logical sessions/);
  assert.match(html, /has no p-values, alert decision, or activation path/);
  assert.match(html, /difference -20.0pp/);
  assert.match(html, /1 runs lacked logical-session identity/);
  assert.doesNotMatch(html, /adjusted p/);
});

test("active Trace manual run remains available beside a logical-session preview", async () => {
  assert.equal(await evaluate(`canRunActiveMonitor({ state: "active",
    policy: { analysis_unit: "trace" } })`), true);
  assert.equal(await evaluate(`canRunActiveMonitor({ state: "candidate" })`), false);
});

test("a grouped reference needs a metric above its group floor before activation", async () => {
  const candidate = { policy: { minimum_reference: 40 }, snapshot: { manifest: {
    reference_unit_ids: Array(60).fill("call"),
    reference_summary: { metrics: [
      { group_id: "model-a", true_count: 30, false_count: 0 },
      { group_id: "model-b", true_count: 25, false_count: 5 },
    ] },
  } } };
  assert.equal(await evaluate(`referenceReadyForActivation(${JSON.stringify(candidate)})`), false);
  candidate.snapshot.manifest.reference_summary.metrics[0].true_count = 40;
  assert.equal(await evaluate(`referenceReadyForActivation(${JSON.stringify(candidate)})`), true);
});

test("bounded Agent Turn evaluator discovery discloses omitted older identities", async () => {
  const html = await render(`React.createElement(AgentEvaluatorDiscoveryNote, {
    truncated: true,
  })`);
  assert.match(html, /newest 1,000 stored Turn-result slots/);
  assert.match(html, /older identities are not shown/);
});

test("judge comparison renders evaluable and unavailable coverage", async () => {
  const html = await render(`React.createElement(MonitorComparisonMetrics, {
    comparison: {
      metrics: [],
      metric_coverage: [{ metric: "judge.answer_quality.pass",
        reference_evaluable: 10, current_evaluable: 10,
        reference_unclear: 1, current_unclear: 2,
        reference_missing: 3, current_missing: 4,
        reference_error: 5, current_error: 6 }],
    },
  })`);
  assert.match(html, /answer quality pass rate/);
  assert.match(html, /No PASS\/FAIL comparison yet/);
  assert.match(html, /10 → 10 evaluable/);
  assert.match(html, /3 → 4 not judged/);
  assert.match(html, /5 → 6 judge errors/);
});

test("grouped comparison renders the same metric once per group", async () => {
  const html = await render(`React.createElement(MonitorComparisonMetrics, {
    comparison: {
      metrics: [
        { group_id: "openai:model-a", metric: "provider_error", alert: false,
          reference_value: 0, current_value: 0.1, effect: 0.1,
          p_adjusted: 0.2, reference_n: 10, current_n: 10 },
        { group_id: "anthropic:model-b", metric: "provider_error", alert: true,
          reference_value: 0.1, current_value: 0.8, effect: 0.7,
          p_adjusted: 0.01, reference_n: 10, current_n: 10 },
      ],
      metric_coverage: [],
    },
  })`);
  assert.match(html, /Group:.*openai:model-a/);
  assert.match(html, /Group:.*anthropic:model-b/);
  assert.equal((html.match(/Provider error rate/g) || []).length, 2);
});

test("grouped comparison renders reviewed labels instead of opaque identities", async () => {
  const html = await render(`React.createElement(MonitorComparisonMetrics, {
    comparison: {
      groups: [{ group_id: "clu_internal", label: "Billing questions",
        reference_units: 10, current_units: 10 }],
      metrics: [{ group_id: "clu_internal", metric: "provider_error", alert: false,
        reference_value: 0, current_value: 0, effect: 0,
        p_adjusted: 1, reference_n: 10, current_n: 10 }],
      metric_coverage: [],
    },
  })`);
  assert.match(html, /Group:.*Billing questions/);
  assert.doesNotMatch(html, />clu_internal</);
});

test("unchanged model metrics stay behind a closed detail control even with no alerts", async () => {
  const html = await render(`React.createElement(MonitorComparisonMetrics, {
    comparison: { metrics: [
      { group_id: "anthropic:model-x", metric: "provider_error", alert: false,
        reference_value: 0, current_value: 0, effect: 0,
        p_adjusted: 1, reference_n: 30, current_n: 30 },
      { group_id: "anthropic:model-x", metric: "response_empty", alert: false,
        reference_value: 0, current_value: 0, effect: 0,
        p_adjusted: 1, reference_n: 30, current_n: 30 },
    ], metric_coverage: [], groups: [] }
  })`);
  assert.match(html, /<details class="border"/);
  assert.doesNotMatch(html, /<details open=""/);
  assert.match(html, /2 metric details/);
});

test("alert comparison leads with drift analysis, charts both cohorts, and links evidence", async () => {
  const response = {
    state: "candidate",
    policy: { prospective_target: 10, grouping_mode: "cluster" },
    snapshot: {
      manifest: {
        reference_unit_ids: Array(10).fill("r"),
        current_unit_ids: Array(10).fill("c"),
        prospective_open: false,
        comparison_index: 0,
        reference_summary: {
          metrics: [{ group_id: "launch", metric: "judge.groundedness.pass",
            true_unit_ids: ["reference-good"], false_unit_ids: [] }],
        },
        current_summary: {
          metrics: [{ group_id: "launch", metric: "judge.groundedness.pass",
            true_unit_ids: [], false_unit_ids: ["current-failed"] }],
        },
      },
      comparison: {
        status: "alert", alpha_threshold: 0.05,
        groups: [{ group_id: "launch", label: "Launch planning",
          reference_units: 10, current_units: 10 }],
        metrics: [{ group_id: "launch", metric: "judge.groundedness.pass",
          alert: true, reference_value: 1, current_value: 0.7, effect: -0.3,
          p_value: 0.002, p_adjusted: 0.008,
          reference_n: 10, current_n: 10 }],
        metric_coverage: [{ group_id: "launch", metric: "judge.groundedness.pass",
          reference_evaluable: 10, current_evaluable: 10,
          reference_unclear: 0, current_unclear: 0,
          reference_missing: 0, current_missing: 0,
          reference_error: 0, current_error: 0 }],
        unseen_group_share: 0,
      },
    },
  };
  const html = await render(`React.createElement(Monitor, {
    configUrl: "/api/config", view: "history",
    initialState: { candidate: ${JSON.stringify(response)} },
    onOpenTrace() {},
  })`);

  assert.ok(html.indexOf("DRIFT ANALYSIS") < html.indexOf("COMPARISON SETTINGS"));
  assert.match(html, /1 drift signal across 1 affected segment/);
  assert.match(html, /Launch planning/);
  assert.match(html, /Reference.*100\.0%/);
  assert.match(html, /Current.*70\.0%/);
  assert.match(html, /Raw p-value.*0\.002/);
  assert.match(html, /Adjusted p-value.*0\.008/);
  assert.match(html, /reference-good/);
  assert.match(html, /current-failed/);
  assert.match(html, /Investigation next step/);
});

test("improvement evidence uses failed reference and passing current examples", async () => {
  const html = await render(`React.createElement(MonitorComparisonMetrics, {
    comparison: {
      metrics: [{ metric: "judge.quality.pass", alert: true,
        reference_value: 0.2, current_value: 0.8, effect: 0.6,
        p_value: 0.001, p_adjusted: 0.002,
        reference_n: 10, current_n: 10 }],
      metric_coverage: [], groups: [],
    },
    referenceSummary: { metrics: [{ metric: "judge.quality.pass",
      true_unit_ids: ["reference-passing"],
      false_unit_ids: ["reference-failing"] }] },
    currentSummary: { metrics: [{ metric: "judge.quality.pass",
      true_unit_ids: ["current-passing"],
      false_unit_ids: ["current-failing"] }] },
    onOpenTrace() {},
  })`);

  assert.match(html, /reference-failing/);
  assert.match(html, /current-passing/);
  assert.doesNotMatch(html, /reference-passing/);
  assert.doesNotMatch(html, /current-failing/);
});

test("monitor status shows active authority beside a newer candidate", async () => {
  const response = (state, metric) => ({
    state,
    policy: { prospective_target: 10, grouping_mode: "none" },
    snapshot: {
      manifest: {
        reference_unit_ids: Array(8).fill("r"),
        current_unit_ids: Array(2).fill("c"),
        prospective_open: false,
        comparison_index: 0,
      },
      comparison: {
        status: state === "active" ? "alert" : "no_alert",
        alpha_threshold: 0.05,
        metrics: [{ metric, alert: state === "active",
          reference_value: 0.9, current_value: 0.6, effect: -0.3,
          p_adjusted: 0.01, reference_n: 8, current_n: 2 }],
        metric_coverage: [], groups: [], unseen_group_share: 0,
      },
    },
  });
  const html = await render(`React.createElement(Monitor, {
    configUrl: "/api/config", view: "status",
    initialState: {
      active: ${JSON.stringify(response("active", "provider_error"))},
      candidate: ${JSON.stringify(response("candidate", "response_empty"))},
    },
  })`);
  assert.match(html, /ACTIVE PROSPECTIVE MONITOR/);
  assert.match(html, /Provider error rate/);
  assert.match(html, /EXPLORATORY HISTORICAL COMPARISON/);
  assert.match(html, /Blank reply rate/);
  assert.match(html, /no answer text and no tool call/);
  assert.match(html, /Partial, cut-off and unknown outcomes are excluded/);
});

test("blank captured text alerts describe a change without claiming a quality regression", async () => {
  const html = await render(`React.createElement(MonitorComparisonMetrics, {
    comparison: { metrics: [{ metric: "response_empty", alert: true,
      reference_value: 0.1, current_value: 0.9, effect: 0.8,
      p_value: 0.001, p_adjusted: 0.003, reference_n: 30, current_n: 30 }],
      metric_coverage: [], groups: [] }
  })`);
  assert.match(html, /Blank reply rate/);
  assert.match(html, /TEXT PATTERN CHANGED/);
  assert.doesNotMatch(html, /REGRESSION|IMPROVEMENT/);
});

test("collecting monitor does not turn its historical no-alert preview into current status", async () => {
  const manifest = { reference_unit_ids: Array(30).fill("r"), current_unit_ids: [],
    prospective_open: true, comparison_index: 0 };
  const active = { state: "active", policy: { prospective_target: 30, grouping_mode: "none" },
    snapshot: { manifest, comparison: { status: "insufficient", metrics: [],
      metric_coverage: [], groups: [], unseen_group_share: 0 } },
    approvedHistoricalSnapshot: { manifest: { ...manifest, current_unit_ids: Array(30).fill("c") },
      comparison: { status: "no_alert", metrics: [], metric_coverage: [], groups: [], unseen_group_share: 0 } } };
  const html = await render(`React.createElement(Monitor, {
    configUrl: "/api/config", view: "status", initialState: { active: ${JSON.stringify(active)} }
  })`);
  assert.match(html, /Collecting 0\/30/);
  assert.match(html, /no comparison or alert decision has run/);
  assert.match(html, /Historical preview: no alert/);
});

test("full prospective cohort says it is awaiting evaluator results", async () => {
  const fingerprint = "a".repeat(64);
  const html = await render(`React.createElement(Monitor, {
    configUrl: "/api/config", view: "status",
    evaluation: { availableIdentities: [{ complete: true,
      fingerprint: "${fingerprint}", label: "response quality" }] },
    initialState: { active: {
      state: "active",
      policy: { prospective_target: 2, grouping_mode: "none",
        evaluator_fingerprint: "${fingerprint}" },
      snapshot: {
        manifest: { reference_unit_ids: ["r1", "r2"],
          current_unit_ids: ["c1", "c2"], prospective_open: true,
          pending_evaluator_units: [{ unit_id: "c1" }, { unit_id: "c2" }],
          comparison_index: 1 },
        comparison: { status: "insufficient", alpha_threshold: 0.05,
          metrics: [], metric_coverage: [{ metric: "judge.quality.pass",
            reference_evaluable: 2, current_evaluable: 0,
            reference_unclear: 0, current_unclear: 0,
            reference_missing: 0, current_missing: 2,
            reference_error: 0, current_error: 0 }], groups: [],
          unseen_group_share: 0 },
      },
    } },
  })`);

  assert.match(html, /Awaiting 2 evaluator results/);
  assert.match(html, /Run the selected evaluator/);
  assert.doesNotMatch(html, /Collecting 2\/2/);
});

test("legacy candidate requiring re-bootstrap is not mistaken for active", async () => {
  const state = await evaluate(`monitorStateParts({
    state: "requires_rebootstrap", active: null,
    candidate: { state: "requires_rebootstrap", rebootstrapReason: "Preview again" },
  })`);

  assert.equal(state.active, null);
  assert.equal(state.candidate.rebootstrapReason, "Preview again");
});

test("snapshotless active monitor shows only the re-bootstrap guidance", async () => {
  const html = await render(`React.createElement(Monitor, {
    configUrl: "/api/config", view: "status",
    initialState: { active: {
      state: "requires_rebootstrap",
      rebootstrapReason: "This monitor uses an unsupported analysis unit.",
      policy: { policy_id: "legacy-session-policy" },
    } },
  })`);

  assert.match(html, /This monitor uses an unsupported analysis unit/);
  assert.match(html, /Configure the replacement/);
  assert.doesNotMatch(html, /No comparison configured/);
});

test("run outcome comparison is statistical, historical, and opens runs", async () => {
  const response = { state: "historical_run", policyState: "not_saved", activationAllowed: false,
    snapshot: {
      manifest: { reference_unit_ids: Array(40).fill("r"), current_unit_ids: Array(40).fill("c"),
        reference_summary: { metrics: [{ group_id: null, metric: "run_failed",
          true_unit_ids: [], false_unit_ids: ["run-ref-1"] }] },
        current_summary: { metrics: [{ group_id: null, metric: "run_failed",
          true_unit_ids: ["run-cur-1"], false_unit_ids: [] }] } },
      comparison: { status: "alert", metric_coverage: [], groups: [], metrics: [{
        metric: "run_failed", alert: true, reference_value: 0.0, current_value: 0.41,
        effect: 0.41, p_value: 1e-50, p_adjusted: 1e-50, reference_n: 40, current_n: 40 }] } } };
  const html = await render(`React.createElement(RunComparisonPreview, {
    response: ${JSON.stringify(response)}, onOpenRun: () => {} })`);
  assert.match(html, /RUN OUTCOMES · HISTORICAL STATISTICAL COMPARISON/);
  assert.match(html, /1 significant change in recorded run outcomes/);
  assert.match(html, /Failed or timed-out run rate/);
  assert.match(html, /REGRESSION/);
  assert.match(html, /cannot be activated as a monitor/);
  assert.match(html, /run-cur-1/);
  assert.doesNotMatch(html, /Activate reviewed monitor/);
});

test("run unit offers agent grouping and no evaluator or prospective target", async () => {
  const html = await render(`React.createElement(Monitor, { configUrl: "/api/config",
    agentRunCount: 12, initialState: {} })`);
  assert.match(html, /<option value="run">Agent run outcomes \(historical, statistical\)<\/option>/);
  assert.match(html, /Minimum change \(percentage points\)/);
});

test("a stored earlier response contract cannot be activated or described by current rules", async () => {
  const old = {
    state: "requires_rebootstrap", policyState: "candidate",
    rebootstrapReason: "Rebuild the reference with current definitions.",
    policy: { policy_id: "legacy-response", minimum_reference: 1, grouping_mode: "none" },
    snapshot: {
      manifest: { metric_contract_version: 2, reference_unit_ids: ["a"], current_unit_ids: ["b"],
        reference_summary: { metrics: [{ metric: "response_empty", true_count: 1 }] } },
      comparison: { status: "no_alert", alpha_threshold: 0.05, metrics: [{ metric: "response_empty", alert: false,
        reference_value: 1, current_value: 1, effect: 0, reference_n: 1, current_n: 1,
        p_adjusted: 1, p_value: 1 }], groups: [], metric_coverage: [] },
    },
  };
  const html = await render(`React.createElement(Monitor, {
    configUrl: "/api/config", view: "history", initialState: { candidate: ${JSON.stringify(old)} }
  })`);
  assert.doesNotMatch(html, /Activate reviewed monitor/);
  assert.doesNotMatch(html, /Only completed responses with captured content/);
  assert.match(html, /Rebuild the reference with current definitions/);
  assert.match(html, /Blank reply rate/);
});

test("a frozen open bucket cannot collect more calls or await more judgments", async () => {
  for (const pending of [[], ["b"]]) {
    const active = { state: "requires_rebootstrap", policyState: "active",
      policy: { prospective_target: 1, grouping_mode: "none" },
      snapshot: { manifest: { prospective_open: true, reference_unit_ids: ["a"],
        current_unit_ids: ["b"], pending_evaluator_units: pending },
        comparison: { status: "insufficient", metrics: [], metric_coverage: [], groups: [] } } };
    const html = await render(`React.createElement(Monitor, {
      configUrl: "/api/config", view: "history", initialState: { active: ${JSON.stringify(active)} }
    })`);
    assert.match(html, /Re-bootstrap required/);
    assert.doesNotMatch(html, /still collecting|is collecting|ACTIVE PROSPECTIVE MONITOR|Run the selected evaluator|Membership is fixed/);
  }
});
