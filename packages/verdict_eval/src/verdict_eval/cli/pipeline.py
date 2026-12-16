"""Trace clustering and evaluation runner.

Reads traces from the configured storage, assigns stable intent clusters,
runs the configured judge on a stratified or uniform sample, and persists the
resulting judgments. Drift comparisons are configured and run through Monitor.

This is the first script that wires the full pipeline together:

    Stored traces
        → StableIntentClusterer.assign (persists stable cluster IDs)
        → Judge (produces Judgment per selected trace)
        → Monitor consumes deterministic and selected-evaluator evidence

Usage (offline, FakeProvider judge — runs without API keys):
    verdict-pipeline --storage sqlite:///./verdict.db \\
        --judge-provider fake

Usage (live judge):
    verdict-pipeline --storage sqlite:///./verdict.db \\
        --judge-provider anthropic --judge-model claude-haiku-4-5

Usage (Jev judge):
    verdict-pipeline --storage sqlite:///./verdict.db \\
        --judge-provider jev --judge-model jev-1.13.0
"""

from __future__ import annotations

import argparse
import os
from dataclasses import replace
from datetime import datetime, timezone

from verdict.redaction import redact_structure


def _safe_stored_trace(trace) -> bool:
    from verdict.trace_facts import trace_evidence_reason

    return trace_evidence_reason(
        error=trace.error, prompt=trace.prompt_redacted, response=trace.response_redacted,
        ended_at=trace.ended_at, tags=trace.tags, finish_reason=trace.finish_reason,
    ) is None and all(redact_structure(value) == value for value in (
        trace.prompt_redacted, trace.response_redacted,
    ) if value is not None)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--storage",
        default=os.environ.get("VERDICT_STORAGE", "sqlite:///./verdict.db"),
        help="Storage URL. Defaults to VERDICT_STORAGE, then sqlite:///./verdict.db.",
    )
    p.add_argument(
        "--registry-mode",
        choices=["off", "active"],
        default="off",
        help="Use the legacy cluster field or consume a v2 registry's pinned assignments.",
    )
    p.add_argument("--tenant-id", default="", help="Authorized tenant for v2 registry modes.")
    p.add_argument(
        "--registry-model-path",
        default="",
        help="Local MiniLM directory for semantic v2 assignment.",
    )
    p.add_argument(
        "--judge-provider",
        default="fake",
        choices=["fake", "anthropic", "openai", "google", "jev"],
        help="Provider for the judge LLM.",
    )
    p.add_argument(
        "--judge-model",
        default="fake-judge",
        help="Judge model name (use 'fake-judge' for offline).",
    )
    p.add_argument(
        "--capture-judge-telemetry",
        action="store_true",
        help="Capture judge LLM cost/latency traces into the configured Verdict "
        "storage. Off by default; captured judge traces are excluded from "
        "future target-workload analysis.",
    )
    p.add_argument(
        "--judge-sentinel-file",
        default="",
        help="Optional JSONL human-labeled anchor set. Agreement is persisted "
        "as judge health, separately from production drift.",
    )
    p.add_argument(
        "--judge-health-min-examples",
        type=int,
        default=30,
        help="Minimum independently judged examples before health can be certified.",
    )
    p.add_argument(
        "--judge-health-threshold",
        type=float,
        default=0.8,
        help="Minimum 95%% Wilson-CI lower bound for healthy sentinel status "
        "after the independently judged example floor.",
    )
    p.add_argument(
        "--current-hours", type=int, default=24, help="Current window size in hours (default 24)."
    )
    p.add_argument(
        "--baseline-days", type=int, default=7, help="Baseline window size in days (default 7)."
    )
    p.add_argument(
        "--baseline-lag-hours",
        type=int,
        default=24,
        help="Gap between current and baseline windows (default 24).",
    )
    p.add_argument(
        "--as-of",
        default="",
        help="Analysis time as an ISO-8601 timestamp. Defaults to now. "
        "Useful for reproducible reruns and backfills.",
    )
    p.add_argument(
        "--min-sample-size",
        type=int,
        default=30,
        help="Planning floor per cluster/time cell for sampling diagnostics.",
    )
    # Accepted for command compatibility with releases that emitted fixed-window
    # drift rows. Monitor now owns both thresholds.
    p.add_argument("--p-threshold", type=float, default=None, help=argparse.SUPPRESS)
    p.add_argument("--effect-size-threshold", type=float, default=None, help=argparse.SUPPRESS)
    p.add_argument(
        "--sampling",
        choices=["stratified", "uniform"],
        default="stratified",
        help="How to choose which traces to judge. 'stratified' "
        "allocates per (cluster, window) so each cluster reaches "
        "the n>=30 floor without over-spending on big clusters. "
        "'uniform' is the legacy flat sample_rate.",
    )
    p.add_argument(
        "--target-per-cluster",
        type=int,
        default=40,
        help="Stratified target: judged traces per (cluster, time window). "
        "Default 40 (margin above min-sample-size=30 for unavailable results).",
    )
    p.add_argument(
        "--sample-rate",
        type=float,
        default=1.0,
        help="Uniform sampling fraction (0.0-1.0), and the rate used "
        "for the uniform-vs-stratified contrast line. Default 1.0.",
    )
    p.add_argument("--limit", type=int, default=10_000, help="Max traces to pull from storage.")
    p.add_argument(
        "--embedder",
        default="sentence-transformer",
        choices=["sentence-transformer", "hashing", "deterministic"],
        help="Embedder for clustering. The semantic model is the default "
        "and needs cognifity-verdict-eval[semantic]. 'hashing' is an "
        "explicit lexical fallback; 'deterministic' is for tests only.",
    )
    p.add_argument(
        "--clustering-version",
        default="v2",
        help="Registry/version key. Bump when you change embedder or "
        "threshold so incompatible cluster definitions aren't mixed.",
    )
    p.add_argument(
        "--cluster-threshold",
        type=float,
        default=0.50,
        help="Max cosine distance to join an existing cluster. The "
        "MiniLM starting point is 0.50; validate it on your prompts.",
    )
    cluster_mode = p.add_mutually_exclusive_group()
    cluster_mode.add_argument(
        "--recluster",
        action="store_true",
        help="Reassign cluster_id even for traces that already have one. Default: "
        "assign only traces missing a cluster_id during analysis so IDs stay stable.",
    )
    cluster_mode.add_argument(
        "--trust-existing-clusters",
        action="store_true",
        help="Use preassigned external cluster IDs without a Verdict registry. All "
        "judgeable traces must already have a cluster_id. Do not use this to "
        "bypass an embedder/version migration; use --recluster for that.",
    )
    return p


def _parse_analysis_time(value: str) -> datetime:
    if not value:
        return datetime.now(timezone.utc)
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"Invalid --as-of timestamp: {value!r}") from exc
    if parsed.tzinfo is None:
        raise ValueError("--as-of must include a timezone offset, for example +00:00")
    return parsed.astimezone(timezone.utc)


def _storage_backend(storage: str) -> str:
    """Name a backend without echoing a credential-bearing storage value."""
    if storage.startswith(("postgres://", "postgresql://")):
        return "postgresql"
    if storage.startswith("memory:"):
        return "memory"
    if storage.startswith("sqlite:") or "://" not in storage:
        return "sqlite"
    return "configured"


def _exclude_internal_workloads(traces):
    """Keep evaluator traffic out of the workload it is evaluating."""
    target = [trace for trace in traces if trace.tags.get("verdict.workload") != "judge"]
    return target, len(traces) - len(target)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.capture_judge_telemetry and args.judge_provider == "jev":
        print("ERROR: Jev judge telemetry capture is unavailable")
        return 2
    if args.judge_provider == "jev":
        from verdict_eval.jev_judge import validate_jev_model

        try:
            validate_jev_model(args.judge_model)
        except ValueError as exc:
            print(f"ERROR: {exc}")
            return 2
        if not os.environ.get("TYPESAFE_API_KEY"):
            print("ERROR: TYPESAFE_API_KEY is not configured")
            return 2
        try:
            import typesafe_sdk

            if not hasattr(typesafe_sdk, "TypeSafeClient"):
                raise ImportError
        except ImportError:
            print("ERROR: install cognifity-verdict-eval[jev]")
            return 2
    if not args.capture_judge_telemetry:
        return _run(args)

    import verdict
    from verdict import client as verdict_client

    try:
        verdict.init(
            service_name="verdict-evaluation-pipeline",
            environment=os.environ.get("VERDICT_ENVIRONMENT", "production"),
            storage=args.storage,
            capture_content=False,
            instrumentors=[] if args.judge_provider == "fake" else [args.judge_provider],
        )
        verdict.set_context(
            session_id=os.environ.get("VERDICT_JOB_ID") or None,
            workload="judge",
        )
    except Exception:
        print("ERROR: cannot initialize judge telemetry")
        verdict_client.shutdown()
        return 2
    try:
        return _run(args)
    finally:
        verdict_client.shutdown()


def _run(args) -> int:
    try:
        analysis_time = _parse_analysis_time(args.as_of)
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 2

    # -- Step 1: load traces -------------------------------------------------
    from verdict.client import _resolve_storage

    try:
        storage = _resolve_storage(args.storage)
    except Exception:
        print(f"ERROR: cannot open {_storage_backend(args.storage)} storage")
        return 2
    print(f"Storage backend: {_storage_backend(args.storage)}")
    if args.registry_mode != "off" and not args.tenant_id:
        print("ERROR: --tenant-id is required for registry modes")
        return 2
    if args.registry_mode == "off":
        traces = storage.list_traces(limit=args.limit)
    else:
        traces = storage.list_traces(tenant_id=args.tenant_id, limit=args.limit)
    print(f"Loaded {len(traces)} traces.")
    traces, excluded_internal = _exclude_internal_workloads(traces)
    if excluded_internal:
        print(f"  Excluded {excluded_internal} judge telemetry trace(s).")
    if not traces:
        print(
            "No traces in storage. Run an instrumented example first "
            "(e.g. `python examples/basic_anthropic.py`)."
        )
        return 0

    # Legacy/off mode has one cluster registry and one set of statistical cells
    # per store. Registry modes were already scoped at the storage query above.
    tenant_values = {t.tenant_id for t in traces}
    if args.registry_mode == "off" and len(tenant_values) > 1:
        shown = sorted("<unset>" if t is None else t for t in tenant_values)
        print(
            "ERROR: this database contains multiple tenant scopes "
            f"({', '.join(shown)}). The legacy clustering mode supports one tenant "
            "per store in registry mode=off; select a tenant-scoped v2 registry "
            "mode or use separate stores."
        )
        return 2
    only_tenant = next(iter(tenant_values))
    tenant_scope = (
        args.tenant_id if args.registry_mode != "off" else only_tenant or "__verdict_local__"
    )

    completed = [t for t in traces if not t.error]
    judgeable = [
        t
        for t in completed
        if ((t.prompt_redacted or "").strip() and (t.response_redacted or "").strip()
            and _safe_stored_trace(t))
    ]
    if not judgeable:
        print(
            "ERROR: no completed trace has both captured prompt and response "
            "content. Quality clustering and judging require "
            "verdict.init(capture_content=True). Metadata-only traces still "
            "support cost, latency, token, and error inspection."
        )
        return 2
    missing_content = len(completed) - len(judgeable)
    if missing_content:
        print(
            f"  WARN: skipping {missing_content} completed trace(s) without safe, "
            "captured prompt and response content."
        )

    registry_version: str | None = None
    if args.registry_mode != "off":
        if args.tenant_id != tenant_scope:
            print("ERROR: --tenant-id must exactly authorize the selected trace scope")
            return 2
        from verdict_eval.cluster_registry import ClusterRegistryService
        from verdict_eval.clustering import FrozenMiniLMEmbedder

        factory = None
        if args.registry_model_path:

            def model_factory():
                return FrozenMiniLMEmbedder(args.registry_model_path)

            factory = model_factory
        try:
            service = ClusterRegistryService(storage, embedder_factory=factory)
            pointer = storage.get_active_cluster_registry(args.tenant_id)
            if pointer.version_id is None:
                raise ValueError("no active cluster registry")
            registry_version = pointer.version_id
            service.assign(args.tenant_id, registry_version, through_cutoff=analysis_time)
        except Exception as exc:
            from verdict_eval.cli.cluster import _safe_error_code

            print(f"ERROR: versioned registry unavailable: {_safe_error_code(exc)}")
            return 2
        assignments = {
            item.trace_id: item.cluster_id
            for item in storage.list_trace_cluster_assignments(args.tenant_id, registry_version)
            if item.status == "assigned"
        }
        for trace in traces:
            trace.cluster_id = assignments.get(trace.trace_id)
        judgeable = [trace for trace in judgeable if trace.cluster_id is not None]
        args.trust_existing_clusters = True
        args.embedder = "deterministic"
        args.clustering_version = registry_version

    # -- Step 2: cluster (stable, persistent, assignment-based) --------------
    # Identity is ASSIGNED against a persisted registry, not recomputed from
    # scratch each run. A cluster keeps its ID forever for downstream analysis.
    # Assignment happens on the first analysis run after capture: by default we
    # only assign traces that lack a cluster_id and never overwrite an existing one (use
    # --recluster to override).
    from verdict_eval.clustering import (
        DeterministicHashEmbedder,
        HashingEmbedder,
        SentenceTransformerEmbedder,
    )
    from verdict_eval.stable_clustering import (
        UNCLUSTERED_ID,
        ClusterRegistry,
        StableIntentClusterer,
        assess_cluster_health,
    )

    print(f"Clustering by intent (stable, version={args.clustering_version})...")
    if args.registry_mode == "active":
        embedder = DeterministicHashEmbedder()  # compatibility branch; no v2 embedding occurs
    elif args.embedder == "sentence-transformer":
        try:
            embedder = SentenceTransformerEmbedder()
        except Exception as exc:
            print(
                "ERROR: semantic intent clustering is unavailable. Install "
                "`cognifity-verdict-eval[semantic]` and ensure the MiniLM model can "
                f"load, or explicitly choose `--embedder hashing`. Cause: {exc}"
            )
            return 2
    elif args.embedder == "hashing":
        print(
            "  WARN: using lexical HashingEmbedder fallback. It is deterministic but "
            "does not reliably group semantic paraphrases."
        )
        embedder = HashingEmbedder()
    else:
        print(
            "  WARN: DeterministicHashEmbedder is a test utility, not a production "
            "intent model. Expect paraphrase fragmentation."
        )
        embedder = DeterministicHashEmbedder()

    # Load the persisted registry for this version (empty on first run).
    registry = ClusterRegistry.from_json(storage.load_cluster_registry(args.clustering_version))
    registry.version = args.clustering_version

    # Trace rows do not yet carry a separate clustering-version column. Verify
    # every persisted ID belongs to this registry rather than silently mixing
    # old/default or externally assigned IDs with a new embedding definition.
    persisted_ids = {
        t.cluster_id for t in traces if t.cluster_id and t.cluster_id != UNCLUSTERED_ID
    }
    unknown_ids = persisted_ids - set(registry.ids)
    if unknown_ids and not args.recluster and not args.trust_existing_clusters:
        preview = ", ".join(sorted(unknown_ids)[:5])
        print(
            "ERROR: stored traces contain cluster IDs that do not belong to "
            f"registry {args.clustering_version!r} ({preview}). This commonly "
            "happens after changing the embedder, threshold, or clustering "
            "version. Re-run once with --recluster, or use "
            "--trust-existing-clusters only when those IDs come from a stable "
            "external clustering system."
        )
        return 2
    if args.trust_existing_clusters and args.registry_mode != "active":
        missing_external = [t.trace_id for t in judgeable if not t.cluster_id]
        if missing_external:
            print(
                "ERROR: --trust-existing-clusters requires every judgeable trace "
                "to have a preassigned cluster_id; "
                f"{len(missing_external)} trace(s) are missing one."
            )
            return 2
    try:
        clusterer = StableIntentClusterer(
            embedder=embedder,
            threshold=args.cluster_threshold,
            registry=registry,
        )
    except ValueError as exc:
        print(f"ERROR: incompatible cluster registry: {exc}")
        return 2

    # Assign oldest-first so early traffic seeds the clusters deterministically.
    ordered = sorted(traces, key=lambda t: t.started_at)
    to_assign = (
        []
        if args.trust_existing_clusters
        else [t for t in ordered if args.recluster or not t.cluster_id]
    )
    if to_assign:
        # Cluster on the actual prompt text; fall back to an empty string (which
        # routes to UNCLUSTERED_ID) rather than deriving from request_model/trace_id
        # that used to fragment the space into singletons.
        new_ids = clusterer.assign([t.prompt_redacted or "" for t in to_assign])
        for t, cid in zip(to_assign, new_ids, strict=True):
            t.cluster_id = cid
            storage.insert_trace(t)
    # Persist the (possibly grown) registry so the next run is consistent.
    if args.registry_mode != "active":
        storage.save_cluster_registry(args.clustering_version, clusterer.registry.to_json())

    cluster_ids = [t.cluster_id for t in traces if t.cluster_id]
    if args.registry_mode == "active":
        print(
            f"  Using immutable registry {registry_version} with "
            f"{len(set(cluster_ids))} assigned cluster(s)."
        )
    else:
        print(
            f"  Assigned {len(to_assign)} trace(s); "
            f"registry now holds {len(clusterer.registry.ids)} cluster(s)."
        )
    cluster_health = assess_cluster_health(
        cluster_ids,
        min_sample_size=args.min_sample_size,
    )
    print(
        f"  Cluster health: {cluster_health.n_clusters} cluster(s), median size "
        f"{cluster_health.median_cluster_size:g}, "
        f"{cluster_health.clusters_meeting_sample_floor} meeting the "
        f"{args.min_sample_size}-sample floor."
    )
    for message in cluster_health.messages:
        print(f"  WARN: {message}")

    # -- Step 3: judge -------------------------------------------------------
    from verdict_eval.judge import DEFAULT_RUBRIC, Judge
    from verdict_eval.providers import FakeProvider

    if args.judge_provider == "jev":
        from verdict_eval.jev_judge import JevJudge

        judge = JevJudge(model=args.judge_model, rubric=DEFAULT_RUBRIC)
    else:
        if args.judge_provider == "fake":
            # Offline path: synthesize a judge that scores every dimension PASS.
            # Useful for exercising the pipeline before live keys are wired.
            import json

            provider = FakeProvider(
                json.dumps(
                    {
                        d.name: {"reasoning": "fake-judge default PASS", "verdict": "PASS"}
                        for d in DEFAULT_RUBRIC.dimensions
                    }
                )
            )
        elif args.judge_provider == "anthropic":
            from verdict_eval.providers import AnthropicAdapter

            provider = AnthropicAdapter()
        elif args.judge_provider == "openai":
            from verdict_eval.providers import OpenAIAdapter

            provider = OpenAIAdapter()
        else:
            from verdict_eval.providers import GoogleAdapter

            provider = GoogleAdapter()

        judge = Judge(provider=provider, model=args.judge_model, rubric=DEFAULT_RUBRIC)
    current_evaluator = judge.evaluator_identity(context=None)

    # A fixed human-labeled sentinel set is the independent anchor for judge
    # behavior. Its aggregate is stored in evaluator_health and never mixed into
    # production judgments or target-model monitoring cohorts.
    if args.judge_sentinel_file:
        from verdict_eval.judge_health import (
            evaluate_judge_health,
            load_sentinel_set,
        )

        try:
            set_name, sentinels = load_sentinel_set(args.judge_sentinel_file)
            health = evaluate_judge_health(
                judge,
                sentinels,
                set_name=set_name,
                minimum_examples=args.judge_health_min_examples,
                agreement_threshold=args.judge_health_threshold,
            )
        except (OSError, ValueError) as exc:
            print(f"ERROR: invalid judge sentinel set: {exc}")
            return 2
        storage.insert_evaluator_health(replace(health, tenant_id=tenant_scope))
        low = health.example_confidence_low or 0.0
        high = health.example_confidence_high or 0.0
        print(
            f"Judge health ({health.sentinel_set_name}): {health.status.value}; "
            f"examples={health.correct_examples}/{health.total_examples} "
            f"({health.example_agreement:.1%}, 95% CI {low:.1%}-{high:.1%}); "
            f"labels={health.correct_labels}/{health.total_labels} "
            f"({health.label_agreement:.1%}); "
            f"errors={health.error_count}."
        )
        print(
            "  Sentinel agreement is monitored separately from production traffic; "
            "it cannot rule out silent behavior changes outside the anchor set."
        )
        if health.status.value != "healthy":
            print(
                "ERROR: production judging is blocked because "
                f"judge health is {health.status.value}, not healthy."
            )
            storage.close()
            return 2

    def matches_current_evaluator(judgment) -> bool:
        """Keep one statistical run on one judge/rubric definition."""
        return (
            judgment.evaluator_provider == current_evaluator["evaluator_provider"]
            and judgment.judge_models == current_evaluator["judge_models"]
            and judgment.rubric_name == current_evaluator["rubric_name"]
            and judgment.rubric_version == current_evaluator["rubric_version"]
            and judgment.evaluator_config == current_evaluator["evaluator_config"]
            and judgment.expected_dimensions == current_evaluator["expected_dimensions"]
            and judgment.evaluator_fingerprint == current_evaluator["evaluator_fingerprint"]
        )

    # Re-runs top up only the current evaluator definition. A judgment from a
    # different model or rubric is valid historical evidence, but pooling it
    # into this run would change the measuring instrument mid-window.
    latest_existing_by_trace = {}
    for cid in set(t.cluster_id for t in judgeable if t.cluster_id):
        existing_rows = (
            storage.list_judgments_for_registry_cluster(
                args.tenant_id, registry_version, cid, limit=10**9
            )
            if args.registry_mode == "active"
            else storage.list_judgments_for_cluster(cid, limit=10**9)
        )
        for existing in existing_rows:
            if not matches_current_evaluator(existing):
                continue
            previous = latest_existing_by_trace.get(existing.trace_id)
            if previous is None or (existing.created_at, existing.judgment_id) > (
                previous.created_at,
                previous.judgment_id,
            ):
                latest_existing_by_trace[existing.trace_id] = existing
    already_judged = {
        trace_id
        for trace_id, judgment in latest_existing_by_trace.items()
        if judgment.status.value == "completed"
    }

    if args.sampling == "stratified":
        # Allocate judgments PER (cluster, window) so each cluster reaches the
        # detector's n>=30 floor, instead of judging a flat % that starves
        # low-volume clusters and over-spends on high-volume ones.
        from verdict_eval.sampling import (
            StratifiedJudgeSampler,
            WindowSpec,
            uniform_coverage_estimate,
        )

        window = WindowSpec(
            now=analysis_time,
            current_hours=args.current_hours,
            baseline_days=args.baseline_days,
            baseline_lag_hours=args.baseline_lag_hours,
        )
        sampler = StratifiedJudgeSampler(target_per_cell=args.target_per_cluster)
        plan = sampler.plan(judgeable, window=window, already_judged_trace_ids=already_judged)
        print(plan.summary())
        # Contrast with what naive uniform sampling would have achieved.
        est = uniform_coverage_estimate(
            judgeable,
            window=window,
            sample_rate=args.sample_rate,
            min_sample_size=args.min_sample_size,
        )
        print(
            f"  (uniform @ rate={args.sample_rate} would reach the floor in "
            f"{est['cells_reaching_floor']}/{est['cells_total']} cells "
            f"for ~{est['expected_judgments']} judgments)"
        )
        selected = set(plan.selected_trace_ids)
        to_judge = [t for t in judgeable if t.trace_id in selected]
    else:
        # Legacy uniform sampling, kept for comparison.
        import random

        rng = random.Random(42)
        to_judge = [
            t
            for t in judgeable
            if t.trace_id not in already_judged and rng.random() <= args.sample_rate
        ]

    print(f"Judging {len(to_judge)} traces (sampling={args.sampling})...")
    judged = 0
    judge_errors = 0
    skipped_changed = 0
    for t in to_judge:
        current = storage.get_trace(t.trace_id)
        if (current is None or current.tenant_id != t.tenant_id or
            current.prompt_redacted != t.prompt_redacted or
            current.response_redacted != t.response_redacted or
            not _safe_stored_trace(current)):
            skipped_changed += 1
            continue
        from verdict.trace_facts import trace_evaluation_fingerprint

        evidence_fingerprint = trace_evaluation_fingerprint(current)
        try:
            j = judge.judge(
                query=current.prompt_redacted or "",
                response=current.response_redacted or "",
                trace_id=t.trace_id,
            )
            j.evaluated_trace_fingerprint = evidence_fingerprint
            storage.insert_judgment(j)
            judged += 1
        except Exception as e:
            from verdict.schema import Judgment, JudgmentStatus

            safe_error = redact_structure(str(e)) or "judge error"
            storage.insert_judgment(
                Judgment(
                    trace_id=t.trace_id,
                    status=JudgmentStatus.ERROR,
                    error=safe_error,
                    evaluated_trace_fingerprint=evidence_fingerprint,
                    **current_evaluator,
                )
            )
            judge_errors += 1
            print(f"  WARN: judge failed for {t.trace_id}: {safe_error}")
    print(f"  Persisted {judged} completed judgment(s) and {judge_errors} error record(s).")
    if skipped_changed:
        print(f"  Skipped {skipped_changed} trace(s) whose stored evidence changed before judging.")

    print("Drift monitoring is configured and run from the Monitor workspace.")
    print("\nDone. Inspect persisted judgments in the Verdict dashboard or storage API.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
