# Verdict 0.1.0b10 target

This Python public beta uses the bounded
[`0.1.0b10` release profile](https://github.com/cognifityai/verdict/blob/v0.1.0b10/docs/RELEASE_PROFILE.md).
It is not a production-readiness claim.

## Install one synchronized set

Use the customer application's existing Python 3.10+ environment. Add only the
provider and storage extras it needs:

```bash
python -m pip install --pre \
  "cognifity-verdict[anthropic,dashboard]" \
  "cognifity-verdict-eval[semantic]" \
  "cognifity-verdict-inspect"
```

Replace `anthropic` with `openai` or `google` when appropriate. Add `postgres`
for PostgreSQL. Do not install the unrelated distribution named `verdict`.
Normal capture, pipeline, Inspect, dashboard, and registry operation does
not require a Verdict source checkout.

## Released capture surface

- Anthropic `messages.create(...)`, including `stream=True`, and the sync/async
  `messages.stream(...)` helper.
- OpenAI `chat.completions.create(...)`, Chat `parse(...)` when present, its stream helper, and synchronous or
  asynchronous Responses `create`, `parse`, and new/existing-response stream
  helpers.
- Google GenAI `models.generate_content(...)` and
  `models.generate_content_stream(...)`.

OpenAI's `responses.with_streaming_response` raw-response manager, the
experimental `client.beta.responses` multi-agent resource, and provider entry
points not named above remain unsupported. For the listed OpenAI and Anthropic
methods, buffered `with_raw_response` replies and SSE replies consumed through
the default `parse()` retain their native envelope. Custom parse targets and
lazy raw-body managers are outside this guarantee. Consume or explicitly close
every supported stream; garbage collection is not a persistence boundary.

## Upgrade from an earlier synchronized release

Back up the selected store and dependency lockfile, stop Verdict writers, and
run the same synchronized command with `--upgrade`. The command also replaces
editable older installs with published wheels; it does not require deleting or
recloning the old checkout.

The package upgrade reuses existing SQLite files and PostgreSQL tables. Existing
registry and analysis tables remain readable without rewriting existing traces
or evaluation history. Run the tenant-scoped `verdict-cluster normalize`
workflow before fitting a registry against upgraded rows. Verify package
versions, `python -m pip check`, installed commands, record counts, and the
dashboard against a non-production copy before restarting.

Open the approved writable storage path to apply schema changes; dashboard reads
do not migrate stores. Older unbound scores remain stored but need reevaluation.
New judge identities retain a canonical definition or sensitive-content digest as well as
the resolved destination. Existing fingerprint-only judgments remain readable;
new fingerprints need new calibration and monitor references. Incomplete responses do
not supply response-quality measurements. Review a new evaluator reference and
monitor baseline for these changed contracts rather than reusing an old cohort.

## Optional Agent evidence transport

`0.1.0b10` includes the Agent Run SDK, process-owned JSONL capture segments,
the authenticated PostgreSQL collector, and `verdict-shipper`. Local Codex
history capture also reads `.jsonl.zst` archives with bounded inspection of
newest records. `verdict-reply-check` judges recorded agent replies by the
user's next message under an explicit spend cap; it reads stored Agent Runs and
needs no extra capture. Do not add that transport merely to instrument supported provider
calls; direct storage remains
the smallest local path. Introduce the collector only for an approved remote or
multi-process requirement, with its authentication, TLS termination, spool,
retry, rejection, and retention ownership explicitly tested.

## Registry strategy boundary

Versioned-registry `explicit` clustering is supported. Use
`verdict.intent_context(...)`, then the bounded `normalize`, `fit --strategy
explicit`, `assign`, `validate`, and `activate` lifecycle. Automatic `semantic`
and `hybrid` strategies remain experimental and opt-in because the frozen
evaluation missed its preregistered fragmentation gate (`30.1047%` versus the
`30%` maximum). Do not silently enable them or claim generally validated
semantic quality. Registry shadow analysis remains disabled; active analysis is
pinned to the authorized tenant's active version.

## Storage and dashboard behavior

- Preserve the application's current backend by default.
- Use an absolute SQLite path for a local single-host trial.
- Use the same protected PostgreSQL DSN for shared or multi-instance capture and
  the dashboard; install the `postgres` extra.
- Moving SQLite data to PostgreSQL is a separate migration, not a package upgrade.
- The cluster registry is a bounded view under **Monitoring → Groups**. When a
  mounted host injects its authorized registry tenant, that active registry also
  supplies Home, LLM Calls, pass-rate, and drift labels. Mounted hosts own tenant
  authorization and mutations through the existing same-origin Operations adapter.

`VerdictClient.runtime_metrics` exposes aggregate process-local counters and
latency summaries without prompts, responses, storage URLs, or exception text.
Workload labels distinguish `agent`, `judge`, and unclassified costs without
rewriting historical records.

## Optional trusted coding verification

The dashboard can run explicitly approved, independently configured acceptance
and regression checks against pinned source snapshots. This local POSIX runner
is not a sandbox. Do not execute untrusted projects or scripts, and keep its
host configuration outside the project. Conversation judgments cannot override
a failed executed check. Comparisons are descriptive. See the tagged
[coding verification guide](https://github.com/cognifityai/verdict/blob/v0.1.0b10/docs/CODING_VERIFICATION.md).
