# Verdict Eval

PyPI distribution: `cognifity-verdict-eval`. Python import: `verdict_eval`.

Verdict's evaluation engine provides binary rubric judging, structural checks,
semantic drift analysis, sampling, and versioned intent clustering. Current
cohort comparisons live in the core Verdict Monitor workflow.

## Binary judge

`Judge` evaluates one response against a configurable PASS/FAIL rubric. PASS
rate is `PASS / (PASS + FAIL)`. `UNCLEAR`, missing dimensions, and judge errors
remain visible as coverage states and do not enter that denominator.

## Evaluator identity

New trace and turn judgments carry `verdict.evaluator.v2` in
`evaluator_config["definition"]`. It records the requested models or ensemble
components, effective rubric and context requirements, prompt and evidence
templates, decoder contract, settings, and destination digest. Scoped results
also bind the applicable citation or historical audit instructions and policy.
The actual task, evidence and answer have separate identities.

Check the fingerprint of a retained definition locally with Python.

```python
import hashlib
import json

definition = result.evaluator_config["definition"]
encoded = json.dumps(definition, sort_keys=True, separators=(",", ":"), allow_nan=False)
assert hashlib.sha256(encoded.encode()).hexdigest() == result.evaluator_fingerprint
```

An exact definition describes the evaluator inputs. It cannot guarantee
identical provider behavior. A `withheld` digest in the definition or a
component means sensitive or oversized instructions cannot be reconstructed.
The calculation above then checks the retained envelope only. The dashboard
distinguishes an invalid row, a historical fingerprint with no definition and
a historical row with no usable fingerprint. Existing judgments are never
rewritten. Invalid definitions supply error coverage rather than PASS/FAIL scores
and cannot count as a completed evaluation. Saved scoped views and session
exports withhold their opinions; captured-source freshness is reported separately.
Recalibrate and establish a new Monitor reference for a new
fingerprint. Do not combine rows across these versions.

Native SDK adapters validate their bound client destination and disable redirects.
Construct a new adapter after changing endpoints. LiteLLM remains available for
standalone completions; its automatic routing does not establish a fixed judge
destination. A custom judge provider must expose its actual `base_url` or a
validated `destination_fingerprint` and keep its backend fixed. Never put
credentials in a URL or prompts in routine logs.
The dashboard's judge preview shows the sanitized destination. Approval
sends selected evidence and instructions to that provider. Check local
privacy and spending requirements before confirming.

```python
from verdict_eval import DEFAULT_RUBRIC, Judge
from verdict_eval.providers import AnthropicAdapter

judge = Judge(
    provider=AnthropicAdapter(),
    model="claude-haiku-4-5-20251001",
    rubric=DEFAULT_RUBRIC,
)
result = judge.judge(query="...", response="...")
```

Dimensions marked `requires_context=True` can be skipped when a caller enables
`skip_context_dependent_when_missing`. If every dimension requires unavailable
context, evaluation fails before a provider call.

Every judge reply is decoded by `verdict_eval.judge_output`, which both the
Trace/Turn judge and conversation grading share. It finds the JSON inside a
Markdown fence or surrounding prose and accepts the per-dimension results as
an object keyed by dimension name, inside an outer `dimensions` object, or as
a list of objects that carry `name`. It rejects duplicate keys, duplicate
dimension names, non-finite numbers and replies over 64 KB. Missing or extra
dimensions, contradictory reasons, multiple answers, invalid verdicts, and
malformed replies raise `JudgeOutputError`. Broken object or array envelopes
cannot expose an inner answer; closed textual notes such as `[see below]`
remain accepted as prose. Cut-off and oversized replies raise
`JudgeOutputUnusable`. Callers record technical errors separately from semantic
`UNCLEAR`. Scoped calls are never retried automatically. Conversation
grading stores a finding's `issue` label in identifier form (words joined with
underscores, lower-cased) and still requires each quoted finding to match the
exact message at the stated 0-based position. The decoder's
contract version is part of the evaluator identity (`evaluator_config`
`output_contract`, and the conversation prompt version's suffix), so a decoder
change never pools with earlier judgments.

The judge respects explicit length, style, and formatting requirements.
Insufficient evidence is `UNCLEAR`; demonstrated violations may `FAIL`, including
omissions from a complete actual answer. Scoped sessions, runs, and adjacent turns
also offer one optional historical audit with separate original/retrospective
assessments and per-finding recovery. See the
[evidence and audit contract](../../docs/EVALUATION_RELIABILITY.md).

`Judge.max_tokens` (default 1024) is the answer budget. For models that think
by default (Claude Fable, Mythos, Opus 5 and Sonnet 5 families; OpenAI `gpt-5`,
`gpt-6`, `o1`, `o3`, `o4`; Gemini 2.5 and later) each provider adapter sends
that budget plus `REASONING_TOKEN_ALLOWANCE` (16,384 tokens) as the output
ceiling, because such models spend output tokens on reasoning before the
answer; every one of those families accepts at least 64k output tokens. Any
other model is sent the budget as is, so a model with a small output limit is
never asked for more than it supports. The Anthropic adapter streams its
request; the OpenAI adapter sends `max_completion_tokens`, which reasoning
models require (an OpenAI-compatible server behind `OPENAI_BASE_URL` must honor
it; Ollama 0.34 ignores it and runs without a ceiling); the Google adapter
sends `max_output_tokens`. The allowance is a ceiling, not spend. OpenAI reasoning families
(`gpt-5*`, `o1*`, `o3*`, `o4*`) accept only their default temperature, so the
OpenAI adapter omits it for them and the evaluator identity records
`temperature_applied: false`; the Anthropic adapter sends a temperature only
when the installed SDK still accepts one (SDK 1.x does not).

OpenAI, Anthropic and Gemini judge adapters accept an optional keyword-only
`base_url`. It takes precedence over `OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL`
or `GOOGLE_GEMINI_BASE_URL`. Each client pins its base at construction.
Use an absolute HTTP(S) URL without credentials, a query or a fragment.
Never put secrets in hostnames or paths. Known credential patterns are rejected,
but an arbitrary service label can still appear in third-party HTTP logs.
Custom endpoint request errors retain the HTTP status when known and omit
the upstream message. Treat adapter internals as private. Construct a new
adapter when changing a destination. Redirects are disabled. Gemini judging needs a Google SDK with HTTP client
options for redirect control. Vertex AI routing is unsupported.

A custom judge provider must expose a fixed `base_url` or a trusted
`destination_fingerprint` (64 lowercase hexadecimal SHA-256 characters).
The provider must ensure this matches every request. Unbound routers,
including the LiteLLM adapter, cannot supply reusable judge scores.
Direct completions remain available. Rebuild references for a new evaluator
before comparing it with later calls.

Evaluator Lab also has an opt-in conversation unit for imported, redacted text
snapshots. Its uploaded JSON rubric explicitly selects `conversation` or
`response` and declares 1–12 binary or bounded numeric dimensions. A numeric
`passThreshold` derives PASS/FAIL from the score; without one the result is
UNCLEAR for binary aggregation. The evaluator stores a grade only for the
current exact transcript revision, target, rubric, provider, model, prompt
version, and endpoint. Partial coverage and judge errors stay visible.
Conversation grading supports Anthropic, OpenAI, and Google providers; Jev is
available for Trace and Turn evaluation only.
Older stored conversations whose content no longer passes the current
redaction and revision checks are excluded before preview and checked again
before judging. Recapture or migrate them after review; Verdict does not
silently rewrite approved evidence. The batch trace pipeline likewise skips
older unsafe prompt and response text before sampling and rechecks before a
provider call. Semantic clustering sanitizes selected historical user text
before embedding.
This does not execute a custom scoring formula or establish agreement with
human labels. See the repository's example rubric and onboarding guide.
This conversation unit is included in the synchronized core and eval builds.

## Jev judge

Install `cognifity-verdict-eval[jev]` and set `TYPESAFE_API_KEY` in the process
running the judge. In Evaluator Lab, select Jev, preview the planned calls, and
approve the external transfer. The equivalent CLI choice is
`verdict-pipeline --judge-provider jev --judge-model jev-1.13.0`; its optional
judge-telemetry capture flag is unavailable for Jev. Other explicit versioned
Jev model IDs can be selected in Evaluator Lab or passed to the CLI; the API
must support the chosen version. Moving aliases such as `jev-latest` are
rejected because evaluator health must refer to one fixed model version.

For production judgments, Jev receives redacted request and response text as a
structured state and one Choice question per rubric dimension. It returns PASS,
FAIL, or UNCLEAR without explanatory reasoning. The requested model and exact
dimension set are checked before a result is stored. Evaluator fingerprints
separate results by judge, model version, endpoint URL, and prompt/rubric
version. Set `TYPESAFE_BASE_URL` only
when using a custom Jev endpoint; Evaluator Lab shows the effective URL before
approval and pins it for the call. Dashboard calibration sends label-set query
and response text plus the rubric without Verdict redaction. It ignores optional
context to match production judging; labels for context-required dimensions are
rejected, and the set fingerprint excludes ignored context. Inspect the file
before approving. Calibrate on held-out human labels for
the intended workload before relying on its quality scores. Monitor's cohort
comparison and Fisher test remain unchanged.

## Clustering and semantic analysis

The versioned registry requires an explicit `verdict-cluster fit --strategy`
choice. Exact-key `explicit` clustering is supported. Automatic `semantic`
clustering and the semantic fallback in `hybrid` remain experimental opt-ins.
Local semantic work uses the pinned
`sentence-transformers/all-MiniLM-L6-v2` model; the built-in hash embedder is a
lexical fallback and is labeled as such.

```python
import verdict

with verdict.intent_context("billing.v1"):
    response = provider.messages.create(...)
```

The registry lifecycle is `normalize`, `fit`, `assign`, `validate`, then
`activate`. Current analysis can then use the tenant's active immutable version:

```bash
verdict-cluster --storage sqlite:///verdict.db --tenant tenant-a --actor ops \
  normalize --limit 1000
verdict-cluster --storage sqlite:///verdict.db --tenant tenant-a --actor ops \
  fit --strategy explicit --target-workload agent --cutoff 2026-11-01T00:00:00Z
verdict-cluster --storage sqlite:///verdict.db --tenant tenant-a --actor ops \
  assign --version "$VERSION" --through-cutoff 2026-11-01T00:00:00Z
verdict-cluster --storage sqlite:///verdict.db --tenant tenant-a --actor ops \
  validate --version "$VERSION"
verdict-cluster --storage sqlite:///verdict.db --tenant tenant-a --actor ops \
  activate --version "$VERSION" --expected-generation 0
verdict-pipeline --storage sqlite:///verdict.db --registry-mode active \
  --tenant-id tenant-a
```

The pipeline prepares clusters and judgments. It does not publish a separate
fixed-window drift run. Monitor owns current reviewed cohort comparisons;
fixed-window rows written by older releases remain readable through the Python
storage API but are excluded from `/api/data` and the UI because they have no
tenant owner.

Provider-call reuse also requires the exact evidence identity originally
judged. Changed request/answer content makes an earlier result historical;
usage-only updates do not. Unfinished or failed calls are excluded. Existing
unbound judgments remain stored but cannot suppress a new evaluation. See
[current provider-call judgments](../../docs/EVALUATION_RELIABILITY.md#current-provider-call-judgments)
for migration and bounded history inspection.

## Calibration

Calibrate judges on held-out examples from the workload where they will be
used. `scripts/verify_rubric_alignment.py` reports binary rubric agreement and
bootstrap confidence intervals. Optional sentinel runs persist only aggregate
health, evaluator identity, and label-set identity. Any sentinel execution
error prevents a healthy result.

```python
from verdict_eval import (
    DEFAULT_RUBRIC,
    Judge,
    SemanticDriftDetector,
    StructuralChecker,
)
```

See the [repository README](https://github.com/cognifityai/verdict#readme),
[ADR-002](https://github.com/cognifityai/verdict/blob/main/docs/adrs/002-judge-methodology.md),
and the [verification scripts](https://github.com/cognifityai/verdict/tree/main/scripts).

Apache 2.0.
