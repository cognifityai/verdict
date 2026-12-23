# ADR-002 — LLM-as-Judge Methodology

**Status:** Accepted

**Date:** 2026-05-12

## Context

Verdict's judge-derived comparisons depend on scoring response quality. LLM
judges can be biased by verbosity, style, and model family. The methodology
therefore needs explicit rubric, coverage, identity, and calibration rules.

## Decision

Verdict uses configurable providers behind an `LLMProvider` interface. The
default rubric is binary PASS/FAIL per dimension and covers groundedness,
relevance, completeness, safety, and instruction following. Binary dimensions
are easier to calibrate and compare than broad numeric scales.

PASS rate is `PASS / (PASS + FAIL)`. `UNCLEAR`, missing dimensions, and judge
errors are separate coverage states and do not
enter the denominator. No scored values means unavailable, not zero percent.

Every judge path decodes replies through one shared decoder
(`verdict_eval.judge_output`). It accepts the reply's JSON inside a Markdown
fence or prose and the per-dimension results as an object keyed by name or as
a list of named objects, and it rejects duplicate keys, duplicate dimension
names, and non-finite numbers. Malformed replies, missing or extra dimensions,
conflicting reasons, multiple answers, and invalid verdicts are execution errors.
UNCLEAR means insufficient evidence or an inapplicable criterion. Missing capture
alone is not an application failure; a complete answer with a demonstrated omission
may FAIL. Explicit rubric/user writing requirements override generic style
preferences. Scoped calls do not retry automatically. The decoder's contract version is part of every
evaluator identity, because a different decoder turns the same provider text
into a different judgment. Adapters send the judge's output budget plus a
fixed reasoning allowance so models with built-in thinking can answer.

The measuring instrument is a complete evaluator identity: provider, model
list, rubric name/version, behavior-relevant configuration, expected dimensions,
and a SHA-256 fingerprint over a versioned definition. Version 2 binds the
effective rubric, prompt and evidence templates, output contract and destination
digest. A sensitive or oversized definition retains a bound digest and signals
that the original instructions cannot be reconstructed. Old fingerprints
remain unchanged; records without a destination binding cannot establish endpoint equivalence.
Pipeline reuse, Monitor policies, dashboard summaries, and sampled judgments
must describe one identity. Historical rows without complete fields stay
labeled incomplete and are not combined with complete identities. The latest
attempt per trace wins; a latest error is coverage failure and can be retried.

Provider-call currency additionally binds the original owner and exact judged
request/answer evidence. The storage-owned current-judgment projection excludes
stale or unbound results from all current consumers while preserving history.
This comparison replaces the earlier local-import-only freshness exception.
Metadata not used by the judge does not invalidate a result. See
[the evidence contract](../EVALUATION_RELIABILITY.md#current-provider-call-judgments).

Dimensions marked as requiring retrieved context are omitted only when the
caller explicitly enables context-dependent skipping. The effective rubric is
the rubric shown at approval, sent to the provider, fingerprinted, and
persisted. If no dimension remains, evaluation fails before provider egress.
Nonblank explicit context restores the full configured rubric; whitespace is
not evidence.
Optional Agent Turn tool-event counts are a separately labeled prompt block,
not retrieved context. They include explicit producer-recorded outer dispatch
origins, with missing and unusable origins counted separately. These origins do
not establish unobserved downstream protocols. The counts do not activate
context-dependent dimensions or prove source support. The counts-only mode and
full count-block template are part of evaluator identity; the projected counts
are in the bounded evidence fingerprint.

An Agent Turn judge may instead see the user's next message, placed after the
response and labeled as untrusted evidence of the user's reaction. It is the
redacted request of the next Turn in the same run or, after a run's last Turn,
of the first Turn of the session's next top-level run, ordered by run start and
run ID. Sub-agent runs are never paired, because their requests come from
another agent, and a request sent before the reply ended is withheld. A judge sees at most one such projection. The mode and template
are part of evaluator identity, and the message text is in the evidence
fingerprint. A Turn without a following, present, untruncated request is not
evaluable in this mode. The reply check uses this mode with a fixed rubric;
its rates are a judge's reading of one later message, not user labels.

Scoped historical audits are a distinct optional evaluator using one bounded
structured call. Explicit dimension policies distinguish historical factual
requirements, final-response completion, and holistic quality. Original-turn
assessments remain separate from retrospective findings and individual recovery.
See [the audit contract](../EVALUATION_RELIABILITY.md) for bounds, provenance,
strict validation, compatibility, and the limit of citation-membership checks.

Bias mitigations include cross-family judging when practical, length-aware
human review, and per-dimension scoring so one broad score cannot hide the
reason for a change.

## Calibration Guidance

Users should calibrate a judge on their own workload before relying on quality
alerts:

1. Sample recent traces.
2. Label PASS/FAIL judgments for the relevant dimensions.
3. Run `scripts/verify_rubric_alignment.py` against the labeled set.
4. Review per-dimension agreement and confidence intervals.
5. Treat low-agreement dimensions as review-only until the rubric, judge model,
   or label set improves.

For recurring monitoring, a fixed human-labeled JSONL sentinel set can store
only its aggregate, evaluator fingerprint, and set fingerprint. `healthy`
requires both the configured independent-example floor and a 95% Wilson
confidence-interval lower bound at or above the threshold. An example is
correct only when every declared label matches; label agreement is a separate
diagnostic. Any sentinel execution error prevents a healthy result. This anchor
does not guarantee unchanged behavior outside the set.

## Consequences

- Verdict does not assume a judge is universally correct.
- Calibration data is workload-specific.
- Rubric versions must be tracked when alerts or reports depend on them.
- Provider/model names alone are insufficient evaluator identity.
- Deterministic checks should be preferred for schema validity, exact math, and
  executable behavior.

## References

- Wang et al. 2023, "Large Language Models are not Fair Evaluators,"
  arXiv:2305.17926
- Panickssery et al. 2024, "LLM Evaluators Recognize and Favor Their Own
  Generations," arXiv:2404.18796
- Tan et al. 2024, "JudgeBench," arXiv:2410.12784
