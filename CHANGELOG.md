# Changelog

All notable changes to Verdict are documented here. This project follows
[Semantic Versioning](https://semver.org/); prereleases can still change as
the product is refined.

## [Unreleased]

### Fixed

- Count failures across the recorded turn and link to each failure in
  pages of 20, including failures beyond the action preview.

- Show Codex script failures, process exits and failed inner commands in
  captured turns. Identify MCP servers when the history provides them and
  link recorded errors to their tool results.

- Stream larger plain and compressed Codex histories with bounded record,
  payload and event budgets. Cancellation can interrupt a large read.
- Ignore verified Claude Code message replays and reconcile ordered output
  snapshots across turns, events and linked traces. Preserve previously
  linked evidence when a clean import is required.

## [0.1.0b10] - 2026-12-23

### Added

- Opt-in trusted local coding-task verification: register original pinned
  snapshots and independent acceptance/regression checks, preview and approve
  execution, save a report, and compare compatible attempts. The POSIX runner
  is not a sandbox. Failed executed checks remain failed regardless of an LLM
  judgment; passing selected checks leaves other requirements unverified.
- Reviewable evaluator definitions bind the models, original rubric and prompts,
  effective configuration, decoder and destination. Sensitive or oversized
  definitions retain a digest instead. Existing fingerprint-only rows stay
  readable. New identities require new calibration and monitor references.
- An offline coding-alignment script reports independently labeled development
  and held-out results with abstention/error/missing coverage. It makes no
  provider calls and does not establish live judge accuracy. Coding-attempt
  comparisons remain descriptive and separate from prospective trace monitoring.

### Fixed

- Invalid evaluator definitions no longer supply decisive labels through
  dashboard summaries, linked calls, scoped review replay or session exports,
  and cannot suppress reevaluation as completed. Source freshness remains a
  separate property. SQLite and PostgreSQL preserve JSON types and decode once.

## [0.1.0b9] - 2026-12-21

### Added

- Expanded Claude Code turns show the largest recorded input context of one
  model call alongside the request. The count includes uncached input, cache
  reads, and cache creation. Incomplete or ambiguous calls withhold the turn’s
  peak. Rescan earlier imports to populate this field.

### Changed

- Corrections to stream status and tool count now follow the response on
  same-trace updates. A full write queue drains earlier updates before the
  synchronous fallback, which can increase caller latency under overload.

- Dashboard reads preserve the existing database schema, even on first
  load. Opening the dashboard no longer makes older scores appear current
  on a subsequent refresh. The worker sends one startup heartbeat and then
  waits for its regular interval before writing again.

- The ordinary adjacent-turn correction preset now asks about explicit
  corrections and re-explanations without requiring proof of fault. Its
  version and evaluator identity change. Saved reviews keep their wording.
  Historical audits and fixed text-only reviews are unchanged.

- Capture enabled answer text, tool counts and reported usage for buffered
  and default-parsed streaming raw responses from OpenAI Chat, OpenAI
  Responses and Anthropic Messages. Capture typed Chat parses where available.
  Resuming a paused stream keeps one trace. An interruption preserves already
  reported usage and observed enabled content without measuring a success.

- Local history reports a source conflict when two owners claim the same
  linked Claude trace. The original evidence and links remain intact.
  Usage treats pending and rejected histories as gaps in the displayed window.

- Incomplete responses no longer contribute measured blank, refusal or
  structural rates. Current scores exclude explicitly incomplete evidence
  while preserving history. Refresh analysis and review a new monitor
  reference after updating the store. Enabled capture distinguishes empty
  text and tool-only replies from missing content in native Chat and Gemini streams.

- Judge identities now include their destination. Rebuild evaluator references
  when adopting the new identity. Custom judge providers must declare a fixed
  base or destination fingerprint. Native clients reject ambiguous endpoints
  and do not follow redirects.

- Following a recorded event link reveals its evidence in the historical
  prefix. Evaluator Lab opens judged calls for the selected evaluator without
  requiring a reload.

- Local SDK calls without an explicit tenant can be previewed and evaluated in
  the local dashboard. Named tenants remain isolated.
- Provider-call judgments are current only for the owner and request/answer
  evidence originally judged. Updated evidence no longer reuses an earlier
  score; usage-only updates retain it. Historical results remain stored, with
  bounded owner-scoped inspection. Older unbound results require reevaluation.
- Evaluation completion verifies the exact persisted result. Failed buffered
  writes count as errors, and evidence changed during judging counts as stale.
- Historical audits reject extra JSON values and unmatched brackets around a
  valid answer instead of salvaging an inner assessment (`historical_audit_v4`).
- Anthropic SDK capture records prompt-cache tokens. Anthropic reports cache
  reads and cache writes separately from `input_tokens`, and traces previously
  dropped them, so token totals and `cost_usd` for cached calls were
  understated. Non-streaming calls, `stream=True`, and `messages.stream()` now
  store `input_tokens` including cache reads and writes, as other providers do,
  record cache reads in the existing `verdict.cached_input_tokens` tag and cache
  writes in `verdict.cache_write_input_tokens`, and price each part: reads at
  the model's cache-read rate, five-minute writes at 1.25x input, and writes
  the response reports as one-hour writes at 2x input. The Report counts cache
  writes as uncached input. Calls without cache counts are unchanged, and
  stored traces are not repriced. OpenAI and Google cached input and imported
  Claude Code traces are not yet handled this way.

### Fixed

- Claude Sonnet 5.5 cache reads are priced at Anthropic's published 0.05x
  input rate instead of the default 0.1x. This applies to provider-call cost
  and to local agent-turn list prices; Sonnet 5 keeps 0.1x.
- The static price table adds Claude Fable 5.2 and Mythos 5.2 ($8 / $40 per
  million tokens, cache reads at 0.025x), which were priced as Fable and
  Mythos 5, and Claude Sonnet 4 (`claude-sonnet-4-20250514`), which was
  unpriced. Claude Haiku 5.5 stays unpriced: its prompts over 100,000 tokens
  use higher rates that one static rate cannot represent.

## [0.1.0b8] - 2026-11-25

### Added

- `verdict-reply-check` judges each agent reply by what the user wrote next:
  did they understand it, have to correct it, object to what it changed, or find
  a "done" claim untrue. A model judge reads the request, the reply, and the
  user's next request in the same session; nobody labels anything. One command
  judges every eligible reply under one spend cap (`--budget`, default $5)
  projected from the provider's reported token usage, resumes where it stopped,
  and prints the four rates with 95% ranges.
  After a run's last reply, the next request is the first one of the session's
  next top-level run, so applications that open one run per user message are
  covered. Sub-agent runs are excluded, because their requests come from
  another agent, and so is any next request sent before the reply finished.
  Results are a separate evaluator identity; existing Turn and tool-count
  results keep their identity and stay current. The logical-session
  Monitor leaves replies with no possible next message out of the session
  roll-up instead of counting them as missing, and a session with no such reply
  at all is outside that judge metric's coverage. Every judge attempt is counted
  before it is sent; once a call's cost is unknown (no reported usage, or a
  failure the provider may still bill), no further request is sent.

### Changed

- A saved scoped evaluation that fails because the judge reply breaks the
  result contract now stores and shows `errorDetail`, the broken rule (for
  example "missing or extra audit turns"), instead of only `JudgeOutputError`.
- Historical audit requests list the exact turns, dimensions, and holistic
  dimensions the reply must contain, and audit quotes may differ from the
  evidence only in whitespace. The audit evaluator version is now
  `historical_audit_v3`, so earlier saved audits are not reused for new runs.

### Fixed

- Judge decoding rejects malformed array envelopes instead of selecting an
  inner answer. Closed textual bracket notes remain supported. Decoder
  identity `judge_output_v4` keeps saved earlier judgments distinct.
- Monitor leaves empty unfinished streams, pending responses, and actual
  OpenAI `max_output_tokens` replies unmeasured even when capture observed zero
  tool calls. Metric contract 2 preserves old history but requires references
  from contracts 0 and 1 to be rebuilt before new cycles.

## [0.1.0b7] - 2026-11-14

### Added

- Monitoring can compare recorded Agent Run outcomes historically: failed or
  timed-out runs, runs with a failed tool result, and runs with a failed model
  call, with Fisher's exact test, Benjamini–Hochberg correction and the minimum
  effect, overall or by agent name. Run comparisons are not saved as monitors.
  Runs with possibly incomplete events, including unfinished or unverified
  local histories, measure no event outcome; a new turn keeps a run open.
- The comparison settings expose the minimum change that can raise an alert.
- One explicitly approved bounded historical audit for small session, run, or
  adjacent-turn selections, with separate original/retrospective assessments,
  explicit aggregation and evidence authority, and recovery per finding.
  Audit evidence uses short positional references and current redaction, and
  the audit stays available when only event capture is partial. OpenAI audit
  judges are asked for JSON mode output.
- Scoped evidence suitability disclosures preserve explicit capture provenance
  and distinguish substantive content from summaries, counts, and references.

### Changed

- Monitor's blank-response metric no longer counts a reply that asks the
  application to run a tool, and leaves out an empty reply whose capture cannot
  rule out a tool call or that stopped at its output limit. Calls with a recorded provider error measure only
  `provider_error`. Each frozen cohort records its metric-definition version;
  monitors with an earlier reference require a new reviewed reference.
- Judges use UNCLEAR for insufficient evidence and respect explicit writing
  requirements. Malformed or contradictory structured replies are errors,
  including a broken JSON object that contains or precedes a valid one.
  New prompt/parser identities keep earlier saved methodologies distinct.
- Saved audit history remains immutable and the result API discloses stale
  evidence separately. Citation linkage and exact quotes do not verify entailment.

### Fixed

- Claude Code API-error messages (usage limits, authentication and server
  errors) import as failed model calls with the source error code and HTTP
  status, instead of successful calls, including when the error is reported on
  a message that had already streamed content. Rescanning previously imported
  history reclassifies them in place.
- SDK capture records the number of client tool calls in each completed
  provider response, including zero (`verdict.response_tool_calls`), for OpenAI
  chat and Responses, Anthropic and Google, streaming included. Google captures no longer render function-call
  parts or thoughts as response text.

## [0.1.0b6] - 2026-11-06

### Added

- Source-aware Home actions connect capture coverage, recorded issues and usage
  to reviewed local checks and exact run evidence. Call-only stores can inspect
  captured calls without activating a model-call monitor.
- Optional adjacent-turn review and selected-turn evaluation show bounded
  recorded evidence separately from human labels and judge opinions. Scoped
  evaluation, AI explanations, and Evaluator Lab judge calls require an approved
  static list-price limit; unknown-priced destinations cannot use those
  actions. The Inspect JSON judge is not covered by this limit.
- Groups shows explicitly application-reported boolean outcomes with missing
  and conflicting reports retained as coverage states.

### Changed

- Monitoring distinguishes the latest check from the latest recurring worker
  check on the current schedule revision. New guided plans leave consumption
  of approved judge jobs off until explicitly enabled.
- Home, Monitoring and Investigation are the primary navigation path. Saved
  change notes remain read-only; intended-change before/after comparison is
  unavailable. Existing saved-case experiments remain separate.
- Long unselected model-call text and text-dependent facts are deferred until
  the exact call is selected. Optional AI explanations reopen saved outcomes
  and distinguish returned model advice from verified recorded facts.

### Fixed

- Preserve Codex rolling progress through verified append imports across memory,
  buffered memory, SQLite and PostgreSQL. Claude source-marked non-human requests
  no longer appear as human follow-ups; incompatible registry assignments block
  reclassification instead of silently rewriting their evidence.
- Preserve the evaluated Trace fingerprint through durable judgment reads and
  subsequent writes, including legacy records without an evidence binding.
- Reject oversized integer spending limits as invalid input without numeric
  conversion errors or provider calls.

## [0.1.0b5] - 2026-11-01

### Fixed

- Bound each redacted model-call prompt and provider error preview in the
  dashboard to 8,000 characters and mark shortened previews. The stored Trace
  remains unchanged; a page of large prompts or errors no longer exhausts the
  Home response budget.
- Preserve ordinary finite fractional metrics as numbers during recursive
  redaction. A card-shaped whole numeric value remains redacted, and
  nonfinite values still fail closed.

## [0.1.0b4] - 2026-11-01

### Added

- Codex local-history preview and capture now include streamed `.jsonl.zst`
  archives. Active `.jsonl` files take precedence over same-stem archives.
  Compressed file size and decoded prefix bounds are enforced separately;
  corrupt or incomplete observed archives are reported as skipped. A later
  archive must preserve a previously captured active file's decoded bytes.
- Oversized local histories retain their bounded canonical prefix and show a
  separate redacted sample of up to 50 newest source records in Investigation.
  The newest sample is inspection only and is unavailable for compressed
  histories expanding beyond 512 MiB. Encoded JSON text in record kinds and previews is
  sanitized before storage; supported completed-message records retain a
  bounded, redacted text preview. A complete final source record appears in
  the sample even when the file has no trailing newline.

### Fixed

- Local history setup now attempts every discovered file in one approved
  background capture and reports per-file progress. A rejected file remains an
  explicit incomplete result; it no longer defers other files behind an
  aggregate scan budget. Files above 128 MiB and at most 1 GiB now retain a
  bounded parsed prefix with explicit partial-source coverage instead of being
  skipped solely for size. Files above 1 GiB are explicitly skipped.
  The dashboard refreshes captured evidence after a failed capture as well as
  a completed one. Setup capture can now be cancelled while importing; it
  finishes after the current file, preserves committed files, and reports a
  cancelled job. A file already claimed when cancellation arrives is counted
  as a cancelled attempt, separately from source failures. Preview and rescan
  to continue. After a restart, Data Sources also warns about interrupted or
  cancelled per-file attempts.
  Discovery includes `.jsonl` histories and Codex `.jsonl.zst` archives.
- Best-effort redaction now covers numeric JSON values, adjacent sensitive
  values, private-key blocks, encoded URL credentials, and provider keys after
  an underscore. Distinctive provider and GitHub credentials directly adjacent
  to phone or IP values are also redacted. Harmless JSON formatting and literal
  Unicode escapes are preserved when no content needs redaction. Credentials
  recoverable through nested JSON string and Unicode-escape layers are removed
  before persistence, including quoted serialized fragments within prose.
  Valid escaped surrogate pairs retain their Unicode character; invalid
  surrogates and NUL are made safe for UTF-8 storage. Ambiguous escaped mapping
  keys are omitted, while redacted prose retains its nonsensitive text.
  Previously stored rows are not rewritten.
- OpenAI GPT-6 judge requests omit unsupported temperature, authenticated
  dashboards gate the interactive API documentation, and interrupted capture
  threads record a terminal failed job.

## [0.1.0b3] - 2026-10-24

### Added

- Guided Home, setup, investigation, groups, and issue notices connect captured
  activity to exact run, turn, event, and supported call evidence. Optional
  explanations preview bounded context and require approval before a judge call.
- Customer-managed single-tenant deployment documentation and a Compose example
  cover separate dashboard, worker, collector, and PostgreSQL processes.
- Durable worker-cycle and notification-delivery status distinguish a saved
  schedule from a completed monitoring cycle. Backup and restore of these
  records are included in the PostgreSQL integration check.
- Storage adds normalized local-source revisions, recent evidence, issue,
  delivery, and worker records, plus tenant-identity constraints. SQLite and
  PostgreSQL stores created by 0.1.0b2 remain readable after initialization.

### Changed

- Public install commands now resolve the newest published Verdict packages without an explicit version. Package dependency constraints still synchronize core, eval, and Inspect.
- Local history capture records per-file attempts and incomplete coverage.
  One invocation admits at most 1,000 files and stops after a file crosses
  128 MiB of source bytes, 100,000 projected rows, or 256 MiB of sanitized
  payload. A file above 128 MiB is rejected before parsing and reported;
  unattempted files are tried newest first. Repeated rescans reach deferred
  files, but oversized files need a separate bounded import path.
- A model call with an error field present, including an empty string, counts
  as a provider error. Calls without a recorded end time are not sent to the
  judge. An already-active monitor may have a baseline computed under the
  earlier empty-string rule; review that baseline before interpreting a
  comparison if the source can record empty-string errors.

## [0.1.0b2] - 2026-10-15

### Added

- The dashboard run list now loads bounded run metadata and analyzes only its
  selected run; the default `/api/runs` response remains unchanged. Selecting
  **Inspect session** focuses the loaded session detail, and usage refreshes
  keep their status space stable.
- Selected UTC usage days now offer a deterministic comparison and links to the
  largest sessions and turns on that day. A separate, optional AI explanation
  previews metadata-only context and destination, requires one-call approval,
  and saves its terminal or unknown outcome without automatic retries.
- Agent usage endpoints (`/api/usage`, `/api/session`) report source-qualified
  UTC token activity, supported static list-price estimates, bounded session
  and turn evidence, and deterministic review suggestions. Ambiguous session
  IDs now return `selectionReason: "ambiguous_source"` until a source is chosen.
- `/api/runs/{run}/turns/{turn}/analysis` inspects a selected turn's recorded
  actions and failures locally without a judge call. Evaluator Lab accepts an
  exact selected turn or genuine model-call trace from the dashboard.
- Scoped session, run, and tool-action evaluation endpoints (`/api/scoped/*`)
  preview bounded evidence and destination before one approved judge call.
  The append-only control store now records `scoped_evaluation` results and
  one-shot `scheduled_evaluation` approvals and outcomes. Unknown bracket labels
  in judge prose are not evidence citations; only captured `[turn:...]` and
  `[event:...]` references are validated and linked.
- Reviewed case sets and fixed-case comparisons use `/api/experiments/*` and
  append-only `case_set` and `experiment` documents. The dashboard host must
  configure `VERDICT_EXPERIMENT_RUNNER` as a trusted Python module/function and
  `VERDICT_EXPERIMENT_CONFIGS` as versioned variants. Trial timeout is host-set
  with `VERDICT_EXPERIMENT_TRIAL_TIMEOUT_SECONDS` (1–300 seconds; default 120).
  A synchronous comparison is rejected before execution when its cases × two
  sides × trials × timeout exceeds 600 configured runner seconds. Case inputs
  are stored and passed to the configured local runner as reviewed;
  captured-run drafts begin with already-redacted input.
- Local Claude Code and Codex history shows an estimated list price for agent
  turns, in Overview → Performance and per source. Each turn's token components
  are priced at the public rates for the one model the turn named, with cache
  reads and writes at the provider's cache rates (`estimate_turn_cost_usd`).
  It is a list price, not a bill; turns with no model, more than one model, an
  unpriced model, or an unknown token basis are counted as unpriced. Agent
  insights carry `agentTurnListPriceUsd`, `agentTurnsPriced`, and
  `agentTurnsUnpriced`, and each source row carries `listPriceUsd` and
  `pricedTurns`. Provider-call `cost_usd` is unchanged.
  Published GPT-6 Astra, Sol, 6.1 Sol, and Luna short-context text rates are
  recognized for local Codex turns; other unrecognized models remain unpriced.

### Changed

- The dashboard starts with recorded issues and token activity, opens a selected
  finding with its linked run evidence and suggestion, and places advanced run
  details behind disclosure. Four primary tasks remain visible; Report and
  Settings move to header utilities without changing route identifiers.
- Manual `POST /api/control/actions/run-schedule` can consume an already
  approved, pending one-shot scoped evaluation and make one external judge call
  during the cycle. The approval is spent before egress; running the cycle
  without a pending approval makes no such call. On non-POSIX platforms, the
  SQLite run-now path returns a specific unsupported-platform error; PostgreSQL
  remains supported.
- The service uses a cross-process cycle lock. SQLite writes a
  `<database>.service.lock` file beside its database; PostgreSQL uses an advisory
  lock. Schedule defaults now leave local history roots empty, enable analysis
  of already captured agent activity, and leave the genuine model-call monitor
  off. The schedule panel remains available for stores with imported activity
  only. Anthropic and OpenAI judge adapters accept `sdk_max_retries`; one-shot
  scheduled evaluation disables SDK and Verdict retries.
- The README and core package description lead with application-agent
  monitoring and investigation. The Agent Profiler workflow is included in
  the synchronized beta packages.
- Local history capture from Settings → Data Sources runs on a background
  thread. `POST /api/setup/capture` returns 202 with the job at once and
  `GET /api/setup/capture/status` reports `running`, `analyzing`, `completed`,
  or `failed` with the files imported so far; the page shows that progress.
  One capture runs per dashboard process at a time (a second start answers
  409), the preview approval is consumed when the job starts, and a failed
  job reports a category (`capture_failed`, `analysis_failed`), never a path;
  an analysis that reports an error also ends the job as failed while keeping
  the import summary. Each job carries a `jobId`; `?job=<id>` on the status
  endpoint answers 404 when that job is no longer current, and a reloaded
  setup page picks up a job that is still running, even after some files have
  already produced Agent Runs.
  `capture_local_agents` accepts an optional `progress(done, total)` callback.
- The pilot guides are `docs/RELEASE_PROFILE.md` and `docs/AGENT_SKILL.md`
  (previously `POC_RELEASE_PROFILE.md` and `AGENT_POC_SKILL.md`). Public docs
  describe a pilot rather than a customer proof of concept; links to the
  `v0.1.0b1` tag keep the old file names because that tag is immutable.

### Fixed

- Dashboard Basic Auth now covers session reports, saved experiments, scoped
  evaluation routes, and matched-conversation comparisons when credentials are
  configured. Matched comparisons still require their setup token.
- Redaction is idempotent: redacting already-redacted text returns it
  unchanged in both `redact` and `hash` modes. Previously a placeholder edge
  could satisfy a word-boundary or lookaround assertion that the original
  neighbour did not, so each further scan matched more text (a grouped digit
  run lost one "phone number" per scan), and a secret assignment whose token
  had been replaced by a placeholder was reclassified on the next scan. Storage
  adapters sanitize every record again before persistence, so these differences
  altered stored content and made Voice conversation snapshots fail their
  digest check. `redact` now returns a fixed point of the scan and fails closed
  to `<REDACTED>` if text is still changing after a bounded number of scans.
  For the variable-length digit patterns (phone, card, IPv6) a placeholder
  edge is opaque, so a digit run cannot re-partition into one more match per
  scan; every other pattern treats the edge as the boundary it replaced, so a
  credential or address glued to a placeholder is still removed. A card
  placeholder no longer swallows the separator after the card.
- `verdict-import` no longer aborts a whole run when the storage adapter
  rejects one record. A conversation snapshot or Trace the adapter rejects is
  counted under `conversation_rejected` or `trace_rejected` in `skip_reasons`
  and the import continues; source and storage failures still stop the run
  with the counts reached so far.
- Judge replies are decoded by one shared decoder for Trace, Agent Turn and
  conversation grading. It accepts the JSON anywhere in the reply (inside a
  Markdown fence or after a sentence of prose), as a flat object keyed by
  dimension name, inside an outer `dimensions` object, or as a list of named
  results, and it rejects duplicate keys, duplicate dimension names,
  non-finite numbers and oversized replies in every path. Conversation grading
  previously required bare JSON with `dimensions` as an object and rejected
  valid replies that fence the JSON or return the dimensions as a named list;
  the Trace judge previously let a duplicated key's last value win.
- The conversation grading prompt now shows the exact JSON reply shape with
  the rubric's own dimension names, the finding fields, and the 0-based
  message index. A finding's `issue` label is stored in identifier form
  (`payment_processed` for "Payment processed"); a prose label previously
  rejected the whole assessment even when the verdict and quotes were exact.
  Its stored prompt version is now
  `conversation_rubric_v2/judge_output_v2/<template digest>`, so a prompt
  edit or a decoder change always makes a new evaluator; the Trace judge's
  `evaluator_config` records `output_contract`. Both fingerprints change, so
  grades from earlier releases stay under their own evaluator and are not
  mixed with new ones. A Monitor policy pinned to an earlier evaluator
  fingerprint does not advance on new traffic; re-run Evaluator Lab and
  activate a replacement policy after upgrading.
- For models that think by default (Claude Fable, Mythos, Opus 5 and Sonnet 5
  families; OpenAI `gpt-5`, `gpt-6`, `o1`, `o3`, `o4`; Gemini 2.5 and later)
  provider adapters add a fixed reasoning allowance of 16,384 tokens to the
  judge's output budget, so those models no longer spend the whole budget
  thinking and return an empty or cut-off answer. Other models are sent the
  budget as is, so a model with a small output limit is never asked for more
  than it supports. The Anthropic adapter
  streams its request. A reply that still ends at the ceiling is recorded as a
  retryable judge error instead of a completed all-UNCLEAR judgment. The
  Evaluator Lab preview's maximum output tokens and cost estimate include the
  allowance.
- The OpenAI adapter sends `max_completion_tokens` instead of `max_tokens`,
  which reasoning models such as `gpt-5-mini` rejected with HTTP 400. An
  OpenAI-compatible server behind `OPENAI_BASE_URL` must honor that
  parameter; Ollama 0.34 ignores it, so a local judge there runs without an
  output ceiling. The adapter also omits the temperature for OpenAI reasoning
  families (`gpt-5*`, `o1*`, `o3*`, `o4*`), which accept only their default
  and rejected the judge's `temperature: 0.0` with HTTP 400; the evaluator
  identity records `temperature_applied: false` for them, so those judgments
  are never pooled with sampled ones.

## [0.1.0b1] - 2026-09-29

### Changed

- The three synchronized packages declare `Development Status :: 4 - Beta` and
  version `0.1.0b1`. Install pins, the container tag, and the agent skill target
  the new version; the skill treats synchronized `0.1.0a5` through `0.1.0a23`
  installs as in-place upgrades.

### Fixed

- Redaction now removes unlabeled vendor credentials that have a distinctive
  prefix: Stripe secret, restricted, and webhook-signing keys; Hugging Face;
  GitLab; Slack; npm; PyPI; Groq; xAI; Replicate; Perplexity; and LangSmith.
  They previously survived when they appeared without a label such as
  `API_KEY=`. They use the existing `<PROVIDER_KEY>` placeholder. Rows written
  by earlier releases are not rewritten. Stripe publishable keys and ordinary
  identifiers that share a prefix are left readable.
- A new install no longer shows "Could not load the default evaluator" before
  any data exists. `/api/data` adds `"state": "store_not_created"` to its
  existing 503 response when the SQLite store has not been created yet; the
  status code and error text are unchanged. A failed first load no longer claims
  that an earlier snapshot is still displayed.
- Settings → Data Sources shows a status line while it previews, captures, or
  imports, and warns that large histories can take several minutes.
- Tool, command, and test failure counts read "Not reported by source" ("—" in
  the per-source table) when no event of that type reported success or failure,
  instead of 0. Agent insights now include `toolOutcomesReported`,
  `commandOutcomesReported`, and `testOutcomesReported`. Analysis snapshots saved
  by earlier releases lack these counts and keep their stored values until the
  analysis is run again.

## [0.1.0a23] - 2026-09-29

### Added

- The release workflow publishes the version-checked dashboard image to
  `ghcr.io/cognifityai/verdict:0.1.0a23` after the synchronized PyPI packages.
- Voice file import now stores a bounded, redacted current conversation snapshot
  alongside the existing completed-assistant Trace rows. Conversation reads use
  tenant-scoped cursor pages; explicit conversation deletion and normal storage
  retention cover the new transcript data. Existing Voice Trace evidence is
  unchanged. Overlong transcripts retain a bounded prefix marked incomplete.
- Evaluator Lab can validate a local JSON rubric and, after an explicit preview
  and egress approval, grade a clean, closed imported conversation or each
  completed assistant reply. Conversation review shows missing, error, partial,
  and complete coverage against the current transcript revision. Corrections,
  deletion, and retention invalidate or remove grades with the snapshot.
  A separate exploratory Compare view can inspect source-declared matched
  conversations after both variants have current whole-conversation grades.
- Monitor can compare current whole-conversation binary grades across two
  historical windows and an optional explicit Voice source label. It shows
  rate and eligibility/grade coverage, group mix, and within-group changes with links to current
  evidence. This descriptive view creates no prospective alert or semantic
  cluster and rejects windows above 10,000 conversations.
- Explore → Compare can compare two source-declared variants of the same opaque
  case ID in one UTC end-time window. It excludes duplicate, unmatched, and
  ungraded pairs, supports binary and bounded numeric conversation dimensions,
  and opens both current transcripts together. Numeric paired differences show
  a conservative bounded-score interval. The result is descriptive, unsaved,
  and does not claim a model winner or trigger an alert.
  Malformed stored scores or score bounds fail closed, as do returned rows
  with noncanonical stored end times;
  extremely wide valid numeric ranges retain inspectable pairs without a
  finite aggregate. Invalid comparison errors do not return internal error
  text to the browser; an overlarge selection retains its date-range guidance.
- Conversation grade detail shows only results for its returned transcript
  revision. Judge findings reject unrecognized fields and bind their dimension
  to the enclosing rubric result. Core and eval release dependencies now
  require a matching `0.1.0a23` candidate; the dashboard reports when its
  conversation evaluator is unavailable.
- Conversation judge consent identifies configured custom Anthropic and
  OpenAI-compatible endpoints. Oversized numeric rubric values return a
  validation error instead of an internal server error.
- Telemetry import now rejects `BufferedStorage` at entry because its queued
  Trace writes cannot support a completed-write import count.

## [0.1.0a22] - 2026-09-28

### Added

- Monitor comparisons now lead with a drift-analysis result instead of the
  policy form. Alert cards chart reference versus current rates, report raw and
  adjusted p-values, effect and eligible counts, keep stable controls separate,
  and link up to five immutable reference and current evidence traces per alert.
  Evidence references are stored once with the frozen cohort facts and selected
  by the dashboard for each alert; Verdict does not present them as an
  automated root-cause conclusion.

### Compatibility

- The dashboard now uses Monitor for drift status and history. Old fixed-window
  drift rows remain readable through the Python storage API, but `/api/data`
  no longer returns `driftSignals`, `driftRun`, `driftAnalysis`,
  `evaluation.driftStatus`, `evaluation.unattributedDriftSignals`, or
  `truncation.resources.driftSignals`. Old drift and Monitor Signals bookmarks
  open Monitor History, except drift-cluster bookmarks, which open Monitor
  Segments. No database migration or deletion is required.
- Monitor snapshots written by this version cannot be read by Verdict
  `0.1.0a21` or earlier. Upgrade the service and dashboard together, and do not
  downgrade after running Monitor unless the newer Monitor policy and snapshot
  records are removed first.

## [0.1.0a21] - 2026-09-25

### Added

- Explicit boolean-false Agent business outcomes now produce a deterministic
  `business_outcome_failed` Insight. Verdict does not infer task success from
  descriptive or absent outcome evidence.
- Monitor can preview a retrospective, tenant-scoped comparison of currently
  terminal logical Agent sessions identified by `AgentRun.session_id`. This
  separate descriptive mode reports rates, effects, coverage, and optional
  current Agent Turn judgment dimensions without p-values, alerts,
  persistence, or activation; sessions without an explicit logical identity
  remain missing coverage rather than being guessed from source or Trace
  metadata. The storage projection omits Turn text and event bodies unless
  current judgment evidence requires bounded redacted Turn text; counts-only
  evaluation reads aggregate event metadata. Evaluator discovery scans at most
  the newest 1,000 stored Turn-result slots and reports when older identities
  were not inspected.
- Agent SDK tool calls can record a typed outer dispatch origin (`MCP`,
  `PROVIDER_HOSTED`, or `APPLICATION`). Agent Turn judging's opt-in,
  counts-only tool-evidence mode supplies bounded call/result/error and origin
  counts in a separate judge prompt block, without tool content or source
  context. Missing and unusable origins remain explicit, and no origin is
  inferred from names. Preview, result currentness, and Agent Runs detail use
  the same evidence projection; Turns with no recorded tool events or more
  than 64 events are ineligible in this mode.
- Evaluator Lab can judge a completed Agent Turn's present, untruncated
  redacted request and final output as a native unit. Preview is a bounded
  tenant-scoped, at-most-100-candidate keyset page with explicit egress approval. SQLite and Postgres
  store a bounded, evidence-fingerprinted result per Turn/evaluator; stale
  results are excluded from Agent Runs detail and do not become Trace judgments.
  Trace evaluation and Monitor remain unchanged.

### Fixed

- Evaluator-health aggregates are now tenant-owned. Tenant dashboards cannot
  display another tenant's health through a shared evaluator fingerprint, and
  process-bound setup, evaluator, Monitor, and control routes reject a mounted
  host's mismatched tenant. Older ownerless health records stay hidden in tenant
  dashboards; rerun sentinel calibration for that tenant after upgrading.
- Evaluator Lab keeps the selected provider, model, unit, tool-count option,
  and bounded call scope across a refresh in the same browser session. A fresh
  preview and explicit egress confirmation are still required before judging.
- Anthropic judge preview now derives its temperature capability from the
  installed adapter, so the approved preview and execution use the same
  evaluator identity across supported SDK versions.
- Codex local-history capture now reads text blocks from completed `UserMessage`
  items as Agent Turn requests, alongside the earlier `user_message` records.
  A rescan can fill requests previously marked missing; non-text-only requests
  remain missing rather than being invented.
- Anthropic SDK 1.8 message serialization now recognizes Verdict's lazy capture
  wrapper without consuming one-shot message iterables before the provider
  request. Stream-helper input failures remain captured whether the SDK raises
  while creating or entering its lazy manager.
- Reachable SQLite and PostgreSQL stores with no Agent Runs or Traces visible
  for the selected tenant now appear as connected and waiting for traffic
  instead of an unavailable dashboard. The API exposes only the backend class,
  never a filesystem path or credential-bearing DSN.
- The dated static pricing table now covers GPT-4.1, GPT-4.1 mini, and GPT-4.1
  nano, including bare and explicit OpenAI-prefixed base IDs and their published
  dated snapshots.
  Unverified fine-tuned/custom derivatives remain unpriced; historical stored
  rows are unchanged.

## [0.1.0a20] - 2026-09-18

### Fixed

- Exact Agent-event dashboard links now retain their bounded `event_id` while
  the dashboard canonicalizes the initial query into its refreshable hash, so
  loading-to-live transitions continue to focus the requested event.
- The installation skill now recognizes synchronized `0.1.0a19` environments
  as supported upgrade sources and treats the public `verdict.shutdown()` API
  as a reviewable lifecycle call instead of a package conflict.

### Added

- PostgreSQL deployments can explicitly prepare a bounded, tenant-scoped Fleet
  ReadPort V1 for trusted same-process integrations. Its immutable DTOs expose
  only allowlisted trace metrics and exact Agent Run links; ordinary Verdict
  startup, SQLite, and metadata/content capture remain unchanged.
- Authenticated hosts can advertise a private full-page `/operations` mount
  through `operations_page_url`, and Verdict trace/Agent Run pages accept
  bounded same-origin selection links. The existing Settings-level
  `operations_url` adapter remains unchanged.

## [0.1.0a19] - 2026-09-15

### Fixed

- Local capture now includes completed Codex model calls in LLM reports by
  matching the standard sibling `logs_2.sqlite` completion markers with
  same-session usage events. These traces contain model, observed response
  time, input/output tokens, and valid cached-input metadata when the match is
  unambiguous. Management reporting labels the total as tokens processed and
  separates cached from uncached input where that evidence exists; diagnostic
  bodies and raw source identifiers are not stored.
- Field-aware redaction now removes complete values from explicit plural
  credential containers such as `api_keys` and `passwords`. Typed Agent
  instruction, context, and outcome events also treat paired `text` or `value`
  content as sensitive when their semantic `name` is a supported credential
  field.
- Padded Basic and Bearer authorization credentials are now removed completely.
  Unquoted multiword colon clauses are no longer removed wholesale based only
  on their label; quote multiword credential values after `:` or use `=`
  assignment syntax.
- Management-report utilization now excludes Verdict-owned paired-replay calls
  along with judge calls.
- Monitor now accepts Trace as its only executable analysis unit across the API,
  projection, and storage boundaries. Existing non-Trace policies remain
  readable but require replacement before another run.

## [0.1.0a18] - 2026-09-13

### Fixed

- Structured Agent, tool, provider, span, and telemetry evidence now removes
  complete quoted or unquoted opaque values under supported credential field
  names, including token, secret-key, cookie, and passcode variants. Embedded
  assignments are inspected inside ordinary serialized fields, existing
  redaction/hash placeholders remain terminal across repeated storage passes,
  Agent Run names and descriptive service/version/environment fields cross the
  same boundary, and GitHub tokens and Basic authorization are recognized. Redaction runs
  before content limits, and metadata-only provider/manual-span failures no
  longer retain exception message content.

### Added

- `verdict-dashboard` accepts `--tenant-id` (or `VERDICT_TENANT_ID`) so a
  standalone dashboard can read and operate on the same explicit tenant used
  by local capture or telemetry import. The selected tenant is also reported
  by `/api/config`.
- `verdict.model_call_context()` yields a generated pre-call identifier and
  assigns it to at most one supported instrumented provider Trace. This lets a
  separately owned gateway integration propagate the same identity without
  adding gateway headers, dependencies, or storage fields to Verdict.
- `verdict.read_port` provides trusted same-process dependent packages with one
  versioned, tenant-scoped Agent Run lookup. Its bounded immutable DTOs expose
  exact model-call event/Trace identity and deterministic finding facts without
  exposing Verdict tables, prompts, responses, model names, or write methods.
- A framework-neutral Agent Run SDK provides sync and async run, turn, and tool
  contexts; typed instruction, context, command, test, artifact, retry,
  handoff, feedback, and outcome events; and automatic links from supported
  provider calls to genuine LLM Traces.
- A bounded local file transport writes redacted, process-owned versioned JSONL
  segments for provider Traces, Agent evidence, and manual spans.
  `verdict-import agent-file` replays them idempotently through their canonical
  storage boundaries. Completed records bypass Python userspace buffering;
  rejected records are counted and warnings are deduplicated without affecting
  application execution.
- An independently deployable authenticated collector accepts bounded full
  Agent-record batches into PostgreSQL with tenant authority, partial rejection,
  cross-process idempotency, and durable byte-identical acknowledgements.
- `verdict-shipper` uploads complete prefixes of process-owned capture segments
  with bounded retry, validates every acknowledged record, checkpoints accepted
  offsets, deletes only sealed fully accepted segments, and preserves rejected
  segments for recovery.
- Evaluate now includes a one-off Inspect JSON view. It uploads or accepts
  pasted supported conversation exports, keeps analysis out of the Verdict
  store, and offers an in-browser JSON report download.
- Report adds daily application-only utilization, bounded service/environment
  and model summaries, aggregate-only HTML and CSV downloads, and browser
  Print/Save PDF output. New instrumented traces persist configured service and
  environment identity; historical and default-client rows remain compatible
  and unattributed. Latency percentiles use the newest 10,000 known values.

### Changed

- Report now defaults to the last 30 UTC calendar days, offers 7-day, 90-day,
  and all-time choices, keeps exports on the selected period, and displays
  concise dates instead of raw ISO timestamps.
- Standalone setup/import, evaluator, cluster, Monitor, control, Agent Run, and
  active-registry projection paths now share the dashboard's configured tenant.
  Overview totals, reports, trace samples, judgments, and deterministic analysis
  use the same scope; browser `tenant=` parameters can no longer override it.
  Dashboard and Registry tenant selectors consistently accept at most 128 safe
  ASCII characters, while existing telemetry-import tenant identifiers retain
  their published 256-character compatibility boundary. Unowned legacy
  fixed-window drift rows are suppressed rather than mixed across tenant
  workspaces, and judgments are filtered inside the database tenant boundary.
  The default remains `__verdict_local__`, existing stores need no migration,
  and a non-default `verdict-import local --tenant-id` run prints whether the
  selected identifier can be opened as a standalone dashboard workspace.
- Retained Anthropic and Google bound methods and lazy stream managers now
  remain pass-through after Verdict shutdown; they cannot resume Trace capture
  or consume a pending one-call correlation reservation.
- Removed the unused pairwise ranking, regression injection, user-signal
  correlation, older fixed-window detector/source adapters, and their
  source-only validation wrappers. Current Monitor, rubric judging, clustering,
  semantic/structural analysis, and the `cognifity-verdict-inspect` package
  remain. Existing `user_signals` tables are left untouched, and old signal
  records in capture spools are skipped so later supported records still import.

- Shared Fisher exact, Benjamini-Hochberg, Wilson-interval, and Gwet agreement
  calculations now use one dependency-free implementation. Agreement reports
  correctly identify the existing nominal statistic as Gwet's AC1; versioned
  alignment readers still accept earlier AC2-labeled reports.
- Evaluator Lab now displays long-running judge activity and elapsed time,
  prevents repeated submission while a request is active, and explains that
  coverage belongs to the exact evaluator configuration. New Monitor previews
  default to judge-free deterministic trace checks. The OpenAI-compatible
  label now selects the canonical configured OpenAI provider.
- Monitor is now the only current drift workflow. Historical and prospective
  comparisons share one result contract, all traffic is the default, and
  provider/model or reviewed clusters are optional facets. The evaluation CLI
  continues to prepare judgments but no longer writes fixed-window drift runs;
  existing rows remain available as read-only legacy history.
- Activating a Monitor policy records an immutable event-time boundary and
  starts an empty prospective cohort, preventing older imported history from
  being presented as new post-activation traffic. Existing active monitors
  without that boundary require a new reviewed preview.
- Local Claude Code and Codex capture now retains source-identified child
  histories as separate linked runs, keeps final-response previews up to 64 KiB
  with explicit truncation state, and stores source-reported turn usage. Codex
  usage uses within-turn cumulative-counter deltas; Claude usage deduplicates
  split rows by provider response and retains cache-read/cache-creation counts.
  Content is redacted before the preview cutoff. Missing or incomplete usage
  remains partial or unavailable rather than becoming a complete total or zero;
  Claude totals appear only after terminal, complete response usage.
- Agent insights now presents local histories as source evidence coverage and
  activity, not as a head-to-head agent comparison. Provider-call tokens,
  latency, cost, judge results, and model comparisons use genuine `Trace`
  records only; Codex history still does not create synthetic model calls.
- Claude Code history capture now coalesces split records for the same provider
  response, so later text completes the existing model-call Trace without
  changing its identity. Genuine tool-only calls remain explicitly textless.
- Agent evidence now uses normalized source, run, turn, and event storage.
  Model-call events link to genuine Trace records without duplicating LLM
  content, run detail is paginated, and supported legacy bundle rows migrate
  transactionally on first SQLite or PostgreSQL open. Migrated stores reject
  writes from older agent-bundle writers instead of silently hiding them. Trace
  retention preserves the surrounding execution event while clearing its
  removed Trace link.
- Agent runs can retain optional session, parent-run, service, environment,
  instance, producer, and producer-sequence correlation when a source exposes
  it. Source-local turn and event identifiers remain isolated by run.
- Deterministic Agent Run analysis reports typed test failures and retries when
  the instrumented application supplies that evidence.
- A failed Agent evidence stream no longer discards later provider Traces from
  the sampled run; those calls remain available as standalone Traces. Missing
  turn output is now distinct from deliberately disabled content capture.
- Agent Run exploration now pages through the complete newest-first run list;
  finding links continue to load their exact bounded set of affected runs.
- Live file segments use an `.open` suffix and become sealed JSONL segments on
  normal rotation or shutdown. Local import continues to read complete records
  from open, sealed, and rejected segments.

### Fixed

- Judge adapters classify retryable failures, including Anthropic overload 529,
  from structured provider status fields and real SDK transport exception types
  instead of error-message text.
- Provider auto-instrumentation now disables and rolls back partially patched
  SDK surfaces when installation fails, and Google async entry cancellation
  persists the already-claimed error Trace before re-raising cancellation.
- Evaluator Lab now shows the exact effective rubric before approval, including
  context-required dimensions skipped because traces have no retrieved-context
  field. A rubric with no evaluable dimension fails before provider egress
  instead of silently widening to unsupported dimensions.
- Provider calls started by inherited background work after an Agent Turn closes
  remain standalone, and the data-source summary identifies observed SDK and
  local-agent evidence without treating all Agent Runs as local history.
- Collector routes support the AnyIO 3 and early AnyIO 4 versions permitted by
  Verdict's existing dependency range.

## [0.1.0a17] - 2026-09-07

### Fixed

- The dashboard again exposes persisted fixed-window evaluation drift under
  **Monitor → Signals**, including effect sizes, adjusted p-values, sample
  counts, recommended actions, and example-trace links. These signals are
  labeled separately from prospective cohort-monitor alerts. Signal totals
  remain accurate when result cards are bounded, and unavailable evaluator or
  inconsistent-run states no longer appear as zero drift.

## [0.1.0a16] - 2026-09-06

### Fixed

- Standalone dashboards now include historical traces stored without a tenant
  in local trace, cluster, analysis, and monitor queries while continuing to
  exclude explicitly different tenants.
- Semantic clustering resolves the pinned MiniLM snapshot from
  `HF_HUB_CACHE`, `HF_HOME`, or the default Hugging Face cache and reports a
  bounded error when first-use download fails.
- Tool-call-only OTLP assistant messages no longer turn the `"(no content)"`
  placeholder into response evidence; text-bearing assistant messages are
  unchanged.
- OpenAI chat instrumentation no longer consumes arbitrary message iterables
  before the provider SDK sends them.
- A broken optional provider SDK availability check no longer prevents
  `verdict.init()` from initializing the remaining instrumentation.
- The dashboard no longer displays an uncomputed change-point marker.
- Bundled model rates and their review date were reverified against current
  provider pricing pages.
- Live PostgreSQL tests require an explicitly disposable database and isolate
  registry fixtures from other test data.
- Monitor facets now compare metrics within each provider/model or frozen
  reviewed cluster, apply one correction across the complete tested family,
  and report unassigned or new-group coverage instead of pooling it.
- Dashboard, command-line, manual, and scheduled monitor runs now resolve the
  same stored evaluator results, dimensions, trace scope, and frozen cluster
  version.
- Evaluator-backed monitors now keep a prospective cohort open until its fixed
  members receive stored evaluator results, then compare those same members.
- Cluster-grouped monitors finish bounded projection through the pinned
  registry before saving cohort membership instead of treating queued traces
  as unassigned.
- Monitor writes reject stale policy or snapshot authority across concurrent
  runners, and PostgreSQL resolves snapshot timestamp ties by write order.

## [0.1.0a15] - 2026-09-02

### Changed

- Monitor can bind one existing complete evaluator identity and compare stored
  per-dimension PASS/FAIL rates alongside deterministic trace metrics without
  making judge calls. Its fingerprint and dimensions are frozen in the policy;
  UNCLEAR, missing, and judge-error coverage remains visible and outside the
  statistical denominator.
- The dashboard cluster workflow anchors its default 90-day range to the latest
  eligible trace. The primary workflow is Analyze, Review, and Use; validation,
  replay, model overrides, and rollback remain under Advanced.
- A semantic analysis uses the pinned local MiniLM snapshot when available and
  downloads that exact revision on first use when the semantic extra is
  installed. Later imports are assigned incrementally without changing the
  reviewed fit membership during activation.

### Fixed

- The Clusters workspace now exposes the first-fit controls before any registry
  version exists. Fit-time exclusions are persisted and reported as ineligible
  with their reason instead of disappearing from the candidate totals.
- Monitor activation now distinguishes the approved historical preview from
  the active prospective bucket that starts collecting at zero.
- PostgreSQL control routes now recognize both URL and libpq connection-string
  forms, and prior alert lookup no longer misparses SQL wildcard characters as
  driver placeholders.
- Daily Operations hides Claude Code and Codex paths for telemetry-only stores.
- Evaluator Lab identifies a configured OpenAI-compatible endpoint without
  returning its URL and keeps unknown-model cost estimates unavailable.

## [0.1.0a14] - 2026-09-01

### Added

- `verdict` now launches a loopback setup UI after the base package install;
  the base distribution includes its dashboard runtime without depending on
  the separately versioned evaluation package.
- Typed, bounded `AgentRun`, `AgentTurn`, and `AgentEvent` evidence with atomic
  SQLite/PostgreSQL/in-memory storage, read APIs, and an Agent runs timeline.
- Read-only, idempotent Claude Code/Codex history capture with deterministic
  identities, typed observable events, recursive redaction, bounded content-on
  local setup, explicit omissions/truncation, and no turn-as-Trace projection.
- Key-free deterministic agent findings for execution status, tool/command
  errors, possible loops, evidence coverage, and configurable required,
  prohibited, and output-schema checks.
- A reviewed Monitor lifecycle with immutable policy fingerprints and exact
  cohort manifests, count or explicit event-time windows, per-metric eligible
  denominators, Fisher's exact tests, Benjamini-Hochberg correction, effect
  thresholds, prospective non-overlapping cohorts, late-arrival accounting,
  `insufficient`, and `reference_stale` states.
- `verdict-monitor run`, an idempotent one-shot command intended for cron or an
  existing scheduler. Verdict does not install a scheduler daemon.
- Immutable deterministic-analysis snapshots and append-only notification
  delivery attempts on SQLite, PostgreSQL, memory, and buffered storage.
- Evaluator-aware Trace status filters, dataset analysis/judge coverage, and
  finding links that preserve affected run and evidence-event identity.
- Judge-free LLM Trace outcomes, prompt/response coverage, operation and
  finish-reason summaries, including explicit unavailability when no Agent Run
  hierarchy was captured.

### Changed

- Completed local capture now routes to Agent runs, changes Setup into a
  restart-stable Data sources view derived from stored evidence, and reports
  Agent Run and LLM Trace totals separately. Filesystem paths remain
  approval-time inputs rather than persisted display configuration.
- Semantic clustering is no longer required for the new Monitor path. Existing
  registry and legacy judge/drift workflows remain available and retain their
  original semantics.
- Setup and Monitor actions are explicit dashboard write operations; ordinary
  overview/explorer reads continue not to rewrite trace or judgment history.
- The dashboard now presents one Drift workspace with Overview, Explore,
  Monitor, Signals, and Clusters subsections. Capture, deterministic findings,
  judge results, source outcomes, and completed drift comparisons remain
  separate states throughout the API and UI.
- Manual local capture approvals remain process-local. An explicitly saved
  daily schedule intentionally retains approved source paths as local control
  configuration for `verdict-service`; no OS-level scheduler is installed.
- Dashboard setup, monitor, control, evaluator, query, and analysis lifecycles
  are separated into capability modules; the application factory now wires
  those contracts instead of implementing each workflow inline.
- Local setup imports now enter the dashboard's local analysis workspace, OTLP
  typed text parts are retained as bounded response evidence, and Evaluator Lab
  distinguishes all-trace selection from an explicit numeric call limit.

### Fixed

- Dashboard section help now opens as a visible mouse, keyboard, and click
  tooltip instead of relying on a browser title attribute.
- Selecting a Trace Explorer row keeps the bounded trace page visible while
  opening its detail. Trace detail now reports the same judge-free evidence and
  structural facts used by dataset-wide Reliability, Performance, and Behavior
  analysis.

### Security

- Setup writes require a process-local same-origin token, local source paths
  must be explicitly approved, symlinked sources are skipped, and preview and
  persisted evidence are bounded. No provider key is accepted or persisted by
  the setup UI.
- Local home-directory prefixes are normalized inside every nested captured
  tool, command, result, stdout, and stderr string before evidence persistence.

## [0.1.0a13] - 2026-08-27

### Added

- Trace Explorer can page through every stored non-judge application trace in
  30-row pages without changing dashboard aggregates or trace persistence.
- `verdict-import` now normalizes existing OTLP/HTTP JSON or protobuf,
  Langfuse v2, LangSmith, Datadog LLM Observability, Phoenix, Opik, MLflow
  2.x/3.x, and bounded text-only voice exports into the existing Verdict
  `Trace` storage contract. File imports accept JSON/JSONL/NDJSON, hosted API
  reads require bounded time windows, and the OTLP listener is loopback-only.
- Deterministic adapter/tenant/source-scoped IDs make retries idempotent without
  storing raw vendor envelopes. Imported content uses an allowlist and the
  existing storage redaction boundary; missing optional metrics remain absent.
- Synthetic source-shaped fixtures and an 80-trace end-to-end generator exercise
  import, SQLite persistence, clustering, judging, drift, and dashboard reads.

## [0.1.0a12] - 2026-08-24

### Fixed

- Trace Explorer now reserves its bounded newest-first sample for application
  traces, so newer judge telemetry cannot hide captured prompts and responses.
  Judge-call telemetry remains included in aggregate cost and store totals.

## [0.1.0a11] - 2026-08-24

### Fixed

- `verdict-pipeline --capture-judge-telemetry` now shuts down through the core
  client API, so successful jobs return their real exit status instead of
  failing after results have been persisted.

## [0.1.0a10] - 2026-08-24

### Fixed

- Mounted dashboards now project Overview, Trace Explorer, cluster pass-rate
  data, and drift labels from the host-authorized active registry instead of
  showing stale or empty legacy `Trace.cluster_id` values. Standalone and legacy
  stores keep their existing trace-cluster behavior.

## [0.1.0a9] - 2026-08-23

### Fixed

- Trace Explorer now shows the bounded 30 newest traces with deterministic ties,
  recorded UTC timestamps, relative age, provider and content-state filters,
  complete store totals, and distinct metadata-only, empty, partial, failed, and
  judged states.
- Dashboard drift and judge views distinguish no completed run, evaluator
  selection, a completed zero-signal run, and a completed signaling run. The
  displayed default-window counts are labeled global content availability rather
  than statistical readiness; the pipeline still decides judged sufficiency for
  each eligible cluster and rubric dimension.
- Completed drift runs remain selectable by a bounded incomplete evaluator
  fingerprint when normal retention has removed the last defining judgment.
  Missing provider, model, and rubric details are not reconstructed.

## [0.1.0a8] - 2026-08-23

### Added

- A bounded tenant/version cluster registry with supported exact-key `explicit`
  clustering, stable cluster identities and labels, immutable previews,
  assignment/validation/activation/rollback commands, additive SQLite and
  PostgreSQL migrations, and an upgrade normalization workflow. Automatic
  `semantic` and `hybrid` clustering remain explicitly experimental after the
  frozen evaluation missed its preregistered fragmentation gate.
- A bounded Registry dashboard view for active and preview versions, stable
  labels, frozen algorithm/selector/model definitions, representative redacted
  prompts, provider/model mix, membership explanations, terminal reasons,
  coverage, readiness estimates, and fragmentation warnings. Mounted hosts own
  tenant authorization and mutations through the existing Operations adapter.
- The version-matched `verdict-instrument-app` skill now discovers the complete
  released provider surface and guides operators through registry normalization,
  supported explicit clustering, activation, inspection, and rollback.

### Fixed

- Anthropic `messages.stream(...)` is captured for synchronous and asynchronous
  event iteration, `text_stream`, `until_done`, `get_final_message`, and
  `get_final_text`. Split streaming usage updates are merged field by field;
  complete, partial, and error boundaries finalize exactly once. Both Anthropic
  resource layouts in the declared `anthropic>=0.30` range are supported and
  exercised in CI. Lazy helpers bind routing at each manager entry, preserve
  one-shot message iterables, do not buffer content when capture is disabled,
  and preserve captured empty text distinctly from unavailable content.
- The live capture gate now exercises Anthropic's stream helper, requires
  exactly one new trace per entry point, names the providers and entry points it
  verified, and exits nonzero when any requested provider could not run.
- OpenAI Responses calls are captured for synchronous and asynchronous
  `create`, `parse`, and new/existing-response stream helpers.
  Complete, incomplete, failed, cancelled, queued, in-progress, partial-close,
  application-error, provider-error, and cancellation boundaries retain their
  status and persist exactly once; an owned post-request-hook native HTTP
  transport (`httpx` or current `httpx2` SDK layouts)
  marker prevents local validation, nested same-client requests, request-hook
  failures, or cancellation-shaped traversal failures from creating false
  provider traces. Capture reads allowlisted fields from serialized outbound
  JSON, preserving SDK mapping/list semantics, actual `extra_body` precedence,
  aliases, and the wire-time mutable snapshot. With content capture disabled,
  only serialized scalar metadata is retained at that boundary. Nested helper reuse closes both
  traces, stale helpers stay
  inactive after shutdown, captured content is recursively redacted, empty
  captured content remains distinct from unavailable content, and disabled
  capture retains no response text. The Responses resource is
  feature-detected so the declared OpenAI minimum continues to capture Chat
  Completions. The declared minimum is OpenAI 1.56.2, whose ordinary default
  client is exercised separately without constraining the Google extra's HTTPX.
  Partial streams retain done-event-only output text and refusal content; an
  authoritative done value replaces any observed suffix deltas without
  duplicating normal complete delta sequences.
  The `responses.with_streaming_response` raw-response manager and experimental
  `client.beta.responses` multi-agent resource remain outside this bounded
  support surface.
- The live capture gate now names and verifies the OpenAI Responses entry points
  it actually exercises, including the helper error boundary.
- Trace Explorer distinguishes captured empty prompts and responses from traces
  whose content capture was disabled.

### Security

- Repository, container, cloud-upload, and artifact gates now reject plaintext
  `.env*`, `*.env*`, `*.envrc*`, and `.direnv` fallbacks. The checked-in example
  is a variable-name reference only; runtime keys should be injected from a
  managed secret store or OS credential manager. The alignment-sweep wrapper
  no longer sources a repository-root `.env` fallback.
- IPv6 redaction now separates validated addresses from trailing non-address
  text in message and host/port shapes, preventing complete or partial address
  fragments from crossing storage, export, dashboard API, and UI payload
  boundaries.

## [0.1.0a7] - 2026-08-21

### Fixed

- Trace Explorer now includes metadata-only traces and explicitly says when
  prompt and response content was not captured.
- The live provider comparison shows a regression badge only when the selected
  completed drift run attributes a persisted regression to that provider; it no
  longer labels Anthropic sample data as a live Haiku regression.

## [0.1.0a6] - 2026-08-20

### Added

- Optional same-origin Operations dashboard integration for authenticated host
  applications. Standalone dashboards remain unchanged unless the host passes
  `operations_url=` to `verdict.dashboard.create_app()`.
- Bounded process-local capture overhead, adapter-failure, and buffered-writer
  queue telemetry on `VerdictClient.runtime_metrics`.
- Task-local workload provenance via `set_context(workload=...)` and
  `workload_context(...)`, with dashboard cost attribution for `agent`, `judge`,
  and unclassified traces.
- Opt-in `verdict-pipeline --capture-judge-telemetry`; evaluator traces are
  excluded from later target-workload drift analysis.
- A secret-safe agent-skill environment inspector that distinguishes fresh
  installs, synchronized `0.1.0a5` upgrades, current installs, mixed-package
  repairs, editable installs, and the unrelated `verdict` distribution.

### Changed

- `Judge.judge()` temporarily marks its provider call as the `judge` workload
  and restores any prior caller workload on success or failure.
- Buffered storage exposes aggregate queue/write counters without payloads or
  exception text.
- The instrumentation skill preserves an existing SQLite or PostgreSQL backend
  by default, requires approval before package changes, and no longer requires
  the obsolete historical source-checkout verifier.

## [0.1.0a5] - 2026-08-20

### Added

- A portable `verdict-instrument-app` coding-agent skill for discovering
  supported customer call paths, planning a consented POC, verifying capture
  through storage, gating clustering and judge spend, and handing off bounded
  dashboard and scheduling instructions.
- An installable, mountable Verdict dashboard with read-only SQLite and
  PostgreSQL backends.
- Installed `verdict-pipeline` and `verdict-probes` operator commands.

### Changed

- Live dashboards start empty and never substitute synthetic metrics while a
  store request is pending or failed.
- The historical `ui/server.py --db ...` entry point remains a compatibility
  wrapper; `scripts/run_drift_pipeline.py` and `scripts/run_probes.py` remain
  source wrappers after installing the workspace packages.
- Dashboard storage auto-discovery checks the current working directory; set
  `VERDICT_STORAGE` or pass `--storage` when launching elsewhere.

## [0.1.0a4] - 2026-08-18

### Added

- Versioned evaluator identities, atomic drift-run snapshots, judge-health
  gating, probe artifact method versions, and bounded dashboard evidence views.
- Explicit pairwise execution status so invalid output and provider errors are
  not reported as genuine ties.
- A bounded customer POC profile naming supported provider entry points and
  required persistence/privacy settings.

### Changed

- Evaluator-specific judgments and signals remain isolated throughout the
  pipeline and dashboard.
- `UNCLEAR` results stay outside PASS/FAIL denominators while retaining their
  own coverage signal.
- Provider scalar metadata is normalized before storage, and persistence
  failures emit a bounded warning without replacing the application result.
- Eval now requires `cognifity-verdict>=0.1.0a4`; Inspect requires
  `cognifity-verdict-eval>=0.1.0a4` to prevent mixed alpha installations.

### Fixed

- Valid fenced judge JSON no longer becomes `UNCLEAR` when reasoning contains
  Markdown fences, braces, quotes, or escapes.
- Provider SDK unset sentinels no longer make otherwise valid trace writes fail.
- Sentence-final IPv6 addresses are redacted without consuming punctuation,
  and adversarial IPv6 candidates no longer trigger quadratic matching work.
- Invalid pairwise outcomes fail closed instead of silently becoming ties.
- Dashboard response bounds, evaluator focus, and generated assets now remain
  consistent under large or mixed datasets.
- Unknown Opus pricing aliases no longer receive an incorrect catch-all rate.

### Security

- Redaction traversal and candidate matching have explicit work bounds.
- Bounded, redacted content capture is on by default; deployments that cannot
  retain content must explicitly select metadata-only capture. Redaction remains
  best-effort rather than a compliance control.

[Unreleased]: https://github.com/cognifityai/verdict/compare/v0.1.0b6...HEAD
[0.1.0b6]: https://github.com/cognifityai/verdict/compare/v0.1.0b5...v0.1.0b6
[0.1.0b5]: https://github.com/cognifityai/verdict/compare/v0.1.0b4...v0.1.0b5
[0.1.0b4]: https://github.com/cognifityai/verdict/compare/v0.1.0b3...v0.1.0b4
[0.1.0b3]: https://github.com/cognifityai/verdict/compare/v0.1.0b2...v0.1.0b3
[0.1.0b2]: https://github.com/cognifityai/verdict/compare/v0.1.0b1...v0.1.0b2
[0.1.0b1]: https://github.com/cognifityai/verdict/compare/v0.1.0a23...v0.1.0b1
[0.1.0a23]: https://github.com/cognifityai/verdict/compare/v0.1.0a22...v0.1.0a23
[0.1.0a22]: https://github.com/cognifityai/verdict/compare/v0.1.0a21...v0.1.0a22
[0.1.0a21]: https://github.com/cognifityai/verdict/compare/v0.1.0a20...v0.1.0a21
[0.1.0a20]: https://github.com/cognifityai/verdict/compare/v0.1.0a19...v0.1.0a20
[0.1.0a19]: https://github.com/cognifityai/verdict/compare/v0.1.0a18...v0.1.0a19
[0.1.0a18]: https://github.com/cognifityai/verdict/compare/v0.1.0a17...v0.1.0a18
[0.1.0a17]: https://github.com/cognifityai/verdict/compare/v0.1.0a16...v0.1.0a17
[0.1.0a16]: https://github.com/cognifityai/verdict/compare/v0.1.0a15...v0.1.0a16
[0.1.0a15]: https://github.com/cognifityai/verdict/compare/v0.1.0a14...v0.1.0a15
[0.1.0a14]: https://github.com/cognifityai/verdict/compare/v0.1.0a13...v0.1.0a14
[0.1.0a13]: https://github.com/cognifityai/verdict/compare/v0.1.0a12...v0.1.0a13
[0.1.0a12]: https://github.com/cognifityai/verdict/compare/v0.1.0a11...v0.1.0a12
[0.1.0a11]: https://github.com/cognifityai/verdict/compare/v0.1.0a10...v0.1.0a11
[0.1.0a10]: https://github.com/cognifityai/verdict/compare/v0.1.0a9...v0.1.0a10
[0.1.0a9]: https://github.com/cognifityai/verdict/compare/v0.1.0a8...v0.1.0a9
[0.1.0a8]: https://github.com/cognifityai/verdict/compare/v0.1.0a7...v0.1.0a8
[0.1.0a7]: https://github.com/cognifityai/verdict/compare/v0.1.0a6...v0.1.0a7
[0.1.0a6]: https://github.com/cognifityai/verdict/compare/v0.1.0a5...v0.1.0a6
[0.1.0a5]: https://github.com/cognifityai/verdict/compare/v0.1.0a4...v0.1.0a5
[0.1.0a4]: https://github.com/cognifityai/verdict/compare/v0.1.0a3...v0.1.0a4
