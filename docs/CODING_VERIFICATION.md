# Verify a coding task

Open **Investigation → Runs**, expand a turn and choose **Verify this coding task**.
The recorded response describes what the agent claimed. A conversation judgment
is optional interpretation. Only a new execution of reviewed checks on the
registered result supplies coding evidence. No judge or coding agent runs as a
side effect of verification.

## Register a trusted local attempt

1. Keep the actual result directory and, if known, an independent copy of the
   starting directory from the same task. Record their digests **at capture
   time**. The host operator attests that these artifacts belong to this
   turn. There is no automatic provenance check against an agent's filesystem.
   If the original artifacts are missing, leave the task unverified. Never
   substitute a later checkout for a historical result.
2. Write independent Python check scripts outside both directories. A small
   check for a trusted Python project with a function in `answer.py` follows.

   ```python
   import json
   import runpy

   try:
       answer = runpy.run_path("answer.py")["answer"]
       ok = answer() == 4
   except ModuleNotFoundError:
       print(json.dumps({"status": "error", "diagnostic": "Install the required dependency."}))
   except (FileNotFoundError, KeyError, SyntaxError):
       print(json.dumps({"status": "fail", "executed": 1, "diagnostic": "Missing or invalid implementation."}))
   else:
       print(json.dumps({"status": "pass" if ok else "fail", "executed": 1,
                         "diagnostic": "Checked the expected return value."}))
   ```

3. Run these commands with the core package installed. Each prints one
   SHA-256 digest and executes no project code.

   ```sh
   python -m verdict.dashboard.coding_checks ./base
   python -m verdict.dashboard.coding_checks ./result
   python -m verdict.dashboard.coding_checks ./checks/answer.py
   ```

4. Copy the source fingerprint shown for the unlinked turn. Create a local
   JSON file **outside the project**, readable by the dashboard host. Replace
   the sample identifiers, absolute paths and digest placeholders. The
   default local tenant is `__verdict_local__`. Use the exact tenant, run ID
   and turn ID of the selected capture. The host controls this file and all
   checks. Set `base` to null if unavailable.

   ```json
   {
     "version": "answer-v1",
     "environment": "python-deps-v1",
     "timeoutSeconds": 10,
     "checks": [
       {"id": "answer", "kind": "acceptance", "criterion": "answer() returns four",
        "script": "/checks/answer.py", "digest": "<script digest>"}
     ],
     "attempts": [
       {"id": "first", "tenant": "__verdict_local__", "runId": "run-1", "turnId": "turn-1",
        "sourceFingerprint": "<source fingerprint>",
        "base": {"path": "/artifacts/base", "digest": "<base digest>"},
        "result": {"path": "/artifacts/result", "digest": "<result digest>"}}
     ]
   }
   ```

5. Set `VERDICT_CODING_CHECKS` to this file's absolute path in the dashboard
   environment. Start the dashboard on the selected store. Refresh the task,
   choose an attempt and checks, review the digest, exclusions, changes and
   environment, then explicitly approve **Run checks and save report**.
   Reopen the report from **Evaluate → Saved Cases**. A new preview gives
   a new trial. Repeating a confirmed request returns its saved report.
   **Cancel verification** closes the request. The host stops the active
   process group when it observes the disconnect. If saving already won
   the race, the single saved report remains in history. Refresh Saved Cases
   before retrying an interrupted request.

A host adapter for another coding agent can emit additional `attempts` entries
from separately captured, explicitly reviewed runs. Use a unique attempt ID,
pin each artifact, reuse the same base and criteria, and change the environment
label whenever toolchain or dependencies change. No provider calls, automatic
replay or transcript-supplied commands are involved. Only include checks
applicable to the registered tasks. Use one to eight checks of kind
`acceptance` or `regression`, with unique IDs. The timeout is 1–30 seconds
per script per snapshot. Keep the reviewed files and interpreter available
for reproduction. The store retains identities, results and bounded excerpts,
not source trees or executable scripts.

## Execution boundary and adapter results

**Only run trusted local repositories and trusted checks.** Each check starts
in a fresh temporary copy using the host Python interpreter with `-I -B`.
It has a temporary home and temporary directory, a system search path and a
fixed locale. Provider credentials are not inherited. The worker has the
host user's filesystem and network access. Process-group cleanup on exit,
cancellation and timeout cannot contain deliberately detached processes.
This is not a security sandbox. Restrict dashboard access to trusted users.

Snapshots include regular files, relative names, directories and executable
bits, including dirty, untracked and ignored files. Only the root `.git` entry
is excluded. Use plain directories of up to 4,096 entries and 32 MiB.
Links, special files, nested repositories and unsupported paths are rejected.
Ownership, timestamps, ACLs, Git metadata and other host state are outside
this contract. Do not use this adapter if those affect the checks.

Scripts are limited to 64 KiB. They run from the snapshot root, receive no
transcript, and must exit zero and print exactly one UTF-8 JSON object within
8 KiB. Emit `status` of `pass`, `fail`, `unavailable` or `error`. Include
positive integer `executed` for a decisive result, optional nonnegative
`skipped`, and optional short `diagnostic`. No executed assertions, or
skips in an otherwise passing check, leave coverage unverified. Use
`fail` for a verified assertion or build failure, `unavailable` for absent
evidence and `error` for missing dependencies or infrastructure. Invalid
output, nonzero adapter exit and timeout remain errors. Do not put source
code or secrets in diagnostics. Redaction is best effort. The host is
responsible for the adapter's assertions and coverage. The file-change
warning is heuristic. Inspect the full diff for weaker tests or unrelated
changes even if no warning appears.

## Read and compare evidence

The report preserves the reviewed task and versioned protected checks as
an immutable coding case, together with base, result, environment, event
times, verification time and per-check evidence. A failing acceptance
check remains failed even if a conversation judge says PASS. A failing
regression check that passed on base is a new regression. Two failures
indicate a pre-existing failure on that check. Absent base evidence prevents
attribution. Passing selected checks leaves other requirements unverified.

In **Saved Cases**, mark one to three reports per side and choose **Compare
saved attempts**. Both sides need current captured evidence, the same task,
known starting digest, protected check set, version and environment. Disagreement
within a side, missing evidence and errors make that check unverified.
The history shows the most recent 40 reports and 20 comparisons. Each
comparison links its individual trials, even after they leave the recent
reports list. On reload, Verdict checks the summary and measurements against
the saved trials. Missing or inconsistent records are withheld. This detects
inconsistency, but cannot authenticate a database controlled by an attacker.
Comparable elapsed times are source turn durations. Costs are list-price estimates where usage and model evidence
support them. These are shown only with comparable bases and passing outcomes.
Comparisons are descriptive. Statistical inference for paired attempts needs
a separately reviewed paired method. Prospective Fisher monitoring remains
limited to genuine model-call traces.

## Local API

Use the dashboard's existing tenant and setup authorization. POST JSON under
`/api/experiments/coding` with `X-Verdict-Setup`. The `task` endpoint accepts
`runId` and `turnId` and returns the source fingerprint and host-approved
choices. POST the same two fields plus `attemptId` and an array of `checkIds`
to `preview`. POST those four fields plus the returned `requestId` and
`planFingerprint` and boolean `confirmExecution: true` to `run`.
GET `/api/experiments/coding/reports/{reportId}` for the saved report and
current source status. POST arrays of distinct report IDs in `baseline`
and `candidate` to `compare`. GET `/api/experiments` for recent
`codingReports` and `codingComparisons`. Keep this API local.

## Offline calibration

Run `python scripts/verify_coding_alignment.py references.jsonl predictions.jsonl`
from the repository with Verdict installed. It makes no provider calls.
Freeze one check set and evaluator, select independent tasks before tuning,
and reserve a disjoint held-out set. Have independent reviewers label the
evidence without seeing model predictions. Include missing results in the
reference file. Use `labelSource` of `independent` only with that provenance.
Synthetic fixtures must use `synthetic`. The tool validates file structure
and disjoint IDs. It cannot certify independence.

Both files use one JSON object per task with the same `taskId`,
`taskFingerprint`, `evidenceFingerprint` and `checkFingerprint`. Use stable
task IDs, SHA-256 of the canonical task request, the report evidence digest
and its check-set digest. All fingerprints are lowercase hex SHA-256.
References also have `split` (`development` or `held_out`), `labelSource`
and a `labels` object mapping criterion names to PASS or FAIL. Predictions
add `evaluatorFingerprint` and a `predictions` map of PASS, FAIL, UNCLEAR,
MISSING or ERROR per criterion. Omitted predictions count as missing.
Use one observation per task and one evaluator and check set per invocation.

Read the two splits separately. Each criterion shows its confusion counts,
abstentions, errors, missing evidence and sample sizes. Agreement and error rates
use evaluable predictions only. Coverage includes all reference rows for that
criterion. Rates use 95% Wilson intervals. Gwet AC1 uses a seeded 2,000-resample
95% bootstrap interval and is withheld when both reference classes are not
represented among decisive pairs. Empty rates and undefined agreement are null.
Live judge validation requires separate egress and spending approval, a
frozen evaluator and independently labeled held-out evidence. Synthetic
checks cannot establish model accuracy.
