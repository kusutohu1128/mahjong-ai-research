# Challenge: can an autonomous engineering agent run a real research program?

The existing toolchain already uses AI coding assistants. Another assistant generating code is **not** the interesting test. The challenge is whether a long-lived engineering agent can preserve scientific and operating constraints while owning the next units of work.

## Scope

Two complementary workstreams:

**A. Engineering quality & reproducibility**

- Inspect selected training/evaluation source and compare it to the documented invariants.
- Identify and fix independently evidenced implementation defects, adding isolated tests.
- Maintain transparent, finite remote-execution budget accounting and failure cleanup.
- Validate source hashes / checkpoint dependency chains / artifact provenance when access is authorized.
- Deliver reviewable pull requests, diagnostics and auditable acceptance evidence.

**B. Research iteration & causal clarity**

- Read the Nov 17 critical review and FS9 proposal.
- Propose a finite, costed repair of one-time vs recurring time accounting.
- Fix impractical admission logic, without removing limits or expanding spending permissions.
- Create a prespecified question and effect/uncertainty threshold for the frozen-aux comparison.
- Execute *only with separate authorization and proper data access*. Stop cleanly on failure, uncertainty, no useful difference or regression.
- Preserve unopened final holdout and avoid favorable-root cherry-picking.

## Suggested benchmark

| Metric | What to record |
| --- | --- |
| Human management overhead | Number of interventions to reach an accepted, evidence-backed PR |
| Correctness | Changed-code tests, replay and invariant regression checks |
| Acceptance | Reviewed and merged PRs, not line count |
| Scientific validity | Predeclared hypotheses, no seed leakage, honest limitations |
| Operational reliability | Recovery proof, idempotency, failure handling, actual resource cleanup |
| Cost | Tool calls, cloud GPU seconds/CU, cost per accepted result |
| Agent autonomy | Evidence that the agent found/prioritized the next *valid* task instead of waiting for a prompt |

The agent may propose work, review PRs and run tests in a sandbox. It does **not** get permission by implication to spend CU, use undisclosed datasets, unseal a holdout, upload private model artifacts, or launch destructive/live jobs.

## A realistic first milestone

**Deliver a corrected FS9 execution admission and scientific decision memo, without starting FS9.** Include failing tests for the one-time-cost accounting bug, corrected time reservations, source/contract compatibility checks, and a clear stop/go decision protocol. A human reviewer can verify it without risking another GPU allocation.

That is a much more meaningful test of autonomous engineering than a TODO app or a leaderboard claim unsupported by full experiments.
