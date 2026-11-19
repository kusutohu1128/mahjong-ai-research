# Research operations, reliability and costs

This project builds not only AI policies but a bounded, reproducible experimental operating environment.

## Compute and orchestration

- Local development machine is used for source, small checks and controls. Colab L4 GPU instances execute large-scale training/evaluation in the documented studies.
- Long-running studies had explicit owners, finite wall/GPU budgets, separate failure costs, allocation health checks and checkpoint read-back before promotion.
- Some jobs use four concurrent table simulations per owned GPU VM rather than uncontrolled overlapping GPU workers.
- A/B roots and frozen evaluation seeds are declared ahead of time; retries, recovery attempts and separate runs are accounted for without double counting.

## Storage and failure recovery

- Checkpoints in relevant studies preserve model slices, optimizer states, RNG and progress, and carry immutable dependency manifests.
- Selected tests verified exact next-batch continuation after restore, including one **separate L4 VM** test for a specific saved state.
- Original compressed traces and hash manifests are held in private Drive-backed archives; an independent native replay checks legal actions and game-end scores.
- A later storage audit recorded **84 remote backup shards** and a controlled local cleanup freeing about **178.09 GiB** after backup re-verification. This is an operations result, not a training improvement. The remote archives themselves are **not published**.

## Budget distinction

Documentation distinguishes:
1. Provider-account balance.
2. Explicit project authorization and its CU/GPU-second envelope.
3. Safety-side estimated consumption including failures.
4. Final observed per-run termination and cleanup costs.
5. Storage reservation and physical bytes used.

In one recorded envelope, the original study authorization was **100 Colab compute units**, **42 GiB** of scoped storage, with further internal GPU-second ceilings. Official account credit remaining was larger than the study's permission to spend; this does **not** authorize automatically raising experiment budgets.

FS9 proposed a larger study, but the Nov 17 critical review rejected the claim that only a trivial additional allocation needed approval: cost modeling and decision criteria required rework first.

## Engineering failures explicitly retained

Examples include interrupted Colab allocation, a model optimizer-state alias during restart tests, a stale worker-entry check, too-tight storage estimate, and a run-registry mismatch. Failures are not erased to make expense or reliability reports look better. A clean audit is meaningful only for the exact code/scope verified.

## Operational deliverables an autonomous agent could own

- Verify that every worker has exactly one owner, a finite budget and a cleanup plan.
- Inspect and fix one run's code/infrastructure failure without changing scientific hypotheses.
- Produce an auditable experiment receipt connecting seed/spec/source/model/actual cost/trace.
- Preserve failure artifacts and report incomplete results explicitly.
- Review cost accuracy before taking GPU allocation.

Never infer new permission for spend, new dataset access, or altered holdout policy from documentation alone.
