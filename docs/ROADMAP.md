# Current status and research decision roadmap

> Historical snapshot / 過去の記録。最新状況: [2026-12-03](MAHJAX_RESEARCH_20261203.md).

**Cutoff:** 2026-11-17. The last primary source reviewed for this publication is the critical past/present/future assessment dated Nov 17.

## Current research state

- S24 complete, no candidate.
- FS3 full-body native Q continuation showed severe regression.
- FS5/FS6 mitigated regression without demonstrating a stronger-than-initial model.
- FS7C all-root rank-policy development evaluation complete; mean change small, interval crosses zero; no candidate.
- FS8 first-epoch frozen auxiliary baseline variance diagnostic favorable.
- FS8B targeted real update and checkpoint recovery checks passed.
- **FS9 source and proposal prepared but no full learning/evaluation execution approved or performed.**

## Most recent critical assessment

The Nov 17 review recommended **not to launch FS9 immediately**, even though its fixed-aux hypothesis was worth testing. Before further GPU allocation:

1. **Fix time accounting:** separate one-time archive/replay checks from repeated training batches. Include one-off cost once, not for every future batch.
2. **Fix admission control:** distinguish pre-allocation checks from the actual GPU-relative budget; do not create an effectively unachievable entry condition.
3. **Define decision strength first:** preregister a meaningful minimum performance difference, how much uncertainty is tolerable, and what the result would change. A tiny shared 16-block developmental comparison may not be sensitive to small improvement.
4. **Measure the right policy:** compare sampled training policy with greedy evaluation policy appropriately, without simultaneously changing baseline, sampling, evaluation and opponents.
5. **Keep holdout sealed:** no look-ahead to pick the most flattering model or root.

The review did **not** approve the proposed extension from 100 to 104 CU. Do not treat a previously recorded provider balance or project-level historical permission as an automatic authorization for this revised study.

## Scientific decision tree

| Possible result | Decision |
| --- | --- |
| Improvement over both initial and corresponding zero-baseline control, with predeclared practical threshold | Freeze candidate, then request separate independent unseen holdout evaluation |
| Better than zero baseline, but initial not beaten | Engineering benefit, **not** a stronger model; stop automatic scaling |
| Confidence interval narrow enough to reject useful improvement under fixed constraints | Stop this particular baseline experiment |
| Difference indistinguishable from zero with broad interval | Mark **inconclusive**, compute full cost/information value before any extension |
| Clear regression | Do not adopt; do not extend unchanged |
| Invalid model state, replay mismatch or safety/cost violation | Engineering stop, preserve evidence, no scientific conclusion |

No arbitrary "train until stronger" loop. Learning and choosing a model requires separate frozen training/development/holdout controls.

## Longer-term work, not scheduled guarantees

- Validated improvement against independent frozen external opponents and novel wall seeds.
- Better training objective/credit assignment if fixed baseline remains insufficient.
- Event-driven opponent prediction memory and conditional plans, calibrated against future public evidence.
- Full turn response under the **1.5-second** target with p95/p99 tracking and legality fallback.
- Smaller efficient policies if they preserve objectively measured strength.
- Explainable and verifiable action evidence without pretending prose is a faithful hidden reasoning trace.

Engineering autonomy can help with setup, auditing, failed-run diagnosis, tooling and bounded experimentation. Claiming world-class performance remains a *scientific* hurdle.
