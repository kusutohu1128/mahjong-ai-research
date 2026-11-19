# Research document index and lineage

This map locates major evidence and clarifies **when** each state applied. Files marked "private archive" are documented here but **not distributed**; this avoids exposing storage IDs, private notebook outputs or raw experimental logs.

## Initial research (October 2026)

| Source name | Role | Public material |
| --- | --- | --- |
| `event-driven-memory-design-20261026.md` | Full event-memory and opponent prediction concept, 1.5s target | [Dated source](archive/docs__event-driven-memory-design-20261026.md) / [architecture](ARCHITECTURE.md) |
| `transformer-v1-implementation-20261026.md` | Implementation details and early checks | [Dated source](archive/docs__transformer-v1-implementation-20261026.md) |
| `scaling-v2-comparison-20261026.md` | Model size comparison, token/memory scheme | [Dated source](archive/docs__scaling-v2-comparison-20261026.md) |
| `training-v4-first-distillation-20261026.md` | Mortal teacher imitation, early outcomes | [Dated source](archive/docs__training-v4-first-distillation-20261026.md) |
| `training-v5-half-dagger-20261026.md` | Student-visited state aggregation and shared comparison | [Dated source](archive/docs__training-v5-half-dagger-20261026.md) |
| `research/heuristic_league/RESULT.md` | Frozen heuristic-vs-model hybrid evaluation | [Dated source](archive/research__heuristic_league__RESULT.md) |
| `research/independent_league/RESULT.md` | Fresh-seed three-opponent follow-up | [Dated source](archive/research__independent_league__RESULT.md) |
| `research/value_baseline/FULL_GAME_RESULT.md` | Baseline pilot outcome | [Dated source](archive/research__value_baseline__FULL_GAME_RESULT.md) |

## Self-play refinement and new baseline (November 2026)

| Source name in private archive | Finding / role | Consolidated public location |
| --- | --- | --- |
| `MAHJONG_RESEARCH_PLAN_20261103.md` | Scientific criteria, fixed seeds, staged learning and decision branches | [Roadmap](ROADMAP.md), [reproducibility](REPRODUCIBILITY.md) |
| `AI_PROGRESS_REPORT_20261115.md` | Whole-project progress snapshot **before** S24 completion | [Overview](OVERVIEW_JA.md), [results](RESULTS.md) |
| `S24_FINAL_RESULT_20261116.md` | Six roots completed; no accepted model | [Results](RESULTS.md) |
| `FS3_FINAL_RESULT_20261116.md` | 512-step native Q continuation caused major rank regression | [Results](RESULTS.md), [failure analysis](FAILURE_ANALYSIS.md) |
| `FS4_FINAL_DIAGNOSIS_20261116.md` | Trace, model, target and representation investigation | [Failure analysis](FAILURE_ANALYSIS.md) |
| `FS5_FINAL_RESULT_20261116.md` | Freeze body to reduce the regression | [Results](RESULTS.md) |
| `FS6_FINAL_RESULT_20261116.md` | Lower body LR variant, initial still not beaten | [Results](RESULTS.md) |
| `FS7C_FINAL_RESULT_20261117.md` | Rank-policy three-root comparison complete, none selected | [Results](RESULTS.md) |
| `FS8_FINAL_DIAGNOSTIC_RESULT_20261117.md` | Frozen aux variance mechanism | [Results](RESULTS.md) |
| `FS8B_FINAL_UPDATE_VERIFICATION_20261117.md` | Real update / checkpoint readback / bounded recovery | [Operations](OPERATIONS.md) |
| `FS9_FIXED_AUX_FULL_STUDY_PREPARATION_20261117.md` | Proposed full test, not authorized/executed | [Roadmap](ROADMAP.md) |
| `CRITICAL_REVIEW_PAST_PRESENT_FUTURE_20261117.md` | Most recent critical review; FS9 returned to redesign | [Roadmap](ROADMAP.md), [failure analysis](FAILURE_ANALYSIS.md) |

## LLM-assisted agent and application work (November 2026)

| Source | Role | Public link |
| --- | --- | --- |
| `jev_agent/COUNCIL_README.md` | 100 perspectives, committees, arbitration, bounded API calls | [Original note](archive/jev_agent__COUNCIL_README.md), [overview](LLM_AGENTS.md) |
| `jev_agent/KNOWLEDGE_EXAM_README.md` | 100-question forms, option-order and rule-context experiments | [Original note](archive/jev_agent__KNOWLEDGE_EXAM_README.md) |
| `jev_agent/COUNCIL_DESIGN_REVIEW.md` | Detailed risks: position bias, action legality, runtime and costs | [LLM overview](LLM_AGENTS.md) |
| `browser_game/` | Local playable Mortal-opponent table with replay support | [Browser game](BROWSER_GAME.md), [source](../browser_game/) |

## Practical reading order for engineering review

1. `ARCHITECTURE.md` to separate model lineages.
2. `RESULTS.md` to understand what was actually measured.
3. `FAILURE_ANALYSIS.md` to see why further compute is not automatically the answer.
4. `ROADMAP.md` to identify the latest decision, not an obsolete runbook.
5. `REPRODUCIBILITY.md` and `OPERATIONS.md` to understand repeatability, failed attempts and safety boundaries.
6. `AUTONOMOUS_ENGINEERING_CHALLENGE.md` for the next useful independently reviewable engineering task.

The public materials retain the source's dates and study identifiers while omitting many raw run-specific logs. An internal study label such as FS9 or S24 is a **phase identifier**, not a benchmark grade.
