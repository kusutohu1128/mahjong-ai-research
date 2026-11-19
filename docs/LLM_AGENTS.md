# Hosted-model mahjong decision experiments

This track is **separate** from training the 202M student or fine-tuning a Mortal checkpoint. Jev and GPT-6 Luna are called through hosted APIs to choose among the **real legal actions**. No gradient updates or local model-weight training take place here.

## Policies and representations

The environment owns legality and public-state projection. Hosted policy calls receive the active player's observation, public discards/calls, visible score/round context, and a bounded list of legal candidates. They must not receive hidden opponent hands, the upcoming wall, model peer predictions or random seed. Red-five physical actions, riichi declaration/discard timing, and chi/pon/call consumption are deliberately differentiated where required.

Fail closed on malformed API responses, over-budget calls or impossible choices. The default mock policy is **not** the hosted model and makes no strength claim.

## Small real API comparison

The saved 2026-11-15 report summarizes paired 2-seed × 4-seat **eight East-game** comparisons against Mortal V4 opponents, with no wins recorded in any compared policy:

| Policy | Mean rank | Mean ending points | Deal-ins | API requests |
| --- | ---: | ---: | ---: | ---: |
| Jev, neutral instructions | 3.500 | 8,537.5 | 14 | 604 |
| Jev, general mahjong instructions | 3.875 | 10,550.0 | 9 | 596 |
| Luna solo | 3.875 | 10,225.0 | 14 | 806 |
| Luna with specialist roles | 3.500 | 10,612.5 | 11 | 1,880 |

These are small exploratory comparisons. Different opponents' decisions can cause different subsequent games even when starting seeds match. Eight games do **not** determine skill superiority; requests, cost and time also matter.

## 100-perspective council

A prototype instantiates **100 perspectives across 10 committees**. Each independent perspective gets the same public state and candidate set but not others' votes. Representatives, contested-decision challenges, diagnostics and an arbiter can reconcile disagreements. A no-reconciliation plurality version serves as an ablation.

This is a system of many calls to the **same hosted model**, not 100 separately trained AI models. It can require hundreds of requests and tens of seconds for a complex decision, far beyond the 1.5s target for the trained in-game policy.

## Rule-knowledge assessment

Two fixed 100-question multiple-choice forms assess dora/tile fundamentals, yaku, shanten, safe-tile identification and combined conditions:

| Trial | Correct answers / 100 |
| --- | ---: |
| Form A, without explanations | **69** |
| Form B, without explanations | **62** |
| Form B, selected rule context supplied | **71** |

The last trial reused Form B questions, so repeated exposure and context are confounded. Re-running the same B ordering produced identical answers in the documented test, but rotating option order reduced correctness to **59/100** and preserved only **58/100** original answer contents. This demonstrates option-order sensitivity in the tested regime, not general rule incompetence or an estimate of full-game win rate.

## What the source includes

- `jev_agent/arena.py`: arena and basic policy comparisons.
- `jev_agent/duel.py` and `jev_agent/openai_decisions.py`: hosted-policy evaluation branches.
- `jev_agent/council.py`: 100-perspective decision council.
- `jev_agent/knowledge_exam.py`, `knowledge_eval.py`: rule quiz.
- `jev_agent/tests/`: deterministic tests and input guards.

**Security:** clients are live opt-in, inspect credentials from the local environment or a local restricted file, and enforce per-process budgets. This repository ships **no credentials**, no successful API session tokens, and no raw user/private inputs. Check each provider's current pricing and API terms before running live experiments.
