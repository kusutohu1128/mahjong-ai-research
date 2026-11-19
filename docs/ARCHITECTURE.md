# Architecture and model evolution

## Model families and why they differ

| Family | Approximate size | Purpose | Important caveat |
| --- | ---: | --- | --- |
| Initial CNN | small | Proof of concept for policy/value, teacher bootstrap and local play | Initial baseline only, not strong |
| Memory Transformer tiny | 2,781,793 parameters | Event-conditioned memory prototype | Experimental and not a language model |
| Memory Transformer medium | 31,823,649 parameters | Scaling benchmark | Width/depth differ along with size |
| Memory Transformer large | 202,138,913 parameters | Public-state plus event-memory policy | Parameter count is not playing strength |
| S24 frozen C0 + native action head | 202M backbone, 119,635 trainable head parameters | Actor training with fixed vs learned baseline | Head-only optimization, not end-to-end 202M training |
| FS-series public Mortal baseline | Separate native policy/Q/aux network | Start from stronger external checkpoint and test whether additional self-training helps | Not the same model family as 202M student |

## Observation and action contract

The research uses **RiichiEnv 0.4.10**, four-player red-five hanchan where specified. Transformer experiments consume a 74×34 player observation and map to 82 abstract action IDs, constrained to legal actions. Actual execution can involve multiple physical actions per ID: red versus normal five, tsumogiri versus hand discard, and call consumption choices. V5 and S24 contain specific handling for these differences.

Only the acting player's hand, publicly observable events, and permitted context belong in live model input. Opponent concealed hands, upcoming wall tiles, and environment seed may be used for **offline target/evaluation only**, not for a model's live action. Event memory is updated from public actions and reset appropriately at a hand boundary.

## Event memory concept

The initial event-memory prototype builds a fixed-length learned memory (8 slots) via event updates. Decision-time features combine its learned state with the active player's board. The longer-term design extends this toward explicitly versioned, interpretable hypotheses:

- Certain: visible discards and calls, dora indicators, scores, owner-visible hand, turn/round state.
- Uncertain: opponent tenpai probability, potential waiting tiles, attack/defense intent, possible concealed-hand distributions.
- Plan: rank objective, candidate moves, safety/efficiency tradeoffs, conditions that would change a recommendation.

This fuller predictive-memory system is an **architectural proposal**, not an implemented capability of the 202M training run.

## Decision latency goal

Target is **1.5 seconds per actionable turn**, measured from input receipt to final valid action. Proposals include incremental updates during other players' turns and early termination with a verified legal fallback. No universal real-world p99 proof for this full architecture is claimed.

## Separate policy research lineages

Teacher-student v4/v5 and later S24 belong to the event-memory student lineage. The FS-series starts instead from an existing public Mortal checkpoint and investigates native Q updates and PPO-like policy-gradient/rank-reward mechanisms. A checkpoint or evaluation from one lineage is not interchangeable with the other.

Source samples: `transformer_v1/`, `scaling_v2/`, `training_v4/`, `training_v5/`, `experiments/fs7/`. Full FS worker execution depends on private artifacts not shipped here.
