# Riichi Mahjong AI: Research, Engineering, and Reproducibility

**A real, multi-track AI research project.** A 202M-parameter event-memory Transformer, self-play and teacher-distillation experiments, native Mortal-policy fine-tuning, an audited Colab execution pipeline, LLM decision-agent experiments, and a local playable mahjong table.

> **Status as of 2026-11-17:** We have not established a reproducible strength improvement over the chosen frozen baseline from our own additional training. The research results include significant regressions, null results, and successful engineering verifications. Those distinctions are intentional.

日本語: [研究概要・現在地](docs/OVERVIEW_JA.md)

## Why this repository exists

This is a **public, safety-reviewed research and source-code showcase**, consolidated from an ongoing private working project. It is meant for technical review, autonomous engineering-agent evaluation, and honest discussion of difficult experimental work. It is not a complete, independently reproducible release of every experiment.

Unlike a typical benchmark pitch, it includes actual model/training/evaluation source, test infrastructure, quantitative experimental findings, failed hypotheses, experiment protocols, and a plan that explicitly says when **not** to spend more GPU credits.

## What is here?

| Track | What we built / studied | Main references |
| --- | --- | --- |
| Event-memory model | CNN baseline; 2.78M, 31.82M, and 202.14M parameter Transformer variants; public-event memory and hidden-information isolation | [Architecture](docs/ARCHITECTURE.md), `mahjong_ai.py`, `transformer_v1/`, `scaling_v2/` |
| Teacher distillation | Learning from a Mortal V4 checkpoint, followed by a DAgger-like student-state data collection pass | [Results](docs/RESULTS.md), `training_v4/`, `training_v5/` |
| Self-play | Fixed baselines vs online critics; then public-Mortal initialization with native Q and PPO-style rank-policy experiments | [Results](docs/RESULTS.md), [Failure analysis](docs/FAILURE_ANALYSIS.md), `experiments/` |
| Experimental operations | Colab GPU jobs, resumable checkpoints, immutable artifacts, independent native replay, spending caps and verification | [Reproducibility](docs/REPRODUCIBILITY.md), [Operations](docs/OPERATIONS.md) |
| LLM policy research | Jev and GPT-6 Luna legal-action decisions; specialists, 100-perspective council, and rule comprehension tests | [LLM experiments](docs/LLM_AGENTS.md), `jev_agent/` |
| Playable application | Local four-player browser game against three Mortal V4 opponents, with replay and legality guards | [Demo](docs/BROWSER_GAME.md), `browser_game/` |

## Selected real results

- **S24:** 6 independent training runs, **3,072 training hanchan** in total and **1,792 development evaluation hanchan**. Two baseline methods, neither accepted. Average rank difference from initial: A = **−0.003906**, B = **+0.009115** (lower is better).
- **FS3:** Extending one native Q training series from 128 to 512 training games led to a large **regression**, from an initial mean rank of **2.4375** to **3.609375** in its fixed evaluation. Longer training is not automatically better.
- **FS5/FS6:** Freezing the model body, or reducing its learning rate, substantially reduced that regression in a shared 64-game development comparison, but **did not establish superiority over initial**.
- **FS7C:** Three policy-learning roots evaluated on a shared development set produced a mean rank difference of **−0.005208** from initial, exploratory 95% interval **[−0.067708, +0.075521]**. No candidate was adopted.
- **FS8:** A frozen auxiliary rank-expectation baseline reduced a first-epoch gradient-variance statistic to **0.698299** of the zero-baseline value. **Not a 30% playing-strength improvement.**
- **FS9:** Next controlled study was **prepared, not executed**. A critical review identified cost-estimation and decision-design problems; execution was returned to revision, not authorized by the existing 100-CU budget.

All figures are transcribed from dated internal research reports, not independently rerun for this showcase. See [result definitions and limits](docs/RESULTS.md) and the machine-readable [experiment index](data/experiment_index.csv).

## Source layout

```text
mahjong_ai.py / bootstrap.py / verify.py   Initial CNN and legality checks
transformer_v1/                         Event-memory Transformer prototype
scaling_v2/                             2.78M/31.82M/202.14M model variants
training_v4/ and training_v5/           Teacher imitation and student-state collection
distributed_v3/                         Distributed protocol and verification logic
experiments/fs7/ and experiments/fs9/   Selected later-study policy / analysis code
jev_agent/                              Hosted-model action experiments and tests
browser_game/                           Local multiplayer-table UI/backend and tests
docs/                                   Consolidated research dossiers
data/                                   Transcribed result index
```

This is a curated source snapshot: some scripts reference checkpoint files and upstream dependencies that are **not** included. In particular, full FS-series runners, private control artifacts, actual weights, complete raw game histories, provider tokens, cloud receipts, and vendor trees are intentionally omitted. A source file's presence is **not** a claim that its full experiment can be rerun using only this repository.

## Getting started

A Python environment with PyTorch and RiichiEnv is needed for the included base experiments.

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python verify.py
python transformer_v1/verify.py
```

These are **targeted development checks**, not reproduction of the reported S24/FS results. Browser play additionally requires separately provisioned compatible Mortal assets and RiichiEnv; see [Browser game constraints](docs/BROWSER_GAME.md). Hosted LLM clients are explicitly opt-in and require your own credentials.

## Reading guide

1. [Japanese overview](docs/OVERVIEW_JA.md) or [architecture](docs/ARCHITECTURE.md)
2. [Experimental results](docs/RESULTS.md) and [failure analysis](docs/FAILURE_ANALYSIS.md)
3. [Experimental integrity](docs/REPRODUCIBILITY.md) and [operations](docs/OPERATIONS.md)
4. [Current decision and roadmap](docs/ROADMAP.md)
5. [Provenance, gaps, and redistribution constraints](docs/PROVENANCE.md)
6. [Challenge for autonomous engineering agents](docs/AUTONOMOUS_ENGINEERING_CHALLENGE.md)

**Do not confuse a working training pipeline, a lower loss, an imitation accuracy gain, or a pretty mahjong UI with demonstrated competitive strength.** The entire point is to measure that difference.
