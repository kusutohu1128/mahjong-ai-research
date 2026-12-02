# Mahjong AI Research | JAX-native self-play

**Compute-efficient reinforcement learning for multiplayer imperfect-information games.**

An independent research project using four-player Japanese riichi mahjong as a testbed for accelerator-native simulation, self-play from random initialization, variance reduction and reproducible evaluation.

**Research update: 2026-12-02 (JST).** The current JAX/Mahjax experiments show substantial improvement against a fixed shanten-based rule policy. We have **not** yet established superiority over the frozen Mortal V4 benchmark on independent holdouts, nor verified TPU performance.

日本語: [最新の研究概要](docs/MAHJAX_RESEARCH_20261202.md) · [従来の研究](docs/OVERVIEW_JA.md)

## Latest experimental evidence

| Experiment | Observed result |
| --- | --- |
| JAX/Mahjax simulation, single T4 | 30,190 environment steps/s (simulation-only benchmark) |
| From-scratch per-player GAE PPO | 371,784 parameters; 10,142 self-play hanchan; 1,454.4 s elapsed |
| PPO vs shanten-based policy | Mean rank 2.2186 before training → **1.7510** after; 58.23% first place |
| Phase 2 B+ | 812,389 actor parameters; 605.7 s of training (JIT and evaluation excluded) |
| B+ vs shanten-based policy | **1.2031** mean rank; 85.94% first place; 1.56% fourth place |
| B+ vs frozen Phase 2 B | **1.8633** mean rank |
| B+ vs frozen per-player GAE PPO | 2.8750 mean rank; still weaker in this evaluation |

Lower mean rank is better. B+ was evaluated over 128 games per opponent (32 seed clusters with four-seat rotation); these are single-training-seed development results, not a sealed independent strength claim. The PPO and B+ figures come from different evaluation protocols, so they are not a controlled before/after comparison. See the [latest results and limitations](docs/MAHJAX_RESEARCH_20261202.md) and [machine-readable reports](colab_mahjax_v1/results/).

## Research questions

- Can round-level rank prediction improve credit assignment in long-horizon, stochastic self-play?
- Can an asymmetric critic exploit training-only state while preserving public-information-only inference?
- Which variance-reduction, symmetry augmentation and historical-opponent sampling methods improve playing strength per accelerator-hour?
- Can a JAX-native, branch-heavy game simulator efficiently scale on GPUs and Cloud TPUs?

The current design uses per-player GAE, a global rank predictor (GRP), round-level potential rewards, separate privileged critics, legal-action masking and historical snapshot sampling. Counterfactual common-random-number (CRN) branching is also studied, but the current implementation performed worse than its simpler controls.

## Equal-training-time pilot (Phase 2)

| Arm | Method | vs shanten | vs frozen PPO |
| --- | --- | ---: | ---: |
| A | Half-game PPO | 2.1406 | 3.4102 |
| B | Single-round GRP + privileged critic | 1.6680 | 3.4258 |
| C | B + truncated CRN policy improvement | 3.3633 | 3.8203 |
| B+ | B + shanten features, 18-way augmentation, historical opponents and other refinements | 1.2031 | 2.8750 |

All arms used approximately 600 s of measured training time, excluding compilation and evaluation. B+ bundles several changes; their individual causal effects are not isolated. Hardware parity for B+ is not established in the published reports. We report negative and inconclusive results alongside gains.

## Code and evidence

| Path | Purpose |
| --- | --- |
| [colab_mahjax_v1/](colab_mahjax_v1/) | JAX simulation features, PPO, Phase 1 diagnostic, Phase 2 A/B/C and B+ trainers, selected launchers |
| [colab_mahjax_v1/results/](colab_mahjax_v1/results/) | Saved numerical reports from completed experiments |
| [research_os/](research_os/) | Frozen experiment DAG, verdict rules, INVALID vs FAIL separation and mock tests |
| [docs/MAHJAX_RESEARCH_20261202.md](docs/MAHJAX_RESEARCH_20261202.md) | Current findings, limitations and proposed TPU roadmap |
| [docs/RESULTS.md](docs/RESULTS.md) | Earlier CNN/Transformer, distillation and Mortal fine-tuning studies (Nov 17 cutoff) |
| [docs/README_20261119.md](docs/README_20261119.md) | Previous research overview and source map |

## Getting started

The JAX track targets Python 3.11+, Mahjax 0.3.3, JAX and Optax. Install a JAX build appropriate for your accelerator; the recorded initial benchmark used JAX 0.11.1.

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r colab_mahjax_v1/requirements.txt
python colab_mahjax_v1/mahjax_ppo_v1.py --help
python research_os/test_os.py
```

See [JAX track notes](colab_mahjax_v1/README.md) for training commands and missing dependencies. These are source and report snapshots, not a complete bitwise reproduction package. The original private checkpoints and complete trajectories are not distributed. Do not run cloud launchers without your own authorization and budget.

## Cloud TPU research plan

A proposed six-month program would begin with compatibility and throughput benchmarking, move to matched-compute multi-seed ablations, scale only verified methods, and finish with unseen-seed evaluation and public technical reports. BF16 and TPU-specific XLA performance need to be tested rather than assumed. See the [research plan](docs/MAHJAX_RESEARCH_20261202.md).

## Research integrity and publication

The project uses frozen baselines, seed-clustered comparisons, separated development/holdout evaluations, and explicit acceptance gates. Prior Mortal-initialized research did not produce an accepted stronger model. For example, Oracle RL v4 finished a 1,024-game holdout with mean rank 2.5107 (baseline 2.5000). A failed hypothesis is a research result, not a reason to hide the experiment.

This repository is a curated public research source showcase. Private credentials, cloud account identifiers, third-party weights, full traces and checkpoint binaries are excluded. No project-wide license grant is implied; third-party dependencies retain their own licenses. See [provenance](docs/PROVENANCE.md).
