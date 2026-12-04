# Mahjong AI Research | JAX-native self-play

**Compute-efficient reinforcement learning for multiplayer imperfect-information games.**

An independent research project using four-player Japanese riichi mahjong as a testbed for accelerator-native simulation, self-play from random initialization, variance reduction and reproducible evaluation.

**Research update: 2026-12-04 (JST).** From-scratch JAX self-play remains weaker than three frozen Mortal V4 opponents (mean rank 2.50 = equal strength). On a new 4,000-game development set (Dev-1000: 1,000 wall seeds × 4 seats), the best policy, `T1'-Treat`, reached mean rank 2.7653 (95% CI [2.7335, 2.7973]) against 2.9075 for the v5 initial checkpoint. The paired difference, -0.1423 [-0.1845, -0.0995], excludes zero, but it bundles about 8 h of further lineage training, call-shanten input features and an inference-time call guard, so individual contributions are not separated. The pre-registered primary comparison (training-time call guard, `T1'-Treat − T1'-Ctrl`) was -0.0150 [-0.0560, +0.0258], inconclusive with one training seed. The v5 initial checkpoint's earlier 400-game development value (2.8050) lies outside its Dev-1000 interval, so its apparent advantage over later checkpoints on that small set was sampling noise plus setting selection. A log diagnosis found that 35.0% of the previous checkpoint's calls did not advance shanten; adding an inference-time guard to the same weights changed the 400-game development result by -0.0900 [-0.1650, -0.0125] (`alpha=60`). Neither change was detectable on the 4,096-game internal ladder (2.5114, 2.5043). A separate holdout (`seed_start=2000000`) was run four times earlier on December 4 (two checkpoints x two inference settings, chosen after development results): 2.7900-2.8325; it is now retired. **Erratum:** all v5-lineage training runs up to `step5_pool` / `step7` used a mis-specified defensive-opponent penalty (tsumogiri was never penalised), and the CRN target was wrongly described as unbiased; see [errata](docs/ERRATA.md). The `T1'` stage was trained with the fixed code but resumes from `step5_pool`, whose lineage is affected. Evaluation numbers are unaffected; the affected runs have not been repeated.

日本語: [最新の研究概要 (12/04)](docs/MAHJAX_RESEARCH_20261204.md) · [12月3日の研究](docs/MAHJAX_RESEARCH_20261203.md) · [12月2日の研究](docs/MAHJAX_RESEARCH_20261202.md) · [従来の研究](docs/OVERVIEW_JA.md) · [Seed台帳](docs/SEED_LEDGER.md)

## December 4 (late): log diagnosis, call-shanten guard and pre-registered `T1'` on Dev-1000

### Dev-1000 (`seed_start=1100000`, `seed_key=2026120501`, 1,000 wall seeds × 4 seats = 4,000 games per policy vs 3× Mortal V4)

| Self-play policy | Training-time guard | Inference | Mean rank | 95% bootstrap CI | Tenhou-style pt/game | Win / Deal-in / Call |
| --- | --- | --- | ---: | --- | ---: | ---: |
| v5 initial, 45 min | - | `alpha=60`, guard off | 2.9075 | [2.8748, 2.9403] | -32.31 | 16.87% / 15.99% / 15.62% |
| `T1'-Ctrl` (`v6` features, 45 min from `step5_pool`) | off | `alpha=60`, guard on | 2.7803 | [2.7460, 2.8140] | -21.34 | 17.72% / 14.22% / 17.25% |
| `T1'-Treat` (`v6` features, 45 min from `step5_pool`) | on | `alpha=60`, guard on | 2.7653 | [2.7335, 2.7973] | -20.13 | 17.99% / 13.03% / 21.98% |

Paired differences on the same 1,000 blocks (`paired_block_diff.py`, 10,000 percentile-bootstrap resamples):

| Comparison | Mean-rank difference | 95% CI | pt/game difference | 95% CI |
| --- | ---: | --- | ---: | --- |
| `T1'-Treat − T1'-Ctrl` (pre-registered primary; training-time guard only) | -0.0150 | [-0.0560, +0.0258] | +1.22 | [-2.14, +4.50] |
| `T1'-Ctrl −` v5 initial (bundled) | -0.1273 | [-0.1715, -0.0835] | +10.97 | [+7.37, +14.63] |
| `T1'-Treat −` v5 initial (bundled) | -0.1423 | [-0.1845, -0.0995] | +12.18 | [+8.62, +15.66] |

- **Primary comparison inconclusive.** The [pre-registered](docs/PREREG_T1_PRIME_20261204.md) criterion (interval below zero) was not met with one training seed (`20261207`) and 2,700 s per arm; the minimum detectable difference at this size is about 0.06. Behaviour changed (deal-in 14.22% to 13.03%, Mortal 12.40%; call rate 17.25% to 21.98%), but rank did not move detectably.
- **Bundled comparison against v5 initial.** Both `T1'` arms include the lineage training from the v5 initial checkpoint to `step5_pool` (E1-affected), the E1-fixed 45-minute `T1'` stage, the `v6` call-shanten features and the inference guard; the v5 initial run used no guard. Cumulative lineage training time is 34,206.5 s (Ctrl) and 34,207.5 s (Treat).
- **Dev-100 vs Dev-1000.** The v5 initial checkpoint scored 2.8050 on the reused 400-game development set and 2.9075 on Dev-1000. The earlier Dev-100 ordering, where later checkpoints did not beat it, is consistent with small-sample noise plus the selection of `alpha=60` on Dev-100; `step5_pool` and `step7` were not re-run on Dev-1000.
- **Still weaker than Mortal V4.** The best interval, [2.7335, 2.7973], is well above 2.50. Dev-1000 is a development set (three runs, all at `alpha=60`), not a holdout. All three runs recorded zero fallbacks and zero tracker mismatches.

**How it was found (D-26, D1).** Per-round log analysis of the 400-game development runs (`diag_mortal_breakdown.py`) showed that from the v5 initial checkpoint to `step7` `it1470` closed hands, riichi, defence against riichi and all-last play all improved, yet net points per round did not (-404.2 to -411.7): calls rose from 14.54% to 26.06% of rounds and lost -572.8 points per call. The v5 observation has no call-node signal for whether a call advances shanten, and 35.0% of calls did not (transcribed from the `diag_call_shanten_logs.py` output; those logs were not kept). Adding only an inference-time guard (`--call-shanten-guard advance_or_tenpai`) to the same weights gave paired differences of -0.0900 [-0.1650, -0.0125] at `alpha=60` and -0.0825 [-0.1625, -0.0025] at `alpha=0` on the same 100 development blocks. These two settings share walls and weights, so they are not independent replications, and the `alpha=0` t-interval reaches +0.001. D1 used the guard before a later fix for already-open hands ([E9](docs/ERRATA.md)).

**Bridge self-tests.** Parity self-tests with `self_test: true` are published: [`self_test_parity_report.json`](colab_mahjax_v1/results/20261204/self_test_parity_report.json) (`step5_pool`, 3,295 decisions, plus a 1-block arena smoke test) and [`self_test_v6_trained_parity.json`](colab_mahjax_v1/results/20261204/self_test_v6_trained_parity.json) (trained `T1'-Treat`, `v6`, guard on, 3,482 decisions, 3,482 call-shanten checks). Both report zero feature, action-map and call-shanten mismatches.

## December 4: holdout external evaluation and 4,096-game ladder

### Unseen holdout (`seed_start=2000000`, 100 wall seeds × 4 seats = 400 games vs 3× Mortal V4)

| Self-play policy | Inference | Mean rank | 95% cluster bootstrap interval | Tenhou-style pt/game | Win / Deal-in / Call |
| --- | --- | ---: | --- | ---: | ---: |
| B++ v5, CRN v2 2 h (`crnv2_2h`) | `alpha=0` | 2.8250 | [2.7200, 2.9300] | -24.08 | 16.98% / 15.75% / 19.82% |
| B++ v5, CRN v2 2 h (`crnv2_2h`) | `alpha=60` | 2.8325 | [2.7325, 2.9300] | -22.39 | 16.93% / 14.14% / 20.56% |
| `step5_pool`, 45 min | `alpha=0` | 2.7975 | [2.7050, 2.8900] | -23.74 | 17.83% / 14.01% / 27.82% |
| `step5_pool`, 45 min | `alpha=60` | 2.7900 | [2.6925, 2.8900] | -21.15 | 17.77% / 13.15% / 28.18% |

On the matched 100 holdout blocks, `step5_pool − crnv2_2h` was -0.0275 (`alpha=0`, exploratory 95% bootstrap CI [-0.1600, +0.1000]) and -0.0425 (`alpha=60`, CI [-0.1700, +0.0850]); neither excludes zero. The risk adjustment chosen on development seeds (`alpha=60`) did not transfer: on the holdout it changed mean rank by +0.0075 (`crnv2_2h`) and -0.0075 (`step5_pool`), versus -0.1225 for the v5 initial checkpoint on the development set, so `alpha=0` should be read as the primary setting. All 400-game holdout runs recorded zero fallbacks and zero hand/target tracker mismatches (`step5_pool` `alpha=60` amortized per-decision p99 (batch time / batch size): 4.033 ms; a single batched call is about 12 ms p50 / 20 ms p99; batch max including initial JIT: 2576.788 ms).

### Pure-JAX Duplicate internal ladder (1,024 wall seeds × 4 seats = 4,096 games, `alpha=0`)

| Matchup (1 challenger vs 3 baseline) | Mean rank | 95% bootstrap CI | Tenhou pt/game | `p` (vs 2.5) |
| --- | ---: | --- | ---: | ---: |
| `crnv2_2h` vs `v5` initial 45 min | 2.3859 | [2.3536, 2.4179] | +8.28 | <0.0001 |
| `step4_treat` vs `step4_ctrl` | 2.3672 | [2.3341, 2.3997] | +8.78 | <0.0001 |
| `step5_pool` vs `crnv2_2h` | 2.4540 | [2.4235, 2.4849] | +4.09 | 0.0036 |
| `step6_pool_fcall25` vs `step5_pool` | 2.4800 | [2.4479, 2.5115] | +0.67 | 0.2050 |
| D1: `step7` `it1470` + inference guard vs same weights without guard | 2.5114 | [2.4836, 2.5397] | -1.02 | 0.4308 |
| `T1'-Treat` vs `T1'-Ctrl` (both with inference guard) | 2.5043 | [2.4723, 2.5364] | +1.18 | 0.7968 |

Six of the seventeen ladder comparisons are shown; all seventeen are in the [December 4 update](docs/MAHJAX_RESEARCH_20261204.md). All reuse the same 1,024 wall seeds, without multiplicity correction. Ladder numbers are relative to a different opponent in each row and are not an external strength scale. Each condition has a single training seed, so a small p-value separates two checkpoints, not two methods; see [interpretation limits](docs/ERRATA.md#interpretation-limits-that-the-tables-do-not-show).

A 3.64M-parameter 4-expert Soft-MoE prototype (`v6-MoE`, L4 60 min) was also evaluated on the 400-game development set (`seed_start=1000000`), recording mean rank 2.8550 (`alpha=60`, average winning hand 7,961 pt, per-decision p99 6.003 ms). Full numerical reports: [December 4 evidence](colab_mahjax_v1/results/20261204/) · [Japanese/English research update](docs/MAHJAX_RESEARCH_20261204.md).

## December 3: external-engine evaluation

| Self-play policy / evaluation | Games | Mean rank | 95% cluster bootstrap interval | Tenhou-style points/game |
| --- | ---: | ---: | --- | ---: |
| B++ v1.2, 10 min | 100 | 3.33 | [3.17, 3.49] | -68.85 |
| B++ v2.1, 45 min | 100 | 3.15 | [2.95, 3.34] | -50.85 |
| B++ v3, 45 min (L4), 2.21M actor | 100 | 2.87 | [2.66, 3.07] | -31.05 |
| B++ v5, 45 min (RTX 3080 Ti), 2.22M actor | 100 | 2.84 | [2.57, 3.10] | -27.90 |
| B++ v5, same checkpoint + risk adjustment (alpha=60) | 100 | 2.83 | [2.60, 3.06] | -24.75 |
| B++ v5, additional 3 h + risk adjustment | 400 | 2.93 | [2.8425, 3.0175] | -33.75 |
| B++ v5, subsequent 90 min CRN + risk adjustment | 400 | 2.845 | [2.74, 2.9475] | -27.45 |

One challenger versus three frozen Mortal V4 policies in the external libriichi simulator, with four-seat rotations per wall seed. Repeated development seeds and inference-parameter sweeps are **not** independent sealed holdouts. The 400-game run overlaps the 100-game seed set. Risk-adjusted and unadjusted policies are distinguished. The 90-minute CRN continuation improved the point estimate relative to the preceding checkpoint, but remains weaker than the 2.5 reference. On the same 100 seed clusters, the paired mean-rank change was -0.085 (exploratory 95% percentile bootstrap CI [-0.2125, 0.045]), and the points/game change was +6.30 (CI [-4.1625, 16.7625]); neither excludes zero. These results cannot isolate the effect of CRN from continued training.

The latest 90-minute CRN continuation of v5 recorded **584,916 round episodes** and mean rank **1.8047** against the frozen early PPO policy (128 games). Its completed external evaluation recorded mean rank 2.845, 14.75% first place, 38.25% fourth place, 13.50% deal-in rate and 4.163 ms per-decision p99. Fallback and hand/target tracker mismatches were zero; maximum batch latency was 2785.608 ms (the end-to-end 1.5 s target is not established). Do not interpret round counts as complete half-games.

## TPU versus GPU: measured hardware limitation

| Accelerator | Batch | Decision steps/s |
| --- | ---: | ---: |
| Tesla T4 | 1,024 | 25,699 |
| Cloud TPU v5e-1 | 1,024 | 3,087 |
| Cloud TPU v5e-1 | 2,048 | 2,679 |

The TPU figures are transcribed from the December 3 internal progress report; the original TPU JSON is not available in this snapshot. This is a particular simulator workload, not a universal TPU/GPU ranking. The current integer table lookups and branch-heavy environment are a likely bottleneck. Future TPU work should focus on profiling, batching, and decoupling environment simulation from dense learner updates. No TPU speedup is claimed.

Full numerical reports: [December 3 evidence](colab_mahjax_v1/results/20261203/) · [Japanese/English research update](docs/MAHJAX_RESEARCH_20261203.md).

## December 2: initial experimental evidence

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

The current design uses per-player GAE, a global rank predictor (GRP), round-level potential rewards, separate privileged critics, legal-action masking and historical snapshot sampling. Early CRN branching performed worse than simpler controls; the later targeted CRN continuation shows a favorable external point estimate, without a conclusive paired improvement or a controlled CRN ablation.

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
| [colab_mahjax_v1/](colab_mahjax_v1/) | JAX simulation features, PPO, Phase 1 diagnostic, Phase 2 A/B/C, B+, B++ trainers, river attention, CRN, external evaluation and selected launchers |
| [colab_mahjax_v1/results/](colab_mahjax_v1/results/) | Saved numerical reports from completed experiments |
| [research_os/](research_os/) | Frozen experiment DAG, verdict rules, INVALID vs FAIL separation and mock tests |
| [docs/MAHJAX_RESEARCH_20261202.md](docs/MAHJAX_RESEARCH_20261202.md) | Current findings, limitations and proposed TPU roadmap |
| [docs/SEED_LEDGER.md](docs/SEED_LEDGER.md) | Evaluation seed ranges, their status (active / reserved / retired) and the sealed-holdout pre-registration rules |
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

A proposed six-month program would begin with compatibility and throughput benchmarking, move to matched-compute multi-seed ablations, scale only verified methods, and finish with unseen-seed evaluation and public technical reports. BF16 and TPU-specific XLA performance need to be tested rather than assumed. The December 3 benchmark changes the priority: evaluate decoupled accelerator learning rather than assuming TPU-native simulation is faster. See the [updated research plan](docs/MAHJAX_RESEARCH_20261203.md).

## Research integrity and publication

The project uses frozen baselines, seed-clustered comparisons, separated development/holdout evaluations, and explicit acceptance gates. Evaluation seed ranges and holdout status are tracked in the [seed ledger](docs/SEED_LEDGER.md); the December 4 holdout range is retired, and experiments such as `T1'` are [pre-registered](docs/PREREG_T1_PRIME_20261204.md) before training. Prior Mortal-initialized research did not produce an accepted stronger model. For example, Oracle RL v4 finished a 1,024-game holdout with mean rank 2.5107 (baseline 2.5000). A failed hypothesis is a research result, not a reason to hide the experiment.

This repository is a curated public research source showcase. Private credentials, cloud account identifiers, third-party weights, full traces and checkpoint binaries are excluded. No project-wide license grant is implied; third-party dependencies retain their own licenses. See [provenance](docs/PROVENANCE.md).
