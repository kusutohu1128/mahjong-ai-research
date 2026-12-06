# Mahjong AI Research — JAX-native Self-Play (`mahjong-ai-research`)

> **日本語 (Primary):** [README.md](README.md) · **Latest Notes (JA/EN):** [2026-12-06](docs/MAHJAX_RESEARCH_20261206.md) · **Seed Ledger:** [SEED_LEDGER.md](docs/SEED_LEDGER.md) · **Errata:** [ERRATA.md](docs/ERRATA.md)

## About This Repository

An independent research repository investigating how strong a four-player Japanese riichi mahjong agent can become **purely through self-play reinforcement learning from random initialization**, without human replay datasets or imitation of existing strong engines.

It contains the JAX/Mahjax training codebase, an external evaluation harness against frozen Mortal V4 opponents, log-based diagnostic tools, an online playing client (`HakuZero`), and a transparent record of completed experiments—including negative and inconclusive outcomes.

## Research Motivation & Significance

1. **A demanding testbed for RL:** Riichi mahjong combines four-player competition, hidden information, high stochastic variance, and long-horizon credit assignment across multiple rounds within a half-game (hanchan).
2. **Compute-efficient self-play:** Rather than relying on massive clusters or supervised human data, this project focuses on methods that iterate on a single GPU (e.g., round-level rank prediction via GRP, asymmetric privileged critics, 18-way symmetry, and variance reduction).
3. **Disciplined evaluation ("not fooling ourselves"):** High variance makes small-sample improvements easy to hallucinate. We enforce paired same-wall / four-seat-rotation comparisons, a tracked [Seed Ledger](docs/SEED_LEDGER.md) with sealed holdouts, pre-registration, and explicit [Errata](docs/ERRATA.md).

---

## Current Status (2026-12-06 JST)

From-scratch JAX self-play (Mahjax) remains weaker than three frozen **Mortal V4** opponents (mean rank `2.50` = equal strength), but reached a new best on the 4,000-game development set (Dev-1000). Zero-training Phase 0 diagnostics have now identified the structural bottlenecks behind the ~2.72 plateau, motivating a clean from-scratch redesign (`HakuZero-v7`).

| Metric | Latest (`T2b-Treat`, 2026-12-06) | Notes |
| --- | --- | --- |
| **vs 3× Mortal V4 (Dev-1000, 4,000 games)** | Mean rank **`2.7245`** `[2.6930, 2.7560]` / Tenhou pt **`-17.30`** | Cumulative **`-0.1830`** (`+15.01 pt/game`) vs initial `v5` (`2.9075`) |
| **2 h CRN Control (`T2b-Treat − T2b-Ctrl`)** | `Δrank = -0.0355` `[-0.0768, +0.0065]` / **`Δpt = +3.85`** `[+0.60, +7.05]` | Single training seed (`20261208`); rank CI crosses zero |
| **RiichiLab Online Ranked (`HakuZero`)** | 153 games, mean rank **`2.2876`**, `fallbacks = 0` | CPU inference (`p99 = 5.43 ms` in validation); mixed external opponents, not a substitute for Mortal V4 |
| **Sealed Holdout (`3,000,000..3,000,999`)** | **Unused (reserved)** | Governed by pre-registration rules in [SEED_LEDGER.md](docs/SEED_LEDGER.md) |

> **Caveats:** Dev-1000 is a development set, not a final adoption basis. Earlier `v5` lineage runs are affected by erratum E1 (mis-specified defensive-opponent penalty) and CRN target documentation caveats; see [ERRATA.md](docs/ERRATA.md).

---

## Latest Benchmark Summary (Dev-1000: 1,000 wall seeds × 4 seats = 4,000 games)

| Policy / Run | Inference (`alpha`, guard) | Mean Rank | 95% Bootstrap CI | Tenhou pt/game | Win / Deal-in / Call |
| --- | --- | ---: | --- | ---: | ---: |
| `v5` initial (45m) | `a60`, `off` | 2.9075 | [2.8748, 2.9402] | -32.31 | 16.87% / 15.99% / 15.62% |
| R4: `step5_pool` (45m) | `a60`, `v1` | 2.7925 | [2.7615, 2.8245] | -23.11 | 17.73% / 13.90% / 20.10% |
| R1: `T1'-Treat` (45m) | `a0`, `v1` | 2.7643 | [2.7342, 2.7950] | -19.68 | 18.21% / 13.74% / 21.61% |
| T2a: `T1'-Treat` | `a0`, `v2` | 2.7625 | [2.7320, 2.7938] | -19.73 | 18.62% / 14.01% / 27.95% |
| `T2b-Ctrl` (2h, no CRN) | `a0`, `v2` | 2.7600 | [2.7280, 2.7927] | -21.15 | 18.95% / 15.26% / 30.75% |
| **`T2b-Treat` (2h, CRN)** | `a0`, `v2` | **2.7245** | **[2.6930, 2.7560]** | **-17.30** | 18.99% / 14.62% / 29.17% |

- **Factoring out bundled gains (R1–R4):** `step5_pool` lineage training itself contributed **`-0.1048 [-0.1483, -0.0620]`** rank (`+8.45 pt/game`), whereas `risk_alpha=60` had near-zero effect (`-0.0010`), making `alpha=0` the standard inference setting.
- **Full tables & paired diffs:** [docs/MAHJAX_RESEARCH_20261206.md](docs/MAHJAX_RESEARCH_20261206.md) · [colab_mahjax_v1/results/20261206/](colab_mahjax_v1/results/20261206/)

---

## Key Diagnostic Findings (Phase 0: D0-a–D0-f) & Next Step (`HakuZero-v7`)

1. **Early closed discards dominate regret:** Across 59,073 decisions vs Mortal V4, **`90.9%`** of raw Q-regret comes from discards (**`54.3%`** from early closed discards `t<=5, sh>=2`).
2. **Per-tile wind/yakuhai blindness:** The 34-tile tensor lacks per-tile seat-wind, prevalent-wind, and yakuhai flags; isolated guest winds are kept **`59.5%`** of the time in early turns vs Mortal's **`22.1%`**.
3. **Zero all-last placement sensitivity:** South-4 call rate is flat (`26.2%` in 1st vs `26.0%` in 4th; Mortal shifts `33.1% → 19.2%`), resulting in **`45.7%`** last-place lock-in wins vs Mortal's **`16.1%`**.
4. **Logit saturation & guard dependence:** **`53.2%`** of non-riichi discards are saturated (`p_top1 > 0.99`), and removing the inference call guard degrades 400-game Dev-1000 prefix rank from `2.7775` to `2.8350`.
5. **1-ply rollout lookahead is insufficient:** Top-3 × 4 parallel rollouts over 96 games yielded `2.5104 [2.333, 2.688]`, confirming that observation and architecture redesign must precede search.

**Next phase (`HakuZero-v7`):** Reset from scratch with per-tile wind/yakuhai/suit-position features (`fast_observe_v7`), a 18×-equivariant `Tile-Transformer v7` trunk, and Top-Down FiLM conditioning on round/placement/score gaps.

---

## Research Timeline

| Date | Summary | Document |
| --- | --- | --- |
| **2026-12-05–06** | Dev-1000 decomposition (R1–R4), guard v2, 2 h CRN control (`T2b`), RiichiLab client, Phase 0 diagnostics, `v7` plan | [MAHJAX_RESEARCH_20261206.md](docs/MAHJAX_RESEARCH_20261206.md) |
| **2026-12-04** | 400-game holdout (retired), 4,096-game internal ladder, D-26 call diagnosis, D1 guard, pre-registered `T1'` | [MAHJAX_RESEARCH_20261204.md](docs/MAHJAX_RESEARCH_20261204.md) |
| **2026-12-03** | B++ v1–v5 self-play, libriichi/Mortal external evaluations, TPU v5e-1 vs T4 benchmark | [MAHJAX_RESEARCH_20261203.md](docs/MAHJAX_RESEARCH_20261203.md) |
| **2026-12-02** | Mahjax simulation throughput, per-player GAE PPO, Phase 2 A/B/C/B+ pilot | [MAHJAX_RESEARCH_20261202.md](docs/MAHJAX_RESEARCH_20261202.md) |
| **2026-10–11** | PyTorch event-memory Transformer, Mortal distillation/fine-tuning (S24 / FS3–FS9), LLM experiments, browser game | [RESULTS.md](docs/RESULTS.md) · [README_20261119.md](docs/README_20261119.md) |

---

## Repository Map

- **Active track (Dec 2026):** [colab_mahjax_v1/](colab_mahjax_v1/), [colab_mahjax_v1/results/](colab_mahjax_v1/results/), [research_os/](research_os/), [docs/](docs/), [data/experiment_index.csv](data/experiment_index.csv), [AGENTS.md](AGENTS.md)
- **Frozen / earlier tracks (Oct–Nov 2026):** [browser_game/](browser_game/), [jev_agent/](jev_agent/), `transformer_v1/`, `scaling_v2/`, `distributed_v3/`, `training_v4/`, `training_v5/`, `experiments/` (see [docs/SOURCE_INDEX.md](docs/SOURCE_INDEX.md))

---

## Quick Verification (CPU)

Requires Python 3.11+, `mahjax==0.3.3`, JAX, and Optax.

```sh
python -m venv .venv && . .venv/bin/activate
pip install -r colab_mahjax_v1/requirements.txt

cd colab_mahjax_v1
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python check_call_shanten.py
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python -m unittest test_step2_foundation test_diag_call_shanten_logs test_diag_dev1000_deep -v
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python check_risk_decode.py
cd .. && JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python research_os/test_os.py
```

---

## Research Integrity & Publication Scope

Negative and inconclusive results are reported alongside gains. Private credentials, machine-local paths, third-party model weights, raw logs, and binary checkpoints are excluded. No project-wide license grant is implied; see [PROVENANCE.md](docs/PROVENANCE.md).
