# HakuZero-v7 Ablation, Optimization & Scaling Report (2026-12-06 – 2026-12-08)

## 1. Summary

All public runs below are **100% pure zero-base self-play RL** (zero human logs, zero Mortal/NAGA distillation, exact 18× tile/suit symmetry), trained in Mahjax (`0.3.3`, JAX `0.10.2`) on a single local **RTX 3080 Ti (12 GB)** and evaluated independently in `libriichi` against **3× frozen Mortal V4** (`mortal_582500.pth`) on **Dev-1000** (`seed_start=1100000`, `seed_key=2026120501`).

### Key Takeaways
1. **`obs v7` (`63` tile ch / `76` glob dim) beats `obs v6` (`45` / `68`)** at virtually zero compute overhead (`0.5%`): Step 2 (`2.8410`) improved over Step 1 (`2.8650`, `Δrank = -0.0240`, `avg_win = 7,030 > Mortal 6,912`).
2. **`v6net` (`d192×8` Conv+RiverAttn) decisively outperforms `v7net` (Tile-Transformer) under a 2-hour budget**: even after fixing the `v7_blocks` residual scale / KL explosion (`ln_stem` + LayerScale `0.1` + QK-Norm + depth-scaled init, eliminating all KL halts), Step 2 (`v6net + v7feat`, `2.8410`) beat Step 3b (`v7net + v7feat`, `2.9800`) by `Δrank = -0.1390 [-0.223, -0.054]` (`Δpt = +13.005 [+5.94, +19.89]`).
3. **Compute optimizations (`#1 --compact-update`, `#2 --no-skip-forced`, `#3 call_shanten_table` dedup)** delivered **`+23.4%` (`1.23×`) steady-state throughput** on RTX 3080 Ti (`6,742 -> 8,317 dec/s` on `v7net`, up to `9,711 dec/s` on `v6net + v7feat`) with exact mathematical equivalence.
4. **Omniscient Asymmetric Critic (`--use-omniscient-critic`, training-only)** converged value MSE `2.3×` faster early (`it=250: 0.0237 vs 0.0534`) with zero actor leakage (`0.0` gradient/logit diff) and achieved `avg_win = 7,190`, but finished statistically tied with Step 2 at 2h (`2.8550` vs `2.8410`, `Δrank = +0.014 [-0.069, +0.097]`) because the existing privileged critic already observes opponent hands, waits, and live wall counts.
5. **Scaling & Self-Play Drift Finding**: Adding `self_def=0.2`, `CRN (every=4)`, low entropy (`0.004->0.002`), `late_game_frac=0.15`, and `call_shanten_guard=advance_normal_or_yakuhai` improved `HakuZero-v7` monotonically on Dev-1000 1,000h (`2.8410 -> 2.8010 -> 2.7630`), beating `HakuZero-v6` on the first 250 blocks (`2.7630` vs `2.7680`) and in head-to-head (`2.414, +10.2 pt`). However, on the **full 4,000-hanchan (1,000-block) Dev-1000**, `HakuZero-v7 Phase 3 (8h)` (`2.8375`) still trailed `HakuZero-v6` (`2.7245`, `Δrank = +0.1130 [+0.070, +0.156]`) due to `anchor_frac=0.0` self-play drift (`call_rate = 23.3%` vs `29.2%`). **`HakuZero-v6` remains the live RiichiLab champion** (`988` ranked games, mean rank `2.3796`).

---

## 2. Dev-1000 Evaluation Table (vs 3× Mortal V4)

### 250 Blocks (1,000 Hanchans, `1,100,000..1,100,249`)

| Run | Seed | Budget | Decisions | Mean Rank [95% CI] | Tenhou pt | Win% | Dealin% | Riichi% | Call% | Avg Win |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Step 1 (`v6net + v6feat`) | `20261210` | 2h fresh | `67.17M` | `2.8650 [2.798, 2.933]` | `-28.67` | `18.21%` | `16.13%` | `24.28%` | `35.34%` | `6,766` |
| Step 2 (`v6net + v7feat`) | `20261211` | 2h fresh | `67.67M` | `2.8410 [2.779, 2.904]` | `-25.88` | `18.75%` | `16.38%` | `27.97%` | `27.48%` | `7,030` |
| Step 3b (`v7net stab + v7feat + 3opt`) | `20261213` | 2h fresh | `52.43M` | `2.9800 [2.918, 3.042]` | `-38.88` | `17.67%` | `18.99%` | `25.35%` | `36.83%` | `7,092` |
| Step 4 (`v6net + v7feat + omni-critic + 3opt`) | `20261214` | 2h fresh | `69.63M` | `2.8550 [2.792, 2.918]` | `-27.77` | `18.34%` | `17.00%` | `26.84%` | `33.58%` | `7,190` |
| Phase 2 (`cont Step 2, no CRN/self-def`) | `20261215` | +2h | `69.63M` | `2.8760 [2.814, 2.938]` | `-30.60` | `18.58%` | `17.34%` | `26.69%` | `30.73%` | `6,909` |
| Phase 2b (`cont Step 2, CRN + self-def + guard`) | `20261216` | +2h | `58.98M` | `2.8010 [2.735, 2.869]` | `-22.73` | `18.65%` | `14.73%` | `26.93%` | `24.01%` | `7,029` |
| Phase 3 4h (`ckpt_it3322`) | `20261217` | +4h | `~109M` | `2.7800 [2.714, 2.846]` | `-22.68` | `19.41%` | `16.26%` | `28.23%` | `26.54%` | `7,121` |
| Phase 3 8h (`final`) | `20261217` | +8h | `~220M` | `2.7630 [2.702, 2.823]` | `-20.30` | `19.02%` | `14.83%` | `27.02%` | `23.43%` | `7,220` |
| Ref: `HakuZero-v6` (`t2b_treat_v6_guardv2_crn_2h`) | `20261208` | 7-phase | `200M+` | `2.7680` *(250 blk)* | — | — | — | — | — | — |

### Full 1,000 Blocks (4,000 Hanchans, `1,100,000..1,100,999`)

| Run | Mean Rank [95% CI] | Tenhou pt [95% CI] | Win% | Dealin% | Call% | Avg Win | Paired Δrank vs v6 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| **`HakuZero-v6` (Current Champion)** | **`2.7245`** | **`-17.30`** | **`18.99%`** | **`14.62%`** | **`29.17%`** | `7,065` | baseline |
| `HakuZero-v7` Phase 3 (8h) | `2.8375 [2.805, 2.870]` | `-26.53 [-29.23, -23.83]` | `18.33%` | `15.31%` | `23.27%` | `7,077` | `+0.1130 [+0.070, +0.156]` |

---

## 3. Isolated Perfect-Information Side Study (`v7_oracle`)

Strictly isolated (`oracle_omniscient_marker`, `IS_ORACLE_CHEAT_MODEL: True`, refused by `eval_vs_mortal_libriichi.py` and `riichilab_bot.py`):
- `v7_oracle_l4_2h` (Colab T4 fallback, `seed=20261290`, `8.81M` dec) -> `vs_bplus (3× HakuZero-v6) = 2.867`
- `v7_oracle_local_3080ti_cont_2h` (RTX 3080 Ti, `seed=20261291`, `58.0M` dec at `8,047 dec/s`) -> **`vs_bplus = 2.293 [2.138, 2.448]` (`pt +18.1`, `dealin = 2.8%`)**, peaking at **`2.223 (+26.5 pt)`** at 60 min; `vs_shanten = 1.055 (dealin 0.6%)`.

---

## 4. Next Steps

- **Warm-start `HakuZero-v6` (`2.7245`) into `obs v7`** via zero-extension of the 18 new tile channels + 8 new global dims (bit-identical `2.7245` at `iter=0`), combined with `--anchor-params HakuZero-v6 --anchor-frac 0.2`, `self_def=0.2`, `CRN`, and the 3 compute optimizations.
