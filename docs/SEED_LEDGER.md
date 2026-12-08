# Seed ledger / 評価seed台帳

Every evaluation wall-seed range used or reserved by this project, with its status. A range is never reused for a different purpose, and a holdout is never returned to ACTIVE after it has been run. Last updated 2026-12-06 (JST).

評価に使う牌山seed範囲の台帳。用途の異なる範囲を流用しない。一度実行したHoldoutはACTIVEに戻さない。

## Namespaces / seed空間

Two independent wall generators are in use. Numbers only need to be unique within one namespace.

| Namespace | Generator | Used by |
| --- | --- | --- |
| Mahjax | `jax.random.PRNGKey(seed)`, environment `red_4p` (`round_mode='half'` for evaluation) | trainers' periodic evaluation, `eval_ladder_mahjax.py`, Mahjax parity self-test |
| libriichi | `arena.py_vs_py(seed_start=(seed, seed_key), ...)`; a wall is identified by the pair `(seed, seed_key)` | `eval_vs_mortal_libriichi.py` (1 challenger vs 3× Mortal V4) |

In both protocols one seed is one Duplicate block: the same wall is played 4 times with the challenger rotated over the four seats.

## Evaluation ranges / 評価seed範囲

| Range | `seed_key` | Namespace | Purpose / 用途 | Size | Status |
| --- | --- | --- | --- | --- | --- |
| `90,000,000 + i`, `i < eval_seeds` (`eval_seed_base`; default 32 seeds: `90,000,000 .. 90,000,031`) | - | Mahjax | Periodic internal evaluation during training (vs Shanten-Greedy, PPO v2, Arm B, previous champion) / 学習中の定期内部評価 | 32 seeds = 128 hanchans per opponent per checkpoint | **ACTIVE (Training Dev)** |
| `70,000,000 .. 70,001,023` | - | Mahjax | Pure-JAX internal Duplicate ladder `eval_ladder_mahjax.py` (`--seed-base 70000000`) / 純JAX内部ラダー | 1,024 seeds = 4,096 hanchans | **ACTIVE (Internal Dev Ladder)** |
| `1,000,000 .. 1,000,099` | `2026120301` | libriichi | External development set vs 3× Mortal V4 (Dev-100) / 対3×Mortal V4 外部開発セット | 100 blocks = 400 hanchans | **ACTIVE DEV** - reused many times; never the final basis for adopting a model / 複数回再利用済み・モデル採択の最終根拠には使わない |
| `1,100,000 .. 1,100,999` | `2026120501` | libriichi | Large external development set vs 3× Mortal V4 (Dev-1000), sized to resolve mean-rank differences of about 0.06 / 順位差 ≈0.06 検出用 | 1,000 blocks = 4,000 hanchans | **ACTIVE DEV** - 10 full 1,000-block reports + 1 prefix 100-block diagnostic (2026-12-04 to 2026-12-06, below); development use only, never the final basis for adopting a model |
| `1,200,000 .. 1,200,999` | `2026120502` | libriichi | Confirmation external development set vs 3× Mortal V4 (Dev-1000B) for hypotheses formed on Dev-1000 / Dev-1000における診断仮説の独立確認用セット | 1,000 blocks = 4,000 hanchans | **RESERVED (Confirmation External Dev)** - not yet run |
| `2,000,000 .. 2,000,099` | `2026120401` | libriichi | 2026-12-04 holdout vs 3× Mortal V4 | 100 blocks = 400 hanchans | **CONSUMED / RETIRED** - run 4 times on 2026-12-04 (2 checkpoints × 2 inference settings) |
| `3,000,000 .. 3,000,999` | `2026120601` | libriichi | Next sealed holdout vs 3× Mortal V4 / 次回封印Holdout | 1,000 blocks = 4,000 hanchans | **RESERVED SEALED HOLDOUT** - not yet run |

### Recorded usage (saved reports)

- **Training Dev (90M).** Every Phase 2 / 2B / 2C / 2D / 3 trainer report records `eval_seed_base = 90000000`, `eval_seeds = 32` (the `phase2_smoke` runs used 8). These numbers guide training and are not strength claims.
- **Internal Dev Ladder (70M).** 17 ladder comparisons (including five for `step7_pool_dora_2h`: four checkpoints vs `step5_pool`, and `it1470` vs `crnv2_2h`; the D1 call-shanten guard comparison; and `T1'-Treat` vs `T1'-Ctrl`, both below) plus one self-play diagnostic (`diag_step5_selfplay_crnv2_4096h.json`), all on the full 1,024 seeds, all on 2026-12-04, no multiplicity correction.
- **Dev-100 (1M, key 2026120301).** 31 saved reports: 1 × 10 blocks, 16 × 25 blocks, 14 × 100 blocks (the four newest are `step7_pool_dora_2h` `it1470` at `alpha=0` and `alpha=60`, without and then with the D1 call-shanten guard). The previous revision of this ledger said 31, which did not match its own breakdown (1 + 16 + 10 = 27); a recount of the saved `eval_mortal*.json` reports gives 27 before the `step7` runs. Shorter runs are prefixes of the same range (`1,000,000 .. 1,000,009` and `.. 1,000,024`), so all of them overlap. Checkpoints, inference settings (`risk_alpha` sweeps) and training choices were selected on this set.
- **D1 call-shanten guard (2026-12-04).** Inference-time `--call-shanten-guard advance_or_tenpai` on `step7_pool_dora_2h/ckpt_it1470_5401s` (actor SHA-256 prefix `98b31f78fc877e98`); same checkpoint, one variable (the guard). Every comparison that was run:

  | Set | Report | Challenger | Baseline | Result (challenger) |
  | --- | --- | --- | --- | --- |
  | Internal Dev Ladder, 1,024 seeds | `ladder_d1_step7_guard_vs_raw_4096h.json` | guard, `alpha=0` | same actor, guard off, `alpha=0` | mean rank 2.511 [2.484, 2.540], pt −1.0 [−3.2, +1.1] (no detectable difference) |
  | Dev-100, 100 blocks | `eval_mortal_d1_step7_90m_guard_a0_400h.json` | guard, `alpha=0` | 3× Mortal V4 | mean rank 2.798 [2.703, 2.893] (unguarded run: 2.880 [2.773, 2.983]) |
  | Dev-100, 100 blocks | `eval_mortal_d1_step7_90m_guard_a60_400h.json` | guard, `alpha=60` | 3× Mortal V4 | mean rank 2.743 [2.653, 2.833] (unguarded run: 2.833 [2.745, 2.920]) |

  These are development results (Dev-100 has been reused many times, and D1 was a hypothesis formed after the D-26 log diagnosis on the same set). The guarded and unguarded Dev-100 runs share the same 100 blocks, so `paired_block_diff.py` applies: guard − no guard = -0.0825 [-0.1625, -0.0025] at `alpha=0` and -0.0900 [-0.1650, -0.0125] at `alpha=60` (block bootstrap; the `alpha=0` t-interval is [-0.166, +0.001]). The two `alpha` settings reuse the same walls and weights, so they are correlated, not two independent replications. They were run with the call-shanten code before the A-1 fix: `cur_sh` then used the meld-blind `Shanten.number` also for already-open hands, so on those hands the guard could block advancing calls. The current `call_shanten.py` does not reproduce these runs bit-for-bit.
- **`T1'` (2026-12-04, [pre-registration](PREREG_T1_PRIME_20261204.md)).** Two training arms resumed from `step5_pool_45m` with `--obs-version v6`, training seed `20261207`, 2,700 s each; the single variable is `--train-call-shanten-guard` (`off` / `advance_or_tenpai`). Actor SHA-256 prefixes: `T1'-Ctrl` `df5402b19a456a51`, `T1'-Treat` `32831daeac41ca3a`. Internal Dev Ladder: `ladder_t1p_treat_vs_ctrl_guarded_4096h.json` (both with the inference guard, `alpha=0`): mean rank 2.5043 [2.4723, 2.5364], pt +1.18 [-1.29, +3.59], `p=0.7968` (no detectable difference).
- **Dev-1000 (1.1M, key 2026120501).**
  - **2026-12-04 (3 reports, 1,000 blocks, `alpha=60`):** `v5` initial (2.9075), `T1'-Ctrl` (2.7803), `T1'-Treat` (2.7652).
  - **2026-12-05 (4 decomposition reports R1–R4, 1,000 blocks):** R1 `T1'-Treat` `alpha=0` guard v1 (2.7643), R2 `T1'-Treat` `alpha=60` guard v1 with logs (2.7652, exact reproduction), R3 `v5` initial `alpha=60` guard v1 (2.8973), R4 `step5_pool` `alpha=60` guard v1 (2.7925).
  - **2026-12-06 (3 full 1,000-block reports + 1 prefix 100-block diagnostic, all `alpha=0`):** T2a `T1'-Treat` guard v2 `advance_normal_or_yakuhai` (2.7625), `T2b-Treat` 2 h CRN guard v2 (2.7245, actor SHA-256 prefix `3fc0d2d61a0e5694`), `T2b-Ctrl` 2 h no-CRN guard v2 (2.7600), and D0-b `T2b-Treat` guard off on the first 100 blocks (`1,100,000 .. 1,100,099`, 400 games: 2.8350 vs 2.7775 with guard v2 on the same prefix).
  - The range stays ACTIVE DEV: further runs are allowed but are development results.
- **`T2b` (2026-12-06, 2-hour CRN control).** Two arms resumed from `T1'-Treat` with `--obs-version v6`, `--train-call-shanten-guard advance_normal_or_yakuhai`, training seed `20261208`, 7,200 s each; single variable is CRN (`crn_every=4, crn_coef=1.0, crn_call_coef=1.0` vs `crn_every=0`). Paired Dev-1000 diff (`T2b-Treat − T2b-Ctrl`): `Δrank = -0.0355 [-0.0768, +0.0065]` (1 seed, inconclusive on rank), `Δpt = +3.85 [+0.60, +7.05]`. See [MAHJAX_RESEARCH_20261206.md](MAHJAX_RESEARCH_20261206.md).
- **2026-12-04 holdout (2M, key 2026120401).** Exactly four reports: `crnv2_2h` and `step5_pool`, each at `alpha=0` and `alpha=60`. The two checkpoints were chosen after seeing development results, and the v5 initial checkpoint was not run. The range is retired: any further run on it would be development use.

## Other fixed seeds (not evaluation walls) / 評価牌山以外の固定seed

| Seed | Where | Role |
| --- | --- | --- |
| `999,900` (`seed_key` `2026120499`, libriichi namespace, 1 block = 4 hanchans) | `eval_vs_mortal_libriichi.py --self-test` | Parity + 1-block arena smoke test ([`self_test_parity_report.json`](../colab_mahjax_v1/results/20261204/self_test_parity_report.json), 2026-12-04, `step5_pool_45m`, `risk_alpha=60`, `--parity-games 4`; `self_test: true`, all mismatch counts 0, `fallback_count = 0`). Outside every evaluation range by design (rule 1); not an evaluation result. Run once. |
| `777` (`--parity-seed`; game `g` uses `PRNGKey(777 + g)`, i.e. `PRNGKey(777)`, `PRNGKey(778)` for the default `--parity-games 2` and `PRNGKey(777)` .. `PRNGKey(780)` for `--parity-games 4`; `numpy.default_rng(777)`) | `eval_vs_mortal_libriichi.py --self-test` | Parity check of the mjai state tracker / features / action mapping against true Mahjax states. Only executed with `--self-test`; the saved arena reports record the default but did not run it (`self_test: false`). Run with `--parity-games 4` for `self_test_parity_report.json` and for [`self_test_v6_trained_parity.json`](../colab_mahjax_v1/results/20261204/self_test_v6_trained_parity.json) (2026-12-04, trained `T1'-Treat`, `v6`, `--call-shanten-guard advance_or_tenpai`, `--skip-arena`: 3,482 decisions and 3,482 call-shanten checks, all mismatch counts 0). The latter's `args.seed_start = 1000000` / `seed_key = 2026120301` are recorded defaults only: with `--skip-arena` no arena game was played, so it is not a Dev-100 use. |
| `12345` | trainers, `grp_val_r2` | Fixed key for GRP validation R² on the side buffer. |
| `20261203` | `eval_vs_mortal_libriichi.py` `block_stats` | Bootstrap resampling RNG (10,000 resamples). |
| `20261204` | `eval_ladder_mahjax.py`, `paired_block_diff.py` | Bootstrap resampling RNG (10,000 resamples). |
| `20261202` .. `20261217`, `20261290` .. `20261291` (`--seed`) | trainers | Training seeds: PPO / Phase 2 (`20261202`), B++ v2-v5 lineage and `v6-MoE` (`20261203`), `step4_*` (`20261204`), `step5_pool`, `step6_pool_fcall25` (`20261205`), `step7_pool_dora_2h` (`20261206`), `T1'-Ctrl` and `T1'-Treat` (`20261207`, both arms), `T2b-Treat` and `T2b-Ctrl` (`20261208`, both arms), `20261209` (reserved). **Phase 1 `HakuZero-v7` D-24 Ablation Ladder (pre-registered 2026-12-06, fresh init, `anchor=0`, `guard=off`, `pass_init_bias=1.5`):** `20261210` (`step1_v6net_v6feat_fresh_2h`: v6 net + v6 obs), `20261211` (`step2_v6net_v7feat_fresh_2h`: 1-var obs `v7`), `20261212` (`step3_v7net_v7feat_fresh_2h`: 1-var arch `Tile-Transformer v7` + `drop_greedy_ukeire`), `20261213` (`v7_step3b_v7net_stab_v7feat_fresh_2h`: stabilized `v7net` + `z-loss 1e-4` + `aux_outcome 0.05` + 3 opts), `20261214` (`v7_step4_v6net_v7feat_omnicritic_opt_fresh_2h`: `v6net` + `obs v7` + `--use-omniscient-critic` training-only critic + `--compact-update --no-skip-forced`, 100% public actor). **Phase 2–3 `HakuZero-v7` Scaling:** `20261215` (`v7_phase2_v6net_v7feat_cont_2h`: resume from Step 2 `2.8410`, missing self-def/CRN/ent-low/late0.15 -> `2.8760`), `20261216` (`v7_phase2b_v6net_v7feat_crn_def_2h`: resume from Step 2 `2.8410` with full `HakuZero-v6` recipe -> `2.8010`, `vs_bplus=2.469`), `20261217` (`v7_phase3_v6net_v7feat_crn_def_8h`: 8-hour = `28800s` continuation from Phase 2b `2.8010`, `lr=1.5e-4`, `ent 0.003->0.002`, `call_ent 0.006->0.003`, `self_def=0.2/60`, `crn_every=4/1.0/1.0`, `late_game_frac=0.15`, `guard=advance_normal_or_yakuhai`, `--compact-update --no-skip-forced`, hourly checkpoints). **Isolated Perfect-Info / Oracle RL side-study (`IS_ORACLE_CHEAT_MODEL=True`, never mixed into fair benchmarks or RiichiLab):** `20261290` (`v7_oracle_l4_2h`: Tile-Transformer v7 + `--obs-version v7_oracle`, Colab T4 fallback, 7200s, 269 iters), `20261291` (`v7_oracle_local_3080ti_cont_2h`: resume from `v7_oracle_l4_2h` on local RTX 3080 Ti with `--compact-update --no-skip-forced`, 7200s, zero-leak isolated). Smoke/throughput seed `99000001` used strictly outside evaluation/checkpoint retention (`/tmp/v7_bench`). Training walls come from `jax.random.split` of `PRNGKey(seed)`, not from the integer ranges above. |
| `55,500,000` | `riichilab_bot.py --mode validate` | Single-game RiichiLab validation match (`riichilab_validate_report.json`, 2026-12-06, `T2b-Treat`, `fallback_count=0`, `exceptions=0`). Outside every evaluation range; not an evaluation benchmark. |

## Rules / 運用ルール

1. **Register before use.** A new range is added to this table, with purpose and status, before the first run. Smoke tests and debugging use seeds outside every range listed here.
2. **Dev sets are for development.** Results on Training Dev, the Internal Dev Ladder, Dev-100 and Dev-1000 may be reused freely, but are reported as development results and are not the final basis for adopting a model.
3. **Sealed holdout protocol** (`3,000,000 .. 3,000,999`, key `2026120601`):
   - Before the run, pre-register in this file (or a linked, dated document) the SHA-256 of every actor file to be evaluated, one inference setting per actor (e.g. `risk_alpha` and all other risk-decoding flags), the block count (1,000) and the primary metric (paired mean-rank difference with a block bootstrap interval).
   - Include the `v5` initial 45-minute checkpoint as the baseline.
   - Run each registered (actor, setting) pair exactly once. No re-runs after seeing results, no additional settings.
   - Publish every pre-registered result, including unfavourable ones, then mark the range **CONSUMED / RETIRED**.
4. **Retired ranges stay retired.** Re-running a consumed holdout is development use and must be labelled as such.
5. **Provenance.** Each evaluation report records its seed range in `args` / `protocol`, and, from 2026-12-04 onward, `provenance` (code commit, script SHA-256, checkpoint SHA-256, Mahjax / JAX versions). Earlier reports were not regenerated; see [ERRATA](ERRATA.md).
