# Seed ledger / 評価seed台帳

Every evaluation wall-seed range used or reserved by this project, with its status. A range is never reused for a different purpose, and a holdout is never returned to ACTIVE after it has been run. Last updated 2026-12-04 (JST).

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
| `1,100,000 .. 1,100,999` | `2026120501` | libriichi | Large external development set vs 3× Mortal V4 (Dev-1000), sized to resolve mean-rank differences of about 0.06 / 順位差 ≈0.06 検出用 | 1,000 blocks = 4,000 hanchans | **ACTIVE DEV** - 3 saved reports (2026-12-04, below); development use only, never the final basis for adopting a model |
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
- **Dev-1000 (1.1M, key 2026120501).** Exactly three saved reports, all 1,000 blocks, all `alpha=60`, all on 2026-12-04: `eval_mortal_dev1000_v5_45m_a60_4000h.json` (v5 initial 45 min, `7410c0bf3f08f46d`, guard off), `eval_mortal_dev1000_t1p_ctrl_guard_a60_4000h.json` and `eval_mortal_dev1000_t1p_treat_guard_a60_4000h.json` (inference guard `advance_or_tenpai`). Mean rank 2.9075 / 2.7803 / 2.7653. Paired differences: `T1'-Treat − T1'-Ctrl` -0.0150 [-0.0560, +0.0258] (pre-registered primary comparison, inconclusive); `T1'-Ctrl −` v5 initial -0.1273 [-0.1715, -0.0835]; `T1'-Treat −` v5 initial -0.1423 [-0.1845, -0.0995] (bundled comparisons). The `T1'` pre-registration names only the two `T1'` arms; the v5 initial run is an added reference baseline, not part of the pre-registered criterion. The range stays ACTIVE DEV: further runs are allowed but are development results.
- **2026-12-04 holdout (2M, key 2026120401).** Exactly four reports: `crnv2_2h` and `step5_pool`, each at `alpha=0` and `alpha=60`. The two checkpoints were chosen after seeing development results, and the v5 initial checkpoint was not run. The range is retired: any further run on it would be development use.

## Other fixed seeds (not evaluation walls) / 評価牌山以外の固定seed

| Seed | Where | Role |
| --- | --- | --- |
| `999,900` (`seed_key` `2026120499`, libriichi namespace, 1 block = 4 hanchans) | `eval_vs_mortal_libriichi.py --self-test` | Parity + 1-block arena smoke test ([`self_test_parity_report.json`](../colab_mahjax_v1/results/20261204/self_test_parity_report.json), 2026-12-04, `step5_pool_45m`, `risk_alpha=60`, `--parity-games 4`; `self_test: true`, all mismatch counts 0, `fallback_count = 0`). Outside every evaluation range by design (rule 1); not an evaluation result. Run once. |
| `777` (`--parity-seed`; game `g` uses `PRNGKey(777 + g)`, i.e. `PRNGKey(777)`, `PRNGKey(778)` for the default `--parity-games 2` and `PRNGKey(777)` .. `PRNGKey(780)` for `--parity-games 4`; `numpy.default_rng(777)`) | `eval_vs_mortal_libriichi.py --self-test` | Parity check of the mjai state tracker / features / action mapping against true Mahjax states. Only executed with `--self-test`; the saved arena reports record the default but did not run it (`self_test: false`). Run with `--parity-games 4` for `self_test_parity_report.json` and for [`self_test_v6_trained_parity.json`](../colab_mahjax_v1/results/20261204/self_test_v6_trained_parity.json) (2026-12-04, trained `T1'-Treat`, `v6`, `--call-shanten-guard advance_or_tenpai`, `--skip-arena`: 3,482 decisions and 3,482 call-shanten checks, all mismatch counts 0). The latter's `args.seed_start = 1000000` / `seed_key = 2026120301` are recorded defaults only: with `--skip-arena` no arena game was played, so it is not a Dev-100 use. |
| `12345` | trainers, `grp_val_r2` | Fixed key for GRP validation R² on the side buffer. |
| `20261203` | `eval_vs_mortal_libriichi.py` `block_stats` | Bootstrap resampling RNG (10,000 resamples). |
| `20261204` | `eval_ladder_mahjax.py`, `paired_block_diff.py` | Bootstrap resampling RNG (10,000 resamples). |
| `20261202` .. `20261207` (`--seed`) | trainers | Training seeds: PPO / Phase 2 (`20261202`), B++ v2-v5 lineage and `v6-MoE` (`20261203`), `step4_*` (`20261204`), `step5_pool`, `step6_pool_fcall25` (`20261205`), `step7_pool_dora_2h` (`20261206`), `T1'-Ctrl` and `T1'-Treat` (`20261207`, both arms). **Reserved:** `20261208` for a second independent learning seed (D-25); not yet used. The `T1'` pre-registration planned to use it for replication only if the primary comparison was non-null, which it was not. Training walls come from `jax.random.split` of `PRNGKey(seed)`, not from the integer ranges above. |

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
