# Errata and known limitations

Corrections to published code and results. Entries are never removed; affected results stay published with a pointer here.

## E1 (found 2026-12-04, fixed in source, affected runs NOT yet rerun): risk penalty written to RIICHI instead of TSUMOGIRI in the trainer

**What was wrong.** `phase2d_arm_bplusplus_v2.py` carried its own copy of the aux_def deal-in risk penalty for "self-derived defensive opponents" (`--self-def-frac`). It penalised action index `72` with the comment `Action.TSUMOGIRI == 72`. In Mahjax 0.3.3 `TSUMOGIRI` is `71` and `72` is `RIICHI`.

**Effect.** The penalty is only non-zero at own shanten >= 1, where RIICHI is not legal, so the misdirected term landed on a masked action. The actual effect is an omission: for these opponents the tsumogiri discard was never risk-penalised, while hand discards (0..33, red fives) were. In a CPU random-play check (`check_risk_decode.py --env`: 64 tables x 600 steps) TSUMOGIRI was legal in 91.4% of shanten >= 1 discard decisions, and RIICHI was legal at shanten >= 1 in 0 of 8 RIICHI-legal decisions (small sample; the rule-based argument is the main evidence). The intended "folding" opponents could therefore always discard the drawn tile unpenalised, i.e. they were weaker defenders than designed.

**Not affected.** Inference-time risk adjustment (`alpha=60` etc.) in `eval_vs_mortal_libriichi.py` and `eval_ladder_mahjax.py` always used `int(Action.TSUMOGIRI)`. The evaluation protocol and all reported evaluation numbers are computed correctly for the checkpoints as trained.

**Affected training runs** (every run with `self_def_frac > 0`, as recorded in each report's `args`):

| Run | `self_def_frac` / `alpha` |
| --- | --- |
| `phase3_bplusplus_v5_local_2700s` (v5 initial 45 min) | 0.25 / 80 |
| `phase3_bplusplus_v5_cont3h` | 0.40 / 80 |
| `phase3_bplusplus_v5_crn_90m` | 0.20 / 60 |
| `phase3_bplusplus_v5_crn_v2_2h` | 0.20 / 60 |
| `phase3_v6_moe_crn_60m_colab` | 0.20 / 60 |
| `step4_ctrl_45m`, `step4_treat_45m`, `step5_pool_45m`, `step6_pool_fcall25_45m` | 0.20 / 60 |
| `step7_pool_dora_2h` (already running when E1 was fixed) | 0.20 / 60 |

These checkpoints were trained against a mis-specified opponent mix. Comparisons among them (all share the defect) remain internally consistent, but none of them tests the opponent design described in the text, and the size of the effect on playing strength is unknown. They have not been rerun. Runs without `--self-def-frac` (B++ v1-v4.1 and earlier) are unaffected.

**Later runs on top of affected parents.** The pre-registered `T1'` arms (`t1p_ctrl_v6_guardoff_45m`, `t1p_treat_v6_guardon_45m`, 2026-12-04) were trained with the fixed `risk_decode.py` (SHA-256 prefix `2488b8cec58e`, recorded in each report) and `self_def_frac = 0.2`, but they resume from `step5_pool_45m`. Only their own 2,700 s stage is E1-fixed; the 31,505.3 s of parent lineage up to `step5_pool` was trained under E1. They are therefore not a rerun of the affected runs, and their comparison with the v5 initial checkpoint does not measure the effect of the fix.

**Fix.** The penalty now lives in one module, `colab_mahjax_v1/risk_decode.py`, used by the trainer, the ladder and the external evaluator, with named action/feature constants asserted at import. `check_risk_decode.py` compares it with an independent reference and shows that the legacy copy differs on exactly the TSUMOGIRI and RIICHI columns.

## E2: two risk-decoding implementations (fixed)

The ladder and the external evaluator had separate copies. With the defaults used for every published run (`risk_alpha_sh1 = -1`, `risk_alpha_tenpai = 0`, `risk_threat_thresh = 0`) they were numerically equivalent, so no published number changes; the ladder lacked the per-shanten alpha and threshold options. Both now call `risk_decode.apply_deal_in_risk` and accept the same flags.

## E3: CRN auxiliary target is not an unbiased advantage estimate (documentation corrected, behaviour unchanged by default)

The module docstring claimed the estimator was "mathematically unbiased". It is not:

1. Only the live wall is permuted. The opponents' true concealed hands and the dead wall are held fixed in all K worlds, so the target conditions on hidden state rather than on the acting player's information.
2. Rollouts are greedy for all seats, not samples from the training policy.
3. The dama branch forbids RIICHI for the branching seat for the rest of the round ("sustained dama"), which is not the value of declining riichi once under the current policy.

All CRN runs published so far (`v5_crn_90m`, `v5_crn_v2_2h`, `v6_moe_crn_60m`) used this definition. A `--crn-dama-mode one_turn` option now exists; the default stays `sustained` so old commands reproduce old behaviour. A version that resamples opponent hands has not been implemented or compared.

## E4: presentation issues in the 2026-12-04 update (corrected)

- Two of the ten ladder comparisons were missing from the tables (`step6_pool_fcall25` vs `step4_treat`, and the intermediate `step6 it242` checkpoint vs `crnv2_2h`). All ten are now listed.
- Bootstrap p-values were printed as `0.0000`; with 10,000 resamples the correct statement is `< 0.0001`. All ladder comparisons reuse the same 1,024 wall seeds and no multiplicity correction is applied.
- The lead paragraph emphasised the best of four holdout numbers. The holdout was run on two checkpoints x two inference settings chosen after seeing development results; the v5 initial checkpoint was not run on it.
- Internal ladder and external results disagree in places: `step5_pool` beats `crnv2_2h` on the ladder, but on the 400-game development set against Mortal V4 its point estimate is not better than the much earlier v5 initial checkpoint (see the December 4 update).

## E5: result JSONs lacked code / checkpoint provenance (fixed for new outputs, old JSONs not regenerated)

Until 2026-12-04 the result JSONs did not record the code commit, the parent-checkpoint hash or the training time accumulated over the resume chain, so the "training time" of a continued run excluded its ancestors.

- **Fix (new outputs only).** `colab_mahjax_v1/provenance_meta.py` adds a `provenance` block to the reports of `phase2d_arm_bplusplus_v2.py`, `eval_ladder_mahjax.py` and `eval_vs_mortal_libriichi.py`: Git commit and dirty flag (`null` outside a Git checkout), script SHA-256, Mahjax / JAX versions, environment id and round modes; the ladder also records both actor SHA-256s, the trainer the `risk_decode.py` SHA-256. The trainer additionally records `provenance.lineage` (parent actor / critic SHA-256, ancestors' summed `train_sec_used`, `lineage_chain_complete`) and a top-level `cumulative_lineage_train_sec`. Values are captured at start-up, so they describe the code and parent checkpoint actually loaded.
- **Existing JSONs are unchanged.** Cumulative times for the published v5 lineage were reconstructed from the saved reports and are tabulated in the [December 4 update](MAHJAX_RESEARCH_20261204.md) (`step5_pool`: 31,505.3 s along the resume chain; 33,305.6 s including the B+ anchor opponent). `step7_pool_dora_2h` was started before this change and its report will not contain the new fields.
- **Limits.** Runs resumed from `/content/resume` on Colab (`v6-MoE`, B++ v3 continuation) cannot be traced; the lineage walk reports `lineage_chain_complete: false` in such cases. Frozen opponents (`--anchor-params`, `--arm-b-params`, `--arm-bplus-params`) are recorded by path only, not by hash.

## E6 (second external review, 2026-12-04): research_os accepted unknown rule operators (fixed)

`evaluate_metric_rules` skipped any operator it did not recognise (a typo, or `!=`), so such a clause counted as satisfied and a rule could return PASS wrongly. Unknown operators are now rejected when a spec is frozen and evaluate to INVALID; `!=` is supported; `research_os/test_os.py` covers both. The December Mahjax experiments were not run through this DAG, so no published verdict depended on it; conversely, the holdout discipline for those experiments rests on the Markdown [seed ledger](SEED_LEDGER.md), not on enforced tooling.

## E7: training reports carried fixed labels (fixed for new outputs)

Every report from `phase2d_arm_bplusplus_v2.py`, including v5 and v6-MoE runs, said `'arm': 'B++v2'` and `'aux_heads_in_actor_params': False`. Both are now derived from the actor parameters. Published JSONs keep the old labels; use `features.actor_arch` / `actor_params` to identify the model.

## E8: remaining index-by-number reads (fixed)

`fast_observe_v5` read the shanten feature as `gf4[FAST_GLOB_DIM]` and the min-shanten plane as `FAST_TILE_CHANNELS + 1`; both happened to equal the right columns (43 and 19). They and the context offsets (`ctx[:, 4..7]`) are now named constants. Values are unchanged, so no result is affected; the older `phase2b` / `phase2c` trainers still use numeric context offsets.

## E9: D1 call-shanten guard used a meld-blind current shanten for already-open hands (fixed before `T1'`)

The first version of the call-shanten guard computed the caller's current shanten `cur_sh` with Mahjax's `Shanten.number` also for hands that already held a meld. That function ignores melds and takes the minimum over normal, seven-pairs and thirteen-orphans forms, but the latter two cannot be completed once a meld exists, so on such hands an advancing call could look like a worsening one and be blocked. The fix (A-1) uses the normal-form shanten as soon as the hand holds any meld; the published `call_shanten.py` (SHA-256 prefix `f11d79b28ce1`) contains it and `check_call_shanten.py` tests it.

**Affected results.** The three D1 reports (`ladder_d1_step7_guard_vs_raw_4096h.json`, `eval_mortal_d1_step7_90m_guard_a0_400h.json`, `eval_mortal_d1_step7_90m_guard_a60_400h.json`) were produced with the old version and predate `module_sha256s`, so the exact module cannot be identified from the JSON; the current code does not reproduce them bit-for-bit. The `T1'` training runs, the `T1'` ladder, the three Dev-1000 reports and `self_test_v6_trained_parity.json` all record `call_shanten.py` `f11d79b28ce1` (fixed). The D1 numbers are kept as published, labelled as pre-fix.

## Interpretation limits that the tables do not show

1. **Ladder p-values compare two checkpoints, not two methods.** Each condition has one training seed. `step4_treat` vs `step4_ctrl` bundles five setting changes, and because the budget is wall-clock time the two arms saw 382,156 vs 316,154 round episodes (+21%) in the same 2,700 s.
2. **Internal vs external disagreement is confounded.** Opponent family (own lineage vs Mortal) and simulator / rules (Mahjax vs libriichi) change together. Own checkpoints have not been played against each other in libriichi.
3. **The inference-time risk adjustment is probably a development-set selection effect.** `alpha=60` was chosen on the development seeds, where it moved the v5 initial checkpoint by -0.1225 (2.9275 to 2.8050). On the holdout it moved `crnv2_2h` by +0.0075 (2.8250 to 2.8325) and `step5_pool` by -0.0075 (2.7975 to 2.7900). Treat `alpha=0` as the primary setting.
4. **CRN auxiliary loss, beyond E3.** State selection takes the first valid rows in environment order (biased to low-index, self-play environments) and keeps only the last matching state in the harvest window; the confidence weight uses a K=16 standard error with `ddof=0`, and `tau=0.05` sharpens targets, so noisy estimates can receive strong targets; the update shares the PPO Adam state.
5. **Latency.** `per_decision_p50/p99` (about 1.7 / 4 ms) is batch time divided by batch size. A single batched call is p50 about 12 ms, p99 about 20 ms (`react_batch_call_*`), plus a first-call JIT of 2.5-2.9 s. All are far below the 1.5 s target, but only the batch-call figures are per-call latencies.
6. **Reference opponent.** Mortal V4 here is one third-party checkpoint (`mortal_582500`), whose absolute strength is not calibrated; 2.50 means parity with that checkpoint only.
7. **Randomness.** Policy sampling defaults to the `rbg` PRNG, which is not guaranteed identical across devices or batch shapes; runs are not bitwise reproducible across machines.
8. **Bundled Dev-1000 comparisons.** `T1'-Ctrl` / `T1'-Treat` versus the v5 initial checkpoint (-0.1273 / -0.1423 on 1,000 blocks) bundle further lineage training (E1-affected up to `step5_pool`), the E1-fixed `T1'` stage, the `v6` call-shanten features and the inference-time guard, which the v5 initial run did not use. Only `T1'-Treat − T1'-Ctrl` (-0.0150 [-0.0560, +0.0258], one training seed) is a one-variable comparison, and it is inconclusive. All Dev-1000 runs used `alpha=60`; the primary setting `alpha=0` of item 3 has not been evaluated there. The v5 initial checkpoint scored 2.8050 on Dev-100 and 2.9075 on Dev-1000 at `alpha=60`, which supports reading item 3 as a development-set selection effect.
9. **History.** The repository has few commits; the code that produced the December 2-3 results cannot be pinned to a commit. Weights are not published and no license is granted. Commits from December 4 on were made with an AI coding agent (Devin) under the owner's direction; "audited" in earlier wording refers to the owner's own review plus AI-assisted review, not an independent third-party audit.

## Open items

- Frozen training / evaluation opponents are identified by path, not SHA-256. Evaluation seed ranges and holdout status are tracked in the [seed ledger](SEED_LEDGER.md).
- E1-affected runs have not been retrained from scratch with the fixed code; `T1'` only continues an affected parent (see E1).
- `T1'` has one training seed. Its pre-registered primary comparison was inconclusive, so the reserved replication seed `20261208` has not been used.
- The sealed holdout (`3,000,000 .. 3,000,999`) has not been run; Dev-1000 results are development results.
- The 35.0% non-advancing-call figure of the D-26 diagnosis is transcribed from the `diag_call_shanten_logs.py` run output; the game logs and that output were not kept and cannot be recomputed from published files.
- Bridge parity (C-20): self-test records with `self_test: true` are now published (`colab_mahjax_v1/results/20261204/self_test_parity_report.json`, `self_test_v6_trained_parity.json`), both with all mismatch counts 0. The arena reports themselves still record `self_test: false`; parity is established by these separate runs, not inside each evaluation.
