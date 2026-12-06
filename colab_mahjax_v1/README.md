# JAX / Mahjax research snapshot

Source selected from the Dec 2 research working tree. Local absolute workspace paths in launchers were made relative for publication. The current PPO implementation is the per-player GAE revision, not the earlier v1 implementation. Older numerical reports are retained to show the comparison; exact historical source revisions and all original weights are not included.

Upstream environment: [Mahjax](https://github.com/nissymori/mahjax), version 0.3.3 (Apache-2.0 upstream). Use an accelerator-specific JAX installation as appropriate. TPU behavior has not been validated by this release.

## Example command (fresh training, not exact reproduction)
```sh
python colab_mahjax_v1/mahjax_ppo_v1.py --out-dir /tmp/mj-ppo \
  --num-envs 256 --rollout-len 128 --num-updates 300 \
  --eval-every 50 --eval-games 256 --minibatch-size 1024
```

Phase 2 trainers accept a locally generated compatible frozen PPO checkpoint:
```sh
python colab_mahjax_v1/phase2_ab_trainer.py --arm B --train-seconds 600 \
  --eval-seeds 32 --v2-params /tmp/mj-ppo/mahjax_ppo_v1_params.pkl --out-dir /tmp/mj-b
python colab_mahjax_v1/phase2b_arm_bplus.py --train-seconds 600 --eval-seeds 32 \
  --v2-params /tmp/mj-ppo/mahjax_ppo_v1_params.pkl \
  --arm-b-params /tmp/mj-b/actor_params_B.pkl --out-dir /tmp/mj-bplus
```

Only load trusted local pickle files. The phase 1 diagnostic uses Colab paths and expects a compatible local checkpoint in that environment. The selected Colab launchers require separate CLI installation, credentials, and compute authorization; they are not executed by the mock tests. Published commands are illustrative and have not been rerun end-to-end for this snapshot.

Reports in `results/` are copied from recorded experiments, with nonportable function repr strings removed from the Phase 1 report and private paths/receipts omitted from the older campaign verdict summary. Seed-cluster confidence intervals are exploratory; a single training root cannot establish robustness. Training episodes for single-round arms are **rounds**, not hanchan.

## December 3 extension

The latest source includes B++ trainers, public river attention, v3/v4/v5 observation features, CRN branching, diagnostic scripts and the independent-engine evaluator. See [December 3 research](../docs/MAHJAX_RESEARCH_20261203.md). The evaluator requires a separately obtained compatible Mortal implementation, libriichi build and checkpoint, plus locally generated actor weights. No third-party weights or binaries are distributed. The current source is not a pinned historical source snapshot for every report.

The standalone `bench_tpu_workload.py` contains only the workload extracted from the recorded TPU benchmark driver; it does not allocate VMs. Run it only in an appropriately provisioned environment. The original account-specific provisioning script and raw TPU report are not distributed. The new reports remove private paths, per-game records and wall-seed lists; aggregate and block-level metrics are retained where present.

## December 4 extension

Adds `phase3_moe_modules.py` (4-expert Soft-MoE actor upgrade), `eval_ladder_mahjax.py` (4,096-game pure-JAX Duplicate internal ladder), `test_step2_foundation.py`, trainer updates for controlled adaptive-KL/pool experiments, and sanitized reports under `results/20261204/` including 400-game unseen holdout external evaluations (`seed_start=2000000`) and 4,096-game ladder results. See [December 4 research](../docs/MAHJAX_RESEARCH_20261204.md).

## December 4 (late): call-shanten guard, `T1'` and Dev-1000

`call_shanten.py` (post-call shanten, kuikae-aware, used for the `v6` observation and for `--call-shanten-guard` / `--train-call-shanten-guard`), `diag_call_shanten_logs.py` and `check_call_shanten.py` were added earlier. `results/20261204/` now also contains the D-26 / D1 diagnostics and reports, the pre-registered `T1'` training reports and ladder, the three 4,000-game Dev-1000 external evaluations and two `--self-test` parity records. See [December 4 research](../docs/MAHJAX_RESEARCH_20261204.md) and the [`T1'` pre-registration](../docs/PREREG_T1_PRIME_20261204.md).

## Corrections (December 4)

`risk_decode.py` is the only implementation of inference/opponent risk decoding; run `python check_risk_decode.py` (CPU, add `--env` for the Mahjax legality check). `paired_block_diff.py NEW.json OLD.json` reproduces the paired block-bootstrap differences quoted in the docs. Training runs with `--self-def-frac > 0` made before this fix are affected by [erratum E1](../docs/ERRATA.md). `crn_branch_module.py` is a variance-reduction heuristic, not an unbiased estimator (E3).

`provenance_meta.py` adds a `provenance` block (Git commit / dirty flag, script and checkpoint SHA-256, Mahjax / JAX versions, environment id) to the reports of `phase2d_arm_bplusplus_v2.py`, `eval_ladder_mahjax.py` and `eval_vs_mortal_libriichi.py`; the trainer also records parent-checkpoint hashes and `cumulative_lineage_train_sec` along the resume chain (erratum E5). Its unit tests are in `test_step2_foundation.py`. Evaluation seed ranges are listed in the [seed ledger](../docs/SEED_LEDGER.md).

## December 5–6 extension

Adds guard v2 (`advance_normal_or_yakuhai` in `call_shanten.py`), deep Dev-1000 and Phase 0 diagnostic scripts (`diag_dev1000_deep.py`, `test_diag_dev1000_deep.py`, `diag_yaku_audit_dev1000.py`, `diag_phase0_opus_followup.py`, `diag_d0e_early_rule.py`), and the RiichiLab online WebSocket bot (`riichilab_bot.py`, `test_riichilab_bot.py`). Sanitized reports for Dev-1000 R1–R4, T2a, T2b (2 h CRN vs no-CRN control), D0-b, Phase 0 Q-regret / saturation diagnostics, and RiichiLab validation are stored under `results/20261206/`. See [December 5–6 research notes](../docs/MAHJAX_RESEARCH_20261206.md).
