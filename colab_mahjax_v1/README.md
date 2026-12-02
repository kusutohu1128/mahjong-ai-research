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
