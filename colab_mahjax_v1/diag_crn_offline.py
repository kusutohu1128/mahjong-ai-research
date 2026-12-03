"""Opus Step 1 Offline Go/No-Go Gate for Training-Time CRN Branching Advantage.

Runs purely on CPU (zero conflict with local GPU training) on real v5 self-play states:
  1. Collects Riichi-legal states and Call-legal states from v5 (45m) self-play.
  2. Runs crn_riichi_vs_dama(K=16) and crn_call_vs_pass(K=16).
  3. Checks Opus's two Go/No-Go criteria:
     (a) Split-half (first 8 vs last 8 worlds) sign agreement rate (overall & when |A_crn| > se)
     (b) Dama-preferred fraction (A_crn < 0) on yaku-bearing bad-wait tenpai vs no-yaku tenpai
     (c) Pass-preferred fraction on Call-legal states
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import jax
import jax.numpy as jnp
import numpy as np
from mahjax.common.action import Action

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import mahjax  # noqa: E402
from fast_mahjax import (  # noqa: E402
    GC_BAD_WAIT,
    GC_CALL_CONFIRMS_YAKU,
    GC_GOOD_WAIT,
    GC_HAS_NONRIICHI_YAKU,
    fast_observe_river_tokens,
    fast_observe_v5,
    load_shanten_cache_flat,
    step_skip_forced,
)
from phase2_ab_trainer import masked_logits  # noqa: E402
from phase3_v4_modules import actor_apply_v4  # noqa: E402
from crn_branch_module import (  # noqa: E402
    _A_PASS,
    _A_RIICHI,
    _CALL_MASK,
    crn_call_vs_pass,
    crn_riichi_vs_dama,
)


def main():
    t0 = time.perf_counter()
    ckpt_dir = _HERE / 'phase3_bplusplus_v5_local_2700s'
    ap = pickle.load(open(ckpt_dir / 'actor_params_Bplusplus_v2.pkl', 'rb'))
    gtp = pickle.load(open(ckpt_dir / 'grp_target_params_Bplusplus_v2.pkl', 'rb'))
    sc = load_shanten_cache_flat()

    env = mahjax.make('red_4p', round_mode='single', order_points=[0, 0, 0, 0])
    init_v = jax.jit(jax.vmap(env.init))
    step_v = jax.jit(jax.vmap(lambda st, a, k: step_skip_forced(env, st, a, k)))
    obs_v = jax.jit(jax.vmap(lambda st: fast_observe_v5(st, sc)))
    tok_v = jax.jit(jax.vmap(fast_observe_river_tokens))

    @jax.jit
    def act_v(ap_, st, key):
        tf, gf = obs_v(st)
        tok, tid, tv = tok_v(st)
        lg, _, _ = actor_apply_v4(ap_, tf, gf, tok, tid, tv)
        ml = masked_logits(lg, st.legal_action_mask)
        a = jax.random.categorical(key, ml)
        return a, gf

    # Collect 48 Riichi-legal states and 48 Call-legal states
    riichi_states, riichi_meta = [], []
    call_states, call_meta = [], []
    target_n = 48
    key = jax.random.PRNGKey(20261203)
    n_envs = 32
    key, ki = jax.random.split(key)
    st = init_v(jax.random.split(ki, n_envs))

    for step in range(250):
        if len(riichi_states) >= target_n and len(call_states) >= target_n:
            break
        key, ka, ks, kr = jax.random.split(key, 4)
        a, gf = act_v(ap, st, ka)
        mask_np = np.asarray(st.legal_action_mask)
        gf_np = np.asarray(gf)
        term_np = np.asarray(st.terminated)
        for i in range(n_envs):
            if term_np[i]:
                continue
            if len(riichi_states) < target_n and mask_np[i, _A_RIICHI]:
                # Extract single unbatched state
                st_i = jax.tree_util.tree_map(lambda x: x[i], st)
                riichi_states.append(st_i)
                riichi_meta.append({
                    'has_yaku': bool(gf_np[i, GC_HAS_NONRIICHI_YAKU] > 0.5),
                    'bad_wait': bool(gf_np[i, GC_BAD_WAIT] > 0.5),
                    'good_wait': bool(gf_np[i, GC_GOOD_WAIT] > 0.5),
                })
            if len(call_states) < target_n and mask_np[i, _A_PASS] and mask_np[i, int(Action.PON):int(Action.CHI_R_RED) + 1].any():
                if step % 3 == 0:
                    st_i = jax.tree_util.tree_map(lambda x: x[i], st)
                    call_states.append(st_i)
                    call_meta.append({
                        'call_confirms_yaku': bool(gf_np[i, GC_CALL_CONFIRMS_YAKU] > 0.5),
                    })
        st, _ = step_v(st, a, jax.random.split(ks, n_envs))
        # Reset terminated envs
        done = st.terminated
        if bool(jnp.any(done)):
            st_new = init_v(jax.random.split(kr, n_envs))
            st = jax.tree_util.tree_map(lambda n_, o_: jnp.where(done.reshape((-1,) + (1,) * (n_.ndim - 1)), n_, o_), st_new, st)

    print(f'[CRN-OFFLINE] Collected {len(riichi_states)} riichi states, {len(call_states)} call states in {time.perf_counter()-t0:.1f}s',
          flush=True)

    # Stack and evaluate with vmap over states (K=16 worlds per state)
    K = 16
    crn_rk_v = jax.jit(jax.vmap(lambda s, k: crn_riichi_vs_dama(env, s, ap, gtp, sc, k, K=K, max_steps=100)))
    crn_cl_v = jax.jit(jax.vmap(lambda s, k: crn_call_vs_pass(env, s, ap, gtp, sc, k, K=K, max_steps=100)))

    st_rk_batch = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *riichi_states)
    t1 = time.perf_counter()
    a_rk, se_rk, rr_rk, rd_rk, d_rk = crn_rk_v(st_rk_batch, jax.random.split(jax.random.PRNGKey(11), len(riichi_states)))
    jax.block_until_ready(a_rk)
    print(f'[CRN-OFFLINE] Riichi CRN ({len(riichi_states)}x{K}x2 rollouts) done in {time.perf_counter()-t1:.1f}s', flush=True)

    a_rk, se_rk, d_rk = np.asarray(a_rk), np.asarray(se_rk), np.asarray(d_rk)
    h1_rk = d_rk[:, :K // 2].mean(axis=1)
    h2_rk = d_rk[:, K // 2:].mean(axis=1)
    sig_rk = np.abs(a_rk) > se_rk
    sign_agree_all = float(np.mean(np.sign(h1_rk) == np.sign(h2_rk)))
    sign_agree_sig = float(np.mean(np.sign(h1_rk[sig_rk]) == np.sign(h2_rk[sig_rk]))) if sig_rk.any() else float('nan')

    # Breakdown by yaku / wait
    def sub_stats(mask_bool):
        idx = np.flatnonzero(mask_bool)
        if len(idx) == 0:
            return {'n': 0}
        return {
            'n': int(len(idx)),
            'dama_better_rate': round(float(np.mean(a_rk[idx] < 0)), 4),
            'mean_A_crn': round(float(np.mean(a_rk[idx])), 5),
            'median_se': round(float(np.median(se_rk[idx])), 5),
        }

    has_yaku = np.array([m['has_yaku'] for m in riichi_meta])
    bad_wait = np.array([m['bad_wait'] for m in riichi_meta])
    good_wait = np.array([m['good_wait'] for m in riichi_meta])

    st_cl_batch = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *call_states)
    t2 = time.perf_counter()
    a_cl, se_cl, rc_cl, rp_cl, d_cl = crn_cl_v(st_cl_batch, jax.random.split(jax.random.PRNGKey(22), len(call_states)))
    jax.block_until_ready(a_cl)
    print(f'[CRN-OFFLINE] Call CRN ({len(call_states)}x{K}x2 rollouts) done in {time.perf_counter()-t2:.1f}s', flush=True)

    a_cl, se_cl, d_cl = np.asarray(a_cl), np.asarray(se_cl), np.asarray(d_cl)
    h1_cl = d_cl[:, :K // 2].mean(axis=1)
    h2_cl = d_cl[:, K // 2:].mean(axis=1)
    sig_cl = np.abs(a_cl) > se_cl
    conf_yaku = np.array([m['call_confirms_yaku'] for m in call_meta])

    report = {
        'K': K,
        'riichi_vs_dama': {
            'n': len(riichi_states),
            'split_half_sign_agree_all': round(sign_agree_all, 4),
            'split_half_sign_agree_gt_1se': round(sign_agree_sig, 4),
            'frac_gt_1se': round(float(sig_rk.mean()), 4),
            'all': sub_stats(np.ones(len(riichi_states), bool)),
            'yaku_and_bad_wait': sub_stats(has_yaku & bad_wait),
            'yaku_and_good_wait': sub_stats(has_yaku & good_wait),
            'no_yaku': sub_stats(~has_yaku),
        },
        'call_vs_pass': {
            'n': len(call_states),
            'split_half_sign_agree_all': round(float(np.mean(np.sign(h1_cl) == np.sign(h2_cl))), 4),
            'split_half_sign_agree_gt_1se': round(float(np.mean(np.sign(h1_cl[sig_cl]) == np.sign(h2_cl[sig_cl]))) if sig_cl.any() else float('nan'), 4),
            'call_better_rate_all': round(float(np.mean(a_cl > 0)), 4),
            'call_better_rate_yaku_confirmed': round(float(np.mean(a_cl[conf_yaku] > 0)) if conf_yaku.any() else float('nan'), 4),
            'call_better_rate_yaku_unconfirmed': round(float(np.mean(a_cl[~conf_yaku] > 0)) if (~conf_yaku).any() else float('nan'), 4),
            'mean_A_crn_all': round(float(np.mean(a_cl)), 5),
        },
        'elapsed_sec': round(time.perf_counter() - t0, 1),
    }
    print(json.dumps(report, indent=2), flush=True)
    out_p = _HERE / 'diag_crn_offline_report.json'
    out_p.write_text(json.dumps(report, indent=2))
    print(f'[CRN-OFFLINE] Saved -> {out_p}', flush=True)


if __name__ == '__main__':
    main()
