"""Diagnostic A-4 & A-5: Privileged Critic (vpriv vs vpub vs shuffled s_priv) & aux_def calibration.

Runs purely on local CPU in ~30-60s using Mahjax single-kyoku self-play rollouts.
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

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import mahjax  # noqa: E402
from fast_mahjax import (  # noqa: E402
    PC_OPP_CAN_WIN,
    fast_observe_privileged,
    fast_observe_river_tokens,
    fast_observe_v4,
    load_shanten_cache_flat,
    step_skip_forced,
)
from phase2_ab_trainer import (  # noqa: E402
    critic_apply,
    ctx_of,
    grp_value,
    masked_logits,
    phi_after,
)
from phase2d_arm_bplusplus_v2 import (  # noqa: E402
    actor_trunk_v2,
    aux_def_apply_v2,
)


def auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = y_true.astype(np.int32).ravel()
    s = y_score.astype(np.float64).ravel()
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    order = np.argsort(s, kind='mergesort')
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    # Handle ties with average rank
    s_sorted = s[order]
    i = 0
    while i < len(s_sorted):
        j = i + 1
        while j < len(s_sorted) and s_sorted[j] == s_sorted[i]:
            j += 1
        if j - i > 1:
            avg = 0.5 * (i + 1 + j)
            ranks[order[i:j]] = avg
        i = j
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def eval_checkpoint(name: str, ckpt_dir: Path, n_envs: int = 64, max_steps: int = 160, seed: int = 4242):
    t0 = time.perf_counter()
    with open(ckpt_dir / 'actor_params_Bplusplus_v2.pkl', 'rb') as f:
        ap = pickle.load(f)
    with open(ckpt_dir / 'critic_params_Bplusplus_v2.pkl', 'rb') as f:
        cp = pickle.load(f)
    with open(ckpt_dir / 'grp_target_params_Bplusplus_v2.pkl', 'rb') as f:
        gtp = pickle.load(f)

    sc = load_shanten_cache_flat()
    env = mahjax.make('red_4p', round_mode='single', order_points=[0, 0, 0, 0])
    init_v = jax.jit(jax.vmap(env.init))
    step_v = jax.jit(jax.vmap(lambda st, a, k: step_skip_forced(env, st, a, k)))
    obs_v = jax.jit(jax.vmap(lambda st: fast_observe_v4(st, sc)))
    tok_v = jax.jit(jax.vmap(fast_observe_river_tokens))
    priv_v = jax.jit(jax.vmap(fast_observe_privileged))
    ctx_v = jax.jit(jax.vmap(ctx_of))
    phi_v = jax.jit(jax.vmap(phi_after, in_axes=(None, 0)))
    grpv_v = jax.jit(jax.vmap(grp_value, in_axes=(None, 0)))

    @jax.jit
    def forward_step(ap_, cp_, st, key):
        tf, gf = obs_v(st)
        tok, tid, tv = tok_v(st)
        sp = priv_v(st)
        lg, vpub, h, x = actor_trunk_v2(ap_, tf, gf, tok, tid, tv)
        vpriv = critic_apply(cp_, h, sp)
        z_ten, z_deal = aux_def_apply_v2(cp_['aux_def'], h, x)
        ml = masked_logits(lg, st.legal_action_mask)
        a = jax.random.categorical(key, ml)
        return a, vpub, vpriv, h, sp, z_ten, z_deal

    key = jax.random.PRNGKey(seed)
    key, kinit = jax.random.split(key)
    st = init_v(jax.random.split(kinit, n_envs))
    ctx0 = ctx_v(st)
    phi0 = np.asarray(grpv_v(gtp, ctx0))  # (B, 4)

    # Collect one full single-kyoku episode per env
    active = np.ones(n_envs, dtype=bool)
    ep_steps = [[] for _ in range(n_envs)]
    final_r4 = np.zeros((n_envs, 4), dtype=np.float32)

    for step in range(max_steps):
        if not active.any():
            break
        key, ka, ks = jax.random.split(key, 3)
        a, vpub, vpriv, h, sp, z_ten, z_deal = forward_step(ap, cp, st, ka)
        cp_arr = np.asarray(st.current_player, dtype=np.int32)
        vpub_np = np.asarray(vpub, dtype=np.float32)
        vpriv_np = np.asarray(vpriv, dtype=np.float32)
        h_np = np.asarray(h, dtype=np.float32)
        sp_np = np.asarray(sp, dtype=np.float32)
        zten_np = np.asarray(z_ten, dtype=np.float32)
        zdeal_np = np.asarray(z_deal, dtype=np.float32)

        for i in range(n_envs):
            if active[i]:
                ep_steps[i].append((cp_arr[i], vpub_np[i], vpriv_np[i], h_np[i], sp_np[i], zten_np[i], zdeal_np[i]))

        st, _ = step_v(st, a, jax.random.split(ks, n_envs))
        done = np.asarray(st.terminated, dtype=bool)
        newly_done = active & done
        if newly_done.any():
            r4 = np.asarray(phi_v(gtp, st), dtype=np.float32) - phi0
            for i in np.flatnonzero(newly_done):
                final_r4[i] = r4[i]
                active[i] = False

    # Flatten completed episodes only
    rets, vpubs, vprivs, hs, sps, ztens, zdeals = [], [], [], [], [], [], []
    n_done = int((~active).sum())
    for i in range(n_envs):
        if active[i]:
            continue
        for p, vp, vpr, hi, spi, zt, zd in ep_steps[i]:
            rets.append(final_r4[i, p])
            vpubs.append(vp)
            vprivs.append(vpr)
            hs.append(hi)
            sps.append(spi)
            ztens.append(zt)
            zdeals.append(zd)

    rets = np.asarray(rets, dtype=np.float32)
    vpubs = np.asarray(vpubs, dtype=np.float32)
    vprivs = np.asarray(vprivs, dtype=np.float32)
    hs = np.asarray(hs, dtype=np.float32)
    sps = np.asarray(sps, dtype=np.float32)
    ztens = np.asarray(ztens, dtype=np.float32)
    zdeals = np.asarray(zdeals, dtype=np.float32)

    # Shuffled and zero s_priv evaluation
    rng = np.random.default_rng(seed + 1)
    perm = rng.permutation(len(rets))
    sps_shuf = sps[perm]
    sps_zero = np.zeros_like(sps)

    critic_jit = jax.jit(lambda h_, s_: critic_apply(cp, h_, s_))
    vpriv_shuf = np.asarray(critic_jit(jnp.asarray(hs), jnp.asarray(sps_shuf)), dtype=np.float32)
    vpriv_zero = np.asarray(critic_jit(jnp.asarray(hs), jnp.asarray(sps_zero)), dtype=np.float32)

    def metrics(pred):
        mse = float(np.mean((pred - rets) ** 2))
        var_r = float(np.var(rets))
        ev = float(1.0 - np.var(rets - pred) / max(var_r, 1e-12))
        corr = float(np.corrcoef(pred, rets)[0, 1])
        return {'mse': round(mse, 6), 'explained_var': round(ev, 4), 'corr': round(corr, 4)}

    # aux_def calibration
    opp_can_win = sps[:, PC_OPP_CAN_WIN:PC_OPP_CAN_WIN + 3 * 34].reshape(-1, 3, 34) > 0.5
    y_ten = opp_can_win.any(-1).astype(np.float32)  # (N, 3)
    p_ten = 1.0 / (1.0 + np.exp(-np.clip(ztens, -20, 20)))
    y_deal = opp_can_win.any(1).astype(np.float32)  # (N, 34)
    p_deal = 1.0 / (1.0 + np.exp(-np.clip(zdeals, -20, 20)))

    any_ten_mask = y_ten.any(-1)
    deal_auroc_all = auroc(y_deal, p_deal)
    deal_auroc_when_tenpai = auroc(y_deal[any_ten_mask], p_deal[any_ten_mask]) if any_ten_mask.any() else float('nan')

    # Recall@top5 on states where at least one opponent is tenpai
    rec5 = []
    for idx in np.flatnonzero(any_ten_mask):
        pos = np.flatnonzero(y_deal[idx] > 0.5)
        if len(pos) > 0:
            top5 = np.argsort(p_deal[idx])[-5:]
            rec5.append(len(set(pos).intersection(top5)) / len(pos))

    res = {
        'name': name,
        'completed_episodes': n_done,
        'total_decisions': int(len(rets)),
        'ret_std': round(float(np.std(rets)), 5),
        'vpub': metrics(vpubs),
        'vpriv_real': metrics(vprivs),
        'vpriv_shuffled_spriv': metrics(vpriv_shuf),
        'vpriv_zero_spriv': metrics(vpriv_zero),
        'mean_abs_diff_vpriv_vs_vpub': round(float(np.mean(np.abs(vprivs - vpubs))), 5),
        'mean_abs_diff_vpriv_real_vs_shuf': round(float(np.mean(np.abs(vprivs - vpriv_shuf))), 5),
        'corr_vpriv_vs_vpub': round(float(np.corrcoef(vprivs, vpubs)[0, 1]), 4),
        'aux_def': {
            'tenpai_base_rate': round(float(y_ten.mean()), 4),
            'tenpai_pred_mean': round(float(p_ten.mean()), 4),
            'tenpai_auroc': round(auroc(y_ten, p_ten), 4),
            'tenpai_brier': round(float(np.mean((p_ten - y_ten) ** 2)), 5),
            'deal_base_rate': round(float(y_deal.mean()), 5),
            'deal_pred_mean': round(float(p_deal.mean()), 5),
            'deal_auroc_all': round(deal_auroc_all, 4),
            'deal_auroc_when_opp_tenpai': round(deal_auroc_when_tenpai, 4),
            'deal_recall_at_top5_when_opp_tenpai': round(float(np.mean(rec5)) if rec5 else float('nan'), 4),
        },
        'elapsed_sec': round(time.perf_counter() - t0, 1),
    }
    return res


def main():
    base = _HERE
    targets = [
        ('#5_v3_45m', base / 'phase2e_bplusplus_v3_2m_2700s'),
        ('#6_v3_2h45m', base / 'phase3_bplusplus_v3_cont_7200s'),
    ]
    out = {}
    for name, path in targets:
        print(f'[DIAG-CRITIC] Evaluating {name} ({path})...', flush=True)
        r = eval_checkpoint(name, path, n_envs=64, max_steps=180, seed=4242)
        out[name] = r
        print(json.dumps(r, indent=2), flush=True)
    out_path = base / 'diag_critic_report.json'
    out_path.write_text(json.dumps(out, indent=2))
    print(f'[DIAG-CRITIC] Saved -> {out_path}', flush=True)


if __name__ == '__main__':
    main()
