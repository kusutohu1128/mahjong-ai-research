"""Offline Validation of Opus's #1 Proposal: Input-Driven Baseline Critic (Mao et al., 2019).

Tests on strict episode-level 80/20 train/val split (zero leakage) whether feeding the
exogenous ordered future wall draws (per-seat upcoming draws + ura dora) into the
training-only Privileged Critic drastically increases Explained Variance (EV) over:
  1. V_pub(h)
  2. V_priv_now(h, opp_hand, opp_can_win, unordered deck_counts)
  3. V_priv_future(h, sp_now, ordered per-seat future draws + ura dora)
  4. V_priv_future with shuffled future draws (ablation check)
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
import optax

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import mahjax  # noqa: E402
from fast_mahjax import (  # noqa: E402
    _fold_red,
    fast_observe_privileged,
    fast_observe_river_tokens,
    fast_observe_v4,
    load_shanten_cache_flat,
    step_skip_forced,
)
from phase2_ab_trainer import (  # noqa: E402
    ctx_of,
    grp_value,
    masked_logits,
    phi_after,
)
from phase2d_arm_bplusplus_v2 import actor_trunk_v2  # noqa: E402


def extract_future_wall_features(st) -> jnp.ndarray:
    """Exogenous future wall order from current_player's perspective -> (306,) f32.
    For each relative seat r in 0..3 (starting from next drawer):
      - next 3 draws for seat r: (34,) count
      - draws 4..6 for seat r: (34,) count
    Plus ura_dora_indicators: (34,) count.
    Total = 4*34 + 4*34 + 34 = 306 dims.
    """
    rs = st.round_state
    deck = rs.deck.astype(jnp.int32)  # (136,)
    nxt = rs.next_deck_ix.astype(jnp.int32)
    last = rs.last_deck_ix.astype(jnp.int32)
    # Next 24 draws from deck[nxt], deck[nxt-1], ..., deck[nxt-23]
    offsets = jnp.arange(24, dtype=jnp.int32)
    idxs = nxt - offsets
    valid = idxs >= last
    tiles = jnp.where(valid, _fold_red(deck[jnp.clip(idxs, 0, 135)]), -1)  # (24,)
    oh = jax.nn.one_hot(tiles, 34, dtype=jnp.float32)  # (24, 34), -1 -> zeros
    # Reshape to (6 rounds, 4 seats, 34) -> early 3 rounds (0..2) and mid 3 rounds (3..5)
    oh_rs = oh.reshape(6, 4, 34)
    early = oh_rs[:3].sum(axis=0).reshape(-1)  # (4*34 = 136,)
    mid = oh_rs[3:].sum(axis=0).reshape(-1)    # (4*34 = 136,)
    # Ura dora indicators
    ura = _fold_red(rs.ura_dora_indicators.astype(jnp.int32))
    ura_oh = jax.nn.one_hot(ura, 34, dtype=jnp.float32).sum(axis=0)  # (34,)
    return jnp.concatenate([early, mid, ura_oh], axis=0)


def train_and_eval_mlp(name: str, X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray,
                       width: int = 256, epochs: int = 30, batch_size: int = 512, lr: float = 1e-3, seed: int = 0):
    din = X_tr.shape[1]
    key = jax.random.PRNGKey(seed)
    k1, k2, k3 = jax.random.split(key, 3)

    def init_lin(k, i, o, sc=1.0):
        return {
            'w': jax.random.normal(k, (i, o), dtype=jnp.float32) * (sc / np.sqrt(i)),
            'b': jnp.zeros((o,), dtype=jnp.float32),
        }

    params = {
        'l1': init_lin(k1, din, width),
        'l2': init_lin(k2, width, width),
        'out': init_lin(k3, width, 1, sc=0.05),
    }

    def apply_fn(p, x):
        z = jax.nn.gelu(x @ p['l1']['w'] + p['l1']['b'])
        z = jax.nn.gelu(z @ p['l2']['w'] + p['l2']['b'])
        return (z @ p['out']['w'] + p['out']['b'])[:, 0]

    opt = optax.adamw(lr, weight_decay=1e-3)
    opt_state = opt.init(params)

    @jax.jit
    def step(p, os_, xb, yb):
        def lf(q):
            pred = apply_fn(q, xb)
            return jnp.mean((pred - yb) ** 2)
        loss, g = jax.value_and_grad(lf)(p)
        u, os_ = opt.update(g, os_, p)
        return optax.apply_updates(p, u), os_, loss

    pred_jit = jax.jit(apply_fn)
    rng = np.random.default_rng(seed + 10)
    N = len(X_tr)
    best_ev = -1e9
    best_params = params
    var_va = float(np.var(y_va))

    for ep in range(epochs):
        perm = rng.permutation(N)
        for i in range(0, N - batch_size + 1, batch_size):
            idx = perm[i:i + batch_size]
            params, opt_state, _ = step(params, opt_state, jnp.asarray(X_tr[idx]), jnp.asarray(y_tr[idx]))
        p_va = np.asarray(pred_jit(params, jnp.asarray(X_va)))
        ev = float(1.0 - np.var(y_va - p_va) / max(var_va, 1e-12))
        if ev > best_ev:
            best_ev = ev
            best_params = params

    p_tr = np.asarray(pred_jit(best_params, jnp.asarray(X_tr)))
    p_va = np.asarray(pred_jit(best_params, jnp.asarray(X_va)))
    ev_tr = float(1.0 - np.var(y_tr - p_tr) / max(float(np.var(y_tr)), 1e-12))
    ev_va = float(1.0 - np.var(y_va - p_va) / max(var_va, 1e-12))
    corr_va = float(np.corrcoef(p_va, y_va)[0, 1])
    mse_va = float(np.mean((p_va - y_va) ** 2))
    print(f'[IDB] {name:24s} | train_EV={ev_tr:+.4f} | val_EV={ev_va:+.4f} | val_corr={corr_va:+.4f} | val_mse={mse_va:.6f}',
          flush=True)
    return best_params, pred_jit, {'train_ev': round(ev_tr, 4), 'val_ev': round(ev_va, 4),
                                   'val_corr': round(corr_va, 4), 'val_mse': round(mse_va, 6)}


def main():
    t0 = time.perf_counter()
    ckpt_dir = _HERE / 'phase2e_bplusplus_v3_2m_2700s'
    ap = pickle.load(open(ckpt_dir / 'actor_params_Bplusplus_v2.pkl', 'rb'))
    gtp = pickle.load(open(ckpt_dir / 'grp_target_params_Bplusplus_v2.pkl', 'rb'))

    sc = load_shanten_cache_flat()
    env = mahjax.make('red_4p', round_mode='single', order_points=[0, 0, 0, 0])
    init_v = jax.jit(jax.vmap(env.init))
    step_v = jax.jit(jax.vmap(lambda st, a, k: step_skip_forced(env, st, a, k)))
    obs_v = jax.jit(jax.vmap(lambda st: fast_observe_v4(st, sc)))
    tok_v = jax.jit(jax.vmap(fast_observe_river_tokens))
    priv_v = jax.jit(jax.vmap(fast_observe_privileged))
    fut_v = jax.jit(jax.vmap(extract_future_wall_features))
    ctx_v = jax.jit(jax.vmap(ctx_of))
    phi_v = jax.jit(jax.vmap(phi_after, in_axes=(None, 0)))
    grpv_v = jax.jit(jax.vmap(grp_value, in_axes=(None, 0)))

    @jax.jit
    def fwd(ap_, st, key):
        tf, gf = obs_v(st)
        tok, tid, tv = tok_v(st)
        sp = priv_v(st)
        ft = fut_v(st)
        lg, _, h, _ = actor_trunk_v2(ap_, tf, gf, tok, tid, tv)
        a = jax.random.categorical(key, masked_logits(lg, st.legal_action_mask))
        return a, h, sp, ft

    # Collect 256 completed single-kyoku episodes (4 waves of 64)
    all_ep, all_h, all_sp, all_ft, all_ret = [], [], [], [], []
    ep_counter = 0
    key = jax.random.PRNGKey(20261203)
    for wave in range(4):
        n_envs = 64
        key, ki = jax.random.split(key)
        st = init_v(jax.random.split(ki, n_envs))
        phi0 = np.asarray(grpv_v(gtp, ctx_v(st)))
        active = np.ones(n_envs, dtype=bool)
        ep_buf = [[] for _ in range(n_envs)]
        final_r4 = np.zeros((n_envs, 4), dtype=np.float32)
        for _ in range(180):
            if not active.any():
                break
            key, ka, ks = jax.random.split(key, 3)
            a, h, sp, ft = fwd(ap, st, ka)
            cp_arr = np.asarray(st.current_player, dtype=np.int32)
            h_np, sp_np, ft_np = np.asarray(h, np.float32), np.asarray(sp, np.float32), np.asarray(ft, np.float32)
            for i in np.flatnonzero(active):
                ep_buf[i].append((cp_arr[i], h_np[i], sp_np[i], ft_np[i]))
            st, _ = step_v(st, a, jax.random.split(ks, n_envs))
            done = np.asarray(st.terminated, dtype=bool)
            nd = active & done
            if nd.any():
                r4 = np.asarray(phi_v(gtp, st), np.float32) - phi0
                for i in np.flatnonzero(nd):
                    final_r4[i] = r4[i]
                    active[i] = False
        for i in range(n_envs):
            if active[i]:
                continue
            for p, hi, spi, fti in ep_buf[i]:
                all_ep.append(ep_counter)
                all_h.append(hi)
                all_sp.append(spi)
                all_ft.append(fti)
                all_ret.append(final_r4[i, p])
            ep_counter += 1
        print(f'[IDB] Wave {wave + 1}/4 done: {ep_counter} episodes, {len(all_ret)} decisions ({time.perf_counter() - t0:.1f}s)',
              flush=True)

    all_ep = np.asarray(all_ep)
    all_h = np.asarray(all_h, dtype=np.float32)
    all_sp = np.asarray(all_sp, dtype=np.float32)
    all_ft = np.asarray(all_ft, dtype=np.float32)
    all_ret = np.asarray(all_ret, dtype=np.float32)

    # Strict episode-level 80/20 split
    split_ep = int(ep_counter * 0.8)
    tr = all_ep < split_ep
    va = ~tr
    print(f'[IDB] Train: {tr.sum()} dec ({split_ep} eps) | Val: {va.sum()} dec ({ep_counter - split_ep} eps) | ret_std={all_ret.std():.4f}',
          flush=True)

    res = {'episodes': ep_counter, 'decisions': int(len(all_ret)), 'ret_std': round(float(all_ret.std()), 5)}
    _, _, res['v_pub'] = train_and_eval_mlp('1_V_pub (h only)', all_h[tr], all_ret[tr], all_h[va], all_ret[va], seed=1)

    X_now = np.concatenate([all_h, all_sp], axis=1)
    _, _, res['v_priv_now'] = train_and_eval_mlp('2_V_priv_now (h+sp)', X_now[tr], all_ret[tr], X_now[va], all_ret[va], seed=2)

    X_fut = np.concatenate([all_h, all_sp, all_ft], axis=1)
    p_fut, pred_fut, res['v_priv_future'] = train_and_eval_mlp(
        '3_V_priv_future (IDB!)', X_fut[tr], all_ret[tr], X_fut[va], all_ret[va], seed=3)

    # Shuffle future wall draws on val set to prove the gain comes from future wall order
    rng = np.random.default_rng(999)
    X_fut_shuf = np.concatenate([all_h[va], all_sp[va], all_ft[va][rng.permutation(va.sum())]], axis=1)
    p_shuf = np.asarray(pred_fut(p_fut, jnp.asarray(X_fut_shuf)))
    ev_shuf = float(1.0 - np.var(all_ret[va] - p_shuf) / max(float(np.var(all_ret[va])), 1e-12))
    res['v_priv_future_shuffled_val_ev'] = round(ev_shuf, 4)
    print(f'[IDB] 4_V_priv_future (shuffled wall) | val_EV={ev_shuf:+.4f}', flush=True)

    out_p = _HERE / 'diag_input_driven_critic_report.json'
    out_p.write_text(json.dumps(res, indent=2))
    print(f'[IDB] Saved -> {out_p} ({time.perf_counter() - t0:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
