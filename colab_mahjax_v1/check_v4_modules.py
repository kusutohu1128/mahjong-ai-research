"""Unit tests for phase3_v4_modules.py:
  1. Actor v4 exact 18x equivariance (logits, vpub, z_ten, z_deal)
  2. Tile-Structured Privileged Critic exact 18x invariance
  3. Defensive Shanten Anchor legality + betaori genbutsu selection
  4. Safe bucket advantage normalization (global SD floor)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import jax
import jax.numpy as jnp
import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import mahjax  # noqa: E402
from mahjax.common.action import Action  # noqa: E402
from fast_mahjax import (  # noqa: E402
    NUM_SYM18,
    SYM18_ACTION_PERMS,
    SYM18_TILE_PERMS,
    TC_GENBUTSU,
    apply_sym18,
    apply_sym18_priv,
    fast_observe_privileged,
    fast_observe_river_tokens,
    fast_observe_v4,
    load_shanten_cache_flat,
    step_skip_forced,
    sym18_tok_tile_id,
)
from phase2_ab_trainer import masked_logits  # noqa: E402
from phase3_v4_modules import (  # noqa: E402
    actor_trunk_v4,
    bucket_normalize_safe,
    defensive_shanten_logits,
    init_actor_v4,
    init_tile_critic,
    tile_critic_apply,
)


def main():
    sc = load_shanten_cache_flat()
    env = mahjax.make('red_4p', round_mode='single', order_points=[0, 0, 0, 0])
    key = jax.random.PRNGKey(2026)

    # Generate 8 mid-game states
    B = 8
    st = jax.vmap(env.init)(jax.random.split(key, B))
    step_v = jax.jit(jax.vmap(lambda s, a, k: step_skip_forced(env, s, a, k)))
    for i in range(25):
        key, ka, ks = jax.random.split(key, 3)
        a = jax.random.categorical(ka, jnp.where(st.legal_action_mask, 0.0, -1e9))
        st, _ = step_v(st, a, jax.random.split(ks, B))

    tf, gf = jax.vmap(lambda s: fast_observe_v4(s, sc))(st)
    tok, tid, tv = jax.vmap(fast_observe_river_tokens)(st)
    sp = jax.vmap(fast_observe_privileged)(st)
    mask = st.legal_action_mask
    dummy_a = jnp.zeros((B,), dtype=jnp.int32)

    ap = init_actor_v4(jax.random.PRNGKey(1), n_tc=42, n_gd=52, d_model=64, n_blocks=2, hidden=128, heads=4, d_k=16)
    cp = init_tile_critic(jax.random.PRNGKey(2), hidden=128, d_model=64, tile_w=64, width=128)

    lg0, vp0, h0, x0, zt0, zd0 = actor_trunk_v4(ap, tf, gf, tok, tid, tv)
    vpr0 = tile_critic_apply(cp, h0, x0, sp)

    max_lg_diff = 0.0
    max_vp_diff = 0.0
    max_vpr_diff = 0.0
    max_zt_diff = 0.0
    max_zd_diff = 0.0
    act_perm_tbl = jnp.asarray(SYM18_ACTION_PERMS)
    tile_perm_tbl = jnp.asarray(SYM18_TILE_PERMS)

    for s_id in range(NUM_SYM18):
        sym = jnp.full((B,), s_id, dtype=jnp.int32)
        tf_s, _, _ = jax.vmap(apply_sym18)(tf, dummy_a, mask, sym)
        tid_s = jax.vmap(sym18_tok_tile_id)(tid.astype(jnp.int32), sym)
        sp_s = jax.vmap(apply_sym18_priv)(sp, sym)
        lg_s, vp_s, h_s, x_s, zt_s, zd_s = actor_trunk_v4(ap, tf_s, gf, tok, tid_s, tv)
        vpr_s = tile_critic_apply(cp, h_s, x_s, sp_s)

        # Permuted logits should equal lg0[:, inv_perm] -> lg_s[:, act_perm[a]] == lg0[:, a]
        aperm = act_perm_tbl[s_id]
        tperm = tile_perm_tbl[s_id]
        max_lg_diff = max(max_lg_diff, float(jnp.max(jnp.abs(lg_s[:, aperm] - lg0))))
        max_vp_diff = max(max_vp_diff, float(jnp.max(jnp.abs(vp_s - vp0))))
        max_vpr_diff = max(max_vpr_diff, float(jnp.max(jnp.abs(vpr_s - vpr0))))
        max_zt_diff = max(max_zt_diff, float(jnp.max(jnp.abs(zt_s - zt0))))
        max_zd_diff = max(max_zd_diff, float(jnp.max(jnp.abs(zd_s[:, tperm] - zd0))))

    print(f'[TEST-V4] 18x equivariance: lg={max_lg_diff:.2e} vpub={max_vp_diff:.2e} '
          f'vpriv={max_vpr_diff:.2e} z_ten={max_zt_diff:.2e} z_deal={max_zd_diff:.2e}')
    assert max_lg_diff < 1e-4, f'Actor v4 not 18x equivariant: {max_lg_diff}'
    assert max_vp_diff < 1e-4, f'Vpub not 18x invariant: {max_vp_diff}'
    assert max_vpr_diff < 1e-4, f'Tile Critic not 18x invariant: {max_vpr_diff}'
    assert max_zt_diff < 1e-4 and max_zd_diff < 1e-4

    # Test defensive_shanten_logits legality + betaori genbutsu preference
    dl = defensive_shanten_logits(tf, gf, mask)
    da = jnp.argmax(masked_logits(dl, mask), axis=-1)
    legal_ok = bool(jnp.all(mask[jnp.arange(B), da]))
    assert legal_ok, 'Defensive anchor chose illegal action!'

    # Synthetic betaori test: opp 1 in riichi, own shanten = 2, tile 5 is genbutsu, tile 10 is min_shanten
    tf_syn = jnp.zeros((1, 34, 42), dtype=jnp.float32)
    tf_syn = tf_syn.at[0, 5, TC_GENBUTSU].set(1.0)
    tf_syn = tf_syn.at[0, 10, 19].set(1.0)  # TC_MIN_SHANTEN
    gf_syn = jnp.zeros((1, 52), dtype=jnp.float32)
    gf_syn = gf_syn.at[0, 23].set(1.0)  # opp 1 riichi
    gf_syn = gf_syn.at[0, 43].set(2.0 / 8.0)  # shanten = 2
    m_syn = jnp.zeros((1, 87), dtype=bool).at[0, 5].set(True).at[0, 10].set(True)
    chosen = int(jnp.argmax(masked_logits(defensive_shanten_logits(tf_syn, gf_syn, m_syn), m_syn), axis=-1)[0])
    assert chosen == 5, f'Expected betaori genbutsu tile 5, got {chosen}'
    # When no opp riichi, should pick min-shanten tile 10
    gf_syn2 = gf_syn.at[0, 23].set(0.0)
    chosen2 = int(jnp.argmax(masked_logits(defensive_shanten_logits(tf_syn, gf_syn2, m_syn), m_syn), axis=-1)[0])
    assert chosen2 == 10, f'Expected offense tile 10, got {chosen2}'
    print('[TEST-V4] Defensive anchor legality & betaori/offense switch: PASS')

    # Test bucket_normalize_safe
    adv = jnp.concatenate([jnp.array([-1.0, 1.0] * 50), jnp.array([-0.01, 0.01] * 20)])
    w = jnp.ones_like(adv)
    bkt = jnp.concatenate([jnp.zeros(100, jnp.int32), jnp.ones(40, jnp.int32)])
    out_safe, _ = bucket_normalize_safe(adv, w, bkt, min_samples=16.0, sd_floor_global=True)
    # Call bucket std (0.01) must NOT be blown up to 1.0!
    call_max = float(jnp.max(jnp.abs(out_safe[100:])))
    assert call_max < 0.05, f'Safe bucket norm blew up small-std call bucket: {call_max}'
    print(f'[TEST-V4] Safe bucket norm call_max={call_max:.4f} (<0.05): PASS')
    print('[TEST-V4] ALL TESTS PASSED!')


if __name__ == '__main__':
    main()
