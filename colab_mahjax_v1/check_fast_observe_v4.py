"""CPU unit checks for Arm B++ v3: fast_mahjax.fast_observe_v4 + the 2M-param actor_apply_v2.

    JAX_PLATFORMS=cpu PYTHONPATH=vendor/mahjax:colab_mahjax_v1 python colab_mahjax_v1/check_fast_observe_v4.py \
        [--save-ckpt /tmp/actor_params_Bplusplus_v3_2m.pkl]

1. v3 prefix: tile_feat == fast_observe_v3 tile_feat and glob_feat[:44] == v3 glob_feat (bit-identical).
2. The 8 new glob dims == a pure-Python reference (own hand + own melds decoded from the raw uint16 codes).
3. 18x invariance: fast_observe_v4(g.state) == apply_sym18(fast_observe_v4(state), g) for all 18 g on real
   rollout states (full State relabel); the 8 new glob dims are compared exactly (max|diff| == 0.0).
4. Zero leakage: scrambling opponent hands / hand_with_red / can_win / fan / deck / ura-dora -> bit-identical obs.
5. actor_apply_v2 at d_model 192 / 8 blocks / hidden 384 / 6 heads x 16 on obs v4: exact param count, no NaN,
   18x equivariance max|diff| < 1e-4 (init + randomised params), arch inferred back from param shapes.
"""
import argparse
import pickle
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import mahjax
from mahjax.common.action import Action

import fast_mahjax as fm
from phase2d_arm_bplusplus_v2 import (OBS_BY_DIMS, actor_apply_v2, count_params, infer_arch_v2, init_actor_v2,
                                      set_init_bias_v2)

ARCH_2M = dict(d_model=192, n_blocks=8, hidden=384, heads=6, d_k=16)
NEW = slice(fm.FAST_GLOB_DIM_V3, fm.FAST_GLOB_DIM_V4)


def check(cond, msg):
    print(f'  {"ok" if cond else "FAIL"}   {msg}', flush=True)
    if not cond:
        sys.exit(1)


# ---------------------------------------------------------------- pure-Python reference of the 8 dims
def ref_open_yaku(st):
    c = int(st.current_player)
    hand = np.asarray(st.players.hand[c]).astype(int)
    hwr = np.asarray(st.players.hand_with_red[c]).astype(int)
    own = hand.copy()
    n_pon_kan, red_meld = 0, 0
    for m in np.asarray(st.players.melds[c]).astype(int):
        if m == 0xFFFF:
            continue
        act, tgt, red = m & 0x7F, (m >> 7) & 0x3F, (m >> 15) & 1
        if Action.CHI_L <= act <= Action.CHI_R or Action.CHI_L_RED <= act <= Action.CHI_R_RED:
            ci = {Action.CHI_L: 0, Action.CHI_L_RED: 0, Action.CHI_M: 1, Action.CHI_M_RED: 1}.get(act, 2)
            for t in range(tgt - ci, tgt - ci + 3):
                own[t] += 1
            red_meld += int(red or act in (Action.CHI_L_RED, Action.CHI_M_RED, Action.CHI_R_RED))
        else:
            is_kan = act == Action.OPEN_KAN or 37 <= act < 71
            own[tgt] += 4 if is_kan else 3
            n_pon_kan += 1
            red_meld += int(red or act == Action.PON_RED or (is_kan and tgt in (4, 13, 22)))
    sw = 27 + int(st.round_state.seat_wind[c])
    pw = 27 + (int(st.round_state.round) // 4) % 4
    yaku = [t for t in range(34) if t >= 31 or t in (sw, pw)]
    yaochu = sum(own[t] for t in range(34) if t >= 27 or t % 9 in (0, 8))
    suits = [own[9 * s:9 * s + 9].sum() for s in range(3)]
    hon = own[27:].sum()
    dora = np.zeros(34)
    for x in np.asarray(st.round_state.dora_indicators).astype(int):
        if x < 0:
            continue
        t = (x - 34) * 9 + 4 if x >= 34 else x
        d = (t // 9) * 9 + (t % 9 + 1) % 9 if t < 27 else (27 + (t - 26) % 4 if t < 31 else 31 + (t - 30) % 3)
        dora[d] += 1
    return np.array([
        float(any(own[t] >= 2 for t in yaku)), float(any(own[t] >= 3 for t in yaku)), float(yaochu == 0),
        yaochu / 14.0, max(s + hon for s in suits) / 14.0,
        max(suits) / 14.0, min(((hand >= 2).sum() + n_pon_kan) / 5.0, 1.5),
        (float(own @ dora) + float((hwr[34:] > 0).sum()) + red_meld) / 8.0], np.float32)


# ---------------------------------------------------------------- full-State 18x relabel (as check_fast_observe_v3)
def relabel_state(st, i):
    g = fm.SYM18_TILE_PERMS[i]
    sp = fm.SYM18_SUIT_PERMS[i // 3]
    gr = np.concatenate([g, 34 + sp]).astype(np.int64)
    ginv = np.argsort(g)
    grinv = np.argsort(gr)
    ag = fm.SYM18_ACTION_PERMS[i]
    ainv = np.argsort(ag)

    def tmap(x):
        x = np.asarray(x).astype(np.int64)
        return np.where(x >= 0, gr[np.clip(x, 0, 36)], x)

    pl, rs = st.players, st.round_state
    river = np.asarray(pl.river).astype(np.int64)
    empty = river == 0xFFFF
    river = np.where(empty, river, (river & ~0x3F) | gr[np.clip(river & 0x3F, 0, 36)]).astype(np.uint16)
    melds = np.asarray(pl.melds).astype(np.int64)
    m_empty = melds == int(fm.EMPTY_MELD)
    act = melds & 0x7F
    tgt = (melds >> 7) & 0x3F
    act_n = np.where((act >= 37) & (act < 71), 37 + g[np.clip(act - 37, 0, 33)], act)
    melds = np.where(m_empty, melds, (melds & ~0x1FFF) | (g[np.clip(tgt, 0, 33)] << 7) | act_n).astype(np.uint16)
    ah = np.asarray(rs.action_history).astype(np.int64)
    a1 = ah[1]
    a1 = np.where(ah[2] >= 0, gr[np.clip(a1, 0, 36)],
                  np.where((a1 >= 37) & (a1 < 71), 37 + g[np.clip(a1 - 37, 0, 33)], a1))
    ah = np.stack([ah[0], np.where(ah[0] >= 0, a1, ah[1]), ah[2]]).astype(np.int8)
    J = lambda x, ref: jnp.asarray(x, dtype=ref.dtype)  # noqa: E731
    pl = pl.replace(hand=J(np.asarray(pl.hand)[:, ginv], pl.hand),
                    hand_with_red=J(np.asarray(pl.hand_with_red)[:, grinv], pl.hand_with_red),
                    can_win=J(np.asarray(pl.can_win)[:, ginv], pl.can_win), pon=J(np.asarray(pl.pon)[:, ginv], pl.pon),
                    river=J(river, pl.river), melds=J(melds, pl.melds),
                    legal_action_mask=J(np.asarray(pl.legal_action_mask)[:, ainv], pl.legal_action_mask))
    rs = rs.replace(action_history=J(ah, rs.action_history),
                    dora_indicators=J(tmap(rs.dora_indicators), rs.dora_indicators),
                    ura_dora_indicators=J(tmap(rs.ura_dora_indicators), rs.ura_dora_indicators),
                    deck=J(tmap(rs.deck), rs.deck), last_draw=J(tmap(rs.last_draw), rs.last_draw),
                    target=J(tmap(rs.target), rs.target))
    mask = np.asarray(st.legal_action_mask)[ainv]
    return st.replace(players=pl, round_state=rs, legal_action_mask=J(mask, st.legal_action_mask))


def scramble_hidden(st, key):
    ks = jax.random.split(key, 6)
    c = int(st.current_player)
    others = jnp.array([(c + i) % 4 for i in (1, 2, 3)])
    pl, rs = st.players, st.round_state
    rnd = lambda k, x, hi: jax.random.randint(k, x.shape, 0, hi).astype(x.dtype)  # noqa: E731
    pl = pl.replace(hand=pl.hand.at[others].set(rnd(ks[0], pl.hand, 5)[others]),
                    hand_with_red=pl.hand_with_red.at[others].set(rnd(ks[1], pl.hand_with_red, 2)[others]),
                    can_win=pl.can_win.at[others].set(rnd(ks[2], pl.can_win, 2).astype(pl.can_win.dtype)[others]),
                    fan=pl.fan.at[others].set(rnd(ks[3], pl.fan, 13)[others]))
    rs = rs.replace(deck=jax.random.permutation(ks[4], rs.deck),
                    ura_dora_indicators=rnd(ks[5], rs.ura_dora_indicators, 37))
    return st.replace(players=pl, round_state=rs)


# ---------------------------------------------------------------- rollouts
def collect_states(n_games, max_steps, seed):
    env = mahjax.make('red_4p', round_mode='half', order_points=[0, 0, 0, 0])
    step = jax.jit(env.step)
    from mahjax_ppo_v1 import shanten_greedy_action
    greedy = jax.jit(lambda st: shanten_greedy_action(env.observe(st), st.legal_action_mask))
    rng = np.random.default_rng(seed)
    states = []
    for g in range(n_games):
        key = jax.random.PRNGKey(seed + g)
        st = env.init(key)
        for i in range(max_steps):
            if bool(st.terminated):
                break
            m = np.asarray(st.legal_action_mask)
            legal = np.flatnonzero(m)
            calls = [a for a in legal if Action.PON <= a <= Action.CHI_R_RED or 37 <= a < 71]
            if m[Action.TSUMO] or m[Action.RON]:
                a = int(Action.TSUMO if m[Action.TSUMO] else Action.RON)
            elif calls and rng.random() < 0.6:  # call-heavy: exercise pon / chi / kan / red melds / yakuhai
                a = int(rng.choice(calls))
            elif m[Action.RIICHI] and rng.random() < 0.5:
                a = int(Action.RIICHI)
            else:
                a = int(greedy(st)) if rng.random() < 0.85 else int(rng.choice(legal))
            st = step(st, jnp.int32(a), jax.random.fold_in(key, i + 1))
            if i % 3 == 0 and not bool(st.terminated):
                states.append(st)
    return states


def test_obs(states, sc):
    print('[1-4] fast_observe_v4', flush=True)
    assert fm.FAST_TILE_CHANNELS_V4 == 42 and fm.FAST_GLOB_DIM_V4 == 52
    obs4 = jax.jit(fm.fast_observe_v4)
    obs3 = jax.jit(fm.fast_observe_v3)
    sym = jax.jit(fm.apply_sym18)
    n_pre = n_ref = n_leak = 0
    worst_new, worst_tile, worst_glob = 0.0, 0.0, 0.0
    feats = []
    for j, st in enumerate(states):
        tf, gf = (np.asarray(x) for x in obs4(st, sc))
        tf3, gf3 = (np.asarray(x) for x in obs3(st, sc))
        assert tf.shape == (34, 42) and gf.shape == (52,) and gf.dtype == np.float32
        n_pre += int(not (np.array_equal(tf, tf3) and np.array_equal(gf[:44], gf3)))
        ref = ref_open_yaku(st)
        if not np.allclose(gf[NEW], ref, rtol=0, atol=1e-6):
            n_ref += 1
            if n_ref <= 3:
                print('   ref mismatch', j, gf[NEW], ref)
        feats.append(gf[NEW])
        tl, gl = (np.asarray(x) for x in obs4(scramble_hidden(st, jax.random.PRNGKey(j)), sc))
        n_leak += int(not (np.array_equal(tl, tf) and np.array_equal(gl, gf)))
        for i in range(fm.NUM_SYM18):
            tg, gg = (np.asarray(x) for x in obs4(relabel_state(st, i), sc))
            ts, _, _ = sym(jnp.asarray(tf), jnp.int32(0), st.legal_action_mask, i)
            worst_tile = max(worst_tile, float(np.abs(tg - np.asarray(ts)).max()))
            worst_glob = max(worst_glob, float(np.abs(gg - gf).max()))
            worst_new = max(worst_new, float(np.abs(gg[NEW] - gf[NEW]).max()))
    feats = np.stack(feats)
    names = ['yakuhai_pair', 'yakuhai_triplet', 'tanyao_valid', 'non_tanyao_frac', 'max_honitsu_frac',
             'max_chinitsu_frac', 'pair_triplet_score', 'own_dora_norm']
    print('  ..   per-dim mean / max over states: ' + ', '.join(
        f'{n}={feats[:, k].mean():.3f}/{feats[:, k].max():.3f}' for k, n in enumerate(names)))
    check(n_pre == 0, f'tile_feat / glob_feat[:44] bit-identical to fast_observe_v3 ({n_pre}/{len(states)} mismatches)')
    check(n_ref == 0, f'8 new dims == pure-Python reference ({n_ref}/{len(states)} mismatches)')
    check(all(feats[:, k].max() > 0 for k in range(8)) and feats[:, 2].min() == 0.0,
          'every new dim is exercised (non-zero somewhere; tanyao both 0 and 1)')
    check(worst_new == 0.0, f'18x: 8 new glob dims max|diff| == {worst_new} over {len(states)} states x 18 perms')
    check(worst_glob == 0.0 and worst_tile == 0.0,
          f'18x: full glob invariant ({worst_glob}) and tile_feat equivariant ({worst_tile}) exactly')
    check(n_leak == 0, f'zero hidden-info leakage (opp hand/hwr/can_win/fan, deck, ura scrambled; {n_leak} mismatches)')


def test_actor(save_ckpt=None):
    print('[5] actor_apply_v2 2M-param (obs v4)', flush=True)
    n_tc, n_gd = fm.FAST_TILE_CHANNELS_V4, fm.FAST_GLOB_DIM_V4
    params = set_init_bias_v2(init_actor_v2(jax.random.PRNGKey(0), n_tc, n_gd, **ARCH_2M), 1.2, 0.8)
    n = count_params(params)
    arch = infer_arch_v2(params)
    print(f'  ..   actor params = {n:,}  arch = {arch}')
    check(2_000_000 <= n <= 2_400_000, f'param count {n:,} in [2.0M, 2.4M]')
    check(arch == {'obs_version': 'v4', 'tile_channels': 42, 'glob_dim': 52, 'd_model': 192, 'n_blocks': 8,
                   'hidden': 384, 'attn_heads': 6, 'attn_dk': 16}, 'infer_arch_v2 recovers obs v4 + 192/8/384/6/16')
    n_small = count_params(init_actor_v2(jax.random.PRNGKey(0), n_tc, n_gd))
    print(f'  ..   (default 128/6/256/4/16 on v4 = {n_small:,} params)')
    leaves, tdef = jax.tree_util.tree_flatten(params)
    ks = jax.random.split(jax.random.PRNGKey(1), len(leaves))
    p_rand = jax.tree_util.tree_unflatten(tdef, [x + 0.2 * jax.random.normal(k, x.shape) for x, k in zip(leaves, ks)])
    B = 6
    kk = jax.random.split(jax.random.PRNGKey(2), 5)
    tf = jax.random.uniform(kk[0], (B, 34, n_tc))
    gf = jax.random.normal(kk[1], (B, n_gd))
    tok = jax.random.uniform(kk[2], (B, fm.RIVER_TOKENS, fm.RIVER_TOK_DIM))
    tid = jax.random.randint(kk[3], (B, fm.RIVER_TOKENS), -1, 34)
    tv = (jnp.arange(fm.RIVER_TOKENS)[None] < jnp.array([0, 1, 5, 40, 96, 96])[:, None]).astype(jnp.float32)
    tid = jnp.where(tv > 0, tid, -1)
    f = jax.jit(actor_apply_v2)
    for name, p in (('init', params), ('randomised', p_rand)):
        lg, v, h = f(p, tf, gf, tok, tid, tv)
        check(bool(jnp.isfinite(lg).all() & jnp.isfinite(v).all() & jnp.isfinite(h).all()),
              f'[{name}] no NaN/Inf (incl. all-padding row); h dim={h.shape[-1]}')
        worst = 0.0
        for s in range(fm.NUM_SYM18):
            lg_s, v_s, h_s = f(p, jnp.take(tf, jnp.asarray(fm.SYM18_TILE_INV[s]), axis=1), gf, tok,
                               fm.sym18_tok_tile_id(tid, s), tv)
            want = jnp.take(lg, jnp.asarray(fm.SYM18_ACTION_INV[s]), axis=1)
            worst = max(worst, float(jnp.abs(lg_s - want).max()), float(jnp.abs(v_s - v).max()),
                        float(jnp.abs(h_s - h).max()))
        check(worst < 1e-4, f'[{name}] 18x equivariance max|diff| over {fm.NUM_SYM18} perms = {worst:.3e} (< 1e-4)')
        if name == 'randomised':
            lg_bad, _, _ = f(p, jnp.take(tf, jnp.asarray(fm.SYM18_TILE_INV[4]), axis=1), gf, tok, tid, tv)
            gap = float(jnp.abs(lg_bad - jnp.take(lg, jnp.asarray(fm.SYM18_ACTION_INV[4]), axis=1)).max())
            check(gap > 1e-3, f'[{name}] sanity: non-equivariant perturbation is detected ({gap:.3e})')
    assert OBS_BY_DIMS[(n_tc, n_gd)] == 'v4'
    if save_ckpt:
        Path(save_ckpt).parent.mkdir(parents=True, exist_ok=True)
        with open(save_ckpt, 'wb') as fh:  # randomised so the eval-side greedy policy is non-trivial
            pickle.dump(jax.tree_util.tree_map(np.asarray, p_rand), fh)
        print(f'  ..   saved 2M-param v4 actor ({n:,} params) -> {save_ckpt}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--save-ckpt', default='')
    ap.add_argument('--games', type=int, default=3)
    ap.add_argument('--max-steps', type=int, default=500)
    ap.add_argument('--seed', type=int, default=4242)
    a = ap.parse_args()
    sc = fm.load_shanten_cache_flat()
    states = collect_states(a.games, a.max_steps, a.seed)
    n_m = sum(int(np.asarray(s.players.meld_counts[int(s.current_player)]) > 0) for s in states)
    print(f'  ..   {len(states)} real rollout states ({n_m} where the observer has melds)')
    test_obs(states, sc)
    test_actor(a.save_ckpt or None)
    print('ALL CHECKS PASSED', flush=True)


if __name__ == '__main__':
    main()
