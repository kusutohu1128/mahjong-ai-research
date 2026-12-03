"""CPU unit tests for Arm B++ v2 (river tokens + relation-biased cross-attention actor).

    JAX_PLATFORMS=cpu /tmp/mjeval-venv/bin/python check_phase2d_river_attn.py [--save-ckpt PATH]

1. REL_TABLE[g(q), g(k)] == REL_TABLE[q, k] for all 18 group elements and all 34x34 pairs.
2. fast_observe_river_tokens: turn 0 is all padding (tok_valid.sum()==0, tile ids -1); zero hidden-info leakage
   (randomising every hidden field leaves the tokens bit-identical); tokens match a pure-Python decode of
   action_history; relabelling the real history by g leaves tok_feat / tok_valid identical and maps tile ids by g.
3. actor_apply_v2 is 18x-equivariant (max|diff| < 1e-4 over all 18 perms, random inputs incl. all-padding rows)
   and NaN-free (also on real turn-0 tokens).
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
sys.path.insert(0, str(Path(__file__).resolve().parent))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import mahjax  # noqa: E402
from mahjax.common.action import Action  # noqa: E402

from fast_mahjax import (  # noqa: E402
    FAST_GLOB_DIM_V3, FAST_TILE_CHANNELS_V3, NUM_SYM18, REL_PAD, RIVER_TOK_DIM, RIVER_TOKENS, SYM18_ACTION_INV,
    SYM18_SUIT_PERMS, SYM18_TILE_INV, SYM18_TILE_PERMS, build_rel_bias_table, dora_indicator_to_dora,
    fast_observe_river_tokens, sym18_tok_tile_id,
)
from phase2d_arm_bplusplus_v2 import actor_apply_v2, init_actor_v2, set_init_bias_v2  # noqa: E402


def check(cond, msg):
    print(('  OK   ' if cond else '  FAIL ') + msg, flush=True)
    if not cond:
        raise SystemExit(1)


def test_rel_table():
    print('[1] REL_TABLE invariance', flush=True)
    rel = np.asarray(build_rel_bias_table())
    check(rel.shape == (34, 34) and rel.dtype == np.int32, f'shape {rel.shape} dtype {rel.dtype}')
    check(rel.min() >= 0 and rel.max() < REL_PAD, f'ids in [0, {REL_PAD}) (range {rel.min()}..{rel.max()})')
    bad = 0
    for g in SYM18_TILE_PERMS:
        bad += int((rel[np.ix_(g, g)] != rel).sum())
    check(bad == 0, f'invariant under all {NUM_SYM18} perms x 34x34 pairs (violations={bad})')
    check(rel[0, 1] != rel[1, 0], 'signed same-suit diff distinguishes upper/lower neighbours')
    check(len(np.unique(rel)) == 25, f'all 25 tile-pair relation ids used ({len(np.unique(rel))})')


def py_decode(state):
    """Pure-Python reference decode of the public tokens (last 96 events)."""
    ah = np.asarray(state.round_state.action_history, np.int64)
    c_p = int(state.current_player)
    evs, last_disc, riichi_at = [], None, {}
    for i in range(ah.shape[1]):
        p, a, t = ah[:, i]
        if p < 0:
            continue
        rel = (p - c_p) % 4
        if t >= 0 and 0 <= a < 37:
            evs.append((i, rel, 0, int(t == 1), int(a)))
            last_disc = int(a)
        elif t < 0 and a == Action.RIICHI:
            evs.append((i, rel, 1, 0, -1))
            riichi_at.setdefault(rel, i)
        elif t < 0 and Action.PON <= a <= Action.CHI_R_RED:
            evs.append((i, rel, 2, 0, -1 if last_disc is None else last_disc))
        elif t < 0 and 37 <= a < 71:
            evs.append((i, rel, 2, 0, int(a - 37)))
    dora = set(int(x) for x in np.asarray(dora_indicator_to_dora(state.round_state.dora_indicators[:5])) if x >= 0)
    n = len(evs)
    feat = np.zeros((RIVER_TOKENS, RIVER_TOK_DIM), np.float32)
    tid = np.full(RIVER_TOKENS, -1, np.int32)
    tv = np.zeros(RIVER_TOKENS, np.float32)
    for k, (i, rel, kind, tg, raw) in enumerate(evs):
        if k < n - RIVER_TOKENS:
            continue
        s = k - max(n - RIVER_TOKENS, 0)
        t = -1 if raw < 0 else (raw if raw < 34 else (raw - 34) * 9 + 4)
        f = feat[s]
        f[rel] = 1
        f[4 + kind] = 1
        f[7] = tg
        if 0 <= t < 27:
            f[8 + t % 9] = 1
            f[17] = 1
        elif 27 <= t < 31:
            f[18] = 1
            f[20 + t - 27] = 1
        elif t >= 31:
            f[19] = 1
        f[24] = float(raw >= 34)
        f[25] = float(t >= 0 and t in dora)
        for r in (1, 2, 3):
            f[26 + r - 1] = float(r in riichi_at and i >= riichi_at[r])
        f[29] = k / RIVER_TOKENS  # compared with atol 1e-6 (XLA may use a reciprocal multiply)
        f[30] = (n - 1 - k) / RIVER_TOKENS
        tid[s], tv[s] = t, 1.0
    return feat, tid, tv


def relabel_history(state, sym):
    """Apply group element ``sym`` to every tile in action_history + dora indicators (a relabelled real state)."""
    g = SYM18_TILE_PERMS[sym]
    sp = SYM18_SUIT_PERMS[sym // 3]
    ah = np.asarray(state.round_state.action_history).astype(np.int64).copy()
    for i in range(ah.shape[1]):
        p, a, t = ah[:, i]
        if p < 0:
            continue
        if t >= 0 and 0 <= a < 34:
            ah[1, i] = g[a]
        elif t >= 0 and 34 <= a < 37:
            ah[1, i] = 34 + sp[a - 34]
        elif t < 0 and 37 <= a < 71:
            ah[1, i] = 37 + g[a - 37]
    ind = np.asarray(state.round_state.dora_indicators).astype(np.int64).copy()
    for j, x in enumerate(ind):
        if 0 <= x < 34:
            ind[j] = g[x]
        elif 34 <= x < 37:
            ind[j] = 34 + sp[x - 34]
    rs = state.round_state.replace(
        action_history=jnp.asarray(ah, state.round_state.action_history.dtype),
        dora_indicators=jnp.asarray(ind, state.round_state.dora_indicators.dtype))
    return state.replace(round_state=rs)


def scramble_hidden(state, key):
    """Randomise every field fast_observe_river_tokens must NOT read."""
    ks = jax.random.split(key, 8)
    pl, rs = state.players, state.round_state
    rnd = lambda k, x, hi: jax.random.randint(k, x.shape, 0, hi).astype(x.dtype)  # noqa: E731
    pl = pl.replace(hand=rnd(ks[0], pl.hand, 4), hand_with_red=rnd(ks[1], pl.hand_with_red, 4),
                    can_win=rnd(ks[2], pl.can_win, 2).astype(pl.can_win.dtype), fan=rnd(ks[3], pl.fan, 13),
                    river=rnd(ks[4], pl.river, 37), riichi=rnd(ks[6], pl.riichi, 2).astype(pl.riichi.dtype))
    rs = rs.replace(deck=jax.random.permutation(ks[5], rs.deck), last_draw=rnd(ks[7], rs.last_draw, 34),
                    score=rnd(ks[7], rs.score, 500), seat_wind=rnd(ks[6], rs.seat_wind, 4),
                    round=rnd(ks[5], rs.round, 8))
    return state.replace(players=pl, round_state=rs,
                         legal_action_mask=jax.random.bernoulli(ks[0], 0.5, state.legal_action_mask.shape))


def test_tokens(n_games=3, max_steps=400, seed=0):
    print('[2] fast_observe_river_tokens', flush=True)
    env = mahjax.make('red_4p', round_mode='half', order_points=[0, 0, 0, 0])
    tok_fn = jax.jit(fast_observe_river_tokens)
    step = jax.jit(env.step)
    from mahjax_ppo_v1 import shanten_greedy_action
    greedy = jax.jit(lambda st: shanten_greedy_action(env.observe(st), st.legal_action_mask))
    st0 = env.init(jax.random.PRNGKey(seed))
    f0, t0, v0 = tok_fn(st0)
    check(float(v0.sum()) == 0.0 and bool((t0 == -1).all()) and float(jnp.abs(f0).sum()) == 0.0,
          'turn 0: all padding (tok_valid.sum()==0, tok_tile_id==-1, tok_feat==0)')
    check(not bool(jnp.isnan(f0).any()), 'turn 0: no NaN')
    rng = np.random.default_rng(seed)
    n_chk = n_leak = n_ref = n_sym = 0
    max_valid = 0
    kinds = np.zeros(3)
    for g in range(n_games):
        key = jax.random.PRNGKey(100 + g)
        st = env.init(key)
        for i in range(max_steps):
            if bool(st.terminated):
                break
            mask = np.asarray(st.legal_action_mask)
            legal = np.flatnonzero(mask)
            # even games: shanten-greedy (reaches tenpai -> riichi); odd games: random with call preference
            if mask[Action.RIICHI] and rng.random() < 0.8:
                a = int(Action.RIICHI)
            elif g % 2 == 0:
                a = int(greedy(st)) if rng.random() < 0.9 else int(rng.choice(legal))
            else:
                pref = [x for x in legal if x in (Action.PON, Action.CHI_L, Action.CHI_M, Action.CHI_R)]
                a = int(rng.choice(pref)) if pref and rng.random() < 0.7 else int(rng.choice(legal))
            st = step(st, jnp.int32(a), jax.random.fold_in(key, i + 1))
            if i % 3:
                continue
            f, t, v = tok_fn(st)
            n_chk += 1
            max_valid = max(max_valid, int(v.sum()))
            kinds += np.asarray((f[:, 4:7] * v[:, None]).sum(0))
            fl, tl, vl = tok_fn(scramble_hidden(st, jax.random.fold_in(key, 10_000 + i)))
            n_leak += int(not (np.array_equal(f, fl) and np.array_equal(t, tl) and np.array_equal(v, vl)))
            rf, rt, rv = py_decode(st)
            n_ref += int(not (np.allclose(f, rf, rtol=0, atol=1e-6) and np.array_equal(t, rt) and np.array_equal(v, rv)))
            sym = int(rng.integers(1, NUM_SYM18))
            fs, ts, vs = tok_fn(relabel_history(st, sym))
            ok = (np.array_equal(f, fs) and np.array_equal(v, vs)
                  and np.array_equal(ts, np.asarray(sym18_tok_tile_id(t, sym))))
            n_sym += int(not ok)
            check(not bool(jnp.isnan(f).any()), 'no NaN') if n_chk == 1 else None
    print(f'  ..   {n_chk} states, max valid tokens={max_valid}, event kinds [discard, riichi, call]={kinds.tolist()}')
    check(n_leak == 0, f'zero hidden-info leakage (hidden fields scrambled; mismatches={n_leak}/{n_chk})')
    check(n_ref == 0, f'matches pure-Python decode of action_history (mismatches={n_ref}/{n_chk})')
    check(n_sym == 0, f'18x: tok_feat/tok_valid invariant, tile ids map by g on relabelled history ({n_sym}/{n_chk})')
    check(kinds[1] > 0 and kinds[2] > 0, 'riichi and call tokens exercised')
    # synthetic > 96-event history: only the LAST 96 are kept, chronologically
    L = st0.round_state.action_history.shape[1]
    ah = np.full((3, L), -1, np.int64)
    n_syn = 150
    for i in range(n_syn):
        ah[:, i] = (i % 4, (i * 7) % 37, i % 2)
    ah[:, 20] = (2, Action.RIICHI, -1)
    st_syn = st0.replace(round_state=st0.round_state.replace(
        action_history=jnp.asarray(ah, st0.round_state.action_history.dtype)))
    f, t, v = tok_fn(st_syn)
    rf, rt, rv = py_decode(st_syn)
    check(int(v.sum()) == RIVER_TOKENS and np.allclose(f, rf, rtol=0, atol=1e-6) and np.array_equal(t, rt),
          f'{n_syn}-event history truncated to the last {RIVER_TOKENS} (matches reference)')
    check(abs(float(f[-1, 30])) < 1e-9 and abs(float(f[-1, 29]) - (n_syn - 1) / RIVER_TOKENS) < 1e-6,
          'newest token in the last slot (age 0)')
    return st0


def test_actor(st0, save_ckpt=None):
    print('[3] actor_apply_v2 18x equivariance', flush=True)
    key = jax.random.PRNGKey(0)
    params = set_init_bias_v2(init_actor_v2(key, FAST_TILE_CHANNELS_V3, FAST_GLOB_DIM_V3), 1.2, 0.8)
    # randomise heads / rel_bias so the test is not trivially passed by the 0.01-scale / zero init
    leaves, tdef = jax.tree_util.tree_flatten(params)
    ks = jax.random.split(jax.random.PRNGKey(1), len(leaves))
    leaves = [x + 0.2 * jax.random.normal(k, x.shape) for x, k in zip(leaves, ks)]
    p_rand = jax.tree_util.tree_unflatten(tdef, leaves)
    B = 6
    kk = jax.random.split(jax.random.PRNGKey(2), 5)
    tf = jax.random.uniform(kk[0], (B, 34, FAST_TILE_CHANNELS_V3))
    gf = jax.random.normal(kk[1], (B, FAST_GLOB_DIM_V3))
    tok = jax.random.uniform(kk[2], (B, RIVER_TOKENS, RIVER_TOK_DIM))
    tid = jax.random.randint(kk[3], (B, RIVER_TOKENS), -1, 34)
    n_valid = jnp.array([0, 1, 5, 40, 96, 96])  # row 0: turn 0 (no valid token)
    tv = (jnp.arange(RIVER_TOKENS)[None] < n_valid[:, None]).astype(jnp.float32)
    tid = jnp.where(tv > 0, tid, -1)
    f = jax.jit(actor_apply_v2)
    for name, p in (('init', params), ('randomised', p_rand)):
        lg, v, h = f(p, tf, gf, tok, tid, tv)
        check(bool(jnp.isfinite(lg).all() & jnp.isfinite(v).all() & jnp.isfinite(h).all()),
              f'[{name}] no NaN/Inf (incl. all-padding row)')
        worst = 0.0
        for s in range(NUM_SYM18):
            tf_s = jnp.take(tf, jnp.asarray(SYM18_TILE_INV[s]), axis=1)
            tid_s = sym18_tok_tile_id(tid, s)
            lg_s, v_s, h_s = f(p, tf_s, gf, tok, tid_s, tv)
            want = jnp.take(lg, jnp.asarray(SYM18_ACTION_INV[s]), axis=1)  # new[g(a)] = old[a]
            d = max(float(jnp.abs(lg_s - want).max()), float(jnp.abs(v_s - v).max()), float(jnp.abs(h_s - h).max()))
            worst = max(worst, d)
        check(worst < 1e-4, f'[{name}] max|diff| over all {NUM_SYM18} perms = {worst:.3e} (< 1e-4)')
        if name == 'randomised':  # the test must be able to fail: a non-equivariant perturbation is caught
            lg_bad, _, _ = f(p, jnp.take(tf, jnp.asarray(SYM18_TILE_INV[4]), axis=1), gf, tok, tid, tv)
            gap = float(jnp.abs(lg_bad - jnp.take(lg, jnp.asarray(SYM18_ACTION_INV[4]), axis=1)).max())
            check(gap > 1e-3, f'[{name}] sanity: permuting tiles WITHOUT relabelling token ids changes logits ({gap:.3e})')
    # real turn-0 tokens
    t_f, t_id, t_v = fast_observe_river_tokens(st0)
    lg0, v0, _ = actor_apply_v2(params, tf[0], gf[0], t_f, t_id, t_v)
    check(bool(jnp.isfinite(lg0).all()) and bool(jnp.isfinite(v0)), 'real turn-0 tokens -> finite logits (unbatched)')
    if save_ckpt:
        Path(save_ckpt).parent.mkdir(parents=True, exist_ok=True)
        with open(save_ckpt, 'wb') as fh:
            pickle.dump(jax.tree_util.tree_map(np.asarray, params), fh)
        print(f'  ..   saved initialised Bplusplus_v2 actor -> {save_ckpt}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--save-ckpt', default='')
    ap.add_argument('--games', type=int, default=3)
    a = ap.parse_args()
    test_rel_table()
    st0 = test_tokens(a.games)
    test_actor(st0, a.save_ckpt or None)
    print('ALL CHECKS PASSED', flush=True)


if __name__ == '__main__':
    main()
