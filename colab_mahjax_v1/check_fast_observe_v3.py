"""CPU unit checks for fast_mahjax.fast_observe_v3.

    JAX_PLATFORMS=cpu PYTHONPATH=vendor/mahjax:colab_mahjax_v1 python colab_mahjax_v1/check_fast_observe_v3.py

1. 18x equivariance: fast_observe_v3(relabel_g(state)) == apply_sym18(fast_observe_v3(state), g) for all 18 g
   (full State relabel: hands, rivers, melds, action_history, dora, last_draw, target, legal masks).
2. Zero leakage: scrambling opponent hands / hand_with_red / can_win / fan / deck / ura-dora leaves the obs bit-identical.
3. ukeire == brute force over Shanten.number (random hands of 2..14 tiles incl. count==4 edge cases).
4. history channels == a pure-Python reference parser of action_history; v2 prefix bit-identical.
"""
import functools
import sys

import jax
import jax.numpy as jnp
import numpy as np

import mahjax
from mahjax.common.action import Action
from mahjax.common.shanten import Shanten

import fast_mahjax as fm

rng = np.random.default_rng(0)
sc = fm.load_shanten_cache_flat()
env = mahjax.make('red_4p')
obs3 = jax.jit(fm.fast_observe_v3)
obs2 = jax.jit(fm.fast_observe_v2)
step = jax.jit(env.step)
assert fm.FAST_TILE_CHANNELS_V3 == 42 and fm.FAST_GLOB_DIM_V3 == 44


# ---------------------------------------------------------------- 3. ukeire vs brute force
num_v = jax.jit(jax.vmap(Shanten.number))
uk_j = jax.jit(fm.shanten_discard_ukeire)


def brute_ukeire(hand, seen):
    held = np.nonzero(hand)[0]
    out = np.zeros(34)
    after = np.full(34, -99)
    hands, idx = [], []
    for t in held:
        h1 = hand.copy(); h1[t] -= 1
        hands.append(h1); idx.append((t, -1))
        for u in range(34):
            if h1[u] < 4:
                h2 = h1.copy(); h2[u] += 1
                hands.append(h2); idx.append((t, u))
    sh = np.asarray(num_v(jnp.asarray(np.stack(hands), jnp.int32)))
    base = {t: s for (t, u), s in zip(idx, sh) if u < 0}
    for (t, u), s in zip(idx, sh):
        if u < 0:
            after[t] = s
        elif s < base[t]:
            out[t] += max(0, 4 - seen[u])
    return int(num_v(jnp.asarray(hand[None], jnp.int32))[0]), after, out


def random_hand(n_tiles):
    while True:
        h = np.zeros(34, np.int32)
        for t in rng.integers(0, 34, size=n_tiles):
            h[t] += 1
        if h.max() <= 4:
            return h


cases = [random_hand(n) for n in [14] * 40 + [11] * 10 + [8] * 8 + [5] * 6 + [2] * 4]
# count==4 / carry edge cases: quads at 9m (digit 5^0), 1m (5^8), honors top & bottom, adjacent quads
edge = [
    {0: 4, 1: 4, 2: 3, 3: 3},  # 1m x4, 2m x4 ...
    {8: 4, 7: 4, 6: 4, 5: 2},
    {27: 4, 33: 4, 31: 3, 0: 3},
    {9: 4, 17: 4, 18: 4, 26: 2},
    {4: 4, 13: 4, 22: 4, 30: 2},
    {0: 2, 8: 2, 9: 1, 17: 1, 18: 1, 26: 1, 27: 1, 28: 1, 29: 1, 30: 1, 31: 1, 32: 1},  # kokushi 1-shanten
    {0: 2, 2: 2, 4: 2, 6: 2, 9: 2, 11: 2, 13: 1, 14: 1},  # chiitoi
]
for e in edge:
    h = np.zeros(34, np.int32)
    for k, v in e.items():
        h[k] = v
    assert h.sum() == 14, h.sum()
    cases.append(h)
n_uk = 0
for h in cases:
    seen = h + rng.integers(0, 2, size=34) * (h < 4)
    seen = np.minimum(seen, 4)
    cur, after, uk = uk_j(jnp.asarray(h), jnp.asarray(seen, jnp.float32), sc)
    bcur, bafter, buk = brute_ukeire(h, seen)
    held = h > 0
    assert int(cur) == bcur, (h, int(cur), bcur)
    np.testing.assert_array_equal(np.asarray(after)[held], bafter[held])
    np.testing.assert_allclose(np.asarray(uk)[held], buk[held], atol=1e-6, err_msg=str(h))
    n_uk += 1
print(f'[ok] ukeire == brute force on {n_uk} hands ({len(edge)} count==4 / kokushi / chiitoi edge cases)')


# ---------------------------------------------------------------- roll out diverse states
def policy(st, k):
    """Greedy-ish: win > riichi > min-shanten discard; calls with prob .35."""
    m = np.asarray(st.legal_action_mask)
    for a in (Action.TSUMO, Action.RON, Action.RIICHI):
        if m[a]:
            return a
    calls = [a for a in range(Action.PON, Action.CHI_R_RED + 1) if m[a]]
    if calls and m[Action.PASS]:
        return int(rng.choice(calls)) if rng.random() < 0.35 else Action.PASS
    tf, _ = obs2(st, sc)
    is_min = np.asarray(tf[:, fm.TC_MIN_SHANTEN_DISCARD]) > 0
    legal = np.nonzero(m)[0]
    if is_min.any() and rng.random() < 0.9:
        cands = [a for a in legal if a < 34 and is_min[a]]
        if m[Action.TSUMOGIRI]:
            ld = int(st.round_state.last_draw)
            ld = (ld - 34) * 9 + 4 if ld >= 34 else ld
            if 0 <= ld < 34 and is_min[ld]:
                cands.append(Action.TSUMOGIRI)
        if cands:
            return int(rng.choice(cands))
    return int(rng.choice(legal))


states = []
for g in range(6):
    st = env.init(jax.random.PRNGKey(100 + g))
    k = jax.random.PRNGKey(1000 + g)
    for i in range(260):
        if bool(st.terminated):
            break
        k, sk = jax.random.split(k)
        if i % 7 == 0 or (np.asarray(st.players.riichi).any() and i % 2 == 0):
            states.append(st)
        st = step(st, policy(st, sk), sk)
n_riichi = sum(bool(np.asarray(s.players.riichi).any()) for s in states)
n_melds = sum(int(np.asarray(s.players.meld_counts).sum() > 0) for s in states)
print(f'[..] collected {len(states)} states ({n_riichi} with a riichi, {n_melds} with melds)')
assert n_riichi > 5 and n_melds > 5


# ---------------------------------------------------------------- 4. reference parser + v2 prefix
def fold(t):
    return (t - 34) * 9 + 4 if t >= 34 else t


def ref_history(st):
    ah = np.asarray(st.round_state.action_history).astype(int)
    cp = int(st.current_player)
    gen = np.zeros((34, 3)); pas = np.zeros((34, 3)); rt = np.zeros((34, 3))
    first = np.zeros((34, 3)); last = np.zeros((34, 3))
    for s in range(3):
        seat = (cp + 1 + s) % 4
        r_pos, ordn, got_rt = None, 0, False
        for i in range(ah.shape[1]):
            p, a, tg = ah[:, i]
            if p < 0:
                continue
            if p == seat and tg < 0 and a == Action.RIICHI and r_pos is None:
                r_pos = i
            if tg >= 0:
                t = fold(a)
                if r_pos is not None and i >= r_pos:
                    pas[t, s] = 1
                if p == seat:
                    ordn += 1
                    gen[t, s] = 1
                    if first[t, s] == 0:
                        first[t, s] = ordn
                    last[t, s] = ordn
                    if r_pos is not None and i > r_pos and not got_rt:
                        rt[t, s] = 1; got_rt = True
    safe = (gen + pas) > 0
    suji = np.zeros((34, 3))
    for s in range(3):
        for b in range(3):
            for n in range(9):
                ok_hi = n + 3 > 8 or safe[b * 9 + n + 3, s]
                ok_lo = n - 3 < 0 or safe[b * 9 + n - 3, s]
                suji[b * 9 + n, s] = ok_hi and ok_lo
    return np.concatenate([gen, pas, rt, first / 24, last / 24, suji], 1)


def ref_kabe(seen, thr):
    out = np.zeros(34)
    for b in range(3):
        q = seen[b * 9:(b + 1) * 9] >= thr
        for n in range(9):
            hi = n > 5 or q[n + 1] or q[n + 2]
            lo = n < 3 or q[n - 1] or q[n - 2]
            out[b * 9 + n] = hi and lo
    return out


for st in states:
    tf3, gf3 = obs3(st, sc)
    tf2, gf2 = obs2(st, sc)
    tf3, gf3 = np.asarray(tf3), np.asarray(gf3)
    assert tf3.shape == (34, 42) and gf3.shape == (44,) and tf3.dtype == np.float32
    np.testing.assert_array_equal(tf3[:, :20], np.asarray(tf2))
    np.testing.assert_array_equal(gf3, np.asarray(gf2))
    np.testing.assert_allclose(tf3[:, 20:38], ref_history(st), atol=1e-6)
    seen = np.round(tf3[:, fm.TC_SEEN] * 4)
    np.testing.assert_array_equal(tf3[:, 38], ref_kabe(seen, 4))
    np.testing.assert_array_equal(tf3[:, 39], ref_kabe(seen, 3))
    # ukeire channel vs brute force on discard nodes
    if tf3[:, fm.TC_MIN_SHANTEN_DISCARD].any():
        hand = np.asarray(st.players.hand[int(st.current_player)]).astype(np.int32)
        _, bafter, buk = brute_ukeire(hand, seen)
        dn, l34 = fm.own_legal_discard_types(st)
        legal = np.asarray(l34) & (hand > 0) & bool(dn)
        np.testing.assert_allclose(tf3[legal, fm.TC_UKEIRE] * 32, buk[legal], atol=1e-5)
        assert (tf3[~legal, fm.TC_UKEIRE] == 0).all()
        mins = tf3[:, fm.TC_MIN_SHANTEN_DISCARD] > 0
        best = buk[mins].max()
        np.testing.assert_array_equal(tf3[:, fm.TC_MAX_UKEIRE_MIN_SHANTEN] > 0, mins & (buk == best))
print(f'[ok] v2 prefix bit-identical; history/suji/kabe/ukeire == reference on {len(states)} states')


# ---------------------------------------------------------------- 2. zero leakage
for st in states:
    tf, gf = obs3(st, sc)
    c = int(st.current_player)
    others = jnp.array([(c + i) % 4 for i in (1, 2, 3)])
    pl = st.players.replace(
        hand=st.players.hand.at[others].set(jnp.int8(1)),
        hand_with_red=st.players.hand_with_red.at[others].set(jnp.int8(1)),
        can_win=st.players.can_win.at[others].set(True),
        fan=st.players.fan.at[others].set(9))
    rs = st.round_state.replace(deck=jnp.zeros_like(st.round_state.deck),
                                ura_dora_indicators=jnp.zeros_like(st.round_state.ura_dora_indicators))
    tf2, gf2 = obs3(st.replace(players=pl, round_state=rs), sc)
    assert (np.asarray(tf2) == np.asarray(tf)).all() and (np.asarray(gf2) == np.asarray(gf)).all()
print(f'[ok] zero hidden-info leakage on {len(states)} states')


# ---------------------------------------------------------------- 1. 18x equivariance (full State relabel)
def relabel_state(st, i):
    g = fm.SYM18_TILE_PERMS[i]
    sp = fm.SYM18_SUIT_PERMS[i // 3]
    gr = np.concatenate([g, 34 + sp]).astype(np.int64)  # red-aware forward map (37,)
    ginv = np.argsort(g); grinv = np.argsort(gr)
    ag = fm.SYM18_ACTION_PERMS[i]; ainv = np.argsort(ag)

    def tmap(x):  # red-aware tile ids, negatives unchanged
        x = np.asarray(x).astype(np.int64)
        return np.where(x >= 0, gr[np.clip(x, 0, 36)], x)

    pl, rs = st.players, st.round_state
    hand = np.asarray(pl.hand)[:, ginv]
    hwr = np.asarray(pl.hand_with_red)[:, grinv]
    can_win = np.asarray(pl.can_win)[:, ginv]
    pon = np.asarray(pl.pon)[:, ginv]
    river = np.asarray(pl.river).astype(np.int64)
    empty = river == 0xFFFF
    river = np.where(empty, river, (river & ~0x3F) | gr[np.clip(river & 0x3F, 0, 36)]).astype(np.uint16)
    melds = np.asarray(pl.melds).astype(np.int64)
    m_empty = melds == int(fm.EMPTY_MELD)
    act = melds & 0x7F
    tgt = (melds >> 7) & 0x3F
    act_n = np.where((act >= 37) & (act < 71), 37 + g[np.clip(act - 37, 0, 33)], act)
    tgt_n = g[np.clip(tgt, 0, 33)]
    melds = np.where(m_empty, melds, (melds & ~0x1FFF) | (tgt_n << 7) | act_n).astype(np.uint16)
    lam = np.asarray(pl.legal_action_mask)[:, ainv]
    ah = np.asarray(rs.action_history).astype(np.int64)
    a1 = ah[1]
    a1 = np.where(ah[2] >= 0, gr[np.clip(a1, 0, 36)],
                  np.where((a1 >= 37) & (a1 < 71), 37 + g[np.clip(a1 - 37, 0, 33)], a1))
    ah = np.stack([ah[0], np.where(ah[0] >= 0, a1, ah[1]), ah[2]]).astype(np.int8)
    J = lambda x, ref: jnp.asarray(x, dtype=ref.dtype)  # noqa: E731
    pl = pl.replace(hand=J(hand, pl.hand), hand_with_red=J(hwr, pl.hand_with_red), can_win=J(can_win, pl.can_win),
                    pon=J(pon, pl.pon), river=J(river, pl.river), melds=J(melds, pl.melds),
                    legal_action_mask=J(lam, pl.legal_action_mask))
    rs = rs.replace(action_history=J(ah, rs.action_history), dora_indicators=J(tmap(rs.dora_indicators), rs.dora_indicators),
                    ura_dora_indicators=J(tmap(rs.ura_dora_indicators), rs.ura_dora_indicators),
                    deck=J(tmap(rs.deck), rs.deck), last_draw=J(tmap(rs.last_draw), rs.last_draw),
                    target=J(tmap(rs.target), rs.target))
    mask = np.asarray(st.legal_action_mask)[ainv]
    return st.replace(players=pl, round_state=rs, legal_action_mask=J(mask, st.legal_action_mask))


sym = jax.jit(fm.apply_sym18)
n_eq = 0
for j, st in enumerate(states):
    tf, gf = obs3(st, sc)
    for i in range(fm.NUM_SYM18):
        tf_g, gf_g = obs3(relabel_state(st, i), sc)
        tf_s, _, mask_s = sym(tf, jnp.int32(0), st.legal_action_mask, i)
        np.testing.assert_array_equal(np.asarray(tf_g), np.asarray(tf_s), err_msg=f'state {j} sym {i}')
        np.testing.assert_array_equal(np.asarray(gf_g), np.asarray(gf))
        n_eq += 1
print(f'[ok] 18x equivariance: obs3(g.state) == apply_sym18(obs3(state), g) on {len(states)} states x 18 = {n_eq}')
print('ALL CHECKS PASSED')
sys.exit(0)
