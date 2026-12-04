"""CPU checks for call_shanten.py + fast_mahjax.fast_observe_v6 + the v5 -> v6 zero-loss actor upgrade.

    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python check_call_shanten.py [--v5-ckpt DIR] [--games 4]

1. Hand cases: good-shape chi advances / shape-breaking chi keeps shanten / pon worsens / kuikae (CHI_L suji,
   CHI_M called type) blocks the only tenpai discard / tenpai-keeping pon and open kan; call_shanten_features and
   apply_call_shanten_guard (off / strict_advance / advance_or_tenpai, PASS-less node, batched) as expected.
   Already-melded hands (Fable A-1): 1-meld 10-tile ``9m 1p 1s EE W N P F C`` + EE pon is normal 5 -> 4 (advance,
   kept by both guard modes) although Shanten.number (thirteen orphans) says 3; a closed kan also switches cur_sh to
   the normal form; the same tiles without a meld keep Shanten.number.
2. Mahjax-transition reference on real rollout call nodes: for every legal PON / CHI / red variant,
   env.step(call) -> the caller's discard node; min over Mahjax's OWN legal (kuikae-masked) discards of
   Shanten.normal(hand - t) - 1 == after_sh. OPEN_KAN == Shanten.normal(hand - 3*target) - 1. cur_sh ==
   Shanten.number on meld-free hands and Shanten.normal - 1 on melded hands (both exercised); on meld-free hands the
   (8,) feature bits equal the legacy all-forms (Shanten.discard) post-call computation.
3. fast_observe_v6: tile_feat / glob_feat[:60] bit-identical to v5, glob_feat[60:] == call_shanten_features,
   zero hidden-info leakage, and EXACT 18x invariance (max|diff| == 0.0) of the 8 dims, the (cur, legal, after on
   legal kinds) table and the whole v6 glob over all 18 SYM18 relabelings.
4. upgrade_actor_glob_dim: a v5 actor (--v5-ckpt, else a random v4-arch v5 actor) zero-row upgraded to glob 68
   gives logits / V_pub / h / x / z_ten / z_deal bit-identical (max|diff| == 0.0) to the v5 actor on the v5 obs;
   the trainer's critic / GRP references do not depend on glob_dim; Soft-MoE / shrinking upgrades are refused.
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import mahjax  # noqa: E402
from mahjax.common.action import Action  # noqa: E402
from mahjax.common.shanten import Shanten  # noqa: E402

import fast_mahjax as fm  # noqa: E402
from call_shanten import (CALL_KIND_NAMES, GUARD_NEG, K_CHI_L, K_CHI_M, K_CHI_R, K_OPEN_KAN, K_PON,  # noqa: E402
                          apply_call_shanten_guard, call_shanten_features, call_shanten_table)
from check_fast_observe_v4 import relabel_state, scramble_hidden  # noqa: E402

_HERE = Path(__file__).resolve().parent
NEW = slice(fm.FAST_GLOB_DIM_V5, fm.FAST_GLOB_DIM_V6)
A = Action
KIND_OF = {int(A.PON): K_PON, int(A.PON_RED): K_PON, int(A.CHI_L): K_CHI_L, int(A.CHI_L_RED): K_CHI_L,
           int(A.CHI_M): K_CHI_M, int(A.CHI_M_RED): K_CHI_M, int(A.CHI_R): K_CHI_R, int(A.CHI_R_RED): K_CHI_R}
CALLS = (int(A.PON), int(A.PON_RED), int(A.CHI_L), int(A.CHI_L_RED), int(A.CHI_M), int(A.CHI_M_RED), int(A.CHI_R),
         int(A.CHI_R_RED), int(A.OPEN_KAN))


def check(cond, msg):
    print(f'  {"ok" if cond else "FAIL"}   {msg}', flush=True)
    if not cond:
        sys.exit(1)


def hand34(s: str) -> np.ndarray:
    """'45m123p789p23s11z' -> (34,) counts; z: 1-4 = ESWN, 5-7 = haku hatsu chun."""
    h, digits = np.zeros(34, np.int32), []
    for ch in s:
        if ch.isdigit():
            digits.append(int(ch))
            continue
        base = {'m': 0, 'p': 9, 's': 18, 'z': 27}[ch]
        for d in digits:
            h[base + d - 1] += 1
        digits = []
    return h


def tile(s: str) -> int:
    return int(np.flatnonzero(hand34(s))[0])


# ---------------------------------------------------------------- 1. hand cases
def make_state(base, hand_s, target_s, legal, with_pass=True, n_melds=0, concealed=True):
    """Seat-0 call node. ``n_melds`` only sets ``meld_counts`` / ``is_hand_concealed`` (what call_shanten reads)."""
    h = hand34(hand_s)
    assert h.sum() == 13 - 3 * n_melds, (hand_s, h.sum(), n_melds)
    mask = np.zeros(87, bool)
    mask[list(legal)] = True
    mask[int(A.PASS)] = with_pass
    pl = base.players.replace(
        hand=base.players.hand.at[0].set(jnp.asarray(h, base.players.hand.dtype)),
        meld_counts=base.players.meld_counts.at[0].set(jnp.asarray(n_melds, base.players.meld_counts.dtype)),
        is_hand_concealed=base.players.is_hand_concealed.at[0].set(bool(concealed)))
    rs = base.round_state.replace(target=jnp.asarray(tile(target_s), base.round_state.target.dtype))
    return base.replace(current_player=jnp.asarray(0, base.current_player.dtype), players=pl, round_state=rs,
                        legal_action_mask=jnp.asarray(mask))


def test_cases(base, sc):
    print('[1] hand cases', flush=True)
    table = jax.jit(call_shanten_table)
    feats = jax.jit(call_shanten_features)
    guard = {m: jax.jit(lambda lg, st, c, m=m: apply_call_shanten_guard(lg, st, c, m))
             for m in ('strict_advance', 'advance_or_tenpai')}
    cases = [
        # name, hand, target, legal calls, cur, after {kind: sh}, feats (adv4, ten4)
        ('good-shape chi advances (1-sh -> tenpai)', '45m123p789p23s114z', '3m', [A.CHI_L],
         1, {K_CHI_L: 0}, ([0, 1, 0, 0], [0, 1, 0, 0])),
        ('chi breaking a complete run keeps 1-shanten', '456m123p789p25s11z', '3m', [A.CHI_L],
         1, {K_CHI_L: 1}, ([0, 0, 0, 0], [0, 0, 0, 0])),
        ('pon breaking two runs worsens (tenpai -> 1-sh)', '123m234m567p789s1z', '2m', [A.PON],
         0, {K_PON: 1}, ([0, 0, 0, 0], [0, 0, 0, 0])),
        ('kuikae: CHI_L forbids T+3 (6m) -> no tenpai', '456m123p789p23s11z', '3m',
         [A.CHI_L], 0, {K_CHI_L: 1}, ([0, 0, 0, 0], [0, 0, 0, 0])),
        ('kuikae: CHI_M forbids the called type', '456m123p789p23s11z', '5m', [A.CHI_M],
         0, {K_CHI_M: 1}, ([0, 0, 0, 0], [0, 0, 0, 0])),
        ('kuikae: CHI_R forbids T-3 (3m)', '345m123p789p23s11z', '6m', [A.CHI_R],
         0, {K_CHI_R: 1}, ([0, 0, 0, 0], [0, 0, 0, 0])),
        ('CHI_L on a 7 has no suji partner (T+3 would be 1p: discarding 1p stays legal)', '89m1456p789s23s11z', '7m',
         [A.CHI_L], 1, {K_CHI_L: 0}, ([0, 1, 0, 0], [0, 1, 0, 0])),
        ('tenpai-keeping yakuhai pon (shanpon 2s / chun)', '123m456p789s22s77z', '7z', [A.PON],
         0, {K_PON: 0}, ([0, 0, 0, 0], [1, 0, 0, 0])),
        ('open kan / pon of a concealed triplet keeps tenpai', '123m456p222p789s1z', '2p', [A.PON, A.OPEN_KAN],
         0, {K_PON: 0, K_OPEN_KAN: 0}, ([0, 0, 0, 0], [1, 0, 0, 0])),
        ('same target: chi advances to tenpai, pon does not', '3455m46p123s789s1z', '5m',
         [A.PON, A.CHI_R], 1, {K_PON: 1, K_CHI_R: 0}, ([0, 0, 0, 1], [0, 0, 0, 1])),
    ]
    fable = '9m1p1s1134567z'  # 9m 1p 1s EE W N haku hatsu chun (10 tiles)
    meld_cases = [  # name, hand, target, legal, n_melds, concealed, cur, after, feats
        ('Fable A-1: 1 open meld, EE pon advances normal 5 -> 4 (Shanten.number would say 3)', fable, '1z',
         [A.PON], 1, False, 5, {K_PON: 4}, ([1, 0, 0, 0], [0, 0, 0, 0])),
        ('closed kan (is_hand_concealed stays True) also excludes seven pairs / thirteen orphans', fable, '1z',
         [A.PON], 1, True, 5, {K_PON: 4}, ([1, 0, 0, 0], [0, 0, 0, 0])),
        ('2 open melds: 22s pon -> tanki tenpai (1 -> 0)', '9m456p22s1z', '2s', [A.PON], 2, False, 1, {K_PON: 0},
         ([1, 0, 0, 0], [1, 0, 0, 0])),
    ]
    n_bad = 0
    for name, h, t, legal, nm, conc, cur_e, after_e, (adv_e, ten_e) in (
            [(*c[:4], 0, True, *c[4:]) for c in cases] + meld_cases):
        st = make_state(base, h, t, [int(a) for a in legal], n_melds=nm, concealed=conc)
        cur, after, lg = (np.asarray(x) for x in table(st, sc))
        f = np.asarray(feats(st, sc))
        ok = int(cur) == cur_e and all(int(after[k]) == v for k, v in after_e.items())
        ok &= np.array_equal(f, np.asarray(adv_e + ten_e, np.float32))
        ok &= set(np.flatnonzero(lg)) == {KIND_OF.get(int(a), K_OPEN_KAN) for a in legal}
        n_bad += int(not ok)
        print(f'  {"ok" if ok else "FAIL"}   {name}: cur={int(cur)} after={after.tolist()} feats={f.astype(int).tolist()}')
    check(n_bad == 0, f'{len(cases) + len(meld_cases)} hand cases match hand-derived cur / after / features '
                      f'({n_bad} failures)')
    hf = jnp.asarray(hand34(fable))
    check((int(Shanten.number(hf)), int(Shanten.normal(hf)) - 1, int(Shanten.thirteen_orphan(hf)) - 1) == (3, 5, 3),
          'Fable hand: Shanten.number == 3 (thirteen orphans) but normal form == 5')
    # meld-free 13-tile hand where thirteen orphans (2) beats the normal form (5): cur_sh must stay Shanten.number
    free = '9m19p1s1134567z11p'
    hfree = jnp.asarray(hand34(free))
    cur_free = int(np.asarray(table(make_state(base, free, '1z', [int(A.PON)]), sc)[0]))
    check(cur_free == int(Shanten.number(hfree)) == 2 and int(Shanten.normal(hfree)) - 1 == 5,
          f'meld-free hand keeps cur_sh == Shanten.number == 2 (normal form 5; got {cur_free})')

    # the kuikae case WOULD reach tenpai by discarding the suji tile 6m: show the mask is what blocks it
    h = hand34('456m123p789p23s11z') - hand34('45m') - hand34('6m')
    check(int(Shanten.number(jnp.asarray(h))) == 0, 'kuikae case: discarding the forbidden 6m would be tenpai')

    lg0 = jnp.asarray(np.random.default_rng(0).normal(size=87).astype(np.float32))
    # tenpai pon (cur 0 -> 0) + advancing chi (1 -> 0) in one batch
    st_keep = make_state(base, '123m456p789s22s77z', '7z', [int(A.PON)])
    st_adv = make_state(base, '45m123p789p23s114z', '3m', [int(A.CHI_L), int(A.CHI_L_RED)])
    st_worse = make_state(base, '123m234m567p789s1z', '2m', [int(A.PON)])
    st_kan = make_state(base, '123m456p222p789s1z', '2p', [int(A.PON), int(A.OPEN_KAN)])
    st_nopass = make_state(base, '123m234m567p789s1z', '2m', [int(A.PON)], with_pass=False)
    st_fable = make_state(base, fable, '1z', [int(A.PON)], n_melds=1, concealed=False)
    off = apply_call_shanten_guard(lg0, st_worse, sc, 'off')
    check(off is lg0, "mode 'off' returns the logits object unchanged")

    def blocked(mode, st):
        out = np.asarray(guard[mode](lg0, st, sc))
        diff = np.flatnonzero(out != np.asarray(lg0))
        assert np.all(out[diff] == GUARD_NEG)
        return set(diff.tolist())

    exp = {
        ('strict_advance', 'keep'): {int(A.PON)}, ('advance_or_tenpai', 'keep'): set(),
        ('strict_advance', 'adv'): set(), ('advance_or_tenpai', 'adv'): set(),
        ('strict_advance', 'worse'): {int(A.PON)}, ('advance_or_tenpai', 'worse'): {int(A.PON)},
        ('strict_advance', 'kan'): {int(A.PON), int(A.OPEN_KAN)}, ('advance_or_tenpai', 'kan'): set(),
        ('strict_advance', 'nopass'): set(), ('advance_or_tenpai', 'nopass'): set(),
        ('strict_advance', 'fable'): set(), ('advance_or_tenpai', 'fable'): set(),
    }
    sts = {'keep': st_keep, 'adv': st_adv, 'worse': st_worse, 'kan': st_kan, 'nopass': st_nopass, 'fable': st_fable}
    bad = [(m, k) for (m, k), v in exp.items() if blocked(m, sts[k]) != v]
    check(not bad, f'guard blocks exactly the expected legal call actions per mode, never PASS ({bad})')
    stb = jax.tree_util.tree_map(lambda *x: jnp.stack(x), *sts.values())
    lgb = jnp.tile(lg0[None], (len(sts), 1))
    for mode in ('strict_advance', 'advance_or_tenpai'):
        outb = np.asarray(jax.jit(lambda lg, st, c, m=mode: apply_call_shanten_guard(lg, st, c, m))(lgb, stb, sc))
        rows = [np.asarray(guard[mode](lg0, s, sc)) for s in sts.values()]
        check(np.array_equal(outb, np.stack(rows)), f'batched (B, 87) guard == per-sample guard ({mode})')


# ---------------------------------------------------------------- rollouts (call-heavy)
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
            calls = [a for a in legal if a in CALLS or 37 <= a < 71]
            if m[A.PASS] and any(a in CALLS for a in legal):
                states.append(st)  # every call node
            elif i % 3 == 0:
                states.append(st)
            if m[A.TSUMO] or m[A.RON]:
                a = int(A.TSUMO if m[A.TSUMO] else A.RON)
            elif calls and rng.random() < 0.6:
                a = int(rng.choice(calls))
            elif m[A.RIICHI] and rng.random() < 0.5:
                a = int(A.RIICHI)
            else:
                a = int(greedy(st)) if rng.random() < 0.85 else int(rng.choice(legal))
            st = step(st, jnp.int32(a), jax.random.fold_in(key, i + 1))
    return env, states


# ---------------------------------------------------------------- 2. Mahjax-transition reference
def test_transition_reference(env, states, sc):
    print('[2] Mahjax-transition reference (env.step(call) -> kuikae-masked legal discards)', flush=True)
    table = jax.jit(call_shanten_table)
    step = jax.jit(env.step)
    disc = jax.jit(Shanten.discard)
    number = jax.jit(Shanten.number)
    normal_after = jax.jit(lambda h: jax.vmap(Shanten.normal)(
        jnp.maximum(h[None, :] - jnp.eye(34, dtype=h.dtype), 0)) - 1)  # (34,) normal(h - t) - 1
    normal = jax.jit(lambda h: Shanten.normal(h) - 1)
    feats = jax.jit(call_shanten_features)
    n_nodes = n_checked = n_bad = n_kan = n_meld_nodes = n_cur_changed = n_legacy_bad = 0
    per_kind = np.zeros(5, np.int64)
    adv_kind = np.zeros(5, np.int64)
    for j, st in enumerate(states):
        m = np.asarray(st.legal_action_mask)
        acts = [a for a in CALLS if m[a]]
        if not acts or not m[A.PASS]:
            continue
        n_nodes += 1
        c = int(st.current_player)
        cur, after, lg = (np.asarray(x) for x in table(st, sc))
        has_meld = (not bool(st.players.is_hand_concealed[c])) or int(st.players.meld_counts[c]) > 0
        assert has_meld == (int(np.asarray(st.players.hand[c]).sum()) < 13), 'meld gate != concealed tile count'
        n_meld_nodes += int(has_meld)
        cur_ref = int(normal(st.players.hand[c])) if has_meld else int(number(st.players.hand[c]))
        n_cur_changed += int(cur_ref != int(number(st.players.hand[c])))
        if int(cur) != cur_ref:
            n_bad += 1
        legacy_after = np.full(4, np.iinfo(np.int32).max, np.int64)
        for a in acts:
            if a == int(A.OPEN_KAN):
                t = int(fm._fold_red(st.round_state.target))
                h = np.asarray(st.players.hand[c]).astype(np.int32)
                h[t] -= 3
                ref = int(normal(jnp.asarray(h)))
                n_kan += 1
                k = K_OPEN_KAN
            else:
                st2 = step(st, jnp.int32(a), jax.random.PRNGKey(j))
                assert int(st2.current_player) == c, 'call did not hand the turn to the caller'
                m2 = np.asarray(st2.legal_action_mask)
                by_type = m2[:34].copy()
                by_type[[4, 13, 22]] |= m2[34:37]
                assert not m2[A.TSUMOGIRI] and by_type.any()
                h2 = st2.players.hand[c]
                ref = int(np.asarray(normal_after(h2))[by_type].min())
                k = KIND_OF[a]
                legacy_after[k] = min(legacy_after[k], int(np.asarray(disc(h2))[by_type].min()))
            per_kind[k] += 1
            adv_kind[k] += int(ref < int(cur))
            n_checked += 1
            if int(after[k]) != ref or not lg[k]:
                n_bad += 1
                if n_bad <= 5:
                    print(f'   mismatch state {j} action {a}: after={after.tolist()} ref={ref}')
        if not has_meld:  # legacy all-forms post-call shanten gives the same 8 feature bits on meld-free hands
            lg4 = lg[:4]
            leg = np.concatenate([lg4 & (legacy_after < int(cur)), lg4 & (legacy_after <= 0)]).astype(np.float32)
            n_legacy_bad += int(not np.array_equal(leg, np.asarray(feats(st, sc))))
    print('  ..   legal calls per kind ' + ', '.join(f'{n}={int(per_kind[i])} (advance {int(adv_kind[i])})'
                                               for i, n in enumerate(CALL_KIND_NAMES)))
    check(n_nodes > 0 and n_checked > 0 and per_kind[K_PON] > 0 and per_kind[[K_CHI_L, K_CHI_M, K_CHI_R]].sum() > 0,
          f'exercised {n_nodes} call nodes / {n_checked} legal calls (incl. {n_kan} open kans)')
    check(n_meld_nodes > 0 and n_meld_nodes < n_nodes,
          f'both meld-free and melded call nodes exercised ({n_meld_nodes}/{n_nodes} melded; Shanten.number differs '
          f'from the normal form on {n_cur_changed})')
    check(n_bad == 0, f'cur_sh (Shanten.number meld-free / normal melded) and after_sh == Mahjax post-call min legal '
                      f'discard normal shanten ({n_bad} mismatches)')
    check(n_legacy_bad == 0, f'meld-free nodes: feature bits == legacy all-forms post-call computation '
                             f'({n_legacy_bad} mismatches)')


# ---------------------------------------------------------------- 3. obs v6 + 18x invariance
def test_obs_v6(states, sc):
    print('[3] fast_observe_v6 + exact 18x invariance', flush=True)
    assert (fm.FAST_TILE_CHANNELS_V6, fm.FAST_GLOB_DIM_V6) == (42, 68)
    assert (fm.GC_PON_ADV, fm.GC_CHIL_ADV, fm.GC_CHIM_ADV, fm.GC_CHIR_ADV, fm.GC_PON_TENPAI, fm.GC_CHIL_TENPAI,
            fm.GC_CHIM_TENPAI, fm.GC_CHIR_TENPAI) == tuple(range(60, 68))
    obs6 = jax.jit(fm.fast_observe_v6)
    obs5 = jax.jit(fm.fast_observe_v5)
    feats = jax.jit(call_shanten_features)
    table = jax.jit(call_shanten_table)
    n_pre = n_leak = 0
    worst_feat = worst_table = worst_glob = 0.0
    allf = []
    for j, st in enumerate(states):
        tf, gf = (np.asarray(x) for x in obs6(st, sc))
        tf5, gf5 = (np.asarray(x) for x in obs5(st, sc))
        f = np.asarray(feats(st, sc))
        n_pre += int(not (gf.shape == (68,) and gf.dtype == np.float32 and np.array_equal(tf, tf5)
                          and np.array_equal(gf[:60], gf5) and np.array_equal(gf[NEW], f)))
        allf.append(f)
        tl, gl = (np.asarray(x) for x in obs6(scramble_hidden(st, jax.random.PRNGKey(j)), sc))
        n_leak += int(not (np.array_equal(tl, tf) and np.array_equal(gl, gf)))
        cur, after, lg = (np.asarray(x) for x in table(st, sc))
        for i in range(fm.NUM_SYM18):
            sg = relabel_state(st, i)
            fg = np.asarray(feats(sg, sc))
            cg, ag, lgg = (np.asarray(x) for x in table(sg, sc))
            _, gg = (np.asarray(x) for x in obs6(sg, sc))
            worst_feat = max(worst_feat, float(np.abs(fg - f).max()))
            d_after = np.where(lg, np.abs(ag.astype(np.int64) - after), 0)  # illegal kinds are meaningless
            worst_table = max(worst_table, float(abs(int(cg) - int(cur))), float(d_after.max()),
                              float(np.abs(lgg.astype(int) - lg.astype(int)).max()))
            worst_glob = max(worst_glob, float(np.abs(gg - gf).max()))
    allf = np.stack(allf)
    print(f'  ..   {len(states)} states; dims non-zero counts {(allf > 0).sum(0).astype(int).tolist()}')
    check(n_pre == 0, f'tile_feat / glob_feat[:60] bit-identical to v5 and glob[60:] == call_shanten_features '
                      f'({n_pre} mismatches)')
    check((allf[:, :4] > 0).any() and (allf[:, 4:] > 0).any(), 'advance and to_tenpai dims both exercised')
    check(n_leak == 0, f'zero hidden-info leakage (opp hands / can_win / fan / deck / ura scrambled; {n_leak} mismatches)')
    check(worst_feat == 0.0, f'18x: call_shanten_features max|diff| == {worst_feat} ({len(states)} states x 18)')
    check(worst_table == 0.0, f'18x: (cur, legal[5], after[5] on legal kinds) table max|diff| == {worst_table}')
    check(worst_glob == 0.0, f'18x: full v6 glob (68) max|diff| == {worst_glob}')


# ---------------------------------------------------------------- 4. zero-loss v5 -> v6 upgrade
def test_upgrade(states, sc, v5_dir):
    print('[4] upgrade_actor_glob_dim v5 (60) -> v6 (68)', flush=True)
    from phase2_ab_trainer import init_critic, init_grp
    from phase2d_arm_bplusplus_v2 import (OBS_DIMS, OBS_VERSIONS, bundle_glob_dim, infer_arch_v2,
                                          init_aux_hand_v2, match_resume_tree, obs_bundle, upgrade_actor_glob_dim)
    from phase3_v4_modules import actor_trunk_v4, init_actor_v4, init_tile_critic, is_v4_actor_params

    check(OBS_DIMS['v6'] == (42, 68) and OBS_VERSIONS['v6'][0] is fm.fast_observe_v6
          and bundle_glob_dim(60) == 60 and bundle_glob_dim(44, 68) == 68, "trainer OBS_VERSIONS['v6'] / bundle width")
    ckpt = Path(v5_dir) / 'actor_params_Bplusplus_v2.pkl' if v5_dir else None
    if ckpt is not None and ckpt.exists():
        with open(ckpt, 'rb') as fh:
            raw = pickle.load(fh)
        src = f'checkpoint {Path(v5_dir).name}'
    else:
        print(f'  ..   no v5 checkpoint at {v5_dir!r}: using a random-init v4-arch v5 actor')
        raw = jax.tree_util.tree_map(np.asarray, init_actor_v4(jax.random.PRNGKey(5), 42, 60, 64, 3, 96, 2, 8))
        for k in ('glob_in', 'glob_mlp'):  # non-trivial weights on every glob row
            raw[k]['w'] = raw[k]['w'] + 0.05
        src = 'random v4-arch v5 actor'
    arch = infer_arch_v2(raw)
    check(arch['glob_dim'] == 60 and is_v4_actor_params(raw), f'{src}: v5 v4-arch actor ({arch})')
    up = upgrade_actor_glob_dim(raw, 68)
    ref = init_actor_v4(jax.random.PRNGKey(0), 42, 68, arch['d_model'], arch['n_blocks'], arch['hidden'],
                        arch['attn_heads'], arch['attn_dk'])
    p6 = match_resume_tree(up, ref, 'actor')  # exactly what --resume-dir --obs-version v6 does
    p5 = jax.tree_util.tree_map(jnp.asarray, raw)
    check(infer_arch_v2(p6)['obs_version'] == 'v6' and all(
        float(np.abs(np.asarray(p6[k]['w'])[60:]).max()) == 0.0
        and np.array_equal(np.asarray(p6[k]['w'])[:60], np.asarray(raw[k]['w'])) for k in ('glob_in', 'glob_mlp')),
        'glob_in / glob_mlp: first 60 rows identical, last 8 rows exactly 0.0, arch infers obs v6')
    n_changed = sum(int(not np.array_equal(a, b)) for a, b in zip(
        jax.tree_util.tree_leaves({k: v for k, v in raw.items() if k not in ('glob_in', 'glob_mlp')}),
        jax.tree_util.tree_leaves({k: v for k, v in p6.items() if k not in ('glob_in', 'glob_mlp')})))
    check(n_changed == 0, 'every other actor leaf unchanged')

    batch = jax.tree_util.tree_map(lambda *x: jnp.stack(x), *states[:64])
    o5 = jax.vmap(lambda s: obs_bundle(s, sc), in_axes=0)(batch)
    o6 = jax.vmap(lambda s: obs_bundle(s, sc, glob_dim=68), in_axes=0)(batch)
    check(o5[1].shape[-1] == 60 and o6[1].shape[-1] == 68 and np.array_equal(np.asarray(o6[1][:, :60]), np.asarray(o5[1]))
          and float(np.abs(np.asarray(o6[1][:, 60:])).sum()) > 0, 'bundle v6 = bundle v5 + non-trivial 8 dims')
    f5 = jax.jit(lambda p, o: actor_trunk_v4(p, o[0], o[1], o[2], o[3], o[4]))(p5, o5)
    f6 = jax.jit(lambda p, o: actor_trunk_v4(p, o[0], o[1], o[2], o[3], o[4]))(p6, o6)
    names = ('logits', 'V_pub', 'h', 'x', 'z_ten', 'z_deal')
    diffs = {n: float(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).max()) for n, a, b in zip(names, f5, f6)}
    check(all(v == 0.0 for v in diffs.values()), f'step-0 outputs bit-identical on {o5[1].shape[0]} real states: {diffs}')

    if ckpt is not None and ckpt.exists():  # critic / GRP refs built exactly like main() (shapes independent of glob)
        k = jax.random.PRNGKey(1)
        cref = init_tile_critic(k, arch['hidden'], arch['d_model'])
        cref['aux_hand'] = init_aux_hand_v2(jax.random.fold_in(k, 2), arch['d_model'])
        with open(Path(v5_dir) / 'critic_params_Bplusplus_v2.pkl', 'rb') as fh:
            match_resume_tree(pickle.load(fh), cref, 'critic')
        with open(Path(v5_dir) / 'grp_params_Bplusplus_v2.pkl', 'rb') as fh:
            match_resume_tree(pickle.load(fh), init_grp(k), 'grp')
        check(True, 'v5 critic (tile critic + aux_hand) and GRP load into the v6 run references unchanged')
    import inspect
    check(all('n_gd' not in inspect.signature(fn).parameters for fn in (init_tile_critic, init_critic, init_grp)),
          'critic / tile-critic / GRP initialisers take no glob_dim')
    for bad, why in ((lambda: upgrade_actor_glob_dim(up, 60), 'shrink'),
                     (lambda: upgrade_actor_glob_dim({**raw, 'moe_router': {}}, 68), 'Soft-MoE')):
        try:
            bad()
            check(False, f'{why} upgrade refused')
        except ValueError:
            check(True, f'{why} upgrade refused')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v5-ckpt', default=str(_HERE / 'step5_pool_45m'), help='dir with a v5 actor/critic/grp')
    ap.add_argument('--games', type=int, default=4)
    ap.add_argument('--max-steps', type=int, default=500)
    ap.add_argument('--seed', type=int, default=2612)
    ap.add_argument('--max-sym-states', type=int, default=160)
    a = ap.parse_args()
    sc = fm.load_shanten_cache_flat()
    env, states = collect_states(a.games, a.max_steps, a.seed)
    n_call = sum(int(np.asarray(s.legal_action_mask)[list(CALLS)].any()) for s in states)
    print(f'  ..   {len(states)} real rollout states ({n_call} call nodes)')
    test_cases(states[0], sc)
    test_transition_reference(env, states, sc)
    call_first = sorted(states, key=lambda s: -int(np.asarray(s.legal_action_mask)[list(CALLS)].any()))
    test_obs_v6(call_first[:a.max_sym_states], sc)
    test_upgrade(call_first, sc, a.v5_ckpt)
    print('ALL CHECKS PASSED', flush=True)


if __name__ == '__main__':
    main()
