"""Call-node shanten features and an optional inference-time call guard (pure JAX, public info only).

At a call node (PON / CHI / OPEN_KAN offered on the pending discard ``target``) the v1..v5 observations
carry no "how does this call change my shanten" signal, so the policy cannot tell a forward call from a
shape-breaking one. This module computes, for the calling player ``c = state.current_player``:

  cur_sh            = Shanten.number(hand)   if the hand has no meld yet (13 concealed tiles)
                    = normal(hand)           once it has any meld (open call OR closed kan; 3k+1 tiles, k < 4)
  after_sh[PON]     = min_t normal(hand - 2*T - t)    over t held after the call, t != T
  after_sh[CHI_L]   = min_t normal(hand - (T+1) - (T+2) - t), t != T and t != T+3 (unless T is a 7)
  after_sh[CHI_M]   = min_t normal(hand - (T-1) - (T+1) - t), t != T
  after_sh[CHI_R]   = min_t normal(hand - (T-2) - (T-1) - t), t != T and t != T-3 (unless T is a 3)
  after_sh[OPEN_KAN]= normal(hand - 3*T)   (3(k-1)+1 tiles, BEFORE the rinshan draw)

with ``T = fold_red(state.round_state.target)``. The kuikae masks replicate Mahjax 0.3.3 exactly:
``common/logic.py::_pon`` forbids discarding the called tile TYPE after a pon (so a pon of a five also forbids
the red five), and ``_discard_tile_mask_after_chi`` / ``Meld.prohibitive_tile_type_after_chi`` forbid the
called type plus ``T+3`` for CHI_L (unless ``T % 9 == 6``) and ``T-3`` for CHI_R (unless ``T % 9 == 2``);
CHI_M has no suji partner. Red and non-red variants of one call consume the same tile types, so they share
one entry (legal if either variant is legal).

``normal`` = ``Shanten.normal - 1`` (4 sets + 1 pair only, ``fast_mahjax.normal_shanten_and_discard_shanten``).
Mahjax's ``Shanten.number`` ignores melds and takes the min over normal / seven-pairs / thirteen-orphans, but
seven pairs and thirteen orphans cannot be completed once the hand holds ANY meld (chi / pon / open kan, and
also a closed kan, which keeps ``is_hand_concealed``). For such hands ``Shanten.number`` is wrong: the
1-meld 10-tile hand ``9m 1p 1s EE W N P F C`` has normal shanten 5 but thirteen-orphans cost 3, so the
advancing EE pon (normal 5 -> 4) looked like a worsening (3 -> 4) under the old meld-blind ``cur_sh``. The
meld test is ``~players.is_hand_concealed[c] | (players.meld_counts[c] > 0)``: both are public fields that the
mjai tracker (``eval_vs_mortal_libriichi.PublicTracker``) reconstructs bit-exactly (parity self-test
``_PARITY_FIELDS``), and at a call node it is equivalent to "fewer than 13 concealed tiles".

Post-call hands are always open, so ``after_sh`` is normal-only. For a meld-free hand (``cur_sh`` =
``Shanten.number``) this does not change any decision bit: the post-call hand is a sub-multiset of the
current one, so its seven-pairs / thirteen-orphans costs are >= the current ones (>= cur_sh), and on <= 10
tiles they are >= 3 shanten; hence ``after_sh < cur_sh`` / ``after_sh <= 0`` are identical whether or not the
two closed-only forms enter the post-call min (check_call_shanten.py checks this on every rollout call node).

Inputs read: own concealed hand ``players.hand[c]``, own ``players.is_hand_concealed[c]`` /
``players.meld_counts[c]`` (public), ``round_state.target`` (the public discard) and ``legal_action_mask`` --
no hidden information. Exact 18x invariance (3! suit perms x 3 dragon rotations):
the group keeps the in-suit 1..9 order, so PON / CHI_L / CHI_M / CHI_R map onto themselves and shanten is
invariant; the (8,) feature vector is bit-identical under all 18 relabelings (check_call_shanten.py).
"""
from __future__ import annotations

from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np
from mahjax.common.action import Action

from fast_mahjax import (NUM_TILE_TYPES, _INT_BIG, _fold_red, normal_shanten_and_discard_shanten,
                         shanten_and_discard_shanten)

NUM_ACTIONS = int(Action.NUM_ACTION)  # 87
# Call kinds. The first 4 form the (8,) feature vector; OPEN_KAN is used only by the guard.
K_PON, K_CHI_L, K_CHI_M, K_CHI_R, K_OPEN_KAN = range(5)
CALL_KIND_NAMES = ('pon', 'chi_l', 'chi_m', 'chi_r', 'open_kan')
N_CALL_KINDS = 5
N_FEATURE_KINDS = 4
CALL_SHANTEN_DIM = 2 * N_FEATURE_KINDS  # [advances(PON, CHI_L, CHI_M, CHI_R) | to_tenpai(PON, CHI_L, CHI_M, CHI_R)]
# (action, kind) for every call action (Mahjax 0.3.3 numbering: each CHI_x is immediately followed by CHI_x_RED)
_CALL_ACTIONS = np.array([Action.PON, Action.PON_RED, Action.CHI_L, Action.CHI_L_RED, Action.CHI_M, Action.CHI_M_RED,
                          Action.CHI_R, Action.CHI_R_RED, Action.OPEN_KAN], np.int32)
_CALL_ACTION_KIND = np.array([K_PON, K_PON, K_CHI_L, K_CHI_L, K_CHI_M, K_CHI_M, K_CHI_R, K_CHI_R, K_OPEN_KAN], np.int32)
assert tuple(int(a) for a in _CALL_ACTIONS) == (75, 76, 78, 79, 80, 81, 82, 83, 77), _CALL_ACTIONS
assert int(Action.PASS) == 84 and int(Action.PASS) not in _CALL_ACTIONS.tolist()

GUARD_MODES = ('off', 'advance_or_tenpai', 'strict_advance', 'advance_normal_or_yakuhai')
GUARD_NEG = -1e9


def _oh(idx: jnp.ndarray) -> jnp.ndarray:
    """int32 one-hot over 34 types; out-of-range (incl. negative) -> all-zero."""
    return jax.nn.one_hot(idx, NUM_TILE_TYPES, dtype=jnp.int32)


def call_shanten_table(state, shanten_cache) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Unbatched. -> ``(cur_sh () int32, after_sh (5,) int32, legal (5,) bool)`` for kinds
    ``[PON, CHI_L, CHI_M, CHI_R, OPEN_KAN]``.

    ``cur_sh`` is ``Shanten.number`` for a meld-free hand and normal-only once the hand has a meld;
    ``after_sh`` is the best normal-form shanten reachable by making the call and then a kuikae-legal discard
    (OPEN_KAN: the pre-rinshan shanten, see module doc). A call that leaves no legal discard gets ``INT32_MAX``.
    Entries of illegal kinds are meaningless; ``legal`` comes from ``state.legal_action_mask``.
    """
    c_p = state.current_player.astype(jnp.int32)
    hand = state.players.hand[c_p].astype(jnp.int32)  # (34,) concealed, red folded in
    t = jnp.clip(_fold_red(state.round_state.target.astype(jnp.int32)), -1, NUM_TILE_TYPES - 1)
    num = t % 9
    kuikae_l = jnp.where(num != 6, t + 3, -1)  # Meld.prohibitive_tile_type_after_chi, CHI_L
    kuikae_r = jnp.where(num != 2, t - 3, -1)  # ... CHI_R
    oh_t = _oh(t)
    consume = jnp.stack([2 * oh_t, _oh(t + 1) + _oh(t + 2), _oh(t - 1) + _oh(t + 1), _oh(t - 2) + _oh(t - 1),
                         3 * oh_t])  # (5, 34) tiles leaving the concealed hand
    forbid = jnp.stack([oh_t, oh_t + _oh(kuikae_l), oh_t, oh_t + _oh(kuikae_r)]) > 0  # (4, 34)
    hands = jnp.maximum(hand[None, :] - consume, 0)  # clamp: only illegal kinds can go negative
    cur_any, _ = shanten_and_discard_shanten(hand, shanten_cache)  # Shanten.number (all three forms)
    cur_n, after = jax.vmap(normal_shanten_and_discard_shanten, in_axes=(0, None))(
        jnp.concatenate([hand[None], hands]), shanten_cache)  # (6,), (6, 34) normal form only
    has_meld = ~state.players.is_hand_concealed[c_p] | (state.players.meld_counts[c_p] > 0)
    cur_sh = jnp.where(has_meld, cur_n[0], cur_any)
    ok = (hands[:N_FEATURE_KINDS] > 0) & ~forbid
    after_call = jnp.min(jnp.where(ok, after[1:1 + N_FEATURE_KINDS], _INT_BIG), axis=1)  # (4,)
    after_sh = jnp.concatenate([after_call, cur_n[1 + K_OPEN_KAN][None]]).astype(jnp.int32)
    mask = state.legal_action_mask
    legal = jnp.stack([mask[Action.PON] | mask[Action.PON_RED], mask[Action.CHI_L] | mask[Action.CHI_L_RED],
                       mask[Action.CHI_M] | mask[Action.CHI_M_RED], mask[Action.CHI_R] | mask[Action.CHI_R_RED],
                       mask[Action.OPEN_KAN]])
    return cur_sh.astype(jnp.int32), after_sh, legal


def call_shanten_features_from_table(cur: jnp.ndarray, after: jnp.ndarray, legal: jnp.ndarray) -> jnp.ndarray:
    """Compute the 8 v6 call-shanten glob features from a precomputed :func:`call_shanten_table` output."""
    legal_f, after_f = legal[:N_FEATURE_KINDS], after[:N_FEATURE_KINDS]
    return jnp.concatenate([legal_f & (after_f < cur), legal_f & (after_f <= 0)]).astype(jnp.float32)


def call_shanten_features(state, shanten_cache) -> jnp.ndarray:
    """Unbatched (8,) float32: ``[adv_pon, adv_chi_l, adv_chi_m, adv_chi_r, ten_pon, ten_chi_l, ten_chi_m, ten_chi_r]``
    with ``adv_k = legal_k & (after_sh_k < cur_sh)`` and ``ten_k = legal_k & (after_sh_k <= 0)``."""
    cur, after, legal = call_shanten_table(state, shanten_cache)
    return call_shanten_features_from_table(cur, after, legal)


def guard_blocked_from_table(cur, after, legal, mask, mode: str,
                             cur_normal=None, is_yakuhai_target=None) -> jnp.ndarray:
    """``call_guard_blocked`` from a precomputed ``call_shanten_table`` (any leading batch dims).

    ``cur`` (...,), ``after`` / ``legal`` (..., 5), ``mask`` (..., 87) -> (..., 87) bool. Lets a caller that needs
    several guard modes (e.g. trainer telemetry + the active guard) compute the shanten table only once.
    """
    assert mode in GUARD_MODES[1:], mode
    if mode == 'advance_normal_or_yakuhai':
        assert cur_normal is not None and is_yakuhai_target is not None
        cn = jnp.asarray(cur_normal)[..., None]
        keep = (after < cn) | ((cn <= 0) & (after <= 0))
        is_pon_kind = jnp.arange(N_CALL_KINDS) == K_PON
        yaku_pon = is_pon_kind & jnp.asarray(is_yakuhai_target, bool)[..., None] & (after <= cn)
        keep = keep | yaku_pon
    else:
        cur = jnp.asarray(cur)[..., None]
        keep = after < cur
        if mode == 'advance_or_tenpai':
            keep = keep | ((cur <= 0) & (after <= 0))
    bad_kind = legal & ~keep & mask[..., Action.PASS, None]
    acts = jnp.asarray(_CALL_ACTIONS)
    return jnp.zeros(mask.shape, bool).at[..., acts].set(bad_kind[..., jnp.asarray(_CALL_ACTION_KIND)] & mask[..., acts])


def call_guard_blocked(state, shanten_cache, mode: str) -> jnp.ndarray:
    """Unbatched (87,) bool: legal call actions the guard removes. Only at nodes where PASS is legal.

    ``strict_advance``           : keep a call only if ``after_sh < cur_sh``.
    ``advance_or_tenpai``        : additionally keep calls that stay tenpai from tenpai (``cur_sh <= 0 and after_sh <= 0``).
    ``advance_normal_or_yakuhai``: compare ``after_sh`` against normal-form ``cur_normal`` (unblocks chiitoi-tie
                                   calls) and additionally keep yakuhai PON with ``after_sh <= cur_normal``.
    OPEN_KAN uses the pre-rinshan shanten, so it is kept only if removing the triplet itself lowers shanten
    (``strict_advance``; practically never) or keeps tenpai (``advance_or_tenpai``).
    PASS is never blocked, so ``legal_action_mask & ~blocked`` never loses every legal action.
    """
    assert mode in GUARD_MODES[1:], mode
    cur, after, legal = call_shanten_table(state, shanten_cache)
    if mode == 'advance_normal_or_yakuhai':
        c_p = state.current_player.astype(jnp.int32)
        hand = state.players.hand[c_p].astype(jnp.int32)
        cur_n, _ = normal_shanten_and_discard_shanten(hand, shanten_cache)
        rs = state.round_state
        t = jnp.clip(_fold_red(rs.target.astype(jnp.int32)), -1, NUM_TILE_TYPES - 1)
        seat_wind = 27 + rs.seat_wind[c_p].astype(jnp.int32)
        prevalent = 27 + (rs.round.astype(jnp.int32) // 4) % 4
        is_yaku = (t >= 31) | (t == seat_wind) | (t == prevalent)
        return guard_blocked_from_table(
            cur, after, legal, state.legal_action_mask, mode,
            cur_normal=cur_n.astype(jnp.int32), is_yakuhai_target=is_yaku)
    return guard_blocked_from_table(cur, after, legal, state.legal_action_mask, mode)


def apply_call_shanten_guard(logits, state, shanten_cache, mode: str = 'off'):
    """Set the logits of guarded call actions to ``GUARD_NEG`` (-1e9). ``mode`` is a static Python string.

    ``logits`` (87,) with an unbatched ``state`` or (B, 87) with a batched ``state``. ``'off'`` returns
    ``logits`` unchanged (same object, no ops traced). PASS is never touched, so a node never loses all
    legal actions.
    """
    if mode == 'off':
        return logits
    if mode not in GUARD_MODES:
        raise ValueError(f'unknown call-shanten guard mode {mode!r}; expected one of {GUARD_MODES}')
    fn = lambda st: call_guard_blocked(st, shanten_cache, mode)  # noqa: E731
    blocked = fn(state) if jnp.ndim(logits) == 1 else jax.vmap(fn)(state)
    return jnp.where(blocked, jnp.asarray(GUARD_NEG, jnp.asarray(logits).dtype), logits)
