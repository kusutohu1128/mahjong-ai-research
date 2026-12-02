"""Fast, jit/vmap-safe feature extraction and stepping helpers for Mahjax 0.3.3 (``red_4p``).

Everything here reads ``State`` fields directly. Nothing calls ``_observe_dict``, and
nothing computes the 34x34 ``discard_can_win``, the ``discard_shanten`` table or any
shanten at all, so the cost per state is a handful of gathers and one-hot matmuls.
(v2 additions in section 6 -- ``fast_observe_v2`` / ``fast_discard_shanten`` -- DO compute an
exact suit-decomposed own-hand shanten from a cache passed in as an argument, plus the exact
18x suit/dragon symmetry helpers. The v1 functions above are unchanged.)

Tile ordering (mahjax/common/tile.py, mahjong_4p/constants.py::DORA_ARRAY):
    0..8 = 1m..9m, 9..17 = 1p..9p, 18..26 = 1s..9s, 27..30 = E S W N, 31..33 = haku hatsu chun
    34/35/36 = red 5m/5p/5s (red-aware "tile" ids; folded to 4/13/22 for tile TYPES)

Symmetry: the 72 tile relabelings (3! suit perms x 2 number-reversal n->8-n x 3! dragon
perms) do NOT commute with "indicator -> dora" (indicator 1m points at 2m, but reversed it
would be 9m -> 1m, not 8m). So the observation never exposes the indicator->dora relation
as a tile-plane: it emits the DORA tile plane (``dora_indicator_to_dora``) and counts
indicators only inside ``tiles_seen`` (a physically visible tile, which is relabel-safe).
Every per-tile channel is therefore a function of tile identity only, and permuting the
34 rows by any of the 72 relabelings yields exactly the features of the relabeled state.

Usage (env is a Python object, not a pytree -- close over it):
    import functools, jax
    step_fn = jax.jit(jax.vmap(functools.partial(step_skip_forced, env)))
    obs_fn = jax.jit(jax.vmap(fast_observe))
"""

from __future__ import annotations

import itertools
from typing import Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from mahjax.common.action import Action
from mahjax.common.meld import EMPTY_MELD, Meld

NUM_TILE_TYPES = 34
NUM_PLAYERS = 4
RIICHI_BET_SCORE = 10  # score is in units of 100 points
MAX_ROUND_ONEHOT = 12  # round in [0, 11] (round_limit 7 + 4 sudden-death kyoku)
MAX_DORA_INDICATORS = 5

# --------------------------------------------------------------------------------------
# Layout constants
# --------------------------------------------------------------------------------------
# tile_feat channels, shape (34, FAST_TILE_CHANNELS), float32
TC_HAND = 0  # own concealed count / 4
TC_RED = 1  # own hand holds the red five of this type (only rows 4/13/22)
TC_LAST_DRAW = 2  # one-hot of own masked last_draw (observation.py masking)
TC_DORA = 3  # number of revealed dora (NOT indicators) of this type, raw count
TC_SEEN = 4  # tiles_seen / 4 (own hand + rivers w/o called-away + melds + indicators)
TC_TEDASHI = 5  # 5..8   : per relative seat (0=me,1=right,2=across,3=left) tedashi discards / 4
TC_TSUMOGIRI = 9  # 9..12  : per relative seat tsumogiri discards / 4
TC_MELD = 13  # 13..16 : per relative seat tiles in open/closed melds / 4
TC_TARGET = 17  # one-hot of the pending call/ron tile
FAST_TILE_CHANNELS = 18

# glob_feat layout, shape (FAST_GLOB_DIM,), float32
GC_SCORES = 0  # 0..3   : (score - 250) / 100, rotated (me, right, across, left)
GC_ROUND = 4  # 4..15  : one-hot kyoku counter (12)
GC_SEAT_WIND = 16  # 16..19 : one-hot own seat wind
GC_HONBA = 20  # honba / 10
GC_KYOTAKU = 21  # kyotaku / 4
GC_RIICHI = 22  # 22..25 : rotated
GC_IPPATSU = 26  # 26..29 : rotated
GC_CONCEALED = 30  # 30..33 : rotated is_hand_concealed
GC_WALL = 34  # wall_remaining / 70
GC_FURITEN = 35
GC_LAST_PLAYER = 36  # 36..39 : one-hot relative last_player (all-zero if none)
GC_HAS_TARGET = 40
GC_HAS_DRAW = 41  # observer currently holds a (masked) draw
GC_DISCARD_NODE = 42
FAST_GLOB_DIM = 43

# privileged vector layout, shape (PRIV_DIM,), float32 (rows: right, across, left)
PC_OPP_HAND = 0  # (3, 34) concealed counts / 4
PC_OPP_CAN_WIN = 102  # (3, 34) wait table 0/1
PC_OPP_FAN = 204  # (3, 2)  fan / 13  [CURRENT_TILE, NEXT_DRAW]
PC_DECK = 210  # (34,)   live-wall remaining counts / 4
PRIV_DIM = 244


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------
def _fold_red(tile: jnp.ndarray) -> jnp.ndarray:
    """Red-aware tile [0-36] -> tile type [0-33]; negatives pass through unchanged."""
    t = jnp.asarray(tile, dtype=jnp.int32)
    return jnp.where(t >= NUM_TILE_TYPES, (t - NUM_TILE_TYPES) * 9 + 4, t)


def _onehot34(idx: jnp.ndarray) -> jnp.ndarray:
    """jax.nn.one_hot maps -1 / out-of-range to an all-zero row, which is the mask we want."""
    return jax.nn.one_hot(idx, NUM_TILE_TYPES, dtype=jnp.float32)


def _meld_tile_counts(melds: jnp.ndarray) -> jnp.ndarray:
    """(..., ) uint16 melds -> (..., 34) float32 counts of tiles physically in each meld."""
    valid = melds != EMPTY_MELD
    action = Meld.action(melds).astype(jnp.int32)
    target = Meld.target(melds).astype(jnp.int32)  # tile TYPE, -1 if empty
    is_chi = Meld.is_chi(melds) & valid
    is_kan = Meld.is_kan(melds) & valid
    n_same = jnp.where(is_kan, 4.0, 3.0) * (valid & ~is_chi)
    same = _onehot34(target) * n_same[..., None]
    low = target - Meld._chi_index(action)
    run = (_onehot34(low) + _onehot34(low + 1) + _onehot34(low + 2)) * is_chi[..., None]
    return same + run


# --------------------------------------------------------------------------------------
# 1. dora
# --------------------------------------------------------------------------------------
def dora_indicator_to_dora(ind: jnp.ndarray) -> jnp.ndarray:
    """Indicator tile type -> dora tile type, elementwise. -1 (unrevealed) stays -1.

    Suits cycle 1..9 -> 1 inside their suit, winds E->S->W->N->E, dragons
    haku->hatsu->chun->haku. Identical to ``mahjong_4p.constants.DORA_ARRAY``.
    Red-aware ids 34..36 are accepted and folded to their type first.
    """
    t = _fold_red(ind)
    suit = (t // 9) * 9 + (t % 9 + 1) % 9
    wind = 27 + (t - 27 + 1) % 4
    dragon = 31 + (t - 31 + 1) % 3
    dora = jnp.where(t < 27, suit, jnp.where(t < 31, wind, dragon))
    return jnp.where((t >= 0) & (t < NUM_TILE_TYPES), dora, -1).astype(jnp.int32)


# --------------------------------------------------------------------------------------
# 2. public observation
# --------------------------------------------------------------------------------------
def fast_observe(state) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Public, leak-free features for ``state.current_player``.

    Returns ``(tile_feat (34, FAST_TILE_CHANNELS), glob_feat (FAST_GLOB_DIM,))`` float32.
    Reads only: own hand / hand_with_red, masked last_draw, own furiten, dora_indicators,
    all melds, rivers (only for tiles_seen), action_history, rotated public seat
    vectors, round/honba/kyotaku, wall indices, target, last_player, legal mask.
    No other player's hand, can_win, fan, the deck, ura-dora or pending_* is touched.
    """
    rs = state.round_state
    pl = state.players
    c_p = state.current_player.astype(jnp.int32)
    order = (jnp.arange(NUM_PLAYERS) + c_p) % NUM_PLAYERS  # me, right, across, left
    not_term = ~state.terminated

    # ---- own hand -----------------------------------------------------------------
    hand = pl.hand[c_p].astype(jnp.float32)  # (34,)
    red_flags = (pl.hand_with_red[c_p, NUM_TILE_TYPES:] > 0).astype(jnp.float32)  # (3,)
    is_red = jnp.zeros((NUM_TILE_TYPES,), jnp.float32).at[jnp.array([4, 13, 22])].set(red_flags)

    # ---- last_draw, masked exactly like observation.py ---------------------------
    mask = state.legal_action_mask
    is_discard_node = not_term & (mask[:37].any() | mask[Action.TSUMOGIRI])
    holds_draw = not_term & (is_discard_node | mask[Action.TSUMO])
    last_draw = jnp.where(holds_draw, rs.last_draw.astype(jnp.int32), -1)
    last_draw_oh = _onehot34(_fold_red(last_draw))

    # ---- dora (tile plane of DORA, not indicators) -------------------------------
    ind = rs.dora_indicators[:MAX_DORA_INDICATORS].astype(jnp.int32)
    dora_cnt = _onehot34(dora_indicator_to_dora(ind)).sum(0)  # (34,)

    # ---- tiles_seen (same rule as observation.py) --------------------------------
    river = pl.river  # (4, 24) uint16, all seats (public)
    r_empty = river == jnp.uint16(0xFFFF)
    r_tile = jnp.where(r_empty, -1, (river & jnp.uint16(0x3F)).astype(jnp.int32))
    r_gray = (river & jnp.uint16(1 << 7)) != 0
    r_keep = (~r_empty) & (~r_gray)
    river_cnt = (_onehot34(_fold_red(r_tile)) * r_keep[..., None]).sum((0, 1))
    meld_cnt_abs = _meld_tile_counts(pl.melds).sum(1)  # (4, 34) per absolute seat
    ind_cnt = _onehot34(_fold_red(ind)).sum(0)
    tiles_seen = hand + river_cnt + meld_cnt_abs.sum(0) + ind_cnt

    # ---- tedashi / tsumogiri per relative seat from action_history -----------------
    ah = rs.action_history.astype(jnp.int32)  # (3, 200) [player, action, tsumogiri]
    is_disc = (ah[0] >= 0) & (ah[2] >= 0)
    rel = jnp.where(ah[0] >= 0, (ah[0] - c_p) % NUM_PLAYERS, -1)
    rel_oh = jax.nn.one_hot(rel, NUM_PLAYERS, dtype=jnp.float32) * is_disc[:, None]  # (200,4)
    tile_oh = _onehot34(jnp.where(is_disc, _fold_red(ah[1]), -1))  # (200,34)
    tsumo_w = (ah[2] == 1).astype(jnp.float32)[:, None]
    tsumogiri_cnt = (rel_oh * tsumo_w).T @ tile_oh  # (4, 34)
    tedashi_cnt = (rel_oh * (1.0 - tsumo_w)).T @ tile_oh  # (4, 34)

    # ---- melds per relative seat --------------------------------------------------
    meld_rel = meld_cnt_abs[order]  # (4, 34)

    # ---- pending target ----------------------------------------------------------
    target = rs.target.astype(jnp.int32)
    target_oh = _onehot34(_fold_red(target))

    tile_feat = jnp.concatenate(
        [
            (hand / 4.0)[:, None],
            is_red[:, None],
            last_draw_oh[:, None],
            dora_cnt[:, None],
            (tiles_seen / 4.0)[:, None],
            (tedashi_cnt / 4.0).T,
            (tsumogiri_cnt / 4.0).T,
            (meld_rel / 4.0).T,
            target_oh[:, None],
        ],
        axis=1,
    ).astype(jnp.float32)

    # ---- global -------------------------------------------------------------------
    f32 = lambda x: jnp.asarray(x, jnp.float32)
    scores = (f32(rs.score[order]) - 250.0) / 100.0
    round_oh = jax.nn.one_hot(rs.round.astype(jnp.int32), MAX_ROUND_ONEHOT, dtype=jnp.float32)
    seat_oh = jax.nn.one_hot(rs.seat_wind[c_p].astype(jnp.int32), 4, dtype=jnp.float32)
    wall_remaining = jnp.maximum(
        rs.next_deck_ix.astype(jnp.int32) - rs.last_deck_ix.astype(jnp.int32) + 1, 0
    )
    furiten = pl.furiten_by_discard[c_p] | pl.furiten_by_pass[c_p]
    lp = rs.last_player.astype(jnp.int32)
    lp_rel = jnp.where(lp >= 0, (lp - c_p) % NUM_PLAYERS, -1)
    glob_feat = jnp.concatenate(
        [
            scores,
            round_oh,
            seat_oh,
            f32(rs.honba)[None] / 10.0,
            f32(rs.kyotaku)[None] / 4.0,
            f32(pl.riichi[order]),
            f32(pl.ippatsu[order]),
            f32(pl.is_hand_concealed[order]),
            f32(wall_remaining)[None] / 70.0,
            f32(furiten)[None],
            jax.nn.one_hot(lp_rel, NUM_PLAYERS, dtype=jnp.float32),
            f32(target >= 0)[None],
            f32(last_draw >= 0)[None],
            f32(is_discard_node)[None],
        ]
    ).astype(jnp.float32)
    return tile_feat, glob_feat


# --------------------------------------------------------------------------------------
# 3. privileged (critic-only)
# --------------------------------------------------------------------------------------
def fast_observe_privileged(state) -> jnp.ndarray:
    """HIDDEN INFORMATION -- critic V(h, s_priv) only, never feed to the actor.

    Rows are relative seats right/across/left of ``current_player``.
    - opponent concealed hands (3,34) / 4
    - opponent can_win (3,34) 0/1. Read from the env's cache: it is refreshed at
      _init/_discard/_draw_rinshan and only stale between a player's own pon/chi and
      their next discard, during which that player IS current_player -- so for the
      three opponents rows it is the exact wait table.
    - opponent fan (3,2) / 13, columns [CURRENT_TILE, NEXT_DRAW]
    - live-wall remaining tile counts (34,) / 4 = deck[last_deck_ix .. next_deck_ix]
      (the same inclusive range as ``wall_remaining``; dead wall excluded)
    """
    rs = state.round_state
    pl = state.players
    c_p = state.current_player.astype(jnp.int32)
    others = (jnp.arange(1, NUM_PLAYERS) + c_p) % NUM_PLAYERS
    opp_hand = pl.hand[others].astype(jnp.float32) / 4.0
    opp_win = pl.can_win[others].astype(jnp.float32)
    opp_fan = pl.fan[others].astype(jnp.float32) / 13.0
    ix = jnp.arange(rs.deck.shape[0], dtype=jnp.int32)
    live = (ix >= rs.last_deck_ix.astype(jnp.int32)) & (ix <= rs.next_deck_ix.astype(jnp.int32))
    deck_cnt = (_onehot34(_fold_red(rs.deck.astype(jnp.int32))) * live[:, None]).sum(0) / 4.0
    return jnp.concatenate(
        [opp_hand.reshape(-1), opp_win.reshape(-1), opp_fan.reshape(-1), deck_cnt]
    ).astype(jnp.float32)


# --------------------------------------------------------------------------------------
# 4. forced-move skipping
# --------------------------------------------------------------------------------------
def step_skip_forced(env, state, action, key, max_skip: int = 16):
    """``env.step`` then auto-play every node with exactly one legal action.

    Returns ``(state, acc_rewards (4,) float32)``: the sum of ``st.rewards`` over the
    agent's step and all skipped steps (``env.step`` zeroes rewards each call, so the
    sum is exact). Stops on termination, a real choice, or after ``max_skip`` skips.
    """
    k0, k_loop = jax.random.split(key)
    st = env.step(state, action, k0)
    acc = st.rewards.astype(jnp.float32)

    def cond(carry):
        s, _, i, _ = carry
        return (i < max_skip) & (~s.terminated) & (s.legal_action_mask.sum() == 1)

    def body(carry):
        s, a, i, k = carry
        k, sk = jax.random.split(k)
        forced = jnp.argmax(s.legal_action_mask).astype(jnp.int32)
        s = env.step(s, forced, sk)
        return s, a + s.rewards.astype(jnp.float32), i + 1, k

    st, acc, _, _ = jax.lax.while_loop(cond, body, (st, acc, jnp.int32(0), k_loop))
    return st, acc


# --------------------------------------------------------------------------------------
# 5. context-seeded single-round init
# --------------------------------------------------------------------------------------
def init_single_with_context(env_single, key, scores, round_idx, honba, kyotaku):
    """``env_single.init(key)`` with round_state.{score, round, honba, kyotaku} replaced.

    Dtypes match ``RoundState`` (score int32 (4,), round int8, honba int32, kyotaku int8).
    The first decision's mask was built with the default 250 scores, so RIICHI is
    re-gated for the dealer's affordability (``score < 10`` => illegal), mirroring
    logic.py. Dealer / seat winds stay as dealt by ``init`` (random dealer);
    ``round_idx`` sets the prevalent wind (round // 4).
    """
    st = env_single.init(key)
    rs = st.round_state.replace(
        score=jnp.asarray(scores, dtype=jnp.int32).reshape(NUM_PLAYERS),
        round=jnp.asarray(round_idx, dtype=jnp.int8),
        honba=jnp.asarray(honba, dtype=jnp.int32),
        kyotaku=jnp.asarray(kyotaku, dtype=jnp.int8),
    )
    c_p = st.current_player.astype(jnp.int32)
    affordable = rs.score[c_p] >= RIICHI_BET_SCORE
    pl_mask = st.players.legal_action_mask
    pl_mask = pl_mask.at[c_p, Action.RIICHI].set(pl_mask[c_p, Action.RIICHI] & affordable)
    players = st.players.replace(legal_action_mask=pl_mask)
    env_mask = st.legal_action_mask.at[Action.RIICHI].set(
        st.legal_action_mask[Action.RIICHI] & affordable
    )
    return st.replace(round_state=rs, players=players, legal_action_mask=env_mask)


# ======================================================================================
# 6. v2 additions: suit-decomposed discard shanten + exact 18x symmetry group
#    (everything above is unchanged; v1 callers keep their 18 / 43 layouts)
# ======================================================================================
# tile_feat v2 = v1 channels 0..17 + these two
TC_DISCARD_SHANTEN_DELTA = 18  # cur_shanten - shanten_after_discard[t] (raw, <= 0), legal discards only
TC_MIN_SHANTEN_DISCARD = 19  # 1 if discarding t reaches the minimum shanten among legal discards
FAST_TILE_CHANNELS_V2 = 20
# glob_feat v2 = v1 dims 0..42 + this one
GC_CUR_SHANTEN = 43  # current shanten / 8
FAST_GLOB_DIM_V2 = 44
SHANTEN_NORM = 8.0

_RED_ROWS = np.array([4, 13, 22], np.int32)
_THIRTEEN_ORPHAN_IDX = np.array([0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33], np.int32)
_POW5 = np.array([5 ** i for i in range(8, -1, -1)], np.int64)  # 5^8 .. 5^0
_HONOR_OFFSET = 5 ** 9
# cache code of a 9-wide (suited) / 7-wide (honor) block = sum count[i] * 5^(8-i) (+ 5^9 for honors)
_TILE_SUIT = np.array([t // 9 for t in range(27)] + [3] * 7, np.int32)  # 0=m 1=p 2=s 3=honor
_TILE_WEIGHT = np.array([int(_POW5[t % 9]) for t in range(27)] + [int(_POW5[2 + j]) for j in range(7)], np.int32)
_TILE_SUIT_ONEHOT = np.eye(4, dtype=bool)[_TILE_SUIT]  # (34, 4)
# all (a, b, c, d) with a + b + c + d <= 4: number of melds taken from each of the 4 blocks
_ALLOCATIONS = np.array(
    [(a, b, c, d) for a in range(5) for b in range(5 - a) for c in range(5 - a - b) for d in range(5 - a - b - c)],
    np.int32,
)  # (70, 4)
_ALLOC_SUM = _ALLOCATIONS.sum(1).astype(np.int32)
_INT_BIG = np.int32(np.iinfo(np.int32).max)


def load_shanten_cache_flat(device=None) -> jnp.ndarray:
    """Load mahjax's shanten cache (flattened uint32, ~70MiB) straight to the device.

    Pass the result to jitted functions as an ARGUMENT (never close over it), so XLA
    does not embed it as a 70MiB constant in every compiled program.
    """
    import importlib.resources as resources

    with resources.as_file(resources.files("mahjax._src.cache").joinpath("shanten_cache.npz")) as path:
        with np.load(path, allow_pickle=False) as data:
            flat = np.ascontiguousarray(np.asarray(data["data"], dtype=np.uint32).reshape(-1))
    return jax.device_put(flat, device)


def _cache_rows(cache_flat: jnp.ndarray, codes: jnp.ndarray) -> jnp.ndarray:
    """codes (...,) -> 9 cache columns (..., 9) int32 (same gather as Shanten.normal)."""
    idx = codes[..., None] * 9 + jnp.arange(9, dtype=jnp.int32)
    return jnp.take(cache_flat, idx).astype(jnp.int32)


def _block_codes(hand: jnp.ndarray) -> jnp.ndarray:
    """(34,) int32 counts -> (4,) cache codes [m, p, s, honors] (identical to Shanten.normal)."""
    p = jnp.asarray(_POW5, jnp.int32)
    suited = hand[:27].reshape(3, 9) @ p
    honors = hand[27:34] @ p[2:] + _HONOR_OFFSET
    return jnp.concatenate([suited, honors[None]])


def _normal_from_rows(rows: jnp.ndarray, n_set: jnp.ndarray) -> jnp.ndarray:
    """Exact replica of the tail of ``Shanten.normal`` given the 4 cache rows (4, 9).

    Returns the raw (pre ``- 1``) normal-hand cost.
    """
    zero = jnp.zeros((4, 1), jnp.int32)
    without_pair = jnp.concatenate([zero, jnp.cumsum(rows[:, :4], axis=1)], axis=1)  # (4, 5)
    with_pair = rows[:, 4:5] + jnp.concatenate([zero, jnp.cumsum(rows[:, 5:], axis=1)], axis=1)  # (4, 5)
    alloc = jnp.asarray(_ALLOCATIONS)
    suits = jnp.arange(4)[None, :]
    costs = without_pair[suits, alloc]  # (70, 4)
    pair_extra = with_pair[suits, alloc] - costs
    totals = costs.sum(axis=1) + pair_extra.min(axis=1)
    ok = jnp.asarray(_ALLOC_SUM) == n_set
    return jnp.min(jnp.where(ok, totals, _INT_BIG)).astype(jnp.int32)


def _seven_pairs_raw(hand: jnp.ndarray) -> jnp.ndarray:
    n_pair = jnp.sum(hand >= 2, axis=-1)
    n_kind = jnp.sum(hand > 0, axis=-1)
    return (7 - n_pair + jnp.maximum(7 - n_kind, 0)).astype(jnp.int32)


def _thirteen_orphan_raw(hand: jnp.ndarray) -> jnp.ndarray:
    h = hand[..., _THIRTEEN_ORPHAN_IDX]
    n_pair = jnp.sum(h >= 2, axis=-1)
    n_kind = jnp.sum(h > 0, axis=-1)
    return (14 - n_kind - (n_pair > 0)).astype(jnp.int32)


def shanten_and_discard_shanten(hand34: jnp.ndarray, shanten_cache: jnp.ndarray):
    """Suit-decomposed exact shanten. Returns ``(cur (), after (34,))`` int32, standard notation.

    ``cur`` == ``Shanten.number(hand)``; ``after[t]`` == ``Shanten.discard(hand)[t]`` for every
    held tile ``t`` (unheld entries are meaningless -- mask them). Discarding ``t`` only changes the
    cache code of ``t``'s own block, so 4 base rows + 34 single-block rows (38 row gathers) replace
    the 34 x 4 = 136 gathers of ``Shanten.discard``; no ``lax.cond`` anywhere.
    """
    cache = shanten_cache.reshape(-1)
    h = jnp.asarray(hand34).astype(jnp.int32)
    n = jnp.sum(h)
    codes = _block_codes(h)  # (4,)
    base_rows = _cache_rows(cache, codes)  # (4, 9)
    cur_normal = _normal_from_rows(base_rows, jnp.minimum(n // 3, 4))
    cur = jnp.minimum(jnp.minimum(cur_normal, _seven_pairs_raw(h)), _thirteen_orphan_raw(h)) - 1

    held = h > 0
    cand_codes = codes[jnp.asarray(_TILE_SUIT)] - jnp.where(held, jnp.asarray(_TILE_WEIGHT), 0)  # (34,)
    cand_rows = _cache_rows(cache, cand_codes)  # (34, 9)
    rows_t = jnp.where(jnp.asarray(_TILE_SUIT_ONEHOT)[:, :, None], cand_rows[:, None, :], base_rows[None])  # (34,4,9)
    normal_after = jax.vmap(_normal_from_rows, in_axes=(0, None))(rows_t, jnp.minimum((n - 1) // 3, 4))
    cand_hands = jnp.maximum(h[None, :] - jnp.eye(NUM_TILE_TYPES, dtype=jnp.int32), 0)  # (34, 34)
    after = jnp.minimum(jnp.minimum(normal_after, _seven_pairs_raw(cand_hands)), _thirteen_orphan_raw(cand_hands)) - 1
    return cur.astype(jnp.int32), after.astype(jnp.int32)


def fast_discard_shanten(
    hand34: jnp.ndarray,
    is_discard_node: jnp.ndarray,
    shanten_cache: jnp.ndarray,
    legal_discard34: Optional[jnp.ndarray] = None,
):
    """Own-hand discard-shanten features.

    Args:
      hand34: (34,) OWN concealed counts (``state.players.hand[current_player]``).
      is_discard_node: scalar bool.
      shanten_cache: flat uint32 cache from :func:`load_shanten_cache_flat` (a jit ARGUMENT).
      legal_discard34: optional (34,) bool, tile types discardable per the legal mask
        (see :func:`own_legal_discard_types`). ``None`` => every held tile.

    Returns:
      cur_shanten  () float32 = Shanten.number(hand) / 8
      discard_shanten_delta (34,) float32 = cur - after[t] (raw integer, <= 0) on legal discards, else 0
      min_shanten_mask (34,) float32 = 1 where after[t] is the minimum among legal discards
    """
    cur, after = shanten_and_discard_shanten(hand34, shanten_cache)
    legal = (jnp.asarray(hand34) > 0) & jnp.asarray(is_discard_node, bool)
    if legal_discard34 is not None:
        legal = legal & jnp.asarray(legal_discard34, bool)
    best = jnp.min(jnp.where(legal, after, _INT_BIG))
    delta = jnp.where(legal, cur - after, 0).astype(jnp.float32)
    is_min = (legal & (after == best)).astype(jnp.float32)
    return cur.astype(jnp.float32) / SHANTEN_NORM, delta, is_min


def own_legal_discard_types(state) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """``(is_discard_node (), legal (34,) bool)`` from the legal mask + OWN masked last_draw only.

    Discard actions 0..36 are red-aware tile ids (34..36 = red 5m/5p/5s -> types 4/13/22); the
    drawn tile is discarded via TSUMOGIRI (mahjax clears its own id unless a 2nd copy is held).
    """
    mask = state.legal_action_mask
    not_term = ~state.terminated
    is_discard_node = not_term & (mask[:37].any() | mask[Action.TSUMOGIRI])
    holds_draw = not_term & (is_discard_node | mask[Action.TSUMO])
    last_draw = jnp.where(holds_draw, state.round_state.last_draw.astype(jnp.int32), -1)
    by_type = mask[:NUM_TILE_TYPES] | jnp.zeros((NUM_TILE_TYPES,), bool).at[jnp.asarray(_RED_ROWS)].set(mask[34:37])
    tsumogiri = (_onehot34(_fold_red(last_draw)) > 0) & mask[Action.TSUMOGIRI]
    return is_discard_node, (by_type | tsumogiri) & is_discard_node


def fast_observe_v2(state, shanten_cache) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """``fast_observe`` + discard-shanten features. Still public / leak-free.

    Returns ``(tile_feat (34, FAST_TILE_CHANNELS_V2), glob_feat (FAST_GLOB_DIM_V2,))`` float32.
    The extra features read ONLY ``state.players.hand[current_player]``, ``state.legal_action_mask``
    and the observer's own masked ``last_draw`` (already exposed by ``fast_observe``).
    All tile-feat values stay multiples of 1/4 (int8 x4 storage stays exact).
    """
    tile_feat, glob_feat = fast_observe(state)
    c_p = state.current_player.astype(jnp.int32)
    hand = state.players.hand[c_p]
    is_dn, legal34 = own_legal_discard_types(state)
    cur, delta, is_min = fast_discard_shanten(hand, is_dn, shanten_cache, legal34)
    tile_feat = jnp.concatenate([tile_feat, delta[:, None], is_min[:, None]], axis=1).astype(jnp.float32)
    glob_feat = jnp.concatenate([glob_feat, cur[None]]).astype(jnp.float32)
    return tile_feat, glob_feat


# --------------------------------------------------------------------------------------
# Exact 18x symmetry: 3! suit permutations x 3 cyclic dragon rotations
# --------------------------------------------------------------------------------------
# Both commute with indicator->dora (inside-suit +1, haku->hatsu->chun->haku) and keep the
# 1..9 order, so chi L/M/R and the dora / ura-dora "next tile" relation are untouched.
# Winds are fixed (seat / round winds are label-bearing). index = suit_perm_idx * 3 + dragon_shift;
# index 0 is the identity. Arrays store the FORWARD map g (tile i -> g[i]); *_INV store g^-1.
NUM_SYM18 = 18
NUM_ACTIONS_4P = 87
SYM18_SUIT_PERMS = np.array(list(itertools.permutations(range(3))), np.int32)  # (6, 3)


def _sym18_tile_perm(suit_perm, shift):
    g = np.arange(NUM_TILE_TYPES, dtype=np.int32)
    for s in range(3):
        for n in range(9):
            g[s * 9 + n] = suit_perm[s] * 9 + n
    for d in range(3):
        g[31 + d] = 31 + (d + shift) % 3
    return g


def _sym18_action_perm(suit_perm, tile_g):
    g = np.arange(NUM_ACTIONS_4P, dtype=np.int32)
    g[:NUM_TILE_TYPES] = tile_g  # discards
    for s in range(3):  # red-5 discards follow their suit
        g[NUM_TILE_TYPES + s] = NUM_TILE_TYPES + suit_perm[s]
    g[37:71] = 37 + tile_g  # closed / added kan per tile type; 71..86 invariant
    return g


SYM18_TILE_PERMS = np.stack(
    [_sym18_tile_perm(sp, k) for sp in SYM18_SUIT_PERMS for k in range(3)]
).astype(np.int32)  # (18, 34)
SYM18_ACTION_PERMS = np.stack(
    [_sym18_action_perm(sp, SYM18_TILE_PERMS[i * 3 + k]) for i, sp in enumerate(SYM18_SUIT_PERMS) for k in range(3)]
).astype(np.int32)  # (18, 87)
SYM18_TILE_INV = np.argsort(SYM18_TILE_PERMS, axis=1).astype(np.int32)
SYM18_ACTION_INV = np.argsort(SYM18_ACTION_PERMS, axis=1).astype(np.int32)
# privileged vector gather index: [opp_hand (3,34) | opp_can_win (3,34) | opp_fan (3,2) | deck (34,)]
SYM18_PRIV_INV = np.stack([
    np.concatenate(
        [PC_OPP_HAND + r * NUM_TILE_TYPES + SYM18_TILE_INV[i] for r in range(3)]
        + [PC_OPP_CAN_WIN + r * NUM_TILE_TYPES + SYM18_TILE_INV[i] for r in range(3)]
        + [np.arange(PC_OPP_FAN, PC_DECK)]
        + [PC_DECK + SYM18_TILE_INV[i]]
    )
    for i in range(NUM_SYM18)
]).astype(np.int32)  # (18, 244)


def apply_sym18(tile_feat, action, legal_mask, sym_idx):
    """Relabel one sample by group element ``sym_idx``: new_feat[g(i)] = feat[i], a' = g(a),
    new_mask[g(a)] = mask[a]. Unbatched (``tile_feat`` (34, C)); ``jax.vmap`` for per-sample syms.
    glob_feat is invariant and is not touched.
    """
    tinv = jnp.asarray(SYM18_TILE_INV)[sym_idx]
    ainv = jnp.asarray(SYM18_ACTION_INV)[sym_idx]
    new_tf = jnp.take(tile_feat, tinv, axis=-2)
    new_a = jnp.asarray(SYM18_ACTION_PERMS)[sym_idx, action]
    new_mask = jnp.take(legal_mask, ainv, axis=-1)
    return new_tf, new_a.astype(jnp.asarray(action).dtype), new_mask


def apply_sym18_priv(priv_feat, sym_idx):
    """Same relabeling for the privileged vector (PRIV_DIM,): tile axes of opp_hand / opp_can_win /
    deck permuted, opp_fan invariant."""
    return jnp.take(priv_feat, jnp.asarray(SYM18_PRIV_INV)[sym_idx], axis=-1)
