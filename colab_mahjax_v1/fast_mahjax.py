"""Fast, jit/vmap-safe feature extraction and stepping helpers for Mahjax 0.3.3 (``red_4p``).

Everything here reads ``State`` fields directly. Nothing calls ``_observe_dict``, and
nothing computes the 34x34 ``discard_can_win``, the ``discard_shanten`` table or any
shanten at all, so the cost per state is a handful of gathers and one-hot matmuls.
(v2 additions in section 6 -- ``fast_observe_v2`` / ``fast_discard_shanten`` -- DO compute an
exact suit-decomposed own-hand shanten from a cache passed in as an argument, plus the exact
18x suit/dragon symmetry helpers. The v1 functions above are unchanged. Section 7 adds v3 defense / ukeire
tile channels, section 8 river tokens, section 9 ``fast_observe_v4`` = v3 + 8 18x-invariant open-yaku glob dims,
section 10 ``fast_observe_v5``, section 11 ``fast_observe_v6`` = v5 + 8 call-shanten glob dims (``call_shanten.py``).)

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


def step_single(env, state, action, key):
    """``env.step`` WITHOUT auto-playing forced (exactly-one-legal-action) nodes: the opt-in replacement for
    :func:`step_skip_forced` (trainer ``--no-skip-forced``). Same ``(state, rewards (4,) float32)`` contract; the
    first transition is bit-identical to ``step_skip_forced`` (same ``k0`` key split), but any following forced
    node is returned to the caller, which plays it as an ordinary step (the policy's masked sample of a
    one-legal-action node IS that action) and treats it as a GAE pass-through (w = 0). Under ``vmap`` this avoids the
    ``while_loop`` that executes ``env.step`` for every row as long as ANY row is still forced."""
    k0, _ = jax.random.split(key)
    st = env.step(state, action, k0)
    return st, st.rewards.astype(jnp.float32)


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


def _normal_and_discard_normal_raw(h: jnp.ndarray, shanten_cache: jnp.ndarray):
    """Raw (pre ``- 1``) normal-form costs: ``(cur (), after (34,))`` for ``h`` and ``h - t`` (int32 counts)."""
    cache = shanten_cache.reshape(-1)
    n = jnp.sum(h)
    codes = _block_codes(h)  # (4,)
    base_rows = _cache_rows(cache, codes)  # (4, 9)
    cur_normal = _normal_from_rows(base_rows, jnp.minimum(n // 3, 4))
    held = h > 0
    cand_codes = codes[jnp.asarray(_TILE_SUIT)] - jnp.where(held, jnp.asarray(_TILE_WEIGHT), 0)  # (34,)
    cand_rows = _cache_rows(cache, cand_codes)  # (34, 9)
    rows_t = jnp.where(jnp.asarray(_TILE_SUIT_ONEHOT)[:, :, None], cand_rows[:, None, :], base_rows[None])  # (34,4,9)
    normal_after = jax.vmap(_normal_from_rows, in_axes=(0, None))(rows_t, jnp.minimum((n - 1) // 3, 4))
    return cur_normal, normal_after


def shanten_and_discard_shanten(hand34: jnp.ndarray, shanten_cache: jnp.ndarray):
    """Suit-decomposed exact shanten. Returns ``(cur (), after (34,))`` int32, standard notation.

    ``cur`` == ``Shanten.number(hand)``; ``after[t]`` == ``Shanten.discard(hand)[t]`` for every
    held tile ``t`` (unheld entries are meaningless -- mask them). Discarding ``t`` only changes the
    cache code of ``t``'s own block, so 4 base rows + 34 single-block rows (38 row gathers) replace
    the 34 x 4 = 136 gathers of ``Shanten.discard``; no ``lax.cond`` anywhere.
    """
    h = jnp.asarray(hand34).astype(jnp.int32)
    cur_normal, normal_after = _normal_and_discard_normal_raw(h, shanten_cache)
    cur = jnp.minimum(jnp.minimum(cur_normal, _seven_pairs_raw(h)), _thirteen_orphan_raw(h)) - 1
    cand_hands = jnp.maximum(h[None, :] - jnp.eye(NUM_TILE_TYPES, dtype=jnp.int32), 0)  # (34, 34)
    after = jnp.minimum(jnp.minimum(normal_after, _seven_pairs_raw(cand_hands)), _thirteen_orphan_raw(cand_hands)) - 1
    return cur.astype(jnp.int32), after.astype(jnp.int32)


def normal_shanten_and_discard_shanten(hand34: jnp.ndarray, shanten_cache: jnp.ndarray):
    """Normal-form-only (4 sets + 1 pair, ``3k+1`` / ``3k+2`` tiles) shanten: ``(cur (), after (34,))`` int32.

    ``cur`` == ``Shanten.normal(hand) - 1``; ``after[t]`` == ``Shanten.normal(hand - t) - 1`` for held ``t``
    (unheld entries are meaningless). This is the rule-correct shanten of a hand that already has a meld (open
    call or closed kan): seven pairs / thirteen orphans can no longer be completed, so they must not enter the min.
    """
    h = jnp.asarray(hand34).astype(jnp.int32)
    cur_normal, normal_after = _normal_and_discard_normal_raw(h, shanten_cache)
    return (cur_normal - 1).astype(jnp.int32), (normal_after - 1).astype(jnp.int32)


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


# ======================================================================================
# 7. v3 additions: public defense features + exact suit-decomposed ukeire
#    (everything above is unchanged; v1 / v2 callers keep their 18/43 and 20/44 layouts)
# ======================================================================================
# tile_feat v3 = v2 channels 0..19 + the 22 below. Rows "rel 1,2,3" = right / across / left of
# current_player. Every channel is a function of tile IDENTITY (and, for suji / kabe, of the
# 1..9 order inside a suit) only, so it commutes exactly with the 18x group (suit perms x
# dragon rotations -- neither reverses the 1..9 order). Sources: own hand, legal mask, own
# masked last_draw, action_history (public; PASS / pending RON never recorded) and tiles_seen.
TC_GENBUTSU = 20  # 20..22 : 1 if opp s discarded t this round (incl. discards later called away)
TC_PASSED_AFTER_RIICHI = 23  # 23..25 : 1 if ANYONE discarded t at/after opp s's RIICHI step (0 if no riichi)
TC_RIICHI_TILE = 26  # 26..28 : one-hot of opp s's riichi declaration tile (first own discard after RIICHI)
TC_FIRST_DISCARD = 29  # 29..31 : ordinal (1-based, among s's discards) of s's FIRST discard of t / 24
TC_LAST_DISCARD = 32  # 32..34 : ordinal of s's LAST discard of t / 24 (0 = never discarded by s)
TC_SUJI_SAFE = 35  # 35..37 : suji of (genbutsu | passed_after_riichi)[s]; honors 0
TC_NO_CHANCE = 38  # 1 if 4-seen neighbours make every RYANMEN wait on t impossible (suited only)
TC_ONE_CHANCE = 39  # same with >= 3 seen (superset of no_chance)
TC_UKEIRE = 40  # legal discard t: # unseen tiles u that lower shanten(hand - t) / 32 (else 0)
TC_MAX_UKEIRE_MIN_SHANTEN = 41  # 1 if t is a min-shanten legal discard with the max ukeire among those
FAST_TILE_CHANNELS_V3 = 42
FAST_GLOB_DIM_V3 = FAST_GLOB_DIM_V2  # 44: glob layout identical to v2
UKEIRE_NORM = 32.0
DISCARD_ORDINAL_NORM = 24.0  # == MAX_DISCARDS_PER_PLAYER
# NOTE: v3 tile channels are NOT all multiples of 1/4 (ordinals / 24, ukeire / 32), so the
# int8 "round(tf * 4)" trajectory storage used for v1/v2 is lossy for v3 -> store fp16 instead.

_SUJI_OFFSETS = np.arange(9)
_DP_BIG = 1 << 20  # "impossible" cost in the min-plus tables (3 * _DP_BIG still fits int32)


def _dp_tables(rows: jnp.ndarray) -> jnp.ndarray:
    """(..., 9) cache rows -> (..., 5, 2) int32 table [k sets, f pair-flag] (same cumsums as Shanten.normal)."""
    z = jnp.zeros(rows.shape[:-1] + (1,), jnp.int32)
    wo = jnp.concatenate([z, jnp.cumsum(rows[..., :4], axis=-1)], axis=-1)
    wi = rows[..., 4:5] + jnp.concatenate([z, jnp.cumsum(rows[..., 5:], axis=-1)], axis=-1)
    return jnp.stack([wo, wi], axis=-1)


def _min_plus_conv(x: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
    """Z[k, f] = min_{k1 + k2 = k, f1 + f2 = f} X[k1, f1] + Y[k2, f2]  (k <= 4, f in {0, 1}; at most one pair)."""
    big = jnp.full(y.shape[:-2] + (5,), _DP_BIG, jnp.int32)
    z0, z1 = big, big
    for k1 in range(5):
        pad = jnp.full(y.shape[:-2] + (k1, 2), _DP_BIG, jnp.int32)
        ys = jnp.concatenate([pad, y[..., : 5 - k1, :]], axis=-2)  # ys[k] = Y[k - k1]
        x0, x1 = x[..., k1, 0][..., None], x[..., k1, 1][..., None]
        z0 = jnp.minimum(z0, x0 + ys[..., 0])
        z1 = jnp.minimum(z1, jnp.minimum(x0 + ys[..., 1], x1 + ys[..., 0]))
    return jnp.minimum(jnp.stack([z0, z1], axis=-1), _DP_BIG)


def _conv_chain(tabs):
    out = tabs[0]
    for t in tabs[1:]:
        out = _min_plus_conv(out, t)
    return out


def _close_pair(u: jnp.ndarray, rest: jnp.ndarray, n_set: jnp.ndarray) -> jnp.ndarray:
    """min_{k, f} U[k, f] + REST[n_set - k, 1 - f]  ==  _normal_from_rows over the combined blocks."""
    k = jnp.arange(5)
    idx = n_set - k
    ok = idx >= 0
    r = jnp.take(rest, jnp.clip(idx, 0, 4), axis=-2)  # r[..., k, :] = REST[n_set - k]
    v = jnp.minimum(u[..., 0] + r[..., 1], u[..., 1] + r[..., 0])
    return jnp.min(jnp.where(ok, v, 3 * _DP_BIG), axis=-1)


def history_defense_features(state) -> jnp.ndarray:
    """(34, 15) float32 = [genbutsu(3) | passed_after_riichi(3) | riichi_tile(3) | first(3) | last(3)].

    Reads only ``round_state.action_history`` (public) and ``current_player``.
    """
    rs = state.round_state
    c_p = state.current_player.astype(jnp.int32)
    ah = rs.action_history.astype(jnp.int32)  # (3, L) [player, action/tile, tsumogiri]
    L = ah.shape[1]
    valid = ah[0] >= 0
    is_disc = valid & (ah[2] >= 0)
    is_riichi = valid & (ah[2] < 0) & (ah[1] == Action.RIICHI)
    rel = jnp.where(valid, (ah[0] - c_p) % NUM_PLAYERS, -1)
    who = rel[None, :] == jnp.arange(1, NUM_PLAYERS, dtype=jnp.int32)[:, None]  # (3, L)
    tile = jnp.where(is_disc, _fold_red(ah[1]), -1)  # (L,)
    tile_oh = _onehot34(tile)  # (L, 34)
    pos = jnp.arange(L, dtype=jnp.int32)

    disc_by = who & is_disc[None]  # (3, L)
    genbutsu = (disc_by.astype(jnp.float32) @ tile_oh) > 0  # (3, 34)

    riichi_by = who & is_riichi[None]
    has_riichi = riichi_by.any(1)
    r_pos = jnp.where(has_riichi, jnp.argmax(riichi_by, axis=1), L)  # (3,) first RIICHI step
    after = (pos[None, :] >= r_pos[:, None]) & is_disc[None]  # (3, L)
    passed = (after.astype(jnp.float32) @ tile_oh) > 0  # (3, 34), all-zero if no riichi

    rt_cand = disc_by & (pos[None, :] > r_pos[:, None])
    rt_pos = jnp.argmax(rt_cand, axis=1)
    rt_tile = jnp.where(has_riichi & rt_cand.any(1), tile[rt_pos], -1)
    riichi_tile = _onehot34(rt_tile)  # (3, 34)

    ordinal = jnp.cumsum(disc_by.astype(jnp.int32), axis=1) * disc_by  # (3, L) 1-based, 0 elsewhere
    per_tile = ordinal[:, :, None] * (tile_oh[None] > 0)  # (3, L, 34) int32
    last = per_tile.max(axis=1)
    first = jnp.where(per_tile > 0, per_tile, _INT_BIG).min(axis=1)
    first = jnp.where(first == _INT_BIG, 0, first)

    f = lambda x: jnp.asarray(x, jnp.float32).T  # noqa: E731  (3, 34) -> (34, 3)
    return jnp.concatenate(
        [f(genbutsu), f(passed), f(riichi_tile), f(first) / DISCARD_ORDINAL_NORM, f(last) / DISCARD_ORDINAL_NORM],
        axis=1,
    )


def suji_safe_from(safe: jnp.ndarray) -> jnp.ndarray:
    """safe (..., 34) bool -> (..., 34) bool suji safety (n = 0-based number in suit):
    n<=2: safe[n+3];  3<=n<=5: safe[n-3] & safe[n+3];  n>=6: safe[n-3];  honors False."""
    s = safe[..., :27].reshape(safe.shape[:-1] + (3, 9))
    ones = jnp.ones(s.shape[:-1] + (3,), bool)
    hi = jnp.concatenate([s[..., 3:], ones], axis=-1)  # safe[n+3] (True past 9)
    lo = jnp.concatenate([ones, s[..., :6]], axis=-1)  # safe[n-3] (True before 1)
    suji = (hi & lo).reshape(safe.shape[:-1] + (27,))
    return jnp.concatenate([suji, jnp.zeros(safe.shape[:-1] + (7,), bool)], axis=-1)


def kabe_features(tiles_seen: jnp.ndarray, threshold) -> jnp.ndarray:
    """(34,) seen counts -> (34,) bool: every ryanmen wait on t blocked by a neighbour with >= threshold seen.

    Ryanmen shapes waiting on n: {n+1, n+2} (only if n <= 5, else it is penchan / impossible) and
    {n-2, n-1} (only if n >= 3). A shape is blocked if either of its two tiles is seen >= threshold.
    """
    q = tiles_seen[:27].reshape(3, 9) >= threshold
    p = jnp.pad(q, ((0, 0), (2, 2)), constant_values=False)  # p[:, n + 2] == q[:, n]
    n = jnp.asarray(_SUJI_OFFSETS)[None, :]
    blocked_hi = (n > 5) | p[:, 3:12] | p[:, 4:13]
    blocked_lo = (n < 3) | p[:, 1:10] | p[:, 0:9]
    k = (blocked_hi & blocked_lo).reshape(27)
    return jnp.concatenate([k, jnp.zeros((7,), bool)])


def _shanten_discard_ukeire_core(hand34: jnp.ndarray, tiles_seen: jnp.ndarray, shanten_cache: jnp.ndarray):
    """Exact suit-decomposed shanten / discard-shanten / ukeire / improve-mask / rem."""
    cache = shanten_cache.reshape(-1)
    h = jnp.asarray(hand34).astype(jnp.int32)
    n = jnp.sum(h)
    suit = jnp.asarray(_TILE_SUIT)
    weight = jnp.asarray(_TILE_WEIGHT)
    suit_oh = jnp.asarray(_TILE_SUIT_ONEHOT)  # (34, 4)
    eye = jnp.eye(NUM_TILE_TYPES, dtype=jnp.int32)

    codes = _block_codes(h)
    base_rows = _cache_rows(cache, codes)  # (4, 9)
    cur_normal = _normal_from_rows(base_rows, jnp.minimum(n // 3, 4))
    cur = jnp.minimum(jnp.minimum(cur_normal, _seven_pairs_raw(h)), _thirteen_orphan_raw(h)) - 1

    held = h > 0
    cand_codes = codes[suit] - jnp.where(held, weight, 0)  # (34,)
    cand_rows = _cache_rows(cache, cand_codes)  # (34, 9)
    rows_t = jnp.where(suit_oh[:, :, None], cand_rows[:, None, :], base_rows[None])  # (34, 4, 9)
    normal_after = jax.vmap(_normal_from_rows, in_axes=(0, None))(rows_t, jnp.minimum((n - 1) // 3, 4))
    hand_t = jnp.maximum(h[None, :] - eye, 0)  # (34 t, 34)
    after = jnp.minimum(jnp.minimum(normal_after, _seven_pairs_raw(hand_t)), _thirteen_orphan_raw(hand_t)) - 1

    # ---- draws: pair (t, u) -> hand - t + u ----
    can_add = held[:, None] & (hand_t < 4)  # (34 t, 34 u); count==4 -> masked (no carry)
    same_suit = suit[:, None] == suit[None, :]
    # block code of u's suit after discarding t (t's weight removed only if t is in that suit) + u
    blk_code_tu = codes[suit][None, :] - jnp.where(held[:, None] & same_suit, weight[:, None], 0)
    code_u = jnp.where(can_add, blk_code_tu + weight[None, :], codes[suit][None, :])  # masked -> safe code
    rows_u = _cache_rows(cache, code_u)  # (34, 34, 9) u's block after (-t, +u)
    n_set = jnp.minimum(n // 3, 4)
    tab_base = _dp_tables(base_rows)  # (4, 5, 2)
    comp1 = jnp.stack([_conv_chain([tab_base[o] for o in range(4) if o != b]) for b in range(4)])  # (4, 5, 2)
    comp2 = jnp.stack([
        jnp.stack([
            _conv_chain([tab_base[o] for o in range(4) if o not in (b1, b2)]) if b1 != b2 else comp1[b1]
            for b2 in range(4)])
        for b1 in range(4)])  # (4, 4, 5, 2) blocks other than {b1, b2}
    tab_t = _dp_tables(cand_rows)  # (34, 5, 2) t's own block after discarding t
    # rest[t, bu]: every block except u's block, after discarding t
    rest = jnp.where(
        (suit[:, None] == jnp.arange(4)[None, :])[:, :, None, None],
        comp1[suit][:, None],
        _min_plus_conv(jnp.broadcast_to(tab_t[:, None], (NUM_TILE_TYPES, 4, 5, 2)), comp2[suit]),
    )  # (34, 4, 5, 2)
    normal_tu = _close_pair(_dp_tables(rows_u), rest[:, suit], n_set)  # (34, 34)
    # seven pairs / thirteen orphans of hand - t + u, incrementally from hand - t
    c_u = hand_t  # (34 t, 34 u) count of u in hand - t
    sp_pair = jnp.sum(hand_t >= 2, axis=-1)[:, None] + (c_u == 1)
    sp_kind = jnp.sum(hand_t > 0, axis=-1)[:, None] + (c_u == 0)
    seven_tu = 7 - sp_pair + jnp.maximum(7 - sp_kind, 0)
    is_to = jnp.zeros((NUM_TILE_TYPES,), bool).at[jnp.asarray(_THIRTEEN_ORPHAN_IDX)].set(True)[None, :]
    h_to = hand_t[:, jnp.asarray(_THIRTEEN_ORPHAN_IDX)]
    to_pair = jnp.sum(h_to >= 2, axis=-1)[:, None] + (is_to & (c_u == 1))
    to_kind = jnp.sum(h_to > 0, axis=-1)[:, None] + (is_to & (c_u == 0))
    orphan_tu = 14 - to_kind - (to_pair > 0)
    sh_tu = jnp.minimum(jnp.minimum(normal_tu, seven_tu), orphan_tu) - 1
    improves = can_add & (sh_tu < after[:, None])
    rem = jnp.maximum(0.0, 4.0 - jnp.asarray(tiles_seen, jnp.float32))
    ukeire = (improves.astype(jnp.float32) * rem[None, :]).sum(1)
    return cur.astype(jnp.int32), after.astype(jnp.int32), ukeire, improves, rem


def shanten_discard_ukeire(hand34: jnp.ndarray, tiles_seen: jnp.ndarray, shanten_cache: jnp.ndarray):
    """Exact suit-decomposed shanten / discard-shanten / ukeire.

    Returns ``(cur (), after (34,), ukeire (34,))``: ``cur``/``after`` identical to
    :func:`shanten_and_discard_shanten`; ``ukeire[t]`` = sum over u with
    ``Shanten.number(hand - t + u) < Shanten.number(hand - t)`` of ``max(0, 4 - tiles_seen[u])``
    (meaningful for held t only). Draw u only changes u's block code by ``+5**(8-r)``; pairs whose
    post-discard count of u is already 4 are masked (no base-5 carry). Cost: 4 + 34 + 34*34 row
    gathers into the per-suit cache (no 136-tile recompute). The normal-hand min over the 70 meld
    allocations is factorised as a min-plus convolution over blocks: the 1-2 blocks that do NOT change
    with u are pre-convolved per (t, suit(u)), so each (t, u) pair costs one 10-term min instead of
    70 x 4 gathers. Seven-pairs / thirteen-orphans are updated incrementally from hand - t.
    """
    cur, after, ukeire, _, _ = _shanten_discard_ukeire_core(hand34, tiles_seen, shanten_cache)
    return cur, after, ukeire


def _fast_observe_v3_core(state, shanten_cache):
    tile_feat, glob_feat = fast_observe(state)
    c_p = state.current_player.astype(jnp.int32)
    hand = state.players.hand[c_p].astype(jnp.int32)
    is_dn, legal34 = own_legal_discard_types(state)
    tiles_seen = jnp.round(tile_feat[:, TC_SEEN] * 4.0)

    cur, after, ukeire, improves, rem = _shanten_discard_ukeire_core(hand, tiles_seen, shanten_cache)
    legal = (hand > 0) & is_dn & legal34
    best = jnp.min(jnp.where(legal, after, _INT_BIG))
    delta = jnp.where(legal, cur - after, 0).astype(jnp.float32)  # == fast_discard_shanten
    is_min = legal & (after == best)
    uk_best = jnp.max(jnp.where(is_min, ukeire, -1.0))
    is_max_uk = is_min & (ukeire == uk_best)

    hist = history_defense_features(state)  # (34, 15)
    safe = (hist[:, 0:3] > 0) | (hist[:, 3:6] > 0)  # (34, 3)
    suji = suji_safe_from(safe.T).T  # (34, 3)
    no_chance = kabe_features(tiles_seen, 4)
    one_chance = kabe_features(tiles_seen, 3)

    f = lambda x: jnp.asarray(x, jnp.float32)  # noqa: E731
    tile_feat = jnp.concatenate(
        [
            tile_feat,
            delta[:, None],
            f(is_min)[:, None],
            hist,
            f(suji),
            f(no_chance)[:, None],
            f(one_chance)[:, None],
            jnp.where(legal, ukeire / UKEIRE_NORM, 0.0)[:, None],
            f(is_max_uk)[:, None],
        ],
        axis=1,
    ).astype(jnp.float32)
    glob_feat = jnp.concatenate([glob_feat, (cur.astype(jnp.float32) / SHANTEN_NORM)[None]]).astype(jnp.float32)
    return tile_feat, glob_feat, after, ukeire, improves, rem, legal


def fast_observe_v3(state, shanten_cache) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """``fast_observe_v2`` + public defense + ukeire features. Still public / leak-free.

    Returns ``(tile_feat (34, FAST_TILE_CHANNELS_V3), glob_feat (FAST_GLOB_DIM_V3,))`` float32;
    ``tile_feat[:, :20]`` / ``glob_feat`` are bit-identical to ``fast_observe_v2``. Shanten is
    computed ONCE (shared by the v2 channels and ukeire).
    """
    tile_feat, glob_feat, _, _, _, _, _ = _fast_observe_v3_core(state, shanten_cache)
    return tile_feat, glob_feat


# ======================================================================================
# 8. river-token additions (Arm B++ v2 cross-attention): public event tokens + S3xC3 relation table
#    (everything above is unchanged; v1 / v2 / v3 callers keep their layouts)
# ======================================================================================
# A token is one PUBLIC event of this round taken from ``round_state.action_history`` (3, 200):
#   discard     : tile 0..36 (red-aware) with tsumogiri flag 0/1      -> tile = folded discard tile
#   riichi_decl : RIICHI (72)                                          -> tile = -1 (non-tile event)
#   call        : PON / PON_RED / OPEN_KAN / CHI_* (75..83)           -> tile = the called discard (latest discard before it)
#                 closed / added kan (37..70)                          -> tile = action - 37
# PASS / RON are never recorded mid-round by Mahjax (and RON / TSUMO / KYUUSHU / DUMMY are not tokens anyway).
# Only the LAST ``RIVER_TOKENS`` events are kept, chronologically, front-aligned; padding slots have
# tok_valid = 0 and tok_tile_id = -1 (never tile 0).
#
# Every tok_feat channel is invariant under the exact 18x group (3! suit perms x C3 dragon rotations): no suit id,
# no dragon id -- only the in-suit number (the group never reverses 1..9), tile kind, wind id (winds are fixed by
# the group), red / dora flags (relabel-safe), seats and timing. Tile identity lives ONLY in tok_tile_id, which
# transforms as tok_tile_id -> SYM18_TILE_PERMS[sym][tok_tile_id] (padding stays -1).
RIVER_TOKENS = 96
RT_REL_SEAT = 0  # 0..3   : one-hot actor seat relative to current_player (0=me,1=right,2=across,3=left)
RT_KIND = 4  # 4..6   : one-hot event kind [discard, riichi_decl, call]
RT_TSUMOGIRI = 7  # 1 if a tsumogiri discard
RT_NUM = 8  # 8..16  : one-hot in-suit number 1..9 (suited tiles only; honors / non-tile events all-zero)
RT_TILE_KIND = 17  # 17..19 : one-hot [suited, wind, dragon] (all-zero for non-tile events)
RT_WIND = 20  # 20..23 : one-hot E/S/W/N (winds only)
RT_RED = 24  # 1 if the event's tile is a red five
RT_DORA = 25  # 1 if the event's tile type is a revealed dora (counted from dora_indicators)
RT_AFTER_RIICHI = 26  # 26..28 : opp rel 1/2/3 had declared riichi at or before this event
RT_TURN_POS = 29  # event ordinal (0-based, among this round's public events) / 96
RT_AGE = 30  # (n_events - 1 - ordinal) / 96 : 0 for the newest event
RIVER_TOK_DIM = 31
EV_DISCARD, EV_RIICHI, EV_CALL = 0, 1, 2

# relation ids for the (query tile q, key tile k) attention bias, strictly invariant under the 18x group
REL_SAME_SUIT_BASE = 0  # 0..16 : same suit, signed number diff num_q - num_k + 8
REL_DIFF_SUIT = 17  # 17 / 18 : different suits, + (num_q == num_k)
REL_DRAGON_BASE = 19  # 19..21 : both dragons, (q - k) mod 3 (C3-cyclic invariant)
REL_WIND_BASE = 22  # 22 / 23 : both winds, + (q == k)
REL_CROSS = 24  # different categories (suited / wind / dragon)
REL_PAD = 25  # key token has no tile (padding or riichi declaration)
NUM_REL_IDS = 26


def build_rel_bias_table() -> jnp.ndarray:
    """(34, 34) int32 REL[q, k] in 0..NUM_REL_IDS-2; REL[g(q), g(k)] == REL[q, k] for every 18x element g."""
    rel = np.zeros((NUM_TILE_TYPES, NUM_TILE_TYPES), np.int32)
    for q in range(NUM_TILE_TYPES):
        for k in range(NUM_TILE_TYPES):
            cq = 0 if q < 27 else (1 if q < 31 else 2)
            ck = 0 if k < 27 else (1 if k < 31 else 2)
            if cq == 0 and ck == 0:
                nq, nk = q % 9, k % 9
                rel[q, k] = (REL_SAME_SUIT_BASE + nq - nk + 8) if q // 9 == k // 9 else (REL_DIFF_SUIT + int(nq == nk))
            elif cq == 2 and ck == 2:
                rel[q, k] = REL_DRAGON_BASE + (q - k) % 3
            elif cq == 1 and ck == 1:
                rel[q, k] = REL_WIND_BASE + int(q == k)
            else:
                rel[q, k] = REL_CROSS
    return jnp.asarray(rel)


REL_TABLE_NP = np.asarray(build_rel_bias_table())


def rel_ids_for_tokens(tok_tile_id: jnp.ndarray) -> jnp.ndarray:
    """(..., N) token tile ids (-1 = none) -> (..., 34, N) int32 relation ids (REL_PAD for non-tile keys)."""
    t = jnp.asarray(tok_tile_id, jnp.int32)
    rel = jnp.take(jnp.asarray(REL_TABLE_NP), jnp.maximum(t, 0), axis=1)  # (34, ..., N)
    rel = jnp.moveaxis(rel, 0, -2)  # (..., 34, N)
    return jnp.where(t[..., None, :] >= 0, rel, REL_PAD)


def sym18_tok_tile_id(tok_tile_id: jnp.ndarray, sym_idx) -> jnp.ndarray:
    """Relabel token tile ids by group element ``sym_idx`` (forward map g); padding (-1) stays -1."""
    t = jnp.asarray(tok_tile_id, jnp.int32)
    g = jnp.asarray(SYM18_TILE_PERMS)[sym_idx]
    return jnp.where(t >= 0, jnp.take(g, jnp.maximum(t, 0), axis=-1), -1).astype(jnp.int32)


def fast_observe_river_tokens(state) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Public event tokens for ``state.current_player``. Zero hidden information.

    Reads ONLY ``round_state.action_history``, ``round_state.dora_indicators`` and ``current_player``.
    Returns ``(tok_feat (RIVER_TOKENS, RIVER_TOK_DIM) float32, tok_tile_id (RIVER_TOKENS,) int32,
    tok_valid (RIVER_TOKENS,) float32)``. Turn 0 (empty history) -> all padding, tok_valid.sum() == 0.
    """
    rs = state.round_state
    c_p = state.current_player.astype(jnp.int32)
    ah = rs.action_history.astype(jnp.int32)  # (3, L) [player, action/tile, tsumogiri]
    L = ah.shape[1]
    pos = jnp.arange(L, dtype=jnp.int32)
    a = ah[1]
    valid = ah[0] >= 0
    is_disc = valid & (ah[2] >= 0) & (a >= 0) & (a < NUM_TILE_TYPES + 3)
    is_riichi = valid & (ah[2] < 0) & (a == Action.RIICHI)
    is_open_call = valid & (ah[2] < 0) & (a >= Action.PON) & (a <= Action.CHI_R_RED)
    is_self_kan = valid & (ah[2] < 0) & (a >= 37) & (a < 71)
    is_call = is_open_call | is_self_kan
    is_ev = is_disc | is_riichi | is_call

    # tile of each event: discards -> the tile; open calls -> latest discard strictly before; self-kan -> a - 37
    raw_tile = jnp.where(is_disc, a, -1)  # red-aware
    last_disc_pos = jax.lax.cummax(jnp.where(is_disc, pos, -1))
    prev_disc_pos = jnp.concatenate([jnp.full((1,), -1, jnp.int32), last_disc_pos[:-1]])
    called_raw = jnp.where(prev_disc_pos >= 0, raw_tile[jnp.maximum(prev_disc_pos, 0)], -1)
    raw_tile = jnp.where(is_open_call, called_raw, jnp.where(is_self_kan, a - 37, raw_tile))
    tile = _fold_red(raw_tile)  # -1 stays -1
    tile = jnp.where(is_ev & (tile >= 0) & (tile < NUM_TILE_TYPES), tile, -1)
    red = (raw_tile >= NUM_TILE_TYPES) & (tile >= 0)

    rel = jnp.where(valid, (ah[0] - c_p) % NUM_PLAYERS, 0)
    kind = jnp.where(is_disc, EV_DISCARD, jnp.where(is_riichi, EV_RIICHI, EV_CALL))

    # riichi of each opponent (rel 1..3) at or before each position
    riichi_by = is_riichi[None, :] & (rel[None, :] == jnp.arange(1, NUM_PLAYERS)[:, None])  # (3, L)
    r_pos = jnp.where(riichi_by.any(1), jnp.argmax(riichi_by, axis=1), L)  # first RIICHI step (L = none)
    after_riichi = (pos[:, None] >= r_pos[None, :]).astype(jnp.float32)  # (L, 3)

    ind = rs.dora_indicators[:MAX_DORA_INDICATORS].astype(jnp.int32)
    dora_cnt = _onehot34(dora_indicator_to_dora(ind)).sum(0)  # (34,)
    is_dora = (jnp.take(dora_cnt, jnp.maximum(tile, 0)) > 0) & (tile >= 0)

    suited = (tile >= 0) & (tile < 27)
    wind = (tile >= 27) & (tile < 31)
    dragon = tile >= 31
    num_oh = jax.nn.one_hot(jnp.where(suited, tile % 9, -1), 9, dtype=jnp.float32)
    tkind_oh = jax.nn.one_hot(jnp.where(suited, 0, jnp.where(wind, 1, jnp.where(dragon, 2, -1))), 3, dtype=jnp.float32)
    wind_oh = jax.nn.one_hot(jnp.where(wind, tile - 27, -1), 4, dtype=jnp.float32)

    ordinal = jnp.cumsum(is_ev.astype(jnp.int32)) - 1  # (L,) 0-based among events
    n_ev = is_ev.sum().astype(jnp.int32)
    f = lambda x: jnp.asarray(x, jnp.float32)  # noqa: E731
    feat = jnp.concatenate(
        [
            jax.nn.one_hot(rel, NUM_PLAYERS, dtype=jnp.float32),
            jax.nn.one_hot(kind, 3, dtype=jnp.float32),
            f(is_disc & (ah[2] == 1))[:, None],
            num_oh,
            tkind_oh,
            wind_oh,
            f(red)[:, None],
            f(is_dora)[:, None],
            after_riichi,
            (f(ordinal) / RIVER_TOKENS)[:, None],
            (f(n_ev - 1 - ordinal) / RIVER_TOKENS)[:, None],
        ],
        axis=1,
    )  # (L, RIVER_TOK_DIM)

    # keep the last RIVER_TOKENS events, chronologically into slots 0..; everything else scatters out of range
    first_kept = jnp.maximum(n_ev - RIVER_TOKENS, 0)
    slot = jnp.where(is_ev & (ordinal >= first_kept), ordinal - first_kept, RIVER_TOKENS)
    tok_feat = jnp.zeros((RIVER_TOKENS, RIVER_TOK_DIM), jnp.float32).at[slot].set(feat, mode='drop')
    tok_tile_id = jnp.full((RIVER_TOKENS,), -1, jnp.int32).at[slot].set(tile, mode='drop')
    tok_valid = jnp.zeros((RIVER_TOKENS,), jnp.float32).at[slot].set(1.0, mode='drop')
    return tok_feat, tok_tile_id, tok_valid


# ---- lossless 3-byte packing of the river tokens (trainer --compact-river-tok) ----------------------------------------
# Every tok_feat row is a deterministic function of 24 bits (padding rows are all-zero with tile id -1 / valid 0):
#   byte 0 : rel seat (2 bits) | kind (2 bits; 3 = padding) << 2 | tsumogiri << 4 | red << 5 | dora << 6 | after_riichi[2] << 7
#   byte 1 : tile id + 1 (6 bits; 0 = non-tile event / padding)    | after_riichi[0] << 6 | after_riichi[1] << 7
#   byte 2 : event ordinal (0 .. action_history length - 1 <= 199)
# in-suit number / tile kind / wind one-hots are recomputed from the tile id; RT_AGE = n_events - 1 - ordinal with
# n_events = 1 + the newest (largest) kept ordinal. (RIVER_TOKENS, 3) uint8 = 288 B vs 96 * 31 f16 + 96 int8 + 96 bool
# = 6144 B per row. Unpacking reproduces fast_observe_river_tokens BIT-exactly (same ``f32(ordinal) / RIVER_TOKENS``
# expression; note x / 96 != x * (1 / 96) in f32 for some integers, so the expression form matters).
RIVER_TOK_PACK_DIM = 3
_PACK_PAD_KIND = 3


def pack_river_token_feats(tok_feat, tok_tile_id, tok_valid) -> jnp.ndarray:
    """(..., N, RIVER_TOK_DIM) tok_feat (any float dtype), (..., N) tile ids, (..., N) valid -> (..., N, 3) uint8.

    Pure re-encoding of an already computed ``fast_observe_river_tokens`` output (no state access): the trainer packs
    the bundle the actor just consumed. ``unpack_river_tokens`` inverts it exactly."""
    f = jnp.asarray(tok_feat).astype(jnp.float32)
    valid = jnp.asarray(tok_valid) > 0.5
    bit = lambda c: (f[..., c] > 0.5).astype(jnp.int32)  # noqa: E731
    rel = jnp.argmax(f[..., RT_REL_SEAT:RT_REL_SEAT + NUM_PLAYERS], axis=-1).astype(jnp.int32)
    kind = jnp.argmax(f[..., RT_KIND:RT_KIND + 3], axis=-1).astype(jnp.int32)
    ordinal = jnp.round(f[..., RT_TURN_POS] * RIVER_TOKENS).astype(jnp.int32)
    tid = jnp.asarray(tok_tile_id).astype(jnp.int32)
    b0 = (rel | (kind << 2) | (bit(RT_TSUMOGIRI) << 4) | (bit(RT_RED) << 5) | (bit(RT_DORA) << 6)
          | (bit(RT_AFTER_RIICHI + 2) << 7))
    b1 = (jnp.clip(tid + 1, 0, 63) | (bit(RT_AFTER_RIICHI) << 6) | (bit(RT_AFTER_RIICHI + 1) << 7))
    b0 = jnp.where(valid, b0, _PACK_PAD_KIND << 2)
    b1 = jnp.where(valid, b1, 0)
    b2 = jnp.where(valid, jnp.clip(ordinal, 0, 255), 0)
    return jnp.stack([b0, b1, b2], axis=-1).astype(jnp.uint8)


def pack_river_tokens(state) -> jnp.ndarray:
    """(RIVER_TOKENS, RIVER_TOK_PACK_DIM) uint8 lossless packing of ``fast_observe_river_tokens(state)``."""
    L = state.round_state.action_history.shape[-1]
    assert L <= 256, f'event ordinals must fit uint8 (action_history length {L})'
    return pack_river_token_feats(*fast_observe_river_tokens(state))


def unpack_river_tokens(packed) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """(..., N, 3) uint8 -> (tok_feat (..., N, RIVER_TOK_DIM) f32, tok_tile_id (..., N) int32, tok_valid (..., N) f32),
    bit-identical to ``fast_observe_river_tokens`` for packings of its outputs."""
    p = jnp.asarray(packed).astype(jnp.int32)
    b0, b1, b2 = p[..., 0], p[..., 1], p[..., 2]
    kind_raw = (b0 >> 2) & 3
    valid = kind_raw != _PACK_PAD_KIND
    rel = jnp.where(valid, b0 & 3, -1)
    kind = jnp.where(valid, kind_raw, -1)
    tile = jnp.where(valid, (b1 & 63) - 1, -1)
    ordinal = jnp.where(valid, b2, 0)
    n_ev = jnp.max(jnp.where(valid, ordinal, -1), axis=-1, keepdims=True) + 1
    age = n_ev - 1 - ordinal

    suited = (tile >= 0) & (tile < 27)
    wind = (tile >= 27) & (tile < 31)
    dragon = tile >= 31
    num_oh = jax.nn.one_hot(jnp.where(suited, tile % 9, -1), 9, dtype=jnp.float32)
    tkind_oh = jax.nn.one_hot(jnp.where(suited, 0, jnp.where(wind, 1, jnp.where(dragon, 2, -1))), 3, dtype=jnp.float32)
    wind_oh = jax.nn.one_hot(jnp.where(wind, tile - 27, -1), 4, dtype=jnp.float32)
    f = lambda x: jnp.asarray(x, jnp.float32)  # noqa: E731
    vb = lambda x: f(valid & (x != 0))[..., None]  # noqa: E731
    zero = jnp.zeros((), jnp.float32)
    feat = jnp.concatenate(
        [
            jax.nn.one_hot(rel, NUM_PLAYERS, dtype=jnp.float32),
            jax.nn.one_hot(kind, 3, dtype=jnp.float32),
            vb((b0 >> 4) & 1),
            num_oh,
            tkind_oh,
            wind_oh,
            vb((b0 >> 5) & 1),
            vb((b0 >> 6) & 1),
            vb((b1 >> 6) & 1),
            vb((b1 >> 7) & 1),
            vb((b0 >> 7) & 1),
            jnp.where(valid, f(ordinal) / RIVER_TOKENS, zero)[..., None],
            jnp.where(valid, f(age) / RIVER_TOKENS, zero)[..., None],
        ],
        axis=-1,
    )
    return feat, tile.astype(jnp.int32), f(valid)


# ======================================================================================
# 9. v4 additions: open-hand yaku readiness + hand value (glob only, 8 dims)
#    (everything above is unchanged; v1 / v2 / v3 callers keep their layouts)
# ======================================================================================
# tile_feat v4 == tile_feat v3 (42 channels, bit-identical); glob_feat v4 = v3 dims 0..43 + the 8 below.
# Every new dim is a sum / max / threshold over tile CLASSES that the 18x group maps onto themselves
# (all dragons, the fixed seat / prevalent winds, the 3 suits as a set, terminals+honors, simples, the
# revealed-dora multiset which relabels together with the indicators, red fives), so each is EXACTLY
# 18x-invariant. Sources: own concealed hand / hand_with_red, own melds (public), own seat wind, round,
# dora_indicators (public) -- no opponent hand, can_win, fan, deck or ura-dora.
GC_YAKUHAI_PAIR = 44  # 1 if own hand + melds hold >= 2 of a dragon / own seat wind / prevalent wind
GC_YAKUHAI_TRIPLET = 45  # same with >= 3 (concealed triplet or pon / kan)
GC_TANYAO_VALID = 46  # 1 if own hand + melds contain no terminal / honor
GC_NON_TANYAO_FRAC = 47  # (# terminal + honor tiles in own hand + melds) / 14
GC_MAX_HONITSU_FRAC = 48  # max_suit (suit + honor tiles) / 14
GC_MAX_CHINITSU_FRAC = 49  # max_suit (suit tiles) / 14
GC_PAIR_TRIPLET_SCORE = 50  # (# types with >= 2 in own concealed hand + # own pon/kan melds) / 5, clipped to 1.5
GC_OWN_DORA = 51  # (dora tiles in own hand + melds, multiplicity per indicator, + own red fives) / 8
FAST_TILE_CHANNELS_V4 = FAST_TILE_CHANNELS_V3  # 42
FAST_GLOB_DIM_V4 = 52
YAKU_TILE_NORM = 14.0
PAIR_TRIPLET_NORM = 5.0
PAIR_TRIPLET_CLIP = 1.5
OWN_DORA_NORM = 8.0

_YAOCHU_MASK = np.zeros(NUM_TILE_TYPES, np.float32)
_YAOCHU_MASK[_THIRTEEN_ORPHAN_IDX] = 1.0  # 1/9 of each suit + all honors
_SUIT3_ONEHOT = np.eye(4, dtype=np.float32)[_TILE_SUIT][:, :3]  # (34, 3) m/p/s membership (honors all-zero)
_HONOR_MASK = (_TILE_SUIT == 3).astype(np.float32)


def open_yaku_features(state) -> jnp.ndarray:
    """(8,) float32 v4 glob extension for ``state.current_player`` (layout GC_YAKUHAI_PAIR..GC_OWN_DORA)."""
    rs = state.round_state
    pl = state.players
    c_p = state.current_player.astype(jnp.int32)
    hand = pl.hand[c_p].astype(jnp.float32)  # (34,) concealed, red folded in
    own_melds = pl.melds[c_p]  # (N_MELD,) uint16, public
    meld_cnt = _meld_tile_counts(own_melds).sum(0)  # (34,)
    own = hand + meld_cnt  # every tile the player holds or has melded (kan = 4)

    seat_wind = 27 + rs.seat_wind[c_p].astype(jnp.int32)
    prevalent = 27 + (rs.round.astype(jnp.int32) // 4) % 4
    yaku_mask = (jnp.arange(NUM_TILE_TYPES) >= 31) | (jnp.arange(NUM_TILE_TYPES) == seat_wind) | (
        jnp.arange(NUM_TILE_TYPES) == prevalent)
    yaku_cnt = jnp.where(yaku_mask, own, 0.0)

    yaochu = own @ jnp.asarray(_YAOCHU_MASK)
    suit_cnt = own @ jnp.asarray(_SUIT3_ONEHOT)  # (3,)
    honor_cnt = own @ jnp.asarray(_HONOR_MASK)

    valid = own_melds != EMPTY_MELD
    n_pon_kan = (valid & ~Meld.is_chi(own_melds)).sum().astype(jnp.float32)
    pair_triplet = jnp.minimum(((hand >= 2).sum().astype(jnp.float32) + n_pon_kan) / PAIR_TRIPLET_NORM, PAIR_TRIPLET_CLIP)

    ind = rs.dora_indicators[:MAX_DORA_INDICATORS].astype(jnp.int32)
    dora_cnt = _onehot34(dora_indicator_to_dora(ind)).sum(0)  # (34,) multiplicity per revealed indicator
    red_hand = (pl.hand_with_red[c_p, NUM_TILE_TYPES:] > 0).sum()
    red_meld = (Meld.contains_red(own_melds).astype(bool) & valid).sum()
    own_dora = own @ dora_cnt + (red_hand + red_meld).astype(jnp.float32)

    f32 = lambda x: jnp.asarray(x, jnp.float32)  # noqa: E731
    return jnp.stack([
        f32((yaku_cnt >= 2).any()),
        f32((yaku_cnt >= 3).any()),
        f32(yaochu == 0),
        yaochu / YAKU_TILE_NORM,
        jnp.max(suit_cnt + honor_cnt) / YAKU_TILE_NORM,
        jnp.max(suit_cnt) / YAKU_TILE_NORM,
        pair_triplet,
        own_dora / OWN_DORA_NORM,
    ]).astype(jnp.float32)


def fast_observe_v4(state, shanten_cache) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """``fast_observe_v3`` + 8 open-yaku / hand-value glob dims. Still public / leak-free.

    Returns ``(tile_feat (34, FAST_TILE_CHANNELS_V4), glob_feat (FAST_GLOB_DIM_V4,))`` float32;
    ``tile_feat`` and ``glob_feat[:44]`` are bit-identical to ``fast_observe_v3``.
    """
    tile_feat, glob_feat = fast_observe_v3(state, shanten_cache)
    return tile_feat, jnp.concatenate([glob_feat, open_yaku_features(state)]).astype(jnp.float32)


# ======================================================================================
# 10. v5 additions: exact tenpai wait quality, non-riichi yaku / call-yaku confirmation,
#     and rank/4th-place distance (glob only, +8 dims -> 60 dims; strictly 18x-invariant)
# ======================================================================================
GC_IS_TENPAI = 52
GC_TENPAI_LIVE_WAITS = 53
GC_GOOD_WAIT = 54
GC_BAD_WAIT = 55
GC_HAS_NONRIICHI_YAKU = 56
GC_CALL_CONFIRMS_YAKU = 57
GC_OWN_RANK_NORM = 58
GC_SCORE_GAP_4TH = 59
FAST_TILE_CHANNELS_V5 = FAST_TILE_CHANNELS_V4  # 42
FAST_GLOB_DIM_V5 = 60


def _v5_extra_features(state, tile_feat: jnp.ndarray, gf4: jnp.ndarray) -> jnp.ndarray:
    """(8,) float32 v5 glob extension for ``state.current_player``."""
    rs = state.round_state
    pl = state.players
    c_p = state.current_player.astype(jnp.int32)
    f32 = lambda x: jnp.asarray(x, jnp.float32)  # noqa: E731

    cur_sh = jnp.round(gf4[GC_CUR_SHANTEN] * 8.0)  # exact integer shanten
    is_tenpai = cur_sh <= 0.0
    # Max live wait count among min-shanten legal discards (TC_UKEIRE is raw_ukeire / 32.0)
    live_waits = jnp.where(
        is_tenpai,
        jnp.max(tile_feat[:, TC_UKEIRE] * tile_feat[:, TC_MIN_SHANTEN_DISCARD]) * UKEIRE_NORM,
        0.0,
    )
    good_wait = is_tenpai & (live_waits >= 6.0)
    bad_wait = is_tenpai & (live_waits <= 4.0)

    # Non-riichi yaku indicator (yakuhai triplet, pure tanyao, pure honitsu/chinitsu, or chiitoi >=6 pairs)
    hand = pl.hand[c_p].astype(jnp.float32)
    n_pairs = (hand >= 2.0).sum()
    has_yaku = (
        (gf4[GC_YAKUHAI_TRIPLET] > 0.5)
        | (gf4[GC_TANYAO_VALID] > 0.5)
        | (gf4[GC_MAX_HONITSU_FRAC] >= 0.999)
        | (n_pairs >= 6)
    )

    # Call-node yaku confirmation: on call nodes, does calling target confirm yakuhai or keep pure tanyao?
    has_target = gf4[GC_HAS_TARGET] > 0.5
    tgt = _fold_red(rs.target.astype(jnp.int32))
    tgt_safe = jnp.clip(tgt, 0, NUM_TILE_TYPES - 1)
    seat_wind = 27 + rs.seat_wind[c_p].astype(jnp.int32)
    prevalent = 27 + (rs.round.astype(jnp.int32) // 4) % 4
    tgt_is_yakuhai = (tgt >= 31) | (tgt == seat_wind) | (tgt == prevalent)
    tgt_completes_yakuhai = tgt_is_yakuhai & (hand[tgt_safe] >= 2.0)
    tgt_is_simple = jnp.asarray(_YAOCHU_MASK)[tgt_safe] < 0.5
    call_confirms_yaku = has_target & (
        (gf4[GC_YAKUHAI_TRIPLET] > 0.5)
        | tgt_completes_yakuhai
        | ((gf4[GC_TANYAO_VALID] > 0.5) & tgt_is_simple)
    )

    # Rank and distance to 4th place (100% public scores)
    scores = rs.score.astype(jnp.float32)  # (4,) in units of 100 pts
    own_sc = scores[c_p]
    n_ahead = (scores > own_sc).sum().astype(jnp.float32)
    rank_norm = n_ahead / 3.0
    gap_4th = jnp.clip((own_sc - jnp.min(scores)) / 200.0, 0.0, 2.0)

    return jnp.stack([
        f32(is_tenpai),
        jnp.clip(live_waits / 12.0, 0.0, 2.0),
        f32(good_wait),
        f32(bad_wait),
        f32(has_yaku),
        f32(call_confirms_yaku),
        rank_norm,
        gap_4th,
    ]).astype(jnp.float32)


def fast_observe_v5(state, shanten_cache) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """``fast_observe_v4`` + 8 strictly 18x-invariant rule features for riichi/dama/call/rank decisions."""
    tile_feat, gf4 = fast_observe_v4(state, shanten_cache)
    return tile_feat, jnp.concatenate([gf4, _v5_extra_features(state, tile_feat, gf4)]).astype(jnp.float32)


# ======================================================================================
# 11. v6 additions: call-node shanten change (glob only, +8 dims -> 68 dims; strictly 18x-invariant)
# ======================================================================================
# tile_feat v6 == tile_feat v5 (42 channels); glob_feat v6 = v5 dims 0..59 + call_shanten.call_shanten_features:
# for kinds [PON, CHI_L, CHI_M, CHI_R] (red variants folded in), legal & "best post-call kuikae-legal discard
# lowers shanten" and legal & "... reaches tenpai". Reads only the own concealed hand, the public target and
# the legal mask. v1..v5 above are unchanged.
GC_PON_ADV = 60
GC_CHIL_ADV = 61
GC_CHIM_ADV = 62
GC_CHIR_ADV = 63
GC_PON_TENPAI = 64
GC_CHIL_TENPAI = 65
GC_CHIM_TENPAI = 66
GC_CHIR_TENPAI = 67
FAST_TILE_CHANNELS_V6 = FAST_TILE_CHANNELS_V5  # 42
FAST_GLOB_DIM_V6 = 68


def fast_observe_v6(state, shanten_cache) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """``fast_observe_v5`` + 8 call-shanten glob dims; ``tile_feat`` and ``glob_feat[:60]`` are bit-identical to v5."""
    from call_shanten import call_shanten_features  # lazy: call_shanten imports this module

    tile_feat, gf5 = fast_observe_v5(state, shanten_cache)
    return tile_feat, jnp.concatenate([gf5, call_shanten_features(state, shanten_cache)]).astype(jnp.float32)


def fast_observe_v6_with_cs(state, shanten_cache):
    """``fast_observe_v6`` (bit-identical outputs) that also returns the ``call_shanten_table`` it computed,
    ``(tile_feat, glob_feat, (cur_sh, after_sh, legal))``, so a caller (trainer call-shanten guard / telemetry)
    can reuse the table instead of recomputing it. Public information only (same as v6)."""
    from call_shanten import call_shanten_features_from_table, call_shanten_table

    tile_feat, gf5 = fast_observe_v5(state, shanten_cache)
    cs = call_shanten_table(state, shanten_cache)
    return tile_feat, jnp.concatenate([gf5, call_shanten_features_from_table(*cs)]).astype(jnp.float32), cs


# ======================================================================================
# 12. v7 additions: explicit 18x-equivariant per-tile identity / role / wait-shape (63 ch)
#     and post-call yaku / yakuhai-pair glob context (76 dims); strictly public & leak-free.
# ======================================================================================
TC_IN_SUIT_NUM = 42  # 42..50: 9-dim one-hot rank 1..9 for suited tiles, 0 for honors
TC_IS_SUITED = 51
TC_IS_WIND = 52
TC_IS_DRAGON = 53
TC_IS_SEAT_WIND = 54
TC_IS_PREVALENT_WIND = 55
TC_YAKUHAI_MULT = 56  # 1.0 double wind, 0.5 single seat/prev wind or dragon (C3 invariant), 0.0 else
TC_IS_TERMINAL_19 = 57
TC_N_IMPROVE_TYPES = 58  # legal discard: # distinct LIVE improving types / 34 (rem > 0)
TC_AFTER_IS_TENPAI = 59  # legal discard & after == 0
TC_AFTER_IS_FURITEN = 60  # legal discard & after == 0 & discard furiten
TC_AFTER_HAS_YAKU = 61  # legal discard & after == 0 & (concealed or guaranteed open yaku)
TC_AFTER_IS_GOOD_WAIT = 62  # legal discard & after == 0 & ukeire >= 6 & ~furiten & has_yaku
FAST_TILE_CHANNELS_V7 = 63

GC_PON_YAKU_OK = 68
GC_CHI_YAKU_OK = 69
GC_CALL_TO_YAKU_TENPAI = 70
GC_CALL_TO_NOYAKU_TENPAI = 71
GC_PON_BREAKS_TANYAO = 72
GC_BEST_CALL_AFTER_SH = 73
GC_N_LIVE_YAKUHAI_PAIRS = 74
GC_CALL_USES_RED5 = 75
FAST_GLOB_DIM_V7 = 76

_IN_SUIT_NUM_NP = np.zeros((NUM_TILE_TYPES, 9), np.float32)
for _t in range(27):
    _IN_SUIT_NUM_NP[_t, _t % 9] = 1.0
_IS_SUITED_NP = (np.arange(NUM_TILE_TYPES) < 27).astype(np.float32)
_IS_WIND_NP = ((np.arange(NUM_TILE_TYPES) >= 27) & (np.arange(NUM_TILE_TYPES) < 31)).astype(np.float32)
_IS_DRAGON_NP = (np.arange(NUM_TILE_TYPES) >= 31).astype(np.float32)
_IS_TERM19_NP = np.array([1.0 if (t < 27 and t % 9 in (0, 8)) else 0.0 for t in range(NUM_TILE_TYPES)], np.float32)
# (34, 3): [u, s] is True iff u is a suited tile belonging to a suit DIFFERENT from s
_OTHER_SUIT_MASK_NP = (1.0 - _SUIT3_ONEHOT) * _IS_SUITED_NP[:, None]


def apply_drop_greedy_ukeire(tile_feat: jnp.ndarray) -> jnp.ndarray:
    """Zero out TC_UKEIRE (40) & TC_MAX_UKEIRE_MIN_SHANTEN (41) for B1 greedy-ukeire ablation."""
    return tile_feat.at[..., TC_UKEIRE:TC_MAX_UKEIRE_MIN_SHANTEN + 1].set(0.0)


def fast_observe_v7(state, shanten_cache) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """``fast_observe_v6`` prefix (bit-identical) + 21 tile channels (63) + 8 call/yakuhai glob dims (76).

    Computes the 34x34 shanten table and the call-shanten table only ONCE. Purely public, 18x equivariant.
    """
    tile_v7, glob_v7, _ = fast_observe_v7_with_cs(state, shanten_cache)
    return tile_v7, glob_v7


def fast_observe_v7_with_cs(state, shanten_cache):
    """``fast_observe_v7`` body: ``(tile_v7, glob_v7, (cur_sh, after_sh, legal))`` where the last item is the
    ``call_shanten.call_shanten_table`` output already computed for the v6 / v7 call glob dims (returned so the
    trainer's call-shanten guard / telemetry can reuse it; bit-identical to recomputing it)."""
    from call_shanten import call_shanten_features_from_table, call_shanten_table

    tf3, gf3, after, ukeire, improves, rem, legal = _fast_observe_v3_core(state, shanten_cache)
    gf4 = jnp.concatenate([gf3, open_yaku_features(state)]).astype(jnp.float32)
    gf5 = jnp.concatenate([gf4, _v5_extra_features(state, tf3, gf4)]).astype(jnp.float32)
    cur_c, after_c, legal_c = call_shanten_table(state, shanten_cache)
    gf6 = jnp.concatenate([gf5, call_shanten_features_from_table(cur_c, after_c, legal_c)]).astype(jnp.float32)

    rs = state.round_state
    pl = state.players
    c_p = state.current_player.astype(jnp.int32)
    hand = pl.hand[c_p].astype(jnp.int32)
    f32 = lambda x: jnp.asarray(x, jnp.float32)  # noqa: E731

    tidx = jnp.arange(NUM_TILE_TYPES, dtype=jnp.int32)
    seat_wind = 27 + rs.seat_wind[c_p].astype(jnp.int32)
    prevalent = 27 + (rs.round.astype(jnp.int32) // 4) % 4
    is_sw = tidx == seat_wind
    is_pw = tidx == prevalent
    is_yak = (tidx >= 31) | is_sw | is_pw
    yak_mult = jnp.where(is_sw & is_pw, 1.0, jnp.where(is_yak, 0.5, 0.0)).astype(jnp.float32)

    # F1: live improving types (rem > 0) / 34
    live_improves = improves & (rem[None, :] > 0.0)
    n_improve_types = jnp.where(legal, live_improves.sum(1).astype(jnp.float32) / 34.0, 0.0)

    # F2: exact tenpai furiten & guaranteed open-yaku checks
    after_tenpai = legal & (after == 0)
    ah = rs.action_history.astype(jnp.int32)
    own_disc_ah = (ah[0] == c_p) & (ah[2] >= 0)
    own_disc34 = _onehot34(jnp.where(own_disc_ah, _fold_red(ah[1]), -1)).sum(0) > 0
    after_furiten = after_tenpai & (improves & own_disc34[None, :]).any(axis=1)

    own_melds = pl.melds[c_p]
    meld_sum = _meld_tile_counts(own_melds).sum(0)  # (34,) float32
    is_conc = pl.is_hand_concealed[c_p].astype(bool)
    yaochu_b = jnp.asarray(_YAOCHU_MASK) > 0.5
    other_suit_b = jnp.asarray(_OTHER_SUIT_MASK_NP) > 0.5  # (34, 3)

    has_yak_meld = ((meld_sum >= 3.0) & is_yak).any()
    melds_all_simple = (meld_sum @ jnp.asarray(_YAOCHU_MASK)) == 0.0
    melds_all_pon = (~(Meld.is_chi(own_melds) & (own_melds != EMPTY_MELD))).all()
    meld_suits = (meld_sum @ jnp.asarray(_SUIT3_ONEHOT)) > 0.0  # (3,)
    meld_only_suit_s = (meld_suits.astype(jnp.int32).sum() - meld_suits.astype(jnp.int32)) == 0  # (3,)

    hand_after = jnp.maximum(hand[None, :] - jnp.eye(NUM_TILE_TYPES, dtype=jnp.int32), 0)  # (34, 34)
    has_any_wait = improves.any(axis=1)
    yak_triplet_after = ((hand_after >= 3) & is_yak[None, :]).any(axis=1)
    tanyao_ok = (
        melds_all_simple
        & (~((hand_after > 0) & yaochu_b[None, :]).any(axis=1))
        & (~(improves & yaochu_b[None, :]).any(axis=1))
        & has_any_wait
    )
    honitsu_ok = (
        meld_only_suit_s[None, :]
        & ((hand_after.astype(jnp.float32) @ jnp.asarray(_OTHER_SUIT_MASK_NP)) == 0.0)
        & ((improves.astype(jnp.float32) @ jnp.asarray(_OTHER_SUIT_MASK_NP)) == 0.0)
    ).any(axis=1) & has_any_wait
    n_single = (hand_after == 1).sum(axis=1)
    n_pair = (hand_after == 2).sum(axis=1)
    n_four = (hand_after == 4).sum(axis=1)
    toitoi_ok = melds_all_pon & (n_four == 0) & (((n_single == 1) & (n_pair == 0)) | ((n_single == 0) & (n_pair == 2)))

    after_has_yaku = after_tenpai & (is_conc | has_yak_meld | yak_triplet_after | tanyao_ok | honitsu_ok | toitoi_ok)
    after_good_wait = after_tenpai & (ukeire >= 6.0) & (~after_furiten) & after_has_yaku

    tile_extra = jnp.concatenate(
        [
            jnp.asarray(_IN_SUIT_NUM_NP),
            jnp.asarray(_IS_SUITED_NP)[:, None],
            jnp.asarray(_IS_WIND_NP)[:, None],
            jnp.asarray(_IS_DRAGON_NP)[:, None],
            f32(is_sw)[:, None],
            f32(is_pw)[:, None],
            yak_mult[:, None],
            jnp.asarray(_IS_TERM19_NP)[:, None],
            n_improve_types[:, None],
            f32(after_tenpai)[:, None],
            f32(after_furiten)[:, None],
            f32(after_has_yaku)[:, None],
            f32(after_good_wait)[:, None],
        ],
        axis=1,
    ).astype(jnp.float32)
    tile_v7 = jnp.concatenate([tf3, tile_extra], axis=1).astype(jnp.float32)

    # F5: 8 call-context & yakuhai-pair glob dims (zero extra shanten gathers)
    tgt = _fold_red(rs.target.astype(jnp.int32))
    tgt_safe = jnp.clip(tgt, 0, NUM_TILE_TYPES - 1)
    # _onehot34 returns zeros for out-of-range (< 0 or >= 34) indices, so guard within-suit shifts explicitly
    valid_chi_l = (tgt >= 0) & (tgt < 27) & ((tgt % 9) <= 6)
    valid_chi_m = (tgt >= 0) & (tgt < 27) & ((tgt % 9) >= 1) & ((tgt % 9) <= 7)
    valid_chi_r = (tgt >= 0) & (tgt < 27) & ((tgt % 9) >= 2)
    cons4 = jnp.stack([
        2.0 * _onehot34(tgt),
        jnp.where(valid_chi_l, _onehot34(tgt + 1) + _onehot34(tgt + 2), 0.0),
        jnp.where(valid_chi_m, _onehot34(tgt - 1) + _onehot34(tgt + 1), 0.0),
        jnp.where(valid_chi_r, _onehot34(tgt - 2) + _onehot34(tgt - 1), 0.0),
    ])  # (4, 34) [PON, CHI_L, CHI_M, CHI_R]
    added4 = cons4 + _onehot34(tgt)[None, :]
    hand_f = hand.astype(jnp.float32)
    hand_pc = jnp.maximum(hand_f[None, :] - cons4, 0.0)
    own_pc = hand_pc + meld_sum[None, :] + added4

    yak_after = ((own_pc >= 3.0) & is_yak[None, :]).any(axis=1)
    yak_pair_after = ((hand_pc >= 2.0) & is_yak[None, :]).any(axis=1)
    yaochu_pc = hand_pc @ jnp.asarray(_YAOCHU_MASK)
    meld_call_simple = melds_all_simple & ((added4 @ jnp.asarray(_YAOCHU_MASK)) == 0.0)
    tanyao_plaus = meld_call_simple & (yaochu_pc <= 2.0)
    tanyao_strict = meld_call_simple & (yaochu_pc <= 1.0)
    call_other_suit = ((meld_sum[None, :] + added4) @ jnp.asarray(_OTHER_SUIT_MASK_NP)) == 0.0  # (4, 3)
    hand_other_suit = hand_pc @ jnp.asarray(_OTHER_SUIT_MASK_NP)  # (4, 3)
    honitsu_plaus = (call_other_suit & (hand_other_suit <= 2.0)).any(axis=1)
    honitsu_strict = (call_other_suit & (hand_other_suit <= 1.0)).any(axis=1)
    n_melds_now = (own_melds != EMPTY_MELD).sum()
    toitoi_plaus = (
        jnp.array([True, False, False, False])
        & melds_all_pon
        & (((hand_pc >= 2.0).sum(axis=1) + n_melds_now + 1) >= 3)
    )
    yaku_plaus_4 = yak_after | yak_pair_after | tanyao_plaus | honitsu_plaus | toitoi_plaus
    yaku_strict_4 = yak_after | tanyao_strict | honitsu_strict

    mask = state.legal_action_mask
    legal4 = legal_c[:4]
    after4 = after_c[:4]
    call_glob = jnp.stack([
        f32(legal4[0] & yaku_plaus_4[0]),
        f32((legal4[1:] & yaku_plaus_4[1:]).any()),
        f32((legal4 & (after4 <= 0) & yaku_strict_4).any()),
        f32((legal4 & (after4 <= 0) & (~yaku_strict_4)).any()),
        f32(legal4[0] & melds_all_simple & ((hand_f @ jnp.asarray(_YAOCHU_MASK)) <= 1.0) & yaochu_b[tgt_safe]),
        jnp.where(
            legal4.any(),
            jnp.clip((jnp.min(jnp.where(legal4, after4, _INT_BIG)).astype(jnp.float32) + 1.0) / SHANTEN_NORM, 0.0, 1.5),
            0.0,
        ),
        ((hand == 2) & is_yak & (rem > 0)).sum().astype(jnp.float32) / 4.0,
        f32(mask[Action.PON_RED] | mask[Action.CHI_L_RED] | mask[Action.CHI_M_RED] | mask[Action.CHI_R_RED]),
    ]).astype(jnp.float32)
    return tile_v7, jnp.concatenate([gf6, call_glob]).astype(jnp.float32), (cur_c, after_c, legal_c)
