"""v7_oracle: OMNISCIENT / PERFECT-INFORMATION observation for an isolated cheat-model RL experiment.

!!! HIDDEN INFORMATION -- NEVER FEED THIS TO A POLICY THAT FACES REAL OPPONENTS !!!

``fast_observe_oracle_v7(state, sc)`` = ``fast_observe_v7(state, sc)`` (bit-identical prefix: tile[:, :63],
glob[:76]) + the omniscient channels below. A checkpoint trained on it is tagged with
``actor_p['oracle_omniscient_marker']`` (``ORACLE_MARKER_KEY``) and every consumer refuses it unless it is an
oracle-aware Mahjax-internal path:

  - phase2d_arm_bplusplus_v2.py   : ``--obs-version v7_oracle`` only (cross-resume oracle <-> fair raises ValueError;
                                     fair runs refuse oracle champion / anchor / Arm-B checkpoints).
  - eval_ladder_mahjax.py         : refuses (``policy_fn_for`` default ``allow_oracle=False``).
  - eval_vs_mortal_libriichi.py   : ALWAYS refuses (mjai / libriichi never exposes opponents' hands, the wall or
                                     ura-dora, so the oracle features cannot be computed there).
  - riichilab_bot.py              : unconditionally refuses.

Omniscient ASYMMETRIC critic (phase2d ``--use-omniscient-critic``, fair runs only): the extra channels alone
(``fast_observe_oracle_critic_extra`` -> (34, 23), (26,)) feed ONLY the training-time critic; the actor stays on the
public obs and its checkpoint carries no oracle marker (centralised training, decentralised execution).

Wall semantics (mahjax 0.3.3, ``mahjong_4p/constants.py`` + ``common/logic.py``; verified against real
``env.step()`` trajectories in test_oracle_omniscient.py):
  - ``deck[next_deck_ix]`` is the NEXT live-wall tile; each live draw takes it and decrements ``next_deck_ix``.
    The live wall is ``deck[last_deck_ix .. next_deck_ix]`` (inclusive; ``last_deck_ix`` advances by one per kan).
  - Rinshan tiles come from the dead wall (``deck[10 + n_kan_total]``) and never consume a live tile, so a kan
    does not change the live draw ORDER, it only shortens the live wall from the haitei end.
  - Next live drawer, assuming nobody calls: at a discard node (current player holds 14 tiles, also after
    pon / chi / riichi / kan), ``current_player + 1``; at a call / ron / chankan node (the discarder or kanner
    is ``last_player``), ``last_player + 1`` once everybody passes. Slot ``j`` (0-based) of the live wall goes to
    seat ``drawer0 + j (mod 4)``.  A pon / chi / open kan shifts the seat assignment (the tiles stay in order).
  - k-th dora indicator = ``deck[9 - 2k]``, its ura = ``deck[8 - 2k]`` (k = 0..4); revealed are
    ``k <= n_kan_doras``.

Tile channels appended at 63 (rows = tile TYPE 0..33; red fives 34/35/36 fold to 4/13/22 and only add red
flags on those three rows, which the 18x group permutes among themselves -> exact equivariance):
  63..65  TC_ORC_OPP_HAND        opponent concealed counts / 4 (right, across, left of current_player)
  66..68  TC_ORC_OPP_RED         opponent holds the red five of this suit (rows 4/13/22 only)
  69..71  TC_ORC_OPP_CAN_WIN     opponent wait table (players.can_win; exact for opponents, see fast_observe_privileged)
  72      TC_ORC_LIVE_WALL       live-wall counts / 4 (deck[last_deck_ix .. next_deck_ix])
  73      TC_ORC_LIVE_RED        red five of this suit is still in the live wall (rows 4/13/22 only)
  74..77  TC_ORC_NEXT_DRAW       one-hot of the NEXT live tile each seat will draw (own, right, across, left)
  78..81  TC_ORC_LATER_DRAW      sum_{c=1..3} 0.5^c * one-hot(tile the seat draws in its (c+1)-th upcoming draw)
  82      TC_ORC_URA_ACTIVE      ura-dora (dora TYPE, not indicator) count of the currently revealed ura indicators
  83      TC_ORC_KAN_DORA_FUTURE dora TYPE count of the NOT yet revealed kan-dora indicators (k = n_kan_doras+1..4)
  84      TC_ORC_KAN_URA_FUTURE  same for their ura indicators
  85      TC_ORC_NEXT_RINSHAN    one-hot of the next rinshan (kan replacement) tile (0 after the 4th kan)
Glob dims appended at 76 (all 18x invariant):
  76..78  GC_ORC_OPP_TENPAI      opponent can_win.any()
  79..84  GC_ORC_OPP_FAN         players.fan / 13 [CURRENT_TILE, NEXT_DRAW] per opponent (right, across, left)
  85..88  GC_ORC_NEXT_DRAWER     one-hot relative seat of the next live drawer
  89..92  GC_ORC_DRAWS_LEFT      live draws each relative seat still gets if nobody calls / 18
  93..95  GC_ORC_OPP_TSUMO_SOON  max_{c=0..3} 0.5^c * [opponent's (c+1)-th upcoming draw is in its wait table]
  96      GC_ORC_OWN_URA         ura-dora multiplicity in own hand + melds / 8
  97      GC_ORC_OWN_DRAW_DORA   (dora + ura multiplicity + red) over own next 4 live draws / 4
  98      GC_ORC_LIVE_RED_CNT    red fives in the live wall / 3
  99..101 GC_ORC_OPP_RED_CNT     red fives in each opponent's concealed hand / 3
"""
from __future__ import annotations

from typing import Tuple

import jax
import jax.numpy as jnp

from fast_mahjax import (
    FAST_GLOB_DIM_V7,
    FAST_TILE_CHANNELS_V7,
    MAX_DORA_INDICATORS,
    NUM_PLAYERS,
    NUM_TILE_TYPES,
    SYM18_TILE_INV,
    Action,
    _fold_red,
    _meld_tile_counts,
    _onehot34,
    dora_indicator_to_dora,
    fast_observe_v7,
    fast_observe_v7_with_cs,
)

ORACLE_MARKER_KEY = 'oracle_omniscient_marker'
ORACLE_OBS_VERSION = 'v7_oracle'

# mahjax 0.3.3 mahjong_4p wall layout (constants.py)
RINSHAN_IX = 10
FIRST_DORA_INDICATOR_IX = 9
MAX_KANS = 4

N_DRAW_CYCLES = 4  # cycle 0 (next draw) + 3 later cycles
N_DRAW_SLOTS = N_DRAW_CYCLES * NUM_PLAYERS  # 16 upcoming live tiles
LATER_DRAW_WEIGHTS = (0.5, 0.25, 0.125)  # cycles 1..3
DRAWS_LEFT_NORM = 18.0
FAN_NORM = 13.0
OWN_URA_NORM = 8.0
RED_TILE_ROWS = (4, 13, 22)  # == mahjax RED_FIVE_TILE_TYPES

TC_ORC_OPP_HAND = FAST_TILE_CHANNELS_V7  # 63
TC_ORC_OPP_RED = TC_ORC_OPP_HAND + 3  # 66
TC_ORC_OPP_CAN_WIN = TC_ORC_OPP_RED + 3  # 69
TC_ORC_LIVE_WALL = TC_ORC_OPP_CAN_WIN + 3  # 72
TC_ORC_LIVE_RED = TC_ORC_LIVE_WALL + 1  # 73
TC_ORC_NEXT_DRAW = TC_ORC_LIVE_RED + 1  # 74
TC_ORC_LATER_DRAW = TC_ORC_NEXT_DRAW + 4  # 78
TC_ORC_URA_ACTIVE = TC_ORC_LATER_DRAW + 4  # 82
TC_ORC_KAN_DORA_FUTURE = TC_ORC_URA_ACTIVE + 1  # 83
TC_ORC_KAN_URA_FUTURE = TC_ORC_KAN_DORA_FUTURE + 1  # 84
TC_ORC_NEXT_RINSHAN = TC_ORC_KAN_URA_FUTURE + 1  # 85
FAST_TILE_CHANNELS_ORACLE = TC_ORC_NEXT_RINSHAN + 1  # 86

GC_ORC_OPP_TENPAI = FAST_GLOB_DIM_V7  # 76
GC_ORC_OPP_FAN = GC_ORC_OPP_TENPAI + 3  # 79
GC_ORC_NEXT_DRAWER = GC_ORC_OPP_FAN + 6  # 85
GC_ORC_DRAWS_LEFT = GC_ORC_NEXT_DRAWER + 4  # 89
GC_ORC_OPP_TSUMO_SOON = GC_ORC_DRAWS_LEFT + 4  # 93
GC_ORC_OWN_URA = GC_ORC_OPP_TSUMO_SOON + 3  # 96
GC_ORC_OWN_DRAW_DORA = GC_ORC_OWN_URA + 1  # 97
GC_ORC_LIVE_RED_CNT = GC_ORC_OWN_DRAW_DORA + 1  # 98
GC_ORC_OPP_RED_CNT = GC_ORC_LIVE_RED_CNT + 1  # 99
FAST_GLOB_DIM_ORACLE = GC_ORC_OPP_RED_CNT + 3  # 102

assert (FAST_TILE_CHANNELS_ORACLE, FAST_GLOB_DIM_ORACLE) == (86, 102), (FAST_TILE_CHANNELS_ORACLE, FAST_GLOB_DIM_ORACLE)

# Omniscient ASYMMETRIC critic (phase2d --use-omniscient-critic): ONLY the training-time critic gets the oracle extra
# channels below; the actor stays public (v5 / v6 / v7) and carries no ORACLE_MARKER_KEY.
ORACLE_CRITIC_TILE_CH = FAST_TILE_CHANNELS_ORACLE - FAST_TILE_CHANNELS_V7  # 23
ORACLE_CRITIC_GLOB_DIM = FAST_GLOB_DIM_ORACLE - FAST_GLOB_DIM_V7  # 26
assert (ORACLE_CRITIC_TILE_CH, ORACLE_CRITIC_GLOB_DIM) == (23, 26), (ORACLE_CRITIC_TILE_CH, ORACLE_CRITIC_GLOB_DIM)


# ======================================================================================
# checkpoint isolation helpers (pure Python; no jax tracing)
# ======================================================================================
class OracleCheckpointError(ValueError):
    """Raised whenever an omniscient (v7_oracle) checkpoint reaches a consumer that must stay fair."""


def _actor_obs_dims(params):
    """(tile_channels, glob_dim) of any attention / v7 actor tree, or None if it cannot be read."""
    try:
        if 'river_attn' in params and 'glob_in' in params:
            if 'v7_blocks' in params:
                return int(params['river_attn']['q']['w'].shape[0]), int(params['glob_in']['w'].shape[0])
            out = int(params['river_attn']['o']['w'].shape[1])
            return int(params['stem']['w'].shape[0]) // 3 - out, int(params['glob_in']['w'].shape[0])
    except (KeyError, TypeError, AttributeError, IndexError):
        return None
    return None


def is_oracle_actor_params(params) -> bool:
    """True for a checkpoint carrying the oracle marker OR consuming the oracle obs width (marker stripped)."""
    if not isinstance(params, dict):
        return False
    if ORACLE_MARKER_KEY in params:
        return True
    dims = _actor_obs_dims(params)
    return dims == (FAST_TILE_CHANNELS_ORACLE, FAST_GLOB_DIM_ORACLE)


def assert_not_oracle_params(params, context: str) -> None:
    if is_oracle_actor_params(params):
        raise OracleCheckpointError(
            f'{context}: refusing an OMNISCIENT v7_oracle checkpoint (key {ORACLE_MARKER_KEY!r} or oracle obs dims '
            f'({FAST_TILE_CHANNELS_ORACLE}, {FAST_GLOB_DIM_ORACLE})). It was trained on opponents\' hands, the wall '
            f'order and ura-dora and must never play or be evaluated as a fair model here.')


# ======================================================================================
# wall helpers
# ======================================================================================
def next_drawer_abs(state) -> jnp.ndarray:
    """Absolute seat of the next LIVE-wall draw if nobody calls (see module docstring)."""
    rs = state.round_state
    c_p = state.current_player.astype(jnp.int32)
    mask = state.legal_action_mask
    is_discard_node = mask[:37].any() | mask[Action.TSUMOGIRI]
    lp = rs.last_player.astype(jnp.int32)
    base = jnp.where(is_discard_node | (lp < 0), c_p, lp)
    return (base + 1) % NUM_PLAYERS


def _perspective_seat(state, seat):
    """int32 seat the relative channels are expressed for: ``current_player`` (default) or an explicit ``seat``."""
    return state.current_player.astype(jnp.int32) if seat is None else jnp.asarray(seat, jnp.int32)


def live_draw_slots(state, seat=None) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """-> (tile_type (16,), drawer_rel (16,), valid (16,)) for the next 16 live-wall tiles.

    Slot j = ``deck[next_deck_ix - j]`` (folded to its type), drawn by relative seat
    ``(drawer0 - seat + j) mod 4`` if nobody calls (``seat`` defaults to ``current_player``); valid iff that index is
    still in the live wall. ``drawer0`` always comes from the TRUE state (``next_drawer_abs``).
    """
    rs = state.round_state
    c_p = _perspective_seat(state, seat)
    nxt = rs.next_deck_ix.astype(jnp.int32)
    last = rs.last_deck_ix.astype(jnp.int32)
    j = jnp.arange(N_DRAW_SLOTS, dtype=jnp.int32)
    ix = nxt - j
    valid = (ix >= last) & (~state.terminated)
    raw = rs.deck[jnp.clip(ix, 0, rs.deck.shape[0] - 1)].astype(jnp.int32)
    tile = jnp.where(valid, _fold_red(raw), -1)
    d0_rel = (next_drawer_abs(state) - c_p) % NUM_PLAYERS
    drawer_rel = (d0_rel + j) % NUM_PLAYERS
    return tile, drawer_rel, valid


def _live_raw_slots(state):
    rs = state.round_state
    nxt = rs.next_deck_ix.astype(jnp.int32)
    last = rs.last_deck_ix.astype(jnp.int32)
    j = jnp.arange(N_DRAW_SLOTS, dtype=jnp.int32)
    ix = nxt - j
    valid = (ix >= last) & (~state.terminated)
    raw = rs.deck[jnp.clip(ix, 0, rs.deck.shape[0] - 1)].astype(jnp.int32)
    return jnp.where(valid, raw, -1)


# ======================================================================================
# observation
# ======================================================================================
def oracle_extra_features(state, seat=None) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """-> (tile_extra (34, 23), glob_extra (26,)) float32. HIDDEN INFORMATION.

    The single helper behind ``fast_observe_oracle_v7`` (seat None) and ``fast_observe_oracle_critic_extra``.
    ``seat`` (default ``current_player``) is the perspective of every RELATIVE channel (own / right / across / left).
    The next live drawer is always read from the TRUE state (``current_player`` + its legal mask + ``last_player``),
    so pass the real state, NOT ``observe_as(state, p)`` (which swaps the mask and would move the next drawer)."""
    rs = state.round_state
    pl = state.players
    c_p = _perspective_seat(state, seat)
    not_term = ~state.terminated
    nt = not_term.astype(jnp.float32)
    f32 = lambda x: jnp.asarray(x, jnp.float32)  # noqa: E731
    others = (jnp.arange(1, NUM_PLAYERS) + c_p) % NUM_PLAYERS  # right, across, left
    red_rows = jnp.asarray(RED_TILE_ROWS)

    def red_plane(flags3):  # (..., 3) -> (..., 34) with flags on rows 4/13/22
        z = jnp.zeros(flags3.shape[:-1] + (NUM_TILE_TYPES,), jnp.float32)
        return z.at[..., red_rows].set(flags3.astype(jnp.float32))

    # ---- opponents ------------------------------------------------------------------
    opp_hand = pl.hand[others].astype(jnp.float32) / 4.0  # (3, 34)
    opp_red3 = (pl.hand_with_red[others, NUM_TILE_TYPES:] > 0)  # (3, 3)
    opp_red = red_plane(opp_red3)
    opp_win = pl.can_win[others].astype(jnp.float32)  # (3, 34)

    # ---- live wall --------------------------------------------------------------------
    ix = jnp.arange(rs.deck.shape[0], dtype=jnp.int32)
    live = (ix >= rs.last_deck_ix.astype(jnp.int32)) & (ix <= rs.next_deck_ix.astype(jnp.int32)) & not_term
    deck_raw = rs.deck.astype(jnp.int32)
    live_cnt = (_onehot34(_fold_red(deck_raw)) * live[:, None]).sum(0)  # (34,)
    live_red3 = jnp.stack([((deck_raw == NUM_TILE_TYPES + s) & live).any() for s in range(3)])
    live_red = red_plane(live_red3)

    # ---- upcoming draws ---------------------------------------------------------------------
    tile, drawer_rel, valid = live_draw_slots(state, seat)
    raw_slots = _live_raw_slots(state)
    slot_oh = _onehot34(tile) * valid[:, None].astype(jnp.float32)  # (16, 34)
    cyc = jnp.arange(N_DRAW_SLOTS) // NUM_PLAYERS  # (16,)
    seat_oh = jax.nn.one_hot(drawer_rel, NUM_PLAYERS, dtype=jnp.float32)  # (16, 4)
    w_next = (cyc == 0).astype(jnp.float32)
    w_later = jnp.where(cyc == 1, LATER_DRAW_WEIGHTS[0],
                        jnp.where(cyc == 2, LATER_DRAW_WEIGHTS[1],
                                  jnp.where(cyc == 3, LATER_DRAW_WEIGHTS[2], 0.0))).astype(jnp.float32)
    next_draw = (seat_oh * w_next[:, None]).T @ slot_oh  # (4, 34)
    later_draw = (seat_oh * w_later[:, None]).T @ slot_oh  # (4, 34)

    # ---- dora / ura / rinshan ------------------------------------------------------------------
    n_rev = rs.n_kan_doras.astype(jnp.int32)  # revealed indicators: k = 0..n_rev
    kk = jnp.arange(MAX_DORA_INDICATORS, dtype=jnp.int32)
    ura_ind = rs.ura_dora_indicators[:MAX_DORA_INDICATORS].astype(jnp.int32)
    ura_active = (_onehot34(dora_indicator_to_dora(ura_ind)) * (kk <= n_rev)[:, None]).sum(0) * nt
    fut = (kk > n_rev) & (kk >= 1) & not_term
    kd_ind = rs.deck[FIRST_DORA_INDICATOR_IX - 2 * kk].astype(jnp.int32)
    ku_ind = rs.deck[FIRST_DORA_INDICATOR_IX - 2 * kk - 1].astype(jnp.int32)
    kan_dora_future = (_onehot34(dora_indicator_to_dora(kd_ind)) * fut[:, None]).sum(0)
    kan_ura_future = (_onehot34(dora_indicator_to_dora(ku_ind)) * fut[:, None]).sum(0)
    n_kan_tot = pl.n_kan.astype(jnp.int32).sum()
    rin_raw = rs.deck[jnp.clip(RINSHAN_IX + n_kan_tot, 0, RINSHAN_IX + MAX_KANS - 1)].astype(jnp.int32)
    next_rinshan = _onehot34(jnp.where((n_kan_tot < MAX_KANS) & not_term, _fold_red(rin_raw), -1))

    tile_extra = jnp.concatenate(
        [
            opp_hand.T,
            opp_red.T,
            opp_win.T,
            (live_cnt / 4.0)[:, None],
            live_red[:, None],
            next_draw.T,
            later_draw.T,
            ura_active[:, None],
            kan_dora_future[:, None],
            kan_ura_future[:, None],
            next_rinshan[:, None],
        ],
        axis=1,
    ).astype(jnp.float32)

    # ---- global -----------------------------------------------------------------------------
    opp_tenpai = f32(pl.can_win[others].any(axis=1))
    opp_fan = (f32(pl.fan[others]) / FAN_NORM).reshape(-1)
    d0_rel = (next_drawer_abs(state) - c_p) % NUM_PLAYERS
    next_drawer = jax.nn.one_hot(d0_rel, NUM_PLAYERS, dtype=jnp.float32) * nt
    L = jnp.maximum(rs.next_deck_ix.astype(jnp.int32) - rs.last_deck_ix.astype(jnp.int32) + 1, 0) * not_term
    off = (jnp.arange(NUM_PLAYERS) - d0_rel) % NUM_PLAYERS  # slot offset of each relative seat
    draws_left = f32(jnp.maximum(L - off + NUM_PLAYERS - 1, 0) // NUM_PLAYERS) / DRAWS_LEFT_NORM

    # opponents' upcoming draws in their wait table (slot j of opp rel r: c*4 + (r - d0) mod 4)
    can_win_all = pl.can_win.astype(bool)  # (4, 34) absolute
    drawer_abs = (drawer_rel + c_p) % NUM_PLAYERS
    hit = valid & can_win_all[drawer_abs, jnp.clip(tile, 0, NUM_TILE_TYPES - 1)]  # (16,)
    w_cyc = jnp.asarray([1.0, 0.5, 0.25, 0.125], jnp.float32)[cyc]
    hit_w = jnp.where(hit, w_cyc, 0.0)  # (16,)
    opp_tsumo_soon = jnp.stack(
        [jnp.max(jnp.where(drawer_rel == r, hit_w, 0.0)) for r in (1, 2, 3)]).astype(jnp.float32)

    own_cnt = pl.hand[c_p].astype(jnp.float32) + _meld_tile_counts(pl.melds[c_p]).sum(0)
    own_ura = (own_cnt @ ura_active) / OWN_URA_NORM
    dora_ind = rs.dora_indicators[:MAX_DORA_INDICATORS].astype(jnp.int32)
    dora_cnt = _onehot34(dora_indicator_to_dora(dora_ind)).sum(0)  # revealed dora (public)
    mult = dora_cnt + ura_active  # (34,)
    own_slot = valid & (drawer_rel == 0)
    own_draw_dora = (
        jnp.where(own_slot, slot_oh @ mult + (raw_slots >= NUM_TILE_TYPES).astype(jnp.float32), 0.0).sum() / 4.0)
    live_red_cnt = f32(live_red3.sum()) / 3.0
    opp_red_cnt = f32(pl.hand_with_red[others, NUM_TILE_TYPES:].astype(jnp.int32).sum(axis=1)) / 3.0

    glob_extra = jnp.concatenate(
        [
            opp_tenpai,
            opp_fan,
            next_drawer,
            draws_left,
            opp_tsumo_soon,
            own_ura[None],
            own_draw_dora[None],
            live_red_cnt[None],
            opp_red_cnt,
        ]
    ).astype(jnp.float32)
    return tile_extra, glob_extra


def fast_observe_oracle_v7(state, sc) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """HIDDEN INFORMATION. ``fast_observe_v7`` (bit-identical prefix) + omniscient channels -> (34, 86), (102,)."""
    tf7, gf7 = fast_observe_v7(state, sc)
    te, ge = oracle_extra_features(state)
    return (jnp.concatenate([tf7, te], axis=1).astype(jnp.float32),
            jnp.concatenate([gf7, ge]).astype(jnp.float32))


def fast_observe_oracle_v7_with_cs(state, sc):
    """``fast_observe_oracle_v7`` (bit-identical outputs) + the PUBLIC ``call_shanten_table`` of its v7 prefix
    (own concealed hand, public target, legal mask only) for trainer guard / telemetry reuse."""
    tf7, gf7, cs = fast_observe_v7_with_cs(state, sc)
    te, ge = oracle_extra_features(state)
    return (jnp.concatenate([tf7, te], axis=1).astype(jnp.float32),
            jnp.concatenate([gf7, ge]).astype(jnp.float32), cs)


def fast_observe_oracle_critic_extra(state, sc=None, seat=None) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """HIDDEN INFORMATION for the training-time ASYMMETRIC critic only -> (oc_tf (34, 23), oc_gf (26,)) float32.

    Bit-identical to ``fast_observe_oracle_v7(state, sc)[0][:, 63:]`` / ``[1][76:]`` (same ``oracle_extra_features``
    helper) without computing the v7 prefix. ``sc`` is accepted for signature symmetry and unused. ``seat`` = the
    perspective seat (default ``current_player``); always pass the TRUE state (see ``oracle_extra_features``)."""
    del sc
    te, ge = oracle_extra_features(state, seat)
    return te.astype(jnp.float32), ge.astype(jnp.float32)


def apply_sym18_oc_tf(oc_tf, sym_idx):
    """18x relabelling of the critic's oracle tile channels, identical to ``fast_mahjax.apply_sym18`` on tile_feat:
    new[g(i)] = old[i] (``take`` with ``SYM18_TILE_INV`` along the tile axis -2). Unbatched (34, 23); vmap for
    per-sample syms. ``oc_gf`` is 18x-invariant and is not touched."""
    return jnp.take(oc_tf, jnp.asarray(SYM18_TILE_INV)[sym_idx], axis=-2)
