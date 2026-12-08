"""Independent evaluation bridge: pure-JAX Mahjax actor (1 seat) vs frozen Mortal V4 (3 seats) in libriichi.

Duplicate protocol = libriichi ``OneVsThree``: every block (seed) is played 4 times with the challenger
rotated through seats 0..3 against 3 copies of Mortal on the identical wall. ``--blocks 25`` = 100 hanchans.

Bridge design
-------------
* The Mahjax side is registered as a libriichi ``engine_type = 'mjai-log'`` Python agent. libriichi calls
  ``react_batch(game_states)`` with, per game, the seat's own ``PlayerState`` plus ``events_json``.
* ``events_json`` is the arena's FULL, UNMASKED kyoku log (all four ``tehais`` in ``start_kyoku``, every
  player's ``tsumo`` tile, and the champion's ``meta`` = Mortal q-values / shanten / furiten). The bridge
  therefore reads it through a strict WHITELIST (``PublicTracker``): only our own ``tehais`` row and our own
  ``tsumo`` tiles are read, other draws only count the wall, and ``meta`` is never touched.
* Own hand / drawn tile / candidate legality come from our own ``PlayerState`` (own information only).
* The public tracker re-creates exactly the Mahjax ``EnvState`` fields that ``fast_observe`` /
  ``fast_observe_v2`` / ``fast_observe_v3`` read (river uint16 codes, Meld uint16 codes, action_history,
  rotated seat vectors, wall indices, dora indicators, target, last_player ...). Every other field (opponent
  hands, deck, ura, can_win, fan, pending_*) keeps its all-zero / default value. The features are then produced
  by calling ``fast_mahjax``'s own observation functions on that state -- no re-implementation of features.
* libriichi's simultaneous call prompt is split like Mahjax's ``_claims_open_to``: RON/PASS first, then (after a
  PASS, with own furiten_by_pass set as Mahjax does) the calls + PASS.
* Legal mask (87) = Mahjax's own node rules on our hand  INTERSECT  libriichi legality (Mortal action mask for
  discards incl. kuikae / riichi constraints, ``last_cans``, ``ankan/kakan_candidates`` and
  ``PlayerState.validate_reaction`` on the exact mjai JSON). Greedy argmax of ``actor_apply`` under that mask.
  Any chosen action that is not a validated candidate falls back to a legal action and increments
  ``fallback_count``.

* ``--call-shanten-guard {off,advance_or_tenpai,strict_advance}`` (default off) masks call actions that do not
  lower shanten (``call_shanten.apply_call_shanten_guard``) before the argmax; v6 checkpoints (glob 68) read
  ``fast_observe_v6`` (v5 + 8 call-shanten dims) and are auto-detected from their input dims.

``--self-test`` additionally replays real Mahjax ``red_4p`` games, feeds the Mahjax-produced mjai events to the
tracker and asserts that (a) every reconstructed public field, (b) the full (tile_feat, glob_feat) tensor and
the call-shanten table (``call_shanten.call_shanten_table``, for every actor version) are
bit-identical to ``fast_observe*`` on the TRUE env state, and (c) the Mahjax-action -> mjai conversion matches
Mahjax's own ``mahjax.ui.mjai.encode_step``; then plays a 1-block libriichi smoke test requiring
``fallback_count == 0``.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import hashlib
import json
import math
import os
import pickle
import platform
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault('JAX_PLATFORMS', 'cpu')  # CPU-only evaluation (set before importing jax)

import numpy as np  # noqa: E402

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), '/content'):
    if _p not in sys.path:
        sys.path.insert(0, _p)
for _d in (Path('/content/mortal'), _HERE.parent / 'vendor/Mortal/mortal'):
    if (_d / 'libriichi.so').exists() or (_d / 'engine.py').exists():
        if str(_d) not in sys.path:
            sys.path.insert(0, str(_d))
        break

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from mahjax.common.action import Action  # noqa: E402
from mahjax.common import tile as _mj_tile  # noqa: E402
from mahjax.mahjong_4p.state import EnvState  # noqa: E402
from mahjax.ui.mjai import mjai_to_tile, tile_to_mjai  # noqa: E402  (Mahjax's own mjai notation)
from mahjax.ui.rules import RED_FIVE_TYPES, dora_of, red_of, rules_for, tile_type  # noqa: E402

from fast_mahjax import (  # noqa: E402
    FAST_GLOB_DIM,
    FAST_GLOB_DIM_V2,
    FAST_GLOB_DIM_V3,
    FAST_GLOB_DIM_V4,
    FAST_GLOB_DIM_V5,
    FAST_GLOB_DIM_V6,
    FAST_GLOB_DIM_V7,
    FAST_TILE_CHANNELS,
    FAST_TILE_CHANNELS_V2,
    FAST_TILE_CHANNELS_V3,
    FAST_TILE_CHANNELS_V4,
    FAST_TILE_CHANNELS_V5,
    FAST_TILE_CHANNELS_V6,
    FAST_TILE_CHANNELS_V7,
    apply_drop_greedy_ukeire,
    dora_indicator_to_dora,
    fast_observe,
    fast_observe_river_tokens,
    fast_observe_v2,
    fast_observe_v3,
    fast_observe_v4,
    fast_observe_v5,
    fast_observe_v6,
    fast_observe_v7,
    load_shanten_cache_flat,
)
from phase2_ab_trainer import actor_apply, masked_logits  # noqa: E402
from phase2b_arm_bplus import obs_dims_of  # noqa: E402
from phase2d_arm_bplusplus_v2 import (  # noqa: E402  (B++ v2 / v3 attn, any size)
    actor_apply_v2, actor_trunk_v2, attn_obs_dims_of, aux_def_apply_v2, count_params, infer_arch_v2, is_attn_params)
from phase3_v4_modules import actor_apply_v4, actor_trunk_v4, is_v4_actor_params  # noqa: E402  (B++ v4 def-gated actor)
from phase4_v7_modules import actor_trunk_v7, infer_arch_v7, is_v7_actor_params  # noqa: E402  (HakuZero-v7 Transformer)
from risk_decode import apply_deal_in_risk  # noqa: E402  (shared with the trainer and the ladder)
from call_shanten import GUARD_MODES, apply_call_shanten_guard, call_shanten_table  # noqa: E402
from provenance_meta import git_provenance, mahjax_provenance, module_sha256s  # noqa: E402
from oracle_omniscient import (FAST_GLOB_DIM_ORACLE, FAST_TILE_CHANNELS_ORACLE, ORACLE_MARKER_KEY,  # noqa: E402
                               ORACLE_OBS_VERSION, OracleCheckpointError, is_oracle_actor_params)

TAG = '[MJX-vs-MORTAL]'
NUM_ACTIONS = int(Action.NUM_ACTION)  # 87
TENHOU_PT = np.array([90.0, 45.0, 0.0, -135.0], np.float64)
BOT_NAME = 'mahjax'
MORTAL_NAME = 'mortal'

OBS_VERSIONS = {
    'v1': ((lambda st, sc: fast_observe(st)), FAST_TILE_CHANNELS, FAST_GLOB_DIM),
    'v2': (fast_observe_v2, FAST_TILE_CHANNELS_V2, FAST_GLOB_DIM_V2),
    'v3': (fast_observe_v3, FAST_TILE_CHANNELS_V3, FAST_GLOB_DIM_V3),
    'v4': (fast_observe_v4, FAST_TILE_CHANNELS_V4, FAST_GLOB_DIM_V4),  # v3 tile + 8 open-yaku glob dims
    'v5': (fast_observe_v5, FAST_TILE_CHANNELS_V5, FAST_GLOB_DIM_V5),  # v4 + 8 tenpai-wait/yaku/call/rank glob dims
    'v6': (fast_observe_v6, FAST_TILE_CHANNELS_V6, FAST_GLOB_DIM_V6),  # v5 + 8 call-shanten glob dims
    'v7': (fast_observe_v7, FAST_TILE_CHANNELS_V7, FAST_GLOB_DIM_V7),  # 63 tile ch + 76 glob dims
}


def _oracle_obs_unavailable(st, sc):
    raise OracleCheckpointError('v7_oracle features need opponents\' hands, the wall and ura-dora, which the mjai / '
                                'libriichi bridge never has (state_from_pub fills them with defaults)')


# Recognised ONLY so an oracle checkpoint is identified by its dims and refused with a clear message; its obs fn
# raises instead of silently computing "oracle" features from the default (zero) hidden fields of state_from_pub.
OBS_VERSIONS[ORACLE_OBS_VERSION] = (_oracle_obs_unavailable, FAST_TILE_CHANNELS_ORACLE, FAST_GLOB_DIM_ORACLE)
OBS_BY_DIMS = {(tc, gd): name for name, (_, tc, gd) in OBS_VERSIONS.items()}

# Mahjax encodings (read from mahjax itself so the bridge can never drift from the env)
_TILE_MASK = int(_mj_tile.TILE_MASK)
_BIT_RIICHI = int(_mj_tile.BIT_RIICHI)
_BIT_GRAY = int(_mj_tile.BIT_GRAY)
_BIT_TSUMOGIRI = int(_mj_tile.BIT_TSUMOGIRI)
_SRC_SHIFT = int(_mj_tile.SRC_SHIFT)
_MT_SHIFT = int(_mj_tile.MT_SHIFT)
_SRC_MASK = int(_mj_tile.SRC_MASK)
_MT_MASK = int(_mj_tile.MT_MASK)
_EMPTY_RIVER = int(_mj_tile.EMPTY_RIVER)
_EMPTY_MELD = 0xFFFF
_BASE = EnvState()
_N_HIST = int(_BASE.round_state.action_history.shape[1])  # 200
_N_RIVER = int(_BASE.players.river.shape[1])  # 24
_N_MELD = int(_BASE.players.melds.shape[1])  # 4
_N_DORA = int(_BASE.round_state.dora_indicators.shape[0])  # 5
_DEAD_WALL = int(_BASE.round_state.last_deck_ix)  # 14
_LIVE_WALL_AT_DEAL = 70  # live tiles before the dealer's first draw (136 - 52 - 14)

RULES = rules_for('red_4p')
A_TSUMOGIRI, A_RIICHI, A_TSUMO, A_RON = 71, 72, 73, 74
A_PON, A_PON_RED, A_OPEN_KAN, A_PASS, A_KYUUSHU = 75, 76, 77, 84, 85
CHI_ACTIONS = (78, 79, 80, 81, 82, 83)
assert (int(Action.TSUMOGIRI), int(Action.RIICHI), int(Action.TSUMO), int(Action.RON), int(Action.PON),
        int(Action.PON_RED), int(Action.OPEN_KAN), int(Action.PASS), int(Action.KYUUSHU)) == (
    A_TSUMOGIRI, A_RIICHI, A_TSUMO, A_RON, A_PON, A_PON_RED, A_OPEN_KAN, A_PASS, A_KYUUSHU)
assert (int(Action.CHI_L), int(Action.CHI_R_RED)) == (CHI_ACTIONS[0], CHI_ACTIONS[-1])


# ======================================================================================================
# Small helpers
# ======================================================================================================
def fold(t: int) -> int:
    """Red-aware tile id 0..36 -> tile type 0..33 (Mahjax ``tile_type``)."""
    return tile_type(int(t))


def is_red(t: int) -> bool:
    return int(t) >= 34


def meld_code(action: int, target: int, src: int) -> int:
    """Python-int replica of ``mahjax.common.meld.Meld.init`` (verified bit-exact in --self-test)."""
    return ((1 if is_red(target) else 0) << 15) | ((int(src) & 0b11) << 13) | ((fold(target) & 0x3F) << 7) | (int(action) & 0x7F)


def river_discard_code(tile: int, tsumogiri: bool, riichi: bool) -> int:
    """Replica of ``River.add_discard`` (gray / src / meld-type bits zero)."""
    return (int(tile) & _TILE_MASK) | (_BIT_TSUMOGIRI if tsumogiri else 0) | (_BIT_RIICHI if riichi else 0)


def river_meld_code(code: int, action: int, src: int) -> int:
    """Replica of ``River.add_meld``: the called discard turns gray and records src + meld type."""
    if action in (A_PON, A_PON_RED):
        mt = 1
    elif action == A_OPEN_KAN:
        mt = 2
    elif action in (78, 79):
        mt = 3
    elif action in (80, 81):
        mt = 4
    elif action in (82, 83):
        mt = 5
    else:
        mt = 0
    code = code & ~(_BIT_GRAY | _SRC_MASK | _MT_MASK) & 0xFFFF
    return code | _BIT_GRAY | ((int(src) & 0b11) << _SRC_SHIFT) | ((mt & 0b111) << _MT_SHIFT)


def chi_action_of(pai: int, consumed) -> int:
    types = [fold(pai)] + [fold(c) for c in consumed]
    offset = fold(pai) - min(types)  # 0 = called tile lowest (CHI_L), 1 = middle, 2 = highest
    red = any(is_red(c) for c in consumed)
    return CHI_ACTIONS[2 * offset + (1 if red else 0)]


def pon_action_of(consumed) -> int:
    return A_PON_RED if any(is_red(c) for c in consumed) else A_PON


def counts37(tiles) -> np.ndarray:
    c = np.zeros(37, np.int32)
    for t in tiles:
        c[int(t)] += 1
    return c


def hwr_from_player_state(ps) -> np.ndarray:
    """Own hand (red-aware counts, Mahjax ``hand_with_red`` layout) from our own libriichi PlayerState."""
    raw = ps.tehai  # pyo3 returns [u8; 34] as ``bytes``
    tehai = (np.frombuffer(raw, np.uint8) if isinstance(raw, (bytes, bytearray)) else np.asarray(raw)).astype(np.int32)
    akas = np.asarray(ps.akas_in_hand, bool)  # (3,)
    hwr = np.zeros(37, np.int32)
    hwr[:34] = tehai
    for k, base in enumerate(RED_FIVE_TYPES):
        if akas[k]:
            hwr[base] -= 1
            hwr[34 + k] = 1
    return hwr


def has_tiles(hwr: np.ndarray, tiles) -> bool:
    need = counts37(tiles)
    return bool(np.all(hwr >= need))


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def mahjax_kuikae_types(call) -> set:
    """Tile types Mahjax forbids right after our own call (``_pon`` / ``_discard_tile_mask_after_chi``)."""
    if call is None:
        return set()
    act, target = call
    tt = fold(target)
    out = {tt}
    if act in CHI_ACTIONS:
        idx = (act - 78) // 2
        if idx == 0 and tt < 27 and tt % 9 != 6:
            out.add(tt + 3)
        if idx == 2 and tt < 27 and tt % 9 != 2:
            out.add(tt - 3)
    return out


def _riichi_tenpai_discards(hwr37):
    from mahjax.common.hand import Hand
    h = jnp.asarray(hwr37).astype(jnp.int8)
    subs = jax.vmap(Hand.sub, in_axes=(None, 0))(h, jnp.arange(37))
    return jax.vmap(Hand.is_tenpai)(subs) & (h > 0)


_RIICHI_TENPAI_DISCARDS = jax.jit(_riichi_tenpai_discards)  # Mahjax ``_riichi`` discard candidates


def mahjax_discard_base(hwr: np.ndarray, drawn: int, riichi_accepted: bool, last_own_call,
                        riichi_declared: bool = False) -> np.ndarray:
    """Discard part (ids 0..36 + TSUMOGIRI) of the Mahjax legal mask for our own hand:
    after a draw (``_mask_after_draw``): every held id, the drawn id only with a 2nd copy, + TSUMOGIRI;
    in riichi (``_mask_after_draw_in_riichi``): TSUMOGIRI only;
    after our chi / pon (no draw): every held id except the kuikae types (both colours of a five).
    right after our RIICHI (``_riichi``): only discards that keep tenpai (``Hand.is_tenpai``)."""
    m = np.zeros(NUM_ACTIONS, bool)
    if drawn >= 0 and riichi_declared and not riichi_accepted:  # Mahjax ``_riichi``: keep tenpai
        ok = np.asarray(_RIICHI_TENPAI_DISCARDS(hwr.astype(np.int8)), bool)
        m[:37] = ok
        m[drawn] = bool(hwr[drawn] >= 2 and ok[drawn])
        m[A_TSUMOGIRI] = bool(ok[drawn])
        return m
    if drawn >= 0:
        if not riichi_accepted:
            m[:37] = hwr > 0
            m[drawn] = hwr[drawn] >= 2
        m[A_TSUMOGIRI] = True
        return m
    m[:37] = hwr > 0
    for tt in mahjax_kuikae_types(last_own_call):
        m[tt] = False
        if tt in RED_FIVE_TYPES:
            m[red_of(tt)] = False
    return m


# ======================================================================================================
# Mahjax action  <->  mjai reaction
# ======================================================================================================
def mahjax_action_to_mjai(a: int, seat: int, hwr: np.ndarray, drawn: int, target: int, target_actor: int,
                          own_pons: dict) -> dict:
    """Mahjax action id -> mjai reaction dict (Mahjax's own tile conventions via ``mahjax.ui.rules``)."""
    a = int(a)
    if 0 <= a < 37:
        return {'type': 'dahai', 'actor': seat, 'pai': tile_to_mjai(a), 'tsumogiri': False}
    if a == A_TSUMOGIRI:
        return {'type': 'dahai', 'actor': seat, 'pai': tile_to_mjai(drawn), 'tsumogiri': True}
    if 37 <= a < 71:
        t = a - 37
        if t in own_pons:  # added kan: the copy still in hand is the one added (red if we hold it)
            added = red_of(t) if (t in RED_FIVE_TYPES and hwr[red_of(t)] > 0) else t
            return {'type': 'kakan', 'actor': seat, 'pai': tile_to_mjai(added),
                    'consumed': [tile_to_mjai(x) for x in own_pons[t]]}
        return {'type': 'ankan', 'actor': seat, 'consumed': [tile_to_mjai(x) for x in RULES.closed_kan_tiles(t)]}
    if a == A_RIICHI:
        return {'type': 'reach', 'actor': seat}
    if a == A_TSUMO:
        return {'type': 'hora', 'actor': seat, 'target': seat}
    if a == A_RON:
        return {'type': 'hora', 'actor': seat, 'target': int(target_actor)}
    if a in (A_PON, A_PON_RED):
        tiles = RULES.pon_tiles(a, target)
        return {'type': 'pon', 'actor': seat, 'target': int(target_actor), 'pai': tile_to_mjai(target),
                'consumed': [tile_to_mjai(x) for x in tiles[:2]]}
    if a == A_OPEN_KAN:
        tiles = RULES.open_kan_tiles(target)
        return {'type': 'daiminkan', 'actor': seat, 'target': int(target_actor), 'pai': tile_to_mjai(target),
                'consumed': [tile_to_mjai(x) for x in tiles[:3]]}
    if a in CHI_ACTIONS:
        tiles = RULES.chi_tiles(a, target)
        at = tiles.index(int(target))
        cons = tiles[:at] + tiles[at + 1:]
        return {'type': 'chi', 'actor': seat, 'target': int(target_actor), 'pai': tile_to_mjai(target),
                'consumed': [tile_to_mjai(x) for x in cons]}
    if a == A_PASS:
        return {'type': 'none'}
    if a == A_KYUUSHU:
        return {'type': 'ryukyoku'}
    raise ValueError(f'unmappable Mahjax action {a}')


def consumed_of(ev: dict):
    return [mjai_to_tile(x) for x in ev.get('consumed', [])]


# ======================================================================================================
# Public-information tracker (whitelisted mjai -> Mahjax EnvState public fields)
# ======================================================================================================
class PublicTracker:
    """Per-seat, leak-free reconstruction of the public Mahjax round state from mjai events.

    Reads ONLY: own ``tehais`` row, own ``tsumo`` tiles (other ``tsumo`` events only advance the wall count),
    and public events (dahai / chi / pon / daiminkan / ankan / kakan / reach / reach_accepted / dora /
    start_kyoku header). ``meta`` and unknown keys are never read.
    """

    def __init__(self, seat: int):
        self.seat = int(seat)
        self.cursor = 0
        self.signature = None
        self.reset_round()

    def reset_round(self):
        self.started = False
        self.bakaze = 0
        self.kyoku = 0
        self.honba = 0
        self.kyotaku = 0
        self.oya = 0
        self.scores = np.full(4, 25000, np.int64)
        self.dora = []
        self.n_tsumo = 0
        self.river = np.full((4, _N_RIVER), _EMPTY_RIVER, np.int64)
        self.n_disc = np.zeros(4, np.int64)
        self.melds = np.full((4, _N_MELD), _EMPTY_MELD, np.int64)
        self.n_meld = np.zeros(4, np.int64)
        self.pon_slot = [dict() for _ in range(4)]  # type -> (meld index, src) of each seat's open pons
        self.riichi = np.zeros(4, bool)  # accepted (Mahjax players.riichi)
        self.riichi_declared = np.zeros(4, bool)
        self.ippatsu = np.zeros(4, bool)
        self.pending_ippatsu_clear = False  # open / added / closed kan: Mahjax clears at the rinshan draw
        self.concealed = np.ones(4, bool)
        self.history = []  # (player, action, tsumogiri) exactly as Mahjax's action_history
        self.last_player = -1
        self.last_kawa = -1  # last discarded (or kakan-added) tile, red-aware
        self.own_hwr = np.zeros(37, np.int32)  # own hand, tracked only for cross-checking PlayerState
        self.own_pons = {}  # type -> [3 red-aware tiles] of our own pons (for kakan consumed)
        self.last_own_call = None  # (mahjax action, target) of our chi / pon until our next discard
        self.ended = False

    # ---------------------------------------------------------------------------------- events
    def feed(self, events):
        """Feed the full kyoku log; only events after ``cursor`` are processed."""
        if events and events[0].get('type') == 'start_kyoku':
            e0 = events[0]
            sig = (e0.get('bakaze'), e0.get('kyoku'), e0.get('honba'), e0.get('kyotaku'), tuple(e0.get('scores', ())))
            if sig != self.signature or self.cursor > len(events):
                self.cursor = 0
                self.signature = sig
        for ev in events[self.cursor:]:
            self.process(ev)
        self.cursor = len(events)

    def process(self, ev: dict):
        t = ev.get('type')
        s = self.seat
        if t == 'start_kyoku':
            self.reset_round()
            self.started = True
            self.bakaze = 'ESWN'.index(ev['bakaze'])
            self.kyoku = int(ev['kyoku'])
            self.honba = int(ev['honba'])
            self.kyotaku = int(ev['kyotaku'])
            self.oya = int(ev['oya'])
            self.scores = np.asarray(ev['scores'], np.int64).copy()
            self.dora = [mjai_to_tile(ev['dora_marker'])]
            self.own_hwr = counts37(mjai_to_tile(x) for x in ev['tehais'][s])  # OWN row only
        elif t == 'tsumo':
            self.n_tsumo += 1
            if self.pending_ippatsu_clear:
                self.ippatsu[:] = False
                self.pending_ippatsu_clear = False
            if int(ev['actor']) == s:  # other seats' tiles are never read
                self.own_hwr[mjai_to_tile(ev['pai'])] += 1
        elif t == 'dahai':
            a = int(ev['actor'])
            tile = mjai_to_tile(ev['pai'])
            tg = bool(ev.get('tsumogiri', False))
            if self.n_disc[a] < _N_RIVER:
                self.river[a, self.n_disc[a]] = river_discard_code(tile, tg, self.riichi_declared[a])
            self.n_disc[a] += 1
            self.history.append((a, tile, 1 if tg else 0))
            self.ippatsu[a] = False
            self.last_player = a
            self.last_kawa = tile
            if a == s:
                self.own_hwr[tile] -= 1
                self.last_own_call = None
        elif t in ('chi', 'pon', 'daiminkan'):
            a, tgt = int(ev['actor']), int(ev['target'])
            pai = mjai_to_tile(ev['pai'])
            cons = consumed_of(ev)
            if t == 'chi':
                act, src = chi_action_of(pai, cons), 3
            elif t == 'pon':
                act, src = pon_action_of(cons), (tgt - a) % 4
            else:
                act, src = A_OPEN_KAN, (tgt - a) % 4
            if self.n_meld[a] < _N_MELD:
                self.melds[a, self.n_meld[a]] = meld_code(act, pai, src)
                if t == 'pon':
                    self.pon_slot[a][fold(pai)] = (int(self.n_meld[a]), src)
            self.n_meld[a] += 1
            idx = self.n_disc[tgt] - 1
            if 0 <= idx < _N_RIVER:
                self.river[tgt, idx] = river_meld_code(int(self.river[tgt, idx]), act, src)
            self.concealed[a] = False
            self.history.append((a, act, -1))
            if t == 'daiminkan':
                self.pending_ippatsu_clear = True
            else:
                self.ippatsu[:] = False
            if a == s:
                for c in cons:
                    self.own_hwr[c] -= 1
                if t == 'pon':
                    self.own_pons[fold(pai)] = sorted(cons + [pai])
                self.last_own_call = (act, pai) if t != 'daiminkan' else None
        elif t == 'ankan':
            a = int(ev['actor'])
            cons = consumed_of(ev)
            tt = fold(cons[0])
            if self.n_meld[a] < _N_MELD:
                self.melds[a, self.n_meld[a]] = meld_code(37 + tt, tt, 0)
            self.n_meld[a] += 1
            self.history.append((a, 37 + tt, -1))
            self.pending_ippatsu_clear = True
            if a == s:
                for c in cons:
                    self.own_hwr[c] -= 1
        elif t == 'kakan':
            a = int(ev['actor'])
            pai = mjai_to_tile(ev['pai'])
            tt = fold(pai)
            slot = self.pon_slot[a].pop(tt, None)
            if slot is not None:
                self.melds[a, slot[0]] = meld_code(37 + tt, tt, slot[1])
            self.history.append((a, 37 + tt, -1))
            self.pending_ippatsu_clear = True
            self.last_player = a
            self.last_kawa = pai  # chankan target
            if a == s:
                self.own_hwr[pai] -= 1
                self.own_pons.pop(tt, None)
        elif t == 'reach':
            a = int(ev['actor'])
            self.riichi_declared[a] = True
            self.history.append((a, A_RIICHI, -1))
        elif t == 'reach_accepted':
            a = int(ev['actor'])
            if not self.riichi[a]:
                self.riichi[a] = True
                self.riichi_declared[a] = False  # Mahjax _accept_riichi clears it (river riichi bit = declaration tile only)
                self.ippatsu[a] = True
                self.scores[a] -= 1000
                self.kyotaku += 1
        elif t == 'dora':
            self.dora.append(mjai_to_tile(ev['dora_marker']))
        elif t in ('hora', 'ryukyoku', 'end_kyoku'):
            self.ended = True
        # start_game / end_game / none: nothing public to track

    # ---------------------------------------------------------------------------------- state
    def pub_arrays(self, hwr: np.ndarray, last_draw: int, target: int, mask87: np.ndarray, furiten: bool) -> dict:
        """Numpy pytree of the Mahjax EnvState fields read by fast_observe*. Opponent hands stay zero."""
        s = self.seat
        hand_with_red = np.zeros((4, 37), np.int8)
        hand_with_red[s] = hwr
        hand = np.zeros((4, 34), np.int8)
        hand[s] = hwr[:34]
        for k, base in enumerate(RED_FIVE_TYPES):
            hand[s, base] += hwr[34 + k]
        ah = np.full((3, _N_HIST), -1, np.int8)
        hist = self.history[:_N_HIST]
        if len(self.history) > _N_HIST:  # Mahjax clamps: newest overwrites the last slot
            hist = self.history[:_N_HIST - 1] + [self.history[-1]]
        if hist:
            ah[:, :len(hist)] = np.asarray(hist, np.int64).T.astype(np.int8)
        dora = np.full(_N_DORA, -1, np.int8)
        dora[:min(len(self.dora), _N_DORA)] = self.dora[:_N_DORA]
        wall = max(_LIVE_WALL_AT_DEAL - self.n_tsumo, 0)
        furiten_d = np.zeros(4, bool)
        furiten_d[s] = bool(furiten)
        return {
            'current_player': np.int8(s),
            'legal_action_mask': np.asarray(mask87, bool),
            'hand': hand,
            'hand_with_red': hand_with_red,
            'melds': self.melds.astype(np.uint16),
            'meld_counts': np.minimum(self.n_meld, _N_MELD).astype(np.int8),
            'river': self.river.astype(np.uint16),
            'discard_counts': np.minimum(self.n_disc, _N_RIVER).astype(np.int8),
            'riichi': self.riichi.copy(),
            'riichi_declared': self.riichi_declared.copy(),
            'ippatsu': self.ippatsu.copy(),
            'is_hand_concealed': self.concealed.copy(),
            'furiten_by_discard': furiten_d,
            'furiten_by_pass': np.zeros(4, bool),
            'action_history': ah,
            'round_step': np.int32(min(len(self.history), _N_HIST)),
            'round': np.int8(self.bakaze * 4 + self.kyoku - 1),
            'honba': np.int32(self.honba),
            'kyotaku': np.int8(self.kyotaku),
            'dealer': np.int8(self.oya),
            'seat_wind': ((np.arange(4) - self.oya) % 4).astype(np.int8),
            'score': (self.scores // 100).astype(np.int32),
            'next_deck_ix': np.int32(_DEAD_WALL + wall - 1),
            'last_deck_ix': np.int8(_DEAD_WALL),
            'last_draw': np.int8(last_draw),
            'last_player': np.int8(self.last_player),
            'target': np.int8(target),
            'dora_indicators': dora,
        }


_PL_FIELDS = ('hand', 'hand_with_red', 'melds', 'meld_counts', 'river', 'discard_counts', 'riichi', 'riichi_declared',
              'ippatsu', 'is_hand_concealed', 'furiten_by_discard', 'furiten_by_pass')
_RS_FIELDS = ('action_history', 'round_step', 'round', 'honba', 'kyotaku', 'dealer', 'seat_wind', 'score',
              'next_deck_ix', 'last_deck_ix', 'last_draw', 'last_player', 'target', 'dora_indicators')


def state_from_pub(pub: dict):
    """Mahjax EnvState with the public fields replaced (exact dtypes of the defaults); jit/vmap-safe."""
    pl = _BASE.players.replace(**{k: jnp.asarray(pub[k]).astype(getattr(_BASE.players, k).dtype) for k in _PL_FIELDS})
    rs = _BASE.round_state.replace(**{k: jnp.asarray(pub[k]).astype(getattr(_BASE.round_state, k).dtype) for k in _RS_FIELDS})
    return _BASE.replace(
        current_player=jnp.asarray(pub['current_player']).astype(_BASE.current_player.dtype),
        legal_action_mask=jnp.asarray(pub['legal_action_mask']).astype(jnp.bool_),
        players=pl,
        round_state=rs,
        terminated=jnp.bool_(False),
    )


# ======================================================================================================
# Policy (JIT, CPU)
# ======================================================================================================
class MahjaxPolicy:
    BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128)

    def __init__(self, actor_params_path: str, aux_def_critic_path: str = '',
                 risk_alpha: float = 0.0, risk_alpha_sh1: float = -1.0,
                 risk_alpha_tenpai: float = 0.0, risk_threat_thresh: float = 0.0, call_shanten_guard: str = 'off',
                 drop_greedy_ukeire: bool = False, allow_oracle_eval: bool = False):
        if call_shanten_guard not in GUARD_MODES:
            raise ValueError(f'--call-shanten-guard must be one of {GUARD_MODES}')
        self.call_shanten_guard = call_shanten_guard
        self.guard_decisions = 0  # model decisions taken with the guard on
        self.guard_changed = 0  # ... whose argmax the guard changed
        with open(actor_params_path, 'rb') as f:
            raw = pickle.load(f)
        if is_oracle_actor_params(raw):
            # libriichi / mjai (Mortal arena, parity self-test, RiichiLab) only ever carries PUBLIC events: the
            # opponents' hands, the wall order and ura-dora the oracle actor was trained on do not exist here, so it
            # can never be evaluated faithfully through this bridge -- with or without --allow-oracle-eval.
            if not allow_oracle_eval:
                raise OracleCheckpointError(
                    f'{actor_params_path}: OMNISCIENT {ORACLE_OBS_VERSION} checkpoint (key {ORACLE_MARKER_KEY!r}) refused. '
                    f'This is a cheat model, not a fair bot. Pass --allow-oracle-eval only to acknowledge it (the '
                    f'libriichi bridge will still refuse: see below).')
            raise OracleCheckpointError(
                f'{actor_params_path}: --allow-oracle-eval acknowledged, but the libriichi / mjai bridge cannot evaluate '
                f'an OMNISCIENT {ORACLE_OBS_VERSION} actor: mjai exposes no opponent hands, wall order or ura-dora, so '
                f'its oracle input channels cannot be computed. Evaluate it ONLY in the internal Mahjax arena, i.e. the '
                f'periodic / final duplicate evaluation inside phase2d_arm_bplusplus_v2.py --obs-version '
                f'{ORACLE_OBS_VERSION} (build_eval), whose report is flagged IS_ORACLE_CHEAT_MODEL.')
        self.params = jax.tree_util.tree_map(lambda x: jnp.asarray(x), raw)
        has_drop_marker = isinstance(self.params, dict) and ('drop_greedy_ukeire_marker' in self.params)
        if drop_greedy_ukeire and not has_drop_marker:
            print(f'{TAG} WARNING: --drop-greedy-ukeire forced on checkpoint {actor_params_path} '
                  f'that has no drop_greedy_ukeire_marker (train/eval feature mismatch)', flush=True)
        self.drop_greedy_ukeire = bool(drop_greedy_ukeire) or has_drop_marker
        self.aux_def_params = None
        if risk_alpha > 0.0 or risk_alpha_tenpai > 0.0:
            if is_v4_actor_params(self.params) or is_v7_actor_params(self.params):
                self.aux_def_params = self.params['aux_def']
            elif aux_def_critic_path:
                with open(aux_def_critic_path, 'rb') as f:
                    raw_c = pickle.load(f)
                # Load ONLY the public-input aux_def head (never any privileged critic weights)
                self.aux_def_params = jax.tree_util.tree_map(lambda x: jnp.asarray(x), raw_c['aux_def'])
            else:
                raise ValueError('--risk-alpha requires v4/v7 actor or --aux-def-critic-params')
        self.risk_alpha = float(risk_alpha)
        self.risk_alpha_tenpai = float(risk_alpha_tenpai)
        self.risk_threat_thresh = float(risk_threat_thresh)
        # Arm B++ v2/v3/v4/v7 checkpoints carry a 'river_attn' subtree; everything else is v1/v2/v3 MLP actor.
        self.is_v7 = is_v7_actor_params(self.params)
        self.is_attn = is_attn_params(self.params)
        dims = attn_obs_dims_of(self.params) if self.is_attn else obs_dims_of(self.params)
        if dims not in OBS_BY_DIMS:
            raise ValueError(f'unknown actor obs dims {dims}; expected one of {sorted(OBS_BY_DIMS)}')
        self.obs_version = OBS_BY_DIMS[dims]
        self.dims = dims
        self.n_params = count_params(self.params)
        self.arch = (infer_arch_v7(self.params) if self.is_v7
                     else (infer_arch_v2(self.params) if self.is_attn else {'obs_version': self.obs_version, 'mlp_actor': True}))
        obs1 = OBS_VERSIONS[self.obs_version][0]
        self.obs1 = obs1
        need_sc = self.obs_version != 'v1' or call_shanten_guard != 'off'
        self.sc = load_shanten_cache_flat() if need_sc else jnp.zeros((9,), jnp.uint32)
        guard = call_shanten_guard

        is_v7 = self.is_v7
        is_attn = self.is_attn
        is_v4 = is_v4_actor_params(self.params)
        drop_uk = self.drop_greedy_ukeire
        use_risk = self.aux_def_params is not None
        aux_def_p = self.aux_def_params
        r_alpha = float(risk_alpha)
        r_alpha_sh1 = float(risk_alpha if risk_alpha_sh1 < 0.0 else risk_alpha_sh1)
        r_alpha_tp = float(risk_alpha_tenpai)
        r_thresh = float(risk_threat_thresh)

        def _decide(params, pub, sc):
            tf, gf = jax.vmap(lambda p: obs1(state_from_pub(p), sc))(pub)
            if drop_uk:
                tf = apply_drop_greedy_ukeire(tf)
            z_ten = z_deal = None
            if is_v7:
                tok, tid, tv = jax.vmap(lambda p: fast_observe_river_tokens(state_from_pub(p)))(pub)
                logits, _, _, _, z_ten, z_deal, _ = actor_trunk_v7(
                    params, tf, gf, tok, tid, tv, compute_dtype=jnp.float32)
            elif is_v4:
                tok, tid, tv = jax.vmap(lambda p: fast_observe_river_tokens(state_from_pub(p)))(pub)
                logits, _, _, _, z_ten, z_deal = actor_trunk_v4(params, tf, gf, tok, tid, tv)
            elif is_attn:
                tok, tid, tv = jax.vmap(lambda p: fast_observe_river_tokens(state_from_pub(p)))(pub)
                if use_risk:
                    logits, _, h, x = actor_trunk_v2(params, tf, gf, tok, tid, tv)
                    z_ten, z_deal = aux_def_apply_v2(aux_def_p, h, x)
                else:
                    logits, _, _ = actor_apply_v2(params, tf, gf, tok, tid, tv)
            else:
                logits, _, _ = actor_apply(params, tf, gf)
            if use_risk and z_deal is not None:
                logits = apply_deal_in_risk(
                    logits, z_ten, z_deal, gf, pub['last_draw'],
                    alpha_sh2=r_alpha, alpha_sh1=r_alpha_sh1, alpha_tenpai=r_alpha_tp, threat_thresh=r_thresh)
            a_raw = jnp.argmax(masked_logits(logits, pub['legal_action_mask']), axis=-1).astype(jnp.int32)
            logits = apply_call_shanten_guard(logits, jax.vmap(state_from_pub)(pub), sc, guard)
            ml = masked_logits(logits, pub['legal_action_mask'])
            a = jnp.argmax(ml, axis=-1).astype(jnp.int32)
            return a, ml, a != a_raw

        def _observe_tokens(pub):
            return jax.vmap(lambda p: fast_observe_river_tokens(state_from_pub(p)))(pub)

        def _observe(pub, sc):
            return jax.vmap(lambda p: obs1(state_from_pub(p), sc))(pub)

        def _call_table(pub, sc):
            return jax.vmap(lambda p: call_shanten_table(state_from_pub(p), sc))(pub)

        self._decide = jax.jit(_decide)
        self._call_table = jax.jit(_call_table)
        self._observe = jax.jit(_observe)
        self._observe_tokens = jax.jit(_observe_tokens)
        self.compiled_buckets = set()
        self.compile_sec = 0.0

    def _bucket(self, n):
        for b in self.BUCKETS:
            if n <= b:
                return b
        return int(2 ** math.ceil(math.log2(n)))

    @staticmethod
    def _stack(pubs, size):
        pubs = list(pubs) + [pubs[0]] * (size - len(pubs))
        return {k: np.stack([p[k] for p in pubs]) for k in pubs[0]}

    def decide(self, pubs):
        """pubs: list of pub dicts -> (actions np.int32 (n,), masked logits (n, 87))."""
        n = len(pubs)
        b = self._bucket(n)
        batch = self._stack(pubs, b)
        t0 = time.perf_counter()
        a, ml, changed = self._decide(self.params, batch, self.sc)
        a = np.asarray(a)
        if b not in self.compiled_buckets:
            self.compiled_buckets.add(b)
            self.compile_sec += time.perf_counter() - t0
        if self.call_shanten_guard != 'off':
            self.guard_decisions += n
            self.guard_changed += int(np.asarray(changed)[:n].sum())
        return a[:n], np.asarray(ml)[:n]

    def call_table(self, pubs, sc):
        """call_shanten_table on the tracker-built states: (cur (n,), after (n,5), legal (n,5))."""
        n = len(pubs)
        cur, after, legal = self._call_table(self._stack(pubs, self._bucket(n)), sc)
        return np.asarray(cur)[:n], np.asarray(after)[:n], np.asarray(legal)[:n]

    def observe(self, pubs):
        batch = self._stack(pubs, self._bucket(len(pubs)))
        tf, gf = self._observe(batch, self.sc)
        return np.asarray(tf)[:len(pubs)], np.asarray(gf)[:len(pubs)]

    def observe_tokens(self, pubs):
        """River tokens (attention checkpoints): (tok_feat, tok_tile_id, tok_valid) for each pub."""
        n = len(pubs)
        tok, tid, tv = self._observe_tokens(self._stack(pubs, self._bucket(n)))
        return np.asarray(tok)[:n], np.asarray(tid)[:n], np.asarray(tv)[:n]

    def warmup(self):
        t0 = time.perf_counter()
        tr = PublicTracker(0)
        hand = ['1m', '2m', '3m', '4m', '5m', '6m', '7m', '8m', '9m', '1p', '2p', '3p', '4p']
        tr.process({'type': 'start_kyoku', 'bakaze': 'E', 'kyoku': 1, 'honba': 0, 'kyotaku': 0, 'oya': 0,
                     'scores': [25000] * 4, 'dora_marker': '1m', 'tehais': [hand] * 4})
        tr.process({'type': 'tsumo', 'actor': 0, 'pai': '5p'})
        m = np.zeros(NUM_ACTIONS, bool)
        m[[0, A_TSUMOGIRI]] = True
        self.decide([tr.pub_arrays(tr.own_hwr.copy(), mjai_to_tile('5p'), -1, m, False)])
        return time.perf_counter() - t0


# ======================================================================================================
# libriichi 'mjai-log' agent
# ======================================================================================================
class MahjaxMjaiBot:
    """libriichi Python agent (engine_type 'mjai-log') driving a Mahjax actor greedily on CPU."""

    engine_type = 'mjai-log'

    def __init__(self, policy: MahjaxPolicy, name: str = BOT_NAME, record_latency: bool = True):
        self.policy = policy
        self.name = name
        self.record_latency = record_latency
        self.player_ids = []
        self.trackers = {}
        self.game_scores = {}  # index -> final scores (this py_vs_py call)
        self.fallback_count = 0
        self.fallback_examples = []
        self.decisions = 0
        self.forced_decisions = 0
        self.model_decisions = 0
        self.stage2_queries = 0
        self.hand_mismatch = 0
        self.target_mismatch = 0
        self.pruned_by_libriichi = defaultdict(int)  # Mahjax-node-legal but libriichi-illegal (by kind)
        self.chosen_kind = defaultdict(int)
        self.call_latency_ms = []  # wall time of each react_batch call
        self.per_decision_ms = []  # react_batch wall time / #decisions in it
        self.batch_sizes = []

    # ---------------------------------------------------------------------------------- lifecycle
    def set_player_ids(self, player_ids):
        self.player_ids = [int(x) for x in player_ids]
        self.trackers = {}
        self.game_scores = {}

    def start_game(self, index):
        self.trackers[int(index)] = PublicTracker(self.player_ids[int(index)])

    def end_kyoku(self, index):
        tr = self.trackers.get(int(index))
        if tr is not None:
            tr.cursor = 0
            tr.signature = None

    def end_game(self, index, scores):
        self.game_scores[int(index)] = [int(s) for s in scores]
        self.trackers.pop(int(index), None)
        seat = self.player_ids[int(index)]
        print(f'{TAG}   hanchan done (chunk game {int(index)}, seat {seat}): scores={list(scores)} '
              f'rank={rank_of(list(scores), seat) + 1}', flush=True)

    # ---------------------------------------------------------------------------------- core
    def _fallback(self, reason: str, default: dict) -> dict:
        self.fallback_count += 1
        if len(self.fallback_examples) < 20:
            self.fallback_examples.append(reason)
        return default

    @staticmethod
    def _valid(ps, ev: dict) -> bool:
        try:
            ps.validate_reaction(json.dumps(ev))
            return True
        except Exception:
            return False

    def _discard_node(self, ps, tr: PublicTracker, seat: int, hwr: np.ndarray):
        cans = ps.last_cans
        _, mmask = ps.encode_obs(1, False)  # Mortal 46-dim mask: kuikae + riichi discard constraints
        mmask = np.asarray(mmask, bool)
        d = ps.last_self_tsumo()
        drawn = mjai_to_tile(d) if d is not None else -1
        cands = {}
        mj_only = 0
        base = mahjax_discard_base(hwr, drawn, bool(ps.self_riichi_accepted), tr.last_own_call,
                                   bool(ps.self_riichi_declared))
        for i in np.flatnonzero(base[:37]):
            if mmask[i]:
                cands[int(i)] = None
            else:
                mj_only += 1
        if base[A_TSUMOGIRI]:
            if mmask[drawn]:
                cands[A_TSUMOGIRI] = None
            else:
                mj_only += 1
        if drawn >= 0:
            if cans.can_ankan:
                for x in ps.ankan_candidates():
                    cands[37 + fold(mjai_to_tile(x))] = None
            if cans.can_kakan:
                for x in ps.kakan_candidates():
                    cands[37 + fold(mjai_to_tile(x))] = None
        if cans.can_riichi and mmask[37]:
            cands[A_RIICHI] = None
        if cans.can_tsumo_agari:
            cands[A_TSUMO] = None
        if cans.can_ryukyoku:
            cands[A_KYUUSHU] = None
        if mj_only:  # Mahjax's base node rule allowed it, libriichi's Mortal mask did not
            if drawn < 0:
                kind = 'discard_after_chi_pon'  # kuikae rule differs from Mahjax's
            elif ps.self_riichi_declared and not ps.self_riichi_accepted:
                kind = 'discard_after_reach'  # tenpai rule differs from Mahjax's _riichi
            else:
                kind = 'discard_other'
            self.pruned_by_libriichi[kind] += mj_only
        out = {}
        for a in cands:
            ev = mahjax_action_to_mjai(a, seat, hwr, drawn, -1, -1, tr.own_pons)
            if has_tiles(hwr, [mjai_to_tile(x) for x in ev.get('consumed', [])] if ev['type'] == 'ankan' else []) \
                    and self._valid(ps, ev):
                out[a] = ev
            else:
                self.pruned_by_libriichi[ev['type']] += 1
        # default legal action (only used on fallback)
        if drawn >= 0 and mmask[drawn]:
            default = {'type': 'dahai', 'actor': seat, 'pai': tile_to_mjai(drawn), 'tsumogiri': True}
        else:
            legal = [i for i in range(37) if mmask[i]]
            default = {'type': 'dahai', 'actor': seat, 'pai': tile_to_mjai(legal[0]) if legal else '?', 'tsumogiri': False}
        return [(out, drawn, -1, False)], default

    def _call_node(self, ps, tr: PublicTracker, seat: int, hwr: np.ndarray, furiten: bool):
        cans = ps.last_cans
        k = ps.last_kawa_tile()
        target = mjai_to_tile(k) if k is not None else -1
        tgt_actor = int(cans.target_actor)
        if target != tr.last_kawa:
            self.target_mismatch += 1
        stages = []
        if cans.can_ron_agari:
            ron = {A_RON: mahjax_action_to_mjai(A_RON, seat, hwr, -1, target, tgt_actor, tr.own_pons), A_PASS: {'type': 'none'}}
            ron = {a: ev for a, ev in ron.items() if self._valid(ps, ev)}
            stages.append((ron, -1, target, furiten))
        calls = {}
        if target >= 0 and (cans.can_pon or cans.can_daiminkan or cans.can_chi):
            tt = fold(target)
            if cans.can_pon:
                for a in (A_PON, A_PON_RED):
                    if a == A_PON_RED and (is_red(target) or tt not in RED_FIVE_TYPES):
                        continue
                    ev = mahjax_action_to_mjai(a, seat, hwr, -1, target, tgt_actor, tr.own_pons)
                    if has_tiles(hwr, consumed_of(ev)) and self._valid(ps, ev):
                        calls[a] = ev
            if cans.can_daiminkan:
                ev = mahjax_action_to_mjai(A_OPEN_KAN, seat, hwr, -1, target, tgt_actor, tr.own_pons)
                if has_tiles(hwr, consumed_of(ev)) and self._valid(ps, ev):
                    calls[A_OPEN_KAN] = ev
            if cans.can_chi and tt < 27:
                n = tt % 9
                for a in CHI_ACTIONS:
                    off = (a - 78) // 2
                    red = (a - 78) % 2 == 1
                    lo = n - off
                    if lo < 0 or lo + 2 > 8:
                        continue
                    run = [tt - off + j for j in range(3)]
                    others = [x for j, x in enumerate(run) if j != off]
                    if red and not any(x in RED_FIVE_TYPES for x in others):
                        continue  # no five among the consumed tiles -> no red variant (Mahjax can_red_chi)
                    flag = (cans.can_chi_low, cans.can_chi_mid, cans.can_chi_high)[off]
                    if not flag:
                        continue
                    ev = mahjax_action_to_mjai(a, seat, hwr, -1, target, tgt_actor, tr.own_pons)
                    if has_tiles(hwr, consumed_of(ev)) and self._valid(ps, ev):
                        calls[a] = ev
            if calls:
                calls[A_PASS] = {'type': 'none'}
                # after passing a RON Mahjax sets furiten_by_pass for the call prompt that follows
                stages.append((calls, -1, target, furiten or bool(cans.can_ron_agari)))
        if not stages:
            stages.append(({A_PASS: {'type': 'none'}}, -1, target, furiten))
        return stages, {'type': 'none'}

    def react_batch(self, game_states):
        t0 = time.perf_counter()
        n = len(game_states)
        results = [None] * n
        jobs = []  # (i, ps, tr, seat, hwr, stages, default)
        for i, gs in enumerate(game_states):
            idx = int(gs.game_index)
            ps = gs.state
            tr = self.trackers.get(idx)
            if tr is None:
                tr = self.trackers[idx] = PublicTracker(self.player_ids[idx])
            tr.feed(json.loads(gs.events_json))
            seat = tr.seat
            if int(ps.player_id) != seat:
                raise RuntimeError(f'seat mismatch: tracker {seat} vs PlayerState {ps.player_id}')
            hwr = hwr_from_player_state(ps)
            if not np.array_equal(hwr, tr.own_hwr):
                self.hand_mismatch += 1
            furiten = bool(ps.at_furiten)
            if ps.last_cans.can_discard:
                stages, default = self._discard_node(ps, tr, seat, hwr)
            else:
                stages, default = self._call_node(ps, tr, seat, hwr, furiten)
            jobs.append([i, ps, tr, seat, hwr, stages, default, 0])
            self.decisions += 1

        # stage loop: each job walks its stages; PASS in a RON stage moves to the call stage
        pending = jobs
        while pending:
            need_model, nxt = [], []
            for job in pending:
                i, ps, tr, seat, hwr, stages, default, si = job
                cands, last_draw, target, furiten = stages[si]
                if not cands:
                    results[i] = self._fallback(f'empty candidate set at stage {si}', default)
                    continue
                if len(cands) == 1:
                    a = next(iter(cands))
                    self.forced_decisions += 1
                    job.append(a)
                    nxt.append(job)
                    continue
                mask = np.zeros(NUM_ACTIONS, bool)
                mask[list(cands)] = True
                need_model.append((job, tr.pub_arrays(hwr, last_draw, target, mask, furiten)))
            if need_model:
                acts, _ = self.policy.decide([p for _, p in need_model])
                self.model_decisions += len(need_model)
                for (job, _), a in zip(need_model, acts):
                    job.append(int(a))
                    nxt.append(job)
            pending = []
            for job in nxt:
                i, ps, tr, seat, hwr, stages, default, si, a = job
                cands = stages[si][0]
                if a not in cands:
                    results[i] = self._fallback(f'chosen {a} not in candidates {sorted(cands)}', default)
                    continue
                if a == A_PASS and si + 1 < len(stages):
                    self.stage2_queries += 1
                    pending.append([i, ps, tr, seat, hwr, stages, default, si + 1])
                    continue
                ev = cands[a]
                if not self._valid(ps, ev):
                    results[i] = self._fallback(f'validate_reaction rejected {ev}', default)
                    continue
                self.chosen_kind[ev['type'] if ev['type'] != 'hora' else ('tsumo' if a == A_TSUMO else 'ron')] += 1
                results[i] = ev
        out = [json.dumps(r) for r in results]
        if self.record_latency and n:
            dt = (time.perf_counter() - t0) * 1000.0
            self.call_latency_ms.append(dt)
            self.per_decision_ms.append(dt / n)
            self.batch_sizes.append(n)
        return out

    def summary(self) -> dict:
        def q(xs, p):
            return round(float(np.quantile(np.asarray(xs), p)), 3) if xs else 0.0
        return {
            'decisions': self.decisions,
            'model_decisions': self.model_decisions,
            'forced_decisions': self.forced_decisions,
            'ron_then_call_stage2_queries': self.stage2_queries,
            'fallback_count': self.fallback_count,
            'fallback_examples': self.fallback_examples,
            'own_hand_tracker_mismatch': self.hand_mismatch,
            'target_tracker_mismatch': self.target_mismatch,
            'pruned_by_libriichi': dict(self.pruned_by_libriichi),
            'chosen_kind': dict(self.chosen_kind),
            'latency_ms': {
                'per_decision_p50': q(self.per_decision_ms, 0.5),
                'per_decision_p99': q(self.per_decision_ms, 0.99),
                'react_batch_call_p50': q(self.call_latency_ms, 0.5),
                'react_batch_call_p99': q(self.call_latency_ms, 0.99),
                'react_batch_call_max': round(float(max(self.call_latency_ms)), 3) if self.call_latency_ms else 0.0,
                'mean_batch_size': round(float(np.mean(self.batch_sizes)), 2) if self.batch_sizes else 0.0,
                'calls': len(self.call_latency_ms),
            },
            'jit_buckets_compiled': sorted(self.policy.compiled_buckets),
            'jit_compile_sec': round(self.policy.compile_sec, 2),
        }


# ======================================================================================================
# Mortal (frozen, CPU)
# ======================================================================================================
def load_mortal_engine(ckpt_path: str, agari_guard: bool, mortal_device: str = 'cpu'):
    import torch
    from model import Brain, DQN
    from engine import MortalEngine

    dev = torch.device(mortal_device)
    if dev.type == 'cpu':
        torch.set_num_threads(max(1, os.cpu_count() or 1))
    state = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    cfg = state['config']
    version = int(cfg['control'].get('version', 1))
    if version != 4:
        raise ValueError(f'expected Mortal V4 checkpoint, got version {version}')
    brain = Brain(version=version, conv_channels=cfg['resnet']['conv_channels'], num_blocks=cfg['resnet']['num_blocks']).eval()
    dqn = DQN(version=version).eval()
    brain.load_state_dict(state['mortal'])
    dqn.load_state_dict(state['current_dqn'])
    engine = MortalEngine(
        brain, dqn, is_oracle=False, version=version, device=dev, stochastic_latent=False,
        enable_amp=(dev.type == 'cuda'), enable_quick_eval=False, enable_rule_based_agari_guard=agari_guard, name=MORTAL_NAME,
        boltzmann_epsilon=0, boltzmann_temp=1, top_p=1,
    )
    info = {'version': version, 'conv_channels': cfg['resnet']['conv_channels'], 'num_blocks': cfg['resnet']['num_blocks'],
            'torch': torch.__version__, 'device': str(dev), 'threads': torch.get_num_threads(), 'agari_guard': agari_guard, 'greedy': True}
    return engine, info


# ======================================================================================================
# Log telemetry (post-hoc, finished games only -- never fed back to the bot)
# ======================================================================================================
def kyoku_telemetry_from_logs(log_dir: str):
    files = sorted(glob.glob(os.path.join(log_dir, '*.json.gz')))
    agg = {'mahjax': defaultdict(float), 'mortal': defaultdict(float)}
    per_game = {}
    for fp in files:
        base = os.path.basename(fp)
        seed, key, split = base[:-len('.json.gz')].split('_')
        with gzip.open(fp, 'rt') as fh:
            evs = [json.loads(line) for line in fh if line.strip()]
        names = evs[0].get('names', [])
        cur = None
        for ev in evs:
            t = ev.get('type')
            if t == 'start_kyoku':
                cur = {'win': [0] * 4, 'tsumo': [0] * 4, 'dealin': [0] * 4, 'riichi': [0] * 4, 'call': [0] * 4,
                       'win_pts': [0] * 4, 'dealin_pts': [0] * 4, 'ryukyoku': 0}
            elif cur is None:
                continue
            elif t == 'hora':
                a, tg = int(ev['actor']), int(ev['target'])
                d = ev.get('deltas') or [0] * 4
                cur['win'][a] = 1
                cur['win_pts'][a] += int(d[a])
                if a == tg:
                    cur['tsumo'][a] = 1
                else:
                    cur['dealin'][tg] = 1
                    cur['dealin_pts'][tg] += int(d[tg])
            elif t == 'reach':
                cur['riichi'][int(ev['actor'])] = 1
            elif t in ('chi', 'pon', 'daiminkan'):
                cur['call'][int(ev['actor'])] = 1
            elif t == 'ryukyoku':
                cur['ryukyoku'] = 1
            elif t == 'end_kyoku':
                for s in range(4):
                    who = 'mahjax' if (s < len(names) and names[s] == BOT_NAME) else 'mortal'
                    g = agg[who]
                    g['kyoku'] += 1
                    for k in ('win', 'tsumo', 'dealin', 'riichi', 'call', 'win_pts', 'dealin_pts'):
                        g[k] += cur[k][s]
                    g['ryukyoku'] += cur['ryukyoku']
                cur = None
        per_game[(int(seed), split)] = {'names': names}
    return agg, per_game


def finalize_telemetry(g) -> dict:
    n = max(g.get('kyoku', 0.0), 1.0)
    w = max(g.get('win', 0.0), 1.0)
    d = max(g.get('dealin', 0.0), 1.0)
    return {
        'kyoku': int(g.get('kyoku', 0)),
        'win_rate': round(g.get('win', 0) / n, 4),
        'tsumo_rate': round(g.get('tsumo', 0) / n, 4),
        'deal_in_rate': round(g.get('dealin', 0) / n, 4),
        'riichi_rate': round(g.get('riichi', 0) / n, 4),
        'call_rate': round(g.get('call', 0) / n, 4),
        'ryukyoku_rate': round(g.get('ryukyoku', 0) / n, 4),
        'avg_win_points': round(g.get('win_pts', 0) / w, 1),
        'avg_deal_in_points': round(g.get('dealin_pts', 0) / d, 1),
    }


# ======================================================================================================
# Statistics
# ======================================================================================================
def rank_of(scores, seat) -> int:
    """libriichi ``Rankings::new``: stable sort by -score, ties -> lower seat index ranks higher. 0-based."""
    order = sorted(range(4), key=lambda i: -scores[i])
    return order.index(seat)


def t_crit_975(df):
    try:
        from scipy.stats import t as _t
        return float(_t.ppf(0.975, df))
    except Exception:
        z = 1.959963985
        return (z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2)
                + (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * df ** 3))


def block_stats(block_ranks: np.ndarray, block_pts: np.ndarray, reps: int = 10000, seed: int = 20261203) -> dict:
    n = len(block_ranks)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(reps, n))
    br = block_ranks[idx].mean(axis=1)
    bp = block_pts[idx].mean(axis=1)
    p_ge, p_le = float((br >= 2.5).mean()), float((br <= 2.5).mean())
    out = {
        'blocks': int(n),
        'hanchans': int(n * 4),
        'mean_rank': float(block_ranks.mean()),
        'rank_delta_vs_2.5': float(block_ranks.mean() - 2.5),
        'rank_ci95_bootstrap': [float(np.quantile(br, 0.025)), float(np.quantile(br, 0.975))],
        'p_two_sided_bootstrap': min(1.0, 2.0 * min(p_ge, p_le)),
        'mean_tenhou_pt': float(block_pts.mean()),
        'tenhou_pt_ci95_bootstrap': [float(np.quantile(bp, 0.025)), float(np.quantile(bp, 0.975))],
    }
    if n >= 2:
        tc = t_crit_975(n - 1)
        for key, arr in (('rank', block_ranks), ('tenhou_pt', block_pts)):
            se = float(arr.std(ddof=1) / math.sqrt(n))
            out[f'{key}_ci95_t'] = [float(arr.mean() - tc * se), float(arr.mean() + tc * se)]
    return out


# ======================================================================================================
# Arena run
# ======================================================================================================
def run_arena(bot: MahjaxMjaiBot, mortal_engine, blocks: int, chunk_blocks: int, seed_start: int, seed_key: int,
              keep_logs_dir: str | None = None):
    from libriichi.arena import OneVsThree

    games = []  # dicts: seed, seat, scores, rank
    rank_counts = [0, 0, 0, 0]
    agg = {'mahjax': defaultdict(float), 'mortal': defaultdict(float)}
    t0 = time.perf_counter()
    done = 0
    while done < blocks:
        cur = min(chunk_blocks, blocks - done)
        s0 = seed_start + done
        with tempfile.TemporaryDirectory(prefix='mjx_mortal_') as tmp:
            log_dir = keep_logs_dir or tmp
            arena = OneVsThree(disable_progress_bar=True, log_dir=log_dir)
            rk = arena.py_vs_py(challenger=bot, champion=mortal_engine, seed_start=(s0, seed_key), seed_count=cur)
            a, _ = kyoku_telemetry_from_logs(log_dir)
            for who in agg:
                for k, v in a[who].items():
                    agg[who][k] += v
            if keep_logs_dir:  # avoid double counting next chunk
                for fp in glob.glob(os.path.join(log_dir, '*.json.gz')):
                    os.replace(fp, fp + '.done')
        chunk_counts = [0, 0, 0, 0]
        for idx in range(cur * 4):
            scores = bot.game_scores.get(idx)
            if scores is None:
                raise RuntimeError(f'missing end_game for game index {idx} in chunk starting at seed {s0}')
            seat = idx % 4
            r = rank_of(scores, seat)
            chunk_counts[r] += 1
            games.append({'seed': s0 + idx // 4, 'seat': seat, 'scores': scores, 'rank': r + 1})
        if [int(x) for x in rk] != chunk_counts:
            raise RuntimeError(f'rank cross-check failed: libriichi {list(rk)} vs end_game {chunk_counts}')
        for i in range(4):
            rank_counts[i] += chunk_counts[i]
        done += cur
        ranks = np.array([g['rank'] for g in games], np.float64)
        print(f'{TAG} [{done}/{blocks} blocks = {done * 4} hanchans] cum_mean_rank={ranks.mean():.4f} '
              f'cum_tenhou_pt={np.mean(TENHOU_PT[(ranks - 1).astype(int)]):+.2f} rankings={rank_counts} '
              f'fallback={bot.fallback_count} decisions={bot.decisions} ({time.perf_counter() - t0:.1f}s)', flush=True)
    return games, rank_counts, agg, time.perf_counter() - t0


def summarize_games(games, rank_counts):
    by_seed = defaultdict(list)
    for g in games:
        by_seed[g['seed']].append(g['rank'])
    seeds = sorted(by_seed)
    block_ranks = np.array([np.mean(by_seed[s]) for s in seeds], np.float64)
    block_pts = np.array([np.mean([TENHOU_PT[r - 1] for r in by_seed[s]]) for s in seeds], np.float64)
    stats = block_stats(block_ranks, block_pts)
    total = max(sum(rank_counts), 1)
    by_seat = {}
    for seat in range(4):
        rs = [g['rank'] for g in games if g['seat'] == seat]
        by_seat[str(seat)] = round(float(np.mean(rs)), 4) if rs else None
    return {
        'stats': stats,
        'rank_distribution_1234': rank_counts,
        'rank_rate_1234': [round(c / total, 4) for c in rank_counts],
        'mean_rank_by_start_seat': by_seat,
        'block_seeds': seeds,
        'block_ranks': block_ranks.tolist(),
        'block_pts': block_pts.tolist(),
    }


# ======================================================================================================
# Self-test: parity against the true Mahjax env
# ======================================================================================================
_PARITY_FIELDS = {
    'players': ('melds', 'river', 'riichi', 'riichi_declared', 'ippatsu', 'is_hand_concealed', 'meld_counts', 'discard_counts'),
    'round_state': ('round', 'honba', 'kyotaku', 'seat_wind', 'score', 'last_player', 'target', 'dora_indicators'),
}


def _mjai_equal(ours: dict, ref: dict) -> bool:
    if ours.get('type') != ref.get('type'):
        return False
    for k in ('actor', 'target', 'tsumogiri'):
        if k in ours and k in ref and ours[k] != ref[k]:
            return False
    if 'pai' in ours and ours['pai'] != ref.get('pai'):
        return False
    if 'consumed' in ours and sorted(ours['consumed']) != sorted(ref.get('consumed', [])):
        return False
    return True


def _new_round(pre, post) -> bool:
    """A fresh deal is visible as a live (not settled) state whose round / honba changed or whose history restarted."""
    if bool(post.terminated) or RULES.is_round_over(post):
        return False
    a, b = pre.round_state, post.round_state
    return (int(a.round), int(a.honba)) != (int(b.round), int(b.honba)) or int(b.round_step) < int(a.round_step) \
        or RULES.is_round_over(pre)


def parity_selftest(policy: MahjaxPolicy, n_games: int, max_steps: int, seed: int) -> dict:
    """Replay real Mahjax red_4p hanchans; compare the tracker-built state / features / action mapping with the
    TRUE env state at every decision of the current player."""
    from mahjax.ui import mjai as mj
    from mahjax.ui.rules import shared_env, shared_step_fn

    env = shared_env('red_4p', 'half')
    step_fn = shared_step_fn('red_4p', 'half')
    ref_obs = jax.jit(lambda st, sc: policy.obs1(st, sc))
    ref_tok = jax.jit(fast_observe_river_tokens) if policy.is_attn else None
    ref_call = jax.jit(call_shanten_table)
    sc_call = policy.sc if policy.sc.shape[0] > 9 else load_shanten_cache_flat()
    rng = np.random.default_rng(seed)
    res = {'decisions': 0, 'feature_mismatch': 0, 'max_abs_diff_tile': 0.0, 'max_abs_diff_glob': 0.0,
           'field_mismatch': defaultdict(int), 'history_mismatch': 0, 'wall_mismatch': 0, 'action_map_checked': 0,
           'action_map_mismatch': 0, 'own_hand_mismatch': 0, 'examples': [], 'meld_code_checks': 0,
           'discard_mask_checked': 0, 'discard_mask_mismatch': 0, 'token_mismatch': 0, 'token_checked': 0,
           'kinds': defaultdict(int), 'call_shanten_checked': 0, 'call_shanten_mismatch': 0, 'call_nodes': 0,
           'call_kind_legal': [0] * 5, 'call_kind_advance': [0] * 5}
    from mahjax.common.meld import Meld
    for g in range(n_games):
        key = jax.random.PRNGKey(seed + g)
        state = jax.device_get(env.init(jax.random.fold_in(key, 0)))
        trackers = [PublicTracker(s) for s in range(4)]

        def feed(evs):
            for tr in trackers:
                for ev in evs:
                    tr.process(ev)

        feed(mj.start_kyoku_events(RULES, state))
        step = 0
        while not bool(state.terminated) and step < max_steps:
            if RULES.is_round_over(state):
                pre = state
                state = jax.device_get(step_fn(state, jnp.int32(RULES.DUMMY), jax.random.fold_in(key, step + 1)))
                step += 1
                if _new_round(pre, state):
                    feed(mj.start_kyoku_events(RULES, state))
                continue
            c = int(state.current_player)
            mask = np.asarray(state.legal_action_mask, bool)
            legal = np.flatnonzero(mask)
            tr = trackers[c]
            hwr = np.asarray(state.players.hand_with_red[c], np.int32)
            if not np.array_equal(hwr, tr.own_hwr):
                res['own_hand_mismatch'] += 1
            last_draw = int(state.round_state.last_draw)  # own draw (fast_observe masks it at non-draw nodes)
            target = tr.last_kawa if int(state.round_state.target) >= 0 else -1
            pub = tr.pub_arrays(hwr, last_draw, target, mask, False)
            pub['furiten_by_discard'][c] = bool(state.players.furiten_by_discard[c])
            pub['furiten_by_pass'][c] = bool(state.players.furiten_by_pass[c])
            # ---- field-level parity
            for grp, fields in _PARITY_FIELDS.items():
                true_g = getattr(state, grp)
                for f in fields:
                    if not np.array_equal(np.asarray(getattr(true_g, f)), np.asarray(pub[f]).astype(np.asarray(getattr(true_g, f)).dtype)):
                        res['field_mismatch'][f] += 1
            is_dn = bool(mask[:37].any() or mask[A_TSUMOGIRI])
            if is_dn:
                own_draw = last_draw if int(state.round_state.target) < 0 and last_draw >= 0 and \
                    tr.last_own_call is None else -1
                base = mahjax_discard_base(hwr, own_draw, bool(state.players.riichi[c]), tr.last_own_call,
                                           bool(state.players.riichi_declared[c]))
                sel = np.r_[np.arange(37), A_TSUMOGIRI]
                res['discard_mask_checked'] += 1
                if not np.array_equal(base[sel], mask[sel]):
                    res['discard_mask_mismatch'] += 1
                    if len(res['examples']) < 10:
                        res['examples'].append({'discard_mask': True, 'ours': np.flatnonzero(base[sel]).tolist(),
                                                'true': np.flatnonzero(mask[sel]).tolist()})
            n_h = int(state.round_state.round_step)
            if not np.array_equal(np.asarray(state.round_state.action_history)[:, :n_h], pub['action_history'][:, :n_h]) \
                    or int(pub['round_step']) != n_h:
                res['history_mismatch'] += 1
            wall_true = int(state.round_state.next_deck_ix) - int(state.round_state.last_deck_ix) + 1
            wall_ours = int(pub['next_deck_ix']) - int(pub['last_deck_ix']) + 1
            if wall_true != wall_ours:
                res['wall_mismatch'] += 1
            # ---- full feature parity (TRUE env state vs tracker-built state)
            tf_ref, gf_ref = ref_obs(jax.device_put(state), policy.sc)
            tf, gf = policy.observe([pub])
            dt = float(np.max(np.abs(np.asarray(tf_ref) - tf[0])))
            dg = float(np.max(np.abs(np.asarray(gf_ref) - gf[0])))
            res['max_abs_diff_tile'] = max(res['max_abs_diff_tile'], dt)
            res['max_abs_diff_glob'] = max(res['max_abs_diff_glob'], dg)
            if dt > 0.0 or dg > 0.0:
                res['feature_mismatch'] += 1
                if len(res['examples']) < 5:
                    bad_c = np.flatnonzero(np.abs(np.asarray(tf_ref) - tf[0]).max(0) > 0).tolist()
                    bad_g = np.flatnonzero(np.abs(np.asarray(gf_ref) - gf[0]) > 0).tolist()
                    res['examples'].append({'game': g, 'step': step, 'tile_channels': bad_c, 'glob_dims': bad_g})
            if ref_tok is not None:  # river-token parity (attention checkpoints)
                rt = ref_tok(jax.device_put(state))
                ot = policy.observe_tokens([pub])
                res['token_checked'] += 1
                if not all(np.array_equal(np.asarray(r), o[0]) for r, o in zip(rt, ot)):
                    res['token_mismatch'] += 1
                    if len(res['examples']) < 10:
                        res['examples'].append({'game': g, 'step': step, 'token_mismatch': True})
            # ---- call-shanten table parity (v6 features + guard inputs), for every actor version
            rc = [np.asarray(x) for x in ref_call(jax.device_put(state), sc_call)]
            oc = [x[0] for x in policy.call_table([pub], sc_call)]
            res['call_shanten_checked'] += 1
            if not all(np.array_equal(r, o) for r, o in zip(rc, oc)):
                res['call_shanten_mismatch'] += 1
                if len(res['examples']) < 10:
                    res['examples'].append({'game': g, 'step': step, 'call_shanten_true': [r.tolist() for r in rc],
                                            'call_shanten_ours': [o.tolist() for o in oc]})
            if rc[2].any():
                res['call_nodes'] += 1
                for k in range(5):
                    res['call_kind_legal'][k] += int(rc[2][k])
                    res['call_kind_advance'][k] += int(rc[2][k] and rc[1][k] < rc[0])
            res['decisions'] += 1
            # ---- choose an action: the actor itself (greedy on OUR features) with eps-random exploration,
            #      so riichi / hora / kans / calls all occur at realistic rates
            if rng.random() < 0.1:
                a = int(rng.choice(legal))
            else:
                a = int(policy.decide([pub])[0][0])
            pre = state
            state = jax.device_get(step_fn(state, jnp.int32(a), jax.random.fold_in(key, step + 1)))
            step += 1
            evs = mj.encode_step(RULES, pre, a, state)
            # ---- action mapping parity vs Mahjax's own encoder
            if a not in (A_PASS, RULES.DUMMY):
                ours = mahjax_action_to_mjai(a, c, hwr, last_draw, int(pre.round_state.target),
                                             int(pre.round_state.last_player), tr.own_pons)
                ref = None
                want = {'none': None}.get(ours['type'], ours['type'])
                for ev in evs:
                    if ev.get('type') == want and (ev.get('actor', c) == c):
                        ref = ev
                        break
                res['action_map_checked'] += 1
                res['kinds'][ours['type']] += 1
                if ref is None or not _mjai_equal(ours, ref):
                    res['action_map_mismatch'] += 1
                    if len(res['examples']) < 10:
                        res['examples'].append({'action': a, 'ours': ours, 'ref': ref})
            feed(evs)
            if _new_round(pre, state):  # e.g. KYUUSHU deals the next round inside the same step (no DUMMY)
                feed(mj.start_kyoku_events(RULES, state))
        # Meld code replica vs Meld.init on every meld seen in the last state
        for p in range(4):
            for m in np.asarray(state.players.melds[p]):
                if int(m) == _EMPTY_MELD:
                    continue
                act = int(m) & 0x7F
                tgt = (int(m) >> 7) & 0x3F
                red = (int(m) >> 15) & 1
                src = (int(m) >> 13) & 0b11
                tgt_r = red_of(tgt) if red else tgt
                ref_code = int(Meld.init(jnp.int32(act), jnp.int32(tgt_r), jnp.int32(src)))
                res['meld_code_checks'] += 1
                if ref_code != meld_code(act, tgt_r, src):
                    res['field_mismatch']['meld_code_replica'] += 1
        print(f'{TAG} [parity] game {g + 1}/{n_games}: decisions={res["decisions"]} feature_mismatch={res["feature_mismatch"]} '
              f'action_map_mismatch={res["action_map_mismatch"]} fields={dict(res["field_mismatch"])}', flush=True)
    res['field_mismatch'] = dict(res['field_mismatch'])
    res['kinds'] = dict(res['kinds'])
    res['passed'] = (res['feature_mismatch'] == 0 and not res['field_mismatch'] and res['history_mismatch'] == 0
                     and res['wall_mismatch'] == 0 and res['action_map_mismatch'] == 0 and res['own_hand_mismatch'] == 0
                     and res['discard_mask_mismatch'] == 0 and res['token_mismatch'] == 0
                     and res['call_shanten_mismatch'] == 0 and res['decisions'] > 0)
    return res


def notation_selftest() -> dict:
    """Tile notation round trip + fast_mahjax indicator->dora == Mahjax UI ``dora_of`` for all 37 ids."""
    bad_tile = sum(1 for t in range(37) if mjai_to_tile(tile_to_mjai(t)) != t)
    bad_dora = sum(1 for t in range(37) if int(dora_indicator_to_dora(jnp.int32(t))) != int(dora_of(t)))
    return {'tile_roundtrip_bad': bad_tile, 'dora_map_bad': bad_dora, 'passed': bad_tile == 0 and bad_dora == 0}


# ======================================================================================================
# main
# ======================================================================================================
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--actor-params', required=True, help='Mahjax actor .pkl (actor_params_B / Bplus / Bplusplus)')
    ap.add_argument('--mortal-ckpt', default='', help='mortal_582500.pth (default: /content or repo checkpoints)')
    ap.add_argument('--blocks', type=int, default=25, help='Duplicate blocks (x4 seat rotations = hanchans)')
    ap.add_argument('--chunk-blocks', type=int, default=5, help='blocks per libriichi py_vs_py call (progress granularity)')
    ap.add_argument('--seed-start', type=int, default=1_000_000, help='first block seed (unseen by any training/holdout run)')
    ap.add_argument('--seed-key', type=int, default=2026120301)
    ap.add_argument('--out-json', required=True)
    ap.add_argument('--mortal-device', default='cpu', choices=['cpu', 'cuda'], help='PyTorch device for Mortal V4 inference')
    ap.add_argument('--mortal-agari-guard', action='store_true', help='Mortal rule-based agari guard (default off, as in oracle holdout)')
    ap.add_argument('--self-test', action='store_true',
                    help='parity test vs true Mahjax states + 1-block libriichi smoke (fallback_count must be 0)')
    ap.add_argument('--parity-games', type=int, default=2)
    ap.add_argument('--parity-max-steps', type=int, default=3000)
    ap.add_argument('--parity-seed', type=int, default=777)
    ap.add_argument('--skip-arena', action='store_true', help='with --self-test: parity only (no Mortal games)')
    ap.add_argument('--keep-logs', default='', help='optional dir to keep libriichi game logs')
    ap.add_argument('--aux-def-critic-params', default='',
                    help='optional critic pkl to load ONLY public-input aux_def head for risk-aware decoding')
    ap.add_argument('--risk-alpha', type=float, default=0.0,
                    help='deal-in risk penalty weight on shanten>=2 (or all non-tenpai if --risk-alpha-sh1<0)')
    ap.add_argument('--risk-alpha-sh1', type=float, default=-1.0,
                    help='deal-in risk penalty weight specifically on 1-shanten (<0 = same as --risk-alpha)')
    ap.add_argument('--risk-alpha-tenpai', type=float, default=0.0,
                    help='deal-in risk penalty weight on tenpai discards (0 = disabled)')
    ap.add_argument('--risk-threat-thresh', type=float, default=0.0,
                    help='minimum max opponent tenpai probability to activate risk penalty')
    ap.add_argument('--call-shanten-guard', choices=GUARD_MODES, default='off',
                    help='mask PON/CHI/OPEN_KAN that do not lower shanten at nodes where PASS is legal '
                         '(advance_or_tenpai also keeps tenpai-preserving calls from tenpai); see call_shanten.py')
    ap.add_argument('--drop-greedy-ukeire', action='store_true',
                    help='zero out TC_UKEIRE (40) & TC_MAX_UKEIRE_MIN_SHANTEN (41) before actor inference')
    ap.add_argument('--allow-oracle-eval', action='store_true',
                    help='acknowledge an OMNISCIENT v7_oracle checkpoint. The libriichi / mjai bridge still refuses it '
                         '(no hidden information in mjai); the refusal is recorded in --out-json with '
                         'IS_ORACLE_CHEAT_MODEL=true. Oracle actors are evaluated only inside the phase2d trainer.')
    return ap.parse_args()


def default_mortal_ckpt():
    for p in ('/content/mortal_582500.pth', str(_HERE.parent / 'checkpoints/teacher-mortal-582500/mortal_582500.pth')):
        if Path(p).exists():
            return p
    return ''


def main():
    args = parse_args()
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    print(f'{TAG} python={platform.python_version()} jax={jax.__version__} devices={jax.devices()} '
          f'cpus={os.cpu_count()}', flush=True)

    try:
        policy = MahjaxPolicy(args.actor_params, aux_def_critic_path=args.aux_def_critic_params,
                              risk_alpha=args.risk_alpha, risk_alpha_sh1=args.risk_alpha_sh1,
                              risk_alpha_tenpai=args.risk_alpha_tenpai,
                              risk_threat_thresh=args.risk_threat_thresh,
                              call_shanten_guard=args.call_shanten_guard,
                              drop_greedy_ukeire=args.drop_greedy_ukeire,
                              allow_oracle_eval=args.allow_oracle_eval)
    except OracleCheckpointError as e:
        out.write_text(json.dumps({
            'IS_ORACLE_CHEAT_MODEL': True, 'refused': True, 'reason': str(e), 'args': vars(args),
            'actor': {'path': args.actor_params, 'sha256': sha256_file(args.actor_params)}}, indent=2))
        print(f'{TAG} REFUSED: {e}', flush=True)
        raise
    print(f'{TAG} call_shanten_guard={args.call_shanten_guard}', flush=True)
    print(f'{TAG} actor={args.actor_params} obs_version={policy.obs_version} dims(tile_ch, glob)={policy.dims} '
          f'river_attn={policy.is_attn} arch={policy.arch} params={policy.n_params:,}', flush=True)
    wu = policy.warmup()
    print(f'{TAG} JIT warmup (bucket 1) {wu:.1f}s', flush=True)

    report = {
        'args': vars(args),
        'actor': {'path': args.actor_params, 'sha256': sha256_file(args.actor_params), 'obs_version': policy.obs_version,
                  'obs_dims': list(policy.dims), 'river_attn': policy.is_attn, 'arch': policy.arch,
                  'n_params': policy.n_params},
        'protocol': '1v3 Duplicate (libriichi OneVsThree): each block seed played 4x, challenger rotated over seats 0..3',
        'tenhou_pt_table': TENHOU_PT.tolist(),
        'env': {'python': platform.python_version(), 'jax': jax.__version__, 'cpus': os.cpu_count()},
        'provenance': {'git': git_provenance(_HERE), 'script_sha256': sha256_file(__file__),
                       'module_sha256s': module_sha256s(_HERE),
                       'mahjax': mahjax_provenance('red_4p')},
    }
    ok = True

    if args.self_test:
        report['self_test'] = {'notation': notation_selftest()}
        print(f'{TAG} [self-test] notation: {report["self_test"]["notation"]}', flush=True)
        par = parity_selftest(policy, args.parity_games, args.parity_max_steps, args.parity_seed)
        report['self_test']['parity'] = par
        print(f'{TAG} [self-test] parity: passed={par["passed"]} decisions={par["decisions"]} '
              f'max|dtile|={par["max_abs_diff_tile"]} max|dglob|={par["max_abs_diff_glob"]} '
              f'action_map={par["action_map_checked"]}/{par["action_map_mismatch"]} mismatch '
              f'discard_mask={par["discard_mask_checked"]}/{par["discard_mask_mismatch"]} mismatch '
              f'river_tokens={par["token_checked"]}/{par["token_mismatch"]} mismatch '
              f'call_shanten={par["call_shanten_checked"]}/{par["call_shanten_mismatch"]} mismatch '
              f'(call_nodes={par["call_nodes"]} legal={par["call_kind_legal"]} advance={par["call_kind_advance"]}) '
              f'kinds={par["kinds"]}', flush=True)
        ok = ok and par['passed'] and report['self_test']['notation']['passed']
        if args.skip_arena:
            out.write_text(json.dumps(report, indent=2))
            print(f'{TAG} SELF-TEST {"PASSED" if ok else "FAILED"} (parity only) -> {out}', flush=True)
            sys.exit(0 if ok else 1)
        args.blocks = 1
        args.chunk_blocks = 1

    ckpt = args.mortal_ckpt or default_mortal_ckpt()
    if not ckpt:
        raise FileNotFoundError('mortal_582500.pth not found; pass --mortal-ckpt')
    mortal, minfo = load_mortal_engine(ckpt, args.mortal_agari_guard, args.mortal_device)
    minfo['path'] = ckpt
    minfo['sha256'] = sha256_file(ckpt)
    report['mortal'] = minfo
    print(f'{TAG} Mortal loaded: {minfo}', flush=True)

    policy.guard_decisions = policy.guard_changed = 0  # count arena decisions only (not warmup / parity replay)
    bot = MahjaxMjaiBot(policy)
    games, rank_counts, agg, arena_sec = run_arena(bot, mortal, args.blocks, args.chunk_blocks, args.seed_start,
                                                   args.seed_key, args.keep_logs or None)
    summ = summarize_games(games, rank_counts)
    report.update(summ)
    report['games'] = games
    report['telemetry'] = {'mahjax_per_kyoku': finalize_telemetry(agg['mahjax']),
                           'mortal_ref_per_kyoku': finalize_telemetry(agg['mortal'])}
    report['bridge'] = bot.summary()
    report['call_shanten_guard'] = {'mode': args.call_shanten_guard, 'model_decisions': policy.guard_decisions,
                                    'argmax_changed': policy.guard_changed}
    report['arena_sec'] = round(arena_sec, 1)
    report['elapsed_sec'] = round(time.perf_counter() - t_start, 1)
    if args.self_test:
        st_ok = bot.fallback_count == 0 and bot.hand_mismatch == 0 and bot.target_mismatch == 0
        report['self_test']['arena_smoke'] = {'passed': st_ok, 'fallback_count': bot.fallback_count,
                                              'own_hand_tracker_mismatch': bot.hand_mismatch,
                                              'target_tracker_mismatch': bot.target_mismatch}
        ok = ok and st_ok
        report['self_test']['passed'] = ok
    out.write_text(json.dumps(report, indent=2))
    s = report['stats']
    print(f'{TAG} DONE: mean_rank={s["mean_rank"]:.4f} CI95(boot)={s["rank_ci95_bootstrap"]} '
          f'tenhou_pt={s["mean_tenhou_pt"]:+.2f} CI95(boot)={s["tenhou_pt_ci95_bootstrap"]} '
          f'rankings={rank_counts} fallback={bot.fallback_count}', flush=True)
    print(f'{TAG} telemetry: {json.dumps(report["telemetry"])}', flush=True)
    print(f'{TAG} bridge: {json.dumps({k: v for k, v in report["bridge"].items() if k != "fallback_examples"})}', flush=True)
    print(f'{TAG} report -> {out}', flush=True)
    if args.self_test:
        print(f'{TAG} SELF-TEST {"PASSED" if ok else "FAILED"}', flush=True)
        sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
