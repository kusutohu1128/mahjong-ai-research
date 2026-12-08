"""RiichiLab (riichi.dev) WebSocket bot client + local RiichiEnv validator for pure zero-base Mahjax actors.

The decision core is NOT re-implemented: it reuses, from ``eval_vs_mortal_libriichi.py``,
``PublicTracker`` (leak-free public-state reconstruction from mjai events), ``MahjaxPolicy`` (v1..v6 MLP /
B++ v2/v3 attention / v4 def-gated / v6 Soft-MoE checkpoints, ``--call-shanten-guard`` incl.
``advance_normal_or_yakuhai``, ``risk_decode`` via ``--risk-alpha``), ``mahjax_discard_base`` (Mahjax discard
node rules) and ``mahjax_action_to_mjai`` (Mahjax action id -> mjai). The only thing that changes vs the
libriichi bridge is the *legality oracle*: libriichi ``PlayerState.validate_reaction`` is replaced by riichienv
``Observation.select_action_from_mjai`` against ``Observation.legal_actions()``.

Candidate set per node = Mahjax node rules on our own hand  INTERSECT  riichienv legality, exactly as in
``MahjaxMjaiBot`` (RON/PASS stage first, then calls + PASS after a passed RON, with furiten set as Mahjax does).
The chosen candidate is answered with the matched, verified-legal ``riichienv.Action`` (its ``to_mjai()``).
ZERO-CHOMBO safety net: any mapping failure / exception picks a guaranteed-legal action from
``obs.legal_actions()`` (PASS if legal, else tsumogiri, else the first legal discard, else the first legal action)
and increments ``fallback_count``.

Event feeding (riichienv 0.4.x)
-------------------------------
``Observation.new_events()`` (list[str]) and the ``Observation.events`` property (list[dict]) carry the same
list. In riichienv 0.4.10's ``GameState.get_observation`` that list is the per-player *delta* since that player's
previous observation (other seats' ``tsumo`` masked to ``"?"``, other ``tehais`` masked), but a server may also
send the full kyoku / game history, and the same observation may be presented twice (e.g. a base64 round trip).
The agent therefore keeps the canonical (sorted-key) JSON of every event it has fed this game and feeds only the
part of each new list that does not overlap the tail of that history (largest suffix/prefix overlap). Real mjai
streams never contain two identical consecutive events, so a zero-overlap delta is never mistaken for a repeat.
A ``start_game`` event resets the game; a ``start_kyoku`` event resets the round inside ``PublicTracker``.

CLI
---
* ``--mode local-test``: ``--games N`` 4-player hanchans in ``riichienv.RiichiEnv('4p-red-half')``; seat 0 =
  Mahjax, seats 1..3 = ``RandomAgent`` (or ``--opponent tsumogiri``). Prints rank, score, decisions,
  fallback_count, chombo and p50/p99 latency.
* ``--mode validate``: one session on ``wss://game.riichi.dev/ws/validate``.
* ``--mode ranked``: ``wss://game.riichi.dev/ws/ranked``, ``--games N`` (0 = forever) with exponential reconnect
  backoff; each completed match is appended to ``--log-jsonl``.
The Bearer token comes from ``--token`` or ``$RIICHILAB_BOT_TOKEN`` and is never printed or logged.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

os.environ.setdefault('JAX_PLATFORMS', 'cpu')  # CPU-only inference (set before importing jax)

import numpy as np  # noqa: E402

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import riichienv  # noqa: E402
from riichienv import Observation, RiichiEnv  # noqa: E402

from eval_vs_mortal_libriichi import (  # noqa: E402  (battle-tested bridge pieces, reused as-is)
    A_KYUUSHU,
    A_OPEN_KAN,
    A_PASS,
    A_PON,
    A_PON_RED,
    A_RIICHI,
    A_RON,
    A_TSUMO,
    A_TSUMOGIRI,
    CHI_ACTIONS,
    NUM_ACTIONS,
    RED_FIVE_TYPES,
    MahjaxPolicy,
    PublicTracker,
    consumed_of,
    counts37,
    fold,
    has_tiles,
    is_red,
    mahjax_action_to_mjai,
    mahjax_discard_base,
    mjai_to_tile,
    rank_of,
    red_of,
    sha256_file,
)
from call_shanten import GUARD_MODES  # noqa: E402
from oracle_omniscient import assert_not_oracle_params  # noqa: E402
from provenance_meta import git_provenance, mahjax_provenance, module_sha256s  # noqa: E402

TAG = '[RIICHILAB]'
EXPECTED_RIICHIENV = '0.4.11'
VALIDATE_URL = 'wss://game.riichi.dev/ws/validate'
RANKED_URL = 'wss://game.riichi.dev/ws/ranked'
TOKEN_ENV = 'RIICHILAB_BOT_TOKEN'
DEFAULT_GUARD = 'advance_normal_or_yakuhai'
SMOKE_SEED_BASE = 55_500_000  # riichienv namespace; local smoke only (overlaps no SEED_LEDGER range)
RIICHIENV_VERSION = getattr(riichienv, '__version__', 'unknown')


def _at(name: str):
    """riichienv ActionType member (UPPER_CASE, falling back to the deprecated PascalCase alias)."""
    at = riichienv.ActionType
    if hasattr(at, name):
        return getattr(at, name)
    return getattr(at, ''.join(p.capitalize() for p in name.split('_')))


AT_DISCARD, AT_CHI, AT_PON, AT_DAIMINKAN = _at('DISCARD'), _at('CHI'), _at('PON'), _at('DAIMINKAN')
AT_RON, AT_RIICHI, AT_TSUMO, AT_PASS = _at('RON'), _at('RIICHI'), _at('TSUMO'), _at('PASS')
AT_ANKAN, AT_KAKAN, AT_KYUSHU = _at('ANKAN'), _at('KAKAN'), _at('KYUSHU_KYUHAI')

# ======================================================================================================
# riichienv 136-tile ids  <->  Mahjax red-aware 37-tile ids (via mjai notation; riichienv parser.rs)
# ======================================================================================================
_RED_TIDS = {16: '5mr', 52: '5pr', 88: '5sr'}
_HONORS = ('E', 'S', 'W', 'N', 'P', 'F', 'C')


def tid_to_mjai(tid: int) -> str:
    """riichienv ``parser::tid_to_mjai`` (136-tile id -> mjai), incl. the three red fives."""
    tid = int(tid)
    if tid in _RED_TIDS:
        return _RED_TIDS[tid]
    kind = tid // 36
    if kind < 3:
        return f'{(tid % 36) // 4 + 1}{"mps"[kind]}'
    return _HONORS[(tid - 108) // 4]


def tid_to_tile37(tid: int) -> int:
    return mjai_to_tile(tid_to_mjai(tid))


def hwr_from_obs(obs) -> np.ndarray:
    """Own hand (Mahjax ``hand_with_red`` counts, 37) from riichienv ``Observation.hand`` (own tiles only)."""
    return counts37(tid_to_tile37(t) for t in obs.hand)


def mjai_of(action) -> dict:
    return json.loads(action.to_mjai())


def _canon(ev: dict) -> str:
    return json.dumps(ev, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def _type_count(hwr: np.ndarray, tt: int) -> int:
    return int(hwr[tt]) + (int(hwr[red_of(tt)]) if tt in RED_FIVE_TYPES else 0)


def _quantile(xs, p) -> float:
    return round(float(np.quantile(np.asarray(xs, np.float64), p)), 3) if len(xs) else 0.0


def safe_fallback_action(obs):
    """Guaranteed-legal action: PASS if legal, else tsumogiri, else first legal discard, else first legal action."""
    legal = list(obs.legal_actions())
    if not legal:
        return None
    for a in legal:
        if a.action_type == AT_PASS:
            return a
    discards = [a for a in legal if a.action_type == AT_DISCARD]
    if discards:
        drawn = getattr(obs, 'drawn_tile', None)
        if drawn is not None and not bool(getattr(obs, 'forced_tedashi', False)):
            for a in discards:
                if a.tile == drawn:
                    return a
        return discards[0]
    return legal[0]


# ======================================================================================================
# Agent
# ======================================================================================================
class MahjaxRiichiEnvAgent:
    """Greedy Mahjax actor (CPU, JIT) acting on ``riichienv.Observation`` objects (local env or WebSocket)."""

    def __init__(self, actor_params: str = '', call_shanten_guard: str = DEFAULT_GUARD, risk_alpha: float = 0.0,
                 aux_def_critic_params: str = '', policy: MahjaxPolicy | None = None, warmup: bool = True,
                 log=None):
        self.log = log or (lambda msg: print(f'{TAG} {msg}', flush=True))
        # UNCONDITIONAL: an omniscient (v7_oracle) cheat checkpoint must never play on RiichiLab / riichienv.
        if policy is None and actor_params:
            import pickle
            with open(actor_params, 'rb') as f:
                assert_not_oracle_params(pickle.load(f), f'riichilab_bot ({actor_params})')
        if policy is not None:
            assert_not_oracle_params(policy.params, 'riichilab_bot (prebuilt MahjaxPolicy)')
        if policy is None:
            if call_shanten_guard not in GUARD_MODES:
                raise ValueError(f'--call-shanten-guard must be one of {GUARD_MODES}')
            policy = MahjaxPolicy(actor_params, aux_def_critic_path=aux_def_critic_params, risk_alpha=risk_alpha,
                                  call_shanten_guard=call_shanten_guard)
            if warmup:
                policy.warmup()
        self.policy = policy
        self.actor_params = actor_params
        # counters (lifetime of the agent)
        self.decisions = 0
        self.model_decisions = 0
        self.forced_decisions = 0
        self.stage2_queries = 0
        self.fallback_count = 0
        self.fallback_examples = []
        self.exceptions = 0
        self.hand_mismatch = 0
        self.target_mismatch = 0
        self.drawn_mismatch = 0
        self.mjai_augment_mismatch = 0
        self.events_fed = 0
        self.events_dedup_skipped = 0
        self.pruned_by_riichienv = defaultdict(int)  # Mahjax-node-legal but riichienv-illegal (by kind)
        self.chosen_kind = defaultdict(int)
        self.latency_ms = []
        self.reset_game()

    # ---------------------------------------------------------------------------------- game state
    def reset_game(self, seat: int | None = None):
        """Forget all game state (call on a new game; also triggered by a ``start_game`` event)."""
        self.tracker = PublicTracker(seat) if seat is not None else None
        self._hist = []  # canonical JSON of every event fed this game
        self._hist_ev = []  # parsed events, parallel to _hist
        self._last_self_tsumo = None  # red-aware id of our draw this turn (None after a call / discard)
        self._own_disc_types = set()

    def _new_tracker(self, seat: int):
        """(Re)create the tracker for ``seat`` and replay the current kyoku from our own event history."""
        self.tracker = PublicTracker(seat)
        self._last_self_tsumo = None
        self._own_disc_types = set()
        start = 0
        for i in range(len(self._hist_ev) - 1, -1, -1):
            if self._hist_ev[i].get('type') == 'start_kyoku':
                start = i
                break
        else:
            return
        for ev in self._hist_ev[start:]:
            self._apply(ev)

    def _apply(self, ev: dict):
        tr = self.tracker
        tr.process(ev)
        t = ev.get('type')
        s = tr.seat
        actor = ev.get('actor')
        mine = actor is not None and int(actor) == s
        if t == 'start_kyoku':
            self._last_self_tsumo = None
            self._own_disc_types = set()
        elif t == 'tsumo' and mine:
            self._last_self_tsumo = mjai_to_tile(ev['pai'])
        elif t == 'dahai' and mine:
            self._last_self_tsumo = None
            self._own_disc_types.add(fold(mjai_to_tile(ev['pai'])))
        elif t in ('chi', 'pon', 'daiminkan', 'ankan', 'kakan') and mine:
            self._last_self_tsumo = None  # kans: the rinshan tsumo event that follows sets it again

    @staticmethod
    def raw_events(obs) -> list:
        """Events carried by ``obs`` (riichienv 0.4.x: ``new_events()`` -> list[str]; ``events`` -> list[dict])."""
        if hasattr(obs, 'new_events'):
            evs = obs.new_events()
        else:
            evs = obs.events
            evs = evs() if callable(evs) else evs
        return [json.loads(e) if isinstance(e, (str, bytes)) else dict(e) for e in evs]

    def _overlap(self, canon: list) -> int:
        """Largest o with hist[-o:] == canon[:o] (0 = pure delta; len(canon) = already-seen observation)."""
        n, m = len(self._hist), len(canon)
        if not n or not m:
            return 0
        first = canon[0]
        for p in range(max(0, n - m), n):
            if self._hist[p] == first and self._hist[p:] == canon[:n - p]:
                return n - p
        return 0

    def observe(self, obs) -> int:
        """Feed the unseen events of ``obs`` (delta, full kyoku/game history or a repeat). Returns #fed."""
        seat = int(obs.player_id)
        evs = self.raw_events(obs)
        canon = [_canon(e) for e in evs]
        o = self._overlap(canon)
        self.events_dedup_skipped += o
        fed = 0
        for c, ev in zip(canon[o:], evs[o:]):
            if ev.get('type') == 'start_game':
                self.reset_game(seat)
            if self.tracker is None or self.tracker.seat != seat:
                self._new_tracker(seat)
            self._hist.append(c)
            self._hist_ev.append(ev)
            self._apply(ev)
            fed += 1
        if self.tracker is None or self.tracker.seat != seat:
            self._new_tracker(seat)
        self.events_fed += fed
        return fed

    def fingerprint(self) -> tuple:
        """Hashable snapshot of everything the decision reads (tests: full / delta / repeat feeding agree)."""
        tr = self.tracker
        if tr is None:
            return (None, len(self._hist))
        return (tr.seat, tr.started, tr.bakaze, tr.kyoku, tr.honba, tr.kyotaku, tr.oya, tuple(tr.scores.tolist()),
                tuple(tr.dora), tr.n_tsumo, tuple(map(tuple, tr.river.tolist())), tuple(tr.n_disc.tolist()),
                tuple(map(tuple, tr.melds.tolist())), tuple(tr.n_meld.tolist()), tuple(tr.riichi.tolist()),
                tuple(tr.riichi_declared.tolist()), tuple(tr.ippatsu.tolist()), tuple(tr.concealed.tolist()),
                tuple(tr.history), tr.last_player, tr.last_kawa, tuple(tr.own_hwr.tolist()),
                tuple(sorted((k, tuple(v)) for k, v in tr.own_pons.items())), tr.last_own_call,
                self._last_self_tsumo, tuple(sorted(self._own_disc_types)), len(self._hist))

    # ---------------------------------------------------------------------------------- legality
    def _resolve(self, obs, legal, ev: dict, want=None):
        """Mahjax mjai dict -> the matching legal riichienv Action (or None)."""
        try:
            a = obs.select_action_from_mjai(ev)
        except Exception:
            a = None
        if a is not None and want is not None and a.action_type not in want:
            a = None  # select_action_from_mjai maps 'hora' to Tsumo OR Ron: insist on the intended one
        if a is not None and ev['type'] == 'dahai' and tid_to_mjai(a.tile) != ev['pai']:
            a = None
        if a is None and ev['type'] in ('ankan', 'kakan'):  # consumed-list conventions may differ: match by type
            tt = fold(mjai_to_tile(ev['pai'] if ev['type'] == 'kakan' else ev['consumed'][0]))
            kind = AT_ANKAN if ev['type'] == 'ankan' else AT_KAKAN
            for la in legal:
                if la.action_type != kind:
                    continue
                tiles = ([la.tile] if la.tile is not None else []) + list(la.consume_tiles)
                if tiles and fold(tid_to_tile37(tiles[0])) == tt:
                    return la
        return a

    def _discard_node(self, obs, legal, tr: PublicTracker, seat: int, hwr: np.ndarray):
        drawn = self._last_self_tsumo if self._last_self_tsumo is not None else -1
        od = getattr(obs, 'drawn_tile', None)
        if drawn >= 0 and od is not None and tid_to_tile37(od) != drawn:
            self.drawn_mismatch += 1
        types = {a.action_type for a in legal}
        s = tr.seat
        base = mahjax_discard_base(hwr, drawn, bool(tr.riichi[s]), tr.last_own_call, bool(tr.riichi_declared[s]))
        cands = {}
        tries = [int(i) for i in np.flatnonzero(base[:37])]
        if base[A_TSUMOGIRI] and drawn >= 0:
            tries.append(A_TSUMOGIRI)
        if drawn >= 0:
            if AT_ANKAN in types:
                tries += [37 + tt for tt in range(34) if _type_count(hwr, tt) == 4]
            if AT_KAKAN in types:
                tries += [37 + tt for tt in tr.own_pons if _type_count(hwr, tt) >= 1]
        if AT_RIICHI in types:
            tries.append(A_RIICHI)
        if AT_TSUMO in types:
            tries.append(A_TSUMO)
        if AT_KYUSHU in types:
            tries.append(A_KYUUSHU)
        for a in tries:
            ev = mahjax_action_to_mjai(a, seat, hwr, drawn, -1, -1, tr.own_pons)
            if ev['type'] == 'ankan' and not has_tiles(hwr, consumed_of(ev)):
                self.pruned_by_riichienv['ankan_tiles'] += 1
                continue
            act = self._resolve(obs, legal, ev, want={AT_TSUMO} if a == A_TSUMO else None)
            if act is None:
                self.pruned_by_riichienv[ev['type']] += 1
                continue
            cands[a] = act
        return [(cands, drawn, -1, False)]

    def _call_node(self, obs, legal, tr: PublicTracker, seat: int, hwr: np.ndarray, furiten: bool):
        types = {a.action_type for a in legal}
        target, tgt_actor = int(tr.last_kawa), int(tr.last_player)
        ld = getattr(obs, 'last_discard', None)
        if ld is not None and target >= 0 and tid_to_tile37(ld) != target:
            self.target_mismatch += 1
        pass_act = next((a for a in legal if a.action_type == AT_PASS), None)
        stages = []
        if AT_RON in types:
            ron = {}
            act = self._resolve(obs, legal, mahjax_action_to_mjai(A_RON, seat, hwr, -1, target, tgt_actor, tr.own_pons),
                                want={AT_RON})
            if act is not None:
                ron[A_RON] = act
            if pass_act is not None:
                ron[A_PASS] = pass_act
            stages.append((ron, -1, target, furiten))
        calls = {}
        if target >= 0 and types & {AT_PON, AT_DAIMINKAN, AT_CHI}:
            tt = fold(target)
            tries = []
            if AT_PON in types:
                tries += [a for a in (A_PON, A_PON_RED)
                          if not (a == A_PON_RED and (is_red(target) or tt not in RED_FIVE_TYPES))]
            if AT_DAIMINKAN in types:
                tries.append(A_OPEN_KAN)
            if AT_CHI in types and tt < 27 and (tgt_actor + 1) % 4 == seat:
                n = tt % 9
                for a in CHI_ACTIONS:
                    off, red = (a - 78) // 2, (a - 78) % 2 == 1
                    if n - off < 0 or n - off + 2 > 8:
                        continue
                    run = [tt - off + j for j in range(3)]
                    others = [x for j, x in enumerate(run) if j != off]
                    if red and not any(x in RED_FIVE_TYPES for x in others):
                        continue  # no five among the consumed tiles -> no red variant (Mahjax can_red_chi)
                    tries.append(a)
            want = {A_PON: {AT_PON}, A_PON_RED: {AT_PON}, A_OPEN_KAN: {AT_DAIMINKAN}}
            for a in tries:
                ev = mahjax_action_to_mjai(a, seat, hwr, -1, target, tgt_actor, tr.own_pons)
                if not has_tiles(hwr, consumed_of(ev)):
                    continue
                act = self._resolve(obs, legal, ev, want=want.get(a, {AT_CHI}))
                if act is None:
                    self.pruned_by_riichienv[ev['type']] += 1
                    continue
                calls[a] = act
            if calls and pass_act is not None:
                calls[A_PASS] = pass_act
                # after passing a RON Mahjax sets furiten_by_pass for the call prompt that follows
                stages.append((calls, -1, target, furiten or AT_RON in types))
        if not stages and pass_act is not None:
            stages.append(({A_PASS: pass_act}, -1, target, furiten))
        return stages

    def _fallback(self, obs, reason: str):
        self.fallback_count += 1
        if len(self.fallback_examples) < 20:
            self.fallback_examples.append(reason)
        return safe_fallback_action(obs)

    # ---------------------------------------------------------------------------------- decision
    def _decide(self, obs, legal):
        tr = self.tracker
        seat = tr.seat
        hwr = hwr_from_obs(obs)
        if not np.array_equal(hwr, tr.own_hwr):
            self.hand_mismatch += 1
        waits = [int(w) for w in (getattr(obs, 'waits', None) or [])]
        furiten = any(w in self._own_disc_types for w in waits)  # Mahjax furiten_by_discard (own discards)
        if any(a.action_type == AT_DISCARD for a in legal):
            stages = self._discard_node(obs, legal, tr, seat, hwr)
        else:
            stages = self._call_node(obs, legal, tr, seat, hwr, furiten)
        for si, (cands, last_draw, target, fur) in enumerate(stages):
            if not cands:
                return self._fallback(obs, f'empty candidate set at stage {si}'), None
            if len(cands) == 1:
                a = next(iter(cands))
                self.forced_decisions += 1
            else:
                mask = np.zeros(NUM_ACTIONS, bool)
                mask[list(cands)] = True
                acts, _ = self.policy.decide([tr.pub_arrays(hwr, last_draw, target, mask, fur)])
                a = int(acts[0])
                self.model_decisions += 1
            if a not in cands:
                return self._fallback(obs, f'chosen {a} not in candidates {sorted(cands)}'), None
            if a == A_PASS and si + 1 < len(stages):
                self.stage2_queries += 1
                continue
            return cands[a], a
        return self._fallback(obs, 'no stage produced an action'), None

    def act(self, obs):
        """riichienv.Observation -> legal riichienv.Action (None if ``obs`` has no legal action)."""
        return self.act_with_mjai(obs)[0]

    def act_with_mjai(self, obs):
        """-> (riichienv.Action | None, mjai response dict | None). Never raises on a decision error."""
        t0 = time.perf_counter()
        try:
            self.observe(obs)
        except Exception as e:  # keep playing legally even if the tracker choked
            self.exceptions += 1
            self.log(f'event feed error: {e!r}\n{traceback.format_exc()}')
        legal = list(obs.legal_actions())
        if not legal:
            return None, None
        self.decisions += 1
        a_id = None
        try:
            action, a_id = self._decide(obs, legal)
        except Exception as e:
            self.exceptions += 1
            self.log(f'decision error: {e!r}\n{traceback.format_exc()}')
            action = self._fallback(obs, f'exception {e!r}')
        if action is None:  # cannot happen with a non-empty legal list, but never return an illegal move
            action = self._fallback(obs, 'resolved action is None')
        resp = self.response_mjai(obs, action)
        if a_id is not None:
            kind = resp['type'] if resp['type'] != 'hora' else ('tsumo' if action.action_type == AT_TSUMO else 'ron')
            self.chosen_kind[kind] += 1
        self.latency_ms.append((time.perf_counter() - t0) * 1000.0)
        return action, resp

    def response_mjai(self, obs, action) -> dict:
        """``action.to_mjai()`` completed with the standard mjai fields (actor / tsumogiri / target), kept only if
        ``select_action_from_mjai`` maps it back to the very same legal action (else the raw ``to_mjai()``)."""
        raw = mjai_of(action)
        d = dict(raw)
        t = d.get('type')
        seat = int(obs.player_id)
        if t != 'none':
            d.setdefault('actor', seat)
        if t == 'dahai':
            drawn = getattr(obs, 'drawn_tile', None)
            d.setdefault('tsumogiri', bool(drawn is not None and action.tile == drawn
                                           and not bool(getattr(obs, 'forced_tedashi', False))))
        elif t in ('chi', 'pon', 'daiminkan') and self.tracker is not None and self.tracker.last_player >= 0:
            d.setdefault('target', int(self.tracker.last_player))
        elif t == 'hora':
            if action.action_type == AT_TSUMO:
                d.setdefault('target', seat)
            elif self.tracker is not None and self.tracker.last_player >= 0:
                d.setdefault('target', int(self.tracker.last_player))
        try:
            back = obs.select_action_from_mjai(d)
        except Exception:
            back = None
        if back is None or back.to_mjai() != action.to_mjai():
            self.mjai_augment_mismatch += 1
            return raw
        return d

    def summary(self) -> dict:
        return {
            'decisions': self.decisions,
            'model_decisions': self.model_decisions,
            'forced_decisions': self.forced_decisions,
            'ron_then_call_stage2_queries': self.stage2_queries,
            'fallback_count': self.fallback_count,
            'fallback_examples': self.fallback_examples,
            'exceptions': self.exceptions,
            'own_hand_tracker_mismatch': self.hand_mismatch,
            'target_tracker_mismatch': self.target_mismatch,
            'drawn_tile_mismatch': self.drawn_mismatch,
            'mjai_augment_mismatch': self.mjai_augment_mismatch,
            'events_fed': self.events_fed,
            'events_dedup_skipped': self.events_dedup_skipped,
            'pruned_by_riichienv': dict(self.pruned_by_riichienv),
            'chosen_kind': dict(self.chosen_kind),
            'latency_ms': {'p50': _quantile(self.latency_ms, 0.5), 'p99': _quantile(self.latency_ms, 0.99),
                           'max': round(max(self.latency_ms), 3) if self.latency_ms else 0.0,
                           'n': len(self.latency_ms)},
            'call_shanten_guard': {'mode': self.policy.call_shanten_guard,
                                   'model_decisions': self.policy.guard_decisions,
                                   'argmax_changed': self.policy.guard_changed},
        }


# ======================================================================================================
# Local RiichiEnv games
# ======================================================================================================
class TsumogiriAgent:
    """Baseline opponent: PASS on every prompt, otherwise discard the drawn tile."""

    def act(self, obs):
        return safe_fallback_action(obs)


def _illegal_events(env) -> list:
    out = []
    try:
        log = env.mjai_log
    except Exception:
        return out
    for ev in log or []:
        s = ev if isinstance(ev, str) else json.dumps(ev)
        if 'Illegal' in s:
            out.append(s)
    return out


def play_local_game(agent: MahjaxRiichiEnvAgent, seed: int, opponent: str = 'random', game_mode: str = '4p-red-half',
                    max_steps: int = 20000, on_obs=None) -> dict:
    """One full game: seat 0 = ``agent``, seats 1..3 = RandomAgent / TsumogiriAgent. ``on_obs(obs, action)`` is
    called for every seat-0 decision (tests)."""
    from riichienv.agents import RandomAgent

    env = RiichiEnv(game_mode=game_mode)
    opps = {pid: (RandomAgent(seed=seed * 10 + pid) if opponent == 'random' else TsumogiriAgent()) for pid in (1, 2, 3)}
    agent.reset_game(0)
    d0, f0, x0, l0 = agent.decisions, agent.fallback_count, agent.exceptions, len(agent.latency_ms)
    obs_dict = env.reset(seed=seed)
    steps = 0
    chombo_signal = 0
    aborted = ''
    while not env.done():
        if not obs_dict:
            chombo_signal += 1  # step() returns {} when riichienv rejected an action (Illegal Action ryukyoku)
            aborted = 'env.step returned no observation (illegal action)'
            break
        steps += 1
        if steps > max_steps:
            aborted = f'max_steps {max_steps} exceeded'
            break
        actions = {}
        for pid, obs in obs_dict.items():
            pid = int(pid)
            if pid == 0:
                act = agent.act(obs)
                if act is not None and on_obs is not None:
                    on_obs(obs, act)
            else:
                act = opps[pid].act(obs) if obs.legal_actions() else None
            if act is not None:
                actions[pid] = act
        obs_dict = env.step(actions)
    illegal = _illegal_events(env)
    scores = [int(x) for x in env.scores()]
    ranks = [int(x) for x in env.ranks()]
    lat = agent.latency_ms[l0:]
    return {
        'seed': int(seed), 'scores': scores, 'ranks': ranks, 'rank': ranks[0], 'score': scores[0],
        'decisions': agent.decisions - d0, 'fallbacks': agent.fallback_count - f0, 'exceptions': agent.exceptions - x0,
        'chombo': int(chombo_signal + len([s for s in illegal if 'Player 0' in s]) > 0),
        'illegal_events': illegal[:5], 'aborted': aborted, 'steps': steps, 'done': bool(env.done()),
        'latency_ms_p50': _quantile(lat, 0.5), 'latency_ms_p99': _quantile(lat, 0.99),
    }


def run_local_test(agent: MahjaxRiichiEnvAgent, games: int, seed: int, opponent: str, log=print) -> dict:
    results = []
    for g in range(games):
        r = play_local_game(agent, seed + g, opponent=opponent)
        results.append(r)
        log(f'{TAG} game {g + 1}/{games} seed={r["seed"]}: rank={r["rank"]} score={r["score"]} scores={r["scores"]} '
            f'decisions={r["decisions"]} fallback={r["fallbacks"]} exceptions={r["exceptions"]} chombo={r["chombo"]} '
            f'p50={r["latency_ms_p50"]}ms p99={r["latency_ms_p99"]}ms'
            + (f' ABORTED: {r["aborted"]}' if r['aborted'] else ''))
    s = agent.summary()
    return {'games': results, 'mean_rank': float(np.mean([r['rank'] for r in results])) if results else 0.0,
            'total_chombo': sum(r['chombo'] for r in results), 'agent': s}


# ======================================================================================================
# RiichiLab WebSocket protocol (transport-agnostic session + websockets transport)
# ======================================================================================================
def redact(text: str, secret: str | None) -> str:
    text = str(text)
    if secret:
        text = text.replace(secret, '***')
    return text


class RiichiLabSession:
    """Message handler: ``handle(msg) -> response dict | None``. Pure (no I/O) so it is unit-testable.

    Server messages (``type``): ``start_game`` (seat in ``id`` / ``seat`` / ``player_id``), ``request_action``
    (``observation`` = ``Observation.serialize_to_base64()``, optional ``request_id``), ``end_game`` (``scores``),
    ``error``. Fields may also be nested under ``data``. The reply to ``request_action`` is the mjai action dict
    (``action.to_mjai()`` + actor/tsumogiri/target) with ``request_id`` echoed when present.
    """

    def __init__(self, agent: MahjaxRiichiEnvAgent, log=None):
        self.agent = agent
        self.log = log or (lambda msg: print(f'{TAG} {msg}', flush=True))
        self.match = None
        self.completed = []  # finished match records not yet consumed by the caller
        self.games_completed = 0
        self.requests = 0
        self.errors = []

    @staticmethod
    def _payload(msg: dict) -> dict:
        data = msg.get('data')
        if isinstance(data, dict):
            merged = dict(data)
            merged.setdefault('type', msg.get('type'))
            for k in ('request_id', 'requestId'):
                if k in msg:
                    merged.setdefault(k, msg[k])
            return merged
        return msg

    def _start_match(self, seat):
        a = self.agent
        self.match = {'seat': seat, 't0': time.time(), 'd0': a.decisions, 'm0': a.model_decisions,
                      'f0': a.fallback_count, 'x0': a.exceptions, 'l0': len(a.latency_ms)}

    def handle(self, msg) -> dict | None:
        if isinstance(msg, (str, bytes)):
            msg = json.loads(msg)
        p = self._payload(msg)
        t = p.get('type')
        if t == 'start_game':
            seat = next((p[k] for k in ('seat', 'player_id', 'id') if isinstance(p.get(k), int)), None)
            self.agent.reset_game(seat)
            self._start_match(seat)
            self.log(f'start_game seat={seat}')
            return None
        if t == 'request_action':
            return self._request_action(p)
        if t == 'end_game':
            self._end_match(p)
            return None
        if t == 'error':
            self.errors.append(p)
            self.log(f'server error: {json.dumps(p)[:500]}')
            return None
        return None  # informational mjai events etc.

    def _request_action(self, p: dict) -> dict:
        self.requests += 1
        rid = p.get('request_id', p.get('requestId'))
        b64 = p.get('observation', p.get('obs'))
        resp = None
        try:
            obs = Observation.deserialize_from_base64(b64)
        except Exception as e:
            self.agent.exceptions += 1
            self.agent.fallback_count += 1
            self.log(f'cannot deserialize observation ({e!r}); answering none')
            obs = None
            resp = {'type': 'none'}
        if obs is not None:
            if self.match is None:
                self._start_match(int(obs.player_id))
            elif self.match['seat'] is None:
                self.match['seat'] = int(obs.player_id)
            _, resp = self.agent.act_with_mjai(obs)
            if resp is None:
                resp = {'type': 'none'}
        if rid is not None:
            resp = dict(resp)
            resp['request_id'] = rid
        return resp

    def _end_match(self, p: dict):
        a = self.agent
        m = self.match or {'seat': None, 't0': time.time(), 'd0': 0, 'm0': 0, 'f0': 0, 'x0': 0, 'l0': 0}
        scores = p.get('scores')
        seat = m['seat']
        rank = None
        if isinstance(scores, list) and len(scores) == 4 and seat is not None:
            rank = rank_of([int(x) for x in scores], int(seat)) + 1
        lat = a.latency_ms[m['l0']:]
        rec = {'ts': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'seat': seat, 'scores': scores, 'rank': rank,
               'decisions': a.decisions - m['d0'], 'model_decisions': a.model_decisions - m['m0'],
               'fallbacks': a.fallback_count - m['f0'], 'exceptions': a.exceptions - m['x0'],
               'latency_ms_p50': _quantile(lat, 0.5), 'latency_ms_p99': _quantile(lat, 0.99),
               'duration_sec': round(time.time() - m['t0'], 1)}
        for k in ('game_id', 'match_id', 'room_id'):
            if k in p:
                rec[k] = p[k]
        self.completed.append(rec)
        self.games_completed += 1
        self.match = None
        self.log(f'end_game: seat={seat} scores={scores} rank={rank} decisions={rec["decisions"]} '
                 f'fallbacks={rec["fallbacks"]} p50={rec["latency_ms_p50"]}ms p99={rec["latency_ms_p99"]}ms')


async def serve_connection(ws, session: RiichiLabSession, on_match=None, stop_after: int = 0) -> int:
    """Drive one open connection (any object with ``async for raw in ws`` and ``await ws.send(str)``).
    Returns the number of matches completed on it. ``stop_after`` > 0: return once that many are done."""
    done = 0
    async for raw in ws:
        try:
            msg = json.loads(raw)
        except (TypeError, ValueError):
            session.log(f'non-JSON message ignored ({len(raw) if raw else 0} bytes)')
            continue
        resp = session.handle(msg)
        if resp is not None:
            await ws.send(json.dumps(resp))
        while session.completed:
            rec = session.completed.pop(0)
            done += 1
            if on_match is not None:
                on_match(rec)
        if stop_after and done >= stop_after:
            break
    return done


async def _connect(url: str, token: str, open_timeout: float):
    import websockets  # lazy: local-test / unit tests do not need it

    headers = {'Authorization': f'Bearer {token}'}
    kw = dict(open_timeout=open_timeout, max_size=None, ping_interval=20, ping_timeout=60)
    try:
        return await websockets.connect(url, additional_headers=headers, **kw)  # websockets >= 14
    except TypeError:
        return await websockets.connect(url, extra_headers=headers, **kw)  # legacy client


def _auth_failure(exc) -> bool:
    for attr in ('status_code',):
        if getattr(exc, attr, None) in (401, 403):
            return True
    resp = getattr(exc, 'response', None)
    return getattr(resp, 'status_code', None) in (401, 403)


async def run_validate(agent, token: str, url: str = VALIDATE_URL, open_timeout: float = 20.0, log=print) -> dict:
    session = RiichiLabSession(agent, log=lambda m: log(f'{TAG} [validate] {m}'))
    log(f'{TAG} [validate] connecting to {url} (Bearer token redacted)')
    try:
        ws = await _connect(url, token, open_timeout)
    except Exception as e:
        log(f'{TAG} [validate] connection failed: {redact(repr(e), token)}')
        return {'ok': False, 'error': redact(repr(e), token)}
    log(f'{TAG} [validate] connected')
    matches = []
    close_info = ''
    try:
        await serve_connection(ws, session, on_match=matches.append, stop_after=1)
    except Exception as e:
        close_info = redact(repr(e), token)
        log(f'{TAG} [validate] connection ended: {close_info}')
    finally:
        try:
            await ws.close()
        except Exception:
            pass
    s = agent.summary()
    ok = bool(matches) and s['fallback_count'] == 0 and s['exceptions'] == 0 and not session.errors
    log(f'{TAG} [validate] {"PASSED" if ok else "NOT PASSED"}: requests={session.requests} matches={len(matches)} '
        f'fallbacks={s["fallback_count"]} exceptions={s["exceptions"]} server_errors={len(session.errors)} '
        f'p50={s["latency_ms"]["p50"]}ms p99={s["latency_ms"]["p99"]}ms')
    return {'ok': ok, 'requests': session.requests, 'matches': matches, 'server_errors': session.errors,
            'close': close_info, 'agent': s}


async def run_ranked(agent, token: str, games: int, log_jsonl: str, url: str = RANKED_URL,
                     open_timeout: float = 20.0, max_backoff: float = 60.0, header: dict | None = None,
                     log=print) -> int:
    session = RiichiLabSession(agent, log=lambda m: log(f'{TAG} [ranked] {m}'))
    out = Path(log_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    total = 0

    def write(rec):
        with out.open('a') as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + '\n')

    if header is not None:
        write(header)

    def on_match(rec):
        nonlocal total
        total += 1
        rec = dict(rec, record='match', match_index=total)
        write(rec)
        log(f'{TAG} [ranked] match {total}{"/" + str(games) if games else ""} logged -> {out}')

    backoff = 1.0
    while games == 0 or total < games:
        try:
            log(f'{TAG} [ranked] connecting to {url}')
            ws = await _connect(url, token, open_timeout)
        except Exception as e:
            if _auth_failure(e):
                log(f'{TAG} [ranked] authentication rejected (401/403); check the bot token. Stopping.')
                return 2
            delay = min(backoff, max_backoff) * (1.0 + 0.25 * random.random())
            log(f'{TAG} [ranked] connect failed: {redact(repr(e), token)}; retry in {delay:.1f}s')
            await asyncio.sleep(delay)
            backoff = min(backoff * 2.0, max_backoff)
            continue
        before = total
        try:
            log(f'{TAG} [ranked] connected; waiting for a match')
            await serve_connection(ws, session, on_match=on_match,
                                   stop_after=(games - total) if games else 0)
        except Exception as e:
            log(f'{TAG} [ranked] connection lost: {redact(repr(e), token)}')
        finally:
            try:
                await ws.close()
            except Exception:
                pass
        if total > before:
            backoff = 1.0  # healthy connection: reconnect immediately for the next match
            continue
        delay = min(backoff, max_backoff) * (1.0 + 0.25 * random.random())
        log(f'{TAG} [ranked] no match completed on that connection; reconnect in {delay:.1f}s')
        await asyncio.sleep(delay)
        backoff = min(backoff * 2.0, max_backoff)
    s = agent.summary()
    log(f'{TAG} [ranked] finished {total} matches: fallbacks={s["fallback_count"]} exceptions={s["exceptions"]} '
        f'p50={s["latency_ms"]["p50"]}ms p99={s["latency_ms"]["p99"]}ms')
    return 0


# ======================================================================================================
# CLI
# ======================================================================================================
def provenance(actor_params: str) -> dict:
    return {'git': git_provenance(_HERE), 'script_sha256': sha256_file(__file__),
            'module_sha256s': module_sha256s(_HERE), 'actor_sha256': sha256_file(actor_params),
            'mahjax': mahjax_provenance('red_4p'), 'riichienv_version': RIICHIENV_VERSION}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--mode', choices=('local-test', 'validate', 'ranked'), default='local-test')
    ap.add_argument('--actor-params', default=str(_HERE / 't1p_treat_v6_guardon_45m/actor_params_Bplusplus_v2.pkl'))
    ap.add_argument('--aux-def-critic-params', default='', help='public-input aux_def head (risk decoding, non-v4)')
    ap.add_argument('--call-shanten-guard', choices=GUARD_MODES, default=DEFAULT_GUARD)
    ap.add_argument('--risk-alpha', type=float, default=0.0)
    ap.add_argument('--games', type=int, default=None, help='local-test: default 2; ranked: default 0 = forever')
    ap.add_argument('--seed', type=int, default=SMOKE_SEED_BASE, help='local-test wall seed of game 0 (+g)')
    ap.add_argument('--opponent', choices=('random', 'tsumogiri'), default='random')
    ap.add_argument('--out-json', default='', help='local-test / validate: write a report with provenance')
    ap.add_argument('--token', default='', help=f'bot token (default: ${TOKEN_ENV}); never printed')
    ap.add_argument('--url', default='', help='override the WebSocket URL of the chosen mode')
    ap.add_argument('--log-jsonl', default='riichilab_ranked_matches.jsonl')
    ap.add_argument('--open-timeout', type=float, default=20.0)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if RIICHIENV_VERSION != EXPECTED_RIICHIENV:
        print(f'{TAG} WARNING: riichienv {RIICHIENV_VERSION} (built against {EXPECTED_RIICHIENV})', flush=True)
    t0 = time.perf_counter()
    agent = MahjaxRiichiEnvAgent(args.actor_params, call_shanten_guard=args.call_shanten_guard,
                                 risk_alpha=args.risk_alpha, aux_def_critic_params=args.aux_def_critic_params)
    pol = agent.policy
    print(f'{TAG} actor={Path(args.actor_params).name} obs_version={pol.obs_version} attn={pol.is_attn} '
          f'params={pol.n_params:,} guard={args.call_shanten_guard} risk_alpha={args.risk_alpha} '
          f'riichienv={RIICHIENV_VERSION} load+warmup={time.perf_counter() - t0:.1f}s', flush=True)
    safe_args = {k: v for k, v in vars(args).items() if k != 'token'}

    if args.mode == 'local-test':
        games = 2 if args.games is None else args.games
        rep = run_local_test(agent, games, args.seed, args.opponent)
        s = rep['agent']
        ok = s['fallback_count'] == 0 and s['exceptions'] == 0 and rep['total_chombo'] == 0
        print(f'{TAG} LOCAL-TEST {"PASSED" if ok else "FAILED"}: games={games} mean_rank={rep["mean_rank"]:.2f} '
              f'decisions={s["decisions"]} (model {s["model_decisions"]}, forced {s["forced_decisions"]}) '
              f'fallback_count={s["fallback_count"]} exceptions={s["exceptions"]} chombo={rep["total_chombo"]} '
              f'p50={s["latency_ms"]["p50"]}ms p99={s["latency_ms"]["p99"]}ms '
              f'hand_mismatch={s["own_hand_tracker_mismatch"]} pruned={s["pruned_by_riichienv"]}', flush=True)
        if args.out_json:
            rep.update(args=safe_args, provenance=provenance(args.actor_params))
            Path(args.out_json).write_text(json.dumps(rep, indent=2))
        return 0 if ok else 1

    token = args.token or os.environ.get(TOKEN_ENV, '')
    if not token:
        print(f'{TAG} no bot token: pass --token or set ${TOKEN_ENV}', flush=True)
        return 2
    if args.mode == 'validate':
        rep = asyncio.run(run_validate(agent, token, args.url or VALIDATE_URL, args.open_timeout))
        if args.out_json:
            rep.update(args=safe_args, provenance=provenance(args.actor_params))
            Path(args.out_json).write_text(json.dumps(rep, indent=2))
        return 0 if rep['ok'] else 1
    games = 0 if args.games is None else args.games
    header = {'record': 'session_start', 'ts': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'args': safe_args,
              'provenance': provenance(args.actor_params)}
    try:
        return asyncio.run(run_ranked(agent, token, games, args.log_jsonl, args.url or RANKED_URL,
                                      args.open_timeout, header=header))
    except KeyboardInterrupt:
        print(f'{TAG} interrupted; summary={json.dumps(agent.summary())[:800]}', flush=True)
        return 130


if __name__ == '__main__':
    sys.exit(main())
