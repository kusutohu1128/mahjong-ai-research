"""RiichiEnv + Mortal V4 adapter for the local browser table.

Human is always seat 0; seats 1-3 are played by the real Mortal 582500 teacher.
Everything returned by GameSession.view() is computed from seat 0's point of view;
opponent hands, the wall and the seed never leave this module except where the
rules disclose them (winner's hand at hora, tenpai hands at an exhaustive draw)
or through reveal() after the game has finished.
"""
import copy
import logging
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / 'training_v4') not in sys.path:
    sys.path.insert(0, str(ROOT / 'training_v4'))

from riichienv import HandEvaluator, RiichiEnv, get_yaku_by_id  # noqa: E402
from teacher import KEYS, visible_event  # noqa: E402

log = logging.getLogger('mahjong.adapter')

AI_INFO = {'name': 'mortal-582500', 'family': 'Mortal V4', 'steps': 582500, 'device': 'cpu'}
MODES = {'east': '4p-red-east', 'half': '4p-red-half'}
HUMAN = 0
MAX_STEPS = 50000
EXTRA_KEYS = ('reason', 'tsumo')  # mjai fields the teacher whitelist drops but the table needs
RED_IDS = {16: '5mr', 52: '5pr', 88: '5sr'}
HONORS = ['E', 'S', 'W', 'N', 'P', 'F', 'C']
MELD_TYPES = {'Chi': 'chi', 'Pon': 'pon', 'Daiminkan': 'daiminkan', 'Ankan': 'ankan', 'Kakan': 'kakan'}
REASON_JA = {
    'exhaustive_draw': '荒牌流局',
    'kyushu_kyuhai': '九種九牌',
    'sufuurenta': '四風連打',
    'suukansansen': '四槓散了',
    'suucha_riichi': '四家立直',
    'sanchaho': '三家和',
    'nagashi_mangan': '流し満貫',
}
# Standard han per yaku id (closed, open). None = not allowed open. Dora-type ids counted separately.
YAKU_HAN = {
    1: (1, None), 2: (1, None), 3: (1, 1), 4: (1, 1), 5: (1, 1), 6: (1, 1),
    7: (1, 1), 8: (1, 1), 9: (1, 1), 10: (1, 1), 11: (1, 1), 12: (1, 1),
    13: (1, None), 14: (1, None), 15: (2, 1), 16: (2, 1), 17: (2, 1), 18: (2, None),
    19: (2, 2), 20: (2, 2), 21: (2, 2), 22: (2, 2), 23: (2, 2), 24: (2, 2),
    25: (2, None), 26: (3, 2), 27: (3, 2), 28: (3, None), 29: (6, 5), 30: (1, None),
}
DORA_IDS = {31: 'dora', 32: 'aka', 33: 'ura', 34: 'nuki'}


class EngineFailure(Exception):
    """Engine/teacher failure. The message is for the server log only."""


class BadRequest(Exception):
    """Client error; the message (Japanese) is safe to show."""


class Stale(Exception):
    pass


class NotDone(Exception):
    pass


def tile_str(tid):
    if tid in RED_IDS:
        return RED_IDS[tid]
    kind = tid // 4
    if kind < 27:
        return f'{kind % 9 + 1}{"mps"[kind // 9]}'
    return HONORS[kind - 27]


def kind_of(pai):
    """mjai string -> 0..33 kind index."""
    if pai in HONORS:
        return 27 + HONORS.index(pai)
    return 'mps'.index(pai[1]) * 9 + int(pai[0]) - 1


def dora_kind(indicator_kind):
    if indicator_kind < 27:
        base = indicator_kind // 9 * 9
        return base + (indicator_kind - base + 1) % 9
    if indicator_kind < 31:
        return 27 + (indicator_kind - 27 + 1) % 4
    return 31 + (indicator_kind - 31 + 1) % 3


def action_type(action):
    return str(action.action_type).split('.')[-1]


def yaku_name(yid):
    y = get_yaku_by_id(yid)
    return y.name if y is not None and y.name else f'役ID {yid}'


def public_fields(event):
    out = {k: copy.deepcopy(v) for k, v in event.items() if k in KEYS}
    for k in EXTRA_KEYS:
        if k in event:
            out[k] = copy.deepcopy(event[k])
    return out


class GameSession:
    def __init__(self, teacher, mode, seed=None):
        if mode not in MODES:
            raise BadRequest('対局形式が不正です')
        self.teacher = teacher
        self.id = secrets.token_urlsafe(18)
        self.mode = mode
        # Seed stays private to this object (tests may pin it).
        self._seed = secrets.randbits(31) if seed is None else seed
        self.env = RiichiEnv(game_mode=MODES[mode], seed=self._seed)
        self.seq = 0
        self.failed = False
        self.steps = 0
        self.stats = {'empty_human_obs': 0, 'detail_fallback': 0}
        self.visible = []   # seat-0 view events (append-only)
        self.full = []      # unmasked events for /api/reveal (append-only)
        self.kyoku_dora = []  # dora markers (mjai) in the current kyoku
        self._choice_cache = None
        teacher.reset()
        try:
            self.obs = self.env.reset(seed=self._seed)
            self._absorb(0, None, None, list(self.env.scores()))
            self._advance(None)
        except EngineFailure:
            self.failed = True
            raise
        except Exception as exc:  # noqa: BLE001
            self.failed = True
            raise EngineFailure(f'init: {exc!r}') from exc

    # ------------------------------------------------------------------ progress
    def _human_legal(self):
        if self.env.done() or HUMAN not in self.obs:
            return []
        return self.obs[HUMAN].legal_actions()

    def _advance(self, human_action):
        """Step until seat 0 has a decision or the game ends."""
        while not self.env.done():
            if self.steps >= MAX_STEPS:
                raise EngineFailure('step limit exceeded')
            human_turn = HUMAN in self.obs and bool(self.obs[HUMAN].legal_actions())
            if HUMAN in self.obs and not human_turn:
                self.stats['empty_human_obs'] += 1
            if human_turn and human_action is None:
                return
            ai_obs = {p: o for p, o in self.obs.items() if p != HUMAN}
            try:
                decided = self.teacher.actions(self.env.mjai_log, ai_obs)
            except Exception as exc:  # noqa: BLE001
                raise EngineFailure(f'teacher: {exc!r}') from exc
            actions = {p: a for p, (a, _) in decided.items()}
            if set(actions) != set(ai_obs):
                raise EngineFailure('teacher did not answer every AI seat')
            if human_turn:
                actions[HUMAN] = human_action
                human_action = None
            self._step(actions)
        if human_action is not None:
            raise EngineFailure('human action left unused')

    def _step(self, actions):
        before = len(self.env.mjai_log)
        pre_scores = list(self.env.scores())
        pre = self.env.clone()
        try:
            self.obs = self.env.step(actions)
        except Exception as exc:  # noqa: BLE001
            raise EngineFailure(f'env.step: {exc!r}') from exc
        self.steps += 1
        self._choice_cache = None
        self._absorb(before, pre, actions, pre_scores)

    # ------------------------------------------------------------------ events
    def _absorb(self, before, pre, actions, pre_scores):
        new = [copy.deepcopy(e) for e in self.env.mjai_log[before:]]
        types = [e['type'] for e in new]
        captured = None
        if 'hora' in types or 'ryukyoku' in types:
            captured = self._capture(pre, actions, new, before)
        running = list(pre_scores)
        hora_seen = []
        for i, e in enumerate(new):
            t = e['type']
            full = public_fields(e)
            vis = visible_event(e, HUMAN)
            for k in EXTRA_KEYS:
                if k in e:
                    vis[k] = copy.deepcopy(e[k])
            if t != 'start_kyoku':
                vis.pop('tehais', None)  # defensive: hands only ever appear masked in start_kyoku
            if t == 'start_kyoku':
                self.kyoku_dora = [e['dora_marker']]
            elif t == 'dora':
                self.kyoku_dora.append(e['dora_marker'])
            elif t == 'reach_accepted':
                if isinstance(e.get('scores'), list):
                    running = list(e['scores'])
                else:
                    running[e['actor']] -= 1000
            if t == 'hora':
                running = [s + d for s, d in zip(running, e['deltas'])]
                detail = self._hora_detail(e, captured, actions)
                hora_seen.append(e['actor'])
                for out in (full, vis):
                    out['detail'] = copy.deepcopy(detail)
                    out['scores'] = list(running)
            elif t == 'ryukyoku':
                running = [s + d for s, d in zip(running, e['deltas'])]
                vdet, fdet = self._ryukyoku_detail(e, captured, actions)
                vis['detail'], vis['scores'] = vdet, list(running)
                full['detail'], full['scores'] = fdet, list(running)
            elif t == 'end_game':
                scores, ranks = list(self.env.scores()), list(self.env.ranks())
                for out in (full, vis):
                    out['scores'], out['ranks'] = list(scores), list(ranks)
            self.full.append(full)
            self.visible.append(vis)

    def _capture(self, pre, actions, new, before):
        """Re-run the kyoku-ending step on a clone that is forced to end the game.

        The real env starts the next kyoku inside the same step(), wiping hands and
        win_results.  On the clone a non-winning seat gets a hugely negative score so
        the env ends the game (tobi) right after settlement and keeps its state.
        The clone's events are compared with the real ones; any divergence -> None.
        """
        try:
            if pre is None:
                return None
            winners = {e['actor'] for e in new if e['type'] == 'hora'}
            victim = next(s for s in range(4) if s not in winners)
            scores = list(pre.scores())
            scores[victim] = -500000
            pre.set_state(scores=scores)
            pre.step(actions)
            cnew = pre.mjai_log[before:]
            stop = next(i for i, e in enumerate(new) if e['type'] == 'end_kyoku')
            if [dict(e) for e in cnew[:stop]] != new[:stop]:
                log.error('capture: clone diverged from real step')
                return None
            if not pre.done():
                log.error('capture: clone did not stop')
                return None
            return pre
        except Exception:  # noqa: BLE001
            log.exception('capture failed')
            return None

    def _all_tiles(self, hand_ids, melds):
        tiles = list(hand_ids)
        for m in melds:
            tiles.extend(m.tiles)
        return tiles

    def _hora_detail(self, e, c, actions):
        w = e['actor']
        tsumo = bool(e.get('tsumo')) or e.get('target') == w
        detail = {'tsumo': tsumo, 'hand': None, 'melds': None, 'win_tile': None, 'han': None,
                  'fu': None, 'yaku': None, 'yakuman': None, 'points': None,
                  'dora_markers': list(self.kyoku_dora), 'ura_markers': list(e.get('ura_markers') or [])}
        act = actions.get(w) if actions else None
        if c is None or act is None or w not in c.win_results:
            self.stats['detail_fallback'] += 1
            return detail
        wr = c.win_results[w]
        win_id = act.tile
        hand = list(c.hands[w])
        if tsumo and win_id in hand:
            hand.remove(win_id)
        melds = list(c.melds[w])
        detail['hand'] = [tile_str(t) for t in sorted(hand)]
        detail['melds'] = [{'type': MELD_TYPES.get(str(m.meld_type).split('.')[-1], str(m.meld_type)),
                            'tiles': [tile_str(t) for t in m.tiles]} for m in melds]
        detail['win_tile'] = tile_str(win_id) if win_id is not None else None
        detail['han'], detail['fu'], detail['yakuman'] = int(wr.han), int(wr.fu), bool(wr.yakuman)
        if tsumo:
            pts = 3 * wr.tsumo_agari_ko if w == c.oya else wr.tsumo_agari_oya + 2 * wr.tsumo_agari_ko
        else:
            pts = wr.ron_agari
        detail['points'] = int(pts)
        closed = all(str(m.meld_type).endswith('Ankan') for m in melds)
        tiles = self._all_tiles(hand + ([win_id] if win_id is not None else []), melds)
        kinds = [t // 4 for t in tiles]

        def count(markers):
            return sum(kinds.count(dora_kind(kind_of(m))) for m in markers)
        counts = {'dora': count(detail['dora_markers']), 'aka': sum(t in RED_IDS for t in tiles),
                  'ura': count(detail['ura_markers']), 'nuki': 0}
        yaku = []
        for yid in wr.yaku:
            if wr.yakuman:
                han = 13
            elif yid in DORA_IDS:
                han = counts[DORA_IDS[yid]]
            elif yid in YAKU_HAN:
                han = YAKU_HAN[yid][0 if closed else 1]
            else:
                han = None
            yaku.append({'name': yaku_name(yid), 'han': han})
        if any(y['han'] is None for y in yaku) or sum(y['han'] for y in yaku) != detail['han']:
            log.warning('han breakdown mismatch: %s total=%s', wr.yaku, wr.han)
            self.stats['han_mismatch'] = self.stats.get('han_mismatch', 0) + 1
        detail['yaku'] = yaku
        return detail

    def _ryukyoku_detail(self, e, c, actions):
        reason = e.get('reason') or ''
        base = {'reason': reason, 'reason_ja': REASON_JA.get(reason, '流局'), 'tenpai': None, 'hands': {}}
        vis, full = copy.deepcopy(base), copy.deepcopy(base)
        if c is None:
            self.stats['detail_fallback'] += 1
            return vis, full
        hands = {s: [tile_str(t) for t in sorted(c.hands[s])] for s in range(4)}
        full['hands'] = {str(s): h for s, h in hands.items()}
        if reason == 'exhaustive_draw':
            tenpai = [bool(HandEvaluator(list(c.hands[s]), list(c.melds[s])).is_tenpai()) for s in range(4)]
            vis['tenpai'] = full['tenpai'] = tenpai
            vis['hands'] = {str(s): hands[s] for s in range(4) if tenpai[s]}
        # Contract: only tenpai hands at an exhaustive draw are disclosed.  Abortive draws
        # (kyushu kyuhai, four riichi, ...) disclose nothing in the seat-0 view.
        return vis, full

    # ------------------------------------------------------------------ choices
    def _choices(self):
        if self._choice_cache is not None and self._choice_cache[0] == self.seq:
            return self._choice_cache[1]
        legal = self._human_legal()
        drawn = self.env.drawn_tile
        last = self.env.mjai_log[-1] if self.env.mjai_log else {}
        react_target = last.get('actor') if last.get('type') in ('dahai', 'kakan', 'ankan') else None
        out, seen = [], {}
        for action in legal:
            t = action_type(action)
            pai = tile_str(action.tile) if action.tile is not None else None
            consumed = [tile_str(x) for x in action.consume_tiles]
            tsumogiri = target = None
            if t == 'DISCARD':
                tsumogiri = drawn is not None and action.tile == drawn
            elif t in ('CHI', 'PON', 'DAIMINKAN', 'RON'):
                target = react_target
            elif t == 'ANKAN' and pai is None and consumed:
                pai = consumed[0].rstrip('r')
            if t in ('PASS', 'RIICHI', 'KYUSHU_KYUHAI'):
                pai = None
            key = (t, pai, tuple(sorted(consumed)), tsumogiri)
            if key in seen:
                continue
            seen[key] = len(out)
            out.append({'choice': {'index': len(out), 'type': t, 'pai': pai, 'consumed': consumed,
                                   'tsumogiri': tsumogiri, 'target': target, 'discards': None},
                        'action': action})
        for item in out:
            if item['choice']['type'] == 'RIICHI':
                item['riichi_discards'] = self._riichi_discards(item['action'])
                item['choice']['discards'] = [{'pai': p, 'tsumogiri': g} for p, g, _ in item['riichi_discards']]
        self._choice_cache = (self.seq, out)
        return out

    def _riichi_discards(self, riichi_action):
        """Discards legal after declaring riichi, found by stepping a clone."""
        clone = self.env.clone()
        drawn = self.env.drawn_tile
        others = [p for p in self.obs if p != HUMAN]
        if others:
            raise EngineFailure('riichi with simultaneous opponents')
        obs = clone.step({HUMAN: riichi_action})
        if HUMAN not in obs:
            raise EngineFailure('no discard after riichi on clone')
        res, seen = [], set()
        for a in obs[HUMAN].legal_actions():
            if action_type(a) != 'DISCARD':
                continue
            key = (tile_str(a.tile), drawn is not None and a.tile == drawn)
            if key not in seen:
                seen.add(key)
                res.append((key[0], key[1], a))
        return res

    # ------------------------------------------------------------------ API
    def _guard(self):
        if self.failed:
            raise EngineFailure('game is in failed state')

    def _check_since(self, since):
        if since is None:
            return 0
        if not isinstance(since, int) or isinstance(since, bool) or not 0 <= since <= len(self.visible):
            raise BadRequest('since が不正です')
        return since

    def view(self, since=None):
        self._guard()
        since = self._check_since(since)
        try:
            choices = [c['choice'] for c in self._choices()]
        except EngineFailure:
            self.failed = True
            raise
        done = bool(self.env.done())
        return {
            'game_id': self.id, 'seq': self.seq, 'mode': self.mode, 'done': done,
            'event_base': since, 'event_count': len(self.visible),
            'events': copy.deepcopy(self.visible[since:]),
            'choices': copy.deepcopy(choices),
            'scores': list(self.env.scores()), 'ranks': list(self.env.ranks()) if done else None,
            'ai': dict(AI_INFO),
        }

    def act(self, seq, choice, discard=None, since=None):
        self._guard()
        if not isinstance(seq, int) or isinstance(seq, bool):
            raise BadRequest('seq が不正です')
        if not isinstance(choice, int) or isinstance(choice, bool):
            raise BadRequest('choice が不正です')
        since = self._check_since(since)
        if self.env.done():
            raise BadRequest('対局は終了しています')
        if seq != self.seq:
            raise Stale()
        items = self._choices()
        if not 0 <= choice < len(items):
            raise BadRequest('選択できない操作です')
        item = items[choice]
        follow = None
        if discard is not None:
            if item['choice']['type'] != 'RIICHI':
                raise BadRequest('discard はリーチ宣言時のみ指定できます')
            if (not isinstance(discard, dict) or not isinstance(discard.get('pai'), str)
                    or not isinstance(discard.get('tsumogiri'), bool)):
                raise BadRequest('discard が不正です')
            follow = next(((p, g) for p, g, _ in item['riichi_discards']
                           if p == discard['pai'] and g == discard['tsumogiri']), None)
            if follow is None:
                raise BadRequest('リーチ宣言牌として選べない牌です')
        try:
            self._advance(item['action'])
            if follow is not None:
                legal = self._human_legal()
                drawn = self.env.drawn_tile
                match = next((a for a in legal if action_type(a) == 'DISCARD' and tile_str(a.tile) == follow[0]
                              and (drawn is not None and a.tile == drawn) == follow[1]), None)
                if match is None:
                    raise EngineFailure('riichi discard not available after declaration')
                self._advance(match)
        except EngineFailure:
            self.failed = True
            raise
        except Exception as exc:  # noqa: BLE001
            self.failed = True
            raise EngineFailure(f'act: {exc!r}') from exc
        self.seq += 1
        self._choice_cache = None
        return self.view(since)

    def reveal(self):
        self._guard()
        if not self.env.done():
            raise NotDone()
        return {'events': copy.deepcopy(self.full), 'reveal': 'all'}
