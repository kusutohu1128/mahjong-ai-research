"""Shared helpers for the browser_game tests (no TestCase here).

Contains the View/Event invariant checker used by every test, scripted human policies
and the reveal-vs-seat0 consistency check.  CPU only.
"""
import copy
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
HERE = Path(__file__).resolve().parent
GAME_DIR = HERE.parent
ROOT = GAME_DIR.parent
for p in (str(GAME_DIR), str(ROOT / 'training_v4')):
    if p not in sys.path:
        sys.path.insert(0, p)

VIEW_KEYS = {'game_id', 'seq', 'mode', 'done', 'event_base', 'event_count', 'events', 'choices',
             'scores', 'ranks', 'ai'}
CHOICE_KEYS = {'index', 'type', 'pai', 'consumed', 'tsumogiri', 'target', 'discards'}
TYPES = {'DISCARD', 'RIICHI', 'RON', 'TSUMO', 'PASS', 'CHI', 'PON', 'DAIMINKAN', 'ANKAN', 'KAKAN',
         'KYUSHU_KYUHAI'}
FORBIDDEN_KEYS = {'seed', 'wall', 'salt', 'wall_digest', 'hands_all', 'yama'}
AI = {'name': 'mortal-582500', 'family': 'Mortal V4', 'steps': 582500, 'device': 'cpu'}
PRIORITY = ['TSUMO', 'RON', 'KYUSHU_KYUHAI', 'RIICHI', 'ANKAN', 'KAKAN', 'DAIMINKAN', 'PON', 'CHI']


def walk_keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from walk_keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from walk_keys(v)


def assert_no_secrets(tc, payload, seed=None):
    """Applies to every response body (views, errors)."""
    keys = set(walk_keys(payload))
    tc.assertFalse(keys & FORBIDDEN_KEYS, f'forbidden keys leaked: {keys & FORBIDDEN_KEYS}')
    if seed is not None:
        tc.assertNotIn(f'"{seed}"', json.dumps(payload))
        tc.assertNotIn(f': {seed}', json.dumps(payload))


def check_masked_event(tc, e):
    """Seat-0 visibility: anything not '?' that belongs to an opponent is a leak."""
    t = e['type']
    if t == 'start_kyoku':
        for seat, hand in enumerate(e['tehais']):
            if seat != 0:
                tc.assertEqual(hand, ['?'] * 13, 'opponent haipai leaked')
            else:
                tc.assertNotIn('?', hand)
    elif t == 'tsumo':
        if e['actor'] != 0:
            tc.assertEqual(e['pai'], '?', 'opponent tsumo leaked')
        else:
            tc.assertNotEqual(e['pai'], '?')
    elif t == 'ryukyoku':
        d = e['detail']
        if d['reason'] == 'exhaustive_draw':
            tc.assertIsNotNone(d['tenpai'])
            tc.assertEqual(set(d['hands']), {str(s) for s in range(4) if d['tenpai'][s]})
        else:
            tc.assertEqual(d['hands'], {})
    elif t not in ('start_kyoku',):
        tc.assertNotIn('tehais', e)


class Tracker:
    """Client-side replica that checks the View contract on every response."""

    def __init__(self, tc, seed=None):
        self.tc, self.seed = tc, seed
        self.events = []
        self.seq = None
        self.game_id = None
        self.scores = None
        self.kyotaku = 0
        self.honba = 0
        self.last_hora_target = None
        self.stats = Counter()

    def check(self, v, acted=False):
        tc = self.tc
        tc.assertEqual(set(v), VIEW_KEYS)
        assert_no_secrets(tc, v, self.seed)
        tc.assertEqual(v['ai'], AI)
        if self.game_id is None:
            self.game_id = v['game_id']
        tc.assertEqual(v['game_id'], self.game_id)
        if self.seq is not None:
            if acted:
                tc.assertEqual(v['seq'], self.seq + 1)
            else:
                tc.assertEqual(v['seq'], self.seq)
        self.seq = v['seq']
        base = v['event_base']
        tc.assertLessEqual(base, len(self.events))
        tc.assertEqual(base + len(v['events']), v['event_count'])
        # Append-only: the overlap must be identical to what we already saw.
        overlap = self.events[base:]
        tc.assertEqual(v['events'][:len(overlap)], overlap, 'past events changed')
        for e in v['events'][len(overlap):]:
            self.on_event(e)
            self.events.append(e)
        tc.assertEqual(len(self.events), v['event_count'])
        # Scores / kyotaku conservation.
        tc.assertEqual(len(v['scores']), 4)
        if v['done']:
            tc.assertEqual(v['choices'], [])
            tc.assertEqual(sorted(v['ranks']), [1, 2, 3, 4])
            tc.assertEqual(self.events[-1]['type'], 'end_game')
            tc.assertEqual(self.events[-1]['scores'], v['scores'])
            tc.assertEqual(self.events[-1]['ranks'], v['ranks'])
            # Leftover kyotaku at the end of the game may go to the top player or stay on the table.
            tc.assertIn(100000, (sum(v['scores']), sum(v['scores']) + 1000 * self.kyotaku))
        else:
            tc.assertIsNone(v['ranks'])
            tc.assertEqual(sum(v['scores']) + 1000 * self.kyotaku, 100000)
            tc.assertTrue(v['choices'], 'game stopped without a human decision')
        self.check_choices(v['choices'])
        return v

    def check_choices(self, choices):
        tc = self.tc
        keys = set()
        for i, c in enumerate(choices):
            tc.assertEqual(set(c), CHOICE_KEYS)
            tc.assertEqual(c['index'], i)
            tc.assertIn(c['type'], TYPES)
            key = (c['type'], c['pai'], tuple(sorted(c['consumed'])), c['tsumogiri'])
            tc.assertNotIn(key, keys, 'duplicate choice')
            keys.add(key)
            if c['type'] == 'DISCARD':
                tc.assertIsInstance(c['tsumogiri'], bool)
                tc.assertIsInstance(c['pai'], str)
            else:
                tc.assertIsNone(c['tsumogiri'])
            if c['type'] == 'RIICHI':
                tc.assertTrue(c['discards'])
                for d in c['discards']:
                    tc.assertEqual(set(d), {'pai', 'tsumogiri'})
            else:
                tc.assertIsNone(c['discards'])
            if c['type'] in ('CHI', 'PON', 'DAIMINKAN', 'RON'):
                tc.assertIn(c['target'], (1, 2, 3))
                tc.assertIsNotNone(c['pai'])
            if c['type'] in ('CHI', 'PON'):
                tc.assertEqual(len(c['consumed']), 2)
            if c['type'] == 'DAIMINKAN':
                tc.assertEqual(len(c['consumed']), 3)
            if c['type'] == 'ANKAN':
                tc.assertEqual(len(c['consumed']), 4)
        discard_pais = Counter(c['pai'] for c in choices if c['type'] == 'DISCARD')
        if any(n > 1 for n in discard_pais.values()):
            self.stats['choice_same_pai_tsumogiri_and_tedashi'] += 1
        pais = {c['pai'] for c in choices if c['type'] == 'DISCARD'}
        for s in 'mps':
            if f'5{s}' in pais and f'5{s}r' in pais:
                self.stats['choice_red_and_plain_5'] += 1

    def on_event(self, e):
        tc = self.tc
        check_masked_event(tc, e)
        t = e['type']
        self.stats['ev_' + t] += 1
        if t == 'start_kyoku':
            if self.scores is not None:
                tc.assertEqual(e['scores'], self.scores, 'start_kyoku scores != previous settlement')
            self.scores = list(e['scores'])
            self.kyotaku, self.honba = e['kyotaku'], e['honba']
            self.last_hora_target = None
        elif t == 'reach_accepted':
            self.scores[e['actor']] -= 1000
            self.kyotaku += 1
            if 'scores' in e:
                tc.assertEqual(e['scores'], self.scores)
        elif t == 'hora':
            self.check_hora(e)
        elif t == 'ryukyoku':
            self.check_ryukyoku(e)
        elif t == 'end_game':
            tc.assertEqual(len(e['scores']), 4)
            tc.assertEqual(sorted(e['ranks']), [1, 2, 3, 4])

    def check_hora(self, e):
        tc = self.tc
        d = e['detail']
        for k in ('hand', 'melds', 'win_tile', 'han', 'fu', 'yaku', 'yakuman', 'points'):
            tc.assertIsNotNone(d[k], f'hora detail {k} missing')
        tc.assertEqual(d['tsumo'], e['actor'] == e['target'])
        tc.assertEqual(sum(y['han'] for y in d['yaku']), d['han'], 'han breakdown mismatch')
        tc.assertEqual(len(d['hand']) + 3 * len(d['melds']), 13)
        tc.assertEqual(d['ura_markers'], e['ura_markers'])
        tc.assertEqual(sum(e['deltas']), 1000 * self.kyotaku, 'deltas must only add kyotaku')
        win = e['deltas'][e['actor']]
        tc.assertEqual(win, d['points'] + 1000 * self.kyotaku)
        if not d['tsumo'] and not any('包' in y['name'] for y in d['yaku']):
            tc.assertEqual(-e['deltas'][e['target']], d['points'])
        self.kyotaku = 0
        self.scores = [s + x for s, x in zip(self.scores, e['deltas'])]
        tc.assertEqual(e['scores'], self.scores)
        if self.last_hora_target is not None and not d['tsumo'] and e['target'] == self.last_hora_target:
            self.stats['double_ron'] += 1
        self.last_hora_target = e['target'] if not d['tsumo'] else None
        names = {y['name'] for y in d['yaku']}
        self.stats['hora_tsumo' if d['tsumo'] else 'hora_ron'] += 1
        if e['actor'] == 0:
            self.stats['human_hora'] += 1
        for name, key in (('槍槓', 'chankan'), ('嶺上開花', 'rinshan'), ('一発', 'ippatsu')):
            if name in names:
                self.stats[key] += 1
        if d['yakuman']:
            self.stats['yakuman'] += 1

    def check_ryukyoku(self, e):
        tc = self.tc
        d = e['detail']
        tc.assertIn(d['reason'], ('exhaustive_draw', 'kyushu_kyuhai', 'sufuurenta', 'suukansansen',
                                  'suucha_riichi', 'sanchaho'))
        tc.assertTrue(d['reason_ja'])
        if d['reason'] == 'exhaustive_draw':
            n = sum(d['tenpai'])
            if 0 < n < 4:
                expect = [3000 // n if t else -3000 // (4 - n) for t in d['tenpai']]
            else:
                expect = [0, 0, 0, 0]
            tc.assertEqual(e['deltas'], expect, f'tenpai {d["tenpai"]} vs deltas {e["deltas"]}')
            for s, hand in d['hands'].items():
                tc.assertEqual(len(hand) % 3, 1)
        self.scores = [s + x for s, x in zip(self.scores, e['deltas'])]
        tc.assertEqual(e['scores'], self.scores)
        self.stats['ryukyoku_' + d['reason']] += 1


def mask_full_event(e):
    """Apply seat-0 masking to a /api/reveal event for comparison with the seat-0 stream."""
    v = copy.deepcopy(e)
    if v['type'] == 'start_kyoku':
        v['tehais'] = [h if p == 0 else ['?'] * 13 for p, h in enumerate(v['tehais'])]
    if v['type'] == 'tsumo' and v['actor'] != 0:
        v['pai'] = '?'
    if v['type'] == 'ryukyoku':
        v['detail'] = {k: x for k, x in v['detail'].items() if k != 'hands'}
    return v


def check_reveal(tc, full, visible):
    tc.assertEqual(len(full), len(visible))
    unmasked = 0
    for f, v in zip(full, visible):
        vv = copy.deepcopy(v)
        if vv['type'] == 'ryukyoku':
            hands = vv['detail'].pop('hands')
            for s, h in hands.items():
                tc.assertEqual(sorted(h), sorted(f['detail']['hands'][s]))
        tc.assertEqual(mask_full_event(f), vv)
        if f['type'] == 'start_kyoku':
            for p in (1, 2, 3):
                tc.assertNotIn('?', f['tehais'][p])
                unmasked += 1
        if f['type'] == 'tsumo' and f['actor'] != 0:
            tc.assertNotEqual(f['pai'], '?')
    tc.assertGreater(unmasked, 0)


class MortalAdvisor:
    """Test-only helper: a Mortal bot for seat 0 fed with the *seat-0 view events only*
    (exactly what a browser client sees), used to drive realistic human play so that
    riichi / kans / calls actually occur.  Lives in the test client, never in the server."""

    def __init__(self, engine):
        sys.path.insert(0, str(ROOT / 'vendor/Mortal/mortal'))
        from libriichi.mjai import Bot
        from teacher import visible_event
        self.bot = Bot(engine, 0)
        self.visible_event = visible_event
        self.cursor = 0
        self.unmapped = 0

    def suggest(self, events, choices):
        reaction = None
        pending = events[self.cursor:]
        for j, e in enumerate(pending):
            reaction = self.bot.react(json.dumps(self.visible_event(e, 0)),
                                      can_act=bool(choices) and j == len(pending) - 1)
        self.cursor = len(events)
        if not reaction or not choices:
            return None
        r = json.loads(reaction)
        t = r['type']
        cands = []
        if t == 'dahai':
            cands = [c for c in choices if c['type'] == 'DISCARD' and c['pai'] == r['pai']]
            exact = [c for c in cands if c['tsumogiri'] == r.get('tsumogiri')]
            cands = exact or cands
        elif t == 'reach':
            cands = [c for c in choices if c['type'] == 'RIICHI']
        elif t == 'hora':
            cands = [c for c in choices if c['type'] in ('RON', 'TSUMO')]
        elif t == 'none':
            cands = [c for c in choices if c['type'] == 'PASS']
        elif t == 'ryukyoku':
            cands = [c for c in choices if c['type'] == 'KYUSHU_KYUHAI']
        elif t in ('chi', 'pon', 'daiminkan', 'kakan', 'ankan'):
            cands = [c for c in choices if c['type'] == t.upper()
                     and sorted(c['consumed']) == sorted(r.get('consumed', []))]
        if not cands:
            self.unmapped += 1
            return None
        return cands[0]


class Policy:
    """Scripted human. Randomness is client-side only (test process).

    kinds: first, random, aggressive, calls, kan (priority lists + random fallback),
           mortal (follow a seat-0 Mortal advisor), mortal_calls / mortal_kan / mortal_riichi
           (take those actions whenever offered, otherwise follow the advisor).
    """
    ORDERS = {
        'aggressive': PRIORITY,
        'calls': ['TSUMO', 'RON', 'DAIMINKAN', 'PON', 'CHI', 'KAKAN', 'ANKAN', 'RIICHI'],
        'kan': ['TSUMO', 'RON', 'ANKAN', 'KAKAN', 'DAIMINKAN', 'PON', 'RIICHI'],
        'mortal': [],
        'mortal_calls': ['TSUMO', 'RON', 'DAIMINKAN', 'KAKAN', 'ANKAN', 'PON', 'CHI'],
        'mortal_kan': ['TSUMO', 'RON', 'ANKAN', 'KAKAN', 'DAIMINKAN', 'KYUSHU_KYUHAI', 'RIICHI'],
        'mortal_riichi': ['TSUMO', 'RON', 'RIICHI', 'ANKAN', 'KAKAN'],
    }

    def __init__(self, kind, rng_seed=0, engine=None):
        self.kind = kind
        self.rng = random.Random(rng_seed)
        self.picked = Counter()
        self.riichi_toggle = 0
        self.advisor = MortalAdvisor(engine) if kind.startswith('mortal') else None

    def choose(self, choices, events=None):
        """Returns (choice dict, discard or None)."""
        advice = self.advisor.suggest(events, choices) if self.advisor else None
        if self.kind == 'first':
            pick = choices[0]
        elif self.kind == 'random':
            pick = self.rng.choice(choices)
        else:
            pick = None
            for t in self.ORDERS[self.kind]:
                pick = next((c for c in choices if c['type'] == t), None)
                if pick:
                    break
            if pick is None:
                pick = advice
            if pick is None:
                non_pass = [c for c in choices if c['type'] != 'PASS'] or choices
                pick = self.rng.choice(non_pass)
        discard = None
        if pick['type'] == 'RIICHI':
            self.riichi_toggle += 1
            if self.riichi_toggle % 2 == 1:
                discard = self.rng.choice(pick['discards'])
                self.picked['RIICHI_atomic'] += 1
            else:
                self.picked['RIICHI_two_step'] += 1
        self.picked[pick['type']] += 1
        return pick, discard
