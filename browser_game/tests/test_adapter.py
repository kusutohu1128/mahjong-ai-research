"""In-process adapter tests with the real Mortal teacher on CPU.

Run: CUDA_VISIBLE_DEVICES="" .venv/bin/python -m unittest discover -s browser_game/tests -p 'test_adapter.py' -v
"""
import json
import os
import time
import unittest
from collections import Counter

from test_common import Policy, Tracker, assert_no_secrets, check_reveal  # noqa: F401  (sets sys.path)

import torch

from engine_adapter import BadRequest, EngineFailure, GameSession, NotDone, Stale, action_type, tile_str
from teacher import Teacher

torch.set_num_threads(2)
assert not torch.cuda.is_available(), 'tests must run with CUDA_VISIBLE_DEVICES=""'
TEACHER = Teacher('cpu')
STATS = Counter()


def raw_key(game, action):
    t = action_type(action)
    pai = tile_str(action.tile) if action.tile is not None else None
    consumed = tuple(sorted(tile_str(x) for x in action.consume_tiles))
    if t in ('PASS', 'RIICHI', 'KYUSHU_KYUHAI'):
        pai = None
    if t == 'ANKAN' and pai is None and consumed:
        pai = consumed[0].rstrip('r')
    tg = None
    if t == 'DISCARD':
        drawn = game.env.drawn_tile
        tg = drawn is not None and action.tile == drawn
    return (t, pai, consumed, tg)


def play(tc, game, policy, seed=None, check_raw=True):
    tracker = Tracker(tc, seed)
    v = tracker.check(game.view())
    while not v['done']:
        if check_raw:
            # Every raw legal action is represented exactly once; each index maps back correctly.
            legal = game._human_legal()
            raw = Counter(raw_key(game, a) for a in legal)
            shown = [(c['type'], c['pai'], tuple(sorted(c['consumed'])), c['tsumogiri']) for c in v['choices']]
            tc.assertEqual(set(raw), set(shown))
            tc.assertEqual(len(shown), len(set(shown)))
            for item in game._choices():
                tc.assertEqual(raw_key(game, item['action']), shown[item['choice']['index']])
            if len(legal) > len(shown):
                STATS['raw_duplicates_collapsed'] += len(legal) - len(shown)
        pick, discard = policy.choose(v['choices'], tracker.events)
        v = tracker.check(game.act(v['seq'], pick['index'], discard), acted=True)
        if pick['type'] == 'RIICHI' and discard is None:
            tc.assertTrue(v['done'] or all(c['type'] == 'DISCARD' for c in v['choices']))
            tc.assertEqual({(c['pai'], c['tsumogiri']) for c in v['choices']},
                           {(d['pai'], d['tsumogiri']) for d in pick['discards']})
        if pick['type'] == 'RIICHI':
            reach = [e for e in tracker.events if e['type'] == 'reach' and e['actor'] == 0]
            tc.assertTrue(reach)
            if discard is not None:
                last_dahai = [e for e in tracker.events if e['type'] == 'dahai' and e['actor'] == 0][-1]
                tc.assertEqual((last_dahai['pai'], last_dahai['tsumogiri']), (discard['pai'], discard['tsumogiri']))
    tc.assertEqual(game.stats['detail_fallback'], 0)
    tc.assertEqual(game.stats.get('han_mismatch', 0), 0)
    tc.assertEqual(game.stats['empty_human_obs'], 0)
    check_reveal(tc, game.reveal()['events'], tracker.events)
    STATS.update(tracker.stats)
    STATS.update({'picked_' + k: n for k, n in policy.picked.items()})
    return tracker


class AdapterTests(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        print('\n[adapter stats]', json.dumps(dict(sorted(STATS.items())), ensure_ascii=False), flush=True)

    def test_east_games_multiple_policies(self):
        t0 = time.time()
        for i, kind in enumerate(['first', 'random', 'aggressive', 'calls']):
            seed = 7100 + i
            game = GameSession(TEACHER, 'east', seed=seed)
            tr = play(self, game, Policy(kind, rng_seed=i), seed=seed)
            self.assertEqual(tr.events[-1]['type'], 'end_game')
        print(f'\n[east x4] {time.time() - t0:.1f}s', flush=True)

    def test_kyushu_kyuhai_by_human(self):
        """Seed 412: seat 0 (dealer of E1) can declare kyushu kyuhai on its first draw."""
        game = GameSession(TEACHER, 'east', seed=412)
        tr = Tracker(self, 412)
        v = tr.check(game.view())
        ky = [c for c in v['choices'] if c['type'] == 'KYUSHU_KYUHAI']
        self.assertEqual(len(ky), 1)
        self.assertIsNone(ky[0]['pai'])
        self.assertTrue(any(c['type'] == 'DISCARD' for c in v['choices']))
        v = tr.check(game.act(v['seq'], ky[0]['index']), acted=True)
        ryu = [e for e in tr.events if e['type'] == 'ryukyoku']
        self.assertEqual(len(ryu), 1)
        d = ryu[0]['detail']
        self.assertEqual((d['reason'], d['reason_ja'], d['tenpai'], d['hands']),
                         ('kyushu_kyuhai', '九種九牌', None, {}))
        self.assertEqual(ryu[0]['deltas'], [0, 0, 0, 0])
        STATS['kyushu_kyuhai_human'] += 1
        while not v['done']:
            v = tr.check(game.act(v['seq'], 0), acted=True)
        check_reveal(self, game.reveal()['events'], tr.events)
        STATS.update(tr.stats)

    def test_tsumogiri_flag_matches_engine(self):
        """A DISCARD choice with tsumogiri=true must produce dahai.tsumogiri=true and vice versa."""
        game = GameSession(TEACHER, 'east', seed=7200)
        tr = Tracker(self, 7200)
        v = tr.check(game.view())
        checked = 0
        while not v['done'] and checked < 60:
            ds = [c for c in v['choices'] if c['type'] == 'DISCARD']
            pick = ds[checked % len(ds)] if ds else v['choices'][0]
            v = tr.check(game.act(v['seq'], pick['index']), acted=True)
            if pick['type'] == 'DISCARD':
                dahai = [e for e in tr.events if e['type'] == 'dahai' and e['actor'] == 0][-1]
                self.assertEqual((dahai['pai'], dahai['tsumogiri']), (pick['pai'], pick['tsumogiri']))
                checked += 1
        self.assertGreater(checked, 10)

    def test_errors_and_stale(self):
        game = GameSession(TEACHER, 'east', seed=7300)
        v = game.view()
        with self.assertRaises(Stale):
            game.act(v['seq'] + 1, 0)
        for bad in (True, -1, len(v['choices']), '0', 1.0, None):
            with self.assertRaises(BadRequest):
                game.act(v['seq'], bad)
        with self.assertRaises(BadRequest):
            game.act(True, 0)
        with self.assertRaises(BadRequest):
            game.view(since=10 ** 6)
        with self.assertRaises(BadRequest):
            game.view(since=True)
        nonriichi = next(c for c in v['choices'] if c['type'] != 'RIICHI')
        with self.assertRaises(BadRequest):
            game.act(v['seq'], nonriichi['index'], {'pai': '1m', 'tsumogiri': False})
        with self.assertRaises(NotDone):
            game.reveal()
        # State untouched by rejected requests.
        self.assertEqual(game.view(), v)
        with self.assertRaises(BadRequest):
            GameSession(TEACHER, 'south')

    def test_since(self):
        game = GameSession(TEACHER, 'east', seed=7400)
        v = game.view()
        n = v['event_count']
        v2 = game.act(v['seq'], 0, since=n)
        self.assertEqual(v2['event_base'], n)
        self.assertEqual(v2['events'], game.view()['events'][n:])

    def test_teacher_reuse_has_no_state_leak(self):
        """Same seed + same deterministic human policy -> identical game, whether the teacher is
        fresh or was used for another (unfinished) game just before."""
        def run(teacher):
            g = GameSession(teacher, 'east', seed=7500)
            v = g.view()
            while not v['done']:
                v = g.act(v['seq'], 0)
            return g.reveal()['events']
        fresh = run(Teacher('cpu'))
        # Pollute the shared teacher with a half-played different game, then replay.
        g = GameSession(TEACHER, 'east', seed=999)
        v = g.view()
        for _ in range(15):
            v = g.act(v['seq'], len(v['choices']) - 1)
        self.assertEqual(run(TEACHER), fresh)

    def test_teacher_failure_is_sticky_500(self):
        class Flaky:
            def __init__(self, inner, fail_after):
                self.inner, self.n, self.fail_after = inner, 0, fail_after

            def reset(self):
                self.inner.reset()

            def actions(self, log, obs):
                self.n += 1
                if self.n > self.fail_after:
                    raise ValueError('Unmapped teacher action: secret hand 1m2m3m')
                return self.inner.actions(log, obs)

        game = GameSession(Flaky(TEACHER, 30), 'east', seed=7600)
        v = game.view()
        with self.assertRaises(EngineFailure):
            while not v['done']:
                v = game.act(v['seq'], 0)
        self.assertTrue(game.failed)
        with self.assertRaises(EngineFailure):
            game.view()
        with self.assertRaises(EngineFailure):
            game.act(v['seq'], 0)
        with self.assertRaises(EngineFailure):
            game.reveal()


if __name__ == '__main__':
    unittest.main()
