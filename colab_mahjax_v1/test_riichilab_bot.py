"""Unit tests for riichilab_bot.py (CPU only).

    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= /tmp/mjriichilab-venv/bin/python -m unittest test_riichilab_bot -v

(a) Observation base64 round trip + delta / full-history / repeated feeding give identical tracker state and
    identical actions (no double feeding).
(b) Full 4-player hanchan in local RiichiEnv with the real v6 checkpoint + advance_normal_or_yakuhai guard:
    0 exceptions, 0 chombo, fallback_count == 0, p50 latency < 20 ms.
(c) WebSocket message handling with mocked start_game -> request_action (base64 obs + request_id) -> end_game,
    both through ``RiichiLabSession.handle`` and the async ``serve_connection`` loop with a fake socket.
Wall seeds: riichienv namespace, ``SMOKE_SEED_BASE`` + small offsets (local smoke only; no ledger overlap).
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import unittest
from pathlib import Path

os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import riichilab_bot as rb  # noqa: E402
from riichienv import Observation, RiichiEnv  # noqa: E402

CKPT = Path(__file__).resolve().parent / 't1p_treat_v6_guardon_45m/actor_params_Bplusplus_v2.pkl'
GUARD = 'advance_normal_or_yakuhai'
_POLICY = None


def shared_policy():
    """One JIT-compiled policy for the whole module (compiling per test would dominate the runtime)."""
    global _POLICY
    if _POLICY is None:
        _POLICY = rb.MahjaxPolicy(str(CKPT), risk_alpha=0.0, call_shanten_guard=GUARD)
        _POLICY.warmup()
    return _POLICY


def new_agent():
    return rb.MahjaxRiichiEnvAgent(str(CKPT), call_shanten_guard=GUARD, policy=shared_policy(),
                                   log=lambda m: print(f'[agent] {m}'))


def with_events(obs, events):
    """Same observation, ``events`` replaced (as a server sending a full history would)."""
    payload = json.loads(base64.b64decode(obs.serialize_to_base64()))
    payload['events'] = list(events)
    return Observation.deserialize_from_base64(base64.b64encode(json.dumps(payload).encode()).decode())


class _StubObs:
    def __init__(self, seat, events):
        self.player_id = seat
        self._events = [json.dumps(e) for e in events]

    def new_events(self):
        return list(self._events)


class TestEventFeeding(unittest.TestCase):
    """(a) serialization round trip and feeding modes."""

    def test_overlap_dedup_synthetic(self):
        agent = new_agent()
        hand = ['1m', '2m', '3m', '4m', '5m', '6m', '7m', '8m', '9m', '1p', '2p', '3p', '4p']
        q = ['?'] * 13
        evs = [{'type': 'start_game', 'id': 0},
               {'type': 'start_kyoku', 'bakaze': 'E', 'kyoku': 1, 'honba': 0, 'kyotaku': 0, 'oya': 0,
                'scores': [25000] * 4, 'dora_marker': '1s', 'tehais': [hand, q, q, q]},
               {'type': 'tsumo', 'actor': 0, 'pai': '5p'},
               {'type': 'dahai', 'actor': 0, 'pai': '1m', 'tsumogiri': False},
               {'type': 'tsumo', 'actor': 1, 'pai': '?'},
               {'type': 'dahai', 'actor': 1, 'pai': 'E', 'tsumogiri': True}]
        self.assertEqual(agent.observe(_StubObs(0, evs[:3])), 3)
        fp = agent.fingerprint()
        self.assertEqual(agent.observe(_StubObs(0, evs[:3])), 0)  # same observation twice
        self.assertEqual(agent.fingerprint(), fp)
        self.assertEqual(agent.observe(_StubObs(0, evs[1:])), 3)  # full kyoku history: only the 3 new
        ref = new_agent()
        ref.observe(_StubObs(0, evs[:3]))
        ref.observe(_StubObs(0, evs[3:]))  # pure delta
        self.assertEqual(agent.fingerprint(), ref.fingerprint())
        self.assertEqual(agent.observe(_StubObs(0, evs)), 0)  # full game history, nothing new
        self.assertEqual(agent.tracker.n_disc.tolist(), [1, 1, 0, 0])
        # a new start_game resets the game
        self.assertEqual(agent.observe(_StubObs(0, evs[:2])), 2)
        self.assertEqual(agent.tracker.n_disc.tolist(), [0, 0, 0, 0])

    def test_roundtrip_and_full_history_feeding(self):
        a_delta, b_roundtrip, c_full = new_agent(), new_agent(), new_agent()
        cum = []  # every event seat 0 has been shown this game (strings, as the env produced them)
        stats = {'n': 0}

        def on_obs(obs, action):
            cum.extend(obs.new_events())
            restored = Observation.deserialize_from_base64(obs.serialize_to_base64())
            self.assertEqual(restored.new_events(), obs.new_events())
            self.assertEqual(sorted(x.to_mjai() for x in restored.legal_actions()),
                             sorted(x.to_mjai() for x in obs.legal_actions()))
            act_b = b_roundtrip.act(restored)
            self.assertEqual(act_b.to_mjai(), action.to_mjai())
            fp = b_roundtrip.fingerprint()
            self.assertEqual(fp, a_delta.fingerprint())
            # the very same observation fed again must not double-feed
            self.assertEqual(b_roundtrip.observe(restored), 0)
            self.assertEqual(b_roundtrip.fingerprint(), fp)
            # server variant: full kyoku history in every observation
            ks = max(i for i, s in enumerate(cum) if json.loads(s).get('type') == 'start_kyoku')
            act_c = c_full.act(with_events(obs, cum[ks:]))
            self.assertEqual(act_c.to_mjai(), action.to_mjai())
            self.assertEqual(c_full.fingerprint()[:-1], fp[:-1])  # (history length differs by design)
            stats['n'] += 1

        r = rb.play_local_game(a_delta, rb.SMOKE_SEED_BASE + 11, opponent='random', game_mode='4p-red-east',
                               on_obs=on_obs)
        self.assertGreater(stats['n'], 20)
        for ag in (a_delta, b_roundtrip, c_full):
            self.assertEqual(ag.exceptions, 0)
            self.assertEqual(ag.fallback_count, 0, ag.fallback_examples)
        self.assertEqual(r['chombo'], 0)
        self.assertGreater(b_roundtrip.events_dedup_skipped, 0)
        self.assertGreater(c_full.events_dedup_skipped, 0)


class TestLocalHanchan(unittest.TestCase):
    """(b) real checkpoint, full 4-player hanchan."""

    def test_full_hanchan_real_checkpoint(self):
        self.assertTrue(CKPT.exists(), CKPT)
        agent = new_agent()
        self.assertEqual(agent.policy.obs_version, 'v6')
        self.assertEqual(agent.policy.call_shanten_guard, GUARD)
        r = rb.play_local_game(agent, rb.SMOKE_SEED_BASE + 21, opponent='random', game_mode='4p-red-half')
        s = agent.summary()
        print(f'\n[hanchan] {json.dumps({k: v for k, v in r.items() if k != "illegal_events"})}')
        print(f'[hanchan] agent: {json.dumps({k: v for k, v in s.items() if k != "fallback_examples"})}')
        self.assertTrue(r['done'], r['aborted'])
        self.assertEqual(r['aborted'], '')
        self.assertGreater(r['decisions'], 0)
        self.assertEqual(r['exceptions'], 0)
        self.assertEqual(r['chombo'], 0, r['illegal_events'])
        self.assertEqual(agent.fallback_count, 0, agent.fallback_examples)
        self.assertEqual(s['own_hand_tracker_mismatch'], 0)
        self.assertLess(r['latency_ms_p50'], 20.0)


class _FakeWS:
    def __init__(self, messages):
        self._msgs = [json.dumps(m) for m in messages]
        self.sent = []

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._msgs:
            raise StopAsyncIteration
        return self._msgs.pop(0)

    async def send(self, data):
        self.sent.append(data)


class TestWebSocketHandler(unittest.TestCase):
    """(c) mocked RiichiLab messages."""

    @staticmethod
    def first_obs(seed):
        env = RiichiEnv(game_mode='4p-red-half')
        obs_dict = env.reset(seed=seed)
        pid, obs = next(iter(obs_dict.items()))
        return int(pid), obs

    def _check_response(self, obs, resp, rid):
        self.assertEqual(resp['request_id'], rid)
        mjai = {k: v for k, v in resp.items() if k != 'request_id'}
        self.assertIn(mjai['type'], ('dahai', 'reach', 'hora', 'ankan', 'kakan', 'ryukyoku', 'none'))
        json.dumps(mjai)  # JSON-serialisable
        self.assertIsNotNone(obs.select_action_from_mjai(mjai), mjai)

    def test_session_handle(self):
        pid, obs = self.first_obs(rb.SMOKE_SEED_BASE + 31)
        agent = new_agent()
        sess = rb.RiichiLabSession(agent, log=lambda m: None)
        self.assertIsNone(sess.handle({'type': 'start_game', 'id': pid}))
        resp = sess.handle({'type': 'request_action', 'request_id': 'req-42',
                            'observation': obs.serialize_to_base64()})
        self._check_response(obs, resp, 'req-42')
        self.assertIsNone(sess.handle({'type': 'end_game', 'scores': [31000, 25000, 24000, 20000]}))
        self.assertEqual(sess.games_completed, 1)
        rec = sess.completed[0]
        self.assertEqual(rec['seat'], pid)
        self.assertEqual(rec['rank'], rb.rank_of([31000, 25000, 24000, 20000], pid) + 1)
        self.assertEqual(rec['decisions'], 1)
        self.assertEqual(rec['fallbacks'], 0)
        self.assertEqual(agent.exceptions, 0)

    def test_serve_connection_fake_socket(self):
        pid, obs = self.first_obs(rb.SMOKE_SEED_BASE + 32)
        agent = new_agent()
        sess = rb.RiichiLabSession(agent, log=lambda m: None)
        ws = _FakeWS([{'type': 'start_game', 'id': pid},
                      {'type': 'request_action', 'request_id': 7, 'observation': obs.serialize_to_base64()},
                      {'type': 'request_action', 'observation': obs.serialize_to_base64()},  # repeat, no id
                      {'type': 'end_game', 'scores': [25000, 25000, 25000, 25000]}])
        matches = []
        done = asyncio.run(rb.serve_connection(ws, sess, on_match=matches.append))
        self.assertEqual(done, 1)
        self.assertEqual(len(ws.sent), 2)
        r1, r2 = (json.loads(x) for x in ws.sent)
        self._check_response(obs, r1, 7)
        self.assertNotIn('request_id', r2)
        self.assertEqual(r1['type'], r2['type'])  # repeated observation is not double-fed
        self.assertEqual(matches[0]['decisions'], 2)
        self.assertEqual(matches[0]['fallbacks'], 0)

    def test_bad_observation_still_answers(self):
        sess = rb.RiichiLabSession(new_agent(), log=lambda m: None)
        resp = sess.handle({'type': 'request_action', 'request_id': 'x', 'observation': '!!!not-base64!!!'})
        self.assertEqual(resp, {'type': 'none', 'request_id': 'x'})

    def test_token_redaction(self):
        self.assertEqual(rb.redact('Bearer abc123 failed', 'abc123'), 'Bearer *** failed')


if __name__ == '__main__':
    unittest.main()
