import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

from jev_agent import duel, micro_duel
from jev_agent.client import DecisionError
from jev_agent.microspecialist import (HighBudgetDecisionsClient, MicroClient, MicroMockClient,
                                        PROMPTS)
from jev_agent.openai_decisions import MODEL, payload_for
from jev_agent.public import choices
from test_agent import Action, Observation, Response


def setUpModule():
    global network_guard
    network_guard = patch('urllib.request.urlopen', side_effect=AssertionError('network forbidden'))
    network_guard.start()


def tearDownModule():
    network_guard.stop()


def observe(actions, drawn=20):
    obs = Observation()
    obs.drawn_tile = drawn
    obs.legal_actions = lambda: actions
    return obs


class Selector(MicroMockClient):
    def __init__(self, desired=None, fail=None):
        super().__init__()
        self.desired, self.fail, self.seen = desired or {}, fail, []

    def decide(self, body):
        payload_for(body)
        stage = next(k for k, v in PROMPTS.items() if body['questions']['action']['instructions'].endswith(v))
        self.seen.append((stage, body))
        if stage == self.fail:
            raise RuntimeError('fake-secret')
        options = [json.loads(x) for x in body['questions']['action']['criteria'].values()]
        if stage in self.desired:
            for i, option in enumerate(options):
                if all(option.get(k) == v for k, v in self.desired[stage].items()):
                    self.calls += 1
                    return f'a{i}'
            raise AssertionError('test choice not found')
        return super().decide(body)


class MicroTests(unittest.TestCase):
    def test_each_tile_gets_four_independent_votes_and_arbiter_maps_physical_action(self):
        actions = [Action('DISCARD', 16), Action('DISCARD', 17), Action('DISCARD', 20), Action('DISCARD', 21)]
        obs = observe(actions, drawn=20)
        client = Selector({'arbiter': {'original_action_id': 'a3'}})
        wrapper = MicroClient(client)
        selected = duel.select(obs, wrapper, 'pure', [])
        self.assertIs(selected, actions[3])
        stages = [s for s, _ in client.seen]
        self.assertEqual(stages.count('threat'), 3)
        for stage in ('keep', 'shape', 'tile_yaku', 'tile_defense'):
            self.assertEqual(stages.count(stage), 4)
        self.assertEqual(stages.count('arbiter'), 1)
        self.assertEqual(stages.count('pairwise'), 6)  # four discards, all 4C2 pairs
        for stage, question in client.seen:
            if stage == 'pairwise':
                options = [json.loads(v) for v in question['questions']['action']['criteria'].values()]
                self.assertEqual(len(options), 2)
                self.assertNotEqual(options[0]['original_action_id'], options[1]['original_action_id'])
                pair_state = json.loads(question['state'])
                self.assertNotIn('tile_verdicts', pair_state)
                self.assertNotIn('pairwise_wins', pair_state)
        self.assertEqual(len(wrapper.traces[0]['pairwise_wins']), 4)
        self.assertEqual(sum(x['wins'] for x in wrapper.traces[0]['pairwise_wins']), 6)
        states = [json.loads(body['state']) for stage, body in client.seen if stage == 'keep']
        self.assertEqual([x['target_discard']['original_action_id'] for x in states], ['a0', 'a1', 'a2', 'a3'])
        self.assertEqual([x['target_discard']['tile'] for x in states], ['5mr', '5m', '6m', '6m'])
        # All independent tile judges compare against identical legal alternatives.
        for state in states:
            catalog = state['legal_discard_candidates']
            self.assertEqual([entry['original_action_id'] for entry in catalog], ['a0', 'a1', 'a2', 'a3'])
            self.assertEqual([entry['action']['tile'] for entry in catalog], ['5mr', '5m', '6m', '6m'])
            self.assertNotIn('tile_verdicts', state)
        self.assertIn('compare the target discard against EVERY other legal discard', PROMPTS['keep'])
        self.assertNotEqual(states[2]['target_discard']['tsumogiri'], states[3]['target_discard']['tsumogiri'])
        for stage, body in client.seen:
            state = json.loads(body['state'])
            if stage in ('keep', 'shape', 'tile_yaku', 'tile_defense'):
                self.assertNotIn('tile_verdicts', state)
                self.assertEqual(set(state['global_strategy_advice']['opponent_threats']), {'1', '2', '3'})
            if stage in ('placement', 'defense', 'yaku', 'tempo', 'openness', 'threat'):
                self.assertNotIn('global_strategy_advice', state)
            if stage == 'arbiter':
                self.assertEqual(len(state['tile_verdicts']), 4)
        text = json.dumps(client.seen)
        for forbidden in ('FLEXIBLE', 'SECRET_HAND', 'SECRET_WALL', 'SECRET_DRAW', 'SECRET_SEED'):
            self.assertNotIn(forbidden, text)
        self.assertEqual(len(wrapper.traces[0]['tile_verdicts']), 4)

    def test_reactions_declarations_and_mixed_actions(self):
        reactions = [Action('PASS'), Action('RON', 0), Action('CHI', 9, [0, 4]), Action('PON', 9, [16, 17]), Action('DAIMINKAN', 9, [0, 1, 2])]
        for i, action in enumerate(reactions):
            c = Selector({'reaction': {'original_action_id': f'a{i}'}})
            self.assertIs(duel.select(observe(reactions), MicroClient(c), 'pure', []), action)
        actions = [Action('DISCARD', 16), Action('DISCARD', 20), Action('RIICHI'),
                   Action('ANKAN', 4, [4, 5, 6, 7]), Action('KAKAN', 8), Action('TSUMO', 20),
                   Action('KYUSHU_KYUHAI'), Action('PASS'), Action('CHI', 9, [0, 4])]
        for i in range(2, len(actions)):
            c = Selector({'declaration': {'original_action_id': f'a{i}'}})
            self.assertIs(duel.select(observe(actions), MicroClient(c), 'pure', []), actions[i])
            self.assertNotIn('keep', [s for s, _ in c.seen])
        c = Selector({'declaration': {'type': 'CONTINUE'}, 'arbiter': {'original_action_id': 'a1'}})
        self.assertIs(duel.select(observe(actions), MicroClient(c), 'pure', []), actions[1])
        self.assertEqual(sum(s == 'keep' for s, _ in c.seen), 2)
        c = Selector({'fallback': {'original_action_id': 'a1'}})
        other = [Action('RIICHI'), Action('ANKAN', 4)]
        self.assertIs(duel.select(observe(other), MicroClient(c), 'pure', []), other[1])

    def test_forced_and_errors_fail_closed(self):
        c = Selector(fail='keep')
        self.assertEqual(duel.select(observe([Action('PASS')]), MicroClient(c), 'pure', []).action_type, 'PASS')
        self.assertEqual(c.seen, [])
        wrapper = MicroClient(c)
        with self.assertRaisesRegex(DecisionError, 'micro specialist decision failed'):
            duel.select(observe([Action('DISCARD', 16), Action('DISCARD', 20)]), wrapper, 'pure', [])
        self.assertFalse(wrapper.decisions[-1]['success'])
        class Invalid(MicroMockClient):
            def decide(self, body): return 'a999'
        with self.assertRaises(DecisionError):
            duel.select(observe([Action('PASS'), Action('RON', 1)]), MicroClient(Invalid()), 'pure', [])

    def test_full_offline_game_against_mortal(self):
        wrapper = MicroClient(MicroMockClient())
        first = []
        result = duel.play(918700, 0, 'pure', wrapper, first)
        self.assertGreater(wrapper.stage_counts['keep'], 5)
        self.assertEqual(wrapper.stage_counts['keep'], wrapper.stage_counts['shape'])
        self.assertEqual(wrapper.stage_counts['keep'], wrapper.stage_counts['tile_yaku'])
        self.assertEqual(wrapper.stage_counts['keep'], wrapper.stage_counts['tile_defense'])
        self.assertTrue(first)
        self.assertEqual(sum(result['scores']), 100000)
        self.assertEqual(sorted(result['ranks']), [1, 2, 3, 4])

    def test_first_hand_mode_stops_at_hand_boundary_without_claiming_final_rank(self):
        mock = MicroClient(MicroMockClient())
        first = []
        result = micro_duel.play_first_hand(42, 0, mock, first)
        self.assertTrue(result['hand_complete'])
        self.assertIsNone(result['ranks'])
        self.assertEqual(len(result['scores']), 4)
        self.assertGreater(result['hand_steps'], 5)
        self.assertLess(result['hand_steps'], 700)
        self.assertGreater(mock.stage_counts['pairwise'], 1)
        self.assertTrue(first)

    def test_cli_first_decision_and_sanitized_failure(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(micro_duel, 'HERE', Path(tmp)):
            def first(seed, seat, variant, client, first_action):
                duel.select(observe([Action('DISCARD', 16), Action('DISCARD', 20)]), client, variant, first_action)
            with patch.object(micro_duel, 'play', side_effect=first), redirect_stdout(io.StringIO()) as output:
                self.assertEqual(micro_duel.main(['--one-decision', '--out', 'sample.jsonl']), 0)
                rows = [json.loads(line) for line in output.getvalue().splitlines()]
                self.assertEqual(rows[1]['status'], 'incomplete')
                self.assertEqual(rows[2]['status'], 'complete')
                self.assertEqual(rows[2]['first_action']['type'], 'DISCARD')
                self.assertEqual(rows[2]['stage_requests']['keep'], 2)
            with patch.object(micro_duel, 'play', side_effect=RuntimeError('fake-secret')), redirect_stdout(io.StringIO()) as output:
                self.assertEqual(micro_duel.main(['--out', 'fail.jsonl']), 1)
                self.assertNotIn('fake-secret', output.getvalue())
                self.assertEqual(json.loads(output.getvalue().splitlines()[-1])['status'], 'incomplete')


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {'OPENAI_API_KEY': 'fake-secret'}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.body = duel.body_for(observe([Action('DISCARD', 16), Action('DISCARD', 20)]),
                                  choices(observe([Action('DISCARD', 16), Action('DISCARD', 20)])), 'pure', MODEL)

    def client(self, **kw):
        params = dict(live=True, max_calls=12000, max_input_tokens=25_000_000, max_cost_usd=Decimal('3'))
        params.update(kw)
        return HighBudgetDecisionsClient(**params)

    def response(self, **kw):
        result = {'model': MODEL, 'answers': [{'type': 'choice', 'name': 'action', 'choice': 'a0'}],
                  'usage': {'input_tokens': 100, 'input_tokens_details': {'cached_tokens': 10}}}
        result.update(kw)
        return Response(result)

    def test_limits_preflight_and_attempts(self):
        for kw in ({'live': False}, {'max_calls': 12001}, {'max_input_tokens': 25000001},
                   {'max_cost_usd': Decimal('3.01')}, {'timeout': 6}, {'retries': 1}):
            with self.subTest(kw=kw), self.assertRaises(ValueError): self.client(**kw)
        with patch('urllib.request.urlopen') as urlopen:
            with self.assertRaises(DecisionError): self.client(max_input_tokens=1).decide(self.body)
            urlopen.assert_not_called()
        c = self.client(max_calls=1)
        with patch('urllib.request.urlopen', return_value=self.response()) as urlopen:
            self.assertEqual(c.decide(self.body), 'a0')
            with self.assertRaises(DecisionError): c.decide(self.body)
            self.assertEqual(urlopen.call_count, 1)
        self.assertEqual((c.calls, c.input_tokens, c.cached_tokens), (1, 100, 10))

    def test_invalid_response_and_network_stop_without_leaks(self):
        for response in (self.response(model='wrong'), self.response(usage={}),
                         self.response(answers=[{'name': 'action', 'type': 'choice', 'choice': 'a999'}]),
                         self.response(usage={'input_tokens': 999999})):
            c = self.client()
            with patch('urllib.request.urlopen', return_value=response) as urlopen:
                with self.assertRaises(DecisionError): c.decide(self.body)
                with self.assertRaises(DecisionError): c.decide(self.body)
                self.assertEqual(urlopen.call_count, 1)
        c = self.client()
        with patch('urllib.request.urlopen', side_effect=URLError('fake-secret')):
            with self.assertRaises(DecisionError) as error: c.decide(self.body)
        self.assertTrue(c.unknown_usage)
        self.assertNotIn('fake-secret', str(error.exception) + json.dumps(c.records))


if __name__ == '__main__':
    unittest.main()
