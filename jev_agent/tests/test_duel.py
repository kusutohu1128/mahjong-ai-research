import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

from jev_agent import duel
from jev_agent.client import DecisionError, LiveClient, MockClient
from jev_agent.public import choices
from test_agent import Action, Observation, Response


def setUpModule():
    global network_guard
    network_guard = patch('urllib.request.urlopen', side_effect=AssertionError('network forbidden in tests'))
    network_guard.start()


def tearDownModule():
    network_guard.stop()


class PromptTests(unittest.TestCase):
    def test_only_instruction_changes_and_no_hidden_inputs(self):
        obs = Observation()
        opts = choices(obs)
        pure = duel.body_for(obs, opts, 'pure')
        instructed = duel.body_for(obs, opts, 'instructed')
        self.assertEqual(pure['state'], instructed['state'])
        pq, iq = pure['questions']['action'], instructed['questions']['action']
        self.assertEqual(pq['criteria'], iq['criteria'])
        self.assertNotEqual(pq['instructions'], iq['instructions'])
        iq['instructions'] = pq['instructions']
        self.assertEqual(pure, instructed)
        for forbidden in ('SECRET_HAND', 'SECRET_WALL', 'SECRET_DRAW', 'SECRET_SEED', 'shanten', 'ukeire', 'teacher'):
            self.assertNotIn(forbidden, json.dumps(instructed))
        for term in ('seat wind', 'round wind', 'guest wind', 'defensive', 'Dragons', 'dora', 'never'):
            self.assertIn(term, duel.GUIDANCE)
        self.assertEqual(duel.PROMPT_VERSION, 'jev-duel-instructions-v1')
        self.assertEqual(pq['instructions'], duel.NEUTRAL)

    def test_selection_preserves_red_and_followup(self):
        obs = Observation()
        class Chosen:
            model = 'jev-1.14.0'
            def __init__(self): self.kind = 'RIICHI'
            def decide(self, body):
                return next(k for k, v in body['questions']['action']['criteria'].items() if json.loads(v)['type'] == self.kind)
        client, first = Chosen(), []
        self.assertEqual(duel.select(obs, client, 'pure', first).action_type, 'RIICHI')
        client.kind = 'DISCARD'
        obs.legal_actions = lambda: [Action('DISCARD', 16), Action('DISCARD', 17)]
        self.assertEqual(duel.select(obs, client, 'pure', first).tile, 16)
        self.assertEqual(first[0]['type'], 'RIICHI')


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {'TYPESAFE_API_KEY': 'fake-secret'}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.body = duel.body_for(Observation(), choices(Observation()), 'pure')

    def client(self, **kwargs):
        opts = dict(max_calls=10, max_input_tokens=1000000, max_cost_usd=Decimal('.1'),
                    timeout=1.5, retries=2, model='jev-1.14.0')
        opts.update(kwargs)
        return duel.BudgetClient(**opts)

    def response(self, **kwargs):
        payload = {'model': 'jev-1.14.0', 'answers': {'action': {'type': 'choice', 'choice': 'a0'}},
                   'usage': {'input_tokens': 100, 'output_tokens': 2}}
        payload.update(kwargs)
        return Response(payload)

    def test_http_success_and_over_five_calls(self):
        client = self.client()
        with patch('urllib.request.urlopen', side_effect=lambda *a, **k: self.response()) as urlopen:
            for _ in range(6): self.assertEqual(client.decide(self.body), 'a0')
        self.assertEqual(client.calls, 6)
        self.assertEqual(client.input_tokens, 600)
        self.assertEqual(json.loads(urlopen.call_args.args[0].data)['model'], 'jev-1.14.0')
        self.assertLessEqual(urlopen.call_args.kwargs['timeout'], 1.5)
        with self.assertRaises(ValueError): LiveClient(live=True, max_calls=6)

    def test_fail_closed_for_missing_usage_and_network_failure(self):
        for response in (self.response(usage={}), URLError('fake')):
            client = self.client()
            with patch('urllib.request.urlopen', side_effect=response if isinstance(response, Exception) else None,
                       return_value=None if isinstance(response, Exception) else response) as urlopen:
                with self.assertRaises(DecisionError): client.decide(self.body)
                with self.assertRaises(DecisionError): client.decide(self.body)
                self.assertEqual(urlopen.call_count, 1)
                self.assertTrue(client.unknown_usage)

    def test_limits_and_invalid_choice(self):
        for kwargs in ({'max_calls': 1201}, {'max_input_tokens': 2000001}, {'max_cost_usd': Decimal('.11')}):
            with self.assertRaises(ValueError): self.client(**kwargs)
        for kwargs in ({'max_input_tokens': 1}, {'max_cost_usd': Decimal('.000000001')}):
            with patch('urllib.request.urlopen') as urlopen:
                with self.assertRaises(DecisionError): self.client(**kwargs).decide(self.body)
                urlopen.assert_not_called()
        client = self.client(max_calls=1)
        with patch('urllib.request.urlopen', return_value=self.response()):
            client.decide(self.body)
            with self.assertRaises(DecisionError): client.decide(self.body)
        client = self.client()
        with patch('urllib.request.urlopen', return_value=self.response(answers={'action': {'type': 'choice', 'choice': 'not-legal'}})):
            with self.assertRaises(DecisionError): client.decide(self.body)
        self.assertEqual(client.input_tokens, 100)
        self.assertFalse(client.unknown_usage)

    def test_model_drift_and_slow_response_fail(self):
        client = self.client(model='jev-latest')
        body = dict(self.body, model='jev-latest')
        with patch('urllib.request.urlopen', side_effect=[self.response(), self.response(model='jev-2')]):
            client.decide(body)
            with self.assertRaises(DecisionError): client.decide(body)
        client = self.client()
        with patch('urllib.request.urlopen', return_value=self.response()), patch('jev_agent.duel.time.monotonic', side_effect=[0, 1.6, 1.61]):
            with self.assertRaises(DecisionError): client.decide(self.body)
        self.assertTrue(client.records[0]['over_1_5s'])


class RunTests(unittest.TestCase):
    def test_real_dry_run_game_against_mortal(self):
        first, client = [], MockClient()
        result = duel.play(918700, 0, 'pure', client, first)
        self.assertTrue(first)
        self.assertIn(first[0]['type'], ('DISCARD', 'RIICHI', 'TSUMO', 'KYUSHU_KYUHAI'))
        self.assertGreater(client.calls, 5)
        self.assertEqual(sum(result['scores']), 100000)
        self.assertEqual(sorted(result['ranks']), [1, 2, 3, 4])

    def test_main_writes_complete_pair_and_fails_incomplete(self):
        result = {'steps': 1, 'scores': [25000] * 4, 'ranks': [1, 2, 3, 4], 'wins': [0]*4, 'deal_ins': [0]*4}
        with tempfile.TemporaryDirectory() as tmp, patch.object(duel, 'HERE', Path(tmp)), redirect_stdout(io.StringIO()) as out:
            def play(seed, seat, variant, client, first):
                first.append({'type': 'DISCARD', 'tile': '5mr', 'consume': []})
                return result
            with patch.object(duel, 'play', side_effect=play):
                self.assertEqual(duel.main(['--seats', '0', '--out', 'a.jsonl']), 0)
                rows = [json.loads(x) for x in out.getvalue().splitlines()]
                self.assertEqual([x['type'] for x in rows], ['config', 'game', 'game', 'summary'])
                self.assertEqual(rows[-1]['status'], 'complete')
                self.assertEqual(rows[-1]['paired_seats'], [0])
                self.assertEqual(rows[1]['first_decision']['tile'], '5mr')
                self.assertEqual(rows[-1]['http_attempts'], 0)
                self.assertIsNone(rows[-1]['input_tokens'])
                self.assertIsNone(rows[-1]['latency_ms_p50'])
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit): duel.main(['--out', 'a.jsonl'])
            with patch.object(duel, 'play', side_effect=DecisionError('private error')), redirect_stdout(io.StringIO()) as failed:
                self.assertEqual(duel.main(['--out', 'b.jsonl']), 1)
                rows = [json.loads(x) for x in failed.getvalue().splitlines()]
                self.assertEqual(rows[1]['status'], 'incomplete')
                self.assertEqual(rows[-1]['status'], 'incomplete')
                self.assertNotIn('private error', failed.getvalue())

    def test_live_requires_explicit_caps_without_reading_key(self):
        with redirect_stderr(io.StringIO()), patch('jev_agent.duel._dotenv_key', side_effect=AssertionError('key read')):
            with self.assertRaises(SystemExit): duel.main(['--live', '--out', 'unused.jsonl'])


if __name__ == '__main__': unittest.main()
