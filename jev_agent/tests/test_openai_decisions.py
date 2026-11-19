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

from jev_agent import duel, openai_duel
from jev_agent.client import DecisionError
from jev_agent.openai_decisions import MODEL, MockDecisionsClient, OpenAIDecisionsClient, dotenv_key, payload_for
from jev_agent.public import choices
from jev_agent.tests.test_agent import Observation, Response


def setUpModule():
    global guard
    guard = patch('urllib.request.urlopen', side_effect=AssertionError('network forbidden'))
    guard.start()


def tearDownModule():
    guard.stop()


class DecisionsTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {'OPENAI_API_KEY': 'fake-secret'}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.obs = Observation()
        self.body = duel.body_for(self.obs, choices(self.obs), 'pure', model=MODEL)

    def client(self, **kw):
        options = dict(live=True, max_calls=10, max_input_tokens=20000,
                       max_cost_usd=Decimal('.25'), timeout=1.5, retries=0)
        options.update(kw)
        return OpenAIDecisionsClient(**options)

    def response(self, **kw):
        result = {'model': MODEL, 'answers': [{'type': 'choice', 'name': 'action', 'choice': 'a0'}],
                  'usage': {'input_tokens': 1300, 'input_tokens_details': {'cached_tokens': 200}}}
        result.update(kw)
        return Response(result)

    def test_exact_conversion_and_public_state(self):
        payload = payload_for(self.body)
        self.assertEqual(payload['input'], self.body['state'])
        self.assertEqual(payload['model'], MODEL)
        q = payload['questions'][0]
        old = self.body['questions']['action']
        self.assertEqual((q['name'], q['type'], q['instructions']), ('action', 'choice', duel.NEUTRAL))
        self.assertEqual(q['choices'], [{'value': k, 'description': v} for k, v in old['criteria'].items()])
        for forbidden in ('SECRET_HAND', 'SECRET_SEED', 'SECRET_DRAW', 'SECRET_WALL', 'shanten', 'ukeire', 'teacher'):
            self.assertNotIn(forbidden, json.dumps(payload))
        with patch('urllib.request.urlopen', return_value=self.response()) as request:
            client = self.client()
            self.assertEqual(client.decide(self.body), 'a0')
        self.assertEqual(json.loads(request.call_args.args[0].data), payload)
        self.assertEqual((client.calls, client.input_tokens, client.cached_tokens), (1, 1300, 200))
        self.assertLessEqual(request.call_args.kwargs['timeout'], 1.5)

    def test_strict_physical_action_mapping(self):
        expected = choices(self.obs)
        class Select:
            model = MODEL
            def decide(self, body):
                payload = payload_for(body)
                self.assertion = payload['questions'][0]['choices'][1]['value']
                return self.assertion
        with patch('jev_agent.duel.choices', return_value=expected):
            self.assertIs(duel.select(self.obs, Select(), 'pure', []), expected[1][1])

    def test_bad_answers_and_usage_fail_closed(self):
        invalid = [dict(answers=[]), dict(answers=[{'name': 'action', 'type': 'choice', 'choice': 'a999'}]),
                   dict(answers=[{'name': 'action', 'type': 'refusal', 'refusal': 'fake-secret'}]),
                   dict(answers=[{'name': 'action', 'type': 'choice', 'choice': 'a0', 'refusal': 'no'}]),
                   dict(model='other'), dict(usage={}), dict(usage={'input_tokens': True}),
                   dict(usage={'input_tokens': 4, 'input_tokens_details': {'cached_tokens': 5}})]
        for change in invalid:
            with self.subTest(change=list(change)):
                client = self.client()
                with patch('urllib.request.urlopen', return_value=self.response(**change)) as urlopen:
                    with self.assertRaises(DecisionError): client.decide(self.body)
                    with self.assertRaises(DecisionError): client.decide(self.body)
                    self.assertEqual(urlopen.call_count, 1)
                self.assertNotIn('fake-secret', json.dumps(client.records))
        client = self.client()
        with patch('urllib.request.urlopen', side_effect=URLError('fake-secret')):
            with self.assertRaisesRegex(DecisionError, '^hosted decision failed; run stopped$'):
                client.decide(self.body)
        self.assertTrue(client.unknown_usage)
        self.assertNotIn('fake-secret', json.dumps(client.records))

    def test_caps_and_over_reservation(self):
        for limits in ({'max_calls': 1201}, {'max_input_tokens': 2_000_001},
                       {'max_cost_usd': Decimal('.251')}, {'timeout': 5.1}, {'retries': 1}):
            with self.assertRaises(ValueError): self.client(**limits)
        for limits in ({'max_input_tokens': 1}, {'max_cost_usd': Decimal('.00000001')}):
            with patch('urllib.request.urlopen') as urlopen:
                with self.assertRaises(DecisionError): self.client(**limits).decide(self.body)
                urlopen.assert_not_called()
        client = self.client(max_calls=1)
        with patch('urllib.request.urlopen', return_value=self.response()):
            client.decide(self.body)
            with self.assertRaises(DecisionError): client.decide(self.body)
        client = self.client()
        with patch('urllib.request.urlopen', return_value=self.response(usage={'input_tokens': 20001})):
            with self.assertRaises(DecisionError): client.decide(self.body)
        self.assertEqual(client.input_tokens, 20001)
        self.assertFalse(client.unknown_usage)
        self.assertTrue(client.stopped)

    def test_credential_reader_private_file_and_overrides(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'fake.env'
            path.write_text('IGNORED=foo\nexport OPENAI_API_KEY="fake-file" # comment\n')
            path.chmod(0o600)
            self.assertEqual(dotenv_key(path), 'fake-file')
            with patch.dict(os.environ, {'OPENAI_ENV_FILE': str(path)}, clear=True):
                self.assertEqual(self.client()._key, 'fake-file')
            with patch.dict(os.environ, {'OPENAI_ENV_FILE': '/missing', 'OPENAI_API_KEY': 'env-secret'}, clear=True):
                self.assertEqual(self.client()._key, 'env-secret')
            path.chmod(0o640)
            with self.assertRaises(DecisionError): dotenv_key(path)
            path.chmod(0o600)
            link = Path(temp) / 'link'
            link.symlink_to(path)
            with self.assertRaises(DecisionError): dotenv_key(link)
            with patch('jev_agent.openai_decisions.os.geteuid', return_value=os.geteuid() + 1):
                with self.assertRaises(DecisionError): dotenv_key(path)
            path.write_text('OPENAI_API_KEY=a\nOPENAI_API_KEY=b\n')
            with self.assertRaises(DecisionError): dotenv_key(path)
            path.write_text('OPENAI_API_KEY="unterminated\n')
            with self.assertRaises(DecisionError): dotenv_key(path)

    def test_mock_full_game_against_real_mortal(self):
        client, first = MockDecisionsClient(), []
        result = duel.play(918700, 0, 'pure', client, first)
        self.assertGreater(client.calls, 5)
        self.assertTrue(first)
        self.assertEqual(sum(result['scores']), 100000)
        self.assertEqual(sorted(result['ranks']), [1, 2, 3, 4])

    def test_runner_incomplete_and_sanitized(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(openai_duel, 'HERE', Path(temp)):
            with patch.object(openai_duel, 'play', side_effect=Exception('fake-secret')), redirect_stdout(io.StringIO()) as out:
                self.assertEqual(openai_duel.main(['--out', 'failed.jsonl']), 1)
                rows = [json.loads(x) for x in out.getvalue().splitlines()]
                self.assertEqual(rows[1]['status'], 'incomplete')
                self.assertEqual(rows[-1]['status'], 'incomplete')
                self.assertNotIn('fake-secret', out.getvalue())
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                openai_duel.main(['--live', '--out', 'unused.jsonl'])
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                openai_duel.main(['--out', '../escape.jsonl'])


if __name__ == '__main__':
    unittest.main()
