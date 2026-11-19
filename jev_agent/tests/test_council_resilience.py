"""Offline tests for bounded, explicit, benign-choice recovery."""
import io
import json
import os
import unittest
from decimal import Decimal
from unittest.mock import patch
from urllib.error import URLError

from jev_agent.client import DecisionError
from jev_agent.council_transport import CouncilExtendedTimeoutClient


class FakeResponse:
    def __init__(self, result):
        self.buf = io.BytesIO(json.dumps(result).encode('utf-8'))
    def __enter__(self):
        return self
    def __exit__(self, *args):
        self.buf.close()
    def read(self, count=-1):
        return self.buf.read(count)


class CouncilRetryTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {'OPENAI_API_KEY': 'fake-secret'}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.body = {'model': 'gpt-6-luna', 'state': '{}', 'questions': {'action': {'type': 'choice',
            'instructions': 'Select a safe Mahjong action.', 'criteria': {'a0': 'discard E', 'a1': 'discard N'}}}}

    def client(self, **kw):
        args = dict(live=True, max_calls=10, max_input_tokens=200000,
                    max_cost_usd=Decimal('.20'), timeout=15.0, invalid_answer_retries=2)
        args.update(kw)
        return CouncilExtendedTimeoutClient(**args)

    def test_known_usage_invalid_answer_retry_with_same_legal_options(self):
        error = FakeResponse({'model': 'gpt-6-luna', 'answers': [{'name': 'action', 'type': 'refusal'}],
                              'usage': {'input_tokens': 100}})
        success = FakeResponse({'model': 'gpt-6-luna', 'answers': [{'name': 'action', 'type': 'choice', 'choice': 'a1'}],
                                'usage': {'input_tokens': 140}})
        with patch('urllib.request.urlopen', side_effect=[error, success]) as url:
            c = self.client()
            self.assertEqual(c.decide(self.body), 'a1')
        self.assertEqual((c.calls, c.errors, c.input_tokens, c.recovered_invalid_answers), (2, 1, 240, 1))
        self.assertFalse(c.unknown_usage)
        self.assertEqual(c.records[0]['error_category'], 'invalid_answer')
        sent = [json.loads(call.args[0].data) for call in url.call_args_list]
        self.assertEqual(sent[0]['questions'][0]['choices'], sent[1]['questions'][0]['choices'])
        self.assertIn('Return exactly one supplied legal choice', sent[1]['questions'][0]['instructions'])
        self.assertEqual([call.kwargs['timeout'] for call in url.call_args_list], [15, 15])
        self.assertNotIn('fake-secret', str(c.records))

    def test_unknown_usage_transport_stops_without_retry(self):
        with patch('urllib.request.urlopen', side_effect=URLError('fake-secret')) as url:
            c = self.client()
            with self.assertRaises(DecisionError):
                c.decide(self.body)
            url.assert_called_once()
        self.assertEqual(c.calls, 1)
        self.assertTrue(c.unknown_usage)
        self.assertTrue(c.stopped)
        self.assertEqual(c.records[0]['error_category'], 'transport_timeout')
        self.assertNotIn('fake-secret', str(c.records))

    def test_retry_respects_total_attempt_caps(self):
        error = FakeResponse({'model': 'gpt-6-luna', 'answers': [{'name': 'action', 'type': 'refusal'}],
                              'usage': {'input_tokens': 100}})
        with patch('urllib.request.urlopen', return_value=error) as url:
            c = self.client(max_calls=1)
            with self.assertRaises(DecisionError):
                c.decide(self.body)
            url.assert_called_once()
        self.assertEqual(c.calls, 1)
        self.assertEqual(c.errors, 1)
        self.assertTrue(c.stopped)

    def test_timeout_and_retry_validation(self):
        for args in ({'timeout': 16}, {'timeout': 0}, {'invalid_answer_retries': 3},
                     {'invalid_answer_retries': -1}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.client(**args)


if __name__ == '__main__':
    unittest.main()
