import json
import os
import unittest
from collections import Counter
from decimal import Decimal
from unittest.mock import patch

from jev_agent import council_duel, duel, micro_duel
from jev_agent.client import DecisionError
from jev_agent.council import CATEGORIES, FACETS, CouncilClient, CouncilMockClient
from jev_agent.microspecialist import HighBudgetDecisionsClient
from test_agent import Action, Observation
from test_evidence import actions, body, state


class Capture(CouncilMockClient):
    def __init__(self):
        super().__init__()
        self.bodies = []

    def decide(self, request):
        self.bodies.append(request)
        return super().decide(request)


class CouncilTests(unittest.TestCase):
    def setUp(self):
        self.network = patch('urllib.request.urlopen', side_effect=AssertionError('network'))
        self.key = patch('jev_agent.microspecialist.dotenv_key', side_effect=AssertionError('credential'))
        self.network.start()
        self.key.start()
        self.addCleanup(self.network.stop)
        self.addCleanup(self.key.stop)

    def test_facets(self):
        self.assertEqual(len(FACETS), 10)
        self.assertTrue(all(len(v) == 10 for v in FACETS.values()))
        flat = [x for values in FACETS.values() for x in values]
        self.assertEqual(len(set(flat)), 100)
        self.assertTrue(all(x.endswith('.') and x.count('.') == 1 for x in flat))

    def test_independent_votes_reconciliation_and_red_tsumogiri(self):
        st = state()
        st.update(hidden_hand='SECRET_HAND', wall='SECRET_WALL', seed='SECRET_SEED')
        opts = [('a0', {'type': 'DISCARD', 'tile': '5mr', 'consume': [], 'tsumogiri': True}),
                ('a1', {'type': 'DISCARD', 'tile': '5m', 'consume': [], 'tsumogiri': False}),
                ('a2', {'type': 'DISCARD', 'tile': '8m', 'consume': [], 'tsumogiri': False})]
        client = Capture()
        council = CouncilClient(client)
        chosen = council.decide(body(st, opts))
        self.assertIn(chosen, dict(opts))
        self.assertEqual(council.stage_counts['specialist'], 100)
        self.assertEqual(council.stage_counts['representative'], 10)
        self.assertEqual(council.stage_counts['challenge'], 3)
        self.assertEqual(council.stage_counts['conflict_diagnosis'], 1)
        self.assertEqual(council.stage_counts['final'], 1)
        specialist = [r for r in client.bodies if 'Independent specialist focus:' in r['questions']['action']['instructions']]
        self.assertEqual(len({r['state'] for r in specialist}), 1)
        self.assertEqual(len({json.dumps(r['questions']['action']['criteria']) for r in specialist}), 1)
        self.assertNotIn('SECRET', json.dumps(client.bodies))
        self.assertNotIn('votes', specialist[0]['state'])
        self.assertEqual(json.loads(specialist[0]['questions']['action']['criteria']['a0'])['tile'], '5mr')
        self.assertTrue(json.loads(specialist[0]['questions']['action']['criteria']['a0'])['tsumogiri'])
        trace = council.traces[0]
        self.assertEqual(len(trace['ballots']), 100)
        self.assertEqual(sum(trace['vote_counts'].values()), 100)
        self.assertGreater(trace['disagreement']['entropy_bits'], 0)
        self.assertEqual(trace['disagreement']['unique_choices'], 3)
        self.assertIn(trace['conflict_diagnosis'], CATEGORIES)
        self.assertEqual(trace['differs_from_naive'], chosen != trace['naive_plurality'])
        for request in client.bodies:
            if 'Committee representative:' in request['questions']['action']['instructions']:
                local = json.loads(request['state'])
                self.assertEqual(len(local['specialist_votes']), 10)
                self.assertEqual({v['committee'] for v in local['specialist_votes']}, {local['committee']})

    def test_ablation_and_consensus(self):
        council = CouncilClient(CouncilMockClient(), reconciliation=False)
        selected = council.decide(body(state(), actions('5mr', '8m', 'N')))
        self.assertEqual(selected, council.traces[0]['naive_plurality'])
        self.assertEqual(council.client.calls, 100)
        self.assertIsNone(council.traces[0]['committee_plurality'])
        class Same(CouncilMockClient):
            def decide(self, request):
                super().decide(request)
                return 'a0'
        unanimous = CouncilClient(Same())
        unanimous.decide(body(state(), actions('5mr', '8m')))
        self.assertEqual(unanimous.stage_counts['challenge'], 0)
        self.assertEqual(unanimous.stage_counts['committee_diagnosis'], 0)
        self.assertEqual(unanimous.traces[0]['disagreement']['entropy_bits'], 0)

    def test_reactions_riichi_and_failure(self):
        for st, opts in [(state(hand=state()['hand'][:-1]), [('a0', {'type': 'PASS', 'tile': None, 'consume': []}),
                                                                ('a1', {'type': 'PON', 'tile': '1p', 'consume': ['1p', '1p']})]),
                         (state(), [('a0', {'type': 'RIICHI', 'tile': None, 'consume': []}),
                                    ('a1', {'type': 'DISCARD', 'tile': '5mr', 'consume': [], 'tsumogiri': False})])]:
            c = CouncilClient(CouncilMockClient())
            self.assertIn(c.decide(body(st, opts)), dict(opts))
        client = CouncilMockClient()
        c = CouncilClient(client)
        with self.assertRaises(DecisionError):
            c.decide(body(state(hand=state()['hand'][:-2]), actions('5mr', '8m')))
        self.assertEqual(client.calls, 0)
        class Bad(CouncilMockClient):
            def decide(self, request):
                return 'bogus'
        with self.assertRaises(DecisionError):
            CouncilClient(Bad()).decide(body(state(), actions('5mr', '8m')))

    def test_forced_ledger(self):
        obs = Observation()
        obs.events = [{'type': 'start_kyoku'}, {'type': 'dahai', 'actor': 1, 'pai': '2s'}]
        obs.legal_actions = lambda: [Action('PASS')]
        c = CouncilClient(CouncilMockClient())
        duel.select(obs, c, 'pure', [])
        self.assertEqual(c.client.calls, 0)
        self.assertEqual(c._public_event_history, [{'type': 'dahai', 'actor': 1, 'pai': '2s'}])
        c.decide(body(state(), actions('5mr', '8m')))
        self.assertEqual(c.client.calls > 0, True)

    def test_caps_before_key_access(self):
        for kwargs in [dict(max_calls=12001, max_input_tokens=1, max_cost_usd=Decimal('1')),
                       dict(max_calls=1, max_input_tokens=25000001, max_cost_usd=Decimal('1')),
                       dict(max_calls=1, max_input_tokens=1, max_cost_usd=Decimal('3.01')),
                       dict(max_calls=1, max_input_tokens=1, max_cost_usd=Decimal('1'), timeout=5.1),
                       dict(max_calls=1, max_input_tokens=1, max_cost_usd=Decimal('1'), retries=1)]:
            with self.assertRaises(ValueError):
                HighBudgetDecisionsClient(live=True, **kwargs)

    def test_mortal_first_hand_offline(self):
        c = CouncilClient(CouncilMockClient())
        result = micro_duel.play_first_hand(42, 0, c, [])
        self.assertTrue(result['hand_complete'])
        self.assertIsNone(result['ranks'])
        self.assertGreater(c.aggregate['completed'], 0)

    def test_cli_jsonl_and_exclusive_output(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory, patch.object(council_duel, 'HERE', Path(directory)):
            code = council_duel.main(['--one-decision', '--out', 'offline.jsonl'])
            self.assertEqual(code, 0)
            rows = [json.loads(line) for line in (Path(directory) / 'runs/offline.jsonl').read_text().splitlines()]
            self.assertEqual([r['type'] for r in rows], ['config', 'game', 'summary'])
            self.assertEqual(rows[-1]['status'], 'complete')
            self.assertEqual(rows[-1]['stage_requests']['specialist'], 100)
            with self.assertRaises(SystemExit):
                council_duel.main(['--one-decision', '--out', 'offline.jsonl'])
            with self.assertRaises(SystemExit):
                council_duel.main(['--out', '../bad.jsonl'])


if __name__ == '__main__':
    unittest.main()
