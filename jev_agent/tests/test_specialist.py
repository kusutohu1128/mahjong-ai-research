import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from jev_agent import duel, specialist_duel
from jev_agent.client import DecisionError
from jev_agent.openai_decisions import payload_for
from jev_agent.public import choices
from jev_agent.specialist import PROMPTS, SafeMockClient, SpecialistClient
from test_agent import Action, Observation


def setUpModule():
    global network_guard
    network_guard = patch('urllib.request.urlopen', side_effect=AssertionError('network forbidden'))
    network_guard.start()


def tearDownModule():
    network_guard.stop()


class Selector(SafeMockClient):
    def __init__(self, selected=None, fail=None):
        super().__init__()
        self.selected = selected or {}
        self.fail = fail
        self.seen = []

    def decide(self, body):
        payload_for(body)
        stage = next(k for k, v in PROMPTS.items() if v in body['questions']['action']['instructions'])
        self.seen.append((stage, body))
        if stage == self.fail:
            raise DecisionError('secret error')
        options = [json.loads(v) for v in body['questions']['action']['criteria'].values()]
        desired = self.selected.get(stage)
        if desired is not None:
            for i, desc in enumerate(options):
                if all(desc.get(k) == v for k, v in desired.items()):
                    self.calls += 1
                    return f'a{i}'
            raise AssertionError((stage, desired, options))
        return super().decide(body)


def observe(actions):
    obs = Observation()
    obs.legal_actions = lambda: actions
    return obs


class SpecialistTests(unittest.TestCase):
    def test_independence_and_discard_mapping(self):
        obs = observe([Action('DISCARD', 16), Action('DISCARD', 20), Action('DISCARD', 17)])
        original = duel.body_for(obs, choices(obs), 'pure', 'gpt-6-luna')
        before = json.dumps(original, sort_keys=True)
        client = Selector({'strategy': {'label': 'FOLD'}, 'objective': {'label': 'VALUE'},
                           'discard': {'tile': '5mr'}})
        wrapper = SpecialistClient(client)
        selected = wrapper.decide(original)
        self.assertEqual(json.loads(original['questions']['action']['criteria'][selected])['tile'], '5mr')
        self.assertEqual(json.dumps(original, sort_keys=True), before)
        self.assertEqual([x[0] for x in client.seen], ['strategy', 'objective', 'discard'])
        a, b, c = [json.loads(x[1]['state']) for x in client.seen]
        self.assertEqual(a, b)
        self.assertNotIn('legal_actions', a)
        self.assertNotIn('specialist_advice', b)
        self.assertEqual(c['specialist_advice']['strategy'], 'FOLD')
        self.assertEqual(c['specialist_advice']['objective'], 'VALUE')
        for forbidden in ('SECRET_HAND', 'SECRET_WALL', 'SECRET_DRAW', 'SECRET_SEED', 'shanten', 'ukeire', 'teacher'):
            self.assertNotIn(forbidden, json.dumps(client.seen))
        self.assertEqual(wrapper.stage_counts['discard'], 1)
        self.assertEqual(wrapper.advisers['strategy']['FOLD'], 1)
        self.assertEqual(len(wrapper.decisions), 1)

    def test_reaction_pass_ron_and_multiple_calls(self):
        actions = [Action('PASS'), Action('RON', 0), Action('CHI', 9, [0, 4]), Action('PON', 9, [16, 17])]
        for target in ('PASS', 'RON', 'CHI', 'PON'):
            with self.subTest(target=target):
                client = Selector({'reaction': {'type': target}})
                selected = duel.select(observe(actions), SpecialistClient(client), 'pure', [])
                self.assertIs(selected, next(a for a in actions if a.action_type == target))
                self.assertEqual([x[0] for x in client.seen], ['strategy', 'objective', 'reaction'])

    def test_declarations_continue_and_no_discard_fallback(self):
        actions = [Action('DISCARD', 16), Action('DISCARD', 20), Action('RIICHI'),
                   Action('ANKAN', 4, [4, 5, 6, 7]), Action('KAKAN', 8), Action('TSUMO', 20), Action('PASS')]
        for target in ('RIICHI', 'ANKAN', 'KAKAN', 'TSUMO', 'PASS'):
            with self.subTest(target=target):
                c = Selector({'declaration': {'type': target}})
                self.assertIs(duel.select(observe(actions), SpecialistClient(c), 'pure', []),
                              next(a for a in actions if a.action_type == target))
                self.assertNotIn('discard', [x[0] for x in c.seen])
        c = Selector({'declaration': {'type': 'CONTINUE'}, 'discard': {'tsumogiri': True}})
        self.assertIs(duel.select(observe(actions), SpecialistClient(c), 'pure', []), actions[1])
        self.assertEqual([x[0] for x in c.seen], ['strategy', 'objective', 'declaration', 'discard'])
        c = Selector({'fallback': {'type': 'ANKAN'}})
        only = [Action('RIICHI'), Action('ANKAN', 4)]
        self.assertIs(duel.select(observe(only), SpecialistClient(c), 'pure', []), only[1])

    def test_forced_and_fail_closed(self):
        c = Selector(fail='strategy')
        self.assertEqual(duel.select(observe([Action('PASS')]), SpecialistClient(c), 'pure', []).action_type, 'PASS')
        self.assertEqual(c.seen, [])
        for stage in ('strategy', 'objective', 'discard'):
            c = Selector(fail=stage)
            wrapper = SpecialistClient(c)
            with self.assertRaises(DecisionError):
                duel.select(observe([Action('DISCARD', 16), Action('DISCARD', 20)]), wrapper, 'pure', [])
            self.assertFalse(wrapper.decisions[-1]['success'])
        class Invalid(SafeMockClient):
            def decide(self, body): return 'a999'
        with self.assertRaises(DecisionError):
            duel.select(observe([Action('PASS'), Action('RON', 1)]), SpecialistClient(Invalid()), 'pure', [])

    def test_real_mock_east_game(self):
        wrapper = SpecialistClient(SafeMockClient())
        first = []
        result = duel.play(918700, 0, 'pure', wrapper, first)
        self.assertTrue(first)
        self.assertGreater(wrapper.stage_counts['strategy'], 5)
        self.assertEqual(sum(result['scores']), 100000)
        self.assertEqual(sorted(result['ranks']), [1, 2, 3, 4])
        self.assertEqual(wrapper.stage_counts['strategy'], wrapper.stage_counts['objective'])

    def test_cli_summary_and_failure(self):
        result = {'steps': 1, 'scores': [25000]*4, 'ranks': [1, 2, 3, 4], 'wins': [1, 0, 0, 0], 'deal_ins': [0]*4}
        with tempfile.TemporaryDirectory() as tmp, patch.object(specialist_duel, 'HERE', Path(tmp)):
            def play(seed, seat, variant, client, first):
                first.append({'type': 'PASS'})
                duel.select(observe([Action('PASS'), Action('RON', 0)]), client, variant, [])
                return result
            with patch.object(specialist_duel, 'play', side_effect=play), redirect_stdout(io.StringIO()) as output:
                self.assertEqual(specialist_duel.main(['--out', 'ok.jsonl']), 0)
                rows = [json.loads(x) for x in output.getvalue().splitlines()]
                summary = rows[-1]
                self.assertEqual(summary['games_complete'], 1)
                self.assertEqual(summary['wins'], 1)
                self.assertEqual(summary['requests'], 3)
                self.assertEqual(summary['stage_requests']['reaction'], 1)
                self.assertEqual(summary['decisions'], 1)
                self.assertIsNone(summary['input_tokens'])
                self.assertEqual(summary['first_specialist_traces'][0]['stages'][-1]['choice']['type'], 'RON')
            with patch.object(specialist_duel, 'play', side_effect=DecisionError('secret error')), redirect_stdout(io.StringIO()) as output:
                self.assertEqual(specialist_duel.main(['--out', 'fail.jsonl']), 1)
                self.assertNotIn('secret error', output.getvalue())
                self.assertEqual(json.loads(output.getvalue().splitlines()[-1])['games_complete'], 0)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                specialist_duel.main(['--live', '--out', 'unused.jsonl'])


if __name__ == '__main__':
    unittest.main()
