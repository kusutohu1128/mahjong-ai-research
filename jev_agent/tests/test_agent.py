import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

from jev_agent import arena
from jev_agent.client import DecisionError, LiveClient, MockClient, choose
from jev_agent.public import choices, public_state, request_body


def setUpModule():
    global network_guard
    network_guard = patch('urllib.request.urlopen', side_effect=AssertionError('network forbidden in tests'))
    network_guard.start()


def tearDownModule():
    network_guard.stop()


class Action:
    def __init__(self, typ, tile=None, consume=()):
        self.action_type, self.tile, self.consume_tiles = typ, tile, list(consume)


class Observation:
    player_id = 0
    oya = 0
    round_wind = 0
    kyoku_index = 0
    honba = 0
    riichi_sticks = 0
    scores = [25000] * 4
    hand = [16, 17, 20]
    drawn_tile = 20
    dora_indicators = [0]
    riichi_declared = [False] * 4
    events = [
        {'type': 'start_kyoku', 'tehais': [['OWN'], ['SECRET_HAND'], [], []], 'seed': 'SECRET_SEED'},
        {'type': 'tsumo', 'actor': 1, 'pai': 'SECRET_DRAW'},
        {'type': 'dahai', 'actor': 1, 'pai': '2m', 'wall': 'SECRET_WALL'},
        {'type': 'ankan', 'actor': 1, 'consumed': ['5mr', '5m', '5m', '5m']},
    ]
    @property
    def hands(self):
        raise AssertionError('opponent hands accessed')
    @property
    def wall(self):
        raise AssertionError('wall accessed')
    def legal_actions(self):
        return [Action('DISCARD', 16), Action('DISCARD', 17), Action('DISCARD', 18),
                Action('DISCARD', 20), Action('RIICHI'),
                Action('CHI', 9, [0, 4]), Action('CHI', 9, [4, 12]),
                Action('PON', 17, [16, 18]), Action('PON', 17, [18, 19])]


class PublicTests(unittest.TestCase):
    def test_whitelist_and_no_strategy(self):
        obs = Observation()
        body = request_body(obs, choices(obs))
        encoded = json.dumps(body)
        for secret in ('SECRET_HAND', 'SECRET_SEED', 'SECRET_DRAW', 'SECRET_WALL', 'shanten', 'ukeire', 'heuristic', 'teacher'):
            self.assertNotIn(secret, encoded)
        self.assertEqual(public_state(obs)['public_events_this_hand'][-1]['consumed'], ['5m'] * 4)
        self.assertEqual(body['model'], 'jev-latest')
        self.assertEqual(body['questions']['action']['type'], 'choice')

    def test_choices_preserve_red_chi_pon_and_draw(self):
        opts = choices(Observation())
        desc = [o[0] for o in opts]
        self.assertEqual(sum(x['type'] == 'DISCARD' for x in desc), 3)
        self.assertTrue(any(x['tile'] == '5mr' for x in desc))
        self.assertEqual(sum(x['type'] == 'CHI' for x in desc), 2)
        self.assertEqual(sum(x['type'] == 'PON' for x in desc), 2)
        self.assertTrue(any(x.get('tsumogiri') for x in desc))
        self.assertIn('RIICHI', [x['type'] for x in desc])
        # Returned object is precisely one of the current legal physical actions.
        first = opts[0][1]
        class Select:
            def decide(self, body): return 'a0'
        with patch('jev_agent.public.choices', return_value=opts):
            self.assertIs(choose(Observation(), Select()), first)

    def test_reject_invalid_choice_and_force_single(self):
        class Bad:
            def decide(self, body): return 'not-legal'
        with self.assertRaises(DecisionError): choose(Observation(), Bad())
        obs = Observation()
        obs.legal_actions = lambda: [Action('RIICHI')]
        self.assertEqual(choose(obs, Bad()).action_type, 'RIICHI')
        obs.legal_actions = lambda: [Action('DISCARD', 16), Action('DISCARD', 17)]
        with self.assertRaises(DecisionError): choose(obs, Bad())

    def test_riichi_followup_is_another_model_decision(self):
        obs = Observation()
        class Select:
            def __init__(self): self.seen = []
            def decide(self, body):
                criteria = body['questions']['action']['criteria']
                self.seen.append(criteria)
                desired = 'RIICHI' if len(self.seen) == 1 else 'DISCARD'
                return next(k for k, v in criteria.items() if json.loads(v)['type'] == desired)
        client = Select()
        self.assertEqual(choose(obs, client).action_type, 'RIICHI')
        obs.legal_actions = lambda: [Action('DISCARD', 16), Action('DISCARD', 17)]
        self.assertEqual(choose(obs, client).action_type, 'DISCARD')
        self.assertEqual(len(client.seen), 2)


class Response:
    def __init__(self, payload): self.payload = payload
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def read(self, limit): return json.dumps(self.payload).encode()


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.body = request_body(Observation(), choices(Observation()))
        self.env = patch.dict(os.environ, {'TYPESAFE_API_KEY': 'secret-for-test'}, clear=True)
        self.env.start()
    def tearDown(self): self.env.stop()
    def test_requires_live(self):
        with self.assertRaises(DecisionError): LiveClient()
    def test_response_and_nonlegal_rejected(self):
        client = LiveClient(live=True)
        payload = {'model': 'jev-latest', 'answers': {'action': {'type': 'choice', 'choice': 'a0'}}, 'usage': {'input_tokens': 10, 'output_tokens': 2}}
        with patch('urllib.request.urlopen', return_value=Response(payload)):
            self.assertEqual(client.decide(self.body), 'a0')
        self.assertEqual(client.records[0]['usage']['input_tokens'], 10)
        payload['answers']['action']['choice'] = 'a999'
        with patch('urllib.request.urlopen', return_value=Response(payload)):
            with self.assertRaises(DecisionError): client.decide(self.body)
        self.assertEqual(client.errors, 1)
        self.assertNotIn('secret-for-test', json.dumps(client.records))
    def test_attempt_cap_includes_retries(self):
        client = LiveClient(live=True, max_calls=2, retries=2)
        with patch('urllib.request.urlopen', side_effect=URLError('failure')), patch('time.sleep'):
            with self.assertRaises(DecisionError): client.decide(self.body)
            with self.assertRaises(DecisionError): client.decide(self.body)
        self.assertEqual(client.calls, 2)
        self.assertEqual(client.errors, 2)


class CredentialTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name)
        self.default = self.home / 'repos/decision-model-lab/.env.local'
        self.default.parent.mkdir(parents=True)
        self.env = patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.home_patch = patch('jev_agent.client.Path.home', return_value=self.home)
        self.home_patch.start()
        self.addCleanup(self.home_patch.stop)

    def write_file(self, path, contents):
        path.write_text(contents, encoding='utf-8')
        path.chmod(0o600)

    def test_environment_wins_without_opening_a_file(self):
        os.environ.update(TYPESAFE_API_KEY='fake-primary', JEV_API_KEY='fake-legacy', JEV_ENV_FILE='/missing')
        with patch('jev_agent.client._dotenv_key', side_effect=AssertionError('file accessed')):
            self.assertEqual(LiveClient(live=True).key, 'fake-primary')
            os.environ['TYPESAFE_API_KEY'] = '  '
            self.assertEqual(LiveClient(live=True).key, 'fake-legacy')
            with self.assertRaises(DecisionError):
                LiveClient()

    def test_selected_path_wins_then_default(self):
        selected = self.home / 'selected.env'
        self.write_file(self.default, 'TYPESAFE_API_KEY=fake-default\n')
        self.write_file(selected, '# ignored\nOTHER=ignored\nexport TYPESAFE_API_KEY="fake-selected" # comment\n')
        os.environ['JEV_ENV_FILE'] = str(selected)
        self.assertEqual(LiveClient(live=True).key, 'fake-selected')
        del os.environ['JEV_ENV_FILE']
        self.assertEqual(LiveClient(live=True).key, 'fake-default')

    def test_literal_values_and_empty_fields(self):
        self.write_file(self.default, "TYPESAFE_API_KEY='$(not-executed)'\n")
        self.assertEqual(LiveClient(live=True).key, '$(not-executed)')
        for value in ('', '   # comment', '""', "'   '"):
            with self.subTest(value=value):
                self.write_file(self.default, 'TYPESAFE_API_KEY=' + value + '\n')
                with self.assertRaisesRegex(DecisionError, '^API credential is required$'):
                    LiveClient(live=True)

    def test_rejects_duplicates_malformed_and_missing_with_generic_errors(self):
        for contents in ('TYPESAFE_API_KEY=\nTYPESAFE_API_KEY=fake-secret\n',
                         'TYPESAFE_API_KEY="fake-secret\n',
                         'TYPESAFE_API_KEY="fake-secret" trailing\n'):
            with self.subTest(contents=contents):
                self.write_file(self.default, contents)
                with self.assertRaisesRegex(DecisionError, '^invalid credential file$'):
                    LiveClient(live=True)
        os.environ['JEV_ENV_FILE'] = str(self.home / 'missing')
        with self.assertRaisesRegex(DecisionError, '^invalid credential file$'):
            LiveClient(live=True)

    def test_rejects_unsafe_mode_owner_symlink_and_nonregular(self):
        self.write_file(self.default, 'TYPESAFE_API_KEY=fake-secret\n')
        for mode in (0o640, 0o604, 0o620):
            self.default.chmod(mode)
            with self.subTest(mode=mode), self.assertRaisesRegex(DecisionError, '^invalid credential file$'):
                LiveClient(live=True)
        self.default.chmod(0o600)
        with patch('jev_agent.client.os.geteuid', return_value=os.geteuid() + 1):
            with self.assertRaisesRegex(DecisionError, '^invalid credential file$'):
                LiveClient(live=True)
        link = self.home / 'link'
        link.symlink_to(self.default)
        os.environ['JEV_ENV_FILE'] = str(link)
        with self.assertRaisesRegex(DecisionError, '^invalid credential file$'):
            LiveClient(live=True)
        fifo = self.home / 'fifo'
        os.mkfifo(fifo, 0o600)
        os.environ['JEV_ENV_FILE'] = str(fifo)
        with self.assertRaisesRegex(DecisionError, '^invalid credential file$'):
            LiveClient(live=True)

    def test_model_override_is_validated_and_only_sent_in_mocked_request(self):
        os.environ.update(TYPESAFE_API_KEY='fake-secret', JEV_MODEL='jev-test-123')
        client = LiveClient(live=True)
        body = request_body(Observation(), choices(Observation()))
        payload = {'answers': {'action': {'type': 'choice', 'choice': 'a0'}}}
        with patch('urllib.request.urlopen', return_value=Response(payload)) as urlopen:
            self.assertEqual(client.decide(body), 'a0')
            self.assertEqual(json.loads(urlopen.call_args.args[0].data)['model'], 'jev-test-123')
        self.assertEqual(body['model'], 'jev-latest')
        for model in ('fake-secret', 'prefix-fake-secret', 'invalid model'):
            os.environ['JEV_MODEL'] = model
            with self.assertRaisesRegex(DecisionError, '^invalid model configuration$'):
                LiveClient(live=True)


class ArenaTests(unittest.TestCase):
    def test_real_complete_east_game(self):
        client = MockClient()
        result = arena.play(918700, 0, 'candidate', client)
        self.assertGreater(client.calls, 0)
        self.assertGreater(result['steps'], 0)
        self.assertEqual(sum(result['scores']), 100000)
        self.assertEqual(sorted(result['ranks']), [1, 2, 3, 4])
    def test_incomplete_blocks_excluded(self):
        rows = [{'seed': 1, 'seat': 0, 'policy': 'candidate', 'status': 'complete'}]
        result = arena.summary(rows, MockClient())
        self.assertEqual(result['complete_blocks'], 0)
        self.assertEqual(result['statistics'], {})
    def test_failure_stops_without_fallback(self):
        class Fail(MockClient):
            def decide(self, body):
                self.calls += 1
                self.errors += 1
                raise DecisionError('test')
        with patch('jev_agent.arena.MockClient', Fail), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(arena.main(['--smoke']), 1)
        rows = [json.loads(x) for x in out.getvalue().splitlines()]
        self.assertEqual(rows[1]['status'], 'incomplete')
        self.assertEqual(rows[-1]['complete_blocks'], 0)
        self.assertEqual(rows[-1]['errors'], 1)


if __name__ == '__main__': unittest.main()
