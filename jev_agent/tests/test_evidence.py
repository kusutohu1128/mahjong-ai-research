import json
import os
import unittest
from unittest.mock import patch

from jev_agent import duel, micro_duel
from jev_agent.client import DecisionError
from jev_agent.evidence import EvidenceError, KINDS, counts, dora_next, extract
from jev_agent.evidence_specialist import EvidenceMicroClient, shape_reference
from jev_agent.microspecialist import MicroMockClient
from jev_agent.openai_decisions import MODEL
from jev_agent.public import choices, public_state
from test_agent import Action, Observation

HAND = ['5mr', '5m', '8m', '1p', '1p', '4p', '6p', '3s', '3s', 'E', 'N', 'P', 'C', '6s']


def state(hand=None, events=None, indicators=None):
    return {'seat': 0, 'seat_wind': 0, 'round_wind': 0, 'hand': list(HAND if hand is None else hand),
            'public_events_this_hand': list(events or []), 'dora_indicators': list(indicators or [])}


def actions(*tiles):
    return [(f'a{i}', {'type': 'DISCARD', 'tile': tile, 'tsumogiri': False}) for i, tile in enumerate(tiles)]


def body(st, opts):
    return {'model': MODEL, 'state': json.dumps(st), 'questions': {'action': {'type': 'choice',
            'instructions': 'test', 'criteria': {k: json.dumps(v) for k, v in opts}}}}


class EvidenceFactsTests(unittest.TestCase):
    def test_red_and_duplicate_physical(self):
        self.assertEqual(counts(['5mr']), counts(['5m']))
        result = extract(state(), actions('5mr', '5m', '1p', '1p'))['candidates']
        self.assertEqual(result['a0']['shanten_after_discard'], result['a1']['shanten_after_discard'])
        self.assertEqual(result['a0']['upper_bound_ukeire_copies'], result['a1']['upper_bound_ukeire_copies'])
        self.assertEqual((result['a0']['red_fives_after'], result['a1']['red_fives_after']), (0, 1))
        self.assertEqual(result['a2'], result['a3'])

    def test_seed42_golden(self):
        result = extract(state(indicators=['9m']), actions('5mr', '8m', 'N'))
        c = result['candidates']
        self.assertEqual([c[f'a{i}']['shanten_after_discard'] for i in range(3)], [4, 3, 3])
        self.assertEqual(c['a1']['effective_draw_kinds'], ['4p', '6p', '6s', 'E', 'N', 'P', 'C'])
        self.assertEqual(len(c['a1']['effective_draw_kinds']), 7)
        self.assertEqual(c['a1']['upper_bound_ukeire_copies'], 21)
        self.assertEqual(result['dora_kinds'], ['1m'])
        self.assertEqual(dora_next('N'), 'E')
        self.assertEqual(dora_next('C'), 'P')
        self.assertEqual(dora_next('5mr'), '6m')
        self.assertEqual(len(KINDS), 34)

    def test_called_tile_counted_once_and_open_hand(self):
        events = [{'type': 'dahai', 'actor': 1, 'pai': '2m'},
                  {'type': 'pon', 'actor': 0, 'target': 1, 'pai': '2m', 'consumed': ['2m', '2m']}]
        hand = ['3m', '4m', '5m', '1p', '2p', '3p', '5p', '6p', '7p', 'E', 'E']
        data = extract(state(hand, events, ['9s']), actions('E'))
        self.assertEqual(data['public_seen_kind_counts']['2m'], 3)
        self.assertEqual(data['own_meld_count'], 1)
        self.assertIsInstance(data['candidates']['a0']['shanten_after_discard'], int)

    def test_ankan_kakan_and_dora_once(self):
        events = [{'type': 'ankan', 'actor': 2, 'consumed': ['5m'] * 4},
                  {'type': 'dahai', 'actor': 1, 'pai': '2m'},
                  {'type': 'pon', 'actor': 3, 'target': 1, 'pai': '2m', 'consumed': ['2m', '2m']},
                  {'type': 'kakan', 'actor': 3, 'pai': '2m', 'consumed': ['2m'] * 3},
                  {'type': 'dora', 'dora_marker': '9m'}]
        hand = ['1m', '3m', '4m', '6m', '7m', '8m', '1p', '2p', '3p', '4p', '5p', '6p', 'E', 'E']
        data = extract(state(hand, events, ['9m']), actions('E'))
        self.assertEqual(data['public_seen_kind_counts']['5m'], 4)
        self.assertEqual(data['public_seen_kind_counts']['2m'], 4)
        self.assertEqual(data['public_seen_kind_counts']['9m'], 1)

    def test_genbutsu_opponent_specific_and_red_normalized(self):
        events = [{'type': 'dahai', 'actor': 1, 'pai': '5m'}, {'type': 'dahai', 'actor': 2, 'pai': 'N'}]
        data = extract(state(events=events), actions('5mr', 'N'))['candidates']
        self.assertEqual(data['a0']['ron_safety_by_opponent'], {'1': 'GENBUTSU_PERMANENT_FURITEN', '2': 'NOT_CONFIRMED', '3': 'NOT_CONFIRMED'})
        self.assertEqual(data['a1']['ron_safety_by_opponent']['2'], 'GENBUTSU_PERMANENT_FURITEN')
        self.assertEqual(data['a1']['ron_safety_by_opponent']['1'], 'NOT_CONFIRMED')

    def test_fail_closed(self):
        for st, opts in [(state(hand=HAND[:-2]), actions('5m')),
                         (state(), actions('4s')),
                         (state(events=[{'type': 'dahai', 'actor': 1, 'pai': '5m'}] * 3), actions('5m')),
                         (state(events=[{'type': 'kakan', 'actor': 1, 'pai': '9s'}]), actions('5m')),
                         (state(events=[{'type': 'dora', 'dora_marker': '9s'}]), actions('5m')),
                         (state(events=[{'type': 'pon', 'actor': 1, 'target': 2, 'pai': '9s', 'consumed': ['9s', '9s']}]), actions('5m'))]:
            with self.subTest(st=st), self.assertRaises(EvidenceError):
                extract(st, opts)


class Capture(MicroMockClient):
    def __init__(self):
        super().__init__()
        self.bodies = []
    def decide(self, body):
        self.bodies.append(body)
        options = [json.loads(x) for x in body['questions']['action']['criteria'].values()]
        if options and options[0].get('original_action_id') and 'action' not in options[0]:
            self.calls += 1
            return 'a1'
        return super().decide(body)


class EvidencePolicyTests(unittest.TestCase):
    def test_independent_injection_mapping_and_no_hidden_data(self):
        st = state()
        st.update(hidden_hand='SECRET_HAND', wall='SECRET_WALL', seed='SECRET_SEED')
        st['public_events_this_hand'] = [{'type': 'dahai', 'actor': 1, 'pai': '9s', 'secret': 'SECRET_DRAW'}]
        opts = actions('5mr', '8m', 'N')
        client = Capture()
        wrapper = EvidenceMicroClient(client)
        with patch('urllib.request.urlopen', side_effect=AssertionError('network')), patch.dict(os.environ, {}, clear=True), patch('jev_agent.microspecialist.dotenv_key', side_effect=AssertionError('key read')):
            self.assertEqual(wrapper.decide(body(st, opts)), 'a1')
        self.assertEqual(wrapper.stage_counts['shape'], 3)
        self.assertEqual(wrapper.stage_counts['pairwise'], 3)
        self.assertEqual(wrapper.stage_counts['arbiter'], 1)
        self.assertEqual(sum(wrapper.alignment['shape'].values()), 3)
        self.assertEqual(sum(wrapper.alignment['pairwise'].values()), 3)
        all_payloads = json.dumps(client.bodies)
        for secret in ('SECRET_HAND', 'SECRET_WALL', 'SECRET_SEED', 'SECRET_DRAW'):
            self.assertNotIn(secret, all_payloads)
        shape_bodies = [x for x in client.bodies if 'Tile shape specialist:' in x['questions']['action']['instructions']]
        for x in shape_bodies:
            local = json.loads(x['state'])
            self.assertNotIn('tile_verdicts', local)
            self.assertEqual(len(local['computed_evidence']['candidate']), 1)
            self.assertNotIn('shape_proxy_label', local['computed_evidence']['comparison_summary'])
        for x in client.bodies:
            local = json.loads(x['state'])
            if 'Head-to-head discard specialist:' in x['questions']['action']['instructions']:
                self.assertNotIn('tile_verdicts', local)
                self.assertNotIn('pairwise_wins', local)
                self.assertEqual(len(local['computed_evidence']['candidates']), 2)
        self.assertEqual(wrapper.traces[0]['selected_action_id'], 'a1')

    def test_shape_reference_ties(self):
        c = {'a': {'shanten_after_discard': 2, 'upper_bound_ukeire_copies': 10},
             'b': {'shanten_after_discard': 2, 'upper_bound_ukeire_copies': 9},
             'c': {'shanten_after_discard': 3, 'upper_bound_ukeire_copies': 30}}
        self.assertEqual([shape_reference(c, x) for x in c], ['SHAPE_IMPROVES', 'NEUTRAL', 'SHAPE_WORSENS'])
        self.assertEqual(shape_reference({'a': c['a'], 'b': c['a']}, 'a'), 'NEUTRAL')

    def test_invalid_state_no_calls(self):
        client = Capture()
        wrapper = EvidenceMicroClient(client)
        with self.assertRaisesRegex(DecisionError, 'evidence unavailable'):
            wrapper.decide(body(state(hand=HAND[:-2]), actions('5m', '8m')))
        self.assertEqual(client.calls, 0)
        self.assertIn('length', wrapper.evidence_error)

    def test_real_seed42_first_decision_against_mortal_mapping(self):
        wrapper = EvidenceMicroClient(MicroMockClient())
        capture = micro_duel.FirstDecisionCapture(wrapper)
        with self.assertRaises(micro_duel.FirstDecisionComplete):
            duel.play(42, 0, 'pure', capture, [])
        self.assertEqual(capture.first_action['tile'], '5mr')
        metrics = wrapper.evidence_traces[0]['candidate_metrics']
        self.assertEqual((metrics['a0']['shanten_after_discard'], metrics['a2']['shanten_after_discard'], metrics['a8']['shanten_after_discard']), (4, 3, 3))
        self.assertEqual(wrapper.stage_counts['pairwise'], 66)
        self.assertEqual(wrapper.client.calls, 123)

    def test_incremental_public_event_ledger_does_not_lose_called_discard(self):
        from riichienv import RiichiEnv
        from jev_agent.public import kind
        env = RiichiEnv(game_mode='4p-red-east', seed=0)
        observations = env.reset(seed=0)
        # Seat 0 first discards 4m. Seat 2 observes this and then calls pon.
        a0 = observations[0].legal_actions()
        first = next(a for a in a0 if kind(a) == 'DISCARD' and a.tile // 4 == 3)
        observations = env.step({0: first})
        seat2 = observations[2]
        wrapper = EvidenceMicroClient(MicroMockClient())
        wrapper.observe(seat2)
        self.assertIn('dahai', [e['type'] for e in wrapper._public_event_history])
        pon = next(a for a in seat2.legal_actions() if kind(a) == 'PON')
        observations = env.step({2: pon})
        wrapper.observe(observations[2])
        types = [e['type'] for e in wrapper._public_event_history]
        self.assertIn('pon', types)
        st = public_state(observations[2])
        self.assertNotIn('dahai', [e['type'] for e in st['public_events_this_hand']])
        st['public_events_this_hand'] = wrapper._public_event_history
        data = extract(st, [(f'a{i}', d) for i, (d, _) in enumerate(choices(observations[2]))])
        self.assertEqual(data['public_seen_kind_counts']['4m'], 3)
        self.assertEqual(data['own_meld_count'], 1)

    def test_forced_decision_also_updates_observer(self):
        obs = Observation()
        obs.events = [{'type':'start_kyoku'}, {'type':'dahai', 'actor':1, 'pai':'2s'}]
        obs.legal_actions = lambda: [Action('PASS')]
        wrapper = EvidenceMicroClient(MicroMockClient())
        action = duel.select(obs, wrapper, 'pure', [])
        self.assertEqual(action.action_type, 'PASS')
        self.assertEqual(wrapper._public_event_history, [{'type':'dahai', 'actor':1, 'pai':'2s'}])
        self.assertEqual(wrapper.client.calls, 0)

    def test_offline_first_hand_against_mortal_without_network_or_key(self):
        wrapper = EvidenceMicroClient(MicroMockClient())
        with patch('urllib.request.urlopen', side_effect=AssertionError('network')), patch.dict(os.environ, {}, clear=True), patch('jev_agent.microspecialist.dotenv_key', side_effect=AssertionError('key read')):
            result = micro_duel.play_first_hand(42, 0, wrapper, [])
        self.assertTrue(result['hand_complete'])
        self.assertIsNone(result['ranks'])
        self.assertGreater(wrapper.stage_counts['pairwise'], 0)


if __name__ == '__main__':
    unittest.main()
