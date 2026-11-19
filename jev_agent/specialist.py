"""Sequential public-information specialists over the existing Decisions client."""
import json
import time
from collections import Counter

from .client import DecisionError
from .openai_decisions import MODEL, payload_for

VERSION = 'luna-specialists-v1'
COMMON = ('Four-player riichi mahjong. Tiles use m/p/s suits; E/S/W/N are winds, '
          'P/F/C are dragons, and suffix r denotes a red five. seat_wind and '
          'round_wind indices 0/1/2/3 mean E/S/W/N. Consider both winds, yaku, '
          'dora, visible discards, open melds, riichi and score context. '
          'Use only supplied public information; never assume hidden tiles. ')
PROMPTS = {
    'strategy': 'Strategy specialist: judge offense versus defense. Choose PUSH, BALANCED, or FOLD.',
    'objective': 'Hand-objective specialist: independently choose SPEED, VALUE, FLEXIBLE, or DEFENSE for this hand.',
    'reaction': 'Reaction specialist: choose exactly one supplied legal reaction, considering call shapes, yaku, speed and danger.',
    'declaration': 'Declaration specialist: choose a specific supplied legal declaration, or CONTINUE to choose a discard. Do not always declare riichi.',
    'discard': 'Discard specialist: choose only among the supplied legal discards, considering shape, yaku, danger and red fives; do not always discard honors.',
    'fallback': 'Action specialist: choose exactly one of the supplied legal actions, considering the position and advice.',
}
REACTIONS = {'CHI', 'PON', 'DAIMINKAN', 'RON', 'PASS'}


class SpecialistClient:
    model = MODEL

    def __init__(self, client, trace_limit=5):
        self.client = client
        self.stage_counts = Counter()
        self.advisers = {'strategy': Counter(), 'objective': Counter()}
        self.decisions = []
        self.traces = []
        self.trace_limit = trace_limit

    def _ask(self, stage, state, options):
        if not 2 <= len(options) <= 255:
            raise DecisionError('invalid specialist choice count')
        criteria = {f'a{i}': json.dumps(option, ensure_ascii=False, sort_keys=True)
                    for i, option in enumerate(options)}
        body = {'model': self.model, 'state': json.dumps(state, ensure_ascii=False),
                'questions': {'action': {'type': 'choice', 'instructions': COMMON + PROMPTS[stage]
                    + (' Adviser labels are fallible judgments, not facts; use both when deciding.'
                       if stage not in ('strategy', 'objective') else ''), 'criteria': criteria}}}
        payload_for(body)
        self.stage_counts[stage] += 1
        answer = self.client.decide(body)
        if not isinstance(answer, str) or answer not in criteria:
            raise DecisionError('invalid specialist choice')
        return int(answer[1:])

    def decide(self, original_body):
        start = time.monotonic()
        trace = {'stages': []}
        success = False
        try:
            payload_for(original_body)
            state = json.loads(original_body['state'])
            if not isinstance(state, dict):
                raise DecisionError('invalid public state')
            state.pop('legal_actions', None)
            criteria = original_body['questions']['action']['criteria']
            entries = [(key, json.loads(value)) for key, value in criteria.items()]
            if any(not isinstance(desc, dict) or not isinstance(desc.get('type'), str)
                   for _, desc in entries):
                raise DecisionError('invalid legal action')
            advice = {}
            for stage, labels in (('strategy', ('PUSH', 'BALANCED', 'FOLD')),
                                  ('objective', ('SPEED', 'VALUE', 'FLEXIBLE', 'DEFENSE'))):
                selected = self._ask(stage, state, [{'label': label} for label in labels])
                advice[stage] = labels[selected]
                self.advisers[stage][labels[selected]] += 1
                trace['stages'].append({'stage': stage, 'choice': labels[selected]})
            downstream = dict(state, specialist_advice={
                'description': 'Independent model judgments, not facts.', **advice})

            def choose(stage, candidates):
                if len(candidates) == 1:
                    trace['stages'].append({'stage': stage, 'choice': candidates[0][1], 'forced': True})
                    return candidates[0]
                local_state = dict(downstream, legal_actions={f'a{i}': desc
                                   for i, (_, desc) in enumerate(candidates)})
                idx = self._ask(stage, local_state, [desc for _, desc in candidates])
                trace['stages'].append({'stage': stage, 'choice': candidates[idx][1]})
                return candidates[idx]

            discards = [entry for entry in entries if entry[1]['type'] == 'DISCARD']
            types = {desc['type'] for _, desc in entries}
            if discards:
                declarations = [entry for entry in entries if entry[1]['type'] != 'DISCARD']
                if declarations:
                    # CONTINUE is synthetic and never mapped directly to an engine action.
                    chosen = choose('declaration', declarations + [(None, {'type': 'CONTINUE'})])
                    if chosen[0] is not None:
                        result = chosen
                    else:
                        result = choose('discard', discards)
                else:
                    result = choose('discard', discards)
            elif types <= REACTIONS:
                result = choose('reaction', entries)
            else:
                # Unknown or no-discard sets are still offered intact to the model.
                result = choose('fallback', entries)
            if result[0] not in criteria:
                raise DecisionError('invalid original action mapping')
            success = True
            return result[0]
        except DecisionError:
            raise
        except Exception:
            raise DecisionError('specialist decision failed') from None
        finally:
            elapsed = round((time.monotonic() - start) * 1000, 2)
            self.decisions.append({'latency_ms': elapsed, 'success': success})
            if len(self.traces) < self.trace_limit:
                trace['success'] = success
                self.traces.append(trace)


class SafeMockClient:
    """Offline wiring exercise only; deterministic choices are not a Luna evaluation."""
    model = MODEL
    mock = True

    def __init__(self):
        self.calls = self.errors = self.input_tokens = self.cached_tokens = 0
        self.unknown_usage = False
        self.records = []

    def decide(self, body):
        payload_for(body)
        options = [json.loads(v) for v in body['questions']['action']['criteria'].values()]
        self.calls += 1
        for wanted in ('BALANCED', 'FLEXIBLE', 'RON', 'TSUMO', 'PASS', 'CONTINUE', 'DISCARD'):
            for i, option in enumerate(options):
                if option.get('label') == wanted or option.get('type') == wanted:
                    return f'a{i}'
        return 'a0'
