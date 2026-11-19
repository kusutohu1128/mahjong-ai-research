"""Opt-in evidence-enhanced variant of the unchanged micro specialist policy."""
import json
from collections import Counter

from .client import DecisionError
from .evidence import EvidenceError, extract
from .microspecialist import COMMON, LABELS, PROMPTS, MicroClient
from .openai_decisions import payload_for

VERSION = 'luna-evidence-enhanced-micro-decision-v1'
STATE_FIELDS = ('seat', 'seat_wind', 'round_wind', 'kyoku_index', 'dealer', 'honba',
                'riichi_sticks', 'scores', 'hand', 'drawn_tile', 'dora_indicators',
                'riichi_declared', 'public_events_this_hand')
EVENT_FIELDS = ('type', 'actor', 'target', 'pai', 'tsumogiri', 'dora_marker', 'consumed')
GUIDANCE = (" Computed and observable facts are supplied in computed_evidence. Use the provided exact "
            "own-hand shanten and upper-bound ukeire values; do not invent numerical values or treat "
            "upper bounds as live wall counts. Shanten does not guarantee a yaku. Genbutsu means "
            "ron-safe only against the named opponent under permanent furiten, not a numeric risk. "
            "The shape proxy rubric ranks candidate pairs lexicographically by lower shanten then "
            "higher upper-bound ukeire. For shape labels: if all scores tie choose NEUTRAL; otherwise "
            "a candidate tied for highest is SHAPE_IMPROVES, tied for lowest is SHAPE_WORSENS, "
            "and intermediate candidates are NEUTRAL. This is a proxy, not Mahjong ground truth.")


def shape_reference(candidates, target):
    scores = {key: (-v['shanten_after_discard'], v['upper_bound_ukeire_copies'])
              for key, v in candidates.items()}
    if not scores or target not in scores or min(scores.values()) == max(scores.values()):
        return 'NEUTRAL'
    if scores[target] == max(scores.values()):
        return 'SHAPE_IMPROVES'
    if scores[target] == min(scores.values()):
        return 'SHAPE_WORSENS'
    return 'NEUTRAL'


class EvidenceMicroClient(MicroClient):
    def __init__(self, client, trace_limit=5):
        super().__init__(client, trace_limit)
        self.alignment = {'shape': Counter(agreements=0, disagreements=0),
                          'pairwise': Counter(agreements=0, disagreements=0, ties_unscored=0)}
        self.evidence_traces = []
        self.evidence_error = None
        self._facts = None
        self._public_event_history = []
        self._has_observed = False

    def observe(self, obs):
        """Accumulate only public incremental events, including on forced turns."""
        from .public import public_state
        try:
            events = obs.events
            if any(e.get('type') == 'start_kyoku' for e in events):
                self._public_event_history = []
            fragment = public_state(obs)['public_events_this_hand']
            self._public_event_history.extend(fragment)
            self._has_observed = True
        except Exception:
            raise DecisionError('invalid public observation') from None

    def decide(self, original_body):
        self.evidence_error = None
        try:
            payload_for(original_body)
            original = json.loads(original_body['state'])
            if not isinstance(original, dict):
                raise EvidenceError('invalid public state')
            state = {k: original[k] for k in STATE_FIELDS if k in original}
            if self._has_observed:
                state['public_events_this_hand'] = list(self._public_event_history)
            if 'public_events_this_hand' in state:
                state['public_events_this_hand'] = [
                    {k: event[k] for k in EVENT_FIELDS if k in event}
                    for event in state['public_events_this_hand']]
            entries = [(k, json.loads(v)) for k, v in original_body['questions']['action']['criteria'].items()]
            self._facts = extract(state, entries)
            clean_body = dict(original_body, state=json.dumps(state, ensure_ascii=False))
        except (EvidenceError, ValueError, TypeError, KeyError) as exc:
            self.evidence_error = str(exc) if isinstance(exc, EvidenceError) else 'invalid public state'
            raise DecisionError('evidence unavailable: ' + self.evidence_error) from None
        if len(self.evidence_traces) < self.trace_limit:
            candidates = self._facts['candidates']
            priority = sorted(candidates, key=lambda k: (candidates[k]['shanten_after_discard'],
                                                        -candidates[k]['upper_bound_ukeire_copies']))
            self.evidence_traces.append({'candidate_metrics': self._facts['candidates'],
                                         'priority_proxy': 'lower shanten, then higher upper-bound ukeire',
                                         'priority_order_original_action_ids': priority})
        try:
            return super().decide(clean_body)
        finally:
            self._facts = None

    def _ask(self, stage, state, options):
        facts = self._facts
        candidates = facts['candidates']
        shared = {k: v for k, v in facts.items() if k != 'candidates'}
        if stage in ('keep', 'shape', 'tile_yaku', 'tile_defense'):
            target = state['target_discard']['original_action_id']
            scores = [(-v['shanten_after_discard'], v['upper_bound_ukeire_copies']) for v in candidates.values()]
            target_score = (-candidates[target]['shanten_after_discard'], candidates[target]['upper_bound_ukeire_copies'])
            shared['candidate'] = {target: candidates[target]}
            shared['comparison_summary'] = {'better': sum(s > target_score for s in scores),
                                            'equal_including_target': sum(s == target_score for s in scores),
                                            'worse': sum(s < target_score for s in scores)}
        elif stage == 'pairwise':
            shared['candidates'] = {o['original_action_id']: candidates[o['original_action_id']] for o in options}
        else:
            shared['candidates'] = candidates
        local = dict(state, computed_evidence=shared)
        criteria = {f'a{i}': json.dumps(option, ensure_ascii=False, sort_keys=True)
                    for i, option in enumerate(options)}
        common = COMMON.replace('Never assume shanten, ukeire, hidden tiles or a guaranteed yaku.',
                                'Never assume hidden tiles or a guaranteed yaku.')
        body = {'model': self.model, 'state': json.dumps(local, ensure_ascii=False),
                'questions': {'action': {'type': 'choice', 'instructions': common + PROMPTS[stage] + GUIDANCE,
                                         'criteria': criteria}}}
        payload_for(body)
        self.stage_counts[stage] += 1
        choice = self.client.decide(body)
        if not isinstance(choice, str) or choice not in criteria:
            raise DecisionError('invalid specialist choice')
        index = int(choice[1:])
        if stage == 'shape':
            expected = shape_reference(candidates, target)
            self.alignment[stage]['agreements' if LABELS[stage][index] == expected else 'disagreements'] += 1
        elif stage == 'pairwise':
            a, b = (candidates[o['original_action_id']] for o in options)
            sa = (-a['shanten_after_discard'], a['upper_bound_ukeire_copies'])
            sb = (-b['shanten_after_discard'], b['upper_bound_ukeire_copies'])
            if sa == sb:
                self.alignment[stage]['ties_unscored'] += 1
            else:
                self.alignment[stage]['agreements' if index == (0 if sa > sb else 1) else 'disagreements'] += 1
        return index
