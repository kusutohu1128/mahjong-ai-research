"""Independent, public-information choice specialists for physical Mahjong actions."""
import json
import math
import os
import time
from collections import Counter
from decimal import Decimal
from pathlib import Path

from .client import DecisionError
from .openai_decisions import MODEL, OpenAIDecisionsClient, dotenv_key, payload_for

VERSION = 'luna-micro-specialists-v2-pairwise'
COMMON = ("Four-player Japanese riichi Mahjong. Use only the supplied own hand and public information; "
          "opponent hands and the wall are unknown. Tiles 1-9m/p/s are man/pin/sou; E/S/W/N are "
          "winds, P/F/C are dragons; suffix r means a red five with dora value, e.g. 5mr. "
          "seat_wind and round_wind 0/1/2/3 are east/south/west/north: both may make a wind triplet "
          "valuable. Public events show current-hand discards, calls and riichi. A tsumogiri discards "
          "the drawn physical tile. Do not automatically discard honors: value honors, pairs and safe "
          "tiles can be useful. Never assume shanten, ukeire, hidden tiles or a guaranteed yaku. ")
PROMPTS = {
    'placement': 'Placement specialist: use scores, round, dealer and remaining context to choose a concrete match goal.',
    'threat': 'Opponent threat specialist: assess the specified opponent only using their visible discards, melds and riichi; uncertainty is real.',
    'defense': 'Attack-defense specialist: weigh hand potential, current threats, deal-in risk and score situation.',
    'yaku': 'Yaku specialist: choose the most promising specific route given this hand and public melds. This is aspirational, not a guarantee; closed/open eligibility matters.',
    'tempo': 'Tempo specialist: choose the dominant tradeoff between speed, value, safe waiting, retaining dora and folding.',
    'openness': 'Open/closed specialist: compare closed riichi potential with calls, available yaku, hand speed and visible danger.',
    'keep': ('Relative tile specialist: compare the target discard against EVERY other legal discard candidate in the supplied catalog. '
             'Choose DISCARD only if the target is among the very best 1-3 candidates to discard NOW; choose KEEP if other legal discards clearly preserve more shape, yaku, dora, or defense. '
             'KEEP means do not discard this tile when better alternatives exist; DISCARD means prefer it over most alternatives. '
             'Do not call every candidate DISCARD merely because each tile could physically be discarded. Judge this single target independently without seeing other specialists votes.'),
    'shape': 'Tile shape specialist: judge the specified discard only. Compare the resulting hand shape and useful connections to retaining it; do not invent exact counts.',
    'tile_yaku': 'Tile yaku specialist: judge how the specified discard affects the advised yaku route and plausible alternatives.',
    'tile_defense': 'Tile defense specialist: assess the danger of discarding the specified tile to visible opponents, including riichi, discards and melds; absolute safety is not assumed.',
    'pairwise': ('Head-to-head discard specialist: exactly two different legal physical discard actions are offered. '
                 'Choose which one to discard NOW, in preference to the other, considering hand shape, current yaku route, dora, turn context, score objective and threat. '
                 'Make an actual relative preference; ties and generic flexibility are not options. Do not assume hidden tiles or exact future draws.'),
    'arbiter': ('Discard arbiter: choose exactly one original legal physical discard. Weigh all public information, '
                'the independent per-tile keep/shape/yaku/defense verdicts, and the forced-choice pairwise win-counts. '
                'A pairwise win count is evidence of comparative preference, not an infallible score: use judgment, not mechanical voting. '
                'Red five and tsumogiri are distinct actions.'),
    'reaction': 'Call specialist: select the best legal reaction. Compare each chi, pon, daiminkan, ron or pass, consumed tiles, yaku eligibility, closed value, speed and defensive risk.',
    'declaration': 'Declaration specialist: compare every actual legal action with CONTINUE, which means choose a discard next. Consider riichi, kan, tsumo, abortive draw, calls and pass when offered. CONTINUE is not a game action.',
    'fallback': 'Action specialist: select the strongest among the actual legal actions, considering the complete public position and advice.',
}
LABELS = {
    'placement': ('CLIMB', 'PROTECT', 'AVOID_LAST', 'MUST_WIN'),
    'threat': ('LOW', 'GUARDED', 'HIGH', 'RIICHI_DANGER'),
    'defense': ('PUSH', 'CONTROL', 'FOLD'),
    'yaku': ('RIICHI_STANDARD', 'TANYAO', 'YAKUHAI', 'TOITOI', 'CHIITOITSU', 'HONITSU', 'CHINITSU', 'DEFENSE'),
    'tempo': ('SPEED', 'VALUE', 'SAFE_WAIT', 'DORA_RETAIN', 'FOLD'),
    'openness': ('KEEP_CLOSED', 'OPEN_FOR_YAKU', 'OPEN_FOR_SPEED', 'FOLD'),
    'keep': ('KEEP', 'DISCARD'),
    'shape': ('SHAPE_IMPROVES', 'NEUTRAL', 'SHAPE_WORSENS'),
    'tile_yaku': ('YAKU_SUPPORTS', 'NEUTRAL', 'YAKU_HURTS'),
    'tile_defense': ('DEFENSIVE_SAFER', 'MODERATE', 'RISKY'),
}
REACTIONS = {'CHI', 'PON', 'DAIMINKAN', 'RON', 'PASS'}


class HighBudgetDecisionsClient(OpenAIDecisionsClient):
    """Existing fail-closed transport with explicit, higher per-invocation limits."""
    def __init__(self, *, live=False, max_calls, max_input_tokens, max_cost_usd, timeout=5.0, retries=0):
        if (live is not True or type(max_calls) is not int or not 1 <= max_calls <= 12000
                or type(max_input_tokens) is not int or not 1 <= max_input_tokens <= 25_000_000
                or not isinstance(max_cost_usd, Decimal) or not max_cost_usd.is_finite()
                or not Decimal(0) < max_cost_usd <= Decimal('3')
                or isinstance(timeout, bool) or not isinstance(timeout, (int, float))
                or not math.isfinite(timeout) or not 0 < timeout <= 5 or retries != 0):
            raise ValueError('invalid live limits')
        key = os.environ.get('OPENAI_API_KEY')
        if not key or not key.strip():
            key = dotenv_key(os.environ.get('OPENAI_ENV_FILE') or Path.home() / '.config/mahjong-ai/openai.env')
        if not key or not key.strip() or any(ord(c) < 33 or ord(c) > 126 for c in key):
            raise DecisionError('API credential is required')
        self._key = key
        self.max_calls, self.max_input_tokens, self.max_cost = max_calls, max_input_tokens, max_cost_usd
        self.timeout = timeout
        self.calls = self.errors = self.input_tokens = self.cached_tokens = 0
        self.unknown_usage = self.stopped = False
        self.records = []


class MicroClient:
    model = MODEL

    def __init__(self, client, trace_limit=5):
        self.client = client
        self.stage_counts = Counter()
        self.advisers = {}
        self.decisions = []
        self.traces = []
        self.trace_limit = trace_limit

    def _ask(self, stage, state, options):
        criteria = {f'a{i}': json.dumps(option, ensure_ascii=False, sort_keys=True)
                    for i, option in enumerate(options)}
        body = {'model': self.model, 'state': json.dumps(state, ensure_ascii=False),
                'questions': {'action': {'type': 'choice', 'instructions': COMMON + PROMPTS[stage],
                                         'criteria': criteria}}}
        payload_for(body)
        self.stage_counts[stage] += 1
        choice = self.client.decide(body)
        if not isinstance(choice, str) or choice not in criteria:
            raise DecisionError('invalid specialist choice')
        return int(choice[1:])

    def decide(self, original_body):
        start, success = time.monotonic(), False
        trace = {'global_advice': {}, 'tile_verdicts': []}
        try:
            payload_for(original_body)
            state = json.loads(original_body['state'])
            if not isinstance(state, dict) or type(state.get('seat')) is not int or state['seat'] not in range(4):
                raise DecisionError('invalid public state')
            state.pop('legal_actions', None)
            criteria = original_body['questions']['action']['criteria']
            entries = [(k, json.loads(v)) for k, v in criteria.items()]
            if any(not isinstance(v, dict) or not isinstance(v.get('type'), str) for _, v in entries):
                raise DecisionError('invalid legal action')

            def advise(stage, local):
                labels = LABELS[stage]
                picked = labels[self._ask(stage, local, [{'label': v} for v in labels])]
                self.advisers.setdefault(stage, Counter())[picked] += 1
                return picked

            # Every global role sees the same unadvised public position, independently.
            advice = {stage: advise(stage, state) for stage in ('placement', 'defense', 'yaku', 'tempo')}
            advice['opponent_threats'] = {str(seat): advise('threat', dict(state, target_opponent=seat))
                                           for seat in range(4) if seat != state['seat']}
            advice['openness'] = advise('openness', state)
            trace['global_advice'] = advice
            downstream = dict(state, global_strategy_advice=advice)

            def choose(stage, candidates):
                if len(candidates) == 1:
                    return candidates[0]
                descriptions = [dict(desc, original_action_id=key) if key is not None else desc
                                for key, desc in candidates]
                idx = self._ask(stage, downstream, descriptions)
                trace['selection_stage'] = stage
                return candidates[idx]

            discards = [item for item in entries if item[1]['type'] == 'DISCARD']
            types = {v['type'] for _, v in entries}
            if discards:
                alternatives = [item for item in entries if item[1]['type'] != 'DISCARD']
                selected = choose('declaration', alternatives + [(None, {'type': 'CONTINUE'})]) if alternatives else (None, {})
                if selected[0] is None:
                    # Without alternatives, every tile appeared individually disposable.
                    # Each tile evaluator sees the full legal catalog but not other votes.
                    catalog = [{'original_action_id': k, 'action': d} for k, d in discards]
                    for key, desc in discards:
                        tile_state = dict(downstream, target_discard=dict(desc, original_action_id=key),
                                          legal_discard_candidates=catalog)
                        votes = {stage: advise(stage, tile_state) for stage in ('keep', 'shape', 'tile_yaku', 'tile_defense')}
                        trace['tile_verdicts'].append({'original_action_id': key, 'action': desc, 'votes': votes})
                    # Force direct comparisons to avoid degenerate all-KEEP/all-DISCARD
                    # responses from independent binary questions. Each pairwise
                    # judgment sees only the public position, global hypotheses and
                    # the two physical candidate actions, never other votes.
                    win_counts = {key: 0 for key, _ in discards}
                    for i, (left_id, left) in enumerate(discards):
                        for right_id, right in discards[i + 1:]:
                            pair_options = [{'original_action_id': left_id, 'action': left},
                                            {'original_action_id': right_id, 'action': right}]
                            pair_state = dict(downstream, candidate_pair=pair_options)
                            winner = self._ask('pairwise', pair_state, pair_options)
                            win_counts[(left_id, right_id)[winner]] += 1
                    trace['pairwise_wins'] = [
                        {'original_action_id': key, 'wins': win_counts[key], 'comparisons': len(discards) - 1}
                        for key, _ in discards]
                    downstream = dict(downstream, tile_verdicts=trace['tile_verdicts'],
                                      pairwise_wins=trace['pairwise_wins'])
                    selected = choose('arbiter', discards)
            elif types <= REACTIONS:
                selected = choose('reaction', entries)
            else:
                selected = choose('fallback', entries)
            if selected[0] not in criteria:
                raise DecisionError('invalid original action mapping')
            trace['selected_action_id'], trace['selected_action'] = selected
            success = True
            return selected[0]
        except DecisionError:
            raise
        except Exception:
            raise DecisionError('micro specialist decision failed') from None
        finally:
            self.decisions.append({'latency_ms': round((time.monotonic() - start) * 1000, 2), 'success': success})
            if len(self.traces) < self.trace_limit:
                trace['success'] = success
                self.traces.append(trace)


class MicroMockClient:
    """Deterministic offline wiring exercise, not a playing-strength evaluation."""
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
        for wanted in ('RON', 'TSUMO', 'PASS', 'CONTINUE'):
            for i, option in enumerate(options):
                if option.get('type') == wanted:
                    return f'a{i}'
        return 'a0'
