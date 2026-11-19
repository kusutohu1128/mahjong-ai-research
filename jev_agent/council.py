"""Independent public-information Mahjong council; no hidden-state fallback."""
import hashlib
import json
import math
import time
from collections import Counter

from .client import DecisionError
from .evidence import EvidenceError, extract
from .evidence_specialist import EvidenceMicroClient, EVENT_FIELDS, STATE_FIELDS
from .openai_decisions import MODEL, payload_for

VERSION = 'mahjong-council-v1'
# Each entry is an independently authored, specific perspective, not a role product.
FACETS = {
    'shape': (
        'Compare resulting shanten while preserving viable standard hand structures.',
        'Assess adjacent suited connections and their potential to form sequences.',
        'Compare gap shapes with consecutive shapes and avoid treating them as equivalent.',
        'Consider isolated terminals against isolated central suited tiles in this hand.',
        'Evaluate whether extra pairs compete for the single pair required by a standard hand.',
        'Preserve promising triplet possibilities without assuming unseen copies will appear.',
        'Consider overlapping blocks and whether they provide useful alternative completions.',
        'Assess the cost of breaking a completed sequence or triplet for flexibility.',
        'Evaluate the balance between incomplete blocks and completed sets.',
        'Consider how the drawn tile changes the best structural transition this turn.',
    ),
    'acceptance': (
        'Compare the supplied effective draw kinds after each discard.',
        'Compare upper-bound effective copies while recognizing they are not wall counts.',
        'Weigh breadth of useful draws against improvement in hand value.',
        'Consider whether visible tile exhaustion narrows a nominally attractive shape.',
        'Compare potential two-sided waits with edge or closed waits without inventing a wait.',
        'Assess future flexibility when several effective draws lead to different shapes.',
        'Consider whether an early pair improvement creates an awkward final wait.',
        'Assess the opportunity cost of keeping isolated honors instead of flexible suits.',
        'Consider whether a discard preserves multiple distinct routes to tenpai.',
        'Weigh immediate acceptance against the quality of the eventual winning wait.',
    ),
    'yaku': (
        'Assess value-honor triplets using both seat wind and round wind.',
        'Compare guest winds with value winds as pair, defense, and shape resources.',
        'Assess whether an all-simples route remains eligible given open melds and tiles.',
        'Consider seven pairs only if the hand can still satisfy its closed-hand requirements.',
        'Consider all triplets only when the existing melds and hand permit the route.',
        'Assess half flush feasibility and the cost of retaining honors in the chosen suit.',
        'Assess full flush feasibility and whether discarding honors is worth the restriction.',
        'Consider pinfu requirements including closed status, valueless pair, and wait shape.',
        'Compare competing plausible yaku routes rather than treating shanten as a yaku guarantee.',
        'Consider a yakuman route only when visible hand structure makes it relevant.',
    ),
    'value': (
        'Weigh retaining dora kinds against structural progress and public danger.',
        'Distinguish a red five from an ordinary five when comparing legal actions.',
        'Assess the value of retaining a pair of dragons as a possible yaku source.',
        'Consider the possible double value of a wind shared by seat and round.',
        'Compare a cheap quick win with a slower higher-value hand in the score context.',
        'Assess the opportunity for riichi value when preserving a closed hand.',
        'Consider visible dora indicators when judging the potential value of opponents hands.',
        'Evaluate whether abandoning a valuable pair makes a legal winning route less likely.',
        'Consider possible extra han from a coherent suit route without assuming completion.',
        'Weigh the value of a concealed hand against a call that secures a modest yaku.',
    ),
    'defense': (
        'Use genbutsu only as opponent-specific ron safety under permanent furiten.',
        'Consider suji as uncertain evidence and never as a guarantee of safety.',
        'Consider visible kabe as limited shape evidence rather than exact safety.',
        'Compare the risk of a tile against all visible threatening opponents.',
        'Consider retaining a known safe tile as a reserve for future defensive turns.',
        'Assess the cost of discarding an unconfirmed tile after an opponent declares riichi.',
        'Weigh the potential loss from dealing into the dealer against available hand progress.',
        'Consider whether a visible open hand creates a plausible threat even without riichi.',
        'Evaluate retreat options when multiple opponents may be able to ron.',
        'Consider safety margin and avoid claiming numerical deal-in probability from public clues.',
    ),
    'opponents': (
        'Assess how an opponent riichi changes the urgency of the current decision.',
        'Consider whether early opponent calls signal tempo without assuming tenpai.',
        'Use each opponent discard sequence as incomplete evidence about their hand.',
        'Assess whether visible suit concentration in melds suggests a possible flush threat.',
        'Consider exposed value honors as evidence of an opponent possible legal yaku.',
        'Compare threats from dealer and nondealer using only the visible situation.',
        'Consider how many opponents have declared riichi or shown aggressive calls.',
        'Distinguish the danger of a common safe tile from safety against only one opponent.',
        'Assess whether later discards suggest limited time before exhaustive draw.',
        'Consider how an opponent visible dora exposure might affect threat and uncertainty.',
    ),
    'calls': (
        'Compare each legal chi with passing, including consumed tiles and closed-hand cost.',
        'Compare each legal pon with passing, including value-honor eligibility and tempo.',
        'Evaluate an open kan against its extra dora and defensive exposure risks.',
        'Evaluate a concealed kan while considering riichi eligibility and revealed information.',
        'Evaluate an added kan including exposure to robbing the kan when legally relevant.',
        'Assess whether a call actually leaves a plausible yaku instead of assuming one.',
        'Consider whether a call worsens later defense by exposing the hand and consuming tiles.',
        'Compare different consumed red and ordinary fives in legal call alternatives.',
        'Consider passing a call to preserve closed riichi and better future waits.',
        'Take a legal win seriously while weighing any visible placement implications.',
    ),
    'tempo': (
        'Compare riichi now with alternatives using wait quality and visible threats.',
        'Consider dama instead of riichi when preserving flexibility or avoiding declaration cost matters.',
        'Evaluate a riichi stick as a score commitment in the current placement context.',
        'Consider speed to tenpai without equating shanten alone with a winning chance.',
        'Weigh pushing a promising hand against the cost of dealing in now.',
        'Consider folding when the visible threat outweighs the current hand potential.',
        'Assess whether a late hand leaves sufficient opportunity for a slow value route.',
        'Compare an immediate call for tempo with the future flexibility of staying closed.',
        'Consider whether keeping a safe tile slows development too much for this position.',
        'Evaluate kyuushu kyuuhai when legal against the current hand and score needs.',
    ),
    'placement': (
        'Consider current rank and score gaps when choosing between safe and ambitious play.',
        'Assess the point gain needed to overtake the next player without inventing future results.',
        'Protect a lead when unnecessary deal-in risk could reverse the placement.',
        'Consider avoiding last place when the downside is strategically important.',
        'Assess dealer continuation and the value of preserving a dealership.',
        'Account for honba and riichi sticks as visible changes to hand stakes.',
        'Consider the round and hand index when assessing remaining scoring opportunities.',
        'Assess last-hand score demands and whether a cheap win meets the visible goal.',
        'Consider whether aborting the hand preserves a useful later opportunity.',
        'Balance chance to improve rank against the downside of a large point loss.',
    ),
    'integration': (
        'Balance hand efficiency with defense against the strongest visible threat.',
        'Compare immediate progress with the ability to change plans after the next draw.',
        'Weigh total hand potential against the costs of discarding a useful defensive tile.',
        'Assess whether the legal alternatives change the hand between open and closed.',
        'Consider both the public threat and whether the current hand can plausibly win.',
        'Compare physically distinct tsumogiri and hand-discard actions using their actual descriptions.',
        'Consider a potentially valuable route only if it remains compatible with existing melds.',
        'Assess whether choosing speed now harms the likely final wait and scoring route.',
        'Reconcile dealer status, score context, hand value, and visible deal-in exposure.',
        'Choose the best legal response for this position even when the usual discard analysis does not apply.',
    ),
}

CATEGORIES = ('EFFICIENCY_VS_SAFETY', 'VALUE_VS_SPEED', 'YAKU_VS_WIN_RATE',
              'CHANCE_VS_RANK', 'CALL_VS_CLOSED', 'DORA_VS_DEFENSE',
              'WAIT_VS_TEMPO', 'THREAT_UNCERTAINTY', 'CLOSE_MARGIN', 'CONSENSUS')
COMMON = ("Four-player Japanese riichi Mahjong. Use only the supplied own hand and public events; "
          "opponent hands, wall and future draws are unknown. E/S/W/N are winds, P/F/C dragons; "
          "suffix r is a red five. Winds 0/1/2/3 mean east/south/west/north. "
          "Computed shanten is not a yaku guarantee; unseen copies are upper bounds, not wall counts. "
          "Genbutsu is opponent-specific ron safety under permanent furiten; suji and kabe are not exact safety. "
          "Choose one supplied original legal action, including calls, declarations or pass when present. ")
CHALLENGES = {
    'efficiency_vs_safety': 'Judge the contested actions by balancing hand efficiency against visible opponent threats and uncertainty.',
    'value_vs_speed': 'Judge the contested actions by balancing plausible hand value, yaku eligibility and speed.',
    'placement_vs_short_term': 'Judge the contested actions by balancing score and round placement demands against immediate hand prospects.',
}


def _plurality(counts, ids):
    return max(ids, key=lambda key: (counts.get(key, 0), -ids.index(key)))


def _metrics(counts, ids):
    total = sum(counts.values())
    ordered = sorted((counts.get(k, 0) for k in ids), reverse=True)
    return {'entropy_bits': -sum((n / total) * math.log2(n / total) for n in counts.values() if n),
            'unique_choices': sum(n > 0 for n in counts.values()),
            'top2_margin': ordered[0] - ordered[1]}


class CouncilClient(EvidenceMicroClient):
    model = MODEL

    def __init__(self, client, trace_limit=3, reconciliation=True,
                 strict_roles=False, rotate_ballots=False):
        super().__init__(client, trace_limit)
        self.reconciliation = reconciliation
        self.strict_roles = strict_roles
        self.rotate_ballots = rotate_ballots
        self.aggregate = Counter()
        self.entropy_sum = 0.0

    def _choice(self, stage, state, options, instructions):
        # For the independent 100 ballots only, treat the assigned lens as a
        # deliberately narrow objective, not another copy of an overall policy.
        # Reordering is deterministic by viewpoint and the original physical
        # legal action IDs remain unchanged. No stochastic hidden-state input.
        offered = list(options)
        if stage == 'specialist':
            if self.strict_roles:
                instructions += (' VOTE STRICTLY FOR YOUR ASSIGNED EXPERT OBJECTIVE, not an overall '
                                 'best-mahjong-action assessment. Each other expert covers its own objective. '
                                 'Select the legal action which best advances YOUR SPECIFIC FOCUS even when '
                                 'it sacrifices other goals. The final arbiter resolves trade-offs. '
                                 'If your specified contingency is NOT present in the actual public position '
                                 '(for example nobody declared riichi, no call is legal, or it is not the last hand), '
                                 'do not pretend it happened. Instead choose the legal action that best preserves '
                                 'future options under your named objective, using only available evidence. '
                                 'You must still choose a legal action for this observed position. '
                                 'Never invent hidden tiles, future draws or missing numerical evidence.')
            if self.rotate_ballots:
                digest = hashlib.sha256(instructions.encode('utf-8')).digest()
                shift = int.from_bytes(digest[:4], 'big') % len(offered)
                offered = offered[shift:] + offered[:shift]
                if digest[4] % 2:
                    offered.reverse()
                instructions += ' The option IDs and order are arbitrary; ignore position bias.'
        criteria = {f'a{i}': json.dumps(value, ensure_ascii=False, separators=(',', ':'))
                    for i, value in enumerate(offered)}
        body = {'model': MODEL, 'state': json.dumps(state, ensure_ascii=False, separators=(',', ':')),
                'questions': {'action': {'type': 'choice', 'instructions': instructions, 'criteria': criteria}}}
        payload_for(body)
        self.stage_counts[stage] += 1
        selected = self.client.decide(body)
        if not isinstance(selected, str) or selected not in criteria:
            raise DecisionError('invalid council choice')
        return offered[int(selected[1:])]

    def decide(self, original_body):
        started = time.monotonic()
        success = False
        trace = {}
        self.evidence_error = None
        try:
            payload_for(original_body)
            original = json.loads(original_body['state'])
            if not isinstance(original, dict):
                raise EvidenceError('invalid public state')
            state = {k: original[k] for k in STATE_FIELDS if k in original}
            if self._has_observed:
                state['public_events_this_hand'] = list(self._public_event_history)
            state['public_events_this_hand'] = [{k: e[k] for k in EVENT_FIELDS if k in e}
                                                  for e in state['public_events_this_hand']]
            entries = []
            for key, raw in original_body['questions']['action']['criteria'].items():
                action = json.loads(raw)
                if not isinstance(action, dict) or not isinstance(action.get('type'), str):
                    raise EvidenceError('invalid action')
                # Avoid accepting extra data from an untrusted action description.
                action = {k: action[k] for k in ('type', 'tile', 'consume', 'tsumogiri') if k in action}
                entries.append((key, action))
            facts = extract(state, entries)
            ids = [k for k, _ in entries]
            options = [dict(action, original_action_id=key) for key, action in entries]
            base = {'public_state': state, 'computed_evidence': facts}
        except (EvidenceError, ValueError, TypeError, KeyError) as exc:
            self.evidence_error = str(exc) if isinstance(exc, EvidenceError) else 'invalid public state'
            raise DecisionError('evidence unavailable: ' + self.evidence_error) from None
        try:
            votes, tables = [], {}
            for group, facets in FACETS.items():
                group_votes = []
                for index, facet in enumerate(facets):
                    picked = self._choice('specialist', base, options, COMMON + 'Independent specialist focus: ' + facet)
                    group_votes.append(picked['original_action_id'])
                    votes.append({'committee': group, 'facet': index + 1, 'focus': facet,
                                  'action_id': picked['original_action_id']})
                tables[group] = dict(Counter(group_votes))
            counts = Counter(v['action_id'] for v in votes)
            naive = _plurality(counts, ids)
            metrics = _metrics(counts, ids)
            trace.update(legal_actions=options,
                         ballots=[{k: v[k] for k in ('committee', 'facet', 'action_id')} for v in votes],
                         committee_votes=tables, vote_counts=dict(counts),
                         naive_plurality=naive, disagreement=metrics)
            if not self.reconciliation:
                selected = naive
                trace.update(committee_plurality=None, final_action_id=selected, reconciliation=False)
            else:
                reps, reasons = {}, {}
                category_options = [{'category': category} for category in CATEGORIES]
                for group in FACETS:
                    own_votes = [v for v in votes if v['committee'] == group]
                    local = dict(base, committee=group, specialist_votes=own_votes)
                    reps[group] = self._choice('representative', local, options,
                        COMMON + 'Committee representative: judge these ten independent votes and select your preferred legal action.')['original_action_id']
                    if len(tables[group]) > 1:
                        reasons[group] = self._choice('committee_diagnosis', local, category_options,
                            COMMON + 'Choose the most plausible categorical hypothesis for the disagreement; this is not proven reasoning.')['category']
                rep_counts = Counter(reps.values())
                committee_plurality = _plurality(rep_counts, ids)
                # Contested alternatives are selected solely from actual votes and representatives.
                ranked = sorted(ids, key=lambda k: (-counts[k], -rep_counts[k], ids.index(k)))
                contested = [k for k in ranked if counts[k] or rep_counts[k]][:3]
                challenges = {}
                distribution = {'committee_votes': tables, 'representatives': reps,
                                'overall_votes': dict(counts), 'committee_diagnoses': reasons}
                if len(contested) >= 2:
                    challenge_options = [o for o in options if o['original_action_id'] in contested]
                    for name, instruction in CHALLENGES.items():
                        challenges[name] = self._choice('challenge', dict(base, deliberation=distribution),
                                                        challenge_options, COMMON + instruction)['original_action_id']
                diag_state = dict(base, deliberation=distribution, challenges=challenges)
                diagnosis = self._choice('conflict_diagnosis', diag_state, category_options,
                    COMMON + 'Choose one categorical hypothesis about the observed distribution, not a factual explanation. CONSENSUS is available when appropriate.')['category']
                final_state = dict(diag_state, conflict_diagnosis=diagnosis)
                selected = self._choice('final', final_state, options,
                    COMMON + 'Final arbiter: independently judge all original legal actions, evidence and deliberation. Do not mechanically follow any plurality; diagnoses are hypotheses, not reasons or facts.')['original_action_id']
                trace.update(representatives=reps, committee_diagnoses=reasons, contested_actions=contested,
                             challenges=challenges, conflict_diagnosis=diagnosis,
                             committee_plurality=committee_plurality, final_action_id=selected, reconciliation=True)
            trace['differs_from_naive'] = selected != naive
            trace['differs_from_committee'] = (selected != trace['committee_plurality'] if self.reconciliation else None)
            trace['final_action'] = dict(entries[ids.index(selected)][1])
            self.aggregate['completed'] += 1
            self.aggregate['different_from_naive'] += selected != naive
            if self.reconciliation:
                self.aggregate['different_from_committee'] += selected != committee_plurality
            self.aggregate['unique_choices_sum'] += metrics['unique_choices']
            self.aggregate['top2_margin_sum'] += metrics['top2_margin']
            self.entropy_sum += metrics['entropy_bits']
            success = True
            return selected
        finally:
            self.decisions.append({'latency_ms': round((time.monotonic() - started) * 1000, 2), 'success': success})
            if len(self.traces) < self.trace_limit:
                trace['success'] = success
                self.traces.append(trace)


class CouncilMockClient:
    """Deterministic offline wiring only; never evaluates playing strength."""
    model = MODEL
    mock = True

    def __init__(self):
        self.calls = self.errors = self.input_tokens = self.cached_tokens = 0
        self.unknown_usage = False
        self.records = []

    def decide(self, body):
        payload_for(body)
        self.calls += 1
        options = [json.loads(v) for v in body['questions']['action']['criteria'].values()]
        instruction = body['questions']['action']['instructions']
        if 'category' in options[0]:
            state = json.loads(body['state'])
            votes = state.get('deliberation', {}).get('overall_votes', {})
            if votes and len(votes) == 1:
                return f'a{CATEGORIES.index("CONSENSUS")}'
            return f'a{CATEGORIES.index("CLOSE_MARGIN")}'
        for i, option in enumerate(options):
            if option.get('type') in ('RON', 'TSUMO'):
                return f'a{i}'
        if 'Independent specialist focus:' in instruction:
            digest = hashlib.sha256(instruction.encode()).digest()
            return f'a{int.from_bytes(digest[:4], "big") % len(options)}'
        return 'a0'
