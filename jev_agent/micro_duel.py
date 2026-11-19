"""Run the granular Luna agent against CPU Mortal V4, or exercise it offline."""
import argparse
import json
import math
import sys
from decimal import Decimal
from pathlib import Path

from .arena import HERE, emit
from .client import DecisionError
from .duel import play, select
from .microspecialist import HighBudgetDecisionsClient, MicroClient, MicroMockClient, VERSION
from .openai_decisions import MODEL, PRICE
from .specialist_duel import stats, usage


def play_first_hand(seed, seat, wrapper, first, step_limit=700):
    """One completed hand vs real Mortal V4, not an entire East game."""
    from riichienv import RiichiEnv
    from .arena import HERE
    sys.path.insert(0, str(HERE.parent / 'training_v4'))
    from teacher import Teacher
    env = RiichiEnv(game_mode='4p-red-east', seed=seed)
    observations = env.reset(seed=seed)
    teacher = Teacher(device='cpu')
    wins, deal_ins = [0] * 4, [0] * 4
    for step in range(step_limit):
        other = {s: obs for s, obs in observations.items() if s != seat}
        actions = {s: pair[0] for s, pair in teacher.actions(env.mjai_log, other).items()}
        if seat in observations:
            actions[seat] = select(observations[seat], wrapper, 'pure', first)
        if not actions:
            raise RuntimeError('no actions in unfinished hand')
        before = len(env.mjai_log)
        observations = env.step(actions)
        events = env.mjai_log[before:]
        for e in events:
            if e.get('type') == 'hora':
                winner, victim = int(e['actor']), int(e['target'])
                wins[winner] += 1
                if winner != victim:
                    deal_ins[victim] += 1
        if sum(env.scores()) + 1000 * env.riichi_sticks != 100000:
            raise RuntimeError('score conservation failure')
        if any(e.get('type') == 'end_kyoku' for e in events):
            return {'hand_complete': True, 'hand_steps': step + 1,
                    'scores': list(env.scores()), 'wins': wins, 'deal_ins': deal_ins,
                    'ranks': None, 'note': 'First completed hand only; not final game ranking.'}
        if env.done():
            raise RuntimeError('game ended without end_kyoku event')
    raise RuntimeError('hand step limit reached')


class FirstDecisionComplete(Exception):
    pass


class FirstDecisionCapture:
    model = MODEL

    def __init__(self, wrapper):
        self.wrapper = wrapper
        self.first_action = None

    def observe(self, obs):
        observer = getattr(self.wrapper, 'observe', None)
        if callable(observer):
            observer(obs)

    def decide(self, body):
        selected = self.wrapper.decide(body)
        self.first_action = json.loads(body['questions']['action']['criteria'][selected])
        raise FirstDecisionComplete()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--evidence', action='store_true', help='use evidence enhanced micro decision policy')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--one-decision', action='store_true', help='stop after first nonforced decision in the seeded game')
    group.add_argument('--one-hand', action='store_true', help='play only the first complete hand; no final ranking claim')
    parser.add_argument('--seed', type=int, default=918700)
    parser.add_argument('--seat', type=int, choices=range(4), default=0)
    parser.add_argument('--max-calls', type=int)
    parser.add_argument('--max-input-tokens', type=int)
    parser.add_argument('--max-cost-usd', type=Decimal)
    parser.add_argument('--timeout', type=float, default=5.0)
    parser.add_argument('--out', required=True, help='new JSONL basename under jev_agent/runs')
    args = parser.parse_args(argv)
    if (args.seed < 0 or not math.isfinite(args.timeout) or not 0 < args.timeout <= 5
            or (args.live and (args.max_calls is None or args.max_input_tokens is None
                or args.max_cost_usd is None or not 1 <= args.max_calls <= 12000
                or not 1 <= args.max_input_tokens <= 25_000_000 or not args.max_cost_usd.is_finite()
                or not Decimal(0) < args.max_cost_usd <= Decimal(3)))):
        parser.error('invalid seed, timeout or live caps; live requires all three caps')
    if Path(args.out).name != args.out or not args.out.endswith('.jsonl'):
        parser.error('--out must be a new JSONL basename under jev_agent/runs')
    runs = HERE / 'runs'
    runs.mkdir(exist_ok=True)
    try:
        output = (runs / args.out).open('x', encoding='utf-8')
    except OSError:
        parser.error('cannot create output file; it must be new')
    with output:
        config = {'type': 'config', 'mode': 'live' if args.live else 'mock', 'seed': args.seed,
              'seat': args.seat, 'one_decision': args.one_decision, 'one_hand': args.one_hand, 'model': MODEL,
              'prompt_version': VERSION, 'opponent': 'mortal-v4-582500-cpu', 'game': '4p-red-east',
              'max_calls': args.max_calls, 'max_input_tokens': args.max_input_tokens,
              'max_cost_usd': str(args.max_cost_usd) if args.max_cost_usd is not None else None,
              'timeout_seconds_per_call': args.timeout, 'retries': 0}
        if args.evidence:
            from .evidence import VERSION as EVIDENCE_VERSION
            from .evidence_specialist import VERSION as POLICY_VERSION
            config.update(prompt_version=POLICY_VERSION, evidence_version=EVIDENCE_VERSION,
                          shanten_source='mahjong.shanten.Shanten.calculate_shanten',
                          title='evidence enhanced micro decision')
        emit(config, output)
        try:
            client = (HighBudgetDecisionsClient(live=True, max_calls=args.max_calls,
                      max_input_tokens=args.max_input_tokens, max_cost_usd=args.max_cost_usd,
                      timeout=args.timeout) if args.live else MicroMockClient())
        except (DecisionError, ValueError):
            emit({'type': 'summary', 'status': 'incomplete', 'error': 'client_initialization_failed'}, output)
            return 1
        if args.evidence:
            from .evidence_specialist import EvidenceMicroClient
            wrapper = EvidenceMicroClient(client)
        else:
            wrapper = MicroClient(client)
        capture = FirstDecisionCapture(wrapper) if args.one_decision else None
        row = {'type': 'game', 'seed': args.seed, 'seat': args.seat}
        first = []
        try:
            if args.one_hand:
                row.update(play_first_hand(args.seed, args.seat, wrapper, first))
                row['status'] = 'complete_hand'
            else:
                row.update(play(args.seed, args.seat, 'pure', capture or wrapper, first))
                row['status'] = 'complete' if not capture else 'incomplete'
            if capture:
                row['error'] = 'no_nonforced_decision'
        except FirstDecisionComplete:
            row.update(status='incomplete', reason='one_decision_requested')
        except Exception:
            row.update(status='incomplete', error='game_or_decision_failed')
        row['first_action'] = (capture.first_action if capture else (first[0] if first else None))
        if args.evidence and wrapper.evidence_error:
            row['evidence_error'] = wrapper.evidence_error
        row.update(stats(wrapper), **usage(client))
        emit(row, output)
        result_ok = row['status'] in ('complete', 'complete_hand') or (capture is not None and capture.first_action is not None)
        seat = args.seat
        summary = {'type': 'summary', 'status': 'complete' if result_ok else 'incomplete',
                   'game_status': row['status'], 'first_action': row['first_action'],
                   'scores': row.get('scores'), 'ranks': row.get('ranks'),
                   'wins': row.get('wins'), 'deal_ins': row.get('deal_ins'),
                   'seat_score': row.get('scores', [None]*4)[seat],
                   'seat_rank': row['ranks'][seat] if isinstance(row.get('ranks'), list) else None,
                   'stage_requests': dict(wrapper.stage_counts),
                   'adviser_distribution': {k: dict(v) for k, v in wrapper.advisers.items()},
                   'first_decision_traces': wrapper.traces, **stats(wrapper), **usage(client),
                   'cost_note': 'Input estimate at $0.10/1M; reservation and estimate are not a guaranteed bill cap; failed usage may be unknown.',
                   'interpretation': 'Mock tests wiring only; completed games are high-variance samples.',
                   'last_api_error_category': next((r.get('error_category') for r in reversed(client.records)
                       if r.get('error_category')), None)}
        if args.evidence:
            summary.update(evidence_traces=wrapper.evidence_traces,
                           rubric_agreement={stage: dict(counts) for stage, counts in wrapper.alignment.items()},
                           rubric_note='Descriptive proxy agreement only, not model accuracy; yaku and defense are not graded.',
                           evidence_error=wrapper.evidence_error)
        emit(summary, output)
        return 0 if result_ok else 1


if __name__ == '__main__':
    sys.exit(main())
