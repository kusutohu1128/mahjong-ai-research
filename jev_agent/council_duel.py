"""Run the council offline or with explicitly budgeted Decisions requests."""
import argparse
import math
import sys
from decimal import Decimal
from pathlib import Path

from .arena import HERE, emit
from .client import DecisionError
from .council import CouncilClient, CouncilMockClient, VERSION
from .duel import play
from .micro_duel import FirstDecisionCapture, FirstDecisionComplete, play_first_hand
from .council_transport import CouncilExtendedTimeoutClient
from .openai_decisions import MODEL
from .specialist_duel import stats, usage


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--one-decision', action='store_true')
    mode.add_argument('--one-hand', action='store_true')
    parser.add_argument('--no-reconciliation', action='store_true')
    parser.add_argument('--strict-roles', action='store_true', help='each expert optimizes its own narrow focus, not overall play')
    parser.add_argument('--rotate-ballots', action='store_true', help='independently rotate physical legal options to audit position effects')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--seat', type=int, choices=range(4), default=0)
    parser.add_argument('--max-calls', type=int)
    parser.add_argument('--max-input-tokens', type=int)
    parser.add_argument('--max-cost-usd', type=Decimal)
    parser.add_argument('--timeout', type=float, default=15.0)
    parser.add_argument('--invalid-answer-retries', type=int, choices=(0, 1, 2), default=2)
    parser.add_argument('--out', required=True, help='new JSONL basename under jev_agent/runs')
    args = parser.parse_args(argv)
    if (args.seed < 0 or not math.isfinite(args.timeout) or not 0 < args.timeout <= 15
        or (args.live and (args.max_calls is None or args.max_input_tokens is None or args.max_cost_usd is None
            or not 1 <= args.max_calls <= 12000 or not 1 <= args.max_input_tokens <= 25_000_000
            or not args.max_cost_usd.is_finite() or not Decimal(0) < args.max_cost_usd <= Decimal(3)))):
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
        emit({'type': 'config', 'mode': 'live' if args.live else 'mock', 'seed': args.seed,
              'seat': args.seat, 'one_decision': args.one_decision, 'one_hand': args.one_hand,
              'reconciliation': not args.no_reconciliation, 'strict_roles': args.strict_roles,
              'rotate_ballots': args.rotate_ballots, 'model': MODEL, 'version': VERSION,
              'opponent': 'mortal-v4-582500-cpu', 'max_calls': args.max_calls,
              'max_input_tokens': args.max_input_tokens,
              'max_cost_usd': str(args.max_cost_usd) if args.max_cost_usd is not None else None,
              'timeout_seconds_per_call': args.timeout, 'retries': 0,
              'invalid_answer_retries': args.invalid_answer_retries}, output)
        try:
            client = (CouncilExtendedTimeoutClient(live=True, max_calls=args.max_calls,
                      max_input_tokens=args.max_input_tokens, max_cost_usd=args.max_cost_usd,
                      timeout=args.timeout, retries=0, invalid_answer_retries=args.invalid_answer_retries)
                      if args.live else CouncilMockClient())
        except (DecisionError, ValueError):
            emit({'type': 'summary', 'status': 'incomplete', 'error': 'client_initialization_failed'}, output)
            return 1
        wrapper = CouncilClient(client, reconciliation=not args.no_reconciliation,
                                strict_roles=args.strict_roles, rotate_ballots=args.rotate_ballots)
        capture = FirstDecisionCapture(wrapper) if args.one_decision else None
        first = []
        row = {'type': 'game', 'seed': args.seed, 'seat': args.seat}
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
            row.update(status='stopped_after_decision', reason='one_decision_requested')
        except Exception:
            row.update(status='incomplete', error='game_or_decision_failed')
        row['first_action'] = capture.first_action if capture else (first[0] if first else None)
        emit(row, output)
        completed = row['status'] in ('complete', 'complete_hand', 'stopped_after_decision')
        n = wrapper.aggregate['completed']
        aggregate = dict(wrapper.aggregate)
        aggregate.update(mean_entropy_bits=wrapper.entropy_sum / n if n else None,
                         mean_unique_choices=wrapper.aggregate['unique_choices_sum'] / n if n else None,
                         mean_top2_margin=wrapper.aggregate['top2_margin_sum'] / n if n else None)
        emit({'type': 'summary', 'status': 'complete' if completed else 'incomplete',
              'game_status': row['status'], 'first_action': row['first_action'],
              'stage_requests': dict(wrapper.stage_counts), 'aggregate': aggregate,
              'first_decision_traces': wrapper.traces, 'evidence_error': wrapper.evidence_error,
              **stats(wrapper), **usage(client),
              'last_api_error_category': next((r.get('error_category') for r in reversed(client.records)
                                                if r.get('error_category')), None),
              'recovered_invalid_answers': getattr(client, 'recovered_invalid_answers', 0),
              'cost_note': 'Input estimate at $0.10/1M; reservation is not a guaranteed billed cap; failed usage may be unknown.',
              'interpretation': 'Categorical diagnoses are hypotheses, not model reasoning. Mock play is wiring only; hand results are not final rankings.'}, output)
        return 0 if completed else 1


if __name__ == '__main__':
    sys.exit(main())
