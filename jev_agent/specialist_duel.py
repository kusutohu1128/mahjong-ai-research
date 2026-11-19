"""Run sequential Luna specialists against three CPU Mortal V4 players."""
import argparse
import math
import statistics
import sys
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .arena import HERE, emit
from .client import DecisionError
from .duel import play
from .openai_decisions import MODEL, PRICE, OpenAIDecisionsClient
from .specialist import VERSION, SafeMockClient, SpecialistClient


def stats(wrapper, start=0):
    decisions = wrapper.decisions[start:]
    times = sorted(d['latency_ms'] for d in decisions)
    def percentile(p):
        return times[math.ceil(p * len(times)) - 1] if times else None
    return {'decisions': len(decisions), 'failed_decisions': sum(not d['success'] for d in decisions),
            'decision_latency_ms_p50': percentile(.5), 'decision_latency_ms_p95': percentile(.95),
            'decisions_over_1_5s': sum(t > 1500 for t in times)}


def usage(client):
    unknown = client.unknown_usage
    return {'requests': client.calls, 'http_attempts': 0 if client.mock else client.calls,
            'errors': client.errors, 'input_tokens': None if client.mock else client.input_tokens,
            'cached_tokens': None if client.mock or not client.records or any(
                r.get('cached_tokens') is None for r in client.records) else client.cached_tokens,
            'usage_unknown': unknown,
            'estimated_cost_usd': None if client.mock or unknown else float(PRICE * client.input_tokens)}


def summary(rows, wrapper, seed, seats):
    complete = [r for r in rows if r['status'] == 'complete']
    scores = [r['scores'][r['seat']] for r in complete]
    ranks = [r['ranks'][r['seat']] for r in complete]
    return {'type': 'summary', 'status': 'complete' if len(complete) == len(seats) else 'incomplete',
            'seed': seed, 'requested_seats': seats, 'games_complete': len(complete),
            'results': [{'seat': r['seat'], 'score': r['scores'][r['seat']],
                         'rank': r['ranks'][r['seat']], 'wins': r['wins'][r['seat']],
                         'deal_ins': r['deal_ins'][r['seat']]} for r in complete],
            'mean_score': statistics.mean(scores) if scores else None,
            'mean_rank': statistics.mean(ranks) if ranks else None,
            'wins': sum(r['wins'][r['seat']] for r in complete),
            'deal_ins': sum(r['deal_ins'][r['seat']] for r in complete),
            'stage_requests': dict(wrapper.stage_counts),
            'adviser_distribution': {k: dict(v) for k, v in wrapper.advisers.items()},
            'first_specialist_traces': wrapper.traces, **stats(wrapper), **usage(wrapper.client),
            'cost_note': 'Input tokens at $0.10/1M; estimate excludes premiums. Unknown usage is unpriced; reservation is not a guaranteed hard cap.',
            'interpretation': 'Completed games only; small samples have high variance. Advisers are independent judgments, not facts.'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--seed', type=int, default=918700)
    parser.add_argument('--seats', choices=('0', '1', '2', '3', '0,1,2,3'), default='0')
    parser.add_argument('--max-calls', type=int)
    parser.add_argument('--max-input-tokens', type=int)
    parser.add_argument('--max-cost-usd', type=Decimal)
    parser.add_argument('--out', required=True, help='new JSONL filename under jev_agent/runs')
    args = parser.parse_args(argv)
    try:
        if args.seed < 0:
            raise ValueError
        if args.live and (args.max_calls is None or args.max_input_tokens is None or args.max_cost_usd is None
                          or not 1 <= args.max_calls <= 1200 or not 1 <= args.max_input_tokens <= 2_000_000
                          or not args.max_cost_usd.is_finite() or not Decimal(0) < args.max_cost_usd <= Decimal('.25')):
            raise ValueError
    except (ValueError, InvalidOperation):
        parser.error('invalid seed or live caps; all three live caps are required')
    if Path(args.out).name != args.out or not args.out.endswith('.jsonl'):
        parser.error('--out must be a new JSONL filename under jev_agent/runs')
    seats = [int(s) for s in args.seats.split(',')]
    runs = HERE / 'runs'
    runs.mkdir(exist_ok=True)
    try:
        output = (runs / args.out).open('x', encoding='utf-8')
    except OSError:
        parser.error('cannot create output file; it must be new')
    with output:
        emit({'type': 'config', 'mode': 'live' if args.live else 'mock', 'seed': args.seed, 'seats': seats,
              'model': MODEL, 'prompt_version': VERSION, 'opponent': 'mortal-v4-582500-cpu',
              'game': '4p-red-east', 'max_calls': args.max_calls, 'max_input_tokens': args.max_input_tokens,
              'max_cost_usd': str(args.max_cost_usd) if args.max_cost_usd is not None else None,
              'timeout_seconds_per_call': 3, 'retries': 0,
              'advisers': 'Separate calls; each sees public state only and neither sees the other.'}, output)
        try:
            client = (OpenAIDecisionsClient(live=True, max_calls=args.max_calls,
                      max_input_tokens=args.max_input_tokens, max_cost_usd=args.max_cost_usd,
                      timeout=3.0, retries=0) if args.live else SafeMockClient())
        except (DecisionError, ValueError):
            emit({'type': 'summary', 'status': 'incomplete', 'error': 'client_initialization_failed'}, output)
            return 1
        wrapper = SpecialistClient(client)
        rows = []
        for seat in seats:
            row = {'type': 'game', 'seed': args.seed, 'seat': seat}
            start, calls = len(wrapper.decisions), client.calls
            first = []
            try:
                row.update(play(args.seed, seat, 'pure', wrapper, first))
                row['status'] = 'complete'
            except Exception:
                row.update(status='incomplete', error='game_or_decision_failed')
            row['first_decision'] = first[0] if first else None
            row['requests'] = client.calls - calls
            row.update(stats(wrapper, start))
            rows.append(row)
            emit(row, output)
            if row['status'] != 'complete':
                emit(summary(rows, wrapper, args.seed, seats), output)
                return 1
        emit(summary(rows, wrapper, args.seed, seats), output)
        return 0


if __name__ == '__main__':
    sys.exit(main())
