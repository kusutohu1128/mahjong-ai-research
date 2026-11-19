"""Run a pure Jev-contract Decisions player against three CPU Mortal V4 players."""
import argparse
import math
import statistics
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .arena import HERE, emit
from .client import DecisionError
from .duel import PROMPT_VERSION, play
from .openai_decisions import MODEL, PRICE, MockDecisionsClient, OpenAIDecisionsClient


def metrics(client, records, calls, errors, tokens):
    latencies = sorted(r['latency_ms'] for r in records if r.get('latency_ms') is not None)
    percentile = lambda p: latencies[math.ceil(p * len(latencies)) - 1] if latencies else None
    unknown = not client.mock and client.unknown_usage
    cache_known = bool(records) and all(r.get('cached_tokens') is not None for r in records)
    return {'calls': calls, 'http_attempts': 0 if client.mock else calls, 'errors': errors,
            'input_tokens': None if client.mock else tokens,
            'cached_tokens': sum(r['cached_tokens'] for r in records) if cache_known else None,
            'usage_unknown': unknown,
            'estimated_cost_usd': None if client.mock or unknown else float(PRICE * tokens),
            'latency_ms_p50': percentile(.5), 'latency_ms_p95': percentile(.95),
            'over_1_5s': sum(bool(r.get('over_1_5s')) for r in records)}


def summary(rows, client, seed, seats):
    completed = [r for r in rows if r['status'] == 'complete']
    result = {'type': 'summary', 'status': 'complete' if len(completed) == len(seats) else 'incomplete',
              'seed': seed, 'requested_seats': seats,
              'results_by_seed_seat': [{'seed': r['seed'], 'seat': r['seat'],
                  'score': r['scores'][r['seat']], 'rank': r['ranks'][r['seat']],
                  'wins': r['wins'][r['seat']], 'deal_ins': r['deal_ins'][r['seat']]} for r in completed],
              'games_complete': len(completed),
              'mean_score': statistics.mean(r['scores'][r['seat']] for r in completed) if completed else None,
              'mean_rank': statistics.mean(r['ranks'][r['seat']] for r in completed) if completed else None,
              'cost_note': 'All input estimated at $0.10 per million; regional and long-context premiums excluded. '
                           'Reservation is an estimate, not a guaranteed hard cap; unknown usage is unpriced.',
              'interpretation': 'Small sample; high variance; no playing-strength conclusion.'}
    result.update(metrics(client, client.records, client.calls, client.errors, client.input_tokens))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--seats', choices=('0', '1', '2', '3', '1,2,3', '0,1,2,3'), default='0')
    parser.add_argument('--seed', type=int, default=918700)
    parser.add_argument('--max-calls', type=int)
    parser.add_argument('--max-input-tokens', type=int)
    parser.add_argument('--max-cost-usd', type=Decimal)
    parser.add_argument('--timeout', type=float, default=3.0)
    parser.add_argument('--retries', type=int, choices=(0,), default=0)
    parser.add_argument('--out', required=True, help='new JSONL filename under jev_agent/runs')
    args = parser.parse_args(argv)
    try:
        if args.seed < 0 or not math.isfinite(args.timeout) or not 0 < args.timeout <= 5.0:
            raise ValueError
        if args.live and (args.max_calls is None or args.max_input_tokens is None or args.max_cost_usd is None
                or not 1 <= args.max_calls <= 1200 or not 1 <= args.max_input_tokens <= 2_000_000
                or not args.max_cost_usd.is_finite() or not Decimal(0) < args.max_cost_usd <= Decimal('.25')):
            raise ValueError
    except (ValueError, InvalidOperation):
        parser.error('invalid seed, timeout, or live caps; all three live caps are required')
    if Path(args.out).name != args.out or args.out in ('', '.', '..') or not args.out.endswith('.jsonl'):
        parser.error('--out must be a new JSONL filename under jev_agent/runs')
    seats = [int(s) for s in args.seats.split(',')]
    runs = HERE / 'runs'
    runs.mkdir(exist_ok=True)
    try:
        output = (runs / args.out).open('x', encoding='utf-8')
    except OSError:
        parser.error('cannot create output file; it must be new')
    with output:
        mode = 'live' if args.live else 'mock'
        emit({'type': 'config', 'mode': mode, 'seed': args.seed, 'seats': seats, 'variant': 'pure',
              'prompt_version': PROMPT_VERSION, 'model': MODEL, 'opponent': 'mortal-v4-582500-cpu',
              'game': '4p-red-east', 'max_calls': args.max_calls, 'max_input_tokens': args.max_input_tokens,
              'max_cost_usd': str(args.max_cost_usd) if args.max_cost_usd is not None else None,
              'timeout': args.timeout, 'retries': args.retries}, output)
        try:
            client = (OpenAIDecisionsClient(live=True, max_calls=args.max_calls, max_input_tokens=args.max_input_tokens,
                      max_cost_usd=args.max_cost_usd, timeout=args.timeout, retries=args.retries)
                      if args.live else MockDecisionsClient())
        except (DecisionError, ValueError):
            emit({'type': 'summary', 'status': 'incomplete', 'error': 'client_initialization_failed'}, output)
            return 1
        rows = []
        for seat in seats:
            row = {'type': 'game', 'seed': args.seed, 'seat': seat, 'variant': 'pure'}
            calls, errors, tokens, offset = client.calls, client.errors, client.input_tokens, len(client.records)
            first = []
            try:
                row.update(play(args.seed, seat, 'pure', client, first))
                row['status'] = 'complete'
            except Exception:
                row.update(status='incomplete', error='game_or_decision_failed')
            row['first_decision'] = first[0] if first else None
            row.update(metrics(client, client.records[offset:], client.calls - calls,
                               client.errors - errors, client.input_tokens - tokens))
            rows.append(row)
            emit(row, output)
            if row['status'] != 'complete':
                emit(summary(rows, client, args.seed, seats), output)
                return 1
        emit(summary(rows, client, args.seed, seats), output)
        return 0


if __name__ == '__main__':
    sys.exit(main())
