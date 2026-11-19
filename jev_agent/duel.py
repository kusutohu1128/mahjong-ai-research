"""Paired Jev instruction experiment against three CPU Mortal V4 opponents."""
import argparse
import json
import math
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .arena import HERE, emit
from .client import DecisionError, MockClient, _dotenv_key
from .public import choices, request_body

PROMPT_VERSION = 'jev-duel-instructions-v1'
NEUTRAL = ('Choose the strongest legal action for this riichi mahjong position. Tile suffix r means red five. '
           'After RIICHI choose a discard at the next decision. Pick one option.')
GUIDANCE = (' Consider honors and the current round and seat winds, including which winds are value tiles for your seat. '
            'A guest wind may have less flexibility than an isolated suited tile that can improve, but honors can also '
            'have defensive value. Dragons, seat wind and round wind can provide yaku. Consider hand value, defense, '
            'and dora in context; never follow a rigid rule to always discard honors.')
PRICE = Decimal('0.042') / Decimal(1000000)
PRICE_SOURCE = 'https://help.typesafe.ai/articles/5187202169-how-much-does-jev-cost'
DECISION_LIMIT = 1.5
VARIANTS = ('pure', 'instructed')


def body_for(obs, options, variant, model='jev-1.14.0'):
    if variant not in VARIANTS:
        raise ValueError('unknown variant')
    body = request_body(obs, options)
    body['model'] = model
    body['questions']['action']['instructions'] = NEUTRAL + (GUIDANCE if variant == 'instructed' else '')
    return body


class BudgetClient:
    """Duel-only client. Missing usage makes the run stop; retries cannot hide it."""
    def __init__(self, *, max_calls, max_input_tokens, max_cost_usd, timeout, retries, model):
        if (not 1 <= max_calls <= 1200 or not 1 <= max_input_tokens <= 2000000
                or not Decimal(0) < max_cost_usd <= Decimal('0.10')
                or not 0 < timeout <= 60 or not 0 <= retries <= 2
                or model not in ('jev-1.14.0', 'jev-latest')):
            raise ValueError('invalid live limits')
        self.key = next((v for n in ('TYPESAFE_API_KEY', 'JEV_API_KEY')
                         if (v := os.environ.get(n)) and v.strip()), None)
        if not self.key:
            self.key = _dotenv_key(os.environ.get('JEV_ENV_FILE') or Path.home() / 'repos/decision-model-lab/.env.local')
        if not self.key:
            raise DecisionError('API credential is required')
        self.max_calls, self.max_input_tokens, self.max_cost = max_calls, max_input_tokens, max_cost_usd
        self.timeout, self.retries, self.model = timeout, retries, model
        self.calls = self.errors = self.input_tokens = 0
        self.unknown_usage = False
        self.records = []
        self.resolved_model = None

    def decide(self, body):
        if body.get('model') != self.model:
            raise DecisionError('model mismatch')
        data = json.dumps(body, ensure_ascii=False).encode('utf-8')
        # A deliberately generous estimate, not a provider-guaranteed token bound.
        reserve = 4 * len(data) + 4096
        if (self.unknown_usage or self.calls >= self.max_calls
                or self.input_tokens + reserve > self.max_input_tokens
                or PRICE * (self.input_tokens + reserve) > self.max_cost):
            raise DecisionError('live budget exhausted or usage unknown')
        self.calls += 1
        start = time.monotonic()
        record = {'latency_ms': None, 'input_tokens': None, 'over_1_5s': False}
        try:
            req = urllib.request.Request('https://api.typesafe.ai/v1/systemone', data=data,
                    headers={'Authorization': 'Bearer ' + self.key, 'Content-Type': 'application/json'}, method='POST')
            with urllib.request.urlopen(req, timeout=min(self.timeout, DECISION_LIMIT)) as response:
                raw = response.read(1024 * 1024 + 1)
            if len(raw) > 1024 * 1024:
                raise DecisionError('invalid response')
            result = json.loads(raw)
            usage = result.get('usage')
            tokens = usage.get('input_tokens') if isinstance(usage, dict) else None
            if not isinstance(tokens, int) or isinstance(tokens, bool) or tokens < 0:
                raise DecisionError('usage unavailable')
            record['input_tokens'] = tokens
            self.input_tokens += tokens
            if tokens > reserve or self.input_tokens > self.max_input_tokens or PRICE * self.input_tokens > self.max_cost:
                raise DecisionError('usage exceeded reservation or budget')
            model = result.get('model')
            if (not isinstance(model, str) or not model or self.key in model
                    or (self.model != 'jev-latest' and model != self.model)
                    or (self.resolved_model is not None and model != self.resolved_model)):
                raise DecisionError('returned model mismatch')
            self.resolved_model = model
            answer = result['answers']['action']
            selected = answer['choice']
            if answer['type'] != 'choice' or not isinstance(selected, str) or selected not in body['questions']['action']['criteria']:
                raise DecisionError('invalid choice')
            if time.monotonic() - start > DECISION_LIMIT:
                raise DecisionError('decision time exceeded')
            return selected
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError, TypeError, AttributeError, DecisionError):
            self.errors += 1
            record['error'] = 'decision_failed'
            if record['input_tokens'] is None:
                self.unknown_usage = True
            raise DecisionError('hosted decision failed; run stopped') from None
        finally:
            record['latency_ms'] = round((time.monotonic() - start) * 1000, 2)
            record['over_1_5s'] = record['latency_ms'] > 1500
            self.records.append(record)


def select(obs, client, variant, first):
    options = choices(obs)
    # Some RiichiEnv observations contain only the events since the previous
    # observation. The opt-in evidence policy must also observe forced actions
    # to maintain its own public-event ledger. Old policies have no hook.
    observer = getattr(client, 'observe', None)
    if callable(observer):
        observer(obs)
    if len(options) == 1:
        index = 0
    else:
        body = body_for(obs, options, variant, getattr(client, 'model', 'jev-1.14.0'))
        selected = client.decide(body)
        mapping = {f'a{i}': i for i in range(len(options))}
        if not isinstance(selected, str) or selected not in mapping:
            raise DecisionError('invalid choice')
        index = mapping[selected]
    if not first:
        first.append(options[index][0])
    return options[index][1]


def play(seed, seat, variant, client, first, step_limit=3000):
    from riichienv import RiichiEnv
    sys.path.insert(0, str(HERE.parent / 'training_v4'))
    from teacher import Teacher
    teacher = Teacher(device='cpu')  # new teacher and bots for every game
    env = RiichiEnv(game_mode='4p-red-east', seed=seed)
    observations = env.reset(seed=seed)
    wins, deal_ins = [0] * 4, [0] * 4
    steps = 0
    while not env.done() and steps < step_limit:
        others = {s: o for s, o in observations.items() if s != seat}
        actions = {s: pair[0] for s, pair in teacher.actions(env.mjai_log, others).items()}
        if seat in observations:
            actions[seat] = select(observations[seat], client, variant, first)
        if not actions:
            raise RuntimeError('no actions')
        before = len(env.mjai_log)
        observations = env.step(actions)
        for event in env.mjai_log[before:]:
            if event.get('type') == 'hora':
                winner, victim = int(event['actor']), int(event['target'])
                wins[winner] += 1
                if winner != victim:
                    deal_ins[victim] += 1
        steps += 1
        if sum(env.scores()) + 1000 * env.riichi_sticks != 100000:
            raise RuntimeError('score conservation failure')
    if not env.done():
        raise RuntimeError('step limit reached')
    scores = list(env.scores())
    ranks = [1 + sum((scores[j], -j) > (scores[i], -i) for j in range(4) if j != i) for i in range(4)]
    return {'steps': steps, 'scores': scores, 'ranks': ranks, 'wins': wins, 'deal_ins': deal_ins}


def metrics(client, records, calls, errors, tokens):
    mock = isinstance(client, MockClient)
    latencies = sorted(r['latency_ms'] for r in records if not mock and r.get('latency_ms') is not None)
    def percentile(p):
        return latencies[math.ceil(p * len(latencies)) - 1] if latencies else None
    return {'calls': calls, 'http_attempts': 0 if mock else calls, 'errors': errors,
            'input_tokens': None if mock else tokens,
            'latency_ms_p50': percentile(.50), 'latency_ms_p95': percentile(.95),
            'over_1_5s': sum(bool(r.get('over_1_5s')) for r in records),
            'slow_decisions_ms': [r['latency_ms'] for r in records if r.get('over_1_5s')]}


def summary(rows, client, seats, mode):
    complete = {(r['seat'], r['variant']): r for r in rows if r['status'] == 'complete'}
    pairs = [s for s in seats if all((s, v) in complete for v in VARIANTS)]
    aggregates = {}
    for v in VARIANTS:
        rs = [complete[(s, v)] for s in pairs]
        if rs:
            aggregates[v] = {'games': len(rs), 'mean_score': statistics.mean(r['scores'][r['seat']] for r in rs),
                             'mean_rank': statistics.mean(r['ranks'][r['seat']] for r in rs),
                             'wins': sum(r['wins'][r['seat']] for r in rs),
                             'deal_ins': sum(r['deal_ins'][r['seat']] for r in rs)}
    tokens = getattr(client, 'input_tokens', 0)
    unknown = getattr(client, 'unknown_usage', False)
    return {'type': 'summary', 'status': 'complete' if len(pairs) == len(seats) else 'incomplete',
            'paired_seats': pairs, 'variants': aggregates,
            'paired_results': [{'seat': s, **{v: {'score': complete[(s, v)]['scores'][s],
                                                   'rank': complete[(s, v)]['ranks'][s]} for v in VARIANTS}} for s in pairs],
            **metrics(client, client.records, client.calls, client.errors, tokens),
            'resolved_model': getattr(client, 'resolved_model', None),
            'usage_unknown': unknown, 'estimated_cost_usd': None if unknown or mode == 'mock' else float(PRICE * tokens),
            'cost_note': 'List-price estimate, not billed amount; failed requests can have unknown usage.',
            'interpretation': 'Small paired sample; high variance; no playing-strength conclusion.'}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--live', action='store_true')
    p.add_argument('--seats', default='0', help='comma-separated seats; use 0,1,2,3 for full block')
    p.add_argument('--seed', type=int, default=918700)
    p.add_argument('--max-calls', type=int)
    p.add_argument('--max-input-tokens', type=int)
    p.add_argument('--max-cost-usd', type=Decimal)
    p.add_argument('--timeout', type=float, default=1.5)
    p.add_argument('--retries', type=int, default=0)
    p.add_argument('--model', choices=('jev-1.14.0', 'jev-latest'), default='jev-1.14.0')
    p.add_argument('--out', required=True, help='new filename under jev_agent/runs')
    args = p.parse_args(argv)
    try:
        seats = [int(x) for x in args.seats.split(',')]
        if not seats or len(set(seats)) != len(seats) or any(s not in range(4) for s in seats) or args.seed < 0:
            raise ValueError
        if not math.isfinite(args.timeout) or not 0 < args.timeout <= 60 or not 0 <= args.retries <= 2:
            raise ValueError
        if args.live and (args.max_calls is None or args.max_input_tokens is None or args.max_cost_usd is None):
            raise ValueError
        if args.live and (not args.max_cost_usd.is_finite() or not 1 <= args.max_calls <= 1200
                          or not 1 <= args.max_input_tokens <= 2000000 or not Decimal(0) < args.max_cost_usd <= Decimal('.10')):
            raise ValueError
    except (ValueError, InvalidOperation):
        p.error('invalid seats, seed, timeout or live caps; all three live caps are required')
    runs = HERE / 'runs'
    runs.mkdir(exist_ok=True)
    path = (runs / args.out).resolve()
    if not path.is_relative_to(runs.resolve()) or path == runs.resolve():
        p.error('--out must be a new file under jev_agent/runs')
    try:
        output = path.open('x', encoding='utf-8')
    except OSError:
        p.error('cannot create output file; it must be new')
    with output:
        mode = 'live' if args.live else 'mock'
        emit({'type': 'config', 'mode': mode, 'seed': args.seed, 'seats': seats, 'variants': VARIANTS,
              'prompt_version': PROMPT_VERSION, 'model': args.model if args.live else 'mock-first-choice',
              'opponent': 'mortal-v4-582500-cpu', 'game': '4p-red-east', 'decision_limit_ms': 1500,
              'max_calls': args.max_calls, 'max_input_tokens': args.max_input_tokens,
              'max_cost_usd': str(args.max_cost_usd) if args.max_cost_usd is not None else None,
              'timeout': args.timeout, 'retries': args.retries, 'price_source': PRICE_SOURCE}, output)
        try:
            client = BudgetClient(max_calls=args.max_calls, max_input_tokens=args.max_input_tokens,
                                  max_cost_usd=args.max_cost_usd, timeout=args.timeout,
                                  retries=args.retries, model=args.model) if args.live else MockClient()
        except (DecisionError, ValueError):
            emit({'type': 'summary', 'status': 'incomplete', 'error': 'client_initialization_failed'}, output)
            return 1
        rows = []
        for seat in seats:
            for variant in VARIANTS:
                row = {'type': 'game', 'seed': args.seed, 'seat': seat, 'variant': variant}
                calls, errors, tokens, offset = client.calls, client.errors, getattr(client, 'input_tokens', 0), len(client.records)
                first = []
                try:
                    row.update(play(args.seed, seat, variant, client, first))
                    row['status'] = 'complete'
                except Exception:
                    row.update(status='incomplete', error='game_or_decision_failed')
                row['first_decision'] = first[0] if first else None
                row.update(metrics(client, client.records[offset:], client.calls-calls, client.errors-errors,
                                   getattr(client, 'input_tokens', 0)-tokens))
                row['usage_unknown'] = getattr(client, 'unknown_usage', False)
                row['estimated_cost_usd'] = (None if mode == 'mock' or row['usage_unknown']
                                             else float(PRICE * row['input_tokens']))
                rows.append(row)
                emit(row, output)
                if row['status'] != 'complete':
                    emit(summary(rows, client, seats, mode), output)
                    return 1
        emit(summary(rows, client, seats, mode), output)
        return 0


if __name__ == '__main__':
    sys.exit(main())
