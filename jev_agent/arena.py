"""Local paired block evaluation. Each block is two policies x four seats."""
import argparse
import json
import os
import statistics
import sys
from pathlib import Path

from .client import DecisionError, LiveClient, MockClient, choose
from .public import kind

HERE = Path(__file__).resolve().parent


def baseline(obs):
    legal = obs.legal_actions()
    if not legal:
        raise ValueError('empty legal actions')
    # Fixed, intentionally simple: accept wins, otherwise pass reactions,
    # otherwise discard the first physical tile offered by the engine.
    for typ in ('RON', 'TSUMO', 'PASS', 'DISCARD'):
        for a in legal:
            if kind(a) == typ:
                return a
    return legal[0]


def play(seed, target, policy, client, mode='4p-red-east', opponent='simple', step_limit=3000):
    from riichienv import RiichiEnv
    env = RiichiEnv(game_mode=mode, seed=seed)
    obs = env.reset(seed=seed)
    teacher = None
    if opponent == 'mortal':
        sys.path.insert(0, str(HERE.parent / 'training_v4'))
        from teacher import Teacher
        teacher = Teacher(device='cpu')
    wins = [0] * 4
    deal_ins = [0] * 4
    steps = 0
    while not env.done() and steps < step_limit:
        actions = {}
        other = {s: o for s, o in obs.items() if s != target}
        if teacher is not None:
            actions.update({s: pair[0] for s, pair in teacher.actions(env.mjai_log, other).items()})
        else:
            actions.update({s: baseline(o) for s, o in other.items()})
        if target in obs:
            actions[target] = choose(obs[target], client) if policy == 'candidate' else baseline(obs[target])
        if not actions:
            raise RuntimeError('no actions in unfinished game')
        before = len(env.mjai_log)
        obs = env.step(actions)
        for e in env.mjai_log[before:]:
            if e.get('type') == 'hora':
                winner, victim = int(e['actor']), int(e['target'])
                wins[winner] += 1
                if winner != victim:
                    deal_ins[victim] += 1
        steps += 1
        if sum(env.scores()) + 1000 * env.riichi_sticks != 100000:
            raise RuntimeError('score conservation failure')
    if not env.done():
        raise RuntimeError('step limit reached')
    scores = list(env.scores())
    # Tie-breaking by initial seat matches the engine convention; order is explicit.
    ranks = [1 + sum((scores[j], -j) > (scores[i], -i) for j in range(4) if j != i) for i in range(4)]
    return {'steps': steps, 'scores': scores, 'ranks': ranks, 'wins': wins, 'deal_ins': deal_ins}


def emit(row, output):
    line = json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True)
    print(line, flush=True)
    if output:
        output.write(line + '\n')
        output.flush()
        os.fsync(output.fileno())


def summary(rows, client):
    # Incomplete blocks are excluded from comparative statistics.
    completed = {(r['seed'], r['seat'], r['policy']): r for r in rows if r.get('status') == 'complete'}
    seeds = sorted({x[0] for x in completed})
    blocks = [s for s in seeds if all((s, seat, p) in completed for seat in range(4) for p in ('candidate', 'baseline'))]
    data = {}
    for policy in ('candidate', 'baseline'):
        rs = [completed[(s, seat, policy)] for s in blocks for seat in range(4)]
        if rs:
            data[policy] = {'games': len(rs), 'mean_rank': statistics.mean(r['ranks'][r['seat']] for r in rs),
                            'mean_score': statistics.mean(r['scores'][r['seat']] for r in rs),
                            'wins': sum(r['wins'][r['seat']] for r in rs),
                            'deal_ins': sum(r['deal_ins'][r['seat']] for r in rs)}
    return {'type': 'summary', 'complete_blocks': len(blocks), 'statistics': data,
            'calls': client.calls, 'errors': client.errors, 'api_records': client.records,
            'cost': None, 'cost_note': 'Unknown: no verified price or billing response.'}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--live', action='store_true', help='allow hosted API, maximum five HTTP attempts')
    mode.add_argument('--smoke', action='store_true', help='fast local mock block')
    p.add_argument('--blocks', type=int, default=1)
    p.add_argument('--seed', type=int, default=918700)
    p.add_argument('--game', choices=['east', 'half'], default='east')
    p.add_argument('--opponent', choices=['simple', 'mortal'], default='simple')
    p.add_argument('--max-calls', type=int, default=5, choices=range(1, 6))
    p.add_argument('--timeout', type=float, default=15)
    p.add_argument('--retries', type=int, default=1, choices=range(3))
    p.add_argument('--output', help='new JSONL file, relative to jev_agent directory')
    args = p.parse_args(argv)
    if args.blocks < 1 or args.blocks > 1000 or args.seed < 0 or not 0 < args.timeout <= 60:
        p.error('invalid blocks, seed or timeout')
    if args.smoke and (args.blocks != 1 or args.opponent != 'simple' or args.game != 'east'):
        p.error('--smoke uses one east block against simple opponents')
    output = None
    if args.output:
        path = (HERE / args.output).resolve()
        if not path.is_relative_to(HERE) or path == HERE:
            p.error('output must be inside jev_agent')
        output = path.open('x', encoding='utf-8')
    try:
        client = LiveClient(live=True, max_calls=args.max_calls, timeout=args.timeout, retries=args.retries) if args.live else MockClient()
        rows = []
        emit({'type': 'config', 'candidate': 'hosted Jev' if args.live else 'mock-first-choice',
              'opponents': args.opponent, 'game': args.game, 'seed_start': args.seed,
              'blocks': args.blocks, 'max_http_attempts': args.max_calls if args.live else 0}, output)
        for seed in range(args.seed, args.seed + args.blocks):
            for seat in range(4):
                for policy in ('candidate', 'baseline'):
                    row = {'type': 'game', 'seed': seed, 'seat': seat, 'policy': policy}
                    start_calls, start_errors = client.calls, client.errors
                    start_records = len(client.records)
                    try:
                        row.update(play(seed, seat, policy, client, f'4p-red-{args.game}', args.opponent))
                        row['status'] = 'complete'
                    except (DecisionError, RuntimeError, ValueError, ImportError, OSError) as exc:
                        row.update(status='incomplete', error_type=type(exc).__name__)
                        row['calls'], row['errors'] = client.calls-start_calls, client.errors-start_errors
                        row['api_records'] = client.records[start_records:]
                        emit(row, output)
                        emit(summary(rows, client), output)
                        return 1
                    row['calls'], row['errors'] = client.calls-start_calls, client.errors-start_errors
                    row['api_records'] = client.records[start_records:]
                    rows.append(row)
                    emit(row, output)
        emit(summary(rows, client), output)
        return 0
    except DecisionError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    finally:
        if output:
            output.close()


if __name__ == '__main__':
    sys.exit(main())
