"""Demonstrate a single decision using a mock unless --live is specified."""
import argparse
import json
import sys
from .client import DecisionError, LiveClient, MockClient, choose
from .public import choices, kind, tile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--live', action='store_true')
    p.add_argument('--max-calls', type=int, default=5, choices=range(1, 6))
    p.add_argument('--timeout', type=float, default=15)
    args = p.parse_args()
    client = None
    try:
        from riichienv import RiichiEnv
        env = RiichiEnv(game_mode='4p-red-east', seed=42)
        obs = next(iter(env.reset(seed=42).values()))
        client = LiveClient(live=True, max_calls=args.max_calls, timeout=args.timeout) if args.live else MockClient()
        action = choose(obs, client)
        print(json.dumps({'mode': 'live' if args.live else 'mock', 'action': kind(action), 'tile': tile(action.tile), 'calls': client.calls, 'errors': client.errors, 'api_records': client.records}, ensure_ascii=False))
        return 0
    except (DecisionError, ValueError, ImportError) as exc:
        result = {'status': 'incomplete', 'error_type': type(exc).__name__, 'error': str(exc)}
        if client is not None:
            result.update(calls=client.calls, errors=client.errors, api_records=client.records)
        print(json.dumps(result), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
