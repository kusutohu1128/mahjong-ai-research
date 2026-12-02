"""Colab GPU launcher for Step 2A: Mahjax Pure-JAX Self-Play PPO Prototype."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

V1_DIR = Path(__file__).resolve().parent


def run_colab(args_list: list[str], timeout: int = 300, input_text: str | None = None, check: bool = True):
    cmd = ['colab', '--auth', 'adc'] + args_list
    env = os.environ.copy()
    env['COLAB_CLI_ASSIGN_RETRIES'] = '0'
    env['COLAB_CLI_REQUEST_TIMEOUT'] = '300'
    print('$ ' + ' '.join(cmd), flush=True)
    try:
        res = subprocess.run(cmd, input=input_text, text=True, capture_output=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired as exc:
        out_s = exc.stdout.decode('utf-8', errors='replace') if isinstance(exc.stdout, bytes) else (exc.stdout or '')
        err_s = exc.stderr.decode('utf-8', errors='replace') if isinstance(exc.stderr, bytes) else (exc.stderr or '')
        if out_s:
            print(out_s, end='', flush=True)
        if err_s:
            print(err_s, end='', file=sys.stderr, flush=True)
        raise
    if res.stdout:
        print(res.stdout, end='', flush=True)
    if res.stderr:
        print(res.stderr, end='', file=sys.stderr, flush=True)
    if check and res.returncode != 0:
        raise RuntimeError(f'Command failed ({res.returncode}): {" ".join(cmd)}')
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--accel', type=str, default='auto', help='auto, T4, L4, A100, V6E1, V5E1')
    parser.add_argument('--out-name', type=str, default='run_ppo_v1')
    parser.add_argument('--num-envs', type=int, default=256)
    parser.add_argument('--rollout-len', type=int, default=128)
    parser.add_argument('--num-updates', type=int, default=300)
    parser.add_argument('--minibatch-size', type=int, default=1024)
    parser.add_argument('--eval-every', type=int, default=50)
    parser.add_argument('--eval-games', type=int, default=256)
    args = parser.parse_args()

    out_dir = V1_DIR / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    sess = f'mj-ppo-{uuid.uuid4().hex[:8]}'
    allocated = False
    is_tpu = args.accel.upper() in ('V6E1', 'V5E1')
    try:
        if args.accel.upper() == 'V6E1':
            targets = [('V6E1', True), ('V5E1', True)]
        elif args.accel != 'auto':
            targets = [(args.accel.upper(), is_tpu)]
        else:
            targets = [('T4', False), ('L4', False), ('A100', False)]
        for r in range(1, 3):
            for dev_name, use_tpu in targets:
                flag = '--tpu' if use_tpu else '--gpu'
                try:
                    res = run_colab(['new', '--session', sess, flag, dev_name], timeout=300, check=False)
                except subprocess.TimeoutExpired:
                    run_colab(['stop', '--session', sess], timeout=60, check=False)
                    continue
                if res.returncode == 0:
                    allocated = True
                    print(f'[MAHJAX_LAUNCH] Allocated Colab {dev_name} ({flag}) session: {sess}', flush=True)
                    break
            if allocated:
                break
            if r < 3:
                time.sleep(15)
        if not allocated:
            raise RuntimeError(f'Could not allocate Colab {args.accel} (503).')

        run_colab(
            ['exec', '--session', sess, '--timeout', '300'],
            timeout=360,
            input_text=(
                'import os, subprocess, sys\n'
                'os.makedirs("/content/out", exist_ok=True)\n'
                'subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "mahjax", "optax"])\n'
                'print("Packages installed (no kernel accelerator hold)", flush=True)\n'
            ),
        )
        run_colab(['upload', '--session', sess, str(V1_DIR / 'mahjax_ppo_v1.py'), '/content/mahjax_ppo_v1.py'], timeout=120)

        exec_py = (
            'import os, subprocess\n'
            'env = os.environ.copy()\n'
            'env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"\n'
            'p = subprocess.Popen([\n'
            '  "python3", "-u", "/content/mahjax_ppo_v1.py",\n'
            '  "--out-dir", "/content/out",\n'
            f'  "--num-envs", "{args.num_envs}",\n'
            f'  "--rollout-len", "{args.rollout_len}",\n'
            f'  "--num-updates", "{args.num_updates}",\n'
            f'  "--minibatch-size", "{args.minibatch_size}",\n'
            f'  "--eval-every", "{args.eval_every}",\n'
            f'  "--eval-games", "{args.eval_games}",\n'
            '], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)\n'
            'for line in p.stdout:\n'
            '    print(line, end="", flush=True)\n'
            'rc = p.wait()\n'
            'if rc != 0:\n'
            '    raise RuntimeError(f"mahjax_ppo_v1.py exited with code {rc}")\n'
        )
        run_colab(['exec', '--session', sess, '--timeout', '1800'], timeout=3600, input_text=exec_py)
        run_colab(['download', '--session', sess, '/content/out/mahjax_ppo_v1_report.json', str(out_dir / 'mahjax_ppo_v1_report.json')], timeout=120)
        run_colab(['download', '--session', sess, '/content/out/mahjax_ppo_v1_params.pkl', str(out_dir / 'mahjax_ppo_v1_params.pkl')], timeout=180)
        print(f'[MAHJAX_LAUNCH] Downloaded results to {out_dir}', flush=True)
    finally:
        if allocated:
            run_colab(['stop', '--session', sess], timeout=60, check=False)


if __name__ == '__main__':
    main()
