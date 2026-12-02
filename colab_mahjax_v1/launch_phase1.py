"""Colab GPU launcher for Phase 1: State Audit + Zero-Base GRP + 5-Estimator SNR/GPU-sec Gate."""
from __future__ import annotations

import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

V1_DIR = Path(__file__).resolve().parent
OUT_DIR = V1_DIR / 'phase1_results'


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
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sess = f'mj-p1-{uuid.uuid4().hex[:8]}'
    allocated = False
    try:
        for r in range(1, 4):
            for g in ('T4', 'L4', 'A100'):
                res = run_colab(['new', '--session', sess, '--gpu', g], timeout=120, check=False)
                if res.returncode == 0:
                    allocated = True
                    print(f'[PHASE1] Allocated Colab {g} session: {sess}', flush=True)
                    break
            if allocated:
                break
            if r < 3:
                time.sleep(15)
        if not allocated:
            raise RuntimeError('Could not allocate Colab GPU (503).')

        run_colab(
            ['exec', '--session', sess, '--timeout', '300'],
            timeout=360,
            input_text=(
                'import os, subprocess, sys\n'
                'os.makedirs("/content/out", exist_ok=True)\n'
                'subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "mahjax", "optax"])\n'
                'print("Packages installed", flush=True)\n'
            ),
        )
        run_colab(['upload', '--session', sess, str(V1_DIR / 'mahjax_ppo_v1.py'), '/content/mahjax_ppo_v1.py'], timeout=120)
        run_colab(['upload', '--session', sess, str(V1_DIR / 'phase1_audit_and_snr.py'), '/content/phase1_audit_and_snr.py'], timeout=120)
        run_colab(['upload', '--session', sess, str(V1_DIR / 'run_ppo_v2_ppgae/mahjax_ppo_v1_params.pkl'), '/content/v2_ppgae_params.pkl'], timeout=120)

        exec_py = (
            'import os, subprocess\n'
            'env = os.environ.copy()\n'
            'env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"\n'
            'p = subprocess.Popen(["python3", "-u", "/content/phase1_audit_and_snr.py"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)\n'
            'for line in p.stdout:\n'
            '    print(line, end="", flush=True)\n'
            'rc = p.wait()\n'
            'if rc != 0:\n'
            '    raise RuntimeError(f"phase1_audit_and_snr.py exited with code {rc}")\n'
        )
        run_colab(['exec', '--session', sess, '--timeout', '1200'], timeout=1800, input_text=exec_py)
        run_colab(['download', '--session', sess, '/content/out/phase1_report.json', str(OUT_DIR / 'phase1_report.json')], timeout=120)
        print(f'[PHASE1] Downloaded report to {OUT_DIR / "phase1_report.json"}', flush=True)
    finally:
        if allocated:
            run_colab(['stop', '--session', sess], timeout=60, check=False)


if __name__ == '__main__':
    main()
