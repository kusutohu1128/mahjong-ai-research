"""Repository-owned deterministic template catalog for Mahjong Research OS (shell=false)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, Tuple

ROOT = Path(__file__).resolve().parent.parent
VENV_PY = str(ROOT / '.venv/bin/python')
SEARCH_DIR = ROOT / 'colab_search_v1'


def run_template(
    template_id: str,
    params: dict,
    attempt_dir: Path,
    parent_results: Dict[str, dict],
) -> Tuple[str, str, dict]:
    """Execute a registered template.

    Returns:
        (status_hint, reason_code, metrics_dict)
        status_hint is 'OK' if measurement succeeded (engine will apply scientific verdict rules),
        or 'INVALID' if infrastructure/measurement failed (never treated as scientific FAIL).
    """
    log_path = attempt_dir / 'stdout.log'

    if template_id == 'local-unit-verify':
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = ''  # strictly zero local GPU load
        cmd = [VENV_PY, str(SEARCH_DIR / 'test_search_unit.py')]
        proc = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=180)
        log_path.write_text(proc.stdout + '\n--- STDERR ---\n' + proc.stderr)
        if proc.returncode != 0:
            return 'INVALID', 'unit_test_failed', {'returncode': proc.returncode}
        passed = '[ALL TESTS PASSED]' in proc.stdout
        return 'OK', 'verified', {'unit_tests_passed': 1.0 if passed else 0.0}

    elif template_id == 'colab-search-eval':
        import uuid
        out_json = attempt_dir / 'search_result.json'
        sess_name = f"mj-{uuid.uuid4().hex[:8]}"
        cmd = [
            sys.executable,
            str(SEARCH_DIR / 'launch_colab_search.py'),
            '--session', sess_name,
            '--gpu', str(params.get('gpu', 'auto')),
            '--blocks', str(int(params['blocks'])),
            '--seed-start', str(int(params['seed_start'])),
            '--payoff-mode', str(params.get('payoff_mode', 'linear')),
            '--margin', str(float(params.get('margin', 0.25))),
            '--max-candidates', str(int(params.get('max_candidates', 2))),
            '--num-dets', str(int(params.get('num_dets', 16))),
            '--prior-weight', str(float(params.get('prior_weight', 0.2))),
            '--out-json', str(out_json),
        ]
        env = os.environ.copy()
        env['COLAB_CLI_ASSIGN_RETRIES'] = '0'
        timeout_sec = int(params.get('timeout_sec', 5400))
        try:
            proc = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=timeout_sec)
        except subprocess.TimeoutExpired as exc:
            out_s = exc.stdout.decode('utf-8', errors='replace') if isinstance(exc.stdout, bytes) else (exc.stdout or '')
            err_s = exc.stderr.decode('utf-8', errors='replace') if isinstance(exc.stderr, bytes) else (exc.stderr or '')
            log_path.write_text(out_s + '\n--- STDERR ---\n' + err_s + f'\n[TIMEOUT after {timeout_sec}s]\n')
            subprocess.run(['colab', '--auth', 'adc', 'stop', '--session', sess_name], capture_output=True, timeout=60)
            return 'INVALID', 'colab_timeout', {'timeout_sec': float(timeout_sec)}
        combined = proc.stdout + '\n--- STDERR ---\n' + proc.stderr
        log_path.write_text(combined)
        if proc.returncode != 0 or not out_json.exists():
            if 'Service Unavailable' in combined or 'Could not allocate any Colab GPU' in combined or 'TooManyAssignmentsError' in combined:
                return 'INVALID', 'colab_gpu_503', {'returncode': proc.returncode}
            return 'INVALID', 'colab_exec_error', {'returncode': proc.returncode}
        data = json.loads(out_json.read_text())
        st = data['stats']
        lat = data['latency_ms']
        sm = data['search_metrics']
        metrics = {
            'blocks': float(st['blocks']),
            'mean_rank': float(st['mean_rank']),
            'rank_delta': float(st['rank_delta']),
            'rank_ci95_lo': float(st['rank_ci95'][0]),
            'rank_ci95_hi': float(st['rank_ci95'][1]),
            'p_two_sided': float(st['p_two_sided']),
            'mean_tenhou_pt': float(st['mean_tenhou_pt']),
            'tenhou_pt_ci95_lo': float(st['tenhou_pt_ci95'][0]),
            'tenhou_pt_ci95_hi': float(st['tenhou_pt_ci95'][1]),
            'trigger_rate': float(sm['trigger_rate']),
            'change_rate': float(sm['change_rate_when_triggered']),
            'latency_p99_ms': float(lat['p99']),
        }
        return 'OK', 'measured', metrics

    elif template_id == 'aggregate-search-shards':
        import numpy as np
        shard_ids = params.get('shards', [])
        all_block_ranks = []
        all_block_pts = []
        total_rankings = [0, 0, 0, 0]
        total_decisions = 0
        total_triggers = 0
        total_changes = 0
        for sid in shard_ids:
            if sid not in parent_results:
                return 'INVALID', f'missing_shard:{sid}', {}
            adir = Path(parent_results[sid]['attempt_dir'])
            sr_path = adir / 'search_result.json'
            if not sr_path.exists():
                return 'INVALID', f'missing_search_result:{sid}', {}
            sr = json.loads(sr_path.read_text())
            all_block_ranks.extend(sr['block_ranks'])
            all_block_pts.extend(sr['block_pts'])
            for i in range(4):
                total_rankings[i] += int(sr['rankings'][i])
            sm = sr['search_metrics']
            total_decisions += int(sm['total_decisions'])
            total_triggers += int(sm['search_triggers'])
            total_changes += int(sm['action_changes'])

        br_arr = np.asarray(all_block_ranks, dtype=np.float64)
        bp_arr = np.asarray(all_block_pts, dtype=np.float64)
        n = len(br_arr)
        rng = np.random.default_rng(2026120102)
        idx = rng.integers(0, n, size=(10000, n))
        boot_r = br_arr[idx].mean(axis=1)
        boot_p = bp_arr[idx].mean(axis=1)
        p_ge = float((boot_r >= 2.5).mean())
        p_le = float((boot_r <= 2.5).mean())
        p_two = min(1.0, 2.0 * min(p_ge, p_le))

        agg = {
            'shards': shard_ids,
            'blocks': int(n),
            'hanchans': int(n * 4),
            'rankings': total_rankings,
            'mean_rank': float(br_arr.mean()),
            'rank_delta': float(br_arr.mean() - 2.5),
            'rank_ci95': [float(np.quantile(boot_r, 0.025)), float(np.quantile(boot_r, 0.975))],
            'p_two_sided': p_two,
            'mean_tenhou_pt': float(bp_arr.mean()),
            'tenhou_pt_ci95': [float(np.quantile(boot_p, 0.025)), float(np.quantile(boot_p, 0.975))],
            'trigger_rate': round(total_triggers / max(1, total_decisions), 4),
            'change_rate': round(total_changes / max(1, total_triggers), 4),
        }
        (attempt_dir / 'aggregated_result.json').write_text(json.dumps(agg, indent=2))
        log_path.write_text(json.dumps(agg, indent=2) + '\n')
        return 'OK', 'aggregated', {
            'blocks': float(agg['blocks']),
            'hanchans': float(agg['hanchans']),
            'mean_rank': agg['mean_rank'],
            'rank_delta': agg['rank_delta'],
            'rank_ci95_lo': agg['rank_ci95'][0],
            'rank_ci95_hi': agg['rank_ci95'][1],
            'p_two_sided': agg['p_two_sided'],
            'mean_tenhou_pt': agg['mean_tenhou_pt'],
            'tenhou_pt_ci95_lo': agg['tenhou_pt_ci95'][0],
            'tenhou_pt_ci95_hi': agg['tenhou_pt_ci95'][1],
            'trigger_rate': float(agg['trigger_rate']),
            'change_rate': float(agg['change_rate']),
        }

    elif template_id == 'oracle-rl-unit-verify':
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = ''
        cmd = [VENV_PY, str(ROOT / 'colab_oracle_rl_v3/test_oracle_rl_unit.py')]
        proc = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=180)
        log_path.write_text(proc.stdout + '\n--- STDERR ---\n' + proc.stderr)
        if proc.returncode != 0:
            return 'INVALID', 'unit_test_failed', {'returncode': float(proc.returncode)}
        passed = '[ALL TESTS PASSED]' in proc.stdout
        return 'OK', 'verified', {'unit_tests_passed': 1.0 if passed else 0.0}

    elif template_id == 'colab-oracle-rl-train':
        import uuid
        sess_name = f"mj-rl-{uuid.uuid4().hex[:8]}"
        cmd = [
            sys.executable,
            str(ROOT / 'colab_oracle_rl_v3/launch_colab_oracle_rl.py'),
            '--mode', 'train',
            '--session', sess_name,
            '--gpu', str(params.get('gpu', 'auto')),
            '--out-dir', str(attempt_dir),
            '--rounds', str(int(params.get('rounds', 6))),
            '--blocks-per-round', str(int(params.get('blocks_per_round', 96))),
            '--dev-blocks', str(int(params.get('dev_blocks', 64))),
            '--split-idx', str(int(params.get('split_idx', 35))),
            '--explore-temp', str(float(params.get('explore_temp', 0.08))),
            '--policy-temp', str(float(params.get('policy_temp', 0.15))),
            '--awr-tau', str(float(params.get('awr_tau', 1.5))),
            '--kl-beta', str(float(params.get('kl_beta', 0.8))),
            '--lr', str(float(params.get('lr', 2e-5))),
            '--epochs-per-round', str(int(params.get('epochs_per_round', 3))),
            '--payoff-mode', str(params.get('payoff_mode', 'linear')),
            '--seed-start', str(int(params.get('seed_start', 400000))),
        ]
        init_from_node = params.get('init_from_node')
        if init_from_node:
            if init_from_node not in parent_results:
                return 'INVALID', f'missing_init_node:{init_from_node}', {}
            prev_dir = Path(parent_results[init_from_node]['attempt_dir'])
            prev_ckpt = prev_dir / str(params.get('init_ckpt_name', 'final_model.pth'))
            prev_critic = prev_dir / 'oracle_critic.pth'
            if not prev_ckpt.exists():
                return 'INVALID', f'missing_init_ckpt:{prev_ckpt}', {}
            cmd += ['--init-ckpt', str(prev_ckpt)]
            if prev_critic.exists():
                cmd += ['--init-critic-ckpt', str(prev_critic)]
        env = os.environ.copy()
        env['COLAB_CLI_ASSIGN_RETRIES'] = '0'
        timeout_sec = int(params.get('timeout_sec', 5400))
        try:
            proc = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=timeout_sec)
        except subprocess.TimeoutExpired as exc:
            out_s = exc.stdout.decode('utf-8', errors='replace') if isinstance(exc.stdout, bytes) else (exc.stdout or '')
            err_s = exc.stderr.decode('utf-8', errors='replace') if isinstance(exc.stderr, bytes) else (exc.stderr or '')
            log_path.write_text(out_s + '\n--- STDERR ---\n' + err_s + f'\n[TIMEOUT after {timeout_sec}s]\n')
            subprocess.run(['colab', '--auth', 'adc', 'stop', '--session', sess_name], capture_output=True, timeout=60)
            return 'INVALID', 'colab_timeout', {'timeout_sec': float(timeout_sec)}
        combined = proc.stdout + '\n--- STDERR ---\n' + proc.stderr
        log_path.write_text(combined)
        rep_path = attempt_dir / 'train_report.json'
        if proc.returncode != 0 or not rep_path.exists():
            if 'Service Unavailable' in combined or 'Could not allocate any Colab GPU' in combined or 'TooManyAssignmentsError' in combined:
                return 'INVALID', 'colab_gpu_503', {'returncode': float(proc.returncode)}
            return 'INVALID', 'colab_exec_error', {'returncode': float(proc.returncode)}
        rep = json.loads(rep_path.read_text())
        return 'OK', 'trained', {
            'best_dev_mean_rank': float(rep['best_dev_mean_rank']),
            'best_dev_tenhou_pt': float(rep.get('best_dev_tenhou_pt', 0.0)),
            'final_dev_mean_rank': float(rep['final_dev_mean_rank']),
            'final_dev_tenhou_pt': float(rep.get('final_dev_tenhou_pt', 0.0)),
            'mean_oracle_oof_r2': float(rep['mean_oracle_oof_r2']),
            'final_kl_to_ref': float(rep['final_kl_to_ref']),
            'final_agree_with_ref': float(rep['final_agree_with_ref']),
            'best_round': float(rep['best_round']),
        }

    elif template_id == 'colab-oracle-rl-holdout':
        import uuid
        train_node = str(params['train_node'])
        ckpt_name = str(params.get('ckpt_name', 'best_model.pth'))
        if train_node not in parent_results:
            return 'INVALID', f'missing_train_node:{train_node}', {}
        ckpt_path = Path(parent_results[train_node]['attempt_dir']) / ckpt_name
        if not ckpt_path.exists():
            return 'INVALID', f'missing_ckpt:{ckpt_path}', {}
        sess_name = f"mj-ho-{uuid.uuid4().hex[:8]}"
        cmd = [
            sys.executable,
            str(ROOT / 'colab_oracle_rl_v3/launch_colab_oracle_rl.py'),
            '--mode', 'holdout',
            '--session', sess_name,
            '--gpu', str(params.get('gpu', 'auto')),
            '--out-dir', str(attempt_dir),
            '--challenger-ckpt', str(ckpt_path),
            '--holdout-blocks', str(int(params.get('blocks', 256))),
            '--holdout-seed-start', str(int(params.get('seed_start', 900000))),
            '--holdout-seed-key', str(int(params.get('seed_key', 2026113004))),
        ]
        env = os.environ.copy()
        env['COLAB_CLI_ASSIGN_RETRIES'] = '0'
        timeout_sec = int(params.get('timeout_sec', 3600))
        try:
            proc = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=timeout_sec)
        except subprocess.TimeoutExpired as exc:
            out_s = exc.stdout.decode('utf-8', errors='replace') if isinstance(exc.stdout, bytes) else (exc.stdout or '')
            err_s = exc.stderr.decode('utf-8', errors='replace') if isinstance(exc.stderr, bytes) else (exc.stderr or '')
            log_path.write_text(out_s + '\n--- STDERR ---\n' + err_s + f'\n[TIMEOUT after {timeout_sec}s]\n')
            subprocess.run(['colab', '--auth', 'adc', 'stop', '--session', sess_name], capture_output=True, timeout=60)
            return 'INVALID', 'colab_timeout', {'timeout_sec': float(timeout_sec)}
        combined = proc.stdout + '\n--- STDERR ---\n' + proc.stderr
        log_path.write_text(combined)
        res_path = attempt_dir / 'holdout_result.json'
        if proc.returncode != 0 or not res_path.exists():
            if 'Service Unavailable' in combined or 'Could not allocate any Colab GPU' in combined or 'TooManyAssignmentsError' in combined:
                return 'INVALID', 'colab_gpu_503', {'returncode': float(proc.returncode)}
            return 'INVALID', 'colab_exec_error', {'returncode': float(proc.returncode)}
        data = json.loads(res_path.read_text())
        st = data['stats']
        lat = data.get('latency_ms', {})
        return 'OK', 'holdout_measured', {
            'blocks': float(st['blocks']),
            'hanchans': float(st['hanchans']),
            'mean_rank': float(st['mean_rank']),
            'rank_delta': float(st['rank_delta']),
            'rank_ci95_lo': float(st['rank_ci95'][0]),
            'rank_ci95_hi': float(st['rank_ci95'][1]),
            'p_two_sided': float(st['p_two_sided']),
            'mean_tenhou_pt': float(st['mean_tenhou_pt']),
            'tenhou_pt_ci95_lo': float(st['tenhou_pt_ci95'][0]),
            'tenhou_pt_ci95_hi': float(st['tenhou_pt_ci95'][1]),
            'latency_p99_ms': float(lat.get('p99', 0.0)),
        }

    elif template_id == 'evidence-summary':
        summary_path = attempt_dir / 'campaign_summary.md'
        lines = ['# Mahjong Research OS — Campaign Evidence Summary', '']
        counts = {'PASS': 0, 'FAIL': 0, 'INCONCLUSIVE': 0, 'INVALID': 0}
        for nid, rec in sorted(parent_results.items()):
            v = rec.get('verdict', 'UNKNOWN')
            if v in counts:
                counts[v] += 1
            lines.append(f"## Node `{nid}` — `{v}` ({rec.get('reason_code', '')})")
            lines.append('```json')
            lines.append(json.dumps(rec.get('metrics', {}), indent=2))
            lines.append('```')
            lines.append('')
        summary_path.write_text('\n'.join(lines))
        log_path.write_text(f'Wrote summary to {summary_path}\n')
        return 'OK', 'summarized', {
            'parent_count': float(len(parent_results)),
            'pass_count': float(counts['PASS']),
            'fail_count': float(counts['FAIL']),
            'inconclusive_count': float(counts['INCONCLUSIVE']),
        }

    elif template_id == 'mock-metric':
        # Deterministic test template for OS unit tests only
        if params.get('simulate_invalid'):
            log_path.write_text('Simulated INVALID (e.g. Colab 503)\n')
            return 'INVALID', str(params.get('reason', 'simulated_503')), {}
        metrics = {k: float(v) for k, v in params.get('metrics', {}).items()}
        log_path.write_text(f'Mock metrics: {metrics}\n')
        return 'OK', 'mock_measured', metrics

    else:
        raise ValueError(f'Unregistered template_id: {template_id}')
