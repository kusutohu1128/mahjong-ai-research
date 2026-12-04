"""Unit tests for Mahjong Research OS v1 (freeze, cycle check, INVALID vs FAIL isolation, conditional DAG)."""
from __future__ import annotations

import tempfile
from pathlib import Path

from os_engine import ResearchOS, validate_spec, eval_condition


def test_cycle_and_unknown_ref_rejected():
    try:
        validate_spec({
            'graph_id': 'cyc',
            'nodes': [
                {'id': 'a', 'template_id': 'mock-metric', 'initial': True, 'requires': {'node': 'b', 'verdict': 'PASS'}},
                {'id': 'b', 'template_id': 'mock-metric', 'initial': False, 'requires': {'node': 'a', 'verdict': 'PASS'}},
            ],
            'transitions': [],
        })
        raise AssertionError('Expected cycle error')
    except ValueError as e:
        assert 'Cycle' in str(e)

    # UNKNOWN-preserving negation
    assert eval_condition({'not': {'node': 'x', 'verdict': 'PASS'}}, {}) == 'UNKNOWN'
    print('[PASS] Cycle detection and 3-valued UNKNOWN-preserving logic verified.')


def test_invalid_isolation_and_branching():
    with tempfile.TemporaryDirectory(prefix='mj_os_test_') as tmp:
        os_eng = ResearchOS(Path(tmp))
        spec = {
            'graph_id': 'test-branch-v1',
            'nodes': [
                {
                    'id': 'n_503',
                    'template_id': 'mock-metric',
                    'initial': True,
                    'max_invalid_retries': 2,
                    'params': {'simulate_invalid': True, 'reason': 'colab_gpu_503'},
                    'rules': [],
                },
                {
                    'id': 'n_dev',
                    'template_id': 'mock-metric',
                    'initial': True,
                    'params': {'metrics': {'mean_rank': 2.40}},
                    'rules': [{'verdict': 'PASS', 'reason_code': 'good', 'when': [{'metric': 'mean_rank', 'op': '<=', 'value': 2.45}]}],
                },
                {
                    'id': 'n_holdout',
                    'template_id': 'mock-metric',
                    'initial': False,
                    'params': {'metrics': {'mean_rank': 2.42}},
                    'rules': [{'verdict': 'PASS', 'reason_code': 'win', 'when': [{'metric': 'mean_rank', 'op': '<', 'value': 2.50}]}],
                },
                {
                    'id': 'n_fallback',
                    'template_id': 'mock-metric',
                    'initial': False,
                    'params': {'metrics': {'mean_rank': 2.50}},
                    'rules': [],
                },
            ],
            'transitions': [
                {'id': 't1', 'when': {'node': 'n_dev', 'verdict': 'PASS'}, 'activate': ['n_holdout']},
                {'id': 't2', 'when': {'node': 'n_dev', 'verdict': 'FAIL'}, 'activate': ['n_fallback']},
            ],
        }
        os_eng.freeze(spec)
        # Re-freezing identical spec is idempotent
        os_eng.freeze(spec)

        # Tick 1: n_503 hits INVALID -> must NOT enter terminal_verdicts, stops tick cleanly
        r1 = os_eng.tick('test-branch-v1', max_nodes_per_tick=5)
        assert r1['executed'][0]['verdict'] == 'INVALID'
        assert 'n_503' not in r1['terminal_nodes']

        # Tick 2: n_503 hits INVALID second time -> hits max_invalid_retries=2
        r2 = os_eng.tick('test-branch-v1', max_nodes_per_tick=5)
        assert r2['executed'][0]['verdict'] == 'INVALID'

        # Tick 3: n_dev runs -> PASS -> activates n_holdout (and NOT n_fallback) -> n_holdout PASS!
        r3 = os_eng.tick('test-branch-v1', max_nodes_per_tick=5)
        assert 'n_dev' in r3['terminal_nodes'] and 'n_holdout' in r3['terminal_nodes']
        assert 'n_fallback' not in r3['active_nodes']
        assert r3['quiescent'] is True
        print('[PASS] INVALID retry isolation, idempotent freeze, and conditional PASS/FAIL DAG verified.')


def test_unknown_operator_never_matches():
    from os_engine import evaluate_metric_rules
    bad = [{'verdict': 'PASS', 'when': [{'metric': 'mean_rank', 'op': '=<', 'value': 2.45}]}]
    assert evaluate_metric_rules(bad, {'mean_rank': 3.9}) == ('INVALID', 'unknown_op:=<')
    try:
        validate_spec({'graph_id': 'badop', 'nodes': [{'id': 'a', 'rules': bad}]})
        raise AssertionError('unknown operator accepted at freeze')
    except ValueError:
        pass
    ne = [{'verdict': 'PASS', 'when': [{'metric': 'fallback', 'op': '!=', 'value': 0}]}]
    assert evaluate_metric_rules(ne, {'fallback': 0})[0] == 'INCONCLUSIVE'
    assert evaluate_metric_rules(ne, {'fallback': 2})[0] == 'PASS'
    print('[PASS] Unknown metric operators are INVALID / rejected at freeze; != supported.')


if __name__ == '__main__':
    test_unknown_operator_never_matches()
    test_cycle_and_unknown_ref_rejected()
    test_invalid_isolation_and_branching()
