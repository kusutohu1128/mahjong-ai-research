"""Mahjong Research OS v1 — StudySpec Freeze, DAG Scheduler, Evidence Ledger (inspired by Execraft Research OS).

Key guarantees:
  - Strict JSON StudySpec with cycle check and immutable freeze hash.
  - Exclusive scheduler lock (fcntl.flock) to prevent duplicate Colab/GPU runs.
  - Strict separation of infrastructure/measurement failure (INVALID) from scientific verdict (PASS/FAIL/INCONCLUSIVE).
  - Conditional transitions with nested all/any/not (UNKNOWN-preserving negation).
  - Append-only immutable attempt ledger with SHA256 receipts.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from templates import run_template

TERMINAL_SCIENTIFIC = {'PASS', 'FAIL', 'INCONCLUSIVE'}
ALL_VERDICTS = {'PASS', 'FAIL', 'INCONCLUSIVE', 'INVALID', 'CANCELLED'}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def validate_spec(spec: dict) -> None:
    if 'graph_id' not in spec or 'nodes' not in spec:
        raise ValueError('StudySpec requires graph_id and nodes')
    nodes = spec['nodes']
    ids = [n['id'] for n in nodes]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate node IDs in StudySpec')
    id_set = set(ids)
    for n in nodes:
        validate_metric_rules(n.get('rules', []), where=f"in node '{n['id']}'")

    # Check transitions and cycle detection
    adj: Dict[str, Set[str]] = {nid: set() for nid in id_set}
    for n in nodes:
        for req_id in _collect_cond_refs(n.get('requires')):
            if req_id not in id_set:
                raise ValueError(f"Unknown requires ref '{req_id}' in node '{n['id']}'")
            if req_id == n['id']:
                raise ValueError(f"Self-dependency in node '{n['id']}'")
            adj[req_id].add(n['id'])
    for tr in spec.get('transitions', []):
        for ref in _collect_cond_refs(tr.get('when')):
            if ref not in id_set:
                raise ValueError(f"Unknown transition ref '{ref}'")
        for tgt in tr.get('activate', []):
            if tgt not in id_set:
                raise ValueError(f"Unknown transition target '{tgt}'")
            for ref in _collect_cond_refs(tr.get('when')):
                adj[ref].add(tgt)

    # Kahn topological cycle check
    indeg = {nid: 0 for nid in id_set}
    for u, outs in adj.items():
        for v in outs:
            indeg[v] += 1
    queue = [u for u, d in indeg.items() if d == 0]
    visited = 0
    while queue:
        u = queue.pop()
        visited += 1
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    if visited != len(id_set):
        raise ValueError('Cycle detected in StudySpec DAG')


def _collect_cond_refs(cond: Optional[dict]) -> Set[str]:
    if not cond:
        return set()
    if 'node' in cond:
        return {cond['node']}
    refs: Set[str] = set()
    for key in ('all', 'any'):
        if key in cond:
            for sub in cond[key]:
                refs |= _collect_cond_refs(sub)
    if 'not' in cond:
        refs |= _collect_cond_refs(cond['not'])
    return refs


def eval_condition(cond: Optional[dict], terminal_verdicts: Dict[str, dict]) -> str:
    """Three-valued logic: 'TRUE', 'FALSE', 'UNKNOWN'. Negation of UNKNOWN stays UNKNOWN."""
    if not cond:
        return 'TRUE'
    if 'node' in cond:
        nid = cond['node']
        if nid not in terminal_verdicts:
            return 'UNKNOWN'
        rec = terminal_verdicts[nid]
        v = rec['verdict']
        want = cond.get('verdict')
        if isinstance(want, list):
            ok = v in want
        else:
            ok = (v == want)
        if ok and 'reason_code' in cond:
            ok = (rec.get('reason_code') == cond['reason_code'])
        return 'TRUE' if ok else 'FALSE'
    if 'all' in cond:
        vals = [eval_condition(c, terminal_verdicts) for c in cond['all']]
        if 'FALSE' in vals:
            return 'FALSE'
        if 'UNKNOWN' in vals:
            return 'UNKNOWN'
        return 'TRUE'
    if 'any' in cond:
        vals = [eval_condition(c, terminal_verdicts) for c in cond['any']]
        if 'TRUE' in vals:
            return 'TRUE'
        if 'UNKNOWN' in vals:
            return 'UNKNOWN'
        return 'FALSE'
    if 'not' in cond:
        val = eval_condition(cond['not'], terminal_verdicts)
        if val == 'UNKNOWN':
            return 'UNKNOWN'
        return 'FALSE' if val == 'TRUE' else 'TRUE'
    raise ValueError(f'Invalid condition: {cond}')


METRIC_OPS = {
    '<=': lambda v, t: v <= t,
    '<': lambda v, t: v < t,
    '>=': lambda v, t: v >= t,
    '>': lambda v, t: v > t,
    '==': lambda v, t: abs(v - t) < 1e-9,
    '!=': lambda v, t: abs(v - t) >= 1e-9,
}


def validate_metric_rules(rules: List[dict], where: str = '') -> None:
    """Reject unknown operators / malformed clauses when a spec is frozen (a typo must never match)."""
    for rule in rules:
        if 'verdict' not in rule:
            raise ValueError(f'Rule without verdict {where}')
        for cl in rule.get('when', []):
            if cl.get('op') not in METRIC_OPS:
                raise ValueError(f"Unknown metric operator {cl.get('op')!r} {where}")
            if 'metric' not in cl or 'value' not in cl:
                raise ValueError(f'Malformed metric clause {where}')
            float(cl['value'])


def evaluate_metric_rules(rules: List[dict], metrics: Dict[str, float], fallback: str = 'INCONCLUSIVE') -> Tuple[str, str]:
    """Evaluate ordered metric rules deterministically. Missing metric => INVALID."""
    for rule in rules:
        clauses = rule.get('when', [])
        matched = True
        for cl in clauses:
            k = cl['metric']
            if k not in metrics:
                return 'INVALID', f'missing_metric:{k}'
            val = float(metrics[k])
            op = cl['op']
            thr = float(cl['value'])
            if op not in METRIC_OPS:
                return 'INVALID', f'unknown_op:{op}'
            if not METRIC_OPS[op](val, thr):
                matched = False
        if matched:
            return rule['verdict'], rule.get('reason_code', 'rule_matched')
    return fallback, 'fallback'


class ResearchOS:
    def __init__(self, state_root: Path):
        self.state_root = state_root
        self.state_root.mkdir(parents=True, exist_ok=True)
        self.lock_path = self.state_root / 'scheduler.lock'

    def graph_dir(self, graph_id: str) -> Path:
        return self.state_root / 'graphs' / graph_id

    def freeze(self, spec: dict) -> Path:
        validate_spec(spec)
        gdir = self.graph_dir(spec['graph_id'])
        spec_bytes = (canonical_json(spec) + '\n').encode('utf-8')
        spec_hash = sha256_bytes(spec_bytes)

        if (gdir / 'spec.frozen.json').exists():
            existing_hash = (gdir / 'spec.sha256').read_text().strip()
            if existing_hash != spec_hash:
                raise ValueError(f"Conflicting re-freeze for graph '{spec['graph_id']}'")
            return gdir

        gdir.mkdir(parents=True, exist_ok=True)
        (gdir / 'attempts').mkdir(exist_ok=True)
        (gdir / 'spec.frozen.json').write_text(json.dumps(spec, indent=2, ensure_ascii=False) + '\n')
        (gdir / 'spec.sha256').write_text(spec_hash + '\n')
        ledger = {
            'graph_id': spec['graph_id'],
            'spec_sha256': spec_hash,
            'frozen_unix': time.time(),
            'terminal_verdicts': {},
            'invalid_counts': {},
            'attempts': [],
        }
        (gdir / 'ledger.json').write_text(json.dumps(ledger, indent=2) + '\n')
        return gdir

    def _load_graph(self, graph_id: str) -> Tuple[dict, dict, Path]:
        gdir = self.graph_dir(graph_id)
        spec = json.loads((gdir / 'spec.frozen.json').read_text())
        ledger = json.loads((gdir / 'ledger.json').read_text())
        return spec, ledger, gdir

    def _save_ledger(self, gdir: Path, ledger: dict) -> None:
        tmp = gdir / 'ledger.json.tmp'
        tmp.write_text(json.dumps(ledger, indent=2, ensure_ascii=False) + '\n')
        tmp.replace(gdir / 'ledger.json')

    def compute_active_and_ready(self, spec: dict, ledger: dict) -> Tuple[Set[str], List[dict]]:
        term = ledger['terminal_verdicts']
        active: Set[str] = {n['id'] for n in spec['nodes'] if n.get('initial', False)}
        for tr in spec.get('transitions', []):
            if eval_condition(tr.get('when'), term) == 'TRUE':
                for tgt in tr.get('activate', []):
                    active.add(tgt)

        ready = []
        for n in spec['nodes']:
            nid = n['id']
            if nid not in active or nid in term:
                continue
            max_inv = int(n.get('max_invalid_retries', 20))
            if ledger['invalid_counts'].get(nid, 0) >= max_inv:
                continue
            if eval_condition(n.get('requires'), term) == 'TRUE':
                ready.append(n)
        return active, ready

    def tick(self, graph_id: str, max_nodes_per_tick: int = 1, parallel: int = 1) -> dict:
        """Acquire exclusive lock and execute ready nodes (optionally in parallel batches)."""
        with self.lock_path.open('w') as lock_f:
            try:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return {'status': 'locked_by_another_worker'}

            executed = []
            remaining_budget = max_nodes_per_tick
            while remaining_budget > 0:
                spec, ledger, gdir = self._load_graph(graph_id)
                active, ready = self.compute_active_and_ready(spec, ledger)
                if not ready:
                    break
                batch_nodes = ready[:min(parallel, remaining_budget)]
                remaining_budget -= len(batch_nodes)

                def _run_one(node: dict, attempt_num: int, adir: Path, parent_snapshot: dict):
                    intent = {
                        'graph_id': graph_id,
                        'spec_sha256': ledger['spec_sha256'],
                        'node_id': node['id'],
                        'attempt': attempt_num,
                        'template_id': node['template_id'],
                        'params': node.get('params', {}),
                        'started_unix': time.time(),
                    }
                    (adir / 'intent.json').write_text(json.dumps(intent, indent=2) + '\n')
                    status_hint, reason_code, metrics = run_template(
                        template_id=node['template_id'],
                        params=node.get('params', {}),
                        attempt_dir=adir,
                        parent_results=parent_snapshot,
                    )
                    return node, attempt_num, adir, status_hint, reason_code, metrics

                parent_snap = dict(ledger['terminal_verdicts'])
                jobs = []
                for node in batch_nodes:
                    nid = node['id']
                    attempt_num = sum(1 for a in ledger['attempts'] if a['node_id'] == nid) + 1
                    adir = gdir / 'attempts' / f'{nid}_attempt{attempt_num:03d}'
                    adir.mkdir(parents=True, exist_ok=True)
                    jobs.append((node, attempt_num, adir))

                batch_results = []
                if len(jobs) == 1:
                    batch_results.append(_run_one(*jobs[0], parent_snap))
                else:
                    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
                        futs = [pool.submit(_run_one, n, a, d, parent_snap) for n, a, d in jobs]
                        for f in as_completed(futs):
                            batch_results.append(f.result())

                any_invalid = False
                for node, attempt_num, adir, status_hint, reason_code, metrics in batch_results:
                    nid = node['id']
                    if status_hint == 'INVALID':
                        verdict = 'INVALID'
                        final_reason = reason_code
                        ledger['invalid_counts'][nid] = ledger['invalid_counts'].get(nid, 0) + 1
                        any_invalid = True
                    else:
                        verdict, final_reason = evaluate_metric_rules(
                            node.get('rules', []),
                            metrics,
                            fallback=node.get('fallback_verdict', 'INCONCLUSIVE'),
                        )

                    rec = {
                        'node_id': nid,
                        'attempt': attempt_num,
                        'verdict': verdict,
                        'reason_code': final_reason,
                        'metrics': metrics,
                        'finished_unix': time.time(),
                        'attempt_dir': str(adir),
                    }
                    rec_bytes = (canonical_json(rec) + '\n').encode('utf-8')
                    rec['receipt_sha256'] = sha256_bytes(rec_bytes)
                    (adir / 'verdict.json').write_text(json.dumps(rec, indent=2) + '\n')

                    ledger['attempts'].append(rec)
                    if verdict in TERMINAL_SCIENTIFIC:
                        ledger['terminal_verdicts'][nid] = rec
                    executed.append(rec)

                self._save_ledger(gdir, ledger)
                # If all nodes in this batch returned INVALID (e.g. Colab 503), pause until next scheduled tick
                if any_invalid and all(r['verdict'] == 'INVALID' for r in executed[-len(batch_results):]):
                    break

            spec, ledger, _ = self._load_graph(graph_id)
            active, ready = self.compute_active_and_ready(spec, ledger)
            quiescent = (len(ready) == 0)
            return {
                'graph_id': graph_id,
                'executed': executed,
                'active_nodes': sorted(active),
                'terminal_nodes': sorted(ledger['terminal_verdicts'].keys()),
                'ready_remaining': [n['id'] for n in ready],
                'quiescent': quiescent,
            }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--state-root', type=Path, default=Path(__file__).resolve().parent / 'state')
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_freeze = sub.add_parser('freeze')
    p_freeze.add_argument('--spec', type=Path, required=True)

    p_tick = sub.add_parser('tick')
    p_tick.add_argument('--graph-id', type=str, required=True)
    p_tick.add_argument('--max-nodes', type=int, default=2)
    p_tick.add_argument('--parallel', type=int, default=1)

    p_status = sub.add_parser('status')
    p_status.add_argument('--graph-id', type=str, required=True)

    args = parser.parse_args()
    os_eng = ResearchOS(args.state_root)
    if args.cmd == 'freeze':
        spec = json.loads(args.spec.read_text())
        gdir = os_eng.freeze(spec)
        print(json.dumps({'status': 'frozen', 'graph_dir': str(gdir)}, indent=2))
    elif args.cmd == 'tick':
        res = os_eng.tick(args.graph_id, max_nodes_per_tick=args.max_nodes, parallel=args.parallel)
        print(json.dumps(res, indent=2))
    elif args.cmd == 'status':
        spec, ledger, _ = os_eng._load_graph(args.graph_id)
        active, ready = os_eng.compute_active_and_ready(spec, ledger)
        print(json.dumps({
            'graph_id': args.graph_id,
            'active_nodes': sorted(active),
            'terminal_verdicts': {k: {'verdict': v['verdict'], 'reason': v['reason_code'], 'metrics': v['metrics']} for k, v in ledger['terminal_verdicts'].items()},
            'invalid_counts': ledger['invalid_counts'],
            'ready_nodes': [n['id'] for n in ready],
        }, indent=2))


if __name__ == '__main__':
    main()
