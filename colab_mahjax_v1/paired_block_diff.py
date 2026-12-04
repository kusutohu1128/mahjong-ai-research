"""Paired (same wall-seed blocks) difference between two eval_vs_mortal_libriichi.py reports.

    python paired_block_diff.py NEW.json OLD.json [--n-boot 10000] [--seed 20261204]

Each block is one wall seed played with the challenger in all four seats; the block is the resampling unit.
Reports mean(NEW - OLD) for mean rank and Tenhou-style points with a percentile bootstrap interval.
Standard library only. The two reports must come from the same seed_start / blocks / seed_key.
"""
from __future__ import annotations

import argparse
import json
import random


def paired_block_diff(new: dict, old: dict, n_boot: int = 10000, seed: int = 20261204) -> dict:
    for k in ('seed_start', 'blocks', 'seed_key'):
        assert new['args'][k] == old['args'][k], f'reports are not paired: args.{k} differs'
    if 'block_seeds' in new and 'block_seeds' in old:
        assert new['block_seeds'] == old['block_seeds'], 'block seed lists differ'
    rn, ro, pn, po = new['block_ranks'], old['block_ranks'], new['block_pts'], old['block_pts']
    m = len(rn)
    assert m == len(ro) == len(pn) == len(po) == new['args']['blocks']
    dr = [a - b for a, b in zip(rn, ro)]
    dp = [a - b for a, b in zip(pn, po)]
    rng = random.Random(seed)
    br, bp = [], []
    for _ in range(n_boot):
        idx = [rng.randrange(m) for _ in range(m)]
        br.append(sum(dr[i] for i in idx) / m)
        bp.append(sum(dp[i] for i in idx) / m)
    br.sort()
    bp.sort()
    lo, hi = int(0.025 * n_boot), int(0.975 * n_boot)
    mean_dr = sum(dr) / m
    sd_dr = (sum((x - mean_dr) ** 2 for x in dr) / (m - 1)) ** 0.5
    return {
        'blocks': m, 'seed_start': new['args']['seed_start'], 'n_boot': n_boot, 'boot_seed': seed,
        'new_mean_rank': sum(rn) / m, 'old_mean_rank': sum(ro) / m,
        'delta_rank': mean_dr, 'delta_rank_ci95': [br[lo], br[hi]], 'delta_rank_block_sd': sd_dr,
        'new_pt': sum(pn) / m, 'old_pt': sum(po) / m,
        'delta_pt': sum(dp) / m, 'delta_pt_ci95': [bp[lo], bp[hi]],
    }


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('new')
    ap.add_argument('old')
    ap.add_argument('--n-boot', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=20261204)
    a = ap.parse_args()
    with open(a.new) as f1, open(a.old) as f2:
        print(json.dumps(paired_block_diff(json.load(f1), json.load(f2), a.n_boot, a.seed), indent=2))
