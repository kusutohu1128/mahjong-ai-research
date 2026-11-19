"""Prespecified exploratory paired inference, executed only in Colab."""
from pathlib import Path
from fs9_plan import PEERS


def summarize(records, roots):
    if not Path.cwd().resolve().is_relative_to('/content'):
        raise PermissionError('rank statistics require Colab')
    import numpy as np
    variants = ['initial', 'R1', 'R2', 'R3', 'A1', 'A2', 'A3']
    if len(records) != 896 or len(roots) != 3:
        raise ValueError('all896 cases and all3 fixed endpoints required')
    grid = np.empty((7, 2, 16), dtype=np.float64)
    ids = set()
    for row in records:
        if row['case']['id'] in ids:
            raise ValueError('duplicate evaluation case ID')
        ids.add(row['case']['id'])
    for i, variant in enumerate(variants):
        for j, peer in enumerate(PEERS):
            for block in range(16):
                rows = [v for v in records if v['case']['variant'] == variant
                        and v['case']['peer'] == peer and v['case']['block'] == block]
                if len(rows) != 4 or {v['case']['seat'] for v in rows} != set(range(4)):
                    raise ValueError('complete four-seat paired block required')
                if any(v['rank'] not in (1, 2, 3, 4) for v in rows):
                    raise ValueError('actual terminal rank required')
                grid[i, j, block] = sum(v['rank'] for v in rows) / 4
    contrasts = {'aux_minus_initial': grid[4:] - grid[0],
                 'aux_minus_paired_zero': grid[4:] - grid[1:4]}
    rng = np.random.default_rng(2026112901)
    draws = {name: [] for name in contrasts}
    for _ in range(10000):
        r = rng.integers(3, size=3)
        b = rng.integers(16, size=16)
        for name, value in contrasts.items():
            draws[name].append(float(value[r][:, :, b].mean()))
    out = {}
    for name, value in contrasts.items():
        out[name] = dict(mean_rank_delta=float(value.mean()),
                         root_deltas=[float(v.mean()) for v in value],
                         by_peer={p: float(value[:, j].mean()) for j, p in enumerate(PEERS)},
                         exploratory_percentile95=[float(np.quantile(draws[name], .025)),
                                                   float(np.quantile(draws[name], .975))],
                         two_contrast_simultaneous_Bonferroni_percentile97_5=[
                             float(np.quantile(draws[name], .0125)),
                             float(np.quantile(draws[name], .9875))])
    supported = all(v['two_contrast_simultaneous_Bonferroni_percentile97_5'][1] < 0
                    for v in out.values())
    return dict(complete=True, development_cases=896, inherited_cases=512, new_cases=384,
                by_variant={v: dict(mean_rank=float(grid[i].mean()),
                                   by_peer={p: float(grid[i, j].mean()) for j, p in enumerate(PEERS)})
                            for i, v in enumerate(variants)}, contrasts=out,
                bootstrap=dict(repetitions=10000, seed=2026112901, roots=3, shared_blocks=16,
                               peers_fixed=True, seats_aggregated_within_block=True,
                               same_root_and_block_draws_for_both_contrasts=True),
                developmental_evidence_supports_both_improvements=supported,
                interpretation='exploratory developmental comparison; no formal strength adoption',
                selection=None, automatic_promotion=False, final_holdout=False,
                strength_acceptance=False, full_goal_complete=False)
