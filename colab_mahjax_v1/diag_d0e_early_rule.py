"""Zero-training D0-e diagnostic (Opus review 1-c, D-26).

Tests on Dev-1000 (`1100000+`, paired vs `eval_mortal_dev1000_t2b_treat_guardv2_a0_4000h.json`) whether
fixing `T2b-Treat`'s early closed-hand discard order (`t <= 5, sh >= 2`) at inference time moves game rank.

Rule (`D0eEarlyRulePolicy` wrapping `T2b-Treat` with `guard=advance_normal_or_yakuhai`):
  At a closed discard node with `discard_counts[seat] <= 5`, `cur_sh >= 2`, `~can_riichi`, `~can_tsumo`:
    - Check base model choice `t_chosen` (`0..33` from `0..36` or `A_TSUMOGIRI`):
      Trigger A: `t_chosen` is a yakuhai (`31, 32, 33, 27+seat_wind, 27+bakaze`) with `hand[t_chosen] <= 2`
      Trigger B: `t_chosen` is an isolated `3/7` (`t < 27`, `t % 9 in (2, 6)`, `hand[t] == 1`, zero `±1,±2` suit neighbours)
    - If Trigger A or B fires and there exists a legal **singleton guest wind** `g`
      (`27..30` not yakuhai, `hand[g] == 1`) with `after_shanten[g] <= after_shanten[t_chosen]`,
      override to `g` (tie-break: highest `tiles_seen[g]`, then lowest `g`).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import jax
import jax.numpy as jnp
import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import eval_vs_mortal_libriichi as evm
from fast_mahjax import shanten_and_discard_shanten


class D0eEarlyRulePolicy:
    def __init__(self, base_policy: evm.MahjaxPolicy, include_iso37: bool = True):
        self.base = base_policy
        self.include_iso37 = bool(include_iso37)
        self.sc = base_policy.sc
        self.checked_early_nodes = 0
        self.override_yakuhai_to_guest = 0
        self.override_iso37_to_guest = 0
        self._sh_jit = jax.jit(lambda hand, sc: shanten_and_discard_shanten(hand, sc))

    def __getattr__(self, name):
        return getattr(self.base, name)

    def warmup(self):
        t0 = self.base.warmup()
        _ = self._sh_jit(jnp.zeros(34, jnp.int32), self.sc)
        return t0

    def decide(self, pubs):
        acts, mls = self.base.decide(pubs)
        acts = np.array(acts, copy=True)
        for i, pub in enumerate(pubs):
            s = int(pub['current_player'])
            if not bool(pub['is_hand_concealed'][s]):
                continue
            if int(pub['discard_counts'][s]) > 5:
                continue
            mask = pub['legal_action_mask']
            # Must be a pure discard node without riichi/tsumo/pass choices
            if mask[evm.A_PASS] or mask[evm.A_RIICHI] or mask[evm.A_TSUMO]:
                continue
            a = int(acts[i])
            ld = int(pub['last_draw'])
            if a == evm.A_TSUMOGIRI:
                if ld < 0:
                    continue
                t_chosen = evm.fold(ld)
            elif 0 <= a < 37:
                t_chosen = evm.fold(a)
            else:
                continue

            hand34 = pub['hand'][s]
            seat_wind = int(pub['seat_wind'][s])
            bakaze = int(pub['round']) // 4
            yakuhai = {31, 32, 33, 27 + seat_wind, 27 + bakaze}
            guest_winds = [g for g in (27, 28, 29, 30) if g not in yakuhai]

            # Quick pre-check before calling JIT shanten: is t_chosen yakuhai or iso 3/7, AND is there a singleton guest wind?
            cand_guests = []
            for g in guest_winds:
                if int(hand34[g]) == 1 and (bool(mask[g]) or (ld >= 0 and evm.fold(ld) == g and bool(mask[evm.A_TSUMOGIRI]))):
                    cand_guests.append(g)
            if not cand_guests:
                continue

            is_yak = (t_chosen in yakuhai) and (int(hand34[t_chosen]) <= 2)
            is_iso37 = False
            if self.include_iso37 and (not is_yak) and t_chosen < 27 and (t_chosen % 9 in (2, 6)) and int(hand34[t_chosen]) == 1:
                suit0 = (t_chosen // 9) * 9
                lo = max(suit0, t_chosen - 2)
                hi = min(suit0 + 9, t_chosen + 3)
                if int(hand34[lo:hi].sum()) == 1:
                    is_iso37 = True
            if not (is_yak or is_iso37):
                continue

            self.checked_early_nodes += 1
            cur_sh, after_sh = self._sh_jit(jnp.asarray(hand34, jnp.int32), self.sc)
            if int(cur_sh) < 2:
                continue
            after_np = np.asarray(after_sh, np.int32)
            sh_chosen = int(after_np[t_chosen])
            valid_g = [g for g in cand_guests if int(after_np[g]) <= sh_chosen]
            if not valid_g:
                continue

            # Prefer lowest shanten after, then most seen/just lower index
            best_g = min(valid_g, key=lambda g: (int(after_np[g]), g))
            if ld >= 0 and evm.fold(ld) == best_g and bool(mask[evm.A_TSUMOGIRI]) and not bool(mask[best_g]):
                acts[i] = evm.A_TSUMOGIRI
            elif bool(mask[best_g]):
                acts[i] = best_g
            else:
                acts[i] = evm.A_TSUMOGIRI

            if is_yak:
                self.override_yakuhai_to_guest += 1
            else:
                self.override_iso37_to_guest += 1
        return acts, mls


def paired_compare(eval_games, base_json_path: Path):
    base = json.loads(base_json_path.read_text())
    base_seeds = base['block_seeds']
    base_ranks = base['block_ranks']
    base_pts = base['block_pts']
    base_map = {int(s): (float(r), float(p)) for s, r, p in zip(base_seeds, base_ranks, base_pts)}

    by_seed = {}
    for g in eval_games:
        by_seed.setdefault(int(g['seed']), []).append(g['rank'])
    seeds = sorted(by_seed)
    tr_r = np.array([np.mean(by_seed[s]) for s in seeds], np.float64)
    tr_p = np.array([np.mean([evm.TENHOU_PT[r - 1] for r in by_seed[s]]) for s in seeds], np.float64)
    bs_r = np.array([base_map[s][0] for s in seeds], np.float64)
    bs_p = np.array([base_map[s][1] for s in seeds], np.float64)

    dr = tr_r - bs_r
    dp = tr_p - bs_p
    rng = np.random.default_rng(20261206)
    idx = rng.integers(0, len(seeds), size=(20000, len(seeds)))
    boot_dr = dr[idx].mean(axis=1)
    boot_dp = dp[idx].mean(axis=1)
    return {
        'n_blocks': len(seeds),
        'n_hanchans': len(seeds) * 4,
        'd0e_mean_rank': round(float(tr_r.mean()), 4),
        'base_mean_rank': round(float(bs_r.mean()), 4),
        'delta_rank': round(float(dr.mean()), 4),
        'delta_rank_ci95': [round(float(np.quantile(boot_dr, 0.025)), 4), round(float(np.quantile(boot_dr, 0.975)), 4)],
        'p_better': round(float((boot_dr < 0.0).mean()), 4),
        'd0e_tenhou_pt': round(float(tr_p.mean()), 2),
        'base_tenhou_pt': round(float(bs_p.mean()), 2),
        'delta_pt': round(float(dp.mean()), 2),
        'delta_pt_ci95': [round(float(np.quantile(boot_dp, 0.025)), 2), round(float(np.quantile(boot_dp, 0.975)), 2)],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--blocks', type=int, default=250)
    ap.add_argument('--chunk-blocks', type=int, default=50)
    ap.add_argument('--seed-start', type=int, default=1100000)
    ap.add_argument('--seed-key', type=int, default=2026120501)
    ap.add_argument('--actor-params', default=str(_HERE / 't2b_treat_v6_guardv2_crn_2h' / 'actor_params_Bplusplus_v2.pkl'))
    ap.add_argument('--base-json', default=str(_HERE / 'eval_mortal_dev1000_t2b_treat_guardv2_a0_4000h.json'))
    ap.add_argument('--out-json', default=str(_HERE / 'eval_mortal_d0e_early_rule_1000h.json'))
    args = ap.parse_args()

    t0 = time.perf_counter()
    base_pol = evm.MahjaxPolicy(args.actor_params, call_shanten_guard='advance_normal_or_yakuhai')
    pol = D0eEarlyRulePolicy(base_pol, include_iso37=True)
    pol.warmup()
    mortal_eng, _ = evm.load_mortal_engine(evm.default_mortal_ckpt(), False, 'cuda')
    bot = evm.MahjaxMjaiBot(pol)

    games, rank_counts, agg, arena_sec = evm.run_arena(
        bot, mortal_eng, args.blocks, args.chunk_blocks, args.seed_start, args.seed_key
    )
    paired = paired_compare(games, Path(args.base_json))
    report = {
        'elapsed_sec': round(time.perf_counter() - t0, 1),
        'arena_sec': round(arena_sec, 1),
        'blocks': args.blocks,
        'overrides': {
            'checked_early_nodes': pol.checked_early_nodes,
            'yakuhai_to_guest': pol.override_yakuhai_to_guest,
            'iso37_to_guest': pol.override_iso37_to_guest,
            'total_overrides': pol.override_yakuhai_to_guest + pol.override_iso37_to_guest,
            'model_decisions': bot.model_decisions,
        },
        'paired_vs_t2b_treat': paired,
        'summary': evm.summarize_games(games, rank_counts),
        'telemetry': {k: evm.finalize_telemetry(v) for k, v in agg.items()},
    }
    Path(args.out_json).write_text(json.dumps(report, indent=2))
    print('[D0-e RESULT]', json.dumps({k: v for k, v in report.items() if k != 'summary'}, indent=2), flush=True)
    print('[D0-e RANKINGS]', report['summary']['rank_distribution_1234'], flush=True)


if __name__ == '__main__':
    main()
