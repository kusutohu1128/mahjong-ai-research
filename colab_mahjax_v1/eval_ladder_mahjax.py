"""High-speed pure-JAX Duplicate (1v3) Internal Ladder & Self-Play Defense Diagnostic.

Features:
  1. Runs `S` Duplicate wall seeds x 4 seat rotations = `4*S` hanchans (e.g. 1,024 seeds = 4,096 hanchans
     in ~15-25s on RTX 3080 Ti), resolving ~0.025-0.03 mean-rank differences with zero libriichi overhead.
  2. Supports v2 / v4 / v5 / v6-MoE checkpoints (obs v1..v6, auto-detected from input dims) and optional risk_alpha
     decoding and call-shanten guard (call_shanten.py; --call-shanten-guard / --baseline-call-shanten-guard).
  3. Collects Step 5 defense telemetry directly inside the JAX loop:
       - non-tenpai discards when >=1 opponent is in riichi
       - genbutsu/passed safe choice rate
       - non-genbutsu discards vs riichi AND deal-ins per non-genbutsu discard vs riichi (exact Step 5 metric!)
"""
from __future__ import annotations

import argparse
import functools
import json
import pickle
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from mahjax.common.action import Action

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from fast_mahjax import (  # noqa: E402
    GC_RIICHI,
    TC_GENBUTSU,
    TC_HAND,
    TC_PASSED_AFTER_RIICHI,
    load_shanten_cache_flat,
)
from phase2_ab_trainer import F32, NP, kyoku_changed, masked_logits, rank_soft_labels  # noqa: E402
from phase2d_arm_bplusplus_v2 import (  # noqa: E402
    actor_glob_dim,
    attn_obs_dims_of,
    bundle_glob_dim,
    count_params,
    infer_arch_v2,
    obs_bundle,
    policy_fn_for,
)
from phase3_v4_modules import actor_trunk_v4, is_v4_actor_params  # noqa: E402
from risk_decode import apply_deal_in_risk, cur_shanten_of  # noqa: E402
from call_shanten import GUARD_MODES, apply_call_shanten_guard  # noqa: E402
from provenance_meta import git_provenance, mahjax_provenance, module_sha256s, sha256_file  # noqa: E402

TENHOU_PT = np.array([90.0, 45.0, 0.0, -135.0], dtype=np.float64)


def _load_pkl(path: str):
    with open(path, 'rb') as f:
        raw = pickle.load(f)
    return jax.tree_util.tree_map(lambda x: jnp.asarray(x), raw)


def _make_logits_fn(params, risk_alpha: float, risk_alpha_sh1: float = -1.0,
                    risk_alpha_tenpai: float = 0.0, risk_threat_thresh: float = 0.0, call_shanten_guard: str = 'off'):
    """Risk flags and the call-shanten guard have the same meaning and defaults as in eval_vs_mortal_libriichi.py
    (shared risk_decode / call_shanten)."""
    assert call_shanten_guard in GUARD_MODES, call_shanten_guard
    n_tc, n_gd = attn_obs_dims_of(params)
    is_v4 = is_v4_actor_params(params)
    p_fn, desc = policy_fn_for(params)

    def logits_fn(p, o, st, sc):
        if is_v4 and risk_alpha > 0.0:
            lg, _, _, _, z_ten, z_deal = actor_trunk_v4(
                p, o[0][..., :n_tc], o[1][..., :n_gd], o[2], o[3], o[4])
            lg = apply_deal_in_risk(
                lg, z_ten, z_deal, o[1], st.round_state.last_draw,
                alpha_sh2=risk_alpha, alpha_sh1=(risk_alpha if risk_alpha_sh1 < 0.0 else risk_alpha_sh1),
                alpha_tenpai=risk_alpha_tenpai, threat_thresh=risk_threat_thresh)
        else:
            lg, _, _ = p_fn(p, o)
        return apply_call_shanten_guard(lg, st, sc, call_shanten_guard)

    return logits_fn, desc


def _action_to_tile34(a: jnp.ndarray, st) -> jnp.ndarray:
    """Map discard action (0..33, 34..36 red, Action.TSUMOGIRI) -> tile type 0..33, or -1 if non-discard."""
    ld = st.round_state.last_draw.astype(jnp.int32)
    ld34 = jnp.where(ld >= 34, (ld - 34) * 9 + 4, ld)
    is_norm = (a >= 0) & (a < 34)
    is_red = (a >= 34) & (a < 37)
    is_tsumo_d = a == int(Action.TSUMOGIRI)
    t34 = jnp.where(is_norm, a, jnp.where(is_red, (a - 34) * 9 + 4, jnp.where(is_tsumo_d, ld34, -1)))
    return t34.astype(jnp.int32)


def build_ladder_chunk(challenger_p, baseline_p, chal_alpha: float, base_alpha: float, max_steps: int = 3000,
                       risk_kw=None, chal_guard: str = 'off', base_guard: str = 'off'):
    import mahjax

    env = mahjax.make('red_4p', round_mode='half', order_points=[0, 0, 0, 0])
    gd = bundle_glob_dim(actor_glob_dim(challenger_p), actor_glob_dim(baseline_p))
    obs_v = jax.vmap(functools.partial(obs_bundle, glob_dim=gd), in_axes=(0, None))
    risk_kw = risk_kw or {}
    chal_fn, chal_desc = _make_logits_fn(challenger_p, chal_alpha, call_shanten_guard=chal_guard, **risk_kw)
    base_fn, base_desc = _make_logits_fn(baseline_p, base_alpha, call_shanten_guard=base_guard, **risk_kw)
    same_model = (chal_desc == base_desc) and (chal_alpha == base_alpha) and (chal_guard == base_guard)

    @jax.jit
    def run_chunk(chal_p, base_p, seed_keys, sc):
        S = seed_keys.shape[0]
        Bn = S * NP
        rep = jnp.repeat(jnp.arange(S), NP)
        seat = jnp.tile(jnp.arange(NP), S)
        skeys = seed_keys[rep]
        st0 = jax.vmap(env.init)(jax.vmap(jax.random.fold_in)(skeys, jnp.zeros((Bn,), jnp.int32)))

        # Per-game counters for challenger seat:
        # [0]=win_kyoku, [1]=dealin_kyoku, [2]=riichi_kyoku, [3]=call_kyoku,
        # [4]=nontenpai_vs_riichi_discards, [5]=nontenpai_vs_riichi_has_genbutsu,
        # [6]=nontenpai_vs_riichi_chose_genbutsu, [7]=nontenpai_vs_riichi_nongenbutsu,
        # [8]=dealin_into_riichi_from_nongenbutsu, [9]=dealin_into_riichi_any
        N_CNT = 10

        def cond(c):
            st, _, i, _, _, _ = c
            return (i < max_steps) & (~jnp.all(st.terminated))

        def body(c):
            st, kc, i, cnt, kflag, prev_nongen_vs_r = c
            alive = ~st.terminated
            mask = st.legal_action_mask
            o = obs_v(st, sc)
            lg_c = chal_fn(chal_p, o, st, sc)
            a_c = jnp.argmax(masked_logits(lg_c, mask), -1)
            if same_model:
                lg_b = chal_fn(base_p, o, st, sc)
            else:
                lg_b = base_fn(base_p, o, st, sc)
            a_b = jnp.argmax(masked_logits(lg_b, mask), -1)

            cpl = st.current_player.astype(jnp.int32)
            is_me = cpl == seat
            a = jnp.where(is_me, a_c, a_b).astype(jnp.int32)

            # Defense telemetry when challenger discards while non-riichi & non-tenpai vs >=1 opponent riichi
            tf, gf = o[0], o[1]
            own_not_r = ~(gf[:, GC_RIICHI] > 0.5)
            opp_r = gf[:, GC_RIICHI + 1:GC_RIICHI + 4] > 0.5  # (Bn, 3) relative seats right/across/left
            any_opp_r = opp_r.any(-1)
            cur_sh = cur_shanten_of(gf)
            t34 = _action_to_tile34(a, st)
            is_disc = t34 >= 0
            t34_safe = jnp.clip(t34, 0, 33)
            gen_or_pass = (tf[:, :, TC_GENBUTSU:TC_GENBUTSU + 3] > 0.5) | (
                tf[:, :, TC_PASSED_AFTER_RIICHI:TC_PASSED_AFTER_RIICHI + 3] > 0.5)
            safe_all_r = jnp.where(opp_r[:, None, :], gen_or_pass, True).all(-1)  # (Bn, 34)
            has_safe_in_hand = ((tf[:, :, TC_HAND] > 0.0) & safe_all_r).any(-1)
            chosen_safe = safe_all_r[jnp.arange(Bn), t34_safe]

            nt_disc_vs_r = alive & is_me & is_disc & own_not_r & any_opp_r & (cur_sh >= 1.0)
            nt_has_gen = nt_disc_vs_r & has_safe_in_hand
            nt_gen = nt_has_gen & chosen_safe
            nt_nongen = nt_disc_vs_r & (~chosen_safe)

            lp = st.round_state.last_player.astype(jnp.int32)
            actor_in_riichi = st.players.riichi[jnp.arange(Bn), cpl]
            me_dealt_in = alive & (~is_me) & (a == int(Action.RON)) & (lp == seat)
            me_dealt_into_riichi = me_dealt_in & actor_in_riichi
            me_dealt_nongen_into_r = me_dealt_into_riichi & prev_nongen_vs_r

            # Update pending flag: set when challenger makes a non-genbutsu non-tenpai discard vs riichi;
            # cleared whenever another discard happens
            next_prev_nongen = jnp.where(alive & is_disc, nt_nongen, prev_nongen_vs_r)

            ev4 = jnp.stack([
                alive & is_me & ((a == int(Action.TSUMO)) | (a == int(Action.RON))),
                me_dealt_in,
                alive & is_me & (a == int(Action.RIICHI)),
                alive & is_me & (a >= int(Action.PON)) & (a <= int(Action.CHI_R_RED)),
            ], axis=-1)
            add4 = (ev4 & ~kflag).astype(jnp.int32)
            kflag = kflag | ev4

            add_def = jnp.stack([
                nt_disc_vs_r, nt_has_gen, nt_gen, nt_nongen, me_dealt_nongen_into_r, me_dealt_into_riichi,
            ], axis=-1).astype(jnp.int32)
            cnt = cnt + jnp.concatenate([add4, add_def], axis=-1)

            keys = jax.vmap(jax.random.fold_in)(skeys, kc + 1)
            st_n = jax.vmap(env.step)(st, a, keys)
            kch = kyoku_changed(st, st_n)
            kflag = kflag & ~kch[:, None]
            next_prev_nongen = next_prev_nongen & (~kch)
            kc = kc + kch.astype(jnp.int32)
            return st_n, kc, i + 1, cnt, kflag, next_prev_nongen

        init = (
            st0,
            jnp.zeros((Bn,), jnp.int32),
            jnp.int32(0),
            jnp.zeros((Bn, N_CNT), jnp.int32),
            jnp.zeros((Bn, 4), bool),
            jnp.zeros((Bn,), bool),
        )
        st_f, kc_f, n_steps, cnt_f, _, _ = jax.lax.while_loop(cond, body, init)
        rk_probs = jax.vmap(rank_soft_labels)(st_f.round_state.score)  # (Bn, 4, 4)
        me_rk_prob = rk_probs[jnp.arange(Bn), seat]  # (Bn, 4)
        return me_rk_prob, st_f.terminated, kc_f + 1, cnt_f, n_steps

    return run_chunk, chal_desc, base_desc


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--challenger', type=str, required=True)
    ap.add_argument('--baseline', type=str, required=True)
    ap.add_argument('--seeds', type=int, default=1024, help='Duplicate wall seeds (x4 seats = hanchans)')
    ap.add_argument('--chunk-seeds', type=int, default=256)
    ap.add_argument('--seed-base', type=int, default=70_000_000,
                    help='disjoint from training eval (90M) and Mortal dev (1M)')
    ap.add_argument('--challenger-risk-alpha', type=float, default=0.0)
    ap.add_argument('--baseline-risk-alpha', type=float, default=0.0)
    ap.add_argument('--risk-alpha-sh1', type=float, default=-1.0, help='alpha at 1-shanten (<0: same as risk alpha)')
    ap.add_argument('--risk-alpha-tenpai', type=float, default=0.0)
    ap.add_argument('--risk-threat-thresh', type=float, default=0.0)
    ap.add_argument('--call-shanten-guard', choices=GUARD_MODES, default='off',
                    help='challenger: mask PON/CHI/OPEN_KAN that do not lower shanten (see call_shanten.py)')
    ap.add_argument('--baseline-call-shanten-guard', choices=GUARD_MODES, default='off')
    ap.add_argument('--max-steps', type=int, default=3000)
    ap.add_argument('--out-json', type=str, default='')
    args = ap.parse_args()
    provenance = {'git': git_provenance(_HERE), 'script_sha256': sha256_file(__file__),
                  'module_sha256s': module_sha256s(_HERE),
                  'mahjax': mahjax_provenance('red_4p', ['half']),
                  'challenger_sha256': sha256_file(args.challenger), 'baseline_sha256': sha256_file(args.baseline)}

    t0 = time.perf_counter()
    chal_p = _load_pkl(args.challenger)
    base_p = _load_pkl(args.baseline)
    sc = load_shanten_cache_flat()
    risk_kw = {'risk_alpha_sh1': args.risk_alpha_sh1, 'risk_alpha_tenpai': args.risk_alpha_tenpai,
               'risk_threat_thresh': args.risk_threat_thresh}
    run_chunk, chal_desc, base_desc = build_ladder_chunk(
        chal_p, base_p, args.challenger_risk_alpha, args.baseline_risk_alpha, args.max_steps, risk_kw=risk_kw,
        chal_guard=args.call_shanten_guard, base_guard=args.baseline_call_shanten_guard)

    all_probs, all_term, all_kyoku, all_cnt = [], [], [], []
    max_st = 0
    for s0 in range(0, args.seeds, args.chunk_seeds):
        n_s = min(args.chunk_seeds, args.seeds - s0)
        skeys = jax.vmap(jax.random.PRNGKey)(jnp.arange(s0, s0 + n_s, dtype=jnp.int32) + args.seed_base)
        probs, term, kyoku, cnt, nst = run_chunk(chal_p, base_p, skeys, sc)
        jax.block_until_ready(probs)
        all_probs.append(np.asarray(probs))
        all_term.append(np.asarray(term))
        all_kyoku.append(np.asarray(kyoku))
        all_cnt.append(np.asarray(cnt))
        max_st = max(max_st, int(nst))

    probs = np.concatenate(all_probs, axis=0)  # (4*S, 4)
    term = np.concatenate(all_term, axis=0)
    kyoku = np.concatenate(all_kyoku, axis=0)
    cnt = np.concatenate(all_cnt, axis=0)

    ranks_1_4 = probs @ np.array([1.0, 2.0, 3.0, 4.0])
    pts = probs @ TENHOU_PT
    S = args.seeds
    block_ranks = ranks_1_4.reshape(S, 4).mean(axis=1)
    block_pts = pts.reshape(S, 4).mean(axis=1)

    rng = np.random.default_rng(20261204)
    idx = rng.integers(0, S, size=(10000, S))
    boot_r = block_ranks[idx].mean(axis=1)
    boot_p = block_pts[idx].mean(axis=1)
    r_ci = [float(np.percentile(boot_r, 2.5)), float(np.percentile(boot_r, 97.5))]
    p_ci = [float(np.percentile(boot_p, 2.5)), float(np.percentile(boot_p, 97.5))]
    p_two = float(2.0 * min(np.mean(boot_r >= 2.5), np.mean(boot_r <= 2.5)))

    tot_kyoku = int(kyoku.sum())
    csum = cnt.sum(axis=0).astype(np.int64)
    nt_disc = int(csum[4])
    nt_has_gen = int(csum[5])
    nt_gen = int(csum[6])
    nt_nongen = int(csum[7])
    dl_nongen = int(csum[8])
    dl_r_any = int(csum[9])

    elapsed = time.perf_counter() - t0
    report = {
        'args': vars(args),
        'call_shanten_guard': {'challenger': args.call_shanten_guard, 'baseline': args.baseline_call_shanten_guard},
        'challenger': {'path': args.challenger, 'desc': chal_desc, 'risk_alpha': args.challenger_risk_alpha,
                       'arch': infer_arch_v2(chal_p), 'params': count_params(chal_p)},
        'baseline': {'path': args.baseline, 'desc': base_desc, 'risk_alpha': args.baseline_risk_alpha,
                     'arch': infer_arch_v2(base_p), 'params': count_params(base_p)},
        'risk_decode': risk_kw,
        'protocol': {'seeds': S, 'hanchans': 4 * S, 'seed_base': args.seed_base,
                     'completed_hanchans': int(term.sum()), 'max_steps_used': max_st},
        'stats': {
            'mean_rank': round(float(block_ranks.mean()), 5),
            'rank_ci95_bootstrap': [round(x, 5) for x in r_ci],
            'mean_tenhou_pt': round(float(block_pts.mean()), 4),
            'tenhou_pt_ci95_bootstrap': [round(x, 4) for x in p_ci],
            'p_two_sided_vs_2.5': round(p_two, 5),
            'rank_rate_1234': [round(float(x), 5) for x in probs.mean(axis=0)],
        },
        'telemetry': {
            'kyoku': tot_kyoku,
            'win_rate': round(float(csum[0]) / max(tot_kyoku, 1), 5),
            'deal_in_rate': round(float(csum[1]) / max(tot_kyoku, 1), 5),
            'riichi_rate': round(float(csum[2]) / max(tot_kyoku, 1), 5),
            'call_rate': round(float(csum[3]) / max(tot_kyoku, 1), 5),
            'defense_vs_opp_riichi': {
                'nontenpai_discards': nt_disc,
                'nontenpai_has_genbutsu': nt_has_gen,
                'nontenpai_genbutsu_choice_rate': round(nt_gen / max(nt_has_gen, 1), 5),
                'nontenpai_nongenbutsu_discards': nt_nongen,
                'dealin_from_nontenpai_nongenbutsu_cnt': dl_nongen,
                'dealin_rate_per_nongenbutsu_discard': round(dl_nongen / max(nt_nongen, 1), 5),
                'dealin_into_riichi_any_cnt': dl_r_any,
                'dealin_into_riichi_per_kyoku': round(dl_r_any / max(tot_kyoku, 1), 5),
            },
        },
        'devices': [str(d) for d in jax.devices()],
        'elapsed_sec': round(elapsed, 2),
        'provenance': provenance,
    }
    print(f'[LADDER] {4 * S} hanchans ({S} seeds) in {elapsed:.1f}s | '
          f'rank={report["stats"]["mean_rank"]:.4f} CI={report["stats"]["rank_ci95_bootstrap"]} '
          f'pt={report["stats"]["mean_tenhou_pt"]:+.2f} CI={report["stats"]["tenhou_pt_ci95_bootstrap"]} | '
          f'win={report["telemetry"]["win_rate"]:.3f} dealin={report["telemetry"]["deal_in_rate"]:.3f} '
          f'riichi={report["telemetry"]["riichi_rate"]:.3f} call={report["telemetry"]["call_rate"]:.3f} | '
          f'genbutsu={report["telemetry"]["defense_vs_opp_riichi"]["nontenpai_genbutsu_choice_rate"]:.3f} '
          f'nongen_dl={report["telemetry"]["defense_vs_opp_riichi"]["dealin_rate_per_nongenbutsu_discard"]:.4f}',
          flush=True)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
