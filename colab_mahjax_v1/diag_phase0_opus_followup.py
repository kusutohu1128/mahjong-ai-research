"""Zero-training Phase 0 follow-up diagnostics requested in Claude Opus v7 design review.

Computes:
  1) D0-f (full 4,000 logs of `logs_dev1000_t1p_treat_a0`):
     - Yakuhai pair pon opportunity rate (Mahjax vs Mortal): when holding >=2 of a yakuhai
       while non-riichi and an opponent discards it (non-haitei), how often do they pon?
     - First-call / all-call yaku status breakdown + open ryukyoku no-yaku tenpai share.
  2) Replay of `400` games (100 blocks, `1100000..1100099`) querying BOTH `T2b-Treat` (`guard=v2`)
     and frozen Mortal V4 (CUDA) at every non-forced Mahjax decision node:
     - Opus 1-b: raw Q-regret vs node-std-normalized & node-range-normalized Q-regret vs disagree count
       across the 7 buckets (`Discard_closed_early(t<=5,sh>=2)`, `midlate`, `1sh`, `vs_Riichi`,
       `open_hand`, `Call_vs_Pass`, `Riichi_node`).
     - Opus 1-e: `p_top1 > 0.99` vs `<= 0.99` cross-tab (count, frac, disagree_rate, Q-regret share).
     - Exact `guard_v2` block count on call nodes (including whether any yakuhai pon was blocked).
"""
from __future__ import annotations

import glob
import gzip
import json
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from diag_yaku_audit_dev1000 import _t, _process_file as _yaku_process_file

LOG_DIR = _HERE / 'logs_dev1000_t1p_treat_a0'
ACTOR_PATH = _HERE / 't2b_treat_v6_guardv2_crn_2h' / 'actor_params_Bplusplus_v2.pkl'
OUT_JSON = _HERE / 'diag_phase0_opus_followup.json'

_WIND_STR = {'E': 0, 'S': 1, 'W': 2, 'N': 3}


def _scan_pon_opps_file(fp: str) -> dict:
    """Count yakuhai pair pon opportunities (non-riichi, >=2 held, not last discard) for Mahjax vs Mortal."""
    out = {
        'mahjax': {'opp': 0, 'pon': 0, 'opp_seen0': 0, 'pon_seen0': 0},
        'mortal': {'opp': 0, 'pon': 0, 'opp_seen0': 0, 'pon_seen0': 0},
    }
    with gzip.open(fp, 'rt') as f:
        evs = [json.loads(line) for line in f if line.strip()]
    names = next((e.get('names', []) for e in evs if e.get('type') == 'start_game'), [])
    who_of = ['mahjax' if s < len(names) and names[s] == 'mahjax' else 'mortal' for s in range(4)]

    hands = None
    riichi = [False] * 4
    oya = 0
    bakaze = 0
    seen_tiles = np.zeros(34, np.int32)
    live_rem = 70

    for idx, ev in enumerate(evs):
        tp = ev.get('type')
        if tp == 'start_kyoku':
            bakaze = _WIND_STR[ev['bakaze']]
            oya = int(ev['oya'])
            hands = np.zeros((4, 34), np.int32)
            for s in range(4):
                for tile_s in ev['tehais'][s]:
                    hands[s, _t(tile_s)] += 1
            riichi = [False] * 4
            seen_tiles = np.zeros(34, np.int32)
            seen_tiles[_t(ev['dora_marker'])] += 1
            live_rem = 70
        elif hands is None:
            continue
        elif tp == 'tsumo':
            hands[int(ev['actor']), _t(ev['pai'])] += 1
            live_rem -= 1
        elif tp == 'dora':
            seen_tiles[_t(ev['dora_marker'])] += 1
        elif tp == 'reach_accepted':
            riichi[int(ev['actor'])] = True
        elif tp == 'dahai':
            s_disc = int(ev['actor'])
            tid = _t(ev['pai'])
            hands[s_disc, tid] -= 1
            seen_tiles[tid] += 1
            # Check if next event is a pon or ron by someone else
            nxt = evs[idx + 1] if idx + 1 < len(evs) else {}
            nxt_tp = nxt.get('type')
            nxt_actor = int(nxt.get('actor', -1)) if nxt_tp in ('pon', 'chi', 'daiminkan', 'hora') else -1
            if live_rem > 0 and tid >= 27 and nxt_tp != 'hora':
                for s in range(4):
                    if s == s_disc or riichi[s]:
                        continue
                    seat_wind = (s - oya) % 4
                    yakuhai_ids = {31, 32, 33, 27 + seat_wind, 27 + bakaze}
                    if tid in yakuhai_ids and hands[s, tid] == 2:
                        side = who_of[s]
                        took_pon = 1 if (nxt_tp == 'pon' and nxt_actor == s) else 0
                        out[side]['opp'] += 1
                        out[side]['pon'] += took_pon
                        # Also record unseen before discard (seen_tiles[tid] - 1 == 0 means first seen)
                        if seen_tiles[tid] - 1 == 0:
                            out[side]['opp_seen0'] += 1
                            out[side]['pon_seen0'] += took_pon
        elif tp in ('chi', 'pon', 'daiminkan'):
            s = int(ev['actor'])
            for c in ev['consumed']:
                hands[s, _t(c)] -= 1
        elif tp == 'ankan':
            s = int(ev['actor'])
            for c in ev['consumed']:
                hands[s, _t(c)] -= 1
        elif tp == 'kakan':
            hands[int(ev['actor']), _t(ev['pai'])] -= 1
        elif tp == 'end_kyoku':
            hands = None
    return out


def mahjax_to_mortal_action(a: int, last_draw: int, evm) -> int:
    a = int(a)
    if 0 <= a < 37:
        return a
    if a == evm.A_TSUMOGIRI:
        return int(last_draw)
    if 37 <= a < 71 or a == evm.A_OPEN_KAN:
        return 42
    if a == evm.A_RIICHI:
        return 37
    if a in (evm.A_TSUMO, evm.A_RON):
        return 43
    if a in (evm.A_PON, evm.A_PON_RED):
        return 41
    if a in (78, 79):
        return 38
    if a in (80, 81):
        return 39
    if a in (82, 83):
        return 40
    if a == evm.A_PASS:
        return 45
    if a == evm.A_KYUUSHU:
        return 44
    return -1


def run_d0f_logs(files):
    t0 = time.perf_counter()
    with mp.Pool(min(12, os.cpu_count() or 4)) as pool:
        yaku_parts = pool.map(_yaku_process_file, files, chunksize=64)
        pon_parts = pool.map(_scan_pon_opps_file, files, chunksize=64)

    yaku_agg = {}
    pon_agg = {
        'mahjax': {'opp': 0, 'pon': 0, 'opp_seen0': 0, 'pon_seen0': 0},
        'mortal': {'opp': 0, 'pon': 0, 'opp_seen0': 0, 'pon_seen0': 0},
    }
    for side in ('mahjax', 'mortal'):
        yaku_agg[side] = {
            'kyoku': 0, 'open_kyoku': 0,
            'all_calls': {k: [0, 0, 0, 0.0] for k in ('yaku_confirmed', 'yaku_plausible', 'yaku_dead_or_remote')},
            'first_call': {k: [0, 0, 0, 0.0] for k in ('yaku_confirmed', 'yaku_plausible', 'yaku_dead_or_remote')},
            'open_end_states': {k: 0 for k in ('won', 'dealin', 'ryukyoku_tenpai_yaku', 'ryukyoku_tenpai_noyaku', 'ryukyoku_noten', 'other_win')},
        }
        for pt in yaku_parts:
            s = pt[side]
            yaku_agg[side]['kyoku'] += s['kyoku']
            yaku_agg[side]['open_kyoku'] += s['open_kyoku']
            for bk in ('all_calls', 'first_call'):
                for k in yaku_agg[side][bk]:
                    for j in range(4):
                        yaku_agg[side][bk][k][j] += s[bk][k][j]
            for k in yaku_agg[side]['open_end_states']:
                yaku_agg[side]['open_end_states'][k] += s['open_end_states'][k]
        for pp in pon_parts:
            for k in pon_agg[side]:
                pon_agg[side][k] += pp[side][k]

    res = {'elapsed_sec': round(time.perf_counter() - t0, 2), 'yakuhai_pair_pon': {}, 'yaku_audit_a0': {}}
    for side in ('mahjax', 'mortal'):
        pa = pon_agg[side]
        res['yakuhai_pair_pon'][side] = {
            **pa,
            'pon_rate': round(pa['pon'] / max(pa['opp'], 1), 4),
            'pon_rate_seen0': round(pa['pon_seen0'] / max(pa['opp_seen0'], 1), 4),
        }
        s = yaku_agg[side]
        sr = {'kyoku': s['kyoku'], 'open_kyoku': s['open_kyoku'], 'open_rate': round(s['open_kyoku'] / max(s['kyoku'], 1), 4)}
        for bk in ('first_call', 'all_calls'):
            tot_n = sum(v[0] for v in s[bk].values())
            sr[bk] = {'total_calls': tot_n}
            for k, (n, w, di, net) in s[bk].items():
                sr[bk][k] = {
                    'n': n, 'share': round(n / max(tot_n, 1), 4),
                    'win_rate': round(w / max(n, 1), 4), 'dealin_rate': round(di / max(n, 1), 4),
                    'net_pts': round(net / max(n, 1), 1),
                }
        es = s['open_end_states']
        ryu_ten = es['ryukyoku_tenpai_yaku'] + es['ryukyoku_tenpai_noyaku']
        sr['open_end_states'] = {**es, 'ryukyoku_tenpai_noyaku_share': round(es['ryukyoku_tenpai_noyaku'] / max(ryu_ten, 1), 4)}
        res['yaku_audit_a0'][side] = sr
    return res


def run_q_and_saturation_replay(files_400h):
    import eval_vs_mortal_libriichi as evm
    import libriichi
    t0 = time.perf_counter()
    policy = evm.MahjaxPolicy(str(ACTOR_PATH), call_shanten_guard='advance_normal_or_yakuhai')
    policy_raw = evm.MahjaxPolicy(str(ACTOR_PATH), call_shanten_guard='off')
    policy.warmup()
    policy_raw.warmup()
    mortal_eng, _ = evm.load_mortal_engine(evm.default_mortal_ckpt(), False, 'cuda')
    mortal_eng.boltzmann_epsilon = 0.0

    bot = evm.MahjaxMjaiBot(policy, record_latency=False)

    # Collect (pub, mortal_obs, mortal_mask, bucket, is_call_node, seat, bakaze, oya)
    records = []
    guard_stats = {'call_nodes': 0, 'blocked_yakuhai_pon': 0, 'argmax_changed': 0}

    for fp in files_400h:
        with gzip.open(fp, 'rt') as f:
            evs = [json.loads(line) for line in f if line.strip()]
        names = next((e.get('names', []) for e in evs if e.get('type') == 'start_game'), [])
        if 'mahjax' not in names:
            continue
        seat = names.index('mahjax')
        tr = evm.PublicTracker(seat)
        ps = libriichi.state.PlayerState(seat)

        bakaze = 0
        oya = 0
        for idx, ev in enumerate(evs):
            ev_clean = {k: v for k, v in ev.items() if k != 'meta'}
            tp = ev_clean.get('type')
            if tp == 'start_kyoku':
                bakaze = _WIND_STR[ev_clean['bakaze']]
                oya = int(ev_clean['oya'])
            tr.process(ev_clean)
            ps.update(json.dumps(ev_clean))

            nxt = evs[idx + 1] if idx + 1 < len(evs) else None
            if nxt is None or tp in ('start_game', 'start_kyoku', 'end_kyoku', 'end_game', 'hora', 'ryukyoku', 'reach_accepted', 'dora'):
                continue
            cans = ps.last_cans
            if not (cans.can_discard or cans.can_chi_low or cans.can_chi_mid or cans.can_chi_high
                    or cans.can_pon or cans.can_daiminkan):
                continue

            hwr = evm.hwr_from_player_state(ps)
            furiten = bool(ps.at_furiten)
            cur_sh = int(ps.shanten)
            if cans.can_discard:
                stages, _ = bot._discard_node(ps, tr, seat, hwr)
                is_call_node = False
                is_riichi_choice = bool(cans.can_riichi and not ps.self_riichi_declared)
            else:
                stages, _ = bot._call_node(ps, tr, seat, hwr, furiten)
                is_call_node = True
                is_riichi_choice = False

            for cands, last_draw, tgt, stage_fur in stages:
                if len(cands) <= 1:
                    continue
                if is_call_node and evm.A_RON in cands:
                    continue
                obs_m, mask_m = ps.encode_obs(4, False)
                m_mask = np.zeros(evm.NUM_ACTIONS, bool)
                m_mask[list(cands)] = True
                pub = tr.pub_arrays(hwr, last_draw, tgt, m_mask, stage_fur)

                if is_call_node:
                    bucket = 'Call_vs_Pass'
                elif is_riichi_choice:
                    bucket = 'Riichi_node'
                elif bool(np.any(tr.riichi[[j for j in range(4) if j != seat]])):
                    bucket = 'Discard_vs_Riichi(tenpai)' if cur_sh <= 0 else 'Discard_vs_Riichi(non-tenpai)'
                elif not tr.concealed[seat]:
                    bucket = 'Discard_open_hand'
                else:
                    turn = int(pub['discard_counts'][seat])
                    if cur_sh <= 1:
                        bucket = 'Discard_closed_1shanten'
                    elif turn <= 5:
                        bucket = 'Discard_closed_early(t<=5,sh>=2)'
                    else:
                        bucket = 'Discard_closed_midlate(sh>=2)'

                records.append((pub, obs_m, np.asarray(mask_m, bool), bucket, is_call_node, seat, bakaze, oya))

    print(f'[FOLLOWUP] Collected {len(records)} Mahjax decision nodes from {len(files_400h)} games in {time.perf_counter()-t0:.1f}s', flush=True)

    # Batch evaluate MahjaxPolicy (guard=v2 & off) and Mortal V4 CUDA
    B = 128
    probs_v2 = []
    acts_v2 = []
    acts_raw = []
    mortal_qs = []

    for i0 in range(0, len(records), B):
        chunk = records[i0:i0 + B]
        pubs = [r[0] for r in chunk]
        a_v2, ml_v2 = policy.decide(pubs)
        a_off, ml_off = policy_raw.decide(pubs)
        # Softmax over legal actions
        ml_v2_f = np.where(np.isfinite(ml_v2), ml_v2, -1e9)
        ml_v2_f = ml_v2_f - ml_v2_f.max(axis=1, keepdims=True)
        ex = np.exp(ml_v2_f)
        # Mask out -inf positions explicitly
        legal = np.stack([p['legal_action_mask'] for p in pubs])
        ex = np.where(legal, ex, 0.0)
        p_v2 = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
        probs_v2.append(p_v2)
        acts_v2.append(a_v2)
        acts_raw.append(a_off)

        obs_b = [r[1] for r in chunk]
        mask_b = [r[2] for r in chunk]
        _, qs, _, _ = mortal_eng.react_batch(obs_b, mask_b, None)
        mortal_qs.extend(qs)

    probs_v2 = np.concatenate(probs_v2, axis=0)
    acts_v2 = np.concatenate(acts_v2, axis=0)
    acts_raw = np.concatenate(acts_raw, axis=0)

    # Compute shanten for closed/vs-riichi discard nodes using fast_mahjax
    buckets = defaultdict(lambda: {
        'n': 0, 'disagree': 0, 'raw_regret': 0.0, 'std_regret': 0.0, 'rng_regret': 0.0,
        'sat_n': 0, 'sat_disagree': 0, 'sat_raw_regret': 0.0,
        'nonsat_n': 0, 'nonsat_disagree': 0, 'nonsat_raw_regret': 0.0,
    })
    sat_split = defaultdict(lambda: {
        'sat': {'n': 0, 'disagree': 0, 'raw_regret': 0.0},
        'nonsat': {'n': 0, 'disagree': 0, 'raw_regret': 0.0},
    })

    for idx, (pub, _, mask_m, bucket, is_call_node, seat, bakaze, oya) in enumerate(records):
        a_v2 = int(acts_v2[idx])
        a_raw = int(acts_raw[idx])
        ld = int(pub['last_draw'])
        tgt = int(pub['target'])
        if is_call_node:
            guard_stats['call_nodes'] += 1
            if a_v2 != a_raw:
                guard_stats['argmax_changed'] += 1
            # Check if guard blocked yakuhai pon
            raw_m = pub['legal_action_mask']
            # Call guard blocks only call actions 75..83; compare ml_off vs ml_v2 directly via table
            # Since guard only drops nonadvancing non-yakuhai calls, check yakuhai pon explicitly:
            tt = evm.fold(tgt)
            seat_wind = (seat - oya) % 4
            if tt in {31, 32, 33, 27 + seat_wind, 27 + bakaze} and raw_m[evm.A_PON]:
                # If a_raw was PON and a_v2 != PON, yakuhai pon was blocked!
                if a_raw in (evm.A_PON, evm.A_PON_RED) and a_v2 not in (evm.A_PON, evm.A_PON_RED):
                    guard_stats['blocked_yakuhai_pon'] += 1

        m_act = mahjax_to_mortal_action(a_v2, ld, evm)
        if m_act < 0 or not mask_m[m_act]:
            continue
        q = np.asarray(mortal_qs[idx], np.float64)
        q_leg = q[mask_m]
        if len(q_leg) < 2:
            continue
        q_best = float(q_leg.max())
        q_worst = float(q_leg.min())
        q_std = max(float(q_leg.std()), 0.1)
        q_rng = max(q_best - q_worst, 0.1)
        best_idx = int(np.where(mask_m)[0][np.argmax(q_leg)])
        reg = max(0.0, q_best - float(q[m_act]))
        dis = 1 if m_act != best_idx else 0

        p_top1 = float(probs_v2[idx].max())
        is_sat = p_top1 > 0.99

        b = buckets[bucket]
        b['n'] += 1
        b['disagree'] += dis
        b['raw_regret'] += reg
        b['std_regret'] += reg / q_std
        b['rng_regret'] += reg / q_rng
        pk = 'sat' if is_sat else 'nonsat'
        b[f'{pk}_n'] += 1
        b[f'{pk}_disagree'] += dis
        b[f'{pk}_raw_regret'] += reg

        # Coarse category for 1-e
        if bucket == 'Call_vs_Pass':
            ck = 'Call_vs_Pass'
        elif bucket == 'Riichi_node':
            ck = 'Riichi_node'
        else:
            ck = 'Discard(no-rii)'
        sat_split[ck][pk]['n'] += 1
        sat_split[ck][pk]['disagree'] += dis
        sat_split[ck][pk]['raw_regret'] += reg

    tot_n = sum(v['n'] for v in buckets.values())
    tot_dis = sum(v['disagree'] for v in buckets.values())
    tot_raw = sum(v['raw_regret'] for v in buckets.values())
    tot_std = sum(v['std_regret'] for v in buckets.values())
    tot_rng = sum(v['rng_regret'] for v in buckets.values())

    summary_buckets = {}
    for k, v in sorted(buckets.items(), key=lambda kv: -kv[1]['raw_regret']):
        n = max(v['n'], 1)
        summary_buckets[k] = {
            'n': v['n'],
            'disagree_rate': round(v['disagree'] / n, 4),
            'disagree_share': round(v['disagree'] / max(tot_dis, 1), 4),
            'raw_regret': round(v['raw_regret'], 1),
            'raw_share': round(v['raw_regret'] / max(tot_raw, 1e-9), 4),
            'std_norm_share': round(v['std_regret'] / max(tot_std, 1e-9), 4),
            'rng_norm_share': round(v['rng_regret'] / max(tot_rng, 1e-9), 4),
            'mean_raw_regret': round(v['raw_regret'] / n, 4),
        }

    summary_1e = {}
    for ck, d in sat_split.items():
        cn = d['sat']['n'] + d['nonsat']['n']
        creg = d['sat']['raw_regret'] + d['nonsat']['raw_regret']
        summary_1e[ck] = {
            'n': cn,
            'sat_frac': round(d['sat']['n'] / max(cn, 1), 4),
            'sat_disagree_rate': round(d['sat']['disagree'] / max(d['sat']['n'], 1), 4),
            'nonsat_disagree_rate': round(d['nonsat']['disagree'] / max(d['nonsat']['n'], 1), 4),
            'sat_regret_share_within': round(d['sat']['raw_regret'] / max(creg, 1e-9), 4),
            'sat_regret': round(d['sat']['raw_regret'], 1),
            'nonsat_regret': round(d['nonsat']['raw_regret'], 1),
        }

    return {
        'elapsed_sec': round(time.perf_counter() - t0, 2),
        'total_nodes': tot_n,
        'total_raw_regret': round(tot_raw, 1),
        'guard_v2_stats': guard_stats,
        'buckets_1b': summary_buckets,
        'saturation_1e': summary_1e,
    }


def main():
    files = sorted(str(p) for p in LOG_DIR.glob('*.json.gz.done'))
    print(f'[FOLLOWUP] Found {len(files)} logs in {LOG_DIR}', flush=True)
    d0f = run_d0f_logs(files)
    print('[D0-f]', json.dumps(d0f, indent=2), flush=True)

    # First 100 blocks = 400 games (`1100000..1100099`)
    files_400h = [f for f in files if int(Path(f).name.split('_')[0]) < 1100100]
    replay = run_q_and_saturation_replay(files_400h)
    out = {'d0f': d0f, 'replay_t2b_treat_400h': replay}
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print('[REPLAY 1-b & 1-e]', json.dumps(replay, indent=2), flush=True)
    print(f'[FOLLOWUP] Saved -> {OUT_JSON}', flush=True)


if __name__ == '__main__':
    main()
