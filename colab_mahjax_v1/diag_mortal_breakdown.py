"""Diagnostic A-3: Situational breakdown of libriichi Mortal V4 mjai logs (Mahjax vs Mortal).

Analyzes:
  1. Deal-in breakdown by opponent state (Riichi / Dama / Open) & own state (Riichi / Open / Concealed-shanten)
  2. Defense vs opponent Riichi: genbutsu choice rate when holding genbutsu, deal-in per discard
  3. Riichi quality: win/dealin/ryukyoku rates, net pts, wait tile count (good wait vs bad wait)
  4. Call (furo) quality: win/dealin/ryukyoku rates, avg win/dealin pts, net pts
  5. Oya/Ko & East/South/All-Last breakdown
  6. Paired bootstrap comparison between two checkpoints on identical blocks
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from mahjax.ui.mjai import mjai_to_tile  # noqa: E402
from fast_mahjax import load_shanten_cache_flat  # noqa: E402

BOT_NAME = 'mahjax'


def fold34(tile_id: int) -> int:
    if tile_id == 34:
        return 4
    if tile_id == 35:
        return 13
    if tile_id == 36:
        return 22
    return tile_id


def is_standard_complete(c: np.ndarray, n_melds_left: int) -> bool:
    """Fast recursive check if 34-tile counts form n_melds_left sets + 1 pair."""
    # Check honors first (27..33)
    pair_used = False
    for t in range(27, 34):
        v = int(c[t])
        if v == 0 or v == 3:
            continue
        elif v == 2:
            if pair_used:
                return False
            pair_used = True
        else:
            return False

    def suit_ok(arr, need_pair):
        # arr: length 9
        s = sum(arr)
        if s == 0:
            return not need_pair
        if need_pair:
            for i in range(9):
                if arr[i] >= 2:
                    arr[i] -= 2
                    if suit_ok(arr, False):
                        arr[i] += 2
                        return True
                    arr[i] += 2
            return False
        # No pair needed: greedily peel triplets/sequences from first non-zero
        i = 0
        while i < 9 and arr[i] == 0:
            i += 1
        if i == 9:
            return True
        if arr[i] >= 3:
            arr[i] -= 3
            if suit_ok(arr, False):
                arr[i] += 3
                return True
            arr[i] += 3
        if i <= 6 and arr[i + 1] > 0 and arr[i + 2] > 0:
            arr[i] -= 1
            arr[i + 1] -= 1
            arr[i + 2] -= 1
            if suit_ok(arr, False):
                arr[i] += 1
                arr[i + 1] += 1
                arr[i + 2] += 1
                return True
            arr[i] += 1
            arr[i + 1] += 1
            arr[i + 2] += 1
        return False

    suits = [c[0:9].tolist(), c[9:18].tolist(), c[18:27].tolist()]
    rems = [sum(s) % 3 for s in suits]
    if pair_used:
        if any(r != 0 for r in rems):
            return False
        return all(suit_ok(s, False) for s in suits)
    else:
        if rems.count(2) != 1 or rems.count(1) != 0:
            return False
        return all(suit_ok(s, r == 2) for s, r in zip(suits, rems))


def is_complete_hand(c: np.ndarray, n_open_melds: int) -> bool:
    if n_open_melds == 0:
        # Chiitoi
        if int((c == 2).sum()) == 7:
            return True
        # Kokushi
        yaochu = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33]
        if all(c[t] >= 1 for t in yaochu) and sum(c[t] for t in yaochu) == 14:
            return True
    return is_standard_complete(c, 4 - n_open_melds)


def winning_tiles_of_13(c13: np.ndarray, n_open_melds: int) -> list[int]:
    """Return list of 34-tile indices that complete the 13-tile hand."""
    waits = []
    for t in range(34):
        if c13[t] >= 4:
            continue
        c13[t] += 1
        if is_complete_hand(c13, n_open_melds):
            waits.append(t)
        c13[t] -= 1
    return waits


def is_tenpai_14(c14: np.ndarray, n_open_melds: int) -> bool:
    for t in range(34):
        if c14[t] > 0:
            c14[t] -= 1
            ok = len(winning_tiles_of_13(c14, n_open_melds)) > 0
            c14[t] += 1
            if ok:
                return True
    return False


def analyze_logs(log_dir: str) -> dict:
    files = sorted(glob.glob(os.path.join(log_dir, '*.json.gz*')))
    if not files:
        raise FileNotFoundError(f'No log files in {log_dir}')

    stats = {w: defaultdict(float) for w in ('mahjax', 'mortal')}

    for fp in files:
        with gzip.open(fp, 'rt') as fh:
            evs = [json.loads(line) for line in fh if line.strip()]
        names = evs[0].get('names', [])
        who_of = ['mahjax' if (s < len(names) and names[s] == BOT_NAME) else 'mortal' for s in range(4)]

        # Per-kyoku state
        hands = None
        n_melds = None
        riichi_acc = None
        riichi_decl = None
        genbutsu = None  # genbutsu[r] = set of 34-tile ids safe against player r
        visible = None   # counts of publicly visible 34-tiles (rivers + melds + dora)
        turn_count = None
        bakaze = 0
        kyoku_num = 1
        oya = 0
        called_flag = None
        riichi_flag = None
        kyoku_deltas = None
        kyoku_win = None
        kyoku_dealin = None
        kyoku_ryukyoku = False

        for ev in evs:
            t = ev.get('type')
            if t == 'start_kyoku':
                hands = [np.zeros(34, dtype=np.int32) for _ in range(4)]
                for s in range(4):
                    for pai in ev['tehais'][s]:
                        hands[s][fold34(mjai_to_tile(pai))] += 1
                n_melds = [0, 0, 0, 0]
                riichi_acc = [False, False, False, False]
                riichi_decl = [False, False, False, False]
                genbutsu = [set() for _ in range(4)]
                visible = np.zeros(34, dtype=np.int32)
                visible[fold34(mjai_to_tile(ev['dora_marker']))] += 1
                turn_count = [0, 0, 0, 0]
                bakaze = 'ESWN'.index(ev['bakaze'])
                kyoku_num = int(ev['kyoku'])
                oya = int(ev['oya'])
                called_flag = [False, False, False, False]
                riichi_flag = [False, False, False, False]
                kyoku_deltas = [0, 0, 0, 0]
                kyoku_win = [False, False, False, False]
                kyoku_dealin = [False, False, False, False]
                kyoku_ryukyoku = False
            elif hands is None:
                continue
            elif t == 'dora':
                visible[fold34(mjai_to_tile(ev['dora_marker']))] += 1
            elif t == 'tsumo':
                a = int(ev['actor'])
                hands[a][fold34(mjai_to_tile(ev['pai']))] += 1
            elif t == 'reach':
                a = int(ev['actor'])
                riichi_decl[a] = True
                riichi_flag[a] = True
            elif t == 'reach_accepted':
                a = int(ev['actor'])
                riichi_acc[a] = True
                riichi_decl[a] = False
                kyoku_deltas[a] -= 1000
                # Analyze riichi wait quality right after riichi declaration discard
                w = who_of[a]
                waits = winning_tiles_of_13(hands[a], n_melds[a])
                # Live remaining tiles from actor's perspective (4 - visible - own_hand)
                live = sum(max(0, 4 - int(visible[wt]) - int(hands[a][wt])) for wt in waits)
                stats[w]['riichi_count'] += 1
                stats[w]['riichi_turn_sum'] += turn_count[a]
                stats[w]['riichi_wait_types_sum'] += len(waits)
                stats[w]['riichi_wait_live_sum'] += live
                if live >= 6:
                    stats[w]['riichi_good_wait'] += 1
                elif live <= 4:
                    stats[w]['riichi_bad_wait'] += 1
            elif t == 'dahai':
                a = int(ev['actor'])
                tile34 = fold34(mjai_to_tile(ev['pai']))
                w = who_of[a]

                # Check defense vs opponent riichi BEFORE applying discard (if actor is NOT in riichi)
                opp_riichis = [r for r in range(4) if r != a and (riichi_acc[r] or riichi_decl[r])]
                if opp_riichis and not riichi_acc[a] and not riichi_decl[a]:
                    # Is actor tenpai?
                    own_tenpai = is_tenpai_14(hands[a], n_melds[a])
                    common_genbutsu = set.intersection(*(genbutsu[r] for r in opp_riichis))
                    held_tiles = [tt for tt in range(34) if hands[a][tt] > 0]
                    has_genbutsu = any(tt in common_genbutsu for tt in held_tiles)
                    chose_genbutsu = tile34 in common_genbutsu

                    bucket = 'vs_riichi_tenpai' if own_tenpai else 'vs_riichi_nontenpai'
                    stats[w][f'{bucket}_discards'] += 1
                    if has_genbutsu:
                        stats[w][f'{bucket}_has_genbutsu'] += 1
                        if chose_genbutsu:
                            stats[w][f'{bucket}_chose_genbutsu'] += 1
                    if not own_tenpai:
                        if n_melds[a] == 0:
                            stats[w]['vs_riichi_nontenpai_closed_discards'] += 1
                            if has_genbutsu:
                                stats[w]['vs_riichi_nontenpai_closed_has_gen'] += 1
                                if chose_genbutsu:
                                    stats[w]['vs_riichi_nontenpai_closed_chose_gen'] += 1
                        else:
                            stats[w]['vs_riichi_nontenpai_open_discards'] += 1
                            if has_genbutsu:
                                stats[w]['vs_riichi_nontenpai_open_has_gen'] += 1
                                if chose_genbutsu:
                                    stats[w]['vs_riichi_nontenpai_open_chose_gen'] += 1

                # Apply discard
                hands[a][tile34] -= 1
                visible[tile34] += 1
                turn_count[a] += 1
                genbutsu[a].add(tile34)
                for r in range(4):
                    if riichi_acc[r] or riichi_decl[r]:
                        genbutsu[r].add(tile34)
            elif t in ('chi', 'pon', 'daiminkan'):
                a = int(ev['actor'])
                called_flag[a] = True
                n_melds[a] += 1
                for c in ev.get('consumed', []):
                    tt = fold34(mjai_to_tile(c))
                    hands[a][tt] -= 1
                    visible[tt] += 1
            elif t == 'ankan':
                a = int(ev['actor'])
                n_melds[a] += 1
                for c in ev.get('consumed', []):
                    tt = fold34(mjai_to_tile(c))
                    hands[a][tt] -= 1
                    visible[tt] += 1
            elif t == 'kakan':
                a = int(ev['actor'])
                tt = fold34(mjai_to_tile(ev['pai']))
                hands[a][tt] -= 1
                visible[tt] += 1
            elif t == 'hora':
                a, tg = int(ev['actor']), int(ev['target'])
                d = ev.get('deltas') or [0, 0, 0, 0]
                for s in range(4):
                    kyoku_deltas[s] += int(d[s])
                kyoku_win[a] = True
                if a != tg:
                    kyoku_dealin[tg] = True
                    w_tg = who_of[tg]
                    # Opponent state (winner a)
                    if riichi_acc[a] or riichi_decl[a]:
                        opp_st = 'into_riichi'
                    elif called_flag[a]:
                        opp_st = 'into_open'
                    else:
                        opp_st = 'into_dama'
                    stats[w_tg][f'dealin_{opp_st}'] += 1
                    stats[w_tg][f'dealin_{opp_st}_pts'] += int(d[tg])

                    # Own state (loser tg)
                    if riichi_acc[tg] or riichi_decl[tg]:
                        own_st = 'while_riichi'
                    elif called_flag[tg]:
                        own_st = 'while_open'
                    else:
                        # Check if tg was tenpai (13 tiles in hand after discarding)
                        own_tp = len(winning_tiles_of_13(hands[tg], n_melds[tg])) > 0
                        own_st = 'while_closed_tenpai' if own_tp else 'while_closed_nontenpai'
                    stats[w_tg][f'dealin_{own_st}'] += 1
                    stats[w_tg][f'dealin_{own_st}_pts'] += int(d[tg])
            elif t == 'ryukyoku':
                kyoku_ryukyoku = True
                d = ev.get('deltas') or [0, 0, 0, 0]
                for s in range(4):
                    kyoku_deltas[s] += int(d[s])
            elif t == 'end_kyoku':
                for s in range(4):
                    w = who_of[s]
                    g = stats[w]
                    g['kyoku'] += 1
                    g['net_delta'] += kyoku_deltas[s]
                    if kyoku_win[s]:
                        g['win'] += 1
                        g['win_delta'] += kyoku_deltas[s]
                    if kyoku_dealin[s]:
                        g['dealin'] += 1
                        g['dealin_delta'] += kyoku_deltas[s]
                    # By style in this kyoku
                    if riichi_flag[s]:
                        g['rk_kyoku'] += 1
                        g['rk_net'] += kyoku_deltas[s]
                        if kyoku_win[s]:
                            g['rk_win'] += 1
                            g['rk_win_pts'] += kyoku_deltas[s]
                        if kyoku_dealin[s]:
                            g['rk_dealin'] += 1
                            g['rk_dealin_pts'] += kyoku_deltas[s]
                        if kyoku_ryukyoku:
                            g['rk_ryukyoku'] += 1
                    elif called_flag[s]:
                        g['call_kyoku'] += 1
                        g['call_net'] += kyoku_deltas[s]
                        if kyoku_win[s]:
                            g['call_win'] += 1
                            g['call_win_pts'] += kyoku_deltas[s]
                        if kyoku_dealin[s]:
                            g['call_dealin'] += 1
                            g['call_dealin_pts'] += kyoku_deltas[s]
                        if kyoku_ryukyoku:
                            g['call_ryukyoku'] += 1
                    else:
                        g['other_kyoku'] += 1
                        g['other_net'] += kyoku_deltas[s]
                        if kyoku_win[s]:
                            g['other_win'] += 1
                        if kyoku_dealin[s]:
                            g['other_dealin'] += 1
                    # Oya vs Ko
                    if s == oya:
                        g['oya_kyoku'] += 1
                        g['oya_net'] += kyoku_deltas[s]
                    else:
                        g['ko_kyoku'] += 1
                        g['ko_net'] += kyoku_deltas[s]
                    # East vs South vs All-Last
                    if bakaze == 0:
                        g['east_kyoku'] += 1
                        g['east_net'] += kyoku_deltas[s]
                    elif bakaze == 1 and kyoku_num == 4:
                        g['alllast_kyoku'] += 1
                        g['alllast_net'] += kyoku_deltas[s]
                    else:
                        g['south13_kyoku'] += 1
                        g['south13_net'] += kyoku_deltas[s]
                hands = None

    def summarize(g):
        k = max(g['kyoku'], 1.0)
        di = max(g['dealin'], 1.0)
        rk = max(g['rk_kyoku'], 1.0)
        rc = max(g['riichi_count'], 1.0)
        cl = max(g['call_kyoku'], 1.0)
        ot = max(g['other_kyoku'], 1.0)
        return {
            'kyoku': int(g['kyoku']),
            'net_pts_per_kyoku': round(g['net_delta'] / k, 1),
            'win_rate': round(g['win'] / k, 4),
            'dealin_rate': round(g['dealin'] / k, 4),
            'dealin_by_opp_state': {
                'into_riichi_cnt': int(g['dealin_into_riichi']),
                'into_riichi_frac': round(g['dealin_into_riichi'] / di, 4),
                'into_riichi_rate': round(g['dealin_into_riichi'] / k, 4),
                'into_open_cnt': int(g['dealin_into_open']),
                'into_open_frac': round(g['dealin_into_open'] / di, 4),
                'into_open_rate': round(g['dealin_into_open'] / k, 4),
                'into_dama_cnt': int(g['dealin_into_dama']),
                'into_dama_frac': round(g['dealin_into_dama'] / di, 4),
                'into_dama_rate': round(g['dealin_into_dama'] / k, 4),
            },
            'dealin_by_own_state': {
                'while_riichi_frac': round(g['dealin_while_riichi'] / di, 4),
                'while_open_frac': round(g['dealin_while_open'] / di, 4),
                'while_closed_tenpai_frac': round(g['dealin_while_closed_tenpai'] / di, 4),
                'while_closed_nontenpai_frac': round(g['dealin_while_closed_nontenpai'] / di, 4),
            },
            'defense_vs_opp_riichi': {
                'nontenpai_discards': int(g['vs_riichi_nontenpai_discards']),
                'nontenpai_genbutsu_choice_rate': round(
                    g['vs_riichi_nontenpai_chose_genbutsu'] / max(g['vs_riichi_nontenpai_has_genbutsu'], 1.0), 4),
                'nontenpai_closed_genbutsu_rate': round(
                    g['vs_riichi_nontenpai_closed_chose_gen'] / max(g['vs_riichi_nontenpai_closed_has_gen'], 1.0), 4),
                'nontenpai_open_genbutsu_rate': round(
                    g['vs_riichi_nontenpai_open_chose_gen'] / max(g['vs_riichi_nontenpai_open_has_gen'], 1.0), 4),
                'tenpai_genbutsu_choice_rate': round(
                    g['vs_riichi_tenpai_chose_genbutsu'] / max(g['vs_riichi_tenpai_has_genbutsu'], 1.0), 4),
            },
            'riichi_quality': {
                'rate': round(g['rk_kyoku'] / k, 4),
                'post_win_rate': round(g['rk_win'] / rk, 4),
                'post_dealin_rate': round(g['rk_dealin'] / rk, 4),
                'post_ryukyoku_rate': round(g['rk_ryukyoku'] / rk, 4),
                'net_pts_per_riichi': round(g['rk_net'] / rk, 1),
                'avg_turn': round(g['riichi_turn_sum'] / rc, 2),
                'avg_wait_types': round(g['riichi_wait_types_sum'] / rc, 2),
                'avg_wait_live_tiles': round(g['riichi_wait_live_sum'] / rc, 2),
                'good_wait_ge6_rate': round(g['riichi_good_wait'] / rc, 4),
                'bad_wait_le4_rate': round(g['riichi_bad_wait'] / rc, 4),
            },
            'call_quality': {
                'rate': round(g['call_kyoku'] / k, 4),
                'post_win_rate': round(g['call_win'] / cl, 4),
                'post_dealin_rate': round(g['call_dealin'] / cl, 4),
                'post_ryukyoku_rate': round(g['call_ryukyoku'] / cl, 4),
                'avg_win_pts': round(g['call_win_pts'] / max(g['call_win'], 1.0), 1),
                'avg_dealin_pts': round(g['call_dealin_pts'] / max(g['call_dealin'], 1.0), 1),
                'net_pts_per_call': round(g['call_net'] / cl, 1),
            },
            'closed_nonriichi_quality': {
                'rate': round(g['other_kyoku'] / k, 4),
                'win_rate': round(g['other_win'] / ot, 4),
                'dealin_rate': round(g['other_dealin'] / ot, 4),
                'net_pts_per_kyoku': round(g['other_net'] / ot, 1),
            },
            'situational_net_pts': {
                'oya': round(g['oya_net'] / max(g['oya_kyoku'], 1.0), 1),
                'ko': round(g['ko_net'] / max(g['ko_kyoku'], 1.0), 1),
                'east': round(g['east_net'] / max(g['east_kyoku'], 1.0), 1),
                'south1_3': round(g['south13_net'] / max(g['south13_kyoku'], 1.0), 1),
                'all_last': round(g['alllast_net'] / max(g['alllast_kyoku'], 1.0), 1),
            },
        }

    return {'mahjax': summarize(stats['mahjax']), 'mortal': summarize(stats['mortal'])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--log-dir-a', required=True)
    ap.add_argument('--name-a', default='v3_45m')
    ap.add_argument('--log-dir-b', default='')
    ap.add_argument('--name-b', default='v3_2h45m')
    ap.add_argument('--out-json', default='')
    args = ap.parse_args()

    out = {}
    out[args.name_a] = analyze_logs(args.log_dir_a)
    if args.log_dir_b:
        out[args.name_b] = analyze_logs(args.log_dir_b)
    print(json.dumps(out, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
