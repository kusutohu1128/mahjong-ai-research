"""Deep Offense Diagnostic (Opus 1-1a & 1-1b):
  1. Open-call yaku viability rate (does the open hand have a clear path to yakuhai / tanyao / honitsu / toitoi?)
  2. Dama opportunity rate (concealed tenpai WITH non-riichi yaku: how often did actor choose dama vs riichi?)
  3. Riichi net points broken down by live wait tile count (<=4 bad wait vs 5 vs >=6 good wait)
Compares Mahjax (v3 45m & v3 2h45m) side-by-side with Mortal V4 on the exact same 100-hanchan logs.
"""
from __future__ import annotations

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
from diag_mortal_breakdown import fold34, is_complete_hand, winning_tiles_of_13  # noqa: E402

BOT_NAME = 'mahjax'
YAOCHU = {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33}


def has_simple_nonriichi_yaku(c13: np.ndarray, waits: list[int], seat_wind: int, round_wind: int) -> bool:
    """Conservative check whether a concealed 13-tile tenpai hand has a guaranteed/likely non-riichi yaku
    on at least one winning tile (tanyao, yakuhai, pinfu-like/chiitoi/honitsu/chinitsu/ittsu/toitoi).
    """
    if not waits:
        return False
    # Check if hand is all simples (tanyao) on all/most waits
    hand_yaochu = sum(int(c13[t]) for t in YAOCHU)
    if hand_yaochu == 0 and any(w not in YAOCHU for w in waits):
        return True
    # Yakuhai triplet already in hand (dragons 31..33, seat_wind 27+sw, round_wind 27+rw)
    yakuhai_tiles = {31, 32, 33, 27 + seat_wind, 27 + round_wind}
    for yt in yakuhai_tiles:
        if c13[yt] >= 3:
            return True
    # Chiitoi (6 pairs in 13 tiles)
    if int((c13 == 2).sum()) == 6 and int((c13 == 1).sum()) == 1:
        return True
    # Honitsu / Chinitsu (at most 1 number suit present)
    suit_cnt = [int(c13[0:9].sum()), int(c13[9:18].sum()), int(c13[18:27].sum())]
    if sum(1 for sc in suit_cnt if sc > 0) <= 1:
        return True
    # Pinfu approximation: 0 honors, 0 triplets, >=2 wait types (ryanmen)
    if int(c13[27:34].sum()) == 0 and int((c13 >= 3).sum()) == 0 and len(waits) >= 2:
        return True
    return False


def open_call_has_yaku_path(hand34: np.ndarray, melds_tiles: list[list[int]], seat_wind: int, round_wind: int) -> dict:
    """Check right after an open call (chi/pon/daiminkan) whether the hand has a valid yaku path."""
    yakuhai_tiles = {31, 32, 33, 27 + seat_wind, 27 + round_wind}
    # 1. Yakuhai already melded or triplet/pair in hand
    has_yakuhai_meld = any(len(m) >= 3 and m[0] == m[1] and m[0] in yakuhai_tiles for m in melds_tiles)
    has_yakuhai_pair_or_trip = any(hand34[yt] >= 2 for yt in yakuhai_tiles)
    # 2. Tanyao valid (no yaochu in melds AND <=1 yaochu in hand — or 0 in melds)
    meld_yaochu = sum(1 for m in melds_tiles for t in m if t in YAOCHU)
    tanyao_valid = (meld_yaochu == 0)
    # 3. Honitsu / Chinitsu path (melds use at most 1 suit, and hand+melds >= 80% one suit + honors)
    all_tiles = [t for m in melds_tiles for t in m] + [t for t in range(34) for _ in range(int(hand34[t]))]
    meld_suits = {t // 9 for m in melds_tiles for t in m if t < 27}
    suit_counts = [sum(1 for t in all_tiles if s * 9 <= t < (s + 1) * 9) for s in range(3)]
    honor_count = sum(1 for t in all_tiles if t >= 27)
    honitsu_path = (len(meld_suits) <= 1) and (max(suit_counts) + honor_count >= len(all_tiles) - 2)
    # 4. Toitoi path (all melds are triplets/kans)
    toitoi_path = all(len(m) >= 3 and m[0] == m[1] for m in melds_tiles) and (
        sum(1 for t in range(34) if hand34[t] >= 2) >= 2
    )
    any_path = has_yakuhai_meld or has_yakuhai_pair_or_trip or tanyao_valid or honitsu_path or toitoi_path
    confirmed_yaku = has_yakuhai_meld or (tanyao_valid and sum(int(hand34[t]) for t in YAOCHU) == 0)
    return {
        'any_path': any_path,
        'no_clear_yaku_path': not any_path,
        'confirmed_yaku': confirmed_yaku,
        'yakuhai_meld': has_yakuhai_meld,
        'tanyao_valid': tanyao_valid,
    }


def analyze(log_dir: str) -> dict:
    files = sorted(glob.glob(os.path.join(log_dir, '*.json.gz*')))
    st = {w: defaultdict(float) for w in ('mahjax', 'mortal')}

    for fp in files:
        with gzip.open(fp, 'rt') as fh:
            evs = [json.loads(line) for line in fh if line.strip()]
        names = evs[0].get('names', [])
        who_of = ['mahjax' if (s < len(names) and names[s] == BOT_NAME) else 'mortal' for s in range(4)]

        hands = None
        melds_tiles = None
        n_melds = None
        riichi_acc = None
        riichi_decl = None
        visible = None
        oya = 0
        bakaze = 0
        riichi_wait_bucket = None  # per seat: 'bad_le4', 'mid_5', 'good_ge6', or None
        kyoku_deltas = None
        kyoku_win = None
        kyoku_dealin = None
        dama_opp_counted = None

        for ev in evs:
            t = ev.get('type')
            if t == 'start_kyoku':
                hands = [np.zeros(34, dtype=np.int32) for _ in range(4)]
                for s in range(4):
                    for pai in ev['tehais'][s]:
                        hands[s][fold34(mjai_to_tile(pai))] += 1
                melds_tiles = [[] for _ in range(4)]
                n_melds = [0, 0, 0, 0]
                riichi_acc = [False] * 4
                riichi_decl = [False] * 4
                visible = np.zeros(34, dtype=np.int32)
                visible[fold34(mjai_to_tile(ev['dora_marker']))] += 1
                oya = int(ev['oya'])
                bakaze = 'ESWN'.index(ev['bakaze'])
                riichi_wait_bucket = [None] * 4
                kyoku_deltas = [0, 0, 0, 0]
                kyoku_win = [False] * 4
                kyoku_dealin = [False] * 4
                dama_opp_counted = [False] * 4
            elif hands is None:
                continue
            elif t == 'dora':
                visible[fold34(mjai_to_tile(ev['dora_marker']))] += 1
            elif t == 'tsumo':
                a = int(ev['actor'])
                hands[a][fold34(mjai_to_tile(ev['pai']))] += 1
            elif t == 'reach':
                riichi_decl[int(ev['actor'])] = True
            elif t == 'reach_accepted':
                a = int(ev['actor'])
                riichi_acc[a] = True
                riichi_decl[a] = False
                kyoku_deltas[a] -= 1000
                waits = winning_tiles_of_13(hands[a], n_melds[a])
                live = sum(max(0, 4 - int(visible[wt]) - int(hands[a][wt])) for wt in waits)
                if live <= 4:
                    riichi_wait_bucket[a] = 'bad_le4'
                elif live == 5:
                    riichi_wait_bucket[a] = 'mid_5'
                else:
                    riichi_wait_bucket[a] = 'good_ge6'
                # Check if this riichi had non-riichi yaku (dama opportunity where riichi was chosen)
                sw = (a - oya) % 4
                if not dama_opp_counted[a] and has_simple_nonriichi_yaku(hands[a], waits, sw, bakaze):
                    st[who_of[a]]['dama_opp_total'] += 1
                    st[who_of[a]]['dama_opp_chose_riichi'] += 1
                    dama_opp_counted[a] = True
            elif t == 'dahai':
                a = int(ev['actor'])
                tile34 = fold34(mjai_to_tile(ev['pai']))
                hands[a][tile34] -= 1
                visible[tile34] += 1
                # If concealed, not riichi, not yet counted: check if now tenpai WITH non-riichi yaku (chose DAMA!)
                if n_melds[a] == 0 and not riichi_acc[a] and not riichi_decl[a] and not dama_opp_counted[a]:
                    waits = winning_tiles_of_13(hands[a], 0)
                    if waits:
                        sw = (a - oya) % 4
                        if has_simple_nonriichi_yaku(hands[a], waits, sw, bakaze):
                            st[who_of[a]]['dama_opp_total'] += 1
                            st[who_of[a]]['dama_opp_chose_dama'] += 1
                            dama_opp_counted[a] = True
            elif t in ('chi', 'pon', 'daiminkan'):
                a = int(ev['actor'])
                pai = fold34(mjai_to_tile(ev['pai']))
                cons = [fold34(mjai_to_tile(c)) for c in ev.get('consumed', [])]
                for tt in cons:
                    hands[a][tt] -= 1
                    visible[tt] += 1
                melds_tiles[a].append(sorted(cons + [pai]))
                n_melds[a] += 1
                if n_melds[a] == 1:  # first open call of the kyoku
                    sw = (a - oya) % 4
                    info = open_call_has_yaku_path(hands[a], melds_tiles[a], sw, bakaze)
                    w = who_of[a]
                    st[w]['first_open_calls'] += 1
                    if info['no_clear_yaku_path']:
                        st[w]['first_open_no_yaku_path'] += 1
                    if info['confirmed_yaku']:
                        st[w]['first_open_confirmed_yaku'] += 1
                    if info['yakuhai_meld']:
                        st[w]['first_open_yakuhai_meld'] += 1
                    if info['tanyao_valid']:
                        st[w]['first_open_tanyao_valid'] += 1
            elif t == 'ankan':
                a = int(ev['actor'])
                cons = [fold34(mjai_to_tile(c)) for c in ev.get('consumed', [])]
                for tt in cons:
                    hands[a][tt] -= 1
                    visible[tt] += 1
                melds_tiles[a].append(cons)
                n_melds[a] += 1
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
            elif t == 'ryukyoku':
                d = ev.get('deltas') or [0, 0, 0, 0]
                for s in range(4):
                    kyoku_deltas[s] += int(d[s])
            elif t == 'end_kyoku':
                for s in range(4):
                    b = riichi_wait_bucket[s]
                    if b is not None:
                        w = who_of[s]
                        st[w][f'rk_{b}_cnt'] += 1
                        st[w][f'rk_{b}_net'] += kyoku_deltas[s]
                        if kyoku_win[s]:
                            st[w][f'rk_{b}_win'] += 1
                        if kyoku_dealin[s]:
                            st[w][f'rk_{b}_di'] += 1
                hands = None

    out = {}
    for w in ('mahjax', 'mortal'):
        g = st[w]
        fc = max(g['first_open_calls'], 1.0)
        do = max(g['dama_opp_total'], 1.0)
        rk_by_wait = {}
        for b in ('bad_le4', 'mid_5', 'good_ge6'):
            c = max(g[f'rk_{b}_cnt'], 1.0)
            rk_by_wait[b] = {
                'count': int(g[f'rk_{b}_cnt']),
                'net_pts': round(g[f'rk_{b}_net'] / c, 1),
                'win_rate': round(g[f'rk_{b}_win'] / c, 4),
                'dealin_rate': round(g[f'rk_{b}_di'] / c, 4),
            }
        out[w] = {
            'open_call_yaku_diagnosis': {
                'first_open_calls': int(g['first_open_calls']),
                'no_clear_yaku_path_rate': round(g['first_open_no_yaku_path'] / fc, 4),
                'confirmed_yaku_rate': round(g['first_open_confirmed_yaku'] / fc, 4),
                'yakuhai_meld_rate': round(g['first_open_yakuhai_meld'] / fc, 4),
                'tanyao_valid_rate': round(g['first_open_tanyao_valid'] / fc, 4),
            },
            'dama_opportunity_diagnosis': {
                'total_yaku_tenpai_opps': int(g['dama_opp_total']),
                'chose_dama_rate': round(g['dama_opp_chose_dama'] / do, 4),
                'chose_riichi_rate': round(g['dama_opp_chose_riichi'] / do, 4),
            },
            'riichi_by_live_wait': rk_by_wait,
        }
    return out


def main():
    res = {
        'v3_45m': analyze('/tmp/mj_logs_v3_45m'),
        'v3_2h45m': analyze('/tmp/mj_logs_v3_2h45m'),
    }
    print(json.dumps(res, indent=2))
    out_p = _HERE / 'diag_offense_deep_report.json'
    out_p.write_text(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
