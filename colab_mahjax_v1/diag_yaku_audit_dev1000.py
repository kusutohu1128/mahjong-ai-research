"""Step 0 Zero-GPU Yaku Audit on Dev-1000 (4,000 logs = 42,264 kyoku).

Tests Claude Opus's Yaku Hypothesis (D-26) before any v7 implementation or GPU training:
  1. At every open call (chi/pon/daiminkan): classify into
     - yaku_confirmed: yakuhai melded/ponned, OR pure tanyao (melds all simple, <=1 term/honor in hand),
       OR pure honitsu/chinitsu (melds <=1 suit, <=1 off-suit tile in hand).
     - yaku_plausible: not confirmed, but >=1 standard open yaku path remains open
       (tanyao path: melds all simple & <=3 term/honors in hand; yakuhai pair/triplet in hand;
        honitsu path: melds <=1 suit & <=3 off-suit tiles; toitoi path: all melds are pon/kan).
     - yaku_dead_or_remote: tanyao dead, honitsu dead (or >3 off-suit), toitoi dead, no yakuhai pair/triplet.
  2. Per-call outcome (win_rate, dealin_rate, net_pts) split by yaku status (mahjax vs mortal).
  3. At round end: among open hands that are tenpai, fraction with ZERO yaku on any wait (pure keiten).
  4. First open call yaku breakdown + open-hand tenpai reach rate by first-call yaku status.
"""
from __future__ import annotations

import gzip
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

# Reuse tile parsing from diag_dev1000_deep
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

_TILE_MAP = {}
for _s_idx, _s in enumerate(('m', 'p', 's')):
    for _n in range(1, 10):
        _TILE_MAP[f'{_n}{_s}'] = _s_idx * 9 + (_n - 1)
    _TILE_MAP[f'5{_s}r'] = _s_idx * 9 + 4
for _z, _nm in enumerate(('E', 'S', 'W', 'N', 'P', 'F', 'C')):
    _TILE_MAP[_nm] = 27 + _z

_SIMPLES = np.zeros(34, dtype=bool)
for _s in range(3):
    _SIMPLES[_s * 9 + 1:_s * 9 + 8] = True
_TERM_OR_HONOR = ~_SIMPLES
_DRAGONS = (31, 32, 33)


def _t(s: str) -> int:
    return _TILE_MAP[s]


def _classify_open_call(hand: np.ndarray, melds: list[tuple[str, list[int]]], seat_wind: int, bakaze: int) -> str:
    """Classify the yaku status immediately AFTER making a call (before discarding 1 tile).
    `hand` is 34-int remaining concealed tiles (length 3k+2 after chi/pon, or 3k+1 after daiminkan).
    `melds` is list of (kind, tiles_list) including the call just made."""
    yakuhai_ids = {31, 32, 33, 27 + seat_wind, 27 + bakaze}

    # 1. Check yakuhai already confirmed in melds
    has_yakuhai_meld = False
    melds_all_simple = True
    melds_all_pon_kan = True
    meld_suits = set()
    for kind, tiles in melds:
        if kind == 'chi':
            melds_all_pon_kan = False
        if kind in ('pon', 'daiminkan', 'ankan', 'kakan') and tiles[0] in yakuhai_ids:
            has_yakuhai_meld = True
        for tid in tiles:
            if _TERM_OR_HONOR[tid]:
                melds_all_simple = False
            if tid < 27:
                meld_suits.add(tid // 9)

    if has_yakuhai_meld:
        return 'yaku_confirmed'

    # 2. Pure tanyao confirmed: melds have 0 term/honor and hand has <= 1 term/honor (discarded right now)
    n_th_hand = int(hand[_TERM_OR_HONOR].sum())
    if melds_all_simple and n_th_hand <= 1:
        return 'yaku_confirmed'

    # 3. Pure honitsu/chinitsu confirmed: melds have <=1 suit and hand has <=1 off-suit tile
    if len(meld_suits) <= 1:
        if len(meld_suits) == 1:
            s0 = next(iter(meld_suits))
            off_suit = int(hand[:27].sum() - hand[s0 * 9:(s0 + 1) * 9].sum())
            if off_suit <= 1:
                return 'yaku_confirmed'
        else:
            # Melds are all honors -> check best suit
            min_off = min(int(hand[:27].sum() - hand[s * 9:(s + 1) * 9].sum()) for s in range(3))
            if min_off <= 1:
                return 'yaku_confirmed'

    # 4. Check plausible open yaku paths
    # (a) yakuhai pair/triplet in hand
    has_yakuhai_pair = any(int(hand[y]) >= 2 for y in yakuhai_ids)
    # (b) tanyao plausible: melds all simple and <=3 term/honors in hand
    tanyao_plausible = melds_all_simple and n_th_hand <= 3
    # (c) honitsu plausible: melds <=1 suit and <=3 off-suit tiles in hand
    honitsu_plausible = False
    if len(meld_suits) <= 1:
        if len(meld_suits) == 1:
            s0 = next(iter(meld_suits))
            off_suit = int(hand[:27].sum() - hand[s0 * 9:(s0 + 1) * 9].sum())
            honitsu_plausible = off_suit <= 3
        else:
            min_off = min(int(hand[:27].sum() - hand[s * 9:(s + 1) * 9].sum()) for s in range(3))
            honitsu_plausible = min_off <= 3
    # (d) toitoi plausible: all melds are pon/kan and at least 2 pairs/triplets in hand (or >=2 melds)
    n_pairs_trips = int((hand >= 2).sum())
    toitoi_plausible = melds_all_pon_kan and (n_pairs_trips >= 2 or len(melds) >= 2)

    if has_yakuhai_pair or tanyao_plausible or honitsu_plausible or toitoi_plausible:
        return 'yaku_plausible'

    return 'yaku_dead_or_remote'


def _open_hand_has_any_yaku(hand: np.ndarray, melds: list[tuple[str, list[int]]], seat_wind: int, bakaze: int) -> bool:
    """Fast conservative check: does a completed/tenpai open hand have ANY common open yaku
    (yakuhai, tanyao, honitsu/chinitsu, toitoi, chanta/junchan, sanshoku/ittsu possible)?"""
    yakuhai_ids = {31, 32, 33, 27 + seat_wind, 27 + bakaze}
    all_tiles = hand.copy()
    all_pon_kan = True
    meld_suits = set()
    for kind, tiles in melds:
        if kind == 'chi':
            all_pon_kan = False
        if kind in ('pon', 'daiminkan', 'ankan', 'kakan') and tiles[0] in yakuhai_ids:
            return True
        for tid in tiles:
            all_tiles[tid] += 1
            if tid < 27:
                meld_suits.add(tid // 9)
    # Yakuhai triplet in concealed hand
    if any(int(hand[y]) >= 3 for y in yakuhai_ids):
        return True
    # Tanyao (all simples)
    if int(all_tiles[_TERM_OR_HONOR].sum()) == 0:
        return True
    # Honitsu / Chinitsu
    suits_present = {s for s in range(3) if int(all_tiles[s * 9:(s + 1) * 9].sum()) > 0}
    if len(suits_present) <= 1:
        return True
    # Toitoi (all melds pon/kan and hand has only pairs/triplets)
    if all_pon_kan and int(((hand > 0) & (hand < 2)).sum()) <= 1:
        return True
    # Chanta / Junchan / Honroutou: every meld has a terminal/honor
    all_melds_th = all(any(_TERM_OR_HONOR[tid] for tid in tiles) for _, tiles in melds)
    if all_melds_th and int(hand[_TERM_OR_HONOR].sum()) >= 2:
        return True
    return False


def _process_file(fp: str) -> dict:
    # Stats per side ('mahjax', 'mortal')
    out = {}
    for side in ('mahjax', 'mortal'):
        out[side] = {
            'kyoku': 0,
            'open_kyoku': 0,
            'all_calls': {k: [0, 0, 0, 0.0] for k in ('yaku_confirmed', 'yaku_plausible', 'yaku_dead_or_remote')},
            'first_call': {k: [0, 0, 0, 0.0] for k in ('yaku_confirmed', 'yaku_plausible', 'yaku_dead_or_remote')},
            'open_end_states': {'won': 0, 'dealin': 0, 'ryukyoku_tenpai_yaku': 0, 'ryukyoku_tenpai_noyaku': 0, 'ryukyoku_noten': 0, 'other_win': 0},
        }

    with gzip.open(fp, 'rt', encoding='utf-8') as f:
        events = [json.loads(line) for line in f if line.strip()]

    bot_seat = None
    for ev in events:
        if ev.get('type') == 'start_game':
            names = ev.get('names', [])
            for i, nm in enumerate(names):
                if 'mahjax' in nm.lower():
                    bot_seat = i
                    break
            break
    if bot_seat is None:
        return out

    # Walk kyoku
    hands = None
    melds = None
    calls_in_kyoku = None
    oya = 0
    bakaze = 0
    deltas = None
    winners = None
    loser = None
    is_ryukyoku = False

    def flush_kyoku():
        if hands is None:
            return
        for s in range(4):
            side = 'mahjax' if s == bot_seat else 'mortal'
            st = out[side]
            st['kyoku'] += 1
            won = s in winners
            di = (loser == s) and (not won)
            net = float(deltas[s])
            c_list = calls_in_kyoku[s]
            if c_list:
                st['open_kyoku'] += 1
                # First call outcome
                k0 = c_list[0]
                rec0 = st['first_call'][k0]
                rec0[0] += 1
                rec0[1] += int(won)
                rec0[2] += int(di)
                rec0[3] += net
                for k in c_list:
                    rec = st['all_calls'][k]
                    rec[0] += 1
                    rec[1] += int(won)
                    rec[2] += int(di)
                    rec[3] += net
                # End state
                if won:
                    st['open_end_states']['won'] += 1
                elif di:
                    st['open_end_states']['dealin'] += 1
                elif is_ryukyoku:
                    # Check if seat got tenpai payment (delta > 0) or paid noten (delta < 0)
                    # Note: delta == 0 can be 4-tenpai or 0-tenpai; check has_any_yaku conservatively
                    if deltas[s] > 0:
                        if _open_hand_has_any_yaku(hands[s], melds[s], (s - oya) % 4, bakaze):
                            st['open_end_states']['ryukyoku_tenpai_yaku'] += 1
                        else:
                            st['open_end_states']['ryukyoku_tenpai_noyaku'] += 1
                    else:
                        st['open_end_states']['ryukyoku_noten'] += 1
                else:
                    st['open_end_states']['other_win'] += 1

    for ev in events:
        tp = ev.get('type')
        if tp == 'start_kyoku':
            flush_kyoku()
            oya = int(ev['oya'])
            bk_map = {'E': 0, 'S': 1, 'W': 2, 'N': 3}
            bakaze = bk_map.get(ev.get('bakaze', 'E'), 0)
            hands = [np.zeros(34, dtype=np.int32) for _ in range(4)]
            for s in range(4):
                for ts in ev['tehais'][s]:
                    hands[s][_t(ts)] += 1
            melds = [[] for _ in range(4)]
            calls_in_kyoku = [[] for _ in range(4)]
            deltas = [0.0, 0.0, 0.0, 0.0]
            winners = set()
            loser = None
            is_ryukyoku = False
        elif hands is None:
            continue
        elif tp == 'tsumo':
            hands[int(ev['actor'])][_t(ev['pai'])] += 1
        elif tp == 'dahai':
            hands[int(ev['actor'])][_t(ev['pai'])] -= 1
        elif tp in ('chi', 'pon', 'daiminkan'):
            s = int(ev['actor'])
            consumed = [_t(x) for x in ev['consumed']]
            pai = _t(ev['pai'])
            for c in consumed:
                hands[s][c] -= 1
            melds[s].append((tp, [pai] + consumed))
            cls = _classify_open_call(hands[s], melds[s], (s - oya) % 4, bakaze)
            calls_in_kyoku[s].append(cls)
        elif tp == 'ankan':
            s = int(ev['actor'])
            consumed = [_t(x) for x in ev['consumed']]
            for c in consumed:
                hands[s][c] -= 1
            melds[s].append(('ankan', consumed))
        elif tp == 'kakan':
            s = int(ev['actor'])
            hands[s][_t(ev['pai'])] -= 1
        elif tp == 'reach_accepted':
            deltas[int(ev['actor'])] -= 1000.0
        elif tp == 'hora':
            w = int(ev['actor'])
            tgt = int(ev['target'])
            winners.add(w)
            if tgt != w:
                loser = tgt
            for i, d in enumerate(ev.get('deltas', [0, 0, 0, 0])):
                deltas[i] += float(d)
        elif tp == 'ryukyoku':
            is_ryukyoku = True
            for i, d in enumerate(ev.get('deltas', [0, 0, 0, 0])):
                deltas[i] += float(d)
        elif tp == 'end_kyoku':
            flush_kyoku()
            hands = None

    flush_kyoku()
    return out


def main():
    t0 = time.perf_counter()
    log_dir = _HERE / 'logs_dev1000_t1p_treat_a60'
    files = sorted(str(p) for p in log_dir.glob('*.json.gz.done'))
    print(f'[YAKU-AUDIT] Scanning {len(files)} logs in {log_dir} ...', flush=True)

    with mp.Pool(min(12, os.cpu_count() or 4)) as pool:
        parts = pool.map(_process_file, files, chunksize=64)

    agg = {}
    for side in ('mahjax', 'mortal'):
        agg[side] = {
            'kyoku': 0,
            'open_kyoku': 0,
            'all_calls': {k: [0, 0, 0, 0.0] for k in ('yaku_confirmed', 'yaku_plausible', 'yaku_dead_or_remote')},
            'first_call': {k: [0, 0, 0, 0.0] for k in ('yaku_confirmed', 'yaku_plausible', 'yaku_dead_or_remote')},
            'open_end_states': {k: 0 for k in ('won', 'dealin', 'ryukyoku_tenpai_yaku', 'ryukyoku_tenpai_noyaku', 'ryukyoku_noten', 'other_win')},
        }
        for pt in parts:
            s = pt[side]
            agg[side]['kyoku'] += s['kyoku']
            agg[side]['open_kyoku'] += s['open_kyoku']
            for bk in ('all_calls', 'first_call'):
                for k in agg[side][bk]:
                    for j in range(4):
                        agg[side][bk][k][j] += s[bk][k][j]
            for k in agg[side]['open_end_states']:
                agg[side]['open_end_states'][k] += s['open_end_states'][k]

    report = {'files': len(files), 'elapsed_sec': round(time.perf_counter() - t0, 2), 'sides': {}}
    for side in ('mahjax', 'mortal'):
        s = agg[side]
        sr = {'kyoku': s['kyoku'], 'open_kyoku': s['open_kyoku'], 'open_rate': round(s['open_kyoku'] / max(s['kyoku'], 1), 4)}
        for bk in ('first_call', 'all_calls'):
            tot_n = sum(v[0] for v in s[bk].values())
            sr[bk] = {'total_calls': tot_n}
            for k, (n, w, di, net) in s[bk].items():
                sr[bk][k] = {
                    'n': n,
                    'share': round(n / max(tot_n, 1), 4),
                    'win_rate': round(w / max(n, 1), 4),
                    'dealin_rate': round(di / max(n, 1), 4),
                    'net_pts': round(net / max(n, 1), 1),
                }
        es = s['open_end_states']
        ryu_ten = es['ryukyoku_tenpai_yaku'] + es['ryukyoku_tenpai_noyaku']
        sr['open_end_states'] = {
            **es,
            'ryukyoku_tenpai_noyaku_share': round(es['ryukyoku_tenpai_noyaku'] / max(ryu_ten, 1), 4),
        }
        report['sides'][side] = sr

    out_path = _HERE / 'diag_yaku_audit_dev1000_r2.json'
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f'[YAKU-AUDIT] Saved -> {out_path}', flush=True)


if __name__ == '__main__':
    main()
