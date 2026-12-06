"""D-26 deep diagnosis of a Duplicate run vs 3x Mortal V4 (Dev-1000 style), from libriichi mjai logs.

    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python diag_dev1000_deep.py LOG_DIR [--bot-name mahjax] [--out-json F]

LOG_DIR holds the ``*.json.gz`` / ``*.json.gz.done`` logs kept by ``eval_vs_mortal_libriichi.py --keep-logs``
(libriichi ``OneVsThree`` names them ``{seed}_{seed_key}_{split}.json.gz``, split a/b/c/d = challenger seat 0..3;
the evaluator renames finished chunks to ``.done``). Seats whose ``start_game`` name is ``--bot-name`` count as
``mahjax``, every other seat as ``mortal``. Five tables:

  1. unconditional_per_kyoku       win / deal-in breakdown and reached states over ALL kyoku (one row per
                                   player-kyoku), with each state's point contribution per kyoku.
  2. east1_paired_counterfactual   East-1 0-honba of the 4 hanchans of one Duplicate block share the deal and the
                                   wall. Blocks are grouped by the start_kyoku key (sorted tehais of the 4 seats,
                                   dora_marker), independent of file names and chunk boundaries. For each seat the
                                   mahjax run is compared with the 3 mortal runs on the same seat (identical haipai;
                                   the draw order diverges after the first call).
  3. riichi_dama_cell_ev           closed-tenpai decisions: riichi (features at the declaration discard) vs dama
                                   (closed tenpai reached, never riichi; features at the first closed tenpai), by
                                   wait / turn band / opponent threat / non-riichi yaku.
  4. open_call_audit               every chi / pon / daiminkan, classified with ``diag_call_shanten_logs`` and the
                                   ``advance_or_tenpai`` call guard rule (pass: after < cur, or cur <= 0 and
                                   after <= 0), with the caller's kyoku outcome.
  5. duplicate_grouping            integrity audit of the block grouping and of the kyoku point bookkeeping.

``cur_sh`` / tenpai = ``call_shanten`` convention: ``Shanten.number`` for a meld-free hand, normal form once the
hand holds any meld (chi / pon / daiminkan / ankan). "open" = at least one chi / pon / daiminkan (an ankan alone
keeps the hand closed). Kyoku points = hora / ryukyoku deltas - 1000 per accepted riichi. All four tehais are read:
this is an offline diagnostic, never a policy input.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from diag_call_shanten_logs import BOT_NAME, CALL_TYPES, _BIG, classify, compute_shanten, kuikae_forbidden, tile34  # noqa: E402
from diag_mortal_breakdown import winning_tiles_of_13  # noqa: E402
from fast_mahjax import (_block_codes, _cache_rows, _normal_from_rows, _seven_pairs_raw, _thirteen_orphan_raw,  # noqa: E402
                         load_shanten_cache_flat)

WHO = ('mahjax', 'mortal')
E1_CATS = ('open_win', 'open_nonwin', 'riichi_win', 'riichi_nonwin', 'closed_no_riichi')
MORTAL_CHOICES = ('riichi', 'dama_or_fold_closed', 'open')
WAIT_CLS = ('good_wait', 'mid_wait', 'bad_wait')
TURN_CLS = ('early', 'mid', 'late')
THREAT_CLS = ('opp_threat', 'no_threat')
YAKU_CLS = ('has_nonriichi_yaku', 'riichi_only')
CELL_AXES = (('wait', WAIT_CLS), ('turn', TURN_CLS), ('threat', THREAT_CLS), ('yaku', YAKU_CLS))
BLOCK_TYPES = ('chiitoi_tie', 'yakuhai_pair_pon', 'flat_other', 'worse')
AFTER_BUCKETS = ('after_0', 'after_1', 'after_2plus')
DORA_BUCKETS = ('dora_0', 'dora_1', 'dora_2plus')
TENPAI_BY = (6, 9, 12)
_FNAME_RE = re.compile(r'^(\d+)_(\d+)_([abcd])\.json\.gz(?:\.done)?$')
_TERMINAL_OR_HONOR = frozenset([0, 8, 9, 17, 18, 26] + list(range(27, 34)))
_RED = {'5mr': 0, '5pr': 1, '5sr': 2}
_BATCH = 4096
_CHUNK_FILES = 32

DEFINITIONS = {
    'grouping_key': 'East-1 0-honba start_kyoku: (tuple(sorted(tehais[s]) for s in 0..3), dora_marker)',
    'paired_block': 'a key held by exactly 4 logs whose mahjax seats are exactly {0, 1, 2, 3}',
    'net_pts': 'hora / ryukyoku deltas - 1000 per accepted riichi (riichi stick)',
    'open': 'at least one chi / pon / daiminkan (ankan alone stays closed)',
    'win_state': 'riichi if riichi declared, else open, else dama',
    'dealin_state': 'riichi (declared, incl. the declaration tile) > open > closed tenpai / nontenpai (cur_sh of the '
                    'post-discard hand)',
    'reached': 'riichi = reach declared; open = any chi / pon / daiminkan; neither = the rest (mutually exclusive)',
    'pt_contribution': 'sum of net_pts of the state / all kyoku of that player type',
    'turn': "number of the player's own discards so far (incl. the current one); 0 = haipai",
    'first_tenpai_turn': 'first turn whose post-discard hand has cur_sh == 0; closed = hand closed at that turn; '
                         'kyoku that end earlier are censored (not reached)',
    'e1_category': 'open_* = opened in East-1; riichi_* = declared riichi; closed_no_riichi = neither (win or not)',
    'majority': 'seat whose condition holds in >= 2 of the 3 mortal runs; net_diff = mahjax - mean(matching mortal)',
    'instance': 'one entry per mortal run satisfying the condition; net_diff = mahjax - that mortal run',
    'cell_decision': 'riichi: features at the declaration discard; dama: closed tenpai reached without riichi, '
                     'features at the first closed tenpai',
    'wait': 'live tiles of the waits = sum max(0, 4 - visible - own hand) (visible: rivers, melds, dora markers); '
            'good >= 6, mid == 5, bad <= 4',
    'turn_band': 'early <= 8, mid 9..12, late >= 13',
    'threat': 'another player has declared riichi or holds >= 2 chi / pon / daiminkan',
    'nonriichi_yaku': 'simplified: tanyao (all concealed + ankan tiles 2..8), yakuhai triplet, chiitoitsu shape, '
                      'honitsu / chinitsu, pinfu (no ankan, 4 runs + non-yakuhai pair + two-sided wait on some wait); '
                      'menzen tsumo, iipeikou, sanshoku, ittsu, dora are not counted',
    'guard_pass': 'advance_or_tenpai: after < cur, or cur <= 0 and after <= 0 (diag_call_shanten_logs cur / after)',
    'blocked_types': 'chiitoi_tie / yakuhai_pair_pon / flat_other = diag_call_shanten_logs flat classes; worse = '
                     'after > cur',
    'call_dora': "dora (current indicators) + red fives in the caller's concealed post-call hand and all its melds",
    'call_outcome': "caller's kyoku outcome (one row per call)",
}


# ------------------------------------------------------------------------------------------------------
# Shanten (batched, cur only)
# ------------------------------------------------------------------------------------------------------
def _cur_shanten_fn():
    def one(h, has_meld, sc):
        cache = sc.reshape(-1)
        n = jnp.sum(h)
        normal = _normal_from_rows(_cache_rows(cache, _block_codes(h)), jnp.minimum(n // 3, 4))
        any_form = jnp.minimum(jnp.minimum(normal, _seven_pairs_raw(h)), _thirteen_orphan_raw(h))
        return (jnp.where(has_meld, normal, any_form) - 1).astype(jnp.int32)
    return jax.jit(jax.vmap(one, in_axes=(0, 0, None)))


class ShantenOracle:
    """cur_sh of (34-count hand, has_meld) keys: ``Shanten.number`` if meld-free, else normal form."""

    def __init__(self, sc=None):
        self.sc = load_shanten_cache_flat() if sc is None else sc
        self.fn = _cur_shanten_fn()

    @staticmethod
    def key(hand: np.ndarray, has_meld: bool) -> bytes:
        return hand.astype(np.int8).tobytes() + (b'\x01' if has_meld else b'\x00')

    def resolve(self, keys) -> dict:
        uniq = list(dict.fromkeys(keys))
        out = {}
        for i in range(0, len(uniq), _BATCH):
            part = uniq[i:i + _BATCH]
            arr = np.frombuffer(b''.join(part), np.int8).reshape(-1, 35)
            if len(part) < _BATCH:
                arr = np.concatenate([arr, np.repeat(arr[:1], _BATCH - len(part), axis=0)])
            res = np.asarray(self.fn(jnp.asarray(arr[:, :34].astype(np.int32)), jnp.asarray(arr[:, 34] > 0), self.sc))
            out.update(zip(part, res[:len(part)].tolist()))
        return out


# ------------------------------------------------------------------------------------------------------
# Hand features
# ------------------------------------------------------------------------------------------------------
def dora_of(ind: int) -> int:
    if ind < 27:
        return ind - ind % 9 + (ind % 9 + 1) % 9
    if ind < 31:
        return 27 + (ind - 27 + 1) % 4
    return 31 + (ind - 31 + 1) % 3


@lru_cache(maxsize=1 << 16)
def _waits(hand_bytes: bytes, n_meld: int) -> tuple:
    return tuple(winning_tiles_of_13(np.frombuffer(hand_bytes, np.int8).astype(np.int32), n_meld))


def _run_starts(c: np.ndarray):
    """Unique decomposition of ``c`` into runs only -> list of run start tiles, or None."""
    c = c.copy()
    if c[27:].any():
        return None
    starts = []
    for i in range(27):
        while c[i] > 0:
            if i % 9 > 6 or c[i + 1] <= 0 or c[i + 2] <= 0:
                return None
            c[i] -= 1
            c[i + 1] -= 1
            c[i + 2] -= 1
            starts.append(i)
    return starts


def _pinfu(hand: np.ndarray, waits, yakuhai) -> bool:
    for w in waits:
        hh = hand.copy()
        hh[w] += 1
        for p in range(34):
            if hh[p] < 2 or p in yakuhai:
                continue
            rem = hh.copy()
            rem[p] -= 2
            starts = _run_starts(rem)
            if starts is None:
                continue
            if any((w == s and s % 9 <= 5) or (w == s + 2 and s % 9 >= 1) for s in starts):
                return True
    return False


def nonriichi_yaku(hand: np.ndarray, ankan, seat_wind: int, bakaze: int, waits) -> list:
    """Simplified yaku of a closed tenpai hand that do not need riichi (see DEFINITIONS['nonriichi_yaku'])."""
    allc = hand.copy()
    for t in ankan:
        allc[t] += 4
    yakuhai = {31, 32, 33, seat_wind, bakaze}
    out = []
    held = np.nonzero(allc)[0].tolist()
    if not any(t in _TERMINAL_OR_HONOR for t in held):
        out.append('tanyao')
    if any(hand[t] >= 3 for t in yakuhai) or any(t in yakuhai for t in ankan):
        out.append('yakuhai')
    if not ankan and int((hand == 2).sum()) == 6 and int((hand == 1).sum()) == 1:
        out.append('chiitoitsu')
    suits = {t // 9 for t in held if t < 27}
    if len(suits) == 1:
        out.append('chinitsu' if all(t < 27 for t in held) else 'honitsu')
    if not ankan and _pinfu(hand, waits, yakuhai):
        out.append('pinfu')
    return out


def tenpai_features(hand, n_meld, visible, threat, turn, ankan, seat_wind, bakaze) -> dict:
    waits = _waits(hand.astype(np.int8).tobytes(), int(n_meld))
    live = int(sum(max(0, 4 - int(visible[w]) - int(hand[w])) for w in waits))
    yaku = nonriichi_yaku(hand, ankan, seat_wind, bakaze, waits)
    return {'turn': int(turn), 'waits': list(waits), 'live': live,
            'wait': 'good_wait' if live >= 6 else ('bad_wait' if live <= 4 else 'mid_wait'),
            'turn_band': 'early' if turn <= 8 else ('mid' if turn <= 12 else 'late'),
            'threat': 'opp_threat' if threat else 'no_threat', 'yaku_list': yaku,
            'yaku': 'has_nonriichi_yaku' if yaku else 'riichi_only'}


# ------------------------------------------------------------------------------------------------------
# Log walk
# ------------------------------------------------------------------------------------------------------
def _new_pk(who, seat, ev, oya):
    return {'who': who, 'seat': seat, 'bakaze': ev['bakaze'], 'kyoku': int(ev['kyoku']), 'honba': int(ev['honba']),
            'oya': oya, 'net': 0, 'won': False, 'tsumo': False, 'win_state': None, 'dealin': False,
            'dealin_state': None, 'dealin_key': None, 'riichi': False, 'riichi_acc': False, 'open': False,
            'states': [], 'riichi_feat': None}


def walk_file(fp: str, bot_name: str) -> dict:
    with gzip.open(fp, 'rt') as fh:
        evs = [json.loads(line) for line in fh if line.strip()]
    sg = next((e for e in evs if e.get('type') == 'start_game'), {})
    names = sg.get('names', [])
    who_of = ['mahjax' if s < len(names) and names[s] == bot_name else 'mortal' for s in range(4)]
    m = _FNAME_RE.match(os.path.basename(fp))
    log_seed = tuple(int(x) for x in sg['seed']) if isinstance(sg.get('seed'), list) and len(sg['seed']) == 2 else None
    fname_seed = (int(m.group(1)), int(m.group(2))) if m else None
    g = {'file': os.path.basename(fp), 'who': who_of, 'seed': log_seed or fname_seed, 'log_seed': log_seed,
         'fname_seed': fname_seed, 'split': m.group(3) if m else None, 'kyokus': [], 'calls': [], 'bad_calls': 0,
         'e1_key': None, 'e1': None, 'score_checked': 0, 'score_mismatch': 0}
    hands = pks = None
    prev = None  # (start scores, pks) of the previous kyoku
    for ev in evs:
        t = ev.get('type')
        if t == 'start_kyoku':
            if prev is not None:
                g['score_checked'] += 1
                if [prev[0][s] + prev[1][s]['net'] for s in range(4)] != [int(x) for x in ev['scores']]:
                    g['score_mismatch'] += 1
            oya = int(ev['oya'])
            bakaze = 27 + 'ESWN'.index(ev['bakaze'])
            hands = [np.zeros(34, np.int32) for _ in range(4)]
            red = [0] * 4
            meld_c = [np.zeros(34, np.int32) for _ in range(4)]
            meld_red = [0] * 4
            n_meld, n_open, turn = [0] * 4, [0] * 4, [0] * 4
            ankan = [[] for _ in range(4)]
            visible = np.zeros(34, np.int32)
            dora_ind = [tile34(ev['dora_marker'])]
            visible[dora_ind[0]] += 1
            pending_call = [None] * 4
            pending_riichi = [False] * 4
            for s in range(4):
                for pai in ev['tehais'][s]:
                    hands[s][tile34(pai)] += 1
                    red[s] += pai in _RED
            pks = [_new_pk(who_of[s], s, ev, oya) for s in range(4)]
            for s in range(4):
                pks[s]['states'].append((0, ShantenOracle.key(hands[s], False), True,
                                         (hands[s].copy(), visible.copy(), False, ())))
            g['kyokus'].append(pks)
            prev = ([int(x) for x in ev['scores']], pks)
            if len(g['kyokus']) == 1 and ev['bakaze'] == 'E' and int(ev['kyoku']) == 1 and int(ev['honba']) == 0:
                g['e1_key'] = (tuple(tuple(sorted(ev['tehais'][s])) for s in range(4)), ev['dora_marker'])
                g['e1'] = pks
            continue
        if hands is None:
            continue
        if t == 'tsumo':
            a = int(ev['actor'])
            hands[a][tile34(ev['pai'])] += 1
            red[a] += ev['pai'] in _RED
        elif t == 'reach':
            a = int(ev['actor'])
            pks[a]['riichi'] = True
            pending_riichi[a] = True
        elif t == 'reach_accepted':
            a = int(ev['actor'])
            pks[a]['riichi_acc'] = True
            pks[a]['net'] -= 1000
        elif t == 'dahai':
            a, d = int(ev['actor']), tile34(ev['pai'])
            hands[a][d] -= 1
            red[a] -= ev['pai'] in _RED
            visible[d] += 1
            turn[a] += 1
            if pending_call[a] is not None:
                pending_call[a]['actual_discard'] = d
                pending_call[a] = None
            closed = n_open[a] == 0
            key = ShantenOracle.key(hands[a], n_meld[a] > 0)
            threat = any(r != a and (pks[r]['riichi'] or n_open[r] >= 2) for r in range(4))
            seat_wind = 27 + (a - oya) % 4
            ctx = None
            if closed and not pks[a]['riichi']:
                ctx = (hands[a].copy(), visible.copy(), threat, tuple(ankan[a]))
            if pending_riichi[a]:
                pending_riichi[a] = False
                pks[a]['riichi_feat'] = tenpai_features(hands[a], n_meld[a], visible, threat, turn[a], ankan[a],
                                                        seat_wind, bakaze)
            pks[a]['states'].append((turn[a], key, closed, ctx))
            pks[a]['dealin_key'] = key
        elif t in CALL_TYPES:
            a, tt = int(ev['actor']), tile34(ev['pai'])
            cons_raw = ev.get('consumed', [])
            cons = [tile34(x) for x in cons_raw]
            hand = hands[a].copy()
            post = hand.copy()
            for c in cons:
                post[c] -= 1
            new_meld = meld_c[a].copy()
            for c in cons + [tt]:
                new_meld[c] += 1
            n_red_cons = sum(x in _RED for x in cons_raw)
            if int(hand.sum()) != 13 - 3 * n_meld[a] or post.min() < 0:
                g['bad_calls'] += 1
            else:
                seat_wind = 27 + (a - oya) % 4
                dora = sum(int(post[dt]) + int(new_meld[dt]) for dt in (dora_of(x) for x in dora_ind))
                dora += red[a] + meld_red[a] + (ev['pai'] in _RED)
                rec = {'who': who_of[a], 'type': t, 'hand': hand, 'post': post, 'has_meld': n_meld[a] > 0,
                       'forbid': kuikae_forbidden(t, tt, cons), 'actual_discard': -1,
                       'yakuhai': t == 'pon' and (tt >= 31 or tt in (seat_wind, bakaze)), 'dora': int(dora),
                       'pk': pks[a]}
                g['calls'].append(rec)
                pending_call[a] = rec if t != 'daiminkan' else None
            hands[a] = np.maximum(post, 0)
            red[a] -= n_red_cons
            meld_c[a] = new_meld
            meld_red[a] += n_red_cons + (ev['pai'] in _RED)
            for c in cons:
                visible[c] += 1
            n_meld[a] += 1
            n_open[a] += 1
            pks[a]['open'] = True
        elif t == 'ankan':
            a = int(ev['actor'])
            cons_raw = ev.get('consumed', [])
            for x in cons_raw:
                c = tile34(x)
                hands[a][c] -= 1
                meld_c[a][c] += 1
                visible[c] += 1
            n_red = sum(x in _RED for x in cons_raw)
            red[a] -= n_red
            meld_red[a] += n_red
            if cons_raw:
                ankan[a].append(tile34(cons_raw[0]))
            n_meld[a] += 1
        elif t == 'kakan':
            a, c = int(ev['actor']), tile34(ev['pai'])
            hands[a][c] -= 1
            meld_c[a][c] += 1
            visible[c] += 1
            n_red = int(ev['pai'] in _RED)
            red[a] -= n_red
            meld_red[a] += n_red
        elif t == 'dora':
            dt = tile34(ev['dora_marker'])
            dora_ind.append(dt)
            visible[dt] += 1
        elif t == 'hora':
            a, tg = int(ev['actor']), int(ev['target'])
            d = ev.get('deltas') or [0] * 4
            for s in range(4):
                pks[s]['net'] += int(d[s])
            pa = pks[a]
            if not pa['won']:
                pa['won'], pa['tsumo'] = True, a == tg
                pa['win_state'] = 'riichi' if pa['riichi'] else ('open' if pa['open'] else 'dama')
            if a != tg and not pks[tg]['dealin']:
                pt = pks[tg]
                pt['dealin'] = True
                pt['dealin_state'] = 'riichi' if pt['riichi'] else ('open' if pt['open'] else 'closed')
        elif t == 'ryukyoku':
            d = ev.get('deltas') or [0] * 4
            for s in range(4):
                pks[s]['net'] += int(d[s])
        elif t == 'end_kyoku':
            hands = None
    return g


# ------------------------------------------------------------------------------------------------------
# Aggregation helpers
# ------------------------------------------------------------------------------------------------------
def _stat():
    return {'n': 0, 'win': 0, 'dealin': 0, 'net': 0}


def _stat_add(st, won, dealin, net):
    st['n'] += 1
    st['win'] += int(won)
    st['dealin'] += int(dealin)
    st['net'] += int(net)


def _stat_out(st) -> dict:
    n = max(st['n'], 1)
    return {'n': st['n'], 'win_rate': round(st['win'] / n, 4), 'dealin_rate': round(st['dealin'] / n, 4),
            'net_pts': round(st['net'] / n, 1)}


def _r(x, k, nd=4):
    return round(x / max(k, 1), nd)


def _mean(xs, nd=1):
    return round(float(np.mean(xs)), nd) if xs else None


def _finalize_pk(pk, sh: dict, agg1, cells) -> None:
    """Resolve shanten-dependent fields of one player-kyoku, feed sections 1 and 3, drop the per-turn states."""
    ft_any = ft_closed = None
    first_closed_ctx = None
    for turn, key, closed, ctx in pk['states']:
        if sh[key] <= 0:
            if ft_any is None:
                ft_any = turn
            if closed and ft_closed is None:
                ft_closed = turn
                first_closed_ctx = ctx
    pk['ft_any'], pk['ft_closed'] = ft_any, ft_closed
    if pk['dealin_state'] == 'closed':
        tp = pk['dealin_key'] is not None and sh[pk['dealin_key']] <= 0
        pk['dealin_state'] = 'closed_tenpai' if tp else 'closed_nontenpai'
    g = agg1[pk['who']]
    g['kyoku'] += 1
    g['net'] += pk['net']
    if pk['won']:
        g['win'] += 1
        g[f"win_{pk['win_state']}"] += 1
    if pk['dealin']:
        g['dealin'] += 1
        g[f"dealin_{pk['dealin_state']}"] += 1
    st = 'riichi' if pk['riichi'] else ('open' if pk['open'] else 'neither')
    g[f'reached_{st}'] += 1
    g[f'reached_{st}_net'] += pk['net']
    g[f'reached_{st}_win'] += int(pk['won'])
    g[f'reached_{st}_dealin'] += int(pk['dealin'])
    feat = None
    if pk['riichi']:
        feat, dec = pk['riichi_feat'], 'riichi'
    elif first_closed_ctx is not None:
        hand, visible, threat, ankan = first_closed_ctx
        feat = tenpai_features(hand, len(ankan), visible, threat, ft_closed, list(ankan),
                               27 + (pk['seat'] - pk['oya']) % 4, 27 + 'ESWN'.index(pk['bakaze']))
        dec = 'dama'
    if feat is not None:
        ck = '|'.join((feat['wait'], feat['turn_band'], feat['threat'], feat['yaku']))
        _stat_add(cells[pk['who']][dec][ck], pk['won'], pk['dealin'], pk['net'])
    pk['tenpai_feat'] = feat
    del pk['states']


def _section1(agg1) -> dict:
    out = {}
    for w in WHO:
        g = agg1[w]
        k = g['kyoku']
        row = {'kyoku': int(k), 'net_pts_per_kyoku': _r(g['net'], k, 1),
               'win_total_rate': _r(g['win'], k), 'win_riichi_rate': _r(g['win_riichi'], k),
               'win_dama_rate': _r(g['win_dama'], k), 'win_open_rate': _r(g['win_open'], k),
               'dealin_total_rate': _r(g['dealin'], k), 'dealin_while_riichi_rate': _r(g['dealin_riichi'], k),
               'dealin_while_open_rate': _r(g['dealin_open'], k),
               'dealin_while_closed_tenpai_rate': _r(g['dealin_closed_tenpai'], k),
               'dealin_while_closed_nontenpai_rate': _r(g['dealin_closed_nontenpai'], k),
               'reached_riichi_rate': _r(g['reached_riichi'], k), 'reached_open_rate': _r(g['reached_open'], k),
               'neither_rate': _r(g['reached_neither'], k),
               'pt_contribution_per_kyoku': {st: _r(g[f'reached_{st}_net'], k, 1) for st in ('riichi', 'open', 'neither')},
               'by_reached_state': {st: {'n': int(g[f'reached_{st}']),
                                         'win_rate': _r(g[f'reached_{st}_win'], g[f'reached_{st}']),
                                         'dealin_rate': _r(g[f'reached_{st}_dealin'], g[f'reached_{st}']),
                                         'net_pts': _r(g[f'reached_{st}_net'], g[f'reached_{st}'], 1)}
                                    for st in ('riichi', 'open', 'neither')},
               'counts': {c: int(g[c]) for c in ('win', 'win_riichi', 'win_dama', 'win_open', 'dealin', 'dealin_riichi',
                                                 'dealin_open', 'dealin_closed_tenpai', 'dealin_closed_nontenpai')}}
        out[w] = row
    return out


def _section3(cells) -> dict:
    out = {}
    for w in WHO:
        out[w] = {}
        for dec in ('riichi', 'dama'):
            cs = cells[w][dec]
            tot = _stat()
            marg = {ax: {v: _stat() for v in vals} for ax, vals in CELL_AXES}
            for ck, st in cs.items():
                for k2 in tot:
                    tot[k2] += st[k2]
                for (ax, _), v in zip(CELL_AXES, ck.split('|')):
                    for k2 in tot:
                        marg[ax][v][k2] += st[k2]
            out[w][dec] = {'all': _stat_out(tot),
                           'marginals': {ax: {v: _stat_out(s) for v, s in d.items()} for ax, d in marg.items()},
                           'cells': {ck: _stat_out(cs[ck]) for ck in sorted(cs)}}
    return out


def _e1_cat(pk) -> str:
    if pk['open']:
        return 'open_win' if pk['won'] else 'open_nonwin'
    if pk['riichi']:
        return 'riichi_win' if pk['won'] else 'riichi_nonwin'
    return 'closed_no_riichi'


def _mortal_choice(pk) -> str:
    return 'riichi' if pk['riichi'] else ('open' if pk['open'] else 'dama_or_fold_closed')


def _group_blocks(games):
    groups = defaultdict(list)
    no_e1 = 0
    for g in games:
        if g['e1_key'] is None:
            no_e1 += 1
            continue
        groups[g['e1_key']].append(g)
    blocks, incomplete, seed_mismatch = [], 0, 0
    for key, gs in groups.items():
        seats = [[s for s in range(4) if g['who'][s] == 'mahjax'] for g in gs]
        if len(gs) == 4 and all(len(x) == 1 for x in seats) and sorted(x[0] for x in seats) == [0, 1, 2, 3]:
            by_seat = {x[0]: g for x, g in zip(seats, gs)}
            blocks.append(by_seat)
            if len({g['seed'] for g in gs if g['seed'] is not None}) > 1:
                seed_mismatch += 1
        else:
            incomplete += 1
    seed_keys = defaultdict(set)
    for g in games:
        if g['seed'] is not None and g['e1_key'] is not None:
            seed_keys[g['seed']].add(g['e1_key'])
    audit = {'groups': len(groups), 'paired_blocks': len(blocks), 'incomplete_or_ambiguous_groups': incomplete,
             'logs_without_east1_0honba_first': no_e1, 'paired_blocks_with_seed_mismatch': seed_mismatch,
             'seeds_split_across_keys': sum(len(v) > 1 for v in seed_keys.values()),
             'logs_with_seed': sum(g['seed'] is not None for g in games)}
    return blocks, audit


def _transition(entries) -> dict:
    """entries: list of (mahjax_cat, net_diff)."""
    cnt = Counter(c for c, _ in entries)
    n = len(entries)
    return {'n': n, 'mahjax': {c: cnt[c] for c in E1_CATS}, 'mahjax_rate': {c: _r(cnt[c], n) for c in E1_CATS},
            'net_diff_mean': _mean([d for _, d in entries])}


def _ft_summary(rows) -> dict:
    out = {}
    for kind in ('closed', 'any'):
        turns = [r[kind] for r in rows if r[kind] is not None]
        n = len(rows)
        out[kind] = {'n': n, 'reached': len(turns), 'rate': _r(len(turns), n), 'mean_turn': _mean(turns, 2),
                     **{f'by_turn_{b}_rate': _r(sum(x <= b for x in turns), n) for b in TENPAI_BY}}
    return out


def _section2(blocks) -> dict:
    open_inst, open_maj, dama_inst, dama_maj, rd = [], [], [], [], []
    rd_choice, rd_maj = Counter(), Counter()
    rd_mortal_win = rd_mortal_dealin = 0
    ft = {'mahjax': [], 'mortal': []}
    ft_diff = {'closed': [], 'any': []}
    overall_diff, cat_m, cat_o = [], Counter(), Counter()
    for by_seat in blocks:
        for s in range(4):
            mx = by_seat[s]['e1'][s]
            mo = [by_seat[o]['e1'][s] for o in range(4) if o != s]
            cm = _e1_cat(mx)
            cat_m[cm] += 1
            for p in mo:
                cat_o[_e1_cat(p)] += 1
            overall_diff.append(mx['net'] - float(np.mean([p['net'] for p in mo])))
            for cond, inst, maj in ((lambda p: p['open'] and p['won'], open_inst, open_maj),
                                    (lambda p: (not p['open']) and (not p['riichi']) and p['won'], dama_inst, dama_maj)):
                hit = [p for p in mo if cond(p)]
                inst += [(cm, mx['net'] - p['net']) for p in hit]
                if len(hit) >= 2:
                    maj.append((cm, mx['net'] - float(np.mean([p['net'] for p in hit]))))
            if mx['riichi'] and mx['dealin']:
                ch = [_mortal_choice(p) for p in mo]
                rd_choice.update(ch)
                top = Counter(ch).most_common(1)[0]
                rd_maj[top[0] if top[1] >= 2 else 'no_majority'] += 1
                rd.append(mx['net'] - float(np.mean([p['net'] for p in mo])))
                rd_mortal_win += sum(p['won'] for p in mo)
                rd_mortal_dealin += sum(p['dealin'] for p in mo)
            ft['mahjax'].append({'closed': mx['ft_closed'], 'any': mx['ft_any']})
            ft['mortal'] += [{'closed': p['ft_closed'], 'any': p['ft_any']} for p in mo]
            for kind, fk in (('closed', 'ft_closed'), ('any', 'ft_any')):
                mt = [p[fk] for p in mo if p[fk] is not None]
                if mx[fk] is not None and mt:
                    ft_diff[kind].append(mx[fk] - float(np.mean(mt)))
    n_rd_runs = 3 * len(rd)
    return {
        'paired_blocks': len(blocks), 'seat_pairs': 4 * len(blocks),
        'overall': {'mahjax_category': {c: cat_m[c] for c in E1_CATS},
                    'mortal_category': {c: cat_o[c] for c in E1_CATS},
                    'net_diff_mean': _mean(overall_diff)},
        'given_mortal_open_win': {'instance': _transition(open_inst), 'majority': _transition(open_maj)},
        'given_mortal_dama_win': {'instance': _transition(dama_inst), 'majority': _transition(dama_maj)},
        'given_mahjax_riichi_dealin': {
            'n_seats': len(rd), 'mortal_runs': {c: rd_choice[c] for c in MORTAL_CHOICES},
            'mortal_rate': {c: _r(rd_choice[c], n_rd_runs) for c in MORTAL_CHOICES},
            'mortal_majority': {c: rd_maj[c] for c in MORTAL_CHOICES + ('no_majority',)},
            'mortal_win_rate': _r(rd_mortal_win, n_rd_runs), 'mortal_dealin_rate': _r(rd_mortal_dealin, n_rd_runs),
            'net_diff_mean': _mean(rd)},
        'first_tenpai': {'mahjax': _ft_summary(ft['mahjax']), 'mortal': _ft_summary(ft['mortal']),
                         'paired_turn_diff': {k: {'n': len(v), 'mean_diff': _mean(v, 2)} for k, v in ft_diff.items()}},
    }


def _section4(recs) -> dict:
    out = {}
    for w in WHO:
        rs = [r for r in recs if r['who'] == w]
        valid = [r for r in rs if r['after'] != _BIG]
        passed_all, blocked_all = _stat(), _stat()
        btypes = {b: _stat() for b in BLOCK_TYPES}
        split = Counter()
        by_type = {ct: Counter() for ct in CALL_TYPES}
        grid = {a: {d: _stat() for d in DORA_BUCKETS + ('all',)} for a in AFTER_BUCKETS + ('tenpai_keep',)}
        for r in valid:
            cur, after = r['cur'], r['after']
            o = (r['won'], r['dealin'], r['net'])
            passed = after < cur or (cur <= 0 and after <= 0)
            by_type[r['type']]['passed' if passed else 'blocked'] += 1
            db = DORA_BUCKETS[min(r['dora'], 2)]
            if passed:
                _stat_add(passed_all, *o)
                if after < cur:
                    split['advance'] += 1
                    ab = AFTER_BUCKETS[min(max(after, 0), 2)]
                else:
                    split['tenpai_keep'] += 1
                    ab = 'tenpai_keep'
                _stat_add(grid[ab][db], *o)
                _stat_add(grid[ab]['all'], *o)
            else:
                _stat_add(blocked_all, *o)
                tags = classify(r)
                b = 'worse' if 'worse' in tags else next(x for x in ('chiitoi_tie', 'yakuhai_pair_pon', 'other')
                                                          if f'flat_{x}' in tags)
                _stat_add(btypes['flat_other' if b == 'other' else b], *o)
        n = len(valid)
        out[w] = {'calls': n, 'no_legal_discard': len(rs) - n,
                  'passed': passed_all['n'], 'passed_rate': _r(passed_all['n'], n),
                  'blocked': blocked_all['n'], 'blocked_rate': _r(blocked_all['n'], n),
                  'passed_split': {k: split[k] for k in ('advance', 'tenpai_keep')},
                  'by_call_type': {ct: {'passed': c['passed'], 'blocked': c['blocked']} for ct, c in by_type.items()},
                  'passed_outcome': _stat_out(passed_all), 'blocked_outcome': _stat_out(blocked_all),
                  'blocked_types': {b: {**_stat_out(s), 'share_of_calls': _r(s['n'], n)} for b, s in btypes.items()},
                  'passed_by_after_sh_dora': {a: {d: _stat_out(s) for d, s in row.items()} for a, row in grid.items()}}
    return out


# ------------------------------------------------------------------------------------------------------
# Driver
# ------------------------------------------------------------------------------------------------------
def list_logs(log_dir: str) -> list:
    return sorted(glob.glob(os.path.join(log_dir, '*.json.gz')) + glob.glob(os.path.join(log_dir, '*.json.gz.done')))


def analyze(log_dir: str, bot_name: str = BOT_NAME, sc=None, chunk_files: int = _CHUNK_FILES) -> dict:
    files = list_logs(log_dir)
    if not files:
        raise FileNotFoundError(f'no *.json.gz / *.json.gz.done logs in {log_dir}')
    oracle = ShantenOracle(sc)
    agg1 = {w: defaultdict(float) for w in WHO}
    cells = {w: {d: defaultdict(_stat) for d in ('riichi', 'dama')} for w in WHO}
    games, recs = [], []
    meta = Counter()
    for i in range(0, len(files), chunk_files):
        chunk = [walk_file(fp, bot_name) for fp in files[i:i + chunk_files]]
        keys = [st[1] for g in chunk for pks in g['kyokus'] for pk in pks for st in pk['states']]
        keys += [pk['dealin_key'] for g in chunk for pks in g['kyokus'] for pk in pks if pk['dealin_key'] is not None]
        sh = oracle.resolve(keys)
        for g in chunk:
            for pks in g['kyokus']:
                for pk in pks:
                    _finalize_pk(pk, sh, agg1, cells)
            for r in g['calls']:
                pk = r.pop('pk')
                r['won'], r['dealin'], r['net'] = pk['won'], pk['dealin'], pk['net']
            recs += g['calls']
            meta['kyoku'] += len(g['kyokus'])
            meta['bad_calls'] += g['bad_calls']
            meta['score_checked'] += g['score_checked']
            meta['score_mismatch'] += g['score_mismatch']
            g['kyokus'] = None
            g['calls'] = None
            games.append(g)
    compute_shanten(recs, oracle.sc)
    blocks, audit = _group_blocks(games)
    audit.update({'files': len(files), 'kyoku': int(meta['kyoku']),
                  'calls_skipped_inconsistent_hand': int(meta['bad_calls']),
                  'kyoku_score_transitions_checked': int(meta['score_checked']),
                  'kyoku_score_mismatch': int(meta['score_mismatch'])})
    return {'definitions': DEFINITIONS, 'bot_name': bot_name,
            'unconditional_per_kyoku': _section1(agg1),
            'east1_paired_counterfactual': _section2(blocks),
            'riichi_dama_cell_ev': _section3(cells),
            'open_call_audit': _section4(recs),
            'duplicate_grouping': audit}


def summary_lines(res: dict) -> list:
    s1, s2, s4, au = (res['unconditional_per_kyoku'], res['east1_paired_counterfactual'], res['open_call_audit'],
                      res['duplicate_grouping'])
    out = [f"files={au['files']} kyoku={au['kyoku']} paired_blocks={au['paired_blocks']} "
           f"incomplete={au['incomplete_or_ambiguous_groups']} score_mismatch={au['kyoku_score_mismatch']}"]
    for w in WHO:
        r = s1[w]
        out.append(f"[1] {w:6s} kyoku={r['kyoku']} net/kyoku={r['net_pts_per_kyoku']:+.1f} "
                   f"win={r['win_total_rate']:.4f} (riichi {r['win_riichi_rate']:.4f} dama {r['win_dama_rate']:.4f} "
                   f"open {r['win_open_rate']:.4f}) dealin={r['dealin_total_rate']:.4f} "
                   f"reach={r['reached_riichi_rate']:.4f} open={r['reached_open_rate']:.4f} "
                   f"pt(r/o/n)={r['pt_contribution_per_kyoku']}")
    ow, rd = s2['given_mortal_open_win']['instance'], s2['given_mahjax_riichi_dealin']
    out.append(f"[2] E1 seat pairs={s2['seat_pairs']} net_diff={s2['overall']['net_diff_mean']} | mortal open-win n="
               f"{ow['n']} -> mahjax {ow['mahjax']} | mahjax riichi-dealin n={rd['n_seats']} -> mortal "
               f"{rd['mortal_runs']} diff={rd['net_diff_mean']}")
    ftd = s2['first_tenpai']
    for w in WHO:
        out.append(f"[2] first tenpai {w:6s} closed {ftd[w]['closed']['rate']:.4f} @{ftd[w]['closed']['mean_turn']} "
                   f"any {ftd[w]['any']['rate']:.4f} @{ftd[w]['any']['mean_turn']}")
    for w in WHO:
        c3 = res['riichi_dama_cell_ev'][w]
        out.append(f"[3] {w:6s} riichi {c3['riichi']['all']} dama {c3['dama']['all']}")
    for w in WHO:
        r = s4[w]
        bt = {b: r['blocked_types'][b]['n'] for b in BLOCK_TYPES}
        out.append(f"[4] {w:6s} calls={r['calls']} passed={r['passed_rate']:.4f} blocked={r['blocked_rate']:.4f} {bt}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('log_dir')
    ap.add_argument('--bot-name', default=BOT_NAME)
    ap.add_argument('--out-json', default='')
    ap.add_argument('--chunk-files', type=int, default=_CHUNK_FILES)
    a = ap.parse_args()
    res = analyze(a.log_dir, a.bot_name, chunk_files=a.chunk_files)
    res['log_dir'] = Path(a.log_dir).name
    from provenance_meta import git_provenance, mahjax_provenance, module_sha256s
    res['provenance'] = {**git_provenance(_HERE), **mahjax_provenance(),
                         'module_sha256s': module_sha256s(_HERE, ('diag_dev1000_deep.py', 'diag_call_shanten_logs.py',
                                                                  'diag_mortal_breakdown.py', 'fast_mahjax.py'))}
    for line in summary_lines(res):
        print(line)
    if a.out_json:
        Path(a.out_json).write_text(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
