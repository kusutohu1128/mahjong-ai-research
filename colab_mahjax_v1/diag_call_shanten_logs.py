"""D-26 diagnosis: shanten effect of every chi / pon / daiminkan in libriichi mjai logs (Mahjax vs Mortal).

    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python diag_call_shanten_logs.py LOG_DIR [--bot-name mahjax] [--out-json F]

LOG_DIR holds the ``*.json.gz`` game logs kept by ``eval_vs_mortal_libriichi.py --keep-logs``. Seats whose
``start_game`` name is ``--bot-name`` count as ``mahjax``, every other seat as ``mortal``. Definitions are the
ones of ``call_shanten.call_shanten_table`` (same shanten code, same kuikae rules), evaluated per call:

  cur    = Shanten.number(hand)   if the caller has no meld yet (open call or closed kan)
         = normal-form shanten     otherwise (seven pairs / thirteen orphans are no longer reachable)
  after  = chi / pon : min over kuikae-legal discards t of normal(hand - consumed - t)
           daiminkan : normal(hand - 3*T), before the rinshan draw

Classes (per caller, per call type and in total):
  advance    after <  cur          (``to_tenpai``, counted separately, = every call with after <= 0)
  flat       after == cur, split in priority order into
               (1) tenpai_keep        cur <= 0
               (2) chiitoi_tie        meld-free hand whose cur came from seven pairs / thirteen orphans
                                      (normal(hand) > cur) and whose normal form does advance (after < normal(hand))
               (3) yakuhai_pair_pon   pon of a dragon / the caller's seat wind / the round wind
               (4) other              everything else (a pure shape-breaking call)
  worse      after >  cur
``actual_discard_suboptimal`` counts chi / pon calls whose actual next discard left a higher normal shanten than
``after``. All four tehais are read: this is an offline diagnostic, never a policy input.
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
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from mahjax.ui.mjai import mjai_to_tile  # noqa: E402

from fast_mahjax import load_shanten_cache_flat, normal_shanten_and_discard_shanten, shanten_and_discard_shanten  # noqa: E402

BOT_NAME = 'mahjax'
CALL_TYPES = ('chi', 'pon', 'daiminkan')
CLASSES = ('advance', 'to_tenpai', 'flat', 'flat_tenpai_keep', 'flat_chiitoi_tie', 'flat_yakuhai_pair_pon',
           'flat_other', 'worse')
DEFINITIONS = {
    'cur': 'Shanten.number(hand) if the caller has no meld yet, else normal-form shanten',
    'after': 'chi/pon: min over kuikae-legal discards of normal-form shanten; daiminkan: normal(hand - 3T) pre-rinshan',
    'advance': 'after < cur', 'to_tenpai': 'after <= 0', 'flat': 'after == cur', 'worse': 'after > cur',
    'flat_split_priority': ['tenpai_keep (cur <= 0)', 'chiitoi_tie (meld-free, normal(hand) > cur, after < normal(hand))',
                            'yakuhai_pair_pon', 'other'],
}
_BIG = int(np.iinfo(np.int32).max)
_CHUNK = 256


def fold34(tile_id: int) -> int:
    return {34: 4, 35: 13, 36: 22}.get(int(tile_id), int(tile_id))


def tile34(mjai: str) -> int:
    return fold34(mjai_to_tile(mjai))


def kuikae_forbidden(call_type: str, t: int, consumed34) -> np.ndarray:
    """(34,) bool: tile types the caller may not discard right after the call (Mahjax == libriichi rules)."""
    f = np.zeros(34, bool)
    if call_type == 'daiminkan':
        return f
    f[t] = True
    if call_type == 'chi':
        lo = min(consumed34)
        if lo == t + 1 and t % 9 != 6:  # CHI_L: T+1, T+2 consumed -> T+3 also forbidden
            f[t + 3] = True
        elif max(consumed34) == t - 1 and lo == t - 2 and t % 9 != 2:  # CHI_R: T-2, T-1 -> T-3 also forbidden
            f[t - 3] = True
    return f


def parse_calls(files, bot_name: str = BOT_NAME):
    """-> (records, meta). One record per chi / pon / daiminkan with the caller's pre-call 34-count hand."""
    recs, n_kyoku, n_bad = [], 0, 0
    for fp in files:
        with gzip.open(fp, 'rt') as fh:
            evs = [json.loads(line) for line in fh if line.strip()]
        names = next((e.get('names', []) for e in evs if e.get('type') == 'start_game'), [])
        who_of = ['mahjax' if s < len(names) and names[s] == bot_name else 'mortal' for s in range(4)]
        hands = None
        for ev in evs:
            t = ev.get('type')
            if t == 'start_kyoku':
                n_kyoku += 1
                hands = [np.zeros(34, np.int32) for _ in range(4)]
                for s in range(4):
                    for pai in ev['tehais'][s]:
                        hands[s][tile34(pai)] += 1
                n_meld = [0] * 4
                pending = [None] * 4
                bakaze = 27 + 'ESWN'.index(ev['bakaze'])
                oya = int(ev['oya'])
            elif hands is None:
                continue
            elif t == 'tsumo':
                hands[int(ev['actor'])][tile34(ev['pai'])] += 1
            elif t == 'dahai':
                a, d = int(ev['actor']), tile34(ev['pai'])
                hands[a][d] -= 1
                if pending[a] is not None:
                    pending[a]['actual_discard'] = d
                    pending[a] = None
            elif t in CALL_TYPES:
                a, tt = int(ev['actor']), tile34(ev['pai'])
                cons = [tile34(x) for x in ev.get('consumed', [])]
                hand = hands[a].copy()
                post = hand.copy()
                for c in cons:
                    post[c] -= 1
                if int(hand.sum()) != 13 - 3 * n_meld[a] or post.min() < 0:
                    n_bad += 1
                else:
                    seat_wind = 27 + (a - oya) % 4
                    rec = {'who': who_of[a], 'type': t, 'hand': hand, 'post': post, 'has_meld': n_meld[a] > 0,
                           'forbid': kuikae_forbidden(t, tt, cons), 'actual_discard': -1,
                           'yakuhai': t == 'pon' and (tt >= 31 or tt in (seat_wind, bakaze))}
                    recs.append(rec)
                    pending[a] = rec if t != 'daiminkan' else None
                hands[a] = np.maximum(post, 0)
                n_meld[a] += 1
            elif t == 'ankan':
                a = int(ev['actor'])
                for c in ev.get('consumed', []):
                    hands[a][tile34(c)] -= 1
                n_meld[a] += 1
            elif t == 'kakan':
                hands[int(ev['actor'])][tile34(ev['pai'])] -= 1
            elif t == 'end_kyoku':
                hands = None
    return recs, {'files': len(files), 'kyoku': n_kyoku, 'skipped_inconsistent_hand': n_bad}


def _shanten_batch_fn():
    def one(hand, post, sc):
        cur_any, _ = shanten_and_discard_shanten(hand, sc)
        cur_n, _ = normal_shanten_and_discard_shanten(hand, sc)
        post_n, after_n = normal_shanten_and_discard_shanten(post, sc)
        return cur_any, cur_n, post_n, after_n
    return jax.jit(jax.vmap(one, in_axes=(0, 0, None)))


def compute_shanten(recs, sc) -> None:
    """Adds cur / cur_normal / after / actual_after to every record (in place)."""
    if not recs:
        return
    fn = _shanten_batch_fn()
    for i in range(0, len(recs), _CHUNK):
        part = recs[i:i + _CHUNK]
        pad = _CHUNK - len(part)
        h = np.stack([r['hand'] for r in part] + [part[0]['hand']] * pad)
        p = np.stack([r['post'] for r in part] + [part[0]['post']] * pad)
        cur_any, cur_n, post_n, after_n = (np.asarray(x) for x in fn(jnp.asarray(h), jnp.asarray(p), sc))
        for j, r in enumerate(part):
            r['cur_normal'] = int(cur_n[j])
            r['cur'] = int(cur_n[j]) if r['has_meld'] else int(cur_any[j])
            if r['type'] == 'daiminkan':
                r['after'] = int(post_n[j])
                r['actual_after'] = None
                continue
            ok = (r['post'] > 0) & ~r['forbid']
            r['after'] = int(after_n[j][ok].min()) if ok.any() else _BIG
            d = r['actual_discard']
            r['actual_after'] = int(after_n[j][d]) if d >= 0 and r['post'][d] > 0 else None


def classify(r) -> list:
    cur, after = r['cur'], r['after']
    out = []
    if after < cur:
        out.append('advance')
    if after <= 0:
        out.append('to_tenpai')
    if after == cur:
        out.append('flat')
        if cur <= 0:
            out.append('flat_tenpai_keep')
        elif not r['has_meld'] and r['cur_normal'] > cur and after < r['cur_normal']:
            out.append('flat_chiitoi_tie')
        elif r['yakuhai']:
            out.append('flat_yakuhai_pair_pon')
        else:
            out.append('flat_other')
    if after > cur:
        out.append('worse')
    return out


def summarize(recs) -> dict:
    cnt = {w: {k: defaultdict(int) for k in ('all',) + CALL_TYPES} for w in ('mahjax', 'mortal')}
    for r in recs:
        if r['after'] == _BIG:
            for k in ('all', r['type']):
                cnt[r['who']][k]['no_legal_discard'] += 1
            continue
        tags = classify(r)
        sub = r['actual_after'] is not None and r['actual_after'] > r['after']
        for k in ('all', r['type']):
            c = cnt[r['who']][k]
            c['calls'] += 1
            for tg in tags:
                c[tg] += 1
            c['actual_discard_suboptimal'] += int(sub)
            c['actual_discard_known'] += int(r['actual_after'] is not None)
    out = {}
    for w, by in cnt.items():
        out[w] = {}
        for k, c in by.items():
            n = c['calls']
            row = {'calls': n, **{cl: c[cl] for cl in CLASSES},
                   'actual_discard_suboptimal': c['actual_discard_suboptimal'],
                   'actual_discard_known': c['actual_discard_known'], 'no_legal_discard': c['no_legal_discard']}
            row['rates'] = {cl: round(c[cl] / max(n, 1), 4) for cl in CLASSES}
            row['rates']['actual_discard_suboptimal'] = round(c['actual_discard_suboptimal'] / max(c['actual_discard_known'], 1), 4)
            out[w][k] = row
    return out


def analyze(log_dir: str, bot_name: str = BOT_NAME, sc=None) -> dict:
    files = sorted(glob.glob(os.path.join(log_dir, '*.json.gz*')))
    if not files:
        raise FileNotFoundError(f'no *.json.gz logs in {log_dir}')
    recs, meta = parse_calls(files, bot_name)
    compute_shanten(recs, load_shanten_cache_flat() if sc is None else sc)
    return {'definitions': DEFINITIONS, **meta, 'bot_name': bot_name, 'by_caller': summarize(recs)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('log_dir')
    ap.add_argument('--bot-name', default=BOT_NAME)
    ap.add_argument('--out-json', default='')
    a = ap.parse_args()
    res = analyze(a.log_dir, a.bot_name)
    res['log_dir'] = Path(a.log_dir).name
    txt = json.dumps(res, indent=2)
    print(txt)
    if a.out_json:
        Path(a.out_json).write_text(txt)


if __name__ == '__main__':
    main()
