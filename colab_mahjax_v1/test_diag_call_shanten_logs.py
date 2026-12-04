"""Synthetic-log tests for diag_call_shanten_logs.py (D-26 call-shanten diagnosis).

    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python -m unittest test_diag_call_shanten_logs -v
"""
from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault('JAX_PLATFORMS', 'cpu')

from diag_call_shanten_logs import analyze  # noqa: E402

_HERE = Path(__file__).resolve().parent
HONORS = 'ESWNPFC'
FILLER = ['1m', '1m', '9m', '9m', '1p', '1p', '9p', '9p', '1s', '1s', '9s', '9s', 'S']


def tiles(s: str) -> list:
    """'45m123p11z' -> ['4m', '5m', '1p', '2p', '3p', 'E', 'E'] (z: 1-7 = E S W N P F C)."""
    out, digits = [], []
    for ch in s:
        if ch.isdigit():
            digits.append(ch)
            continue
        out += [HONORS[int(d) - 1] if ch == 'z' else d + ch for d in digits]
        digits = []
    return out


def kyoku(hand0: str, events, caller_hand_seat=0):
    """start_kyoku with ``hand0`` for ``caller_hand_seat``; every discarder's tehai holds its discards."""
    tehais = [None] * 4
    tehais[caller_hand_seat] = tiles(hand0)
    for s in range(4):
        if tehais[s] is None:
            mine = [ev['pai'] for ev in events if ev['type'] == 'dahai' and ev['actor'] == s]
            tehais[s] = (mine + FILLER)[:13]
    assert all(len(t) == 13 for t in tehais), [len(t) for t in tehais]
    return [{'type': 'start_kyoku', 'bakaze': 'E', 'kyoku': 1, 'honba': 0, 'kyotaku': 0, 'oya': 0,
             'scores': [25000] * 4, 'dora_marker': '1m', 'tehais': tehais}, *events, {'type': 'end_kyoku'}]


def d(a, pai):
    return {'type': 'dahai', 'actor': a, 'pai': pai, 'tsumogiri': False}


def call(kind, a, tgt, pai, cons):
    return {'type': kind, 'actor': a, 'target': tgt, 'pai': pai, 'consumed': cons}


def synthetic_game():
    ks = [
        # K1 mahjax chi 3m on 45m: 1-shanten -> tenpai (advance + to_tenpai), best discard N taken
        kyoku('45m123p789p23s114z', [d(3, '3m'), call('chi', 0, 3, '3m', ['4m', '5m']), d(0, 'N')]),
        # K2 mahjax tenpai-keeping chun pon
        kyoku('123m456p789s22s77z', [d(1, 'C'), call('pon', 0, 1, 'C', ['C', 'C']), d(0, '2s')]),
        # K3 mahjax meld-free hand whose cur comes from seven pairs: flat, normal form advances
        kyoku('26m258p1579s3477z', [d(2, 'C'), call('pon', 0, 2, 'C', ['C', 'C'])]),
        # K4 mahjax hatsu pair pon that keeps 3-shanten
        kyoku('2378m79p268s4566z', [d(1, 'F'), call('pon', 0, 1, 'F', ['F', 'F'])]),
        # K5 mahjax pon breaking two runs: tenpai -> 1-shanten (worse)
        kyoku('123m234m567p789s1z', [d(2, '2m'), call('pon', 0, 2, '2m', ['2m', '2m'])]),
        # K6 mahjax shape-breaking chi (1 -> 1, flat other) then a worse-than-best discard (E pair)
        kyoku('456m123p789p25s11z', [d(3, '3m'), call('chi', 0, 3, '3m', ['4m', '5m']), d(0, 'E')]),
        # K7 MORTAL (seat 1) advancing chi: counted for mortal only
        kyoku('45m123p789p23s114z', [d(0, '3m'), call('chi', 1, 0, '3m', ['4m', '5m']), d(1, 'N')],
              caller_hand_seat=1),
        # K8 mahjax Fable A-1: 2m pon (meld-free: cur from thirteen orphans), then with 1 meld the EE pon is
        #    normal 5 -> 4 = advance (the meld-blind Shanten.number would call it 3 -> 4 = worse)
        kyoku('9m1p1s1134567z223m', [d(1, '2m'), call('pon', 0, 1, '2m', ['2m', '2m']), d(0, '3m'), d(3, 'E'),
                                      call('pon', 0, 3, 'E', ['E', 'E'])]),
        # K9 mahjax daiminkan of a concealed triplet: tenpai kept before the rinshan draw
        kyoku('123m456p222p789s1z', [d(1, '2p'), call('daiminkan', 0, 1, '2p', ['2p', '2p', '2p'])]),
    ]
    evs = [{'type': 'start_game', 'names': ['mahjax', 'mortal', 'mortal', 'mortal']}]
    for k in ks:
        evs += k
    return evs + [{'type': 'end_game'}]


class TestDiagCallShantenLogs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        with gzip.open(Path(cls.td.name) / '1_2_0.json.gz', 'wt') as fh:
            for ev in synthetic_game():
                fh.write(json.dumps(ev) + '\n')
        cls.res = analyze(cls.td.name)

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def test_totals(self):
        r = self.res
        self.assertEqual((r['files'], r['kyoku'], r['skipped_inconsistent_hand']), (1, 9, 0))
        m = r['by_caller']['mahjax']
        self.assertEqual((m['all']['calls'], m['chi']['calls'], m['pon']['calls'], m['daiminkan']['calls']), (9, 2, 6, 1))
        self.assertEqual(r['by_caller']['mortal']['all']['calls'], 1)

    def test_classes(self):
        m = self.res['by_caller']['mahjax']
        a = m['all']
        # advance: K1 chi, K8 second pon; to_tenpai: K1, K2, K9
        self.assertEqual((a['advance'], a['to_tenpai']), (2, 3))
        # flat: K2 + K9 tenpai keep, K3 chiitoi tie, K4 yakuhai, K6 other
        self.assertEqual((a['flat'], a['flat_tenpai_keep'], a['flat_chiitoi_tie'], a['flat_yakuhai_pair_pon'],
                          a['flat_other']), (5, 2, 1, 1, 1))
        # worse: K5 and K8's first (meld-free) pon
        self.assertEqual(a['worse'], 2)
        self.assertEqual(a['advance'] + a['flat'] + a['worse'], a['calls'])
        self.assertEqual(a['flat'], a['flat_tenpai_keep'] + a['flat_chiitoi_tie'] + a['flat_yakuhai_pair_pon']
                         + a['flat_other'])
        self.assertEqual((m['chi']['advance'], m['chi']['flat_other'], m['daiminkan']['flat_tenpai_keep']), (1, 1, 1))
        self.assertEqual(m['pon']['advance'], 1)  # the Fable EE pon on an already-open hand
        mo = self.res['by_caller']['mortal']['all']
        self.assertEqual((mo['advance'], mo['to_tenpai'], mo['flat'], mo['worse']), (1, 1, 0, 0))
        self.assertAlmostEqual(a['rates']['advance'], 2 / 9, places=4)

    def test_actual_discard(self):
        a = self.res['by_caller']['mahjax']['all']
        # actual discards known for K1 (N, best), K2 (2s, tenpai kept), K6 (E, suboptimal), K8 first pon (3m)
        self.assertEqual(a['actual_discard_known'], 4)
        self.assertEqual(a['actual_discard_suboptimal'], 1)

    def test_cli(self):
        out = Path(self.td.name) / 'out.json'
        env = {**os.environ, 'JAX_PLATFORMS': 'cpu', 'CUDA_VISIBLE_DEVICES': ''}
        subprocess.run([sys.executable, str(_HERE / 'diag_call_shanten_logs.py'), self.td.name, '--out-json', str(out)],
                       check=True, env=env, capture_output=True, cwd=str(_HERE))
        got = json.loads(out.read_text())
        self.assertEqual(got['by_caller'], self.res['by_caller'])


if __name__ == '__main__':
    unittest.main()
