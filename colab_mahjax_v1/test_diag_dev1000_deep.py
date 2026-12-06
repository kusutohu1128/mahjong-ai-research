"""Synthetic Duplicate-log tests for diag_dev1000_deep.py (D-26 deep diagnosis).

    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python -m unittest test_diag_dev1000_deep -v

One block = 4 hanchans with the same East-1 deal; mahjax sits on seat 0 (log a), 1 (b), 2 (c), 3 (d).
East-1 deal (dora marker 1p -> dora 2p):
  seat 0  123m456m79m23p55sE   draws 8m, discards E -> pinfu tenpai on 1p/4p (7 live tiles)
  seat 1  PP234p5pr67p34s99sW  pon P from seat 2 -> tenpai on 2s/5s (advance, after 0, dora 2p + red 5p = 2)
  seat 2  2378m79p268sNPFF     draws S, discards P; pon F = flat yakuhai pon (blocked by advance_or_tenpai)
  seat 3  26m258p1579sWNCC     pon C = chiitoi tie (blocked)
  a: mahjax 0 riichi, mortal 1 pon P, mahjax 0 deals 5s into mortal 1 (+ an East-2 kyoku, see below)
  b: mortal 0 dama, mahjax 1 passes the pon and deals 4p into mortal 0 (closed, 1-shanten)
  c: mortal 0 riichi, mortal 1 pon P, mahjax 2 pon F, mortal 0 deals 5s into mortal 1
  d: mortal 0 riichi, mortal 1 pon P, mahjax 3 pon C, mortal 0 deals 5s into mortal 1
East-2 of log a (mahjax seat 0): mortal 1 riichi (good wait, tanyao/pinfu), mortal 2 riichi under that threat on a
bad kanchan wait without other yaku, two-tenpai ryukyoku.
"""
from __future__ import annotations

import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import jax.numpy as jnp  # noqa: E402

import diag_dev1000_deep as dd  # noqa: E402
from fast_mahjax import normal_shanten_and_discard_shanten, shanten_and_discard_shanten  # noqa: E402
from test_diag_call_shanten_logs import tiles  # noqa: E402

_HERE = Path(__file__).resolve().parent
SEED, KEY = 424242, 99
E1_TEHAIS = [tiles('123456m79m23p55s1z'), ['P', 'P'] + tiles('234p') + ['5pr'] + tiles('67p34s99s3z'),
             tiles('2378m79p268s4566z'), tiles('26m258p1579s3477z')]
E2_TEHAIS = [tiles('147m147p258s1234z'), tiles('234m567p345s67s88p'), tiles('123m456p789s99p3m1z'),
             tiles('258m258p369s1235z')]


def ts(a, pai):
    return {'type': 'tsumo', 'actor': a, 'pai': pai}


def d(a, pai):
    return {'type': 'dahai', 'actor': a, 'pai': pai, 'tsumogiri': False}


def reach(a, pai):
    return [{'type': 'reach', 'actor': a}, d(a, pai), {'type': 'reach_accepted', 'actor': a}]


def pon(a, tgt, pai):
    return {'type': 'pon', 'actor': a, 'target': tgt, 'pai': pai, 'consumed': [pai, pai]}


def hora(a, tgt, deltas):
    return {'type': 'hora', 'actor': a, 'target': tgt, 'deltas': deltas, 'ura_markers': []}


def start(kyoku, oya, scores, dora, tehais):
    return {'type': 'start_kyoku', 'bakaze': 'E', 'dora_marker': dora, 'kyoku': kyoku, 'honba': 0, 'kyotaku': 0,
            'oya': oya, 'scores': scores, 'tehais': tehais}


def e1_events(split: str) -> list:
    if split == 'b':
        body = [ts(0, '8m'), d(0, 'E'), ts(1, '1s'), d(1, 'W'), ts(2, 'S'), d(2, 'P'), ts(3, '1m'), d(3, '1m'),
                ts(0, '5s'), d(0, '5s'), ts(1, '4p'), d(1, '4p'), hora(0, 1, [1500, -1500, 0, 0])]
    else:
        body = [ts(0, '8m'), *reach(0, 'E'), ts(1, '1s'), d(1, 'W'), ts(2, 'S'), d(2, 'P'), pon(1, 2, 'P'), d(1, '1s'),
                ts(2, 'C'), d(2, 'C')]
        if split == 'a':
            body += [ts(3, 'F'), d(3, 'F')]
        elif split == 'c':
            body += [ts(3, 'F'), d(3, 'F'), pon(2, 3, 'F'), d(2, 'N'), ts(3, '1m'), d(3, '1m')]
        else:
            body += [pon(3, 2, 'C'), d(3, 'W')]
        body += [ts(0, '5s'), d(0, '5s'), hora(1, 0, [-1000, 2000, 0, 0])]
    return [start(1, 0, [25000] * 4, '1p', E1_TEHAIS), *body, {'type': 'end_kyoku'}]


def e2_events() -> list:
    return [start(2, 1, [23000, 27000, 25000, 25000], '9m', E2_TEHAIS), ts(1, 'N'), *reach(1, 'N'), ts(2, '1m'),
            *reach(2, 'E'), {'type': 'ryukyoku', 'deltas': [-1500, 1500, 1500, -1500]}, {'type': 'end_kyoku'}]


def game(split: str, with_seed: bool = True) -> list:
    seat = 'abcd'.index(split)
    names = ['mortal'] * 4
    names[seat] = 'mahjax'
    sg = {'type': 'start_game', 'names': names}
    if with_seed:
        sg['seed'] = [SEED, KEY]
    evs = [sg, *e1_events(split)]
    if split == 'a':
        evs += e2_events()
    return evs + [{'type': 'end_game'}]


def write_log(path: Path, evs) -> None:
    with gzip.open(path, 'wt') as fh:
        for ev in evs:
            fh.write(json.dumps(ev) + '\n')


class TestDiagDev1000Deep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        root = Path(cls.td.name)
        cls.std = root / 'std'
        cls.std.mkdir()
        for sp in 'abcd':  # the evaluator's naming; two chunks already renamed to .done
            write_log(cls.std / f'{SEED}_{KEY}_{sp}.json.gz{".done" if sp in "ac" else ""}', game(sp))
        cls.oracle = dd.ShantenOracle()
        cls.res = dd.analyze(str(cls.std), sc=cls.oracle.sc)

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def test_shanten_oracle_matches_fast_mahjax(self):
        hands = [tiles('123456m79m23p55s1z'), tiles('2378m79p268s4566z'), tiles('26m258p1579s3477z'),
                 tiles('123456789m23p55s'), tiles('19m19p19s1234567z'), tiles('1122m3344p5566s7z'), tiles('234p567p34s99s')]
        keys, want = [], []
        for h in hands:
            c = np.zeros(34, np.int32)
            for t in h:
                c[dd.tile34(t)] += 1
            for has_meld in (False, True):
                keys.append(dd.ShantenOracle.key(c, has_meld))
                f = normal_shanten_and_discard_shanten if has_meld else shanten_and_discard_shanten
                want.append(int(f(jnp.asarray(c), self.oracle.sc)[0]))
        got = self.oracle.resolve(keys)
        self.assertEqual([got[k] for k in keys], want)
        self.assertEqual(want[0], 1)  # seat-0 haipai: 1-shanten
        self.assertEqual(want[6:8], [0, 0])

    def test_dora_and_yaku_helpers(self):
        self.assertEqual([dd.dora_of(x) for x in (0, 8, 9, 26, 27, 30, 31, 33)], [1, 0, 10, 18, 28, 27, 32, 31])
        c = np.zeros(34, np.int32)
        for t in tiles('123456789m23p55s'):
            c[dd.tile34(t)] += 1
        waits = dd._waits(c.astype(np.int8).tobytes(), 0)
        self.assertEqual(waits, (9, 12))
        self.assertEqual(dd.nonriichi_yaku(c, [], 27, 27, waits), ['pinfu'])
        c2 = np.zeros(34, np.int32)
        for t in tiles('234m567p345s67s88p'):
            c2[dd.tile34(t)] += 1
        self.assertEqual(dd.nonriichi_yaku(c2, [], 28, 27, dd._waits(c2.astype(np.int8).tobytes(), 0)),
                         ['tanyao', 'pinfu'])
        c3 = np.zeros(34, np.int32)
        for t in tiles('11233m456p789s99p'):
            c3[dd.tile34(t)] += 1
        w3 = dd._waits(c3.astype(np.int8).tobytes(), 0)
        self.assertEqual(w3, (1,))
        self.assertEqual(dd.nonriichi_yaku(c3, [], 29, 27, w3), [])
        c4 = np.zeros(34, np.int32)
        for t in tiles('11223344m5566s7z'):
            c4[dd.tile34(t)] += 1
        self.assertIn('chiitoitsu', dd.nonriichi_yaku(c4, [], 27, 27, dd._waits(c4.astype(np.int8).tobytes(), 0)))
        c5 = np.zeros(34, np.int32)
        for t in tiles('123m456m78m555z11z'):
            c5[dd.tile34(t)] += 1
        self.assertEqual(dd.nonriichi_yaku(c5, [], 28, 27, dd._waits(c5.astype(np.int8).tobytes(), 0)),
                         ['yakuhai', 'honitsu'])

    def test_grouping(self):
        au = self.res['duplicate_grouping']
        self.assertEqual((au['files'], au['kyoku'], au['groups'], au['paired_blocks']), (4, 5, 1, 1))
        self.assertEqual((au['incomplete_or_ambiguous_groups'], au['paired_blocks_with_seed_mismatch'],
                          au['seeds_split_across_keys'], au['logs_with_seed']), (0, 0, 0, 4))
        self.assertEqual((au['kyoku_score_transitions_checked'], au['kyoku_score_mismatch'],
                          au['calls_skipped_inconsistent_hand']), (1, 0, 0))

    def test_grouping_ignores_file_names(self):
        """Anonymous file names, no seed in start_game, plus an unrelated log: same pairing by the deal key."""
        anon = Path(self.td.name) / 'anon'
        anon.mkdir()
        for i, sp in enumerate('dbca'):
            write_log(anon / f'game{i}.json.gz', game(sp, with_seed=False))
        other = game('a', with_seed=False)
        other[1] = {**other[1], 'dora_marker': '2p'}
        write_log(anon / 'zz_other.json.gz.done', other[:1] + other[1:2] + [{'type': 'end_kyoku'}, {'type': 'end_game'}])
        res = dd.analyze(str(anon), sc=self.oracle.sc)
        au = res['duplicate_grouping']
        self.assertEqual((au['files'], au['groups'], au['paired_blocks'], au['incomplete_or_ambiguous_groups'],
                          au['logs_with_seed']), (5, 2, 1, 1, 0))
        self.assertEqual(res['east1_paired_counterfactual'], self.res['east1_paired_counterfactual'])

    def test_section1_unconditional(self):
        s1 = self.res['unconditional_per_kyoku']
        m, o = s1['mahjax'], s1['mortal']
        self.assertEqual((m['kyoku'], o['kyoku']), (5, 15))
        self.assertAlmostEqual(m['net_pts_per_kyoku'], -1000.0)
        self.assertAlmostEqual(o['net_pts_per_kyoku'], 200.0)
        self.assertEqual((m['win_total_rate'], m['dealin_total_rate'], m['dealin_while_riichi_rate'],
                          m['dealin_while_closed_nontenpai_rate'], m['dealin_while_closed_tenpai_rate'],
                          m['dealin_while_open_rate']), (0.0, 0.4, 0.2, 0.2, 0.0, 0.0))
        self.assertEqual((m['reached_riichi_rate'], m['reached_open_rate'], m['neither_rate']), (0.2, 0.4, 0.4))
        self.assertEqual(m['pt_contribution_per_kyoku'], {'riichi': -400.0, 'open': 0.0, 'neither': -600.0})
        self.assertAlmostEqual(o['win_total_rate'], round(4 / 15, 4))
        self.assertAlmostEqual(o['win_open_rate'], round(3 / 15, 4))
        self.assertAlmostEqual(o['win_dama_rate'], round(1 / 15, 4))
        self.assertEqual(o['win_riichi_rate'], 0.0)
        self.assertAlmostEqual(o['dealin_while_riichi_rate'], round(2 / 15, 4))
        self.assertEqual(o['counts']['dealin'], 2)
        self.assertAlmostEqual(o['reached_riichi_rate'], round(4 / 15, 4))
        self.assertAlmostEqual(o['reached_open_rate'], 0.2)
        self.assertEqual(o['pt_contribution_per_kyoku'], {'riichi': -200.0, 'open': 400.0, 'neither': 0.0})
        self.assertEqual(o['by_reached_state']['open'], {'n': 3, 'win_rate': 1.0, 'dealin_rate': 0.0, 'net_pts': 2000.0})
        for r in (m, o):
            self.assertAlmostEqual(sum(r['pt_contribution_per_kyoku'].values()), r['net_pts_per_kyoku'], places=1)

    def test_section2_east1_paired(self):
        s2 = self.res['east1_paired_counterfactual']
        self.assertEqual((s2['paired_blocks'], s2['seat_pairs']), (1, 4))
        self.assertEqual(s2['overall']['mahjax_category'],
                         {'open_win': 0, 'open_nonwin': 2, 'riichi_win': 0, 'riichi_nonwin': 1, 'closed_no_riichi': 1})
        self.assertEqual(s2['overall']['mortal_category'],
                         {'open_win': 3, 'open_nonwin': 0, 'riichi_win': 0, 'riichi_nonwin': 2, 'closed_no_riichi': 7})
        # seat 0: -2000 - mean(1500, -2000, -2000); seat 1: -1500 - 2000; seats 2, 3: 0
        self.assertAlmostEqual(s2['overall']['net_diff_mean'], round((-2000 + 2500 / 3 - 3500) / 4, 1))
        ow = s2['given_mortal_open_win']
        self.assertEqual(ow['instance']['n'], 3)
        self.assertEqual(ow['instance']['mahjax']['closed_no_riichi'], 3)
        self.assertEqual(ow['instance']['net_diff_mean'], -3500.0)
        self.assertEqual((ow['majority']['n'], ow['majority']['mahjax']['closed_no_riichi'],
                          ow['majority']['net_diff_mean']), (1, 1, -3500.0))
        dw = s2['given_mortal_dama_win']
        self.assertEqual((dw['instance']['n'], dw['instance']['mahjax']['riichi_nonwin'], dw['instance']['net_diff_mean']),
                         (1, 1, -3500.0))
        self.assertEqual(dw['majority']['n'], 0)
        rd = s2['given_mahjax_riichi_dealin']
        self.assertEqual(rd['n_seats'], 1)
        self.assertEqual(rd['mortal_runs'], {'riichi': 2, 'dama_or_fold_closed': 1, 'open': 0})
        self.assertEqual(rd['mortal_majority']['riichi'], 1)
        self.assertAlmostEqual(rd['net_diff_mean'], round(-2000 + 2500 / 3, 1))
        self.assertAlmostEqual(rd['mortal_win_rate'], round(1 / 3, 4))
        self.assertAlmostEqual(rd['mortal_dealin_rate'], round(2 / 3, 4))
        ft = s2['first_tenpai']
        self.assertEqual((ft['mahjax']['closed']['reached'], ft['mahjax']['closed']['mean_turn'],
                          ft['mahjax']['any']['reached'], ft['mahjax']['any']['mean_turn']), (1, 1.0, 1, 1.0))
        self.assertEqual((ft['mortal']['closed']['n'], ft['mortal']['closed']['reached'], ft['mortal']['closed']['mean_turn']),
                         (12, 3, 1.0))
        self.assertEqual((ft['mortal']['any']['reached'], ft['mortal']['any']['mean_turn']), (6, 1.5))
        self.assertEqual(ft['mortal']['any']['by_turn_6_rate'], 0.5)
        self.assertEqual(ft['paired_turn_diff']['closed'], {'n': 1, 'mean_diff': 0.0})

    def test_section3_cells(self):
        s3 = self.res['riichi_dama_cell_ev']
        good = 'good_wait|early|no_threat|has_nonriichi_yaku'
        self.assertEqual(s3['mahjax']['riichi']['cells'],
                         {good: {'n': 1, 'win_rate': 0.0, 'dealin_rate': 1.0, 'net_pts': -2000.0}})
        self.assertEqual(s3['mahjax']['dama']['all']['n'], 0)
        self.assertEqual(s3['mortal']['dama']['cells'],
                         {good: {'n': 1, 'win_rate': 1.0, 'dealin_rate': 0.0, 'net_pts': 1500.0}})
        rc = s3['mortal']['riichi']['cells']
        self.assertEqual(set(rc), {good, 'bad_wait|early|opp_threat|riichi_only'})
        self.assertEqual(rc[good], {'n': 3, 'win_rate': 0.0, 'dealin_rate': round(2 / 3, 4), 'net_pts': -1166.7})
        self.assertEqual(rc['bad_wait|early|opp_threat|riichi_only'],
                         {'n': 1, 'win_rate': 0.0, 'dealin_rate': 0.0, 'net_pts': 500.0})
        mg = s3['mortal']['riichi']['marginals']
        self.assertEqual((mg['wait']['good_wait']['n'], mg['wait']['bad_wait']['n'], mg['wait']['mid_wait']['n']), (3, 1, 0))
        self.assertEqual((mg['threat']['opp_threat']['n'], mg['yaku']['riichi_only']['n'], mg['turn']['early']['n']),
                         (1, 1, 4))
        self.assertEqual(s3['mortal']['riichi']['all']['n'], 4)

    def test_section4_call_audit(self):
        s4 = self.res['open_call_audit']
        mo, mx = s4['mortal'], s4['mahjax']
        self.assertEqual((mo['calls'], mo['passed'], mo['blocked'], mo['passed_split']['advance']), (3, 3, 0, 3))
        self.assertEqual(mo['passed_by_after_sh_dora']['after_0']['dora_2plus'],
                         {'n': 3, 'win_rate': 1.0, 'dealin_rate': 0.0, 'net_pts': 2000.0})
        self.assertEqual(mo['passed_by_after_sh_dora']['after_0']['dora_0']['n'], 0)
        self.assertEqual(mo['by_call_type']['pon'], {'passed': 3, 'blocked': 0})
        self.assertEqual((mx['calls'], mx['passed'], mx['blocked'], mx['blocked_rate']), (2, 0, 2, 1.0))
        self.assertEqual(mx['blocked_types']['yakuhai_pair_pon'],
                         {'n': 1, 'win_rate': 0.0, 'dealin_rate': 0.0, 'net_pts': 0.0, 'share_of_calls': 0.5})
        self.assertEqual(mx['blocked_types']['chiitoi_tie']['n'], 1)
        self.assertEqual((mx['blocked_types']['flat_other']['n'], mx['blocked_types']['worse']['n']), (0, 0))

    def test_cli(self):
        out = Path(self.td.name) / 'out.json'
        env = {**os.environ, 'JAX_PLATFORMS': 'cpu', 'CUDA_VISIBLE_DEVICES': ''}
        p = subprocess.run([sys.executable, str(_HERE / 'diag_dev1000_deep.py'), str(self.std), '--out-json', str(out)],
                           check=True, env=env, capture_output=True, text=True, cwd=str(_HERE))
        self.assertIn('paired_blocks=1', p.stdout)
        got = json.loads(out.read_text())
        self.assertEqual(got['log_dir'], 'std')
        self.assertIn('module_sha256s', got['provenance'])
        for k in ('unconditional_per_kyoku', 'east1_paired_counterfactual', 'riichi_dama_cell_ev', 'open_call_audit',
                  'duplicate_grouping'):
            self.assertEqual(got[k], json.loads(json.dumps(self.res[k])), k)


if __name__ == '__main__':
    unittest.main()
