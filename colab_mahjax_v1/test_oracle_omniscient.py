"""CPU tests for the isolated OMNISCIENT v7_oracle experiment (oracle_omniscient.py) and its safety guards.

    cd colab_mahjax_v1
    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= /tmp/mjtrain-venv/bin/python -m unittest test_oracle_omniscient -v

Covers:
  1. prefix: tile[:, :63] / glob[:76] of fast_observe_oracle_v7 bit-identical to fast_observe_v7.
  2. upcoming live draws (tile + drawer seat) and per-seat remaining draws against real env.step() trajectories,
     from discard nodes AND call / ron nodes; the encoded channels equal the ones rebuilt from the observed draws.
  3. dora: revealed kan-dora / ura indicators and rinshan tiles were predicted by the future channels.
  4. exact 18x equivariance of the features (0.0) and of an FP32 v7 Tile-Transformer on oracle dims (< 1e-4).
  5. isolation: fair v7 obs ignores hidden info, oracle obs does not; eval_vs_mortal_libriichi / riichilab_bot /
     policy_fn_for refuse oracle checkpoints; trainer refuses oracle <-> fair cross-resume and bad flag combos.
  6. tiny CPU collect -> update -> save -> resume -> internal Mahjax eval with v7_oracle + Tile-Transformer v7.
Seeds: Mahjax PRNGKey 31,415,000 .. 31,415,999 and trainer --seed 31415 (outside every SEED_LEDGER range).
"""
from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import mahjax  # noqa: E402
from mahjax.common.action import Action  # noqa: E402

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import fast_mahjax as fm  # noqa: E402
import oracle_omniscient as oo  # noqa: E402
from check_fast_observe_v4 import relabel_state, scramble_hidden  # noqa: E402

SEED0 = 31_415_000
ENV_CPU = {**os.environ, 'JAX_PLATFORMS': 'cpu', 'CUDA_VISIBLE_DEVICES': ''}
NT, NG = oo.FAST_TILE_CHANNELS_ORACLE, oo.FAST_GLOB_DIM_ORACLE

_CACHE = {}


def _sc():
    if 'sc' not in _CACHE:
        _CACHE['sc'] = fm.load_shanten_cache_flat()
    return _CACHE['sc']


def _jit():
    if 'jit' not in _CACHE:
        env = mahjax.make('red_4p', round_mode='single', order_points=[0, 0, 0, 0])
        _CACHE['jit'] = dict(
            env=env, step=jax.jit(env.step), obs7=jax.jit(fm.fast_observe_v7),
            orc=jax.jit(oo.fast_observe_oracle_v7), slots=jax.jit(oo.live_draw_slots))
    return _CACHE['jit']


def _games(n_games=6, max_steps=400, seed=SEED0, kan_p=0.9, call_p=0.5):
    """Per-game lists of consecutive non-terminal states; kan-heavy / call-heavy random play (single round)."""
    key_name = ('games', n_games, max_steps, seed, kan_p, call_p)
    if key_name in _CACHE:
        return _CACHE[key_name]
    J = _jit()
    rng = np.random.default_rng(seed)
    out = []
    for g in range(n_games):
        key = jax.random.PRNGKey(seed + g)
        st = J['env'].init(key)
        seq = []
        for i in range(max_steps):
            if bool(st.terminated):
                break
            seq.append(st)
            m = np.asarray(st.legal_action_mask)
            legal = np.flatnonzero(m)
            kans = [a for a in legal if 37 <= a < 71 or a == int(Action.OPEN_KAN)]
            calls = [a for a in legal if int(Action.PON) <= a <= int(Action.CHI_R_RED)]
            if kans and rng.random() < kan_p:
                a = int(rng.choice(kans))
            elif m[Action.TSUMO] or m[Action.RON]:
                a = int(Action.TSUMO if m[Action.TSUMO] else Action.RON)
            elif calls and rng.random() < call_p:
                a = int(rng.choice(calls))
            else:
                a = int(rng.choice(legal))
            st = J['step'](st, jnp.int32(a), jax.random.fold_in(key, i + 1))
        out.append(seq)
    _CACHE[key_name] = out
    return out


def _all_states():
    return [s for seq in _games() for s in seq]


def _is_discard_node(st):
    m = np.asarray(st.legal_action_mask)
    return bool(m[:37].any() or m[Action.TSUMOGIRI])


def _rollout_draws(st, key, max_draws=None):
    """Play from ``st`` with PASS on every claim and a discard otherwise (never riichi / tsumo / kan / call).
    -> (list of (folded tile, absolute drawer), exhausted: bool)."""
    J = _jit()
    rng = np.random.default_rng(int(jax.random.randint(key, (), 0, 2 ** 30)))
    draws = []
    s = st
    for k in range(400):
        if bool(s.terminated) or (max_draws is not None and len(draws) >= max_draws):
            break
        m = np.asarray(s.legal_action_mask)
        if m[Action.PASS]:
            a = int(Action.PASS)
        elif m[Action.TSUMOGIRI]:
            a = int(Action.TSUMOGIRI)
        else:
            cand = np.flatnonzero(m[:37])
            a = int(rng.choice(cand)) if len(cand) else int(np.flatnonzero(m)[0])
        nx = int(s.round_state.next_deck_ix)
        s2 = J['step'](s, jnp.int32(a), jax.random.fold_in(key, k))
        if (not bool(s2.terminated)) and int(s2.round_state.next_deck_ix) == nx - 1:
            draws.append((int(fm._fold_red(s.round_state.deck[nx])), int(s2.current_player)))
        s = s2
    exhausted = bool(s.terminated) and int(s.round_state.next_deck_ix) < int(s.round_state.last_deck_ix)
    return draws, exhausted


def _tiny_v7_params(n_tc, n_gd, key=0):
    from phase4_v7_modules import init_actor_v7, set_init_bias_v7
    return set_init_bias_v7(init_actor_v7(jax.random.PRNGKey(key), n_tc, n_gd, 32, 2, 48, 64, 2, 16),
                            pass_bias=1.5, riichi_bias=0.8)


# ======================================================================================================
class TestOracleFeatures(unittest.TestCase):
    def test_1_prefix_bit_identity_and_shapes(self):
        J, sc = _jit(), _sc()
        states = _all_states()
        self.assertGreater(len(states), 200)
        n_bad = 0
        for st in states:
            tf7, gf7 = (np.asarray(x) for x in J['obs7'](st, sc))
            tfo, gfo = (np.asarray(x) for x in J['orc'](st, sc))
            self.assertEqual(tfo.shape, (34, NT))
            self.assertEqual(gfo.shape, (NG,))
            self.assertTrue(np.isfinite(tfo).all() and np.isfinite(gfo).all())
            n_bad += int(not (np.array_equal(tfo[:, :63], tf7) and np.array_equal(gfo[:76], gf7)))
        print(f'\n  prefix bit-identity: {len(states) - n_bad}/{len(states)} states', flush=True)
        self.assertEqual(n_bad, 0)

    def test_2_future_draws_vs_env_step(self):
        """Every predicted upcoming live draw (tile AND drawer) matches real env.step(), from both node kinds."""
        J, sc = _jit(), _sc()
        states = _all_states()
        n_ok = n_bad = n_chan = n_left = 0
        kinds = {'discard': 0, 'call': 0}
        for idx, st in enumerate(states):
            tile, drel, valid = (np.asarray(x) for x in J['slots'](st))
            c = int(st.current_player)
            kind = 'discard' if _is_discard_node(st) else 'call'
            kinds[kind] += 1
            full = idx % 12 == 0
            draws, exhausted = _rollout_draws(st, jax.random.PRNGKey(SEED0 + 500 + idx),
                                              max_draws=None if full else oo.N_DRAW_SLOTS)
            for j, (t, d) in enumerate(draws[:oo.N_DRAW_SLOTS]):
                if not valid[j]:
                    n_bad += 1
                    continue
                if t == tile[j] and (d - c) % 4 == drel[j]:
                    n_ok += 1
                else:
                    n_bad += 1
                    print(f'  MISMATCH state {idx} ({kind}) slot {j}: env ({t}, rel {(d - c) % 4}) '
                          f'pred ({tile[j]}, {drel[j]})', flush=True)
            n_valid = int(valid.sum())
            tfo, gfo = (np.asarray(x) for x in J['orc'](st, sc))
            if len(draws) >= n_valid:  # every valid slot observed -> channels must equal the rebuilt ones exactly
                nd = np.zeros((4, 34), np.float32)
                ld = np.zeros((4, 34), np.float32)
                for j, (t, d) in enumerate(draws[:n_valid]):
                    r, cy = (d - c) % 4, j // 4
                    if cy == 0:
                        nd[r, t] += 1.0
                    else:
                        ld[r, t] += oo.LATER_DRAW_WEIGHTS[cy - 1]
                self.assertTrue(np.array_equal(tfo[:, oo.TC_ORC_NEXT_DRAW:oo.TC_ORC_NEXT_DRAW + 4], nd.T), idx)
                self.assertTrue(np.allclose(tfo[:, oo.TC_ORC_LATER_DRAW:oo.TC_ORC_LATER_DRAW + 4], ld.T, atol=0), idx)
                n_chan += 1
            if full and exhausted:  # whole live wall drawn without calls -> per-seat remaining draws are exact
                cnt = np.zeros(4)
                for _, d in draws:
                    cnt[(d - c) % 4] += 1
                got = gfo[oo.GC_ORC_DRAWS_LEFT:oo.GC_ORC_DRAWS_LEFT + 4] * oo.DRAWS_LEFT_NORM
                self.assertTrue(np.allclose(got, cnt, atol=1e-5), (idx, got, cnt))
                live = tfo[:, oo.TC_ORC_LIVE_WALL] * 4.0
                drawn = np.bincount([t for t, _ in draws], minlength=34)
                self.assertTrue(np.allclose(live, drawn, atol=1e-5), idx)  # live-wall counts == tiles still drawable
                n_left += 1
            if len(draws) > 0:
                d0 = (draws[0][1] - c) % 4
                self.assertEqual(int(np.argmax(gfo[oo.GC_ORC_NEXT_DRAWER:oo.GC_ORC_NEXT_DRAWER + 4])), d0)
        print(f'\n  draws: ok={n_ok} bad={n_bad} | nodes {kinds} | exact channel rebuilds {n_chan} | '
              f'full-wall per-seat checks {n_left}', flush=True)
        self.assertEqual(n_bad, 0)
        self.assertGreater(n_ok, 2000)
        self.assertGreater(kinds['call'], 10)
        self.assertGreater(kinds['discard'], 100)
        self.assertGreater(n_left, 3)

    def test_3_dora_ura_rinshan_predictions(self):
        J, sc = _jit(), _sc()
        n_kan_rev = n_rin = n_ura = 0
        for seq in _games():
            for s, s2 in zip(seq[:-1], seq[1:]):
                tfo, _ = (np.asarray(x) for x in J['orc'](s, sc))
                rs, rs2 = s.round_state, s2.round_state
                n, n2 = int(rs.n_kan_doras), int(rs2.n_kan_doras)
                # active ura == dora of revealed ura indicators, each the tile under its dora indicator in the deck
                ura = np.asarray(rs.ura_dora_indicators)
                for k in range(n + 1):
                    self.assertEqual(int(fm._fold_red(ura[k])), int(fm._fold_red(rs.deck[8 - 2 * k])))
                exp_ura = np.zeros(34)
                for k in range(n + 1):
                    exp_ura[int(fm.dora_indicator_to_dora(jnp.int32(ura[k])))] += 1
                self.assertTrue(np.array_equal(tfo[:, oo.TC_ORC_URA_ACTIVE], exp_ura))
                n_ura += 1
                if n2 == n + 1:  # a kan-dora was just revealed: it was announced by the future channels at s
                    ind = int(np.asarray(rs2.dora_indicators)[n2])
                    dora = int(fm.dora_indicator_to_dora(jnp.int32(ind)))
                    self.assertGreaterEqual(tfo[dora, oo.TC_ORC_KAN_DORA_FUTURE], 1.0)
                    uind = int(np.asarray(rs2.ura_dora_indicators)[n2])
                    self.assertGreaterEqual(tfo[int(fm.dora_indicator_to_dora(jnp.int32(uind))),
                                                oo.TC_ORC_KAN_URA_FUTURE], 1.0)
                    n_kan_rev += 1
                nk, nk2 = int(np.asarray(s.players.n_kan).sum()), int(np.asarray(s2.players.n_kan).sum())
                if nk < 4:
                    self.assertEqual(float(tfo[:, oo.TC_ORC_NEXT_RINSHAN].sum()), 1.0)
                else:
                    self.assertEqual(float(tfo[:, oo.TC_ORC_NEXT_RINSHAN].sum()), 0.0)
                kanner = int(s.current_player)
                if (nk2 == nk + 1 and nk < 4 and _is_discard_node(s2) and int(s2.current_player) == kanner
                        and int(rs2.last_draw) >= 0):  # kan settled, kanner holds the rinshan tile it just drew
                    self.assertEqual(int(rs2.last_draw), int(rs.deck[oo.RINSHAN_IX + nk]))
                    self.assertEqual(tfo[int(fm._fold_red(rs2.last_draw)), oo.TC_ORC_NEXT_RINSHAN], 1.0)
                    n_rin += 1
        print(f'\n  ura checks {n_ura}, kan-dora reveals predicted {n_kan_rev}, rinshan draws predicted {n_rin}',
              flush=True)
        self.assertGreater(n_kan_rev, 0)
        self.assertGreater(n_rin, 0)

    def test_4_exact_18x_equivariance_features(self):
        J, sc = _jit(), _sc()
        sym = jax.jit(fm.apply_sym18)
        states = _all_states()[::6][:45]
        wt = wg = 0.0
        for st in states:
            tfo, gfo = (np.asarray(x) for x in J['orc'](st, sc))
            for s in range(fm.NUM_SYM18):
                tg, gg = (np.asarray(x) for x in J['orc'](relabel_state(st, i=s), sc))
                ts, _, _ = sym(jnp.asarray(tfo), jnp.int32(0), st.legal_action_mask, s)
                wt = max(wt, float(np.abs(tg - np.asarray(ts)).max()))
                wg = max(wg, float(np.abs(gg - gfo).max()))
        print(f'\n  18x over {len(states)} states x 18: tile max|diff|={wt} glob max|diff|={wg}', flush=True)
        self.assertEqual(wt, 0.0)
        self.assertEqual(wg, 0.0)

    def test_5_exact_18x_equivariance_actor_fp32(self):
        from phase4_v7_modules import actor_trunk_v7, infer_arch_v7
        J, sc = _jit(), _sc()
        p = _tiny_v7_params(NT, NG)
        self.assertEqual(infer_arch_v7(p)['obs_version'], 'v7_oracle')
        leaves, tdef = jax.tree_util.tree_flatten(p)
        ks = jax.random.split(jax.random.PRNGKey(SEED0 + 7), len(leaves))
        p = jax.tree_util.tree_unflatten(tdef, [x + 0.1 * jax.random.normal(k, x.shape) for x, k in zip(leaves, ks)])
        states = _all_states()[::25][:8]
        obs = [J['orc'](st, sc) for st in states]
        toks = [fm.fast_observe_river_tokens(st) for st in states]
        tf = jnp.stack([o[0] for o in obs])
        gf = jnp.stack([o[1] for o in obs])
        tok, tid, tv = (jnp.stack([t[i] for t in toks]) for i in range(3))
        fn = jax.jit(lambda t, g, a, b, c: actor_trunk_v7(p, t, g, a, b, c, compute_dtype=jnp.float32))
        lg, vp, h, _, _, _, ao = fn(tf, gf, tok, tid, tv)
        worst = 0.0
        for s in range(fm.NUM_SYM18):
            obs_s = [J['orc'](relabel_state(st, i=s), sc) for st in states]
            tf_s = jnp.stack([o[0] for o in obs_s])
            lg_s, vp_s, h_s, _, _, _, ao_s = fn(tf_s, gf, tok, fm.sym18_tok_tile_id(tid, s), tv)
            want = jnp.take(lg, jnp.asarray(fm.SYM18_ACTION_INV[s]), axis=1)
            worst = max(worst, float(jnp.abs(lg_s - want).max()), float(jnp.abs(vp_s - vp).max()),
                        float(jnp.abs(h_s - h).max()), float(jnp.abs(ao_s - ao).max()))
        print(f'\n  FP32 v7_oracle actor 18x max|diff|={worst:.3e}', flush=True)
        self.assertLess(worst, 1e-4)

    def test_6_fair_obs_has_zero_hidden_leak_and_oracle_reads_hidden(self):
        J, sc = _jit(), _sc()
        from phase2d_arm_bplusplus_v2 import (FAST_GLOB_DIM_V5, FAST_GLOB_DIM_V6, FAST_GLOB_DIM_V7, bundle_glob_dim,
                                              obs_bundle)
        states = _all_states()[::5][:60]
        n_leak = n_orc_changed = 0
        for j, st in enumerate(states):
            scr = scramble_hidden(st, jax.random.PRNGKey(SEED0 + 900 + j))
            a7, b7 = (np.asarray(x) for x in J['obs7'](st, sc))
            a7s, b7s = (np.asarray(x) for x in J['obs7'](scr, sc))
            n_leak += int(not (np.array_equal(a7, a7s) and np.array_equal(b7, b7s)))
            ob = obs_bundle(st, sc, FAST_GLOB_DIM_V7)
            obs_ = obs_bundle(scr, sc, FAST_GLOB_DIM_V7)
            n_leak += int(not all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(ob, obs_)))
            ao, bo = (np.asarray(x) for x in J['orc'](st, sc))
            aos, bos = (np.asarray(x) for x in J['orc'](scr, sc))
            n_orc_changed += int(not (np.array_equal(ao, aos) and np.array_equal(bo, bos)))
        print(f'\n  fair v7 leaks {n_leak}/{2 * len(states)}; oracle reacted to hidden scramble in '
              f'{n_orc_changed}/{len(states)}', flush=True)
        self.assertEqual(n_leak, 0)
        self.assertGreater(n_orc_changed, len(states) // 2)
        # fair bundle widths never resolve to the oracle width
        for dims in ((), (44,), (60,), (68,), (76,), (52, 68, 76)):
            self.assertIn(bundle_glob_dim(*dims), (FAST_GLOB_DIM_V5, FAST_GLOB_DIM_V6, FAST_GLOB_DIM_V7))
        self.assertEqual(bundle_glob_dim(76, NG), NG)


# ======================================================================================================
class TestOracleIsolation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        d = Path(cls.td.name)
        orc = _tiny_v7_params(NT, NG)
        orc[oo.ORACLE_MARKER_KEY] = jnp.zeros((0,), jnp.float32)
        cls.orc_np = jax.tree_util.tree_map(np.asarray, orc)
        cls.orc_path = d / 'oracle_actor.pkl'
        with open(cls.orc_path, 'wb') as f:
            pickle.dump(cls.orc_np, f)
        stripped = {k: v for k, v in cls.orc_np.items() if k != oo.ORACLE_MARKER_KEY}
        cls.stripped_path = d / 'oracle_actor_stripped.pkl'
        with open(cls.stripped_path, 'wb') as f:
            pickle.dump(stripped, f)
        cls.fair_np = jax.tree_util.tree_map(np.asarray, _tiny_v7_params(63, 76))

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def test_1_detection(self):
        self.assertTrue(oo.is_oracle_actor_params(self.orc_np))
        stripped = {k: v for k, v in self.orc_np.items() if k != oo.ORACLE_MARKER_KEY}
        self.assertTrue(oo.is_oracle_actor_params(stripped))  # dims alone identify a marker-stripped checkpoint
        self.assertFalse(oo.is_oracle_actor_params(self.fair_np))
        self.assertFalse(oo.is_oracle_actor_params(None))
        with self.assertRaises(ValueError):
            oo.assert_not_oracle_params(self.orc_np, 'test')

    def test_2_policy_fn_for_and_loader(self):
        from phase2d_arm_bplusplus_v2 import load_actor_checkpoint, policy_fn_for
        with self.assertRaises(ValueError):
            policy_fn_for(self.orc_np)
        with self.assertRaises(ValueError):
            load_actor_checkpoint(str(self.orc_path), 'champion')
        with self.assertRaises(ValueError):
            load_actor_checkpoint(str(self.stripped_path), 'anchor')
        _, desc = policy_fn_for(self.orc_np, allow_oracle=True)
        self.assertIn('v7_oracle', desc)
        self.assertIn('ORACLE', desc)
        _, desc_f = policy_fn_for(self.fair_np)
        self.assertNotIn('ORACLE', desc_f)

    def test_3_eval_vs_mortal_refuses(self):
        from eval_vs_mortal_libriichi import MahjaxPolicy
        for path in (self.orc_path, self.stripped_path):
            with self.assertRaises(ValueError) as cm:
                MahjaxPolicy(str(path))
            self.assertIn('OMNISCIENT', str(cm.exception))
            with self.assertRaises(ValueError) as cm2:
                MahjaxPolicy(str(path), allow_oracle_eval=True)
            self.assertIn('internal Mahjax arena', str(cm2.exception))
        out_json = Path(self.td.name) / 'refused.json'
        r = subprocess.run([sys.executable, str(_HERE / 'eval_vs_mortal_libriichi.py'), '--actor-params',
                            str(self.orc_path), '--out-json', str(out_json), '--self-test', '--skip-arena',
                            '--allow-oracle-eval'], env=ENV_CPU, capture_output=True, text=True, timeout=300)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('REFUSED', r.stdout)
        rep = json.loads(out_json.read_text())
        self.assertIs(rep['IS_ORACLE_CHEAT_MODEL'], True)
        self.assertIs(rep['refused'], True)

    def test_4_riichilab_refuses_unconditionally(self):
        snippet = (
            'import sys, pickle; sys.path.insert(0, sys.argv[1]); import riichilab_bot as rb\n'
            'n = 0\n'
            'for path in sys.argv[2:]:\n'
            '    try:\n'
            '        rb.MahjaxRiichiEnvAgent(path, warmup=False)\n'
            '    except ValueError as e:\n'
            '        n += 1; assert "OMNISCIENT" in str(e), e\n'
            'class P:\n'
            '    params = pickle.load(open(sys.argv[2], "rb"))\n'
            'try:\n'
            '    rb.MahjaxRiichiEnvAgent(policy=P(), warmup=False)\n'
            'except ValueError:\n'
            '    n += 1\n'
            'print("REFUSED", n)\n'
        )
        try:
            import riichienv  # noqa: F401
            py = sys.executable
        except ImportError:  # riichienv lives in a dedicated venv (test_riichilab_bot.py runs there)
            py = next((c for c in ('/tmp/mjriichilab-venv/bin/python', '/tmp/mjeval-venv/bin/python')
                       if Path(c).exists() and subprocess.run([c, '-c', 'import riichienv'],
                                                              capture_output=True).returncode == 0), None)
            if py is None:
                self.skipTest('riichienv not installed in any known venv')
        r = subprocess.run([py, '-c', snippet, str(_HERE), str(self.orc_path), str(self.stripped_path)],
                           env=ENV_CPU, capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])
        self.assertIn('REFUSED 3', r.stdout)

    def test_5_trainer_flag_validation(self):
        from phase2d_arm_bplusplus_v2 import OBS_BY_DIMS, OBS_DIMS, parse_args
        self.assertEqual(OBS_DIMS['v7_oracle'], (NT, NG))
        self.assertEqual(OBS_BY_DIMS[(NT, NG)], 'v7_oracle')
        self.assertEqual(OBS_BY_DIMS[(63, 76)], 'v7')
        with self.assertRaises(ValueError):
            parse_args(['--obs-version', 'v7_oracle'])  # actor v2 not allowed
        with self.assertRaises(ValueError):
            parse_args(['--obs-version', 'v7_oracle', '--use-v4-actor', '--crn-every', '4'])
        parse_args(['--obs-version', 'v7_oracle', '--use-v4-actor'])
        parse_args(['--obs-version', 'v7_oracle', '--use-v7-actor', '--d-model', '192', '--attn-heads', '6',
                    '--attn-dk', '32'])

    def test_6_launcher(self):
        import launch_phase2d_bplusplus_v2 as L
        self.assertEqual(L.cache_tag_for('auto', []), 'v4_d128x6_h256_a4x16')
        self.assertEqual(L.cache_tag_for('auto', ['--obs-version', 'v3']), '')
        v7 = ['--obs-version', 'v7', '--use-v7-actor', '--d-model', '192', '--attn-heads', '6', '--attn-dk', '32',
              '--hidden', '384']
        self.assertEqual(L.cache_tag_for('auto', v7), 'v7_d192x6_h384_a6x32_v7tx5f288')
        o7 = ['--obs-version', 'v7_oracle'] + v7[2:]
        self.assertEqual(L.cache_tag_for('auto', o7), 'v7_oracle_d192x6_h384_a6x32_v7tx5f288')
        self.assertTrue(L.is_oracle_extra_args(o7))
        self.assertFalse(L.is_oracle_extra_args(v7))
        src = (_HERE / 'launch_phase2d_bplusplus_v2.py').read_text()
        self.assertIn('"phase4_v7_modules.py"', src)
        self.assertIn('"oracle_omniscient.py"', src)
        from provenance_meta import CORE_MODULES
        self.assertIn('oracle_omniscient.py', CORE_MODULES)


# ======================================================================================================
class TestOracleEndToEnd(unittest.TestCase):
    TINY = ['--num-envs', '8', '--rollout-len', '8', '--minibatch-size', '32', '--side-envs', '8', '--side-steps', '4',
            '--d-model', '32', '--v7-n-blocks', '2', '--v7-ffn-dim', '48', '--hidden', '64', '--attn-heads', '2',
            '--attn-dk', '16', '--use-v7-actor', '--use-tile-critic', '--ppo-epochs', '1', '--disable-pfsp',
            '--seed', '31415']
    CLI_TAIL = ['--train-seconds', '0', '--save-every-sec', '0', '--grp-warmup-games', '0', '--eval-seeds', '2',
                '--eval-max-steps', '24', '--eval-seed-base', str(SEED0 + 990), '--v2-params', '/nonexistent',
                '--arm-b-params', '/nonexistent', '--anchor-params', '/nonexistent']
    NO_CHAMP = ['--arm-bplus-params', '/nonexistent']

    def test_collect_update_save_resume_internal_eval(self):
        from phase2_ab_trainer import init_grp
        from phase2d_arm_bplusplus_v2 import (OBS_DIMS, build, init_aux_hand_v2, load_actor_checkpoint, parse_args,
                                              save_checkpoint)
        from phase3_v4_modules import init_tile_critic
        args = parse_args(self.TINY + ['--obs-version', 'v7_oracle', '--v7-compute-dtype', 'f32',
                                       '--aux-outcome-coef', '0.05'])
        self.assertEqual(OBS_DIMS[args.obs_version], (NT, NG))
        fns = build(args)
        sc = _sc()
        ap = _tiny_v7_params(NT, NG)
        ap[oo.ORACLE_MARKER_KEY] = jnp.zeros((0,), jnp.float32)
        cp = init_tile_critic(jax.random.PRNGKey(1), 64, 32)
        cp['aux_hand'] = init_aux_hand_v2(jax.random.PRNGKey(8), 32)
        gp = init_grp(jax.random.PRNGKey(2))
        aos, cos = fns['opt_a'].init(ap), fns['opt_c'].init(cp)
        ls = {'scale': jnp.asarray(args.loss_scale_init, jnp.float32), 'good': jnp.zeros((), jnp.int32)}
        side = fns['init_side'](jax.random.PRNGKey(3))
        carry = (*fns['init_carry'](jax.random.PRNGKey(4)), jax.random.PRNGKey(5), jax.random.PRNGKey(6))
        carry, traj, v4_last, _ = fns['collect'](
            ap, cp, gp, side, jnp.zeros((), jnp.float32), jnp.asarray(False), jnp.zeros((), jnp.float32), sc, carry)
        self.assertEqual(traj['tf'].shape[-2:], (34, NT))
        self.assertEqual(traj['gf'].shape[-1], NG)
        ap_before = jax.tree_util.tree_map(np.asarray, ap)  # update() donates its input buffers
        ap2, cp, aos, cos, ls, ustats = fns['update'](
            ap, cp, aos, cos, ls, traj, v4_last, jax.random.PRNGKey(7),
            jnp.float32(args.ent_coef), jnp.float32(args.call_ent_coef), jnp.float32(1.0))
        self.assertEqual(float(ustats['finite']), 1.0)
        self.assertIn(oo.ORACLE_MARKER_KEY, ap2)
        moved = max(float(np.abs(np.asarray(a) - b).max()) for a, b in zip(jax.tree_util.tree_leaves(ap2),
                                                                            jax.tree_util.tree_leaves(ap_before))
                    if b.size)
        self.assertGreater(moved, 0.0)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            orc_dir = td_p / 'oracle_parent'
            orc_dir.mkdir()
            save_checkpoint(orc_dir, ap2, cp, gp, gp)
            p_l, _, desc = load_actor_checkpoint(str(orc_dir / 'actor_params_Bplusplus_v2.pkl'), 'oracle', True)
            self.assertIn('ORACLE', desc)

            cli = [sys.executable, str(_HERE / 'phase2d_arm_bplusplus_v2.py')] + self.TINY + self.CLI_TAIL
            base = cli + self.NO_CHAMP
            # (a) oracle resume -> JIT warm-up collect/update, final save, final internal Mahjax duplicate eval
            out_ok = td_p / 'oracle_resumed'
            r = subprocess.run(base + ['--obs-version', 'v7_oracle', '--v7-compute-dtype', 'f32', '--resume-dir',
                                       str(orc_dir), '--out-dir', str(out_ok)],
                               env=ENV_CPU, capture_output=True, text=True, timeout=900)
            self.assertEqual(r.returncode, 0, f'oracle resume failed:\n{r.stdout[-4000:]}\n{r.stderr[-4000:]}')
            self.assertIn('OMNISCIENT ORACLE CHEAT RUN', r.stdout)
            self.assertIn('EVAL[final]', r.stdout)
            rep = json.loads((out_ok / 'phase2d_arm_bplusplus_v2_report.json').read_text())
            self.assertIs(rep['IS_ORACLE_CHEAT_MODEL'], True)
            self.assertEqual(rep['arm'], 'B++v7-ORACLE')
            self.assertEqual(rep['features']['obs_version'], 'v7_oracle')
            self.assertEqual(rep['features']['actor_arch']['obs_version'], 'v7_oracle')
            self.assertIn('vs_shanten', rep['final'])
            self.assertIn('oracle_omniscient.py', rep['provenance']['module_sha256s'])
            with open(out_ok / 'actor_params_Bplusplus_v2.pkl', 'rb') as f:
                resumed = pickle.load(f)
            self.assertIn(oo.ORACLE_MARKER_KEY, resumed)

            # (b) fair run resuming the oracle checkpoint -> ValueError
            r2 = subprocess.run(base + ['--obs-version', 'v7', '--resume-dir', str(orc_dir), '--out-dir',
                                        str(td_p / 'bad1')], env=ENV_CPU, capture_output=True, text=True, timeout=600)
            self.assertNotEqual(r2.returncode, 0)
            self.assertIn('ValueError', r2.stderr)
            self.assertIn('OMNISCIENT', r2.stderr)

            # (c) oracle run resuming a fair checkpoint -> ValueError
            fair_dir = td_p / 'fair_parent'
            fair_dir.mkdir()
            fair_ap = _tiny_v7_params(63, 76)
            save_checkpoint(fair_dir, fair_ap, cp, gp, gp)
            r3 = subprocess.run(base + ['--obs-version', 'v7_oracle', '--resume-dir', str(fair_dir), '--out-dir',
                                        str(td_p / 'bad2')], env=ENV_CPU, capture_output=True, text=True, timeout=600)
            self.assertNotEqual(r3.returncode, 0)
            self.assertIn('ValueError', r3.stderr)
            self.assertIn('fair (non-oracle)', r3.stderr)

            # (d) fair run with an oracle checkpoint as previous champion -> refused at load
            r4 = subprocess.run(cli + ['--obs-version', 'v7', '--arm-bplus-params',
                                       str(orc_dir / 'actor_params_Bplusplus_v2.pkl'), '--out-dir', str(td_p / 'bad3')],
                                env=ENV_CPU, capture_output=True, text=True, timeout=600)
            self.assertNotEqual(r4.returncode, 0)
            self.assertIn('OMNISCIENT', r4.stderr)


if __name__ == '__main__':
    unittest.main(verbosity=2)
