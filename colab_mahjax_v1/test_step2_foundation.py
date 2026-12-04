"""Unit tests for Phase 3 v5.1 foundation fixes (Step 2):
  1. Legacy bitwise equivalence when --fix-boundary-ood and --force-yaku-call-frac are off.
  2. Window-boundary OOD Critic bootstrap elimination (--fix-boundary-ood).
  3. Forced-intervention GAE cut (--force-yaku-call-frac): pre-t0 invariance to post-t0 off-policy returns + strict call legality.
  4. Periodic named checkpoint saving (save_checkpoint with subdir).
  5. provenance_meta: SHA-256, Git / non-Git directories, Mahjax versions, multi-level resume lineage, core-module hashes.
  6. --train-call-shanten-guard: advance_or_tenpai -> learner AND anc-5 non-advancing call rate exactly 0.0, PASS
     never removed, stored traj mask = guarded mask; 'off' stores the raw mask and still records the telemetry;
     anc-5 boost mask = PON / CHI only (no OPEN_KAN); guarded side_run / periodic eval run.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import jax
import jax.numpy as jnp
import numpy as np
from mahjax.common.action import Action

from phase2d_arm_bplusplus_v2 import CKPT_FILES, build, build_eval, parse_args, save_checkpoint
from provenance_meta import (ACTOR_CKPT, CORE_MODULES, CRITIC_CKPT, TRAIN_REPORT, git_provenance, lineage_provenance,
                             mahjax_provenance, module_sha256s, sha256_file)


def _legacy_per_player_gae(traj, v4_last, gamma=1.0, lam=0.95):
    B = traj['r4'].shape[1]
    NP = 4

    def body(c, inp):
        nv4, ar4, g4 = c
        r4, v, d, p = inp
        nt = (1.0 - d.astype(jnp.float32))[:, None]
        nv4, g4 = nv4 * nt, g4 * nt
        ar4 = ar4 * nt + r4
        oh = jax.nn.one_hot(p, NP, dtype=jnp.float32)
        delta = (ar4 * oh).sum(-1) + gamma * (nv4 * oh).sum(-1) - v
        ng = delta + gamma * lam * (g4 * oh).sum(-1)
        sel = oh > 0.5
        return (jnp.where(sel, v[:, None], nv4), jnp.where(sel, 0.0, ar4),
                jnp.where(sel, ng[:, None], g4)), ng

    init = (v4_last.astype(jnp.float32), jnp.zeros((B, NP), jnp.float32), jnp.zeros((B, NP), jnp.float32))
    _, adv = jax.lax.scan(
        body, init, (traj['r4'], traj['val'].astype(jnp.float32), traj['done'], traj['cp']), reverse=True)
    return adv, adv + traj['val'].astype(jnp.float32)


class TestStep2Foundation(unittest.TestCase):
    def _make_args(self, extra=()):
        base = [
            '--num-envs', '8', '--rollout-len', '16', '--minibatch-size', '32',
            '--side-envs', '8', '--side-steps', '8', '--obs-version', 'v5',
            '--d-model', '32', '--n-blocks', '2', '--hidden', '64',
            '--attn-heads', '2', '--attn-dk', '8', '--use-v4-actor', '--use-tile-critic',
        ]
        return parse_args(base + list(extra))

    def test_1_legacy_bitwise_equivalence(self):
        args = self._make_args()
        fns = build(args)
        T, B = args.rollout_len, args.num_envs
        rng = np.random.default_rng(42)
        traj = {
            'r4': jnp.asarray(rng.normal(0, 0.2, (T, B, 4)), jnp.float32),
            'val': jnp.asarray(rng.normal(0, 0.1, (T, B)), jnp.float32),
            'done': jnp.asarray(rng.random((T, B)) < 0.15),
            'cp': jnp.asarray(rng.integers(0, 4, (T, B)), jnp.int32),
            'forced': jnp.zeros((T, B), dtype=jnp.bool_),
            'end_cp': jnp.asarray(rng.integers(0, 4, (B,)), jnp.int32),
        }
        v4_last = jnp.asarray(rng.normal(0, 0.1, (B, 4)), jnp.float32)
        adv_new, ret_new, keep = fns['per_player_gae'](traj, v4_last)
        adv_old, ret_old = _legacy_per_player_gae(traj, v4_last, args.gamma_single, args.gae_lambda)
        self.assertTrue(bool(jnp.all(keep)))
        np.testing.assert_allclose(np.asarray(adv_new), np.asarray(adv_old), rtol=0.0, atol=0.0)
        np.testing.assert_allclose(np.asarray(ret_new), np.asarray(ret_old), rtol=0.0, atol=0.0)

    def test_2_boundary_ood_cut_exact_td(self):
        args = self._make_args(['--fix-boundary-ood'])
        fns = build(args)
        # Construct deterministic 1-env (replicated across B=8) unfinished window:
        # Seats act in sequence: t=0: p=1, t=1: p=2, t=2: p=1, t=3: p=0; end_cp = 0; done = False everywhere.
        T, B = 4, 8
        cp_col = np.array([1, 2, 1, 0], dtype=np.int32)[:, None] * np.ones((1, B), dtype=np.int32)
        val_col = np.array([0.11, -0.22, 0.33, 0.44], dtype=np.float32)[:, None] * np.ones((1, B), dtype=np.float32)
        r4 = np.zeros((T, B, 4), dtype=np.float32)
        r4[1, :, 1] = 0.05  # intermediate reward for seat 1 between t=0 and t=2
        traj = {
            'r4': jnp.asarray(r4),
            'val': jnp.asarray(val_col),
            'done': jnp.zeros((T, B), dtype=jnp.bool_),
            'cp': jnp.asarray(cp_col),
            'forced': jnp.zeros((T, B), dtype=jnp.bool_),
            'end_cp': jnp.zeros((B,), dtype=jnp.int32),  # seat 0 is on turn at window end
        }
        # Give OOD seats huge garbage values in v4_last (999.0) to prove they NEVER leak!
        v4_last = np.full((B, 4), 999.0, dtype=np.float32)
        v4_last[:, 0] = 0.55  # only seat 0 is on-turn
        adv, ret, keep = fns['per_player_gae'](traj, jnp.asarray(v4_last))
        adv_np, ret_np, keep_np = np.asarray(adv)[:, 0], np.asarray(ret)[:, 0], np.asarray(keep)[:, 0]

        # t=3 (p=0, matches end_cp=0): kept, delta = 0 + 1.0 * 0.55 - 0.44 = 0.11
        self.assertTrue(bool(keep_np[3]))
        self.assertAlmostEqual(float(adv_np[3]), 0.55 - 0.44, places=6)
        # t=2 (p=1, last decision of seat 1 before boundary, != end_cp): CUT!
        self.assertFalse(bool(keep_np[2]))
        self.assertEqual(float(adv_np[2]), 0.0)
        # t=1 (p=2, last decision of seat 2 before boundary, != end_cp): CUT!
        self.assertFalse(bool(keep_np[1]))
        self.assertEqual(float(adv_np[1]), 0.0)
        # t=0 (p=1, HAS subsequent on-turn step at t=2 with val=0.33 and r4[1,1]=0.05): KEPT & exact TD!
        self.assertTrue(bool(keep_np[0]))
        self.assertAlmostEqual(float(adv_np[0]), 0.05 + 0.33 - 0.11, places=6)
        self.assertAlmostEqual(float(ret_np[0]), 0.05 + 0.33, places=6)

    def test_3_forced_step_gae_cut_invariance(self):
        args = self._make_args(['--fix-boundary-ood'])
        fns = build(args)
        # Seat 0 acts at t=0 (normal), t=1 (FORCED call), t=2 (post-call normal), t=3 (done=True, terminal reward R).
        # Verify adv[0] and ret[0] equal (val[1] - val[0]) and val[1] regardless of post-t1 terminal reward R!
        T, B = 4, 8
        cp = jnp.zeros((T, B), dtype=jnp.int32)
        val = jnp.asarray(np.array([0.10, 0.25, -0.05, -0.10], np.float32)[:, None] * np.ones((1, B), np.float32))
        forced = jnp.asarray(np.array([False, True, False, False])[:, None] * np.ones((1, B), bool))
        done = jnp.asarray(np.array([False, False, False, True])[:, None] * np.ones((1, B), bool))

        outs = []
        for term_reward in (-0.95, +0.95):
            r4 = np.zeros((T, B, 4), dtype=np.float32)
            r4[3, :, 0] = term_reward
            traj = {'r4': jnp.asarray(r4), 'val': val, 'done': done, 'cp': cp,
                    'forced': forced, 'end_cp': jnp.zeros((B,), dtype=jnp.int32)}
            adv, ret, keep = fns['per_player_gae'](traj, jnp.zeros((B, 4), jnp.float32))
            outs.append((np.asarray(adv)[:, 0], np.asarray(ret)[:, 0], np.asarray(keep)[:, 0]))

        (adv_a, ret_a, keep_a), (adv_b, ret_b, _) = outs
        # Forced step t=1 is excluded (keep=False, adv=0)
        self.assertEqual(list(keep_a), [True, False, True, True])
        self.assertEqual(float(adv_a[1]), 0.0)
        # Pre-forced step t=0 is 100% invariant to post-forced return (-0.95 vs +0.95) and equals exact TD to val[1]!
        self.assertAlmostEqual(float(adv_a[0]), float(adv_b[0]), places=7)
        self.assertAlmostEqual(float(ret_a[0]), float(ret_b[0]), places=7)
        self.assertAlmostEqual(float(adv_a[0]), 0.25 - 0.10, places=6)
        self.assertAlmostEqual(float(ret_a[0]), 0.25, places=6)
        # Post-forced steps t=2, t=3 DO reflect the real post-call return on-policy!
        self.assertNotAlmostEqual(float(adv_a[2]), float(adv_b[2]), places=2)

    def test_4_forced_yaku_call_collect_legality(self):
        from fast_mahjax import load_shanten_cache_flat
        from phase2_ab_trainer import init_grp
        from phase3_v4_modules import init_actor_v4, init_tile_critic

        args = self._make_args(['--fix-boundary-ood', '--force-yaku-call-frac', '1.0', '--rollout-len', '64'])
        fns = build(args)
        sc = load_shanten_cache_flat()
        k = jax.random.PRNGKey(123)
        ap = init_actor_v4(k, 42, 60, 32, 2, 64, 2, 8)
        cp = init_tile_critic(jax.random.fold_in(k, 1), 64, 32)
        gp = init_grp(jax.random.fold_in(k, 2))
        side = fns['init_side'](jax.random.fold_in(k, 3))
        carry = (*fns['init_carry'](jax.random.fold_in(k, 4)), jax.random.PRNGKey(5), jax.random.key(6, impl='rbg'))
        _, traj, _, stats = fns['collect'](ap, cp, gp, side, ap, jnp.asarray(False), jnp.zeros((), jnp.float32), sc, carry)

        forced_np = np.asarray(traj['forced'])
        a_np = np.asarray(traj['a'])
        mask_np = np.asarray(traj['mask'])
        # B_opp is indices 4..7: must NEVER have forced == True
        self.assertEqual(int(forced_np[:, 4:].sum()), 0)
        # Every forced action in B_self must be a legal call in [Action.PON .. Action.CHI_R_RED], never PASS!
        if int(forced_np.sum()) > 0:
            fa = a_np[forced_np]
            fm = mask_np[forced_np]
            self.assertTrue(np.all((fa >= int(Action.PON)) & (fa <= int(Action.CHI_R_RED))))
            self.assertTrue(np.all(fm[np.arange(len(fa)), fa]))

    def _collect_once(self, extra, seed=123):
        from fast_mahjax import load_shanten_cache_flat
        from phase2_ab_trainer import init_grp
        from phase3_v4_modules import init_actor_v4, init_tile_critic

        args = self._make_args(['--rollout-len', '96', '--anchor-frac', '0', '--self-yaku-call-frac', '1.0', *extra])
        fns = build(args)
        sc = load_shanten_cache_flat()
        k = jax.random.PRNGKey(seed)
        ap = init_actor_v4(k, 42, 60, 32, 2, 64, 2, 8)
        cp = init_tile_critic(jax.random.fold_in(k, 1), 64, 32)
        gp = init_grp(jax.random.fold_in(k, 2))
        side = fns['init_side'](jax.random.fold_in(k, 3))
        carry = (*fns['init_carry'](jax.random.fold_in(k, 4)), jax.random.PRNGKey(5), jax.random.key(6, impl='rbg'))
        _, traj, _, stats = fns['collect'](ap, cp, gp, side, ap, jnp.asarray(False), jnp.zeros((), jnp.float32), sc, carry)
        return args, fns, sc, ap, side, traj, {k_: float(v) for k_, v in stats.items()}

    def test_6_train_call_shanten_guard(self):
        from mahjax.common.action import Action as A
        _, fns_off, _, _, _, traj_off, st_off = self._collect_once([])
        args, fns, sc, ap, side, traj, st = self._collect_once(['--train-call-shanten-guard', 'advance_or_tenpai'])
        self.assertEqual((fns_off['guard_mode'], fns['guard_mode']), ('off', 'advance_or_tenpai'))
        pm = np.asarray(fns['ponchi_mask'])
        self.assertEqual(set(np.flatnonzero(pm).tolist()),
                         {int(A.PON), int(A.PON_RED), int(A.CHI_L), int(A.CHI_L_RED), int(A.CHI_M), int(A.CHI_M_RED),
                          int(A.CHI_R), int(A.CHI_R_RED)})
        self.assertFalse(bool(pm[int(A.OPEN_KAN)]))
        # 'off': raw mask stored, guard never cuts, telemetry still measures the (random-init) policy's call quality
        self.assertEqual(st_off['guard_cut_nodes'], 0.0)
        self.assertGreater(st_off['lrn_calls'], 0.0)
        self.assertGreater(st_off['lrn_nonadv_calls'], 0.0)
        self.assertGreater(st_off['anc5_calls'], 0.0)
        self.assertAlmostEqual(st_off['lrn_nonadv_call_rate'], st_off['lrn_nonadv_calls'] / st_off['lrn_calls'], places=6)
        # 'advance_or_tenpai': no learner / anc-5 seat ever takes a non-advancing call
        self.assertGreater(st['guard_cut_nodes'], 0.0)
        self.assertEqual(st['lrn_nonadv_calls'], 0.0)
        self.assertEqual(st['lrn_nonadv_call_rate'], 0.0)
        self.assertEqual(st['anc5_nonadv_call_rate'], 0.0)
        self.assertEqual(st['guard_empty_rows'], 0.0)
        mask, a = np.asarray(traj['mask']), np.asarray(traj['a'])
        self.assertTrue(np.all(np.take_along_axis(mask, a[..., None], -1)[..., 0]))  # every action legal under eff mask
        call_rows = mask[..., int(A.PON):int(A.CHI_R_RED) + 1].any(-1)
        self.assertTrue(np.all(mask[call_rows][:, int(A.PASS)]))  # PASS survives wherever a call survives
        # the guarded mask on a fresh batch of real states: PASS kept, only call actions removed, rows never empty
        st_b = side['st']
        eff, nonadv = (np.asarray(x) for x in jax.jit(fns['call_guard_masks'])(st_b, sc))
        raw = np.asarray(st_b.legal_action_mask)
        self.assertTrue(np.all(eff <= raw))
        removed = raw & ~eff
        self.assertTrue(np.all(np.isin(np.flatnonzero(removed.any(0)), [75, 76, 77, 78, 79, 80, 81, 82, 83])))
        self.assertTrue(np.array_equal(eff[:, int(A.PASS)], raw[:, int(A.PASS)]))
        self.assertTrue(np.all(eff.any(-1) == raw.any(-1)))
        self.assertTrue(np.array_equal(removed, nonadv))  # advance_or_tenpai: removed set == telemetry set
        # guarded side_run and periodic eval compile and run
        side2, _, _ = fns['side_run'](ap, side, jax.random.PRNGKey(7), jax.random.key(8, impl='rbg'), sc)
        self.assertGreaterEqual(int(side2['count']), 0)
        ev_args = self._make_args(['--train-call-shanten-guard', 'advance_or_tenpai', '--eval-max-steps', '40'])
        scs, tm, seat, nst, kc, cnt = build_eval(ev_args)('shanten')(ap, {}, jax.random.split(jax.random.PRNGKey(9), 1), sc)
        self.assertEqual(np.asarray(scs).shape, (4, 4))
        self.assertLessEqual(int(nst), 40)

    def test_5_periodic_ckpt_subdir(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            dummy = {'w': jnp.ones((2, 2), jnp.float32)}
            save_checkpoint(out, dummy, dummy, dummy, dummy, subdir='ckpt_it10_30s')
            for nm in CKPT_FILES:
                self.assertTrue((out / nm).exists())
                self.assertTrue((out / 'ckpt_it10_30s' / nm).exists())


class TestProvenanceMeta(unittest.TestCase):
    @staticmethod
    def _run(root: Path, name: str, train_sec, resume='', ckpt=True, in_features=True):
        d = root / name
        d.mkdir()
        rep = {'args': {'resume_dir': '' if in_features else resume}, 'features': {'resume': None}}
        if in_features and resume:
            rep['features']['resume'] = {'dir': resume}
        if train_sec is not None:
            rep['train_sec_used'] = train_sec
        (d / TRAIN_REPORT).write_text(json.dumps(rep))
        if ckpt:
            (d / ACTOR_CKPT).write_bytes(b'actor-' + name.encode())
            (d / CRITIC_CKPT).write_bytes(b'critic-' + name.encode())
        return d

    def test_sha256_file(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / 'x.bin'
            f.write_bytes(b'mahjong' * 300000)
            self.assertEqual(sha256_file(f), hashlib.sha256(f.read_bytes()).hexdigest())
            self.assertEqual(sha256_file(str(f)), sha256_file(f))
            self.assertIsNone(sha256_file(Path(td) / 'missing.bin'))
            self.assertIsNone(sha256_file(''))
            self.assertIsNone(sha256_file(td))

    def test_git_provenance_non_git_dir(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(git_provenance(td), {'git_commit': None, 'git_dirty': None})
            self.assertEqual(git_provenance(Path(td) / 'does_not_exist'), {'git_commit': None, 'git_dirty': None})

    @unittest.skipUnless(shutil.which('git'), 'git not installed')
    def test_git_provenance_repo(self):
        with tempfile.TemporaryDirectory() as td:
            g = ['git', '-C', td, '-c', 'user.name=t', '-c', 'user.email=t@example.invalid']
            subprocess.run(['git', 'init', '-q', td], check=True)
            self.assertEqual(git_provenance(td), {'git_commit': None, 'git_dirty': None})  # no commit yet
            (Path(td) / 'a.txt').write_text('a')
            subprocess.run(g + ['add', 'a.txt'], check=True)
            subprocess.run(g + ['commit', '-q', '-m', 'init'], check=True)
            head = subprocess.run(['git', '-C', td, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
            self.assertEqual(git_provenance(td), {'git_commit': head, 'git_dirty': False})
            (Path(td) / 'a.txt').write_text('b')
            self.assertEqual(git_provenance(td), {'git_commit': head, 'git_dirty': True})

    def test_mahjax_provenance(self):
        import mahjax
        got = mahjax_provenance('red_4p', ('half', 'single'))
        self.assertEqual(got, {'mahjax_version': getattr(mahjax, '__version__', None), 'jax_version': jax.__version__,
                               'env_id': 'red_4p', 'round_modes': ['half', 'single']})
        self.assertIsNone(mahjax_provenance()['round_modes'])

    def test_module_sha256s(self):
        self.assertIn('call_shanten.py', CORE_MODULES)
        here = Path(__file__).resolve().parent
        got = module_sha256s(here)
        self.assertEqual(set(got), {n for n in CORE_MODULES if (here / n).is_file()})
        for n, h in got.items():
            self.assertEqual(h, hashlib.sha256((here / n).read_bytes()).hexdigest())
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / 'risk_decode.py').write_bytes(b'x')
            self.assertEqual(module_sha256s(td), {'risk_decode.py': hashlib.sha256(b'x').hexdigest()})

    def test_lineage_no_resume(self):
        self.assertEqual(lineage_provenance('', 123.456), {
            'parent_dir': None, 'parent_actor_sha256': None, 'parent_critic_sha256': None,
            'parent_cumulative_train_sec': 0.0, 'cumulative_lineage_train_sec': 123.5, 'lineage_chain_complete': True})

    def test_lineage_multi_level_chain(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            a = self._run(root, 'a', 100.0)
            b = self._run(root, 'b', 200.5, resume=str(a))
            c = self._run(root, 'c', 300.2, resume=str(b), in_features=False)  # older layout: args.resume_dir only
            got = lineage_provenance(str(c), 50.04)
            self.assertEqual(got['parent_dir'], str(c))
            self.assertEqual(got['parent_actor_sha256'], hashlib.sha256(b'actor-c').hexdigest())
            self.assertEqual(got['parent_critic_sha256'], hashlib.sha256(b'critic-c').hexdigest())
            self.assertAlmostEqual(got['parent_cumulative_train_sec'], 600.7, places=6)
            self.assertAlmostEqual(got['cumulative_lineage_train_sec'], 650.7, places=6)
            self.assertTrue(got['lineage_chain_complete'])
            self.assertAlmostEqual(lineage_provenance(a, 0.0)['parent_cumulative_train_sec'], 100.0, places=6)

    def test_lineage_broken_chain(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            b = self._run(root, 'b', 200.0, resume=str(root / 'gone'))  # ancestor report missing
            c = self._run(root, 'c', 300.0, resume=str(b))
            got = lineage_provenance(c, 10.0)
            self.assertFalse(got['lineage_chain_complete'])
            self.assertAlmostEqual(got['parent_cumulative_train_sec'], 500.0, places=6)
            self.assertAlmostEqual(got['cumulative_lineage_train_sec'], 510.0, places=6)
            d = self._run(root, 'd', None, ckpt=False)  # report without train_sec_used, no checkpoints
            got = lineage_provenance(d, 1.0)
            self.assertFalse(got['lineage_chain_complete'])
            self.assertEqual(got['parent_cumulative_train_sec'], 0.0)
            self.assertIsNone(got['parent_actor_sha256'])
            got = lineage_provenance(root / 'never_existed', 1.0)
            self.assertFalse(got['lineage_chain_complete'])
            self.assertEqual(got['cumulative_lineage_train_sec'], 1.0)

    def test_lineage_cycle_terminates(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            a = self._run(root, 'a', 10.0, resume=str(root / 'b'))
            self._run(root, 'b', 20.0, resume=str(a))
            got = lineage_provenance(a, 0.0)
            self.assertFalse(got['lineage_chain_complete'])
            self.assertAlmostEqual(got['parent_cumulative_train_sec'], 30.0, places=6)


if __name__ == '__main__':
    unittest.main()
