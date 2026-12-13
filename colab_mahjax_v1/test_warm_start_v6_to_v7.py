"""CPU tests for the exact v6 -> v7 zero-extension warm start (--warm-start-v6-to-v7).

Parent: HakuZero-v6 champion ``t2b_treat_v6_guardv2_crn_2h`` (v4 actor = v6net, obs v6: 42 tile ch / 68 glob dims).
Target: the same v4 actor under obs v7 (63 tile ch / 76 glob dims), ``phase3_v4_modules.upgrade_v4_actor_v6_to_v7``.

  1. Bit-exact parity on 32 real Mahjax states: (v6 params, obs v6) vs (upgraded params, obs v7) for all 6
     ``actor_trunk_v4`` outputs; zero rows sit inside each k=3 stem tap (a naive tail append is NOT exact);
     a v6 anchor sliced out of the v7 obs bundle equals the anchor on its own v6 obs.
  2. Exact 18x equivariance of the upgraded params (as loaded and with the new rows perturbed).
  3. Non-zero gradients reach the 21 new tile-channel rows (river_attn.q, each stem tap) and the 8 new glob rows
     (glob_in, glob_mlp): direct grad on the champion + one trainer PPO update (collect + update).
  4. Fail-fast without the flag (no silent padding) and rejection of invalid flag combinations / actors.
  5. End-to-end 2-iteration CPU CLI smoke resuming the champion with --warm-start-v6-to-v7 + v6 anchor, and
     ``eval_vs_mortal_libriichi.MahjaxPolicy`` loading the saved actor as obs v7.

Run (CPU only):
    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python -m unittest test_warm_start_v6_to_v7 -v
Seeds: state collection PRNGKey(99120100 + g), CLI smoke --seed 99120001 / --eval-seed-base 99120000 (outside every
SEED_LEDGER range; smoke / debug only).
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

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import fast_mahjax as fm  # noqa: E402
from phase2d_arm_bplusplus_v2 import (  # noqa: E402
    actor_glob_dim,
    bundle_glob_dim,
    match_resume_tree,
    obs_bundle,
    parse_args,
    policy_fn_for,
    prepare_resume_actor_obs,
)
from phase3_v4_modules import (  # noqa: E402
    V6_OBS_DIMS,
    V7_OBS_DIMS,
    actor_apply_v4,
    actor_trunk_v4,
    init_actor_v4,
    upgrade_v4_actor_v6_to_v7,
)

CHAMP_DIR = _HERE / 't2b_treat_v6_guardv2_crn_2h'
CHAMP_ACTOR = CHAMP_DIR / 'actor_params_Bplusplus_v2.pkl'
CHAMP_ARCH = dict(d_model=192, n_blocks=8, hidden=384, heads=6, d_k=16)
CHAMP_CLI_ARCH = ['--d-model', '192', '--n-blocks', '8', '--hidden', '384', '--attn-heads', '6', '--attn-dk', '16']
STATE_SEED = 99_120_100
N_STATES = 32
OUT_NAMES = ('logits', 'v_pub', 'h', 'x', 'z_ten', 'z_deal')
TC6, GD6 = V6_OBS_DIMS
TC7, GD7 = V7_OBS_DIMS
HD = CHAMP_ARCH['heads'] * CHAMP_ARCH['d_k']


def _load(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def _j(tree):
    return jax.tree_util.tree_map(jnp.asarray, tree)


def _init_v4(n_tc, n_gd, arch=CHAMP_ARCH, seed=0):
    return init_actor_v4(jax.random.PRNGKey(seed), n_tc, n_gd, arch['d_model'], arch['n_blocks'], arch['hidden'],
                         arch['heads'], arch['d_k'])


def _stem_new_rows(n_tc_old=TC6, n_tc_new=TC7, hd=HD):
    """Row indices of the zero-extended tile channels inside each of the 3 k=3 taps of the v7 stem.w."""
    c = n_tc_new + hd
    return [np.arange(t * c + n_tc_old, t * c + n_tc_new) for t in range(3)]


def _stem_old_rows(n_tc_old=TC6, n_tc_new=TC7, hd=HD):
    c = n_tc_new + hd
    return np.concatenate([np.r_[t * c:t * c + n_tc_old, t * c + n_tc_new:(t + 1) * c] for t in range(3)])


@unittest.skipUnless(CHAMP_ACTOR.exists(), f'{CHAMP_ACTOR} not found')
class TestWarmStartV6ToV7(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from check_fast_observe_v4 import collect_states
        cls.sc = fm.load_shanten_cache_flat()
        cls.p6 = _load(CHAMP_ACTOR)
        cls.ref7 = _init_v4(TC7, GD7)
        cls.p7 = upgrade_v4_actor_v6_to_v7(cls.p6, cls.ref7)
        states = collect_states(2, 300, STATE_SEED)
        assert len(states) >= N_STATES, len(states)
        cls.st = jax.tree_util.tree_map(lambda *x: jnp.stack(x), *states[:N_STATES])
        sc = cls.sc
        obs6 = jax.jit(jax.vmap(lambda s: (*fm.fast_observe_v6(s, sc), *fm.fast_observe_river_tokens(s))))
        obs7 = jax.jit(jax.vmap(lambda s: (*fm.fast_observe_v7(s, sc), *fm.fast_observe_river_tokens(s))))
        cls.b6, cls.b7 = obs6(cls.st), obs7(cls.st)
        cls.trunk = staticmethod(jax.jit(actor_trunk_v4))

    # ------------------------------------------------------------------------------------------------------------
    def test_1_bit_exact_parity_on_real_states(self):
        b6, b7 = self.b6, self.b7
        self.assertEqual(b6[0].shape, (N_STATES, 34, TC6))
        self.assertEqual(b7[0].shape, (N_STATES, 34, TC7))
        self.assertEqual(b7[1].shape, (N_STATES, GD7))
        # premise: obs v7 is a bit-identical prefix extension of obs v6 on these states
        self.assertTrue(np.array_equal(np.asarray(b7[0][..., :TC6]), np.asarray(b6[0])))
        self.assertTrue(np.array_equal(np.asarray(b7[1][..., :GD6]), np.asarray(b6[1])))
        self.assertGreater(float(jnp.abs(b7[0][..., TC6:]).sum()), 0.0, 'new v7 tile channels all zero on test states')
        self.assertGreater(float(jnp.abs(b7[1][..., GD6:]).sum()), 0.0, 'new v7 glob dims all zero on test states')

        # structure: only the 4 input projections changed; everything else bit-identical copies
        p6, p7 = self.p6, self.p7
        self.assertEqual(np.shape(p7['stem']['w']), (3 * (TC7 + HD), CHAMP_ARCH['d_model']))
        self.assertEqual(np.shape(p7['river_attn']['q']['w']), (TC7, HD))
        self.assertEqual(np.shape(p7['glob_in']['w']), (GD7, CHAMP_ARCH['d_model']))
        self.assertEqual(np.shape(p7['glob_mlp']['w']), (GD7, CHAMP_ARCH['hidden']))
        for rows in _stem_new_rows():
            self.assertEqual(float(np.abs(p7['stem']['w'][rows]).max()), 0.0)
        self.assertTrue(np.array_equal(p7['stem']['w'][_stem_old_rows()], np.asarray(p6['stem']['w'])))
        self.assertTrue(np.array_equal(p7['river_attn']['q']['w'][:TC6], np.asarray(p6['river_attn']['q']['w'])))
        self.assertEqual(float(np.abs(p7['river_attn']['q']['w'][TC6:]).max()), 0.0)
        for k in ('glob_in', 'glob_mlp'):
            self.assertTrue(np.array_equal(p7[k]['w'][:GD6], np.asarray(p6[k]['w'])))
            self.assertEqual(float(np.abs(p7[k]['w'][GD6:]).max()), 0.0)
        changed = {('stem', 'w'), ('river_attn', 'q', 'w'), ('glob_in', 'w'), ('glob_mlp', 'w')}
        f6 = dict(jax.tree_util.tree_flatten_with_path(p6)[0])
        n_same = 0
        for path, leaf in jax.tree_util.tree_flatten_with_path(p7)[0]:
            kt = tuple(getattr(k, 'key', getattr(k, 'idx', k)) for k in path)
            if kt not in changed:
                self.assertTrue(np.array_equal(np.asarray(leaf), np.asarray(f6[path])), jax.tree_util.keystr(path))
                n_same += 1
        # match_resume_tree accepts the upgraded tree as the v7 reference layout
        m7 = match_resume_tree(p7, self.ref7, 'actor')

        r6 = self.trunk(_j(p6), *b6)
        r7 = self.trunk(m7, *b7)
        diffs = {n: float(jnp.abs(a - b).max()) for n, a, b in zip(OUT_NAMES, r6, r7)}
        print(f'\n[T1] {N_STATES} real states, {n_same} untouched leaves bit-identical; '
              f'max|diff| (v6 params, obs v6) vs (upgraded, obs v7): {diffs}', flush=True)
        for n, a, b in zip(OUT_NAMES, r6, r7):
            self.assertEqual(a.shape, b.shape, n)
            self.assertTrue(bool(jnp.isfinite(a).all()), n)
            self.assertTrue(np.array_equal(np.asarray(a), np.asarray(b)), f'{n}: max|diff|={diffs[n]} (want exactly 0.0)')

        # negative control: the zero rows must go INSIDE each tap; a naive tail append mixes tile/attn rows
        naive = {**p6, 'stem': {**p6['stem'], 'w': np.concatenate(
            [np.asarray(p6['stem']['w']), np.zeros((3 * (TC7 - TC6), CHAMP_ARCH['d_model']), np.float32)])},
            'river_attn': p7['river_attn'], 'glob_in': p7['glob_in'], 'glob_mlp': p7['glob_mlp']}
        lg_naive = self.trunk(_j(naive), *b7)[0]
        gap = float(jnp.abs(lg_naive - r6[0]).max())
        print(f'[T1] negative control (zero rows appended at the END of stem.w): logits max|diff|={gap:.4f}', flush=True)
        self.assertGreater(gap, 1e-2)

        # anchor = the v6 champion fed by the v7 learner's obs bundle (prefix slices) == champion on its own obs
        bgd = bundle_glob_dim(GD7, actor_glob_dim(p6))
        self.assertEqual(bgd, GD7)
        anc_fn, anc_desc = policy_fn_for(p6)
        self.assertIn('attn-v4-v6', anc_desc)
        o_bundle = jax.vmap(lambda s: obs_bundle(s, self.sc, glob_dim=bgd))(self.st)
        lg_anc, v_anc, _ = jax.jit(anc_fn)(_j(p6), o_bundle)
        lg_own, v_own, _ = jax.jit(actor_apply_v4)(_j(p6), *b6)
        self.assertTrue(np.array_equal(np.asarray(lg_anc), np.asarray(lg_own)))
        self.assertTrue(np.array_equal(np.asarray(v_anc), np.asarray(v_own)))
        print(f'[T1] v6 anchor via v7 bundle (glob {bgd}) == anchor on own v6 obs: bit-identical ({anc_desc})', flush=True)

    # ------------------------------------------------------------------------------------------------------------
    def test_2_exact_18x_equivariance(self):
        tf, gf, tok, tid, tv = self.b7
        leaves, tdef = jax.tree_util.tree_flatten(self.p7)
        flat_keys = [tuple(getattr(k, 'key', getattr(k, 'idx', k)) for k in path)
                     for path, _ in jax.tree_util.tree_flatten_with_path(self.p7)[0]]
        # second parameter set: the zero rows replaced by random values (what training will produce)
        rng = np.random.default_rng(STATE_SEED)
        pert = []
        for kt, w in zip(flat_keys, leaves):
            w = np.array(w)
            if kt == ('stem', 'w'):
                for rows in _stem_new_rows():
                    w[rows] = 0.05 * rng.standard_normal((len(rows), w.shape[1]))
            elif kt == ('river_attn', 'q', 'w'):
                w[TC6:] = 0.05 * rng.standard_normal((TC7 - TC6, w.shape[1]))
            elif kt in (('glob_in', 'w'), ('glob_mlp', 'w')):
                w[GD6:] = 0.05 * rng.standard_normal((GD7 - GD6, w.shape[1]))
            pert.append(w)
        p_pert = jax.tree_util.tree_unflatten(tdef, pert)
        for nm, par in (('upgraded', self.p7), ('upgraded+new-rows-perturbed', p_pert)):
            par = _j(par)
            base = self.trunk(par, tf, gf, tok, tid, tv)
            worst = 0.0
            for s in range(fm.NUM_SYM18):
                ti = jnp.asarray(fm.SYM18_TILE_INV[s])
                out = self.trunk(par, jnp.take(tf, ti, axis=1), gf, tok, fm.sym18_tok_tile_id(tid, s), tv)
                want = (jnp.take(base[0], jnp.asarray(fm.SYM18_ACTION_INV[s]), axis=1), base[1], base[2],
                        jnp.take(base[3], ti, axis=1), base[4], jnp.take(base[5], ti, axis=1))
                worst = max(worst, *(float(jnp.abs(a - b).max()) for a, b in zip(out, want)))
            print(f'\n[T2] {nm}: 18x equivariance over {fm.NUM_SYM18} group elements, all 6 outputs: '
                  f'max|diff|={worst:.3e}', flush=True)
            self.assertLess(worst, 1e-5, nm)
        # sanity: a non-group tile permutation is detected
        bad = jnp.asarray(np.r_[1, 0, 2:34])
        lg_bad = self.trunk(_j(p_pert), jnp.take(tf, bad, axis=1), gf, tok, tid, tv)[0]
        self.assertGreater(float(jnp.abs(lg_bad[:, :34] - jnp.take(
            self.trunk(_j(p_pert), tf, gf, tok, tid, tv)[0][:, :34], bad, axis=1)).max()), 1e-3)

    # ------------------------------------------------------------------------------------------------------------
    def _assert_new_rows_nonzero(self, tree, label, report_rows=True):
        stem = np.asarray(tree['stem']['w'])
        q = np.asarray(tree['river_attn']['q']['w'])
        hd = q.shape[1]
        n_tc = q.shape[0]
        old_tc = n_tc - (TC7 - TC6)
        msgs = []
        c = n_tc + hd
        for t, name in enumerate(('left', 'center', 'right')):
            blk = stem[t * c + old_tc:t * c + n_tc]
            self.assertGreater(float(np.abs(blk).sum()), 0.0, f'{label}: stem {name}-tap new rows')
            msgs.append(f'stem[{name}] {int((np.abs(blk).sum(1) > 0).sum())}/{blk.shape[0]}')
        blk = q[old_tc:]
        self.assertGreater(float(np.abs(blk).sum()), 0.0, f'{label}: river_attn.q new rows')
        msgs.append(f'q {int((np.abs(blk).sum(1) > 0).sum())}/{blk.shape[0]}')
        for k in ('glob_in', 'glob_mlp'):
            w = np.asarray(tree[k]['w'])
            blk = w[w.shape[0] - (GD7 - GD6):]
            self.assertGreater(float(np.abs(blk).sum()), 0.0, f'{label}: {k} new rows')
            msgs.append(f'{k} {int((np.abs(blk).sum(1) > 0).sum())}/{blk.shape[0]}')
        if report_rows:
            print(f'[T3] {label}: non-zero new rows: ' + ', '.join(msgs), flush=True)

    def test_3_gradients_reach_new_rows(self):
        # (a) direct gradient on the real champion at the warm-start point
        tf, gf, tok, tid, tv = self.b7
        mask = self.st.legal_action_mask

        def loss(par):
            lg, vp, _, _, zt, zd = actor_trunk_v4(par, tf, gf, tok, tid, tv)
            logp = jax.nn.log_softmax(jnp.where(mask, lg, -1e9), axis=-1)
            return -(jnp.where(mask, jnp.exp(logp) * logp, 0.0)).sum(-1).mean() + (vp ** 2).mean() \
                + (zt ** 2).mean() + (zd ** 2).mean()

        g = jax.jit(jax.grad(loss))(_j(self.p7))
        self._assert_new_rows_nonzero(jax.tree_util.tree_map(np.asarray, g), 'champion grad (entropy+V+aux loss)')

        # (b) one real trainer collect + PPO update on a tiny v6net upgraded to v7 (same code path as the CLI)
        from phase2_ab_trainer import init_grp
        from phase2d_arm_bplusplus_v2 import build
        from phase3_v4_modules import init_tile_critic
        from phase2d_arm_bplusplus_v2 import init_aux_hand_v2
        tiny = dict(d_model=32, n_blocks=2, hidden=64, heads=2, d_k=8)
        args = parse_args([
            '--num-envs', '8', '--rollout-len', '16', '--minibatch-size', '64', '--side-envs', '8', '--side-steps', '4',
            '--obs-version', 'v7', '--d-model', '32', '--n-blocks', '2', '--hidden', '64', '--attn-heads', '2',
            '--attn-dk', '8', '--use-v4-actor', '--use-tile-critic', '--ppo-epochs', '1', '--disable-pfsp',
            '--seed', '99120002', '--warm-start-v6-to-v7', '--resume-dir', '/nonexistent-parent'])
        fns = build(args)
        p_tiny6 = jax.tree_util.tree_map(np.asarray, _init_v4(TC6, GD6, tiny, seed=11))
        ref_tiny7 = _init_v4(TC7, GD7, tiny, seed=12)
        up, warm = prepare_resume_actor_obs(p_tiny6, ref_tiny7, 'v7', True)
        self.assertTrue(warm)
        ap = match_resume_tree(up, ref_tiny7, 'actor')
        cp = init_tile_critic(jax.random.PRNGKey(13), 64, 32)
        cp['aux_hand'] = init_aux_hand_v2(jax.random.PRNGKey(14), 32)
        gp = init_grp(jax.random.PRNGKey(15))
        aos, cos = fns['opt_a'].init(ap), fns['opt_c'].init(cp)
        ls = {'scale': jnp.asarray(args.loss_scale_init, jnp.float32), 'good': jnp.zeros((), jnp.int32)}
        side = fns['init_side'](jax.random.PRNGKey(16))
        carry = (*fns['init_carry'](jax.random.PRNGKey(17)), jax.random.PRNGKey(18),
                 jax.random.key(19, impl=args.prng_impl))
        carry, traj, v4_last, _ = fns['collect'](ap, cp, gp, side, ap, jnp.asarray(True), jnp.zeros((), jnp.float32),
                                                 self.sc, carry)
        ap2, _, _, _, _, ust = fns['update'](ap, cp, aos, cos, ls, traj, v4_last, jax.random.PRNGKey(20),
                                             jnp.float32(args.ent_coef), jnp.float32(args.call_ent_coef),
                                             jnp.float32(1.0))
        self.assertEqual(float(ust['finite']), 1.0)
        print(f'[T3] tiny trainer PPO update: finite={float(ust["finite"])} pg={float(ust["pg"]):+.4f} '
              f'ent={float(ust["ent"]):.3f}', flush=True)
        self._assert_new_rows_nonzero(jax.tree_util.tree_map(np.asarray, ap2), 'tiny v6net->v7 after 1 PPO update')

    # ------------------------------------------------------------------------------------------------------------
    def test_4_fail_fast_and_flag_validation(self):
        base = ['--obs-version', 'v7', '--use-v4-actor', '--resume-dir', str(CHAMP_DIR)]
        ok = parse_args(base + ['--warm-start-v6-to-v7'])
        self.assertTrue(ok.warm_start_v6_to_v7)
        self.assertFalse(parse_args(base).warm_start_v6_to_v7)  # default OFF
        bad = [
            ['--obs-version', 'v7', '--use-v4-actor', '--warm-start-v6-to-v7'],  # no --resume-dir
            ['--obs-version', 'v6', '--use-v4-actor', '--resume-dir', str(CHAMP_DIR), '--warm-start-v6-to-v7'],
            ['--obs-version', 'v7_oracle', '--use-v4-actor', '--resume-dir', str(CHAMP_DIR), '--warm-start-v6-to-v7'],
            ['--obs-version', 'v7', '--resume-dir', str(CHAMP_DIR), '--warm-start-v6-to-v7'],  # no --use-v4-actor
            base + ['--use-v7-actor', '--d-model', '192', '--attn-heads', '6', '--attn-dk', '32', '--warm-start-v6-to-v7'],
            base + ['--use-v6-moe', '--warm-start-v6-to-v7'],
        ]
        for argv in bad:
            with self.assertRaises((ValueError, AssertionError), msg=str(argv)):
                parse_args(argv)

        # flag OFF: a v6 parent under obs v7 fails fast (never silently padded) ...
        with self.assertRaises(ValueError) as cm:
            prepare_resume_actor_obs(self.p6, self.ref7, 'v7', False)
        self.assertIn('--warm-start-v6-to-v7', str(cm.exception))
        with self.assertRaises(AssertionError):  # ... and the raw tree never matches the v7 layout
            match_resume_tree(self.p6, self.ref7, 'actor')
        # unchanged behaviour for matching widths
        same, warm = prepare_resume_actor_obs(self.p6, _init_v4(TC6, GD6), 'v6', False)
        self.assertIs(same, self.p6)
        self.assertFalse(warm)

        # the helper itself rejects anything but a v4 v6 actor -> v4 v7 actor of the same arch
        ref6 = _init_v4(TC6, GD6)
        p6 = self.p6
        no_aux = {k: v for k, v in p6.items() if k not in ('aux_def', 'def_tile_gate', 'def_pi_gate', 'def_type_gate')}
        bad_pairs = {
            'already v7 source': (self.p7, self.ref7),
            'v6 target': (p6, ref6),
            'actor v2 source (no aux_def)': (no_aux, self.ref7),
            'v6 MoE source': ({**p6, 'moe_router': {'w': np.zeros((1, 1), np.float32)}}, self.ref7),
            'oracle source': ({**p6, 'oracle_omniscient_marker': np.zeros((0,), np.float32)}, self.ref7),
            'arch mismatch (d_model 128)': (p6, _init_v4(TC7, GD7, {**CHAMP_ARCH, 'd_model': 128})),
            'arch mismatch (6 blocks)': (p6, _init_v4(TC7, GD7, {**CHAMP_ARCH, 'n_blocks': 6})),
            'river width mismatch (H=4)': (p6, _init_v4(TC7, GD7, {**CHAMP_ARCH, 'heads': 4})),
        }
        for nm, (src, ref) in bad_pairs.items():
            with self.assertRaises(ValueError, msg=nm):
                upgrade_v4_actor_v6_to_v7(src, ref)
        print(f'\n[T4] {len(bad)} invalid CLI combos + {len(bad_pairs)} invalid actor pairs rejected; flag-OFF v6->v7 '
              f'resume fails fast', flush=True)

        # CLI wiring: the real champion resumed under obs v7 WITHOUT the flag exits non-zero with the hint
        env = dict(os.environ, JAX_PLATFORMS='cpu', CUDA_VISIBLE_DEVICES='')
        with tempfile.TemporaryDirectory() as td:
            cmd = [sys.executable, str(_HERE / 'phase2d_arm_bplusplus_v2.py'), '--obs-version', 'v7', '--use-v4-actor',
                   '--use-tile-critic', *CHAMP_CLI_ARCH, '--resume-dir', str(CHAMP_DIR), '--out-dir', td,
                   '--num-envs', '8', '--rollout-len', '8', '--minibatch-size', '32', '--side-envs', '8',
                   '--side-steps', '4', '--disable-pfsp', '--train-seconds', '0', '--v2-params', '/nonexistent',
                   '--seed', '99120001']
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900, cwd=str(_HERE))
            self.assertNotEqual(r.returncode, 0, r.stdout[-2000:])
            self.assertIn('--warm-start-v6-to-v7', r.stderr)
            self.assertFalse((Path(td) / 'actor_params_Bplusplus_v2.pkl').exists())
            self.assertNotIn('UPGRADED parent actor glob dim', r.stdout)

    # ------------------------------------------------------------------------------------------------------------
    def test_5_cli_smoke_resume_champion(self):
        env = dict(os.environ, JAX_PLATFORMS='cpu', CUDA_VISIBLE_DEVICES='')
        keep = os.environ.get('WARM_V6V7_KEEP_DIR', '')
        with tempfile.TemporaryDirectory() as td:
            out = Path(keep) if keep else Path(td)
            cmd = [sys.executable, str(_HERE / 'phase2d_arm_bplusplus_v2.py'),
                   '--resume-dir', str(CHAMP_DIR), '--warm-start-v6-to-v7', '--obs-version', 'v7', '--use-v4-actor',
                   '--use-tile-critic', '--anchor-params', str(CHAMP_ACTOR), '--anchor-frac', '0.2',
                   '--compact-update', '--no-skip-forced', *CHAMP_CLI_ARCH,
                   '--num-envs', '16', '--rollout-len', '8', '--minibatch-size', '64', '--ppo-epochs', '1',
                   '--side-envs', '8', '--side-steps', '4', '--grp-warmup-games', '0', '--log-every', '1',
                   '--train-seconds', '1e9', '--max-iters', '2', '--eval-every-sec', '1e9', '--save-every-sec', '0',
                   '--eval-seeds', '2', '--eval-max-steps', '32', '--eval-seed-base', '99120000', '--seed', '99120001',
                   '--v2-params', '/nonexistent', '--out-dir', str(out)]
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=3600, cwd=str(_HERE))
            self.assertEqual(r.returncode, 0, f'CLI failed:\n{r.stdout[-4000:]}\n{r.stderr[-4000:]}')
            self.assertIn('WARM-START v6->v7', r.stdout)
            self.assertNotIn('UPGRADED parent actor glob dim', r.stdout)
            rep = json.loads((out / 'phase2d_arm_bplusplus_v2_report.json').read_text())
            feats = rep['features']
            self.assertEqual(rep['iterations'], 2)
            self.assertTrue(rep['args']['warm_start_v6_to_v7'])
            self.assertTrue(feats['warm_start_v6_to_v7'])
            self.assertTrue(feats['resume']['warm_start_v6_to_v7'])
            self.assertEqual(feats['resume']['parent_obs_dims'], [TC6, GD6])
            self.assertEqual((feats['obs_version'], feats['tile_channels'], feats['glob_dim']), ('v7', TC7, GD7))
            self.assertEqual(rep['args']['bundle_glob_dim'], GD7)
            self.assertTrue(feats['anchor']['enabled'])
            self.assertIn('attn-v4-v6', feats['anchor']['kind'])
            self.assertEqual(len(rep['history']), 2)
            loss_keys = ('pg', 'ent', 'approx_kl', 'vpub_loss', 'vpriv_loss', 'aux_def_loss', 'aux_hand_loss')
            for row in rep['history']:
                self.assertEqual(row['finite'], 1.0, row['iter'])
                for k in loss_keys:
                    self.assertTrue(np.isfinite(row[k]), (row['iter'], k, row[k]))
            # anchor seats (v6 champion sliced from the v7 bundle) actually played learner-facing decisions
            self.assertGreater(max(row['anchor_learner_frac'] for row in rep['history']), 0.0)
            # final eval ran against shanten + anchor (with --eval-max-steps 32 no hanchan completes on purpose: the
            # mean rank is NaN by construction, so only that the eval executed is asserted here)
            for opp in ('vs_shanten', 'vs_anchor'):
                self.assertEqual(rep['final'][opp]['n_games'], 8, opp)
                self.assertEqual(rep['final'][opp]['max_steps_used'], 32, opp)
            fin = rep['final']['vs_shanten']['n_completed']

            saved_path = out / 'actor_params_Bplusplus_v2.pkl'
            saved = _load(saved_path)
            self.assertEqual(np.shape(saved['stem']['w']), (3 * (TC7 + HD), CHAMP_ARCH['d_model']))
            self.assertEqual(np.shape(saved['glob_in']['w']), (GD7, CHAMP_ARCH['d_model']))
            self._assert_new_rows_nonzero(saved, 'champion after 2 CLI PPO iterations')
            from eval_vs_mortal_libriichi import MahjaxPolicy
            pol = MahjaxPolicy(str(saved_path))
            self.assertEqual(pol.obs_version, 'v7')
            self.assertEqual(tuple(pol.dims), (TC7, GD7))
            self.assertTrue(pol.is_attn and not pol.is_v7)
            print(f'\n[T5] CLI 2 iters OK: ' + ' | '.join(
                f"it{row['iter']} pg={row['pg']:+.4f} ent={row['ent']:.3f} kl={row['approx_kl']:.4f} "
                f"vpub={row['vpub_loss']:.4f} vpriv={row['vpriv_loss']:.4f} aux_def={row['aux_def_loss']:.4f}"
                for row in rep['history'])
                + f"; compile={rep['compile_sec_excluded']}s; final eval ran (completed hanchans={fin}); MahjaxPolicy "
                  f"obs={pol.obs_version} dims={pol.dims} arch={pol.arch}", flush=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
