"""End-to-end CPU integration & parity tests for HakuZero-v7 trainer, eval bridge, and RiichiLab bot."""
from __future__ import annotations

import os
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import jax
import jax.numpy as jnp
import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from fast_mahjax import FAST_GLOB_DIM_V7, FAST_TILE_CHANNELS_V7, load_shanten_cache_flat  # noqa: E402
from phase2_ab_trainer import _np_tree, init_critic, init_grp  # noqa: E402
from phase2d_arm_bplusplus_v2 import (  # noqa: E402
    OBS_DIMS,
    build,
    init_aux_hand_v2,
    load_actor_checkpoint,
    obs_bundle,
    parse_args,
    policy_fn_for,
    save_checkpoint,
)
from phase3_v4_modules import init_actor_v4, init_tile_critic  # noqa: E402
from phase4_v7_modules import init_actor_v7, set_init_bias_v7  # noqa: E402


class TestV7Integration(unittest.TestCase):
    def test_1_v6_net_with_v7_obs_step2_ablation(self):
        """Step 2 configuration: v6 net (actor_v4 + tile_critic) consuming v7 obs (63, 76)."""
        args = parse_args([
            '--num-envs', '8', '--rollout-len', '8', '--minibatch-size', '32',
            '--side-envs', '8', '--side-steps', '4', '--obs-version', 'v7',
            '--d-model', '32', '--n-blocks', '2', '--hidden', '64',
            '--attn-heads', '2', '--attn-dk', '8', '--use-v4-actor', '--use-tile-critic',
            '--ppo-epochs', '1', '--disable-pfsp',
        ])
        n_tc, n_gd = OBS_DIMS[args.obs_version]
        self.assertEqual((n_tc, n_gd), (FAST_TILE_CHANNELS_V7, FAST_GLOB_DIM_V7))
        fns = build(args)
        sc = load_shanten_cache_flat()
        ap = init_actor_v4(jax.random.PRNGKey(0), n_tc, n_gd, 32, 2, 64, 2, 8)
        cp = init_tile_critic(jax.random.PRNGKey(1), 64, 32)
        cp['aux_hand'] = init_aux_hand_v2(jax.random.PRNGKey(8), 32)
        gp = init_grp(jax.random.PRNGKey(2))
        gt = gp
        aos = fns['opt_a'].init(ap)
        cos = fns['opt_c'].init(cp)
        ls = {'scale': jnp.asarray(args.loss_scale_init, jnp.float32), 'good': jnp.zeros((), jnp.int32)}
        side = fns['init_side'](jax.random.PRNGKey(3))
        carry = (*fns['init_carry'](jax.random.PRNGKey(4)), jax.random.PRNGKey(5), jax.random.PRNGKey(6))
        carry, traj, v4_last, cstats = fns['collect'](
            ap, cp, gt, side, jnp.zeros((1,) + (), jnp.float32), jnp.asarray(False), jnp.zeros((), jnp.float32), sc, carry)
        ap, cp, aos, cos, ls, ustats = fns['update'](
            ap, cp, aos, cos, ls, traj, v4_last, jax.random.PRNGKey(7),
            jnp.float32(args.ent_coef), jnp.float32(args.call_ent_coef), jnp.float32(1.0))
        self.assertEqual(float(ustats['finite']), 1.0)

    def test_2_v7_transformer_collect_update_and_bridge_parity(self):
        """Step 3 configuration: v7 Transformer + v7 obs + z-loss + aux-outcome + eval/riichilab parity."""
        args = parse_args([
            '--num-envs', '8', '--rollout-len', '16', '--minibatch-size', '64',
            '--side-envs', '8', '--side-steps', '4', '--obs-version', 'v7',
            '--d-model', '32', '--v7-n-blocks', '2', '--v7-ffn-dim', '48', '--hidden', '64',
            '--attn-heads', '2', '--attn-dk', '16', '--use-v7-actor', '--use-tile-critic',
            '--v7-compute-dtype', 'f32', '--z-loss-coef', '1e-4', '--aux-outcome-coef', '0.05',
            '--ppo-epochs', '1', '--disable-pfsp',
        ])
        fns = build(args)
        sc = load_shanten_cache_flat()
        ap = set_init_bias_v7(
            init_actor_v7(jax.random.PRNGKey(0), 63, 76, 32, 2, 48, 64, 2, 16),
            pass_bias=1.5, riichi_bias=0.8,
        )
        cp = init_tile_critic(jax.random.PRNGKey(1), 64, 32)
        cp['aux_hand'] = init_aux_hand_v2(jax.random.PRNGKey(8), 32)
        gp = init_grp(jax.random.PRNGKey(2))
        gt = gp
        aos = fns['opt_a'].init(ap)
        cos = fns['opt_c'].init(cp)
        ls = {'scale': jnp.asarray(args.loss_scale_init, jnp.float32), 'good': jnp.zeros((), jnp.int32)}
        side = fns['init_side'](jax.random.PRNGKey(3))
        carry = (*fns['init_carry'](jax.random.PRNGKey(4)), jax.random.PRNGKey(5), jax.random.PRNGKey(6))
        carry, traj, v4_last, cstats = fns['collect'](
            ap, cp, gt, side, jnp.zeros((), jnp.float32), jnp.asarray(False), jnp.zeros((), jnp.float32), sc, carry)
        self.assertIn('out4', traj)
        ap, cp, aos, cos, ls, ustats = fns['update'](
            ap, cp, aos, cos, ls, traj, v4_last, jax.random.PRNGKey(7),
            jnp.float32(args.ent_coef), jnp.float32(args.call_ent_coef), jnp.float32(1.0))
        self.assertEqual(float(ustats['finite']), 1.0)
        self.assertTrue(np.isfinite(float(ustats['z_loss'])))
        self.assertTrue(np.isfinite(float(ustats['disc_sat_frac'])))

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            save_checkpoint(td_p, ap, cp, gp, gt)
            ckpt = td_p / 'actor_params_Bplusplus_v2.pkl'
            p_loaded, pfn, desc = load_actor_checkpoint(str(ckpt), 'v7-test')
            self.assertIn('v7-v7', desc)
            # Run eval_vs_mortal_libriichi --self-test --skip-arena on saved v7 checkpoint
            out_json = td_p / 'parity.json'
            cmd = [
                sys.executable, str(_HERE / 'eval_vs_mortal_libriichi.py'),
                '--actor-params', str(ckpt),
                '--out-json', str(out_json),
                '--self-test', '--skip-arena', '--parity-games', '2',
            ]
            env = {**os.environ, 'JAX_PLATFORMS': 'cpu', 'CUDA_VISIBLE_DEVICES': ''}
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
            self.assertEqual(r.returncode, 0, f'self-test failed:\n{r.stdout}\n{r.stderr}')
            self.assertIn('parity: passed=True', r.stdout)

            # Verify RiichiLab agent loads & plays 1 local-test game cleanly if riichienv installed
            try:
                import riichienv  # noqa: F401
                rl_cmd = [
                    sys.executable, str(_HERE / 'riichilab_bot.py'),
                    '--mode', 'local-test', '--games', '1',
                    '--actor-params', str(ckpt),
                ]
                r2 = subprocess.run(rl_cmd, env=env, capture_output=True, text=True, timeout=180)
                self.assertEqual(r2.returncode, 0, f'riichilab local-test failed:\n{r2.stdout}\n{r2.stderr}')
                self.assertIn('fallback=0 exceptions=0 chombo=0', r2.stdout)
            except ImportError:
                pass

    def test_3_v7_bf16_and_drop_marker_parity(self):
        """BF16 collect->update (actual GPU dtype) + drop_greedy_ukeire_marker auto-detection without false mismatch."""
        args = parse_args([
            '--num-envs', '8', '--rollout-len', '8', '--minibatch-size', '32',
            '--side-envs', '8', '--side-steps', '4', '--obs-version', 'v7',
            '--d-model', '32', '--v7-n-blocks', '2', '--v7-ffn-dim', '48', '--hidden', '64',
            '--attn-heads', '2', '--attn-dk', '16', '--use-v7-actor', '--use-tile-critic',
            '--v7-compute-dtype', 'bf16', '--drop-greedy-ukeire',
            '--z-loss-coef', '1e-4', '--aux-outcome-coef', '0.05',
            '--ppo-epochs', '1', '--disable-pfsp',
        ])
        fns = build(args)
        sc = load_shanten_cache_flat()
        ap = set_init_bias_v7(
            init_actor_v7(jax.random.PRNGKey(0), 63, 76, 32, 2, 48, 64, 2, 16),
            pass_bias=1.5, riichi_bias=0.8,
        )
        ap['drop_greedy_ukeire_marker'] = jnp.zeros((0,), jnp.float32)
        cp = init_tile_critic(jax.random.PRNGKey(1), 64, 32)
        cp['aux_hand'] = init_aux_hand_v2(jax.random.PRNGKey(8), 32)
        gp = init_grp(jax.random.PRNGKey(2))
        gt = gp
        aos = fns['opt_a'].init(ap)
        cos = fns['opt_c'].init(cp)
        ls = {'scale': jnp.asarray(args.loss_scale_init, jnp.float32), 'good': jnp.zeros((), jnp.int32)}
        side = fns['init_side'](jax.random.PRNGKey(3))
        carry = (*fns['init_carry'](jax.random.PRNGKey(4)), jax.random.PRNGKey(5), jax.random.PRNGKey(6))
        carry, traj, v4_last, _ = fns['collect'](
            ap, cp, gt, side, jnp.zeros((), jnp.float32), jnp.asarray(False), jnp.zeros((), jnp.float32), sc, carry)
        ap, cp, aos, cos, ls, ustats = fns['update'](
            ap, cp, aos, cos, ls, traj, v4_last, jax.random.PRNGKey(7),
            jnp.float32(args.ent_coef), jnp.float32(args.call_ent_coef), jnp.float32(1.0))
        self.assertEqual(float(ustats['finite']), 1.0)
        self.assertIn('drop_greedy_ukeire_marker', ap)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            save_checkpoint(td_p, ap, cp, gp, gt)
            ckpt = td_p / 'actor_params_Bplusplus_v2.pkl'
            # Verify MahjaxPolicy auto-detects drop marker AND --self-test passes without false observe mismatch
            from eval_vs_mortal_libriichi import MahjaxPolicy
            pol = MahjaxPolicy(str(ckpt))
            self.assertTrue(pol.drop_greedy_ukeire)
            out_json = td_p / 'parity_drop.json'
            cmd = [
                sys.executable, str(_HERE / 'eval_vs_mortal_libriichi.py'),
                '--actor-params', str(ckpt),
                '--out-json', str(out_json),
                '--self-test', '--skip-arena', '--parity-games', '1',
            ]
            env = {**os.environ, 'JAX_PLATFORMS': 'cpu', 'CUDA_VISIBLE_DEVICES': ''}
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
            self.assertEqual(r.returncode, 0, f'drop-marker self-test failed:\n{r.stdout}\n{r.stderr}')
            self.assertIn('parity: passed=True', r.stdout)

            # R-2: policy_fn_for(ap) must automatically apply drop_greedy_ukeire to raw tf ch40/41
            import mahjax
            from fast_mahjax import apply_drop_greedy_ukeire
            env_mj = mahjax.make('red_4p')
            st0 = env_mj.init(jax.random.PRNGKey(42))
            tf, gf, tok, tid, tv = obs_bundle(st0, sc, FAST_GLOB_DIM_V7)
            pfn, _ = policy_fn_for(ap)
            lg_raw, v_raw, _ = pfn(ap, (tf[None], gf[None], tok[None], tid[None], tv[None]))
            tf_dropped = apply_drop_greedy_ukeire(tf[None])
            # Perturb ch40/41 intentionally in input to confirm policy_fn_for ignores them
            tf_dirty = tf[None].at[..., 40].set(99.0).at[..., 41].set(99.0)
            lg_dirty, v_dirty, _ = pfn(ap, (tf_dirty, gf[None], tok[None], tid[None], tv[None]))
            lg_clean, _, _ = pfn(ap, (tf_dropped, gf[None], tok[None], tid[None], tv[None]))
            self.assertLess(float(jnp.max(jnp.abs(lg_raw - lg_clean))), 1e-6)
            self.assertLess(float(jnp.max(jnp.abs(lg_raw - lg_dirty))), 1e-6)
            self.assertLess(float(jnp.max(jnp.abs(v_raw - v_dirty))), 1e-6)

            # R-3: --crn-every > 0 rejected with --use-v7-actor or --drop-greedy-ukeire
            with self.assertRaises(ValueError):
                parse_args(['--crn-every', '4', '--use-v7-actor', '--d-model', '192', '--attn-heads', '6', '--attn-dk', '32'])
            with self.assertRaises(ValueError):
                parse_args(['--crn-every', '4', '--drop-greedy-ukeire'])
            with self.assertRaises(ValueError):
                parse_args(['--obs-version', 'v2', '--drop-greedy-ukeire'])

            # R-1: --resume-dir preserves drop_greedy_ukeire_marker & rejects resuming without --drop-greedy-ukeire
            base_cli = [
                sys.executable, str(_HERE / 'phase2d_arm_bplusplus_v2.py'),
                '--num-envs', '8', '--rollout-len', '8', '--minibatch-size', '32',
                '--side-envs', '8', '--side-steps', '4', '--obs-version', 'v7',
                '--d-model', '32', '--v7-n-blocks', '2', '--v7-ffn-dim', '48', '--hidden', '64',
                '--attn-heads', '2', '--attn-dk', '16', '--use-v7-actor', '--use-tile-critic',
                '--v7-compute-dtype', 'bf16', '--ppo-epochs', '1', '--disable-pfsp',
                '--train-seconds', '0', '--save-every-sec', '0', '--grp-warmup-games', '0',
                '--eval-seeds', '4', '--eval-max-steps', '32', '--v2-params', '/nonexistent', '--arm-b-params', '/nonexistent',
                '--arm-bplus-params', '/nonexistent', '--anchor-params', '/nonexistent',
                '--resume-dir', str(td_p),
            ]
            out_fail = td_p / 'resume_fail'
            r_fail = subprocess.run(
                base_cli + ['--out-dir', str(out_fail)],
                env=env, capture_output=True, text=True, timeout=180,
            )
            self.assertNotEqual(r_fail.returncode, 0)
            self.assertIn('trained with --drop-greedy-ukeire', r_fail.stderr)

            out_ok = td_p / 'resume_ok'
            r_ok = subprocess.run(
                base_cli + ['--drop-greedy-ukeire', '--out-dir', str(out_ok)],
                env=env, capture_output=True, text=True, timeout=300,
            )
            self.assertEqual(r_ok.returncode, 0, f'drop resume failed:\n{r_ok.stdout}\n{r_ok.stderr}')
            with open(out_ok / 'actor_params_Bplusplus_v2.pkl', 'rb') as f:
                resumed_ap = pickle.load(f)
            self.assertIn('drop_greedy_ukeire_marker', resumed_ap)



class TestV7Stability(unittest.TestCase):
    """Stem LN + LayerScale + QK-Norm + depth-scaled residual init: 18x equivariance, bounded RMS, legacy compat."""

    NEW_TOP = ('ln_stem',)
    NEW_BLK = ('ls_conv', 'ls_attn', 'ls_ffn', 'ln_q', 'ln_k')

    @classmethod
    def setUpClass(cls):
        import fast_mahjax as fm
        cls.fm = fm
        B = 4
        kk = jax.random.split(jax.random.PRNGKey(3), 5)
        tf = jax.random.uniform(kk[0], (B, 34, FAST_TILE_CHANNELS_V7))
        tf = tf.at[:, :, fm.TC_TARGET].set(0.0).at[0, 8, fm.TC_TARGET].set(1.0).at[1, 13, fm.TC_TARGET].set(1.0)
        gf = jax.random.normal(kk[1], (B, FAST_GLOB_DIM_V7))
        tok = jax.random.uniform(kk[2], (B, fm.RIVER_TOKENS, fm.RIVER_TOK_DIM))
        tv = (jnp.arange(fm.RIVER_TOKENS)[None] < jnp.array([0, 3, 25, 96])[:, None]).astype(jnp.float32)
        tid = jnp.where(tv > 0, jax.random.randint(kk[3], (B, fm.RIVER_TOKENS), 0, 34), -1)
        cls.obs = (tf, gf, tok, tid, tv)

    @staticmethod
    def _strip(p):
        q = {k: v for k, v in p.items() if k != 'ln_stem'}
        q['v7_blocks'] = [{k: v for k, v in b.items() if k not in TestV7Stability.NEW_BLK} for b in p['v7_blocks']]
        return q

    @staticmethod
    def _legacy_block(blk, z):
        """Frozen copy of the pre-stability v7 block forward (FP32) -- the legacy-checkpoint reference."""
        import math
        from phase2d_arm_bplusplus_v2 import _ln
        from phase4_v7_modules import _REL_35_OH_NP, _dense_fp32, _suit_conv_apply
        B, N, D = z.shape
        z = z.at[:, :34, :].add(jax.nn.silu(_suit_conv_apply(blk['conv'], _ln(blk['ln_conv'], z)[:, :34, :], jnp.float32)))
        ua = _ln(blk['ln_attn'], z)
        H = blk['rel_bias'].shape[0]
        dk = D // H
        q, k, v = (_dense_fp32(blk[n], ua).reshape(B, N, H, dk) for n in ('q', 'k', 'v'))
        lg = jnp.einsum('bnhd,bmhd->bhnm', q, k) / math.sqrt(dk)
        lg = lg + jnp.einsum('nmr,hr->hnm', jnp.asarray(_REL_35_OH_NP), blk['rel_bias'])[None]
        z = z + _dense_fp32(blk['o'], jnp.einsum('bhnm,bmhd->bnhd', jax.nn.softmax(lg, -1), v).reshape(B, N, D))
        uf = _ln(blk['ln_ffn'], z)
        return z + _dense_fp32(blk['w_down'], jax.nn.silu(_dense_fp32(blk['w_gate'], uf)) * _dense_fp32(blk['w_up'], uf))

    def _trunk_rms(self, p):
        from phase2d_arm_bplusplus_v2 import _ln, river_attention
        from phase4_v7_modules import _dense_compute, _suit_conv_apply, _v7_block_apply
        tf, gf, tok, tid, tv = self.obs
        x = jax.nn.silu(_suit_conv_apply(p['stem'], jnp.concatenate([tf, river_attention(p['river_attn'], tf, tok, tid, tv)], -1), jnp.float32))
        z = jnp.concatenate([x, jax.nn.silu(_dense_compute(p['glob_in'], gf, jnp.float32))[:, None]], 1)
        if 'ln_stem' in p:
            z = _ln(p['ln_stem'], z)
        rms = [float(jnp.sqrt(jnp.mean(z ** 2)))]
        for blk in p['v7_blocks']:
            z = _v7_block_apply(blk, z, jnp.float32)
            rms.append(float(jnp.sqrt(jnp.mean(z ** 2))))
        return z, rms

    def test_init_has_new_keys_and_depth_scaled_init(self):
        import math
        p = init_actor_v7(jax.random.PRNGKey(0))
        self.assertIn('ln_stem', p)
        for b in p['v7_blocks']:
            for k in self.NEW_BLK:
                self.assertIn(k, b)
            self.assertEqual(b['ln_q']['g'].shape, (32,))
            for k in ('ls_conv', 'ls_attn', 'ls_ffn'):
                self.assertTrue(bool(jnp.all(b[k] == 0.1)))
        res = 1.0 / math.sqrt(3 * 5)
        b0 = p['v7_blocks'][0]
        self.assertAlmostEqual(float(jnp.std(b0['o']['w'])), res / math.sqrt(192), delta=0.05 * res / math.sqrt(192))
        self.assertAlmostEqual(float(jnp.std(b0['w_down']['w'])), res / math.sqrt(288), delta=0.05 * res / math.sqrt(288))
        self.assertAlmostEqual(float(jnp.std(b0['conv']['w_hon'])), res / math.sqrt(192), delta=0.05 * res / math.sqrt(192))

    def test_bounded_activation_rms(self):
        p = init_actor_v7(jax.random.PRNGKey(0))
        _, rms = self._trunk_rms(p)
        self.assertAlmostEqual(rms[0], 1.0, delta=0.02)  # ln_stem output
        for r in rms[1:]:
            self.assertLess(r, 1.5, f'residual stream RMS blew up: {rms}')
        _, rms_legacy = self._trunk_rms(self._strip(p))  # same weights minus new keys (still depth-scaled)
        self.assertLess(rms_legacy[0], 0.5)

    def test_18x_equivariance_new_modules(self):
        from phase4_v7_modules import actor_trunk_v7
        fm = self.fm
        p = set_init_bias_v7(init_actor_v7(jax.random.PRNGKey(0)), 1.5, 0.8)
        leaves, td = jax.tree_util.tree_flatten(p)
        ks = jax.random.split(jax.random.PRNGKey(7), len(leaves))
        p_rand = jax.tree_util.tree_unflatten(td, [x + 0.1 * jax.random.normal(k, x.shape) for x, k in zip(leaves, ks)])
        fn = jax.jit(lambda par, *o: actor_trunk_v7(par, *o, compute_dtype=jnp.float32))
        tf, gf, tok, tid, tv = self.obs
        for par in (p, p_rand):
            base = fn(par, *self.obs)
            worst = 0.0
            for s in range(fm.NUM_SYM18):
                o = fn(par, jnp.take(tf, jnp.asarray(fm.SYM18_TILE_INV[s]), axis=1), gf, tok, fm.sym18_tok_tile_id(tid, s), tv)
                worst = max(worst, float(jnp.abs(o[0] - jnp.take(base[0], jnp.asarray(fm.SYM18_ACTION_INV[s]), axis=1)).max()),
                            *(float(jnp.abs(o[i] - base[i]).max()) for i in (1, 2, 6)))
            self.assertLess(worst, 1e-4)
        o_bad = fn(p_rand, jnp.take(tf, jnp.asarray(fm.SYM18_TILE_INV[4]), axis=1), gf, tok, tid, tv)
        self.assertGreater(float(jnp.abs(o_bad[0] - jnp.take(fn(p_rand, *self.obs)[0], jnp.asarray(fm.SYM18_ACTION_INV[4]), axis=1)).max()), 1e-2)

    def test_legacy_checkpoint_backward_compat(self):
        from phase4_v7_modules import _v7_block_apply, actor_trunk_v7
        p = init_actor_v7(jax.random.PRNGKey(1), d_model=32, n_blocks=2, ffn_dim=48, hidden=64, attn_heads=2, attn_dk=16)
        leaves, td = jax.tree_util.tree_flatten(p)
        ks = jax.random.split(jax.random.PRNGKey(9), len(leaves))
        p = jax.tree_util.tree_unflatten(td, [x + 0.1 * jax.random.normal(k, x.shape) for x, k in zip(leaves, ks)])
        legacy = self._strip(p)
        z = jax.random.normal(jax.random.PRNGKey(2), (3, 35, 32)) * 3.0
        for blk in legacy['v7_blocks']:
            self.assertEqual(float(jnp.abs(_v7_block_apply(blk, z, jnp.float32) - self._legacy_block(blk, z)).max()), 0.0)
        # New keys actually change the forward (they are not silently ignored)
        self.assertGreater(float(jnp.abs(_v7_block_apply(p['v7_blocks'][0], z, jnp.float32)
                                         - self._legacy_block(p['v7_blocks'][0], z)).max()), 1e-3)
        o_new = actor_trunk_v7(p, *self.obs, compute_dtype=jnp.float32)[0]
        o_leg = actor_trunk_v7(legacy, *self.obs, compute_dtype=jnp.float32)[0]
        self.assertTrue(bool(jnp.isfinite(o_leg).all()) and float(jnp.abs(o_new - o_leg).max()) > 1e-4)
        # --resume-dir path: legacy parent tree matches the stripped fresh-init reference exactly
        from phase2d_arm_bplusplus_v2 import match_resume_tree
        from phase4_v7_modules import has_v7_stability_keys, strip_v7_stability_keys
        self.assertTrue(has_v7_stability_keys(p))
        self.assertFalse(has_v7_stability_keys(legacy))
        with self.assertRaises(AssertionError):
            match_resume_tree(legacy, p, 'actor')
        m = match_resume_tree(legacy, strip_v7_stability_keys(p), 'actor')
        self.assertEqual(float(jnp.abs(actor_trunk_v7(m, *self.obs, compute_dtype=jnp.float32)[0] - o_leg).max()), 0.0)
        # Real saved legacy checkpoint (dev tree only): loads, lacks new keys, finite forward in f32 and bf16
        ck = _HERE / 'v7_step3_v7net_v7feat_fresh_2h' / 'actor_params_Bplusplus_v2.pkl'
        if ck.exists():
            with open(ck, 'rb') as f:
                raw = pickle.load(f)
            cp = jax.tree_util.tree_map(jnp.asarray, {k: v for k, v in raw.items() if not isinstance(v, (str, bytes))})
            self.assertNotIn('ln_stem', cp)
            self.assertNotIn('ls_conv', cp['v7_blocks'][0])
            for dt in (jnp.float32, jnp.bfloat16):
                self.assertTrue(bool(jnp.isfinite(actor_trunk_v7(cp, *self.obs, compute_dtype=dt)[0]).all()))


if __name__ == '__main__':
    unittest.main(verbosity=2)
