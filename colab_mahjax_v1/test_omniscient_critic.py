"""CPU tests for the Omniscient ASYMMETRIC critic (phase2d_arm_bplusplus_v2.py --use-omniscient-critic).

The training-time critic (MLP ``critic_apply`` or ``tile_critic_apply``) additionally reads the v7_oracle extra
channels of the TRUE state -- oc_tf (34, 23) / oc_gf (26,) from ``oracle_omniscient.fast_observe_oracle_critic_extra``
-- while the actor stays on the public obs and its checkpoint carries no oracle marker.

  1. parity        : fast_observe_oracle_critic_extra == fast_observe_oracle_v7[..., 63:] / [76:] (max diff 0.0),
                     computed WITHOUT fast_observe_v7; oc_tf is exact in float16 (traj storage).
  2. 18x invariance: tile critic with oc inputs fully invariant; MLP critic's oc path (pooled oc_tf) invariant -- the
                     legacy MLP priv1 over flattened s_priv is NOT invariant (pre-existing; sym18 augmentation),
                     all 18 group elements (max diff < 1e-5, fp32).
  3. zero leakage  : randomising oc_tf / oc_gf leaves actor gradients and every actor-side loss term bit-identical
                     (critic gradients change); the trained actor checkpoint passes assert_not_oracle_params, has no
                     oracle marker and is accepted by eval_vs_mortal_libriichi.MahjaxPolicy.
  4. perspective   : values_all_seats bootstraps seat p with seat p's oracle view (opponent hands of p+1..p+3, next
                     drawer relative to p) of the TRUE state, not current_player's and not observe_as(st, p)'s.
  5. end-to-end    : 2 collect -> update iterations (obs v7, --use-v4-actor, tile critic, --compact-update,
                     --no-skip-forced) + MLP-critic variant: finite losses, non-zero critic gradient on the oc weights;
                     CLI run: startup log, checkpoint, report feature flag; resume checks.
  6. backward compat: flag OFF is bit-identical to the pre-edit code (collect traj, bootstrap values, one update).

Run: JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= <mjeval-venv>/bin/python -m unittest \
        test_omniscient_critic -v
"""
from __future__ import annotations

import json
import os
import pickle
import shutil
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

import oracle_omniscient as oo  # noqa: E402
from fast_mahjax import NUM_SYM18, SYM18_TILE_INV, apply_sym18_priv, fast_observe_privileged  # noqa: E402
from phase2_ab_trainer import critic_apply, critic_oc_pooled, init_critic, init_grp, observe_as  # noqa: E402
from phase2d_arm_bplusplus_v2 import (OBS_DIMS, build, init_aux_hand_v2, parse_args,  # noqa: E402
                                      upgrade_critic_for_oc)
from phase3_v4_modules import init_actor_v4, init_tile_critic, tile_critic_apply  # noqa: E402
from test_perf_optimizations import _random_play_states, _sc  # noqa: E402

# Smoke-test seeds: outside every docs/SEED_LEDGER.md range (train 2026120x, Mahjax eval 70M / 90M, libriichi 1M-3M).
_SEED = 7_200_000
OC_T, OC_G = oo.ORACLE_CRITIC_TILE_CH, oo.ORACLE_CRITIC_GLOB_DIM
ENV_CPU = {**os.environ, 'JAX_PLATFORMS': 'cpu', 'CUDA_VISIBLE_DEVICES': ''}
PRE_EDIT_DIR = Path(os.environ.get('OMNI_CRITIC_PRE_EDIT_DIR', '/tmp/omni_critic_backup_20261207'))
PRE_EDIT_FILES = ('oracle_omniscient.py', 'phase3_v4_modules.py', 'phase2_ab_trainer.py', 'phase2d_arm_bplusplus_v2.py')

TINY = ['--side-envs', '8', '--side-steps', '4', '--d-model', '32', '--n-blocks', '2', '--hidden', '64',
        '--attn-heads', '2', '--attn-dk', '16', '--use-v4-actor', '--seed', str(_SEED)]


def _np(tree):
    return jax.tree_util.tree_map(lambda x: np.array(x), tree)


def _tree_maxdiff(a, b):
    return max([float(np.abs(np.asarray(x, np.float64) - np.asarray(y, np.float64)).max())
                for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)) if np.size(x)] + [0.0])


_STATES = None


def _states():
    global _STATES
    if _STATES is None:
        _STATES = _random_play_states(n_envs=16, n_steps=60, seed=_SEED + 50)
    return _STATES


def _setup(obs_version='v7', extra=(), tile=True, oc=True, num_envs=8, rollout_len=16, mbs=32):
    flags = TINY + ['--obs-version', obs_version, '--num-envs', str(num_envs), '--rollout-len', str(rollout_len),
                    '--minibatch-size', str(mbs), *extra]
    if tile:
        flags.append('--use-tile-critic')
    if oc:
        flags.append('--use-omniscient-critic')
    args = parse_args(flags)
    fns = build(args)
    n_tc, n_gd = OBS_DIMS[args.obs_version]
    ap = init_actor_v4(jax.random.PRNGKey(_SEED), n_tc, n_gd, 32, 2, 64, 2, 16)
    ocd = {'oc_tile_ch': OC_T, 'oc_glob_dim': OC_G} if oc else {}
    cp = (init_tile_critic(jax.random.PRNGKey(_SEED + 1), 64, 32, **ocd) if tile
          else init_critic(jax.random.PRNGKey(_SEED + 1), 64, **ocd))
    cp['aux_hand'] = init_aux_hand_v2(jax.random.PRNGKey(_SEED + 8), 32)
    gp = init_grp(jax.random.PRNGKey(_SEED + 2))
    return args, fns, ap, cp, gp


def _carry(fns, seed=_SEED):
    return (*fns['init_carry'](jax.random.PRNGKey(seed + 4)), jax.random.PRNGKey(seed + 5),
            jax.random.PRNGKey(seed + 6))


def _opt_states(args, fns, ap, cp):
    ls = {'scale': jnp.asarray(args.loss_scale_init, jnp.float32), 'good': jnp.zeros((), jnp.int32)}
    return fns['opt_a'].init(ap), fns['opt_c'].init(cp), ls


# ======================================================================================================
class Test1Parity(unittest.TestCase):
    def test_bit_identical_extra_slices(self):
        st, sc = _states(), _sc()
        tf, gf = jax.jit(jax.vmap(oo.fast_observe_oracle_v7, in_axes=(0, None)))(st, sc)
        ot, og = jax.jit(jax.vmap(oo.fast_observe_oracle_critic_extra, in_axes=(0, None)))(st, sc)
        self.assertEqual(ot.shape[1:], (34, OC_T))
        self.assertEqual(og.shape[1:], (OC_G,))
        self.assertEqual((ot.dtype, og.dtype), (jnp.float32, jnp.float32))
        self.assertEqual(float(jnp.abs(tf[:, :, 63:] - ot).max()), 0.0)
        self.assertEqual(float(jnp.abs(gf[:, 76:] - og).max()), 0.0)
        # non-vacuous: opponents' hands / live wall / next draws are populated on live states
        live = ~np.asarray(st.terminated)
        self.assertGreater(float(np.asarray(ot)[live].sum()), 0.0)
        self.assertGreater(float(np.asarray(og)[live].sum()), 0.0)
        # explicit seat == current_player is the same computation
        ot2, og2 = jax.jit(jax.vmap(lambda s: oo.fast_observe_oracle_critic_extra(s, None, s.current_player)))(st)
        self.assertEqual(float(jnp.abs(ot2 - ot).max()), 0.0)
        self.assertEqual(float(jnp.abs(og2 - og).max()), 0.0)
        # traj stores oc_tf as float16: every value is a short dyadic fraction -> exact
        np.testing.assert_array_equal(np.asarray(ot.astype(jnp.float16).astype(jnp.float32)), np.asarray(ot))

    def test_does_not_compute_v7_prefix(self):
        st1 = jax.tree_util.tree_map(lambda x: x[0], _states())
        orig = oo.fast_observe_v7
        oo.fast_observe_v7 = None  # any call would raise TypeError
        try:
            ot, og = oo.fast_observe_oracle_critic_extra(st1, _sc())
        finally:
            oo.fast_observe_v7 = orig
        self.assertEqual((ot.shape, og.shape), ((34, OC_T), (OC_G,)))


# ======================================================================================================
class Test2SymmetryInvariance(unittest.TestCase):
    def test_tile_and_mlp_critic_18x_invariant(self):
        st = jax.tree_util.tree_map(lambda x: x[::15][:48], _states())
        B = st.terminated.shape[0]
        sp = jax.vmap(fast_observe_privileged)(st)
        ot, og = jax.vmap(oo.fast_observe_oracle_critic_extra)(st)
        k = jax.random.PRNGKey(_SEED + 20)
        x = jax.random.normal(k, (B, 34, 32), jnp.float32)
        h = jax.random.normal(jax.random.fold_in(k, 1), (B, 64), jnp.float32)
        cpt = init_tile_critic(jax.random.PRNGKey(_SEED + 21), 64, 32, oc_tile_ch=OC_T, oc_glob_dim=OC_G)
        cpm = init_critic(jax.random.PRNGKey(_SEED + 22), 64, oc_tile_ch=OC_T, oc_glob_dim=OC_G)
        f_t = jax.jit(lambda x_, s_, t_: tile_critic_apply(cpt, h, x_, s_, t_, og))
        f_m = jax.jit(lambda s_, t_: critic_apply(cpm, h, s_, t_, og))
        v_t0, v_m0 = f_t(x, sp, ot), f_m(sp, ot)
        for sym in range(NUM_SYM18):
            s_idx = jnp.full((B,), sym, jnp.int32)
            x_s = jnp.take(x, jnp.asarray(SYM18_TILE_INV)[sym], axis=1)  # same relabelling as apply_sym18
            sp_s = jax.vmap(apply_sym18_priv)(sp, s_idx)
            ot_s = jax.vmap(oo.apply_sym18_oc_tf)(ot, s_idx)
            if sym > 0:
                self.assertGreater(float(jnp.abs(ot_s - ot).max()), 0.0)  # the relabelling is not the identity
            self.assertLess(float(jnp.abs(f_t(x_s, sp_s, ot_s) - v_t0).max()), 1e-5, sym)
            # MLP critic: the LEGACY priv1 dense layer over the flattened s_priv is NOT 18x-invariant (pre-existing,
            # it relies on sym18 data augmentation), so only the new oracle path is checked: permuting oc_tf with sp
            # held fixed must leave the value unchanged (mean / max tile pooling is exactly invariant).
            self.assertLess(float(jnp.abs(f_m(sp, ot_s) - v_m0).max()), 1e-5, sym)
            np.testing.assert_allclose(np.asarray(critic_oc_pooled(ot_s, og)), np.asarray(critic_oc_pooled(ot, og)),
                                       rtol=0, atol=1e-6)
        # documents the pre-existing non-invariance of the legacy MLP s_priv input (not introduced by the oc inputs)
        s1 = jnp.full((B,), 1, jnp.int32)
        self.assertGreater(float(jnp.abs(f_m(jax.vmap(apply_sym18_priv)(sp, s1), ot) - v_m0).max()), 1e-4)
        # apply_sym18_oc_tf == fast_mahjax.apply_sym18's tile-axis relabelling
        from fast_mahjax import apply_sym18
        for sym in (1, 7, 17):
            ref = apply_sym18(ot[0], jnp.int32(0), jnp.ones((87,), bool), jnp.int32(sym))[0]
            np.testing.assert_array_equal(np.asarray(oo.apply_sym18_oc_tf(ot[0], jnp.int32(sym))), np.asarray(ref))
        # the oracle inputs actually reach the value (non-vacuous)
        ot_r = jax.random.uniform(jax.random.fold_in(k, 3), ot.shape)
        self.assertGreater(float(jnp.abs(f_t(x, sp, ot_r) - v_t0).max()), 1e-6)
        self.assertGreater(float(jnp.abs(f_m(sp, ot_r) - v_m0).max()), 1e-6)

    def test_oc_required_iff_built(self):
        st = jax.tree_util.tree_map(lambda x: x[:4], _states())
        sp = jax.vmap(fast_observe_privileged)(st)
        h, x = jnp.zeros((4, 64)), jnp.zeros((4, 34, 32))
        ot, og = jax.vmap(oo.fast_observe_oracle_critic_extra)(st)
        with self.assertRaises(AssertionError):
            tile_critic_apply(init_tile_critic(jax.random.PRNGKey(0), 64, 32, oc_tile_ch=OC_T, oc_glob_dim=OC_G),
                              h, x, sp)
        with self.assertRaises(AssertionError):
            tile_critic_apply(init_tile_critic(jax.random.PRNGKey(0), 64, 32), h, x, sp, ot, og)
        with self.assertRaises(AssertionError):
            critic_apply(init_critic(jax.random.PRNGKey(0), 64, oc_tile_ch=OC_T, oc_glob_dim=OC_G), h, sp)
        with self.assertRaises(AssertionError):
            critic_apply(init_critic(jax.random.PRNGKey(0), 64), h, sp, ot, og)


# ======================================================================================================
class Test3ZeroActorLeakage(unittest.TestCase):
    def test_randomised_oc_changes_only_critic_gradients(self):
        for tile in (True, False):
            with self.subTest(tile_critic=tile):
                args, fns, ap, cp, gp = _setup(tile=tile, extra=['--rollout-len', '16'])
                side = fns['init_side'](jax.random.PRNGKey(_SEED + 3))
                _, traj, v4, _ = fns['collect'](ap, cp, gp, side, ap, jnp.asarray(False), jnp.zeros(()), _sc(),
                                                _carry(fns))
                self.assertEqual(traj['oc_tf'].dtype, jnp.float16)
                self.assertEqual(traj['oc_gf'].dtype, jnp.float32)
                flat, adv_f, ret_f, w_f, perms, mkeys, _ = fns['prep_update'](traj, v4, jax.random.PRNGKey(11))
                k = jax.random.PRNGKey(_SEED + 30)
                flat_r = dict(flat)
                flat_r['oc_tf'] = jax.random.uniform(k, flat['oc_tf'].shape).astype(flat['oc_tf'].dtype)
                flat_r['oc_gf'] = jax.random.normal(jax.random.fold_in(k, 1), flat['oc_gf'].shape)
                idx = perms[0, 0]
                valid = jnp.ones(idx.shape, bool)
                c = (jnp.float32(args.ent_coef), jnp.float32(args.call_ent_coef))
                aux0, ga0, gc0 = fns['mb_grads_at'](ap, cp, jnp.float32(1.0), flat, adv_f, ret_f, w_f, idx, valid,
                                                    mkeys[0, 0], *c)
                aux1, ga1, gc1 = fns['mb_grads_at'](ap, cp, jnp.float32(1.0), flat_r, adv_f, ret_f, w_f, idx, valid,
                                                    mkeys[0, 0], *c)
                self.assertEqual(_tree_maxdiff(ga0, ga1), 0.0)  # actor gradient: bit-identical
                for key in ('pg', 'ent', 'vpub_loss', 'aux_def_loss', 'aux_hand_loss', 'approx_kl'):
                    self.assertEqual(float(aux0[key]), float(aux1[key]), key)
                self.assertNotEqual(float(aux0['vpriv_loss']), float(aux1['vpriv_loss']))
                self.assertGreater(_tree_maxdiff(gc0, gc1), 0.0)
                # actor forward (logits / V_pub) on the stored public obs never sees oc
                from phase3_v4_modules import actor_apply_v4
                n_tc, n_gd = OBS_DIMS['v7']
                o = (flat['tf'][:64].astype(jnp.float32)[..., :n_tc], flat['gf'][:64][..., :n_gd],
                     flat['tok'][:64].astype(jnp.float32), flat['tid'][:64].astype(jnp.int32),
                     flat['tv'][:64].astype(jnp.float32))
                lg, vpub, _ = actor_apply_v4(ap, *o)
                self.assertTrue(bool(jnp.isfinite(lg).all() & jnp.isfinite(vpub).all()))
                self.assertNotIn(oo.ORACLE_MARKER_KEY, ap)
                oo.assert_not_oracle_params(ap, 'test')


# ======================================================================================================
class Test4ValuesAllSeatsPerspective(unittest.TestCase):
    def test_seat_p_uses_seat_p_view_of_true_state(self):
        st = jax.tree_util.tree_map(lambda x: x[::9][:96], _states())
        live = ~np.asarray(st.terminated)
        cp_true = np.asarray(st.current_player).astype(int)
        args, fns, ap, cpar, gp = _setup(oc=True, tile=True)
        oc_seats = jax.jit(fns['oc_all_seats'])(st)
        nd_true = np.asarray(jax.vmap(oo.next_drawer_abs)(st))
        hand = np.asarray(st.players.hand).astype(np.float32)
        gc_nd = oo.GC_ORC_NEXT_DRAWER - oo.GC_ORC_OPP_TENPAI
        n_diff_cp = 0
        for p in range(4):
            ot, og = (np.asarray(z) for z in oc_seats[p])
            ref_t, ref_g = jax.vmap(lambda s: oo.fast_observe_oracle_critic_extra(s, None, p))(st)
            np.testing.assert_array_equal(ot, np.asarray(ref_t))
            np.testing.assert_array_equal(og, np.asarray(ref_g))
            # semantics: opponent concealed hands are those of seats p+1, p+2, p+3
            for r in range(3):
                np.testing.assert_array_equal(ot[live][:, :, r], hand[live, (p + 1 + r) % 4] / 4.0)
            # next live drawer one-hot relative to p, taken from the TRUE state
            nd_rel = np.argmax(og[:, gc_nd:gc_nd + 4], axis=-1)
            np.testing.assert_array_equal(nd_rel[live], ((nd_true - p) % 4)[live])
            # for env rows where p is the acting seat, it is exactly the collect-time view
            ot_c, og_c = jax.vmap(oo.fast_observe_oracle_critic_extra)(st)
            is_cp = cp_true == p
            np.testing.assert_array_equal(ot[is_cp], np.asarray(ot_c)[is_cp])
            np.testing.assert_array_equal(og[is_cp], np.asarray(og_c)[is_cp])
            n_diff_cp += int((np.abs(ot - np.asarray(ot_c)).reshape(len(ot), -1).max(-1) > 0)[~is_cp & live].sum())
        self.assertGreater(n_diff_cp, 0)  # not current_player's view
        # observe_as(st, p) would move the next drawer (it swaps in seat p's legal mask) -> must not be used
        n_moved = 0
        for p in range(4):
            stp = jax.vmap(observe_as, in_axes=(0, None))(st, p)
            n_moved += int(((np.asarray(jax.vmap(oo.next_drawer_abs)(stp)) != nd_true) & live).sum())
        self.assertGreater(n_moved, 0)

        # values_all_seats wires seat p's oc into seat p's critic evaluation
        sc = _sc()
        v4 = np.asarray(jax.jit(lambda a, c, s: fns['values_all_seats'](a, c, s, sc))(ap, cpar, st))
        from phase2d_arm_bplusplus_v2 import obs_bundle
        from phase3_v4_modules import actor_trunk_v4
        n_tc, n_gd = OBS_DIMS['v7']
        ocv = jax.vmap(oo.fast_observe_oracle_critic_extra)(st)

        @jax.jit
        def manual(a, c, s, p, use_cp_view):
            stp = jax.vmap(observe_as, in_axes=(0, None))(s, p)
            o = jax.vmap(lambda z: obs_bundle(z, sc, 76))(stp)
            _, _, h, x, _, _ = actor_trunk_v4(a, o[0][..., :n_tc], o[1][..., :n_gd], o[2], o[3], o[4])
            oc_p = jax.vmap(lambda z: oo.fast_observe_oracle_critic_extra(z, None, p))(s)
            oc_use = jax.tree_util.tree_map(lambda u, v: jnp.where(use_cp_view, u, v), ocv, oc_p)
            return tile_critic_apply(c, h, x, jax.vmap(fast_observe_privileged)(stp), *oc_use)

        for p in range(4):
            # fp16 trunk matmuls (_dense16) fuse differently across the two jits -> ~1e-5 noise
            np.testing.assert_allclose(v4[:, p], np.asarray(manual(ap, cpar, st, p, False)), rtol=1e-3, atol=5e-5)
        wrong = np.asarray(manual(ap, cpar, st, 1, True))
        self.assertGreater(float(np.abs(wrong - v4[:, 1])[live & (cp_true != 1)].max()), 1e-3)


# ======================================================================================================
class Test5EndToEnd(unittest.TestCase):
    def _two_iters(self, obs_version, tile, extra):
        args, fns, ap, cp, gp = _setup(obs_version, tile=tile, extra=extra, rollout_len=32, mbs=64)
        aos, cos, ls = _opt_states(args, fns, ap, cp)
        side = fns['init_side'](jax.random.PRNGKey(_SEED + 3))
        carry = _carry(fns)
        oc_key = ('t1', 'fc1') if tile else ('priv1',)
        cp0 = _np(cp)
        for it in range(2):
            carry, traj, v4, cstats = fns['collect'](ap, cp, gp, side, ap, jnp.asarray(False), jnp.zeros(()), _sc(),
                                                     carry)
            self.assertIn('oc_tf', traj)
            self.assertEqual(traj['oc_tf'].shape[2:], (34, OC_T))
            self.assertTrue(bool(jnp.isfinite(v4).all()))
            if it == 0:  # critic gradient reaches the oracle-input rows
                flat, adv_f, ret_f, w_f, orders, mkeys, nstats = fns['prep_update'](traj, v4, jax.random.PRNGKey(17))
                if '--compact-update' in extra:
                    idx = orders[0][:64]
                    valid = jnp.arange(64) < nstats['n_active']
                else:
                    idx, valid = orders[0, 0], jnp.ones((64,), bool)
                _, _, gc = fns['mb_grads_at'](ap, cp, jnp.float32(1.0), flat, adv_f, ret_f, w_f, idx, valid,
                                              mkeys[0, 0], jnp.float32(args.ent_coef),
                                              jnp.float32(args.call_ent_coef))
                if tile:
                    self.assertGreater(float(jnp.abs(gc['t1']['w'][-OC_T:]).max()), 0.0)
                    self.assertGreater(float(jnp.abs(gc['fc1']['w'][-OC_G:]).max()), 0.0)
                else:
                    self.assertGreater(float(jnp.abs(gc['priv1']['w'][-(2 * OC_T + OC_G):]).max()), 0.0)
            ap, cp, aos, cos, ls, us = fns['update'](ap, cp, aos, cos, ls, traj, v4, jax.random.PRNGKey(18 + it),
                                                     jnp.float32(args.ent_coef), jnp.float32(args.call_ent_coef),
                                                     jnp.float32(1.0))
            self.assertEqual(float(us['finite']), 1.0)
            for k_, v_ in us.items():
                self.assertTrue(np.isfinite(float(v_)), k_)
        moved = {k_: float(np.abs(np.asarray(cp[k_]['w']) - cp0[k_]['w']).max()) for k_ in oc_key}
        self.assertTrue(all(v_ > 0.0 for v_ in moved.values()), moved)
        self.assertNotIn(oo.ORACLE_MARKER_KEY, ap)
        return fns

    def test_1_two_iterations_v7_v4actor_tile_compact_noskip(self):
        fns = self._two_iters('v7', True, ['--compact-update', '--no-skip-forced'])
        self.assertTrue(fns['use_omniscient_critic'])

    def test_2_two_iterations_v6_mlp_critic_sym_fix_boundary(self):
        self._two_iters('v6', False, ['--fix-boundary-ood', '--train-call-shanten-guard', 'advance_or_tenpai'])

    def test_3_flag_validation(self):
        with self.assertRaises(ValueError):
            parse_args(['--obs-version', 'v7_oracle', '--use-v4-actor', '--use-omniscient-critic'])
        self.assertFalse(parse_args([]).use_omniscient_critic)
        for ov in ('v5', 'v6', 'v7'):
            self.assertTrue(parse_args(['--obs-version', ov, '--use-v4-actor', '--use-omniscient-critic'])
                            .use_omniscient_critic)

    def test_4_critic_resume_upgrade(self):
        st = jax.tree_util.tree_map(lambda x: x[:32], _states())
        sp = jax.vmap(fast_observe_privileged)(st)
        ot, og = jax.vmap(oo.fast_observe_oracle_critic_extra)(st)
        h = jax.random.normal(jax.random.PRNGKey(1), (32, 64))
        x = jax.random.normal(jax.random.PRNGKey(2), (32, 34, 32))
        # MLP: exact warm start
        old = _np(init_critic(jax.random.PRNGKey(5), 64))
        ref = init_critic(jax.random.PRNGKey(6), 64, oc_tile_ch=OC_T, oc_glob_dim=OC_G)
        up, ok = upgrade_critic_for_oc(old, ref)
        self.assertTrue(ok)
        np.testing.assert_array_equal(np.asarray(critic_apply(up, h, sp, ot, og)), np.asarray(critic_apply(old, h, sp)))
        # tile: shapes match the oc tree; t1 rows exact (zero), ln_c widened
        old_t = _np(init_tile_critic(jax.random.PRNGKey(5), 64, 32))
        ref_t = init_tile_critic(jax.random.PRNGKey(6), 64, 32, oc_tile_ch=OC_T, oc_glob_dim=OC_G)
        up_t, ok_t = upgrade_critic_for_oc(old_t, ref_t)
        self.assertTrue(ok_t)
        for a, b in zip(jax.tree_util.tree_leaves(up_t), jax.tree_util.tree_leaves(ref_t)):
            self.assertEqual(np.shape(a), np.shape(b))
        self.assertTrue(np.isfinite(np.asarray(tile_critic_apply(up_t, h, x, sp, ot, og))).all())
        # already-oc / unrelated trees are left alone; reverse direction is detected
        self.assertFalse(upgrade_critic_for_oc(_np(ref_t), ref_t)[1])
        self.assertTrue(upgrade_critic_for_oc(old_t, _np(ref_t))[1])
        self.assertFalse(upgrade_critic_for_oc(_np(ref_t), old_t)[1])

    def test_5_cli_run_checkpoint_report_and_mortal_loader(self):
        cli = [sys.executable, str(_HERE / 'phase2d_arm_bplusplus_v2.py'), '--num-envs', '8', '--rollout-len', '16',
               '--minibatch-size', '32', '--side-envs', '8', '--side-steps', '4', '--d-model', '32', '--n-blocks', '2',
               '--hidden', '64', '--attn-heads', '2', '--attn-dk', '16', '--use-v4-actor', '--use-tile-critic',
               '--obs-version', 'v7', '--ppo-epochs', '1', '--disable-pfsp', '--compact-update', '--no-skip-forced',
               '--seed', str(_SEED), '--save-every-sec', '0', '--grp-warmup-games', '0', '--eval-seeds', '2',
               '--eval-max-steps', '24', '--eval-seed-base', str(_SEED + 900), '--eval-every-sec', '1e9',
               '--v2-params', '/nonexistent', '--arm-b-params', '/nonexistent', '--anchor-params', '/nonexistent',
               '--arm-bplus-params', '/nonexistent']
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / 'oc_run'
            r = subprocess.run(cli + ['--use-omniscient-critic', '--train-seconds', '3', '--out-dir', str(out)],
                               env=ENV_CPU, capture_output=True, text=True, timeout=1500)
            self.assertEqual(r.returncode, 0, f'{r.stdout[-4000:]}\n{r.stderr[-4000:]}')
            self.assertIn('OMNISCIENT ASYMMETRIC CRITIC enabled (training-only critic sees v7_oracle extra 23 tile + '
                          '26 glob ch; actor remains 100% public)', r.stdout)
            self.assertNotIn('OMNISCIENT ORACLE CHEAT RUN', r.stdout)
            rep = json.loads((out / 'phase2d_arm_bplusplus_v2_report.json').read_text())
            self.assertIs(rep['features']['omniscient_critic'], True)
            self.assertNotIn('IS_ORACLE_CHEAT_MODEL', rep)
            self.assertGreaterEqual(rep['iterations'], 1)
            for row in rep['history']:
                for k_ in ('pg', 'vpriv_loss', 'vpub_loss', 'approx_kl'):
                    self.assertTrue(np.isfinite(row[k_]), k_)
            with open(out / 'actor_params_Bplusplus_v2.pkl', 'rb') as f:
                actor = pickle.load(f)
            with open(out / 'critic_params_Bplusplus_v2.pkl', 'rb') as f:
                critic = pickle.load(f)
            self.assertNotIn(oo.ORACLE_MARKER_KEY, actor)
            oo.assert_not_oracle_params(actor, 'test')
            self.assertFalse(oo.is_oracle_actor_params(actor))
            self.assertEqual(np.shape(critic['t1']['w'])[0], 32 + 7 + OC_T)
            # the public actor is accepted by the libriichi / Mortal bridge
            from eval_vs_mortal_libriichi import MahjaxPolicy
            pol = MahjaxPolicy(str(out / 'actor_params_Bplusplus_v2.pkl'))
            self.assertEqual(pol.obs_version, 'v7')
            # resuming an omniscient-critic run WITHOUT the flag is refused (critic carries oracle-input rows)
            r2 = subprocess.run(cli + ['--train-seconds', '0', '--resume-dir', str(out), '--out-dir',
                                       str(Path(td) / 'bad')], env=ENV_CPU, capture_output=True, text=True,
                                timeout=900)
            self.assertNotEqual(r2.returncode, 0)
            self.assertIn('omniscient-critic', r2.stderr)
            # resuming it WITH the flag works (exact tree match)
            r3 = subprocess.run(cli + ['--use-omniscient-critic', '--train-seconds', '0', '--resume-dir', str(out),
                                       '--out-dir', str(Path(td) / 'ok')], env=ENV_CPU, capture_output=True,
                                text=True, timeout=1500)
            self.assertEqual(r3.returncode, 0, f'{r3.stdout[-3000:]}\n{r3.stderr[-3000:]}')
            self.assertIn('RESUMED from', r3.stdout)


# ======================================================================================================
_DUMP_SNIPPET = r'''
import os, sys, pickle
sys.path.insert(0, os.getcwd())
import jax, jax.numpy as jnp, numpy as np
from phase2d_arm_bplusplus_v2 import build, parse_args, OBS_DIMS, init_aux_hand_v2
from phase3_v4_modules import init_actor_v4, init_tile_critic
from phase2_ab_trainer import init_critic, init_grp
from fast_mahjax import load_shanten_cache_flat
seed = int(sys.argv[2]); tile = sys.argv[3] == '1'
flags = ['--side-envs', '8', '--side-steps', '4', '--d-model', '32', '--n-blocks', '2', '--hidden', '64',
         '--attn-heads', '2', '--attn-dk', '16', '--use-v4-actor', '--seed', str(seed), '--obs-version', 'v7',
         '--num-envs', '8', '--rollout-len', '24', '--minibatch-size', '64', '--compact-update', '--no-skip-forced',
         '--ppo-epochs', '1'] + (['--use-tile-critic'] if tile else [])
args = parse_args(flags)
fns = build(args)
sc = load_shanten_cache_flat()
n_tc, n_gd = OBS_DIMS['v7']
ap = init_actor_v4(jax.random.PRNGKey(seed), n_tc, n_gd, 32, 2, 64, 2, 16)
cp = init_tile_critic(jax.random.PRNGKey(seed + 1), 64, 32) if tile else init_critic(jax.random.PRNGKey(seed + 1), 64)
cp['aux_hand'] = init_aux_hand_v2(jax.random.PRNGKey(seed + 8), 32)
gp = init_grp(jax.random.PRNGKey(seed + 2))
side = fns['init_side'](jax.random.PRNGKey(seed + 3))
carry = (*fns['init_carry'](jax.random.PRNGKey(seed + 4)), jax.random.PRNGKey(seed + 5), jax.random.PRNGKey(seed + 6))
_, traj, v4, stats = fns['collect'](ap, cp, gp, side, ap, jnp.asarray(False), jnp.zeros(()), sc, carry)
traj_np = {k: np.asarray(v) for k, v in traj.items()}
ls = {'scale': jnp.asarray(args.loss_scale_init, jnp.float32), 'good': jnp.zeros((), jnp.int32)}
ap2, cp2, _, _, _, us = fns['update'](ap, cp, fns['opt_a'].init(ap), fns['opt_c'].init(cp), ls, traj, v4,
                                      jax.random.PRNGKey(seed + 7), jnp.float32(args.ent_coef),
                                      jnp.float32(args.call_ent_coef), jnp.float32(1.0))
out = {'traj': traj_np, 'v4': np.asarray(v4), 'stats': {k: float(v) for k, v in stats.items()},
       'ustats': {k: float(v) for k, v in us.items()},
       'ap': jax.tree_util.tree_map(np.asarray, ap2), 'cp': jax.tree_util.tree_map(np.asarray, cp2)}
pickle.dump(out, open(sys.argv[1], 'wb'))
'''


class Test6BackwardCompat(unittest.TestCase):
    def test_flag_off_bit_identical_to_pre_edit(self):
        if not all((PRE_EDIT_DIR / f).exists() for f in PRE_EDIT_FILES):
            self.skipTest(f'pre-edit snapshot {PRE_EDIT_DIR} not available')
        with tempfile.TemporaryDirectory() as td:
            old_dir = Path(td) / 'pre_edit'
            old_dir.mkdir()
            for f in _HERE.glob('*.py'):
                shutil.copy2(f, old_dir / f.name)
            for f in PRE_EDIT_FILES:
                shutil.copy2(PRE_EDIT_DIR / f, old_dir / f)
            snip = Path(td) / 'dump.py'
            snip.write_text(_DUMP_SNIPPET)
            for tile in ('1', '0'):
                with self.subTest(tile_critic=tile):
                    res = []
                    for d in (old_dir, _HERE):
                        o = Path(td) / f'{d.name}_{tile}.pkl'
                        r = subprocess.run([sys.executable, str(snip), str(o), str(_SEED + 70), tile], cwd=str(d),
                                           env={**ENV_CPU, 'PYTHONPATH': str(d)}, capture_output=True, text=True,
                                           timeout=1500)
                        self.assertEqual(r.returncode, 0, r.stderr[-4000:])
                        with open(o, 'rb') as f:
                            res.append(pickle.load(f))
                    old, new = res
                    self.assertEqual(sorted(old['traj']), sorted(new['traj']))  # no oc_* keys when OFF
                    for k_ in old['traj']:
                        np.testing.assert_array_equal(old['traj'][k_], new['traj'][k_], err_msg=k_)
                    np.testing.assert_array_equal(old['v4'], new['v4'])
                    self.assertEqual(old['stats'], new['stats'])
                    self.assertEqual(old['ustats'], new['ustats'])
                    self.assertEqual(_tree_maxdiff(old['ap'], new['ap']), 0.0)
                    self.assertEqual(_tree_maxdiff(old['cp'], new['cp']), 0.0)

    def test_default_trees_unchanged(self):
        """oc dims 0 -> the exact legacy key set / shapes / PRNG draws (old checkpoints load with match_resume_tree)."""
        a = init_tile_critic(jax.random.PRNGKey(3), 64, 32)
        self.assertEqual(sorted(a), ['fc1', 'fc2', 'ln_c', 'ln_t', 'out', 't1', 't2'])
        self.assertEqual(a['t1']['w'].shape, (32 + 7, 128))
        self.assertEqual(a['fc1']['w'].shape, (64 + 256 + 6, 256))
        b = init_critic(jax.random.PRNGKey(3), 64)
        from fast_mahjax import PRIV_DIM
        self.assertEqual(b['priv1']['w'].shape, (PRIV_DIM, 256))


if __name__ == '__main__':
    unittest.main(verbosity=2)
