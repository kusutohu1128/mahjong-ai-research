"""CPU tests for the Consumer-GPU Level-2 Speedup Pack (phase2d_arm_bplusplus_v2.py / phase3_v4_modules.py).

  #1 river_attention static rel-bias factorisation (always on; no flag)
       - the static (34, 35, 26) one-hot reproduces fast_mahjax.rel_ids_for_tokens exactly (incl. tok_tile_id = -1);
       - forward vs a frozen copy of the legacy (B, 34, N, 26) one-hot implementation: max |diff| == 0.0 for
         compute_dtype F16 (the default = every existing caller), BF16 and F32; gradients w.r.t. rel_bias (reduction
         order differs -> allclose), the q / k / v / o weights and both inputs; padding tokens (tid = -1, also VALID
         no-tile tokens such as riichi declarations) and all-invalid turn-0 rows (output exactly 0, finite grads);
       - exact 18x equivariance of the attention output (max |diff| == 0.0);
       - the legacy fallback (non-standard relation vocabulary) and the jaxpr no longer holding a (B, 34, N, 26) array.
  #2 actor_trunk_v4(act_dtype=...) / --v4-act-dtype
       - act_dtype None / float32 / 'f32' is bit-identical to the legacy call; bf16 / f16 run on the SAME parameter
         trees (v6net obs-v6 actor, v7-obs actor, a --warm-start-v6-to-v7 upgraded tree) with close logits / V_pub /
         aux_def outputs, f32 outputs / gradients, finite gradients;
       - 18x equivariance: the half-precision paths are as exact as the legacy F32 path: V_pub, h, x, z_ten and
         z_deal are exactly 0.0; the logits inherit the legacy f32 row-order rounding of mean(p_deal) in the
         defensive tile gate (1.2e-7 for the legacy path itself on CPU, 6e-8 for bf16 / f16);
       - CLI validation of the flag.
  #3 --static-anchor-slice
       - code assignment: anchor slice = last B_anc envs (all code 1), non-anchor envs never code 1, duplicate groups
         aligned, marginal fractions of every opponent type match the configured ones (B=512, 200k groups);
       - edge cases B_anc == 0 and B_anc == B_opp, non-duplicate rounding, flag validation;
       - in-process 2-iteration collect + update (duplicate_train, anchor_frac 0.2, self_def_frac 0.2, B = 32 and
         B = 16) incl. opp_live = True: shapes, telemetry keys, no NaN, the snapshot trunk and anchor_fn traced ONLY on
         their own slice sizes, final carry codes respect the slices;
       - CLI 2-iteration smoke (B = 32, --static-anchor-slice + --v4-act-dtype bf16) -> finite losses, report flags.

Run: JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python -m unittest \
         test_level2_optimizations -v
Smoke-test seeds 7,300,000 .. 7,300,999: outside every docs/SEED_LEDGER.md range (train 2026120x / 2026121x,
holdouts 2e6 / 3e6, dev 1e6 / 1.1e6 / 1.2e6, ladders 7e7 / 9e7) and the other test files' ranges (7.1e6 / 7.2e6).
"""
from __future__ import annotations

import json
import math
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

import fast_mahjax as fm  # noqa: E402
import phase3_v4_modules as v4m  # noqa: E402
from fast_mahjax import load_shanten_cache_flat  # noqa: E402
from phase2_ab_trainer import F16, F32, _dense16, init_grp  # noqa: E402
from phase2d_arm_bplusplus_v2 import (OBS_DIMS, _OH_REL_34x35_26, _REL_34x35_NP, build, init_aux_hand_v2,  # noqa: E402
                                      init_river_attn, parse_args, policy_fn_for, river_attention)
from phase3_v4_modules import (actor_trunk_v4, init_actor_v4, init_tile_critic,  # noqa: E402
                               upgrade_v4_actor_v6_to_v7)

_SEED = 7_300_000
_SC = None
BF16 = jnp.bfloat16


def _sc():
    global _SC
    if _SC is None:
        _SC = load_shanten_cache_flat()
    return _SC


def _maxdiff(a, b):
    return float(jnp.max(jnp.abs(jnp.asarray(a, F32) - jnp.asarray(b, F32))))


def _perturb(tree, seed, scale=0.05):
    leaves, td = jax.tree_util.tree_flatten(tree)
    ks = jax.random.split(jax.random.PRNGKey(seed), len(leaves))
    return jax.tree_util.tree_unflatten(td, [x + scale * jax.random.normal(k, x.shape, x.dtype)
                                             for x, k in zip(leaves, ks)])


def _river_inputs(seed, B=6, n_tc=63):
    """Rows: 0 = all-invalid (turn 0), 1 = 3 tokens, 2 = 25 tokens incl. valid no-tile tokens (riichi
    declarations), 3 = full 96, 4 = full 96 all no-tile, 5 = 40 tokens with tile ids at the 0 / 33 edges."""
    N = fm.RIVER_TOKENS
    ks = jax.random.split(jax.random.PRNGKey(seed), 4)
    tf = jax.random.uniform(ks[0], (B, 34, n_tc))
    tok = jax.random.uniform(ks[1], (B, N, fm.RIVER_TOK_DIM))
    n_valid = jnp.array([0, 3, 25, 96, 96, 40])[:B]
    tv = (jnp.arange(N)[None] < n_valid[:, None]).astype(F32)
    tid = jax.random.randint(ks[2], (B, N), 0, 34)
    tid = tid.at[2, jnp.array([1, 7, 13])].set(-1)  # valid tokens without a tile (riichi declaration)
    tid = tid.at[4].set(-1)
    tid = tid.at[5, :20].set(0).at[5, 20:40].set(33)
    tid = jnp.where(tv > 0, tid, -1).astype(jnp.int32)  # padding
    return tf, tok, tid, tv


def legacy_river_attention(p, tile_feat, tok_feat, tok_tile_id, tok_valid, compute_dtype=F16):
    """Frozen copy of the pre-Level-2 river_attention (per-sample (B, 34, N, 26) one-hot rel bias). With
    compute_dtype F16 this is byte-for-byte the legacy function; BF16 / F32 only change the projection / attention
    matmul operand dtype exactly like the new compute_dtype argument does."""
    def dense(pp, x):
        return jnp.matmul(x.astype(compute_dtype), pp['w'].astype(compute_dtype), preferred_element_type=F32) + pp['b']
    if compute_dtype == F16:
        dense = _dense16  # noqa: F811
    B, NT = tile_feat.shape[0], tile_feat.shape[1]
    N = tok_feat.shape[1]
    H = p['rel_bias'].shape[0]
    HD = p['q']['w'].shape[1]
    dk = HD // H
    q = dense(p['q'], tile_feat).reshape(B, NT, H, dk)
    k = dense(p['k'], tok_feat).reshape(B, N, H, dk)
    v = dense(p['v'], tok_feat).reshape(B, N, H, dk)
    s = jnp.einsum('bqhd,bkhd->bhqk', q.astype(compute_dtype), k.astype(compute_dtype),
                   preferred_element_type=F32) / math.sqrt(dk)
    rel = fm.rel_ids_for_tokens(tok_tile_id)
    oh_rel = jax.nn.one_hot(rel, p['rel_bias'].shape[1], dtype=F32)
    s = s + jnp.einsum('bqnr,hr->bhqn', oh_rel, p['rel_bias'])
    valid = tok_valid > 0.5
    s = jnp.where(valid[:, None, None, :], s, -1e9)
    w = jax.nn.softmax(s, axis=-1) * valid[:, None, None, :]
    o = jnp.einsum('bhqk,bkhd->bqhd', w.astype(compute_dtype), v.astype(compute_dtype),
                   preferred_element_type=F32).reshape(B, NT, HD)
    o = dense(p['o'], o)
    return jnp.where(valid.any(-1)[:, None, None], o, 0.0)


# ------------------------------------------------------------------------------------------------------------------
class TestRiverAttentionFactorised(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = init_river_attn(jax.random.PRNGKey(_SEED), 63, 4, 16)
        cls.p['rel_bias'] = 0.7 * jax.random.normal(jax.random.PRNGKey(_SEED + 1), cls.p['rel_bias'].shape)
        cls.p = _perturb(cls.p, _SEED + 2, 0.02)
        cls.inp = _river_inputs(_SEED + 3)

    def test_1_static_table_matches_rel_ids_for_tokens(self):
        self.assertEqual(_OH_REL_34x35_26.shape, (34, 35, 26))
        self.assertEqual(_OH_REL_34x35_26.dtype, np.float32)
        np.testing.assert_array_equal(_OH_REL_34x35_26.sum(-1), 1.0)
        np.testing.assert_array_equal(_OH_REL_34x35_26.argmax(-1), _REL_34x35_NP)
        np.testing.assert_array_equal(_REL_34x35_NP[:, :34], fm.REL_TABLE_NP)
        np.testing.assert_array_equal(_REL_34x35_NP[:, 34], fm.REL_PAD)
        tid = jnp.asarray(np.r_[-1, 0, 5, 33, -1, 17, 26, 27, 30, 31, 33, -1].reshape(2, 6), jnp.int32)
        idx = np.where(np.asarray(tid) >= 0, np.clip(np.asarray(tid), 0, 33), 34)
        want = np.asarray(fm.rel_ids_for_tokens(tid))  # (2, 34, 6)
        got = np.moveaxis(_REL_34x35_NP[:, idx], 0, 1)  # (2, 34, 6)
        np.testing.assert_array_equal(got, want)

    def test_2_forward_parity_exact(self):
        tf, tok, tid, tv = self.inp
        for cd in (F16, BF16, F32):
            new = jax.jit(lambda *a: river_attention(*a, compute_dtype=cd))(self.p, tf, tok, tid, tv)
            old = jax.jit(lambda *a: legacy_river_attention(*a, compute_dtype=cd))(self.p, tf, tok, tid, tv)
            self.assertEqual(new.dtype, jnp.float32)
            d = _maxdiff(new, old)
            print(f'\n[T1] forward compute_dtype={jnp.dtype(cd).name}: max|new - legacy| = {d:.3e}', flush=True)
            self.assertEqual(d, 0.0, jnp.dtype(cd).name)
            self.assertEqual(float(jnp.abs(new[0]).max()), 0.0)  # all-invalid turn-0 row -> exactly 0
            self.assertTrue(bool(jnp.isfinite(new).all()))
        # default argument == legacy (every existing caller)
        d = _maxdiff(jax.jit(river_attention)(self.p, tf, tok, tid, tv),
                     jax.jit(legacy_river_attention)(self.p, tf, tok, tid, tv))
        self.assertEqual(d, 0.0)

    def test_3_gradient_parity(self):
        tf, tok, tid, tv = self.inp
        cot = jax.random.normal(jax.random.PRNGKey(_SEED + 4), (tf.shape[0], 34, 64))

        def loss(fn, cd):
            return lambda p, a, b: (fn(p, a, b, tid, tv, compute_dtype=cd) * cot).sum()

        for cd in (F16, BF16, F32):
            g_new = jax.jit(jax.grad(loss(river_attention, cd), argnums=(0, 1, 2)))(self.p, tf, tok)
            g_old = jax.jit(jax.grad(loss(legacy_river_attention, cd), argnums=(0, 1, 2)))(self.p, tf, tok)
            rb_new, rb_old = g_new[0]['rel_bias'], g_old[0]['rel_bias']
            self.assertGreater(float(jnp.abs(rb_old).max()), 1e-3)
            np.testing.assert_allclose(np.asarray(rb_new), np.asarray(rb_old), rtol=1e-5, atol=1e-5 *
                                       float(jnp.abs(rb_old).max()))
            worst = {'rel_bias': _maxdiff(rb_new, rb_old)}
            for nm in ('q', 'k', 'v', 'o'):
                for leaf in ('w', 'b'):
                    worst[f'{nm}.{leaf}'] = _maxdiff(g_new[0][nm][leaf], g_old[0][nm][leaf])
            worst['tile_feat'] = _maxdiff(g_new[1], g_old[1])
            worst['tok_feat'] = _maxdiff(g_new[2], g_old[2])
            print(f'[T1] grads compute_dtype={jnp.dtype(cd).name}: ' + ' '.join(f'{k}={v:.1e}' for k, v in worst.items()),
                  flush=True)
            for k, v in worst.items():
                if k == 'rel_bias':
                    continue
                # s and therefore dL/ds are identical; only the rel_bias reduction order differs
                scale = max(float(jnp.abs(g_old[0][k.split('.')[0]][k.split('.')[1]]).max()) if '.' in k else
                            float(jnp.abs(g_old[1 if k == 'tile_feat' else 2]).max()), 1e-30)
                self.assertLessEqual(v, 1e-6 * scale, k)
            for g in jax.tree_util.tree_leaves(g_new):
                self.assertTrue(bool(jnp.isfinite(g).all()))
            # the all-invalid row has exactly zero input gradients
            self.assertEqual(float(jnp.abs(g_new[1][0]).max()), 0.0)
            self.assertEqual(float(jnp.abs(g_new[2][0]).max()), 0.0)

    def test_4_exact_18x_equivariance(self):
        tf, tok, tid, tv = self.inp
        for cd in (F16, BF16, F32):
            fn = jax.jit(lambda *a: river_attention(*a, compute_dtype=cd))
            base = fn(self.p, tf, tok, tid, tv)
            worst = 0.0
            for s in range(fm.NUM_SYM18):
                ti = jnp.asarray(fm.SYM18_TILE_INV[s])
                out = fn(self.p, jnp.take(tf, ti, axis=1), tok, fm.sym18_tok_tile_id(tid, s), tv)
                worst = max(worst, _maxdiff(out, jnp.take(base, ti, axis=1)))
            print(f'[T1] 18x equivariance compute_dtype={jnp.dtype(cd).name}: max|diff| = {worst:.3e}', flush=True)
            self.assertEqual(worst, 0.0)
        # sanity: a non-group relabelling (swap 1m <-> 2m) is detected
        bad = jnp.asarray(np.r_[1, 0, 2:34])
        tid_bad = jnp.where(tid >= 0, jnp.take(bad, jnp.maximum(tid, 0)), -1)
        out = river_attention(self.p, jnp.take(tf, bad, axis=1), tok, tid_bad, tv)
        self.assertGreater(_maxdiff(out, jnp.take(river_attention(self.p, tf, tok, tid, tv), bad, axis=1)), 1e-4)

    def test_5_fallback_and_memory(self):
        tf, tok, tid, tv = self.inp
        p27 = dict(self.p)
        p27['rel_bias'] = jnp.concatenate([self.p['rel_bias'], jnp.ones((4, 1), F32)], axis=1)  # 27 ids -> legacy path
        self.assertEqual(_maxdiff(river_attention(p27, tf, tok, tid, tv), legacy_river_attention(p27, tf, tok, tid, tv)),
                         0.0)

        def biggest_rel_onehot(fn):
            jaxpr = jax.make_jaxpr(lambda p, a, b: jax.grad(lambda pp: fn(pp, a, b, tid, tv).sum())(p))(self.p, tf, tok)
            shapes = []

            def walk(jp):
                for eq in jp.eqns:
                    for v in eq.outvars:
                        shapes.append(tuple(getattr(v.aval, 'shape', ())))
                    for pv in eq.params.values():
                        for sub in (pv if isinstance(pv, (list, tuple)) else (pv,)):
                            if hasattr(sub, 'eqns'):
                                walk(sub)
                            elif hasattr(getattr(sub, 'jaxpr', None), 'eqns'):
                                walk(sub.jaxpr)
            walk(jaxpr.jaxpr)
            return shapes
        B, N = tf.shape[0], tok.shape[1]
        new_shapes = biggest_rel_onehot(river_attention)
        old_shapes = biggest_rel_onehot(legacy_river_attention)
        self.assertIn((B, 34, N, 26), old_shapes)
        self.assertNotIn((B, 34, N, 26), new_shapes)
        self.assertIn((B, N, 35), new_shapes)
        mb_old = 2048 * 34 * N * 26 * 4 / 2 ** 20
        mb_new = 2048 * N * 35 * 4 / 2 ** 20
        print(f'[T1] rel-bias one-hot at B=2048: legacy (B,34,N,26) f32 {mb_old:.1f} MiB -> (B,N,35) f32 '
              f'{mb_new:.1f} MiB ({mb_old / mb_new:.1f}x smaller)', flush=True)


# ------------------------------------------------------------------------------------------------------------------
class TestV4ActDtype(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        n_tc7, n_gd7 = OBS_DIMS['v7']
        n_tc6, n_gd6 = OBS_DIMS['v6']
        cls.dims = {'v7': (n_tc7, n_gd7), 'v6': (n_tc6, n_gd6)}
        cls.p7 = _perturb(init_actor_v4(jax.random.PRNGKey(_SEED + 10), n_tc7, n_gd7, 32, 2, 64, 2, 16), _SEED + 11)
        cls.p6 = _perturb(init_actor_v4(jax.random.PRNGKey(_SEED + 12), n_tc6, n_gd6, 32, 2, 64, 2, 16), _SEED + 13)
        ref7 = init_actor_v4(jax.random.PRNGKey(_SEED + 14), n_tc7, n_gd7, 32, 2, 64, 2, 16)
        cls.p_ws = jax.tree_util.tree_map(jnp.asarray, upgrade_v4_actor_v6_to_v7(cls.p6, ref7))
        cls.inputs = {}
        for v, (n_tc, n_gd) in cls.dims.items():
            tf, tok, tid, tv = _river_inputs(_SEED + 15, n_tc=n_tc)
            gf = jax.random.normal(jax.random.PRNGKey(_SEED + 16), (tf.shape[0], n_gd))
            cls.inputs[v] = (tf, gf, tok, tid, tv)
        cls.fns = {k: jax.jit(lambda par, *o, _k=k: actor_trunk_v4(par, *o, act_dtype=_k))
                   for k in (None, BF16, F16)}

    def _cases(self):
        return (('v7 actor', self.p7, self.inputs['v7']), ('v6net actor (obs v6)', self.p6, self.inputs['v6']),
                ('warm-start v6->v7 tree', self.p_ws, self.inputs['v7']))

    def test_1_legacy_bit_identical(self):
        for nm, par, o in self._cases():
            ref = jax.jit(lambda pp, *oo: actor_trunk_v4(pp, *oo))(par, *o)  # positional legacy call
            for alias in (None, jnp.float32, 'f32'):
                out = jax.jit(lambda pp, *oo, _a=alias: actor_trunk_v4(pp, *oo, act_dtype=_a))(par, *o)
                for a, b in zip(out, ref):
                    self.assertEqual(a.dtype, b.dtype)
                    self.assertTrue(bool(jnp.array_equal(a, b)), (nm, alias))
            lg, v, h = jax.jit(lambda pp, *oo: v4m.actor_apply_v4(pp, *oo, act_dtype=None))(par, *o)
            self.assertTrue(bool(jnp.array_equal(lg, ref[0])) and bool(jnp.array_equal(v, ref[1])))

    def test_2_half_precision_close_and_f32_outputs(self):
        tol = {BF16: 0.05, F16: 0.01}
        names = ('logits', 'v_pub', 'h', 'x', 'z_ten', 'z_deal')
        for nm, par, o in self._cases():
            ref = self.fns[None](par, *o)
            for dt in (BF16, F16):
                out = self.fns[dt](par, *o)
                diffs = {}
                for k, a, b in zip(names, out, ref):
                    self.assertEqual(a.dtype, jnp.float32, (nm, k))
                    self.assertEqual(a.shape, b.shape)
                    self.assertTrue(bool(jnp.isfinite(a).all()), (nm, k))
                    diffs[k] = _maxdiff(a, b)
                print(f'\n[T2] {nm} act={jnp.dtype(dt).name}: max|diff vs f32| ' +
                      ' '.join(f'{k}={v:.2e}' for k, v in diffs.items()), flush=True)
                for k in ('logits', 'v_pub', 'z_ten', 'z_deal'):
                    self.assertLess(diffs[k], tol[dt], (nm, jnp.dtype(dt).name, k))
                lg, v, h = v4m.actor_apply_v4(par, *(z[1] for z in o), act_dtype=dt)  # unbatched path
                self.assertEqual(lg.shape, (87,))
                self.assertTrue(bool(jnp.isfinite(lg).all()))

    def test_3_finite_f32_gradients(self):
        for nm, par, o in self._cases():
            cot = jax.random.normal(jax.random.PRNGKey(_SEED + 17), (o[0].shape[0], 87))

            def loss(pp, dt):
                lg, v, h, x, zt, zd = actor_trunk_v4(pp, *o, act_dtype=dt)
                return (lg * cot).sum() + jnp.square(v).sum() + jnp.square(zt).sum() + zd.sum() + x.mean()

            g_ref = jax.jit(jax.grad(lambda pp: loss(pp, None)))(par)
            for dt in (BF16, F16):
                g = jax.jit(jax.grad(lambda pp, _d=dt: loss(pp, _d)))(par)
                self.assertEqual(jax.tree_util.tree_structure(g), jax.tree_util.tree_structure(par))
                rel = []
                g_scale = max(float(jnp.abs(b).max()) for b in jax.tree_util.tree_leaves(g_ref))
                for (path, a), b, pl in zip(jax.tree_util.tree_flatten_with_path(g)[0],
                                            jax.tree_util.tree_leaves(g_ref), jax.tree_util.tree_leaves(par)):
                    self.assertEqual(a.dtype, pl.dtype)
                    self.assertEqual(a.shape, pl.shape)
                    self.assertTrue(bool(jnp.isfinite(a).all()), nm)
                    if jax.tree_util.keystr(path) == "['river_attn']['k']['b']":
                        # mathematically zero (a shared key bias shifts every score of a query by the same q.b ->
                        # softmax-invariant); both runs hold pure roundoff there, so only check it stays negligible
                        self.assertLess(float(jnp.abs(a).max()), 1e-2 * g_scale)
                        continue
                    nb = float(jnp.linalg.norm(b))
                    if nb > 1e-6:
                        rel.append(float(jnp.linalg.norm(a - b)) / nb)
                worst = max(rel)
                print(f'[T2] {nm} act={jnp.dtype(dt).name}: grads finite, max per-leaf rel. L2 diff vs f32 = '
                      f'{worst:.2e}', flush=True)
                self.assertLess(worst, 0.2 if dt == BF16 else 0.05)

    def test_4_18x_equivariance(self):
        names = ('logits', 'v_pub', 'h', 'x', 'z_ten', 'z_deal')
        par, o = self.p7, self.inputs['v7']
        tf, gf, tok, tid, tv = o
        res = {}
        for dt in (None, BF16, F16):
            fn = self.fns[dt]
            base = fn(par, *o)
            worst = dict.fromkeys(names, 0.0)
            for s in range(fm.NUM_SYM18):
                ti = jnp.asarray(fm.SYM18_TILE_INV[s])
                out = fn(par, jnp.take(tf, ti, axis=1), gf, tok, fm.sym18_tok_tile_id(tid, s), tv)
                want = (jnp.take(base[0], jnp.asarray(fm.SYM18_ACTION_INV[s]), axis=1), base[1], base[2],
                        jnp.take(base[3], ti, axis=1), base[4], jnp.take(base[5], ti, axis=1))
                for k, a, b in zip(names, out, want):
                    worst[k] = max(worst[k], _maxdiff(a, b))
            res[dt] = worst
            print(f'[T2] 18x equivariance act={"f32 (legacy)" if dt is None else jnp.dtype(dt).name}: ' +
                  ' '.join(f'{k}={v:.1e}' for k, v in worst.items()), flush=True)
        for dt in (BF16, F16):
            for k in ('v_pub', 'h', 'x', 'z_ten', 'z_deal'):
                self.assertEqual(res[dt][k], 0.0, (jnp.dtype(dt).name, k))
            # logits: the legacy f32 mean(p_deal) row-order rounding in the defensive gate (not a half-precision
            # effect: the legacy F32 path shows the same ~1e-7)
            self.assertLessEqual(res[dt]['logits'], max(4.0 * res[None]['logits'], 1e-6), jnp.dtype(dt).name)
        self.assertLess(res[None]['logits'], 1e-6)

    def test_5_cli_validation(self):
        base = ['--obs-version', 'v7', '--num-envs', '8', '--rollout-len', '8', '--minibatch-size', '32']
        a = parse_args(base + ['--use-v4-actor', '--v4-act-dtype', 'bf16'])
        self.assertEqual(a.v4_act_dtype, 'bf16')
        self.assertEqual(parse_args(base + ['--use-v4-actor']).v4_act_dtype, 'f32')
        with self.assertRaises(ValueError):
            parse_args(base + ['--v4-act-dtype', 'f16'])  # no --use-v4-actor
        with self.assertRaises(ValueError):
            parse_args(base + ['--use-v4-actor', '--use-v6-moe', '--v4-act-dtype', 'bf16'])
        with self.assertRaises(SystemExit):
            parse_args(base + ['--use-v4-actor', '--v4-act-dtype', 'fp8'])
        with self.assertRaises(ValueError):
            v4m.resolve_act_dtype(jnp.int8)


# ------------------------------------------------------------------------------------------------------------------
COMMON = ['--side-envs', '8', '--side-steps', '4', '--d-model', '32', '--hidden', '64', '--attn-heads', '2',
          '--attn-dk', '16', '--use-tile-critic', '--use-v4-actor', '--n-blocks', '2', '--obs-version', 'v7',
          '--seed', str(_SEED)]


def _anchor_params():
    n_tc, n_gd = OBS_DIMS['v7']
    return _perturb(init_actor_v4(jax.random.PRNGKey(_SEED + 30), n_tc, n_gd, 32, 2, 64, 2, 16), _SEED + 31)


def _setup_static(num_envs, extra=(), anchor_frac=0.2, self_def_frac=0.2, rollout_len=8, mbs=64, anchor_fn=None):
    args = parse_args(COMMON + ['--num-envs', str(num_envs), '--rollout-len', str(rollout_len),
                                '--minibatch-size', str(mbs), '--anchor-frac', str(anchor_frac),
                                '--self-def-frac', str(self_def_frac), *extra])
    anc_p = _anchor_params()
    if anchor_fn is None:
        anchor_fn, _ = policy_fn_for(anc_p)
    args.anchor_fn = anchor_fn
    return args, anc_p


class TestStaticAnchorSlice(unittest.TestCase):
    # ---------------------------------------------------------------- code assignment (cheap, no collect compile)
    def _codes(self, fns, n_keys, seed):
        keys = jax.random.split(jax.random.PRNGKey(seed), n_keys)
        return np.asarray(jax.vmap(fns['sample_anchor'])(keys))  # (n_keys, B)

    def test_1_code_assignment_and_marginals(self):
        af, sd = 0.2, 0.2
        for dup in (True, False):
            extra = ['--static-anchor-slice'] + ([] if dup else ['--disable-duplicate-train'])
            args, _ = _setup_static(512, extra, anchor_frac=af, self_def_frac=sd)
            fns = build(args)
            B, B_self, B_opp, B_anc = 512, fns['B_self'], fns['B_opp'], fns['B_anc']
            self.assertTrue(fns['use_static_anchor_slice'])
            self.assertEqual(B_opp, 256)
            self.assertEqual(B_anc, 52 if dup else 51)  # round(12.8) * 4 / round(51.2)
            self.assertEqual(fns['B_opp_non'], B_opp - B_anc)
            codes = self._codes(fns, 4000, _SEED + 40)
            self.assertTrue((codes[:, :B_self] == 0).all())
            self.assertTrue((codes[:, B - B_anc:] == 1).all())
            non = codes[:, B_self:B - B_anc]
            self.assertFalse((non == 1).any())
            self.assertTrue(set(np.unique(non)) <= {0, 3})
            if dup:
                g = codes[:, B_self:].reshape(codes.shape[0], -1, 4)
                self.assertTrue((g == g[..., :1]).all())  # 4-env duplicate groups share one code
            opp = codes[:, B_self:]
            fr = {c: float((opp == c).mean()) for c in (0, 1, 3)}
            # marginal over the PFSP half: anchor = B_anc / B_opp (rounding), others rescaled by 1 / (1 - af)
            exp = {1: B_anc / B_opp, 3: (1 - B_anc / B_opp) * sd / (1 - af)}
            exp[0] = 1 - exp[1] - exp[3]
            print(f'\n[T3] dup={dup} B_anc={B_anc}/{B_opp}: marginal fractions ' +
                  ' '.join(f'code{c}={fr[c]:.4f} (exp {exp[c]:.4f}, cfg {cfg:.2f})'
                           for c, cfg in ((1, af), (3, sd), (0, 1 - af - sd))), flush=True)
            self.assertEqual(fr[1], exp[1])
            for c in (0, 3):
                self.assertLess(abs(fr[c] - exp[c]), 0.006, c)
                self.assertLess(abs(fr[c] - {0: 1 - af - sd, 3: sd}[c]), 0.01, c)  # ~ the configured fraction
            # legacy (flag off) marginal for comparison: same configured fractions in expectation
            args_l, _ = _setup_static(512, [] if dup else ['--disable-duplicate-train'], anchor_frac=af,
                                      self_def_frac=sd)
            fns_l = build(args_l)
            self.assertFalse(fns_l['use_static_anchor_slice'])
            self.assertEqual(fns_l['B_anc'], 0)
            cl = self._codes(fns_l, 4000, _SEED + 41)[:, B_self:]
            for c, cfg in ((1, af), (3, sd), (0, 1 - af - sd)):
                self.assertLess(abs(float((cl == c).mean()) - cfg), 0.01)

    def test_2_edge_cases_and_validation(self):
        # B_anc == 0: B_opp = 8, round(8 * 0.2 / 4) = 0 -> no env plays the anchor, all non-anchor codes
        args, _ = _setup_static(16, ['--static-anchor-slice'])
        fns = build(args)
        self.assertEqual((fns['B_opp'], fns['B_anc'], fns['B_opp_non']), (8, 0, 8))
        codes = self._codes(fns, 500, _SEED + 42)
        self.assertFalse((codes == 1).any())
        # B_anc == B_opp: anchor_frac 1.0 -> every PFSP env plays the anchor
        args, _ = _setup_static(16, ['--static-anchor-slice'], anchor_frac=1.0, self_def_frac=0.0)
        fns = build(args)
        self.assertEqual((fns['B_opp'], fns['B_anc'], fns['B_opp_non']), (8, 8, 0))
        codes = self._codes(fns, 50, _SEED + 43)
        self.assertTrue((codes[:, 8:] == 1).all() and (codes[:, :8] == 0).all())
        # pool codes (duplicate resets) follow the same slices
        side = fns['init_side'](jax.random.PRNGKey(_SEED + 44))
        _, _, pool_anc, _ = fns['make_pool'](side, jax.random.PRNGKey(_SEED + 45))
        pool_anc = np.asarray(pool_anc).reshape(-1, 16)
        self.assertTrue((pool_anc[:, 8:] == 1).all() and (pool_anc[:, :8] == 0).all())
        # without an anchor checkpoint the flag is a no-op
        args = parse_args(COMMON + ['--num-envs', '16', '--rollout-len', '8', '--minibatch-size', '64',
                                    '--static-anchor-slice'])
        fns = build(args)
        self.assertFalse(fns['use_static_anchor_slice'])
        with self.assertRaises(ValueError):
            parse_args(COMMON + ['--static-anchor-slice', '--anchor-frac', '0'])

    # ---------------------------------------------------------------- end-to-end collect + update (in process)
    def _run(self, num_envs, iters=2, extra=(), anchor_frac=0.2, self_def_frac=0.2, opp_live_seq=(False, True)):
        traced = {'anchor': set(), 'trunk': set()}
        anc_fn0, _ = policy_fn_for(_anchor_params())

        def anchor_fn(p, o):
            traced['anchor'].add(int(o[0].shape[0]))
            return anc_fn0(p, o)
        orig = v4m.actor_trunk_v4

        def trunk_spy(p, tf, *a, **kw):
            traced['trunk'].add(int(tf.shape[0]))
            return orig(p, tf, *a, **kw)
        args, anc_p = _setup_static(num_envs, ['--static-anchor-slice', *extra], anchor_frac=anchor_frac,
                                    self_def_frac=self_def_frac, anchor_fn=anchor_fn)
        v4m.actor_trunk_v4 = trunk_spy  # build() imports actor_trunk_v4 from the module at build time
        try:
            fns = build(args)
        finally:
            v4m.actor_trunk_v4 = orig
        B, B_self, B_anc, B_non = num_envs, fns['B_self'], fns['B_anc'], fns['B_opp_non']
        n_tc, n_gd = OBS_DIMS['v7']
        ap = init_actor_v4(jax.random.PRNGKey(_SEED + 50), n_tc, n_gd, 32, 2, 64, 2, 16)
        cp = init_tile_critic(jax.random.PRNGKey(_SEED + 51), 64, 32)
        cp['aux_hand'] = init_aux_hand_v2(jax.random.PRNGKey(_SEED + 52), 32)
        gp = init_grp(jax.random.PRNGKey(_SEED + 53))
        side = fns['init_side'](jax.random.PRNGKey(_SEED + 54))
        carry = (*fns['init_carry'](jax.random.PRNGKey(_SEED + 55)), jax.random.PRNGKey(_SEED + 56),
                 jax.random.PRNGKey(_SEED + 57))
        aos, cos = fns['opt_a'].init(ap), fns['opt_c'].init(cp)
        ls = {'scale': jnp.asarray(args.loss_scale_init, F32), 'good': jnp.zeros((), jnp.int32)}
        T = args.rollout_len
        all_stats = []
        for it in range(iters):
            opp_live = jnp.asarray(opp_live_seq[it % len(opp_live_seq)])
            carry, traj, v4_last, cstats = fns['collect'](ap, cp, gp, side, ap, opp_live, anc_p, _sc(), carry)
            for k in ('tf', 'gf', 'mask', 'a', 'logp', 'val', 'r4', 'done', 'lrn'):
                self.assertEqual(traj[k].shape[:2], (T, B), k)
            self.assertEqual(v4_last.shape, (B, 4))
            for k, v in traj.items():
                if jnp.issubdtype(v.dtype, jnp.floating):
                    self.assertTrue(bool(jnp.isfinite(v.astype(F32)).all()), k)
            for k in ('episodes', 'learner_frac', 'opp_r_sum', 'opp_eps', 'anchor_r_sum', 'anchor_eps',
                      'anchor_learner_frac', 'anc5_calls', 'anc5_nonadv_calls', 'lrn_calls'):
                self.assertIn(k, cstats)
                self.assertTrue(np.isfinite(float(cstats[k])), k)
            anc = np.asarray(carry[3])
            self.assertTrue((anc[:B_self] == 0).all())
            self.assertTrue((anc[B - B_anc:] == 1).all())
            self.assertFalse((anc[B_self:B - B_anc] == 1).any())
            ap, cp, aos, cos, ls, ustats = fns['update'](ap, cp, aos, cos, ls, traj, v4_last,
                                                         jax.random.PRNGKey(_SEED + 60 + it), jnp.float32(args.ent_coef),
                                                         jnp.float32(args.call_ent_coef), jnp.float32(1.0))
            for k in ('pg', 'ent', 'approx_kl', 'vpub_loss', 'vpriv_loss', 'aux_def_loss'):
                self.assertTrue(np.isfinite(float(ustats[k])), (it, k))
            for g in jax.tree_util.tree_leaves(ap):
                self.assertTrue(bool(jnp.isfinite(g).all()))
            all_stats.append({k: float(v) for k, v in cstats.items()})
        return fns, traced, all_stats

    def test_3_e2e_collect_update_B32(self):
        fns, traced, stats = self._run(32)
        B_self, B_anc, B_non = fns['B_self'], fns['B_anc'], fns['B_opp_non']
        self.assertEqual((fns['B_opp'], B_anc, B_non), (16, 4, 12))
        print(f'\n[T3] B=32 static slice: traced anchor_fn batch sizes {sorted(traced["anchor"])}, actor trunk batch '
              f'sizes {sorted(traced["trunk"])}; stats it0/it1 anchor_eps='
              f'{[s["anchor_eps"] for s in stats]} opp_eps={[s["opp_eps"] for s in stats]}', flush=True)
        self.assertEqual(traced['anchor'], {B_anc})  # anchor_fn only on the anchor slice
        self.assertIn(B_non, traced['trunk'])  # snapshot trunk only on the non-anchor slice
        self.assertNotIn(fns['B_opp'], traced['trunk'])  # ... never on the full PFSP half

    def test_4_e2e_edges_B16(self):
        # B_anc == 0 (anchor never traced) and B_anc == B_opp (snapshot trunk never traced on the PFSP half)
        fns, traced, _ = self._run(16, iters=1, opp_live_seq=(True,))
        self.assertEqual((fns['B_anc'], fns['B_opp_non']), (0, 8))
        self.assertEqual(traced['anchor'], set())
        fns, traced, _ = self._run(16, iters=1, anchor_frac=1.0, self_def_frac=0.0, opp_live_seq=(False,))
        self.assertEqual((fns['B_anc'], fns['B_opp_non']), (8, 0))
        self.assertEqual(traced['anchor'], {8})
        self.assertNotIn(8, traced['trunk'])

    # ---------------------------------------------------------------- CLI smoke
    def test_5_cli_smoke_static_slice_bf16(self):
        env = dict(os.environ, JAX_PLATFORMS='cpu', CUDA_VISIBLE_DEVICES='')
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / 'out'
            anc_path = Path(td) / 'anchor.pkl'
            with open(anc_path, 'wb') as fh:
                pickle.dump(jax.tree_util.tree_map(np.asarray, _anchor_params()), fh)
            cmd = [sys.executable, str(_HERE / 'phase2d_arm_bplusplus_v2.py'),
                   '--obs-version', 'v7', '--use-v4-actor', '--use-tile-critic', '--v4-act-dtype', 'bf16',
                   '--static-anchor-slice', '--anchor-params', str(anc_path), '--anchor-frac', '0.2',
                   '--self-def-frac', '0.2', '--side-every', '4',
                   '--d-model', '32', '--n-blocks', '2', '--hidden', '64', '--attn-heads', '2', '--attn-dk', '16',
                   '--num-envs', '32', '--rollout-len', '8', '--minibatch-size', '64', '--ppo-epochs', '2',
                   '--side-envs', '8', '--side-steps', '4', '--grp-warmup-games', '0', '--log-every', '1',
                   '--train-seconds', '1e9', '--max-iters', '2', '--eval-every-sec', '1e9', '--save-every-sec', '0',
                   '--eval-seeds', '2', '--eval-max-steps', '32', '--eval-seed-base', str(_SEED + 900),
                   '--seed', str(_SEED + 1), '--v2-params', '/nonexistent', '--out-dir', str(out)]
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=3600, cwd=str(_HERE))
            self.assertEqual(r.returncode, 0, f'CLI failed:\n{r.stdout[-4000:]}\n{r.stderr[-4000:]}')
            self.assertIn('static slice B_anc=4/16', r.stdout)
            rep = json.loads((out / 'phase2d_arm_bplusplus_v2_report.json').read_text())
            self.assertEqual(rep['iterations'], 2)
            self.assertTrue(rep['args']['static_anchor_slice'])
            self.assertEqual(rep['args']['v4_act_dtype'], 'bf16')
            self.assertEqual(rep['features']['v4_act_dtype'], 'bf16')
            self.assertTrue(rep['features']['anchor']['static_slice'])
            self.assertEqual(rep['features']['anchor']['B_anc'], 4)
            for row in rep['history']:
                self.assertEqual(row['finite'], 1.0, row['iter'])
                for k in ('pg', 'ent', 'approx_kl', 'vpub_loss', 'vpriv_loss', 'aux_def_loss', 'clipfrac'):
                    self.assertTrue(np.isfinite(row[k]), (row['iter'], k, row[k]))
            with open(out / 'actor_params_Bplusplus_v2.pkl', 'rb') as fh:
                tree = pickle.load(fh)
            leaves = [np.asarray(x) for x in jax.tree_util.tree_leaves(tree)]
            self.assertTrue(all(x.dtype == np.float32 and np.isfinite(x).all() for x in leaves))  # params stay f32
            print('\n[T3] CLI 2 iters OK (--static-anchor-slice --v4-act-dtype bf16): ' + ' | '.join(
                f"it{row['iter']} pg={row['pg']:+.4f} ent={row['ent']:.3f} kl={row['approx_kl']:.5f}"
                for row in rep['history']), flush=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
