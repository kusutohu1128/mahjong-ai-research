"""CPU equivalence tests for the 2026-12-13 Phase B systems optimisations of phase2d_arm_bplusplus_v2.py.

  #4 --fused-update      : one jitted lax.scan over the n_mb minibatches of an epoch (params / optimizer states as
                           carry, donated) instead of n_mb separate dispatches.
                           - post-update actor / critic params, optimizer states, loss scale and stats are compared
                             with the legacy per-minibatch loop, with --compact-update OFF and ON, with --target-kl
                             off and with an early halt after epoch 1.
  #5 --compact-river-tok : traj stores the river tokens as a lossless (96, 3) uint8 packing instead of (96, 31) f16
                           feat + int8 tile id + bool valid; _mb_grads unpacks it right before the actor trunk.
                           - unpack(pack(state)) == fast_observe_river_tokens(state) with max |diff| == 0.0 on real
                             random-play / riichi-heavy states (empty rivers, riichi, tsumogiri / tedashi, calls, late
                             South rounds) and on synthetic > 96-event histories (truncation, ordinals up to 199);
                           - a real collect stores the packing; everything else in traj is bit-identical and the
                             unpacked tokens equal the legacy f16 / int8 / bool storage exactly;
                           - post-update params / stats equal the legacy run (v7 actor + --compact-update, v4 actor
                             legacy minibatches, sym18 ON), also combined with --fused-update.
  smoke                  : 2-iteration CLI run with every perf flag on (v7 obs, v4 actor, tile critic) -> finite losses,
                           checkpoint saved and loadable.

Run: JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python -m unittest \
         test_phase_b_optimizations -v
Smoke-test seeds 7,200,000 .. 7,200,999: outside every docs/SEED_LEDGER.md range (train 2026120x / 2026121x,
holdouts 2e6 / 3e6, dev 1e6 / 1.1e6 / 1.2e6, ladders 7e7 / 9e7).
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

import jax
import jax.numpy as jnp
import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import fast_mahjax as fm  # noqa: E402
from fast_mahjax import load_shanten_cache_flat  # noqa: E402
from phase2_ab_trainer import init_grp  # noqa: E402
from phase2d_arm_bplusplus_v2 import OBS_DIMS, build, init_aux_hand_v2, parse_args  # noqa: E402
from phase3_v4_modules import init_actor_v4, init_tile_critic  # noqa: E402
from phase4_v7_modules import init_actor_v7, set_init_bias_v7  # noqa: E402
from test_perf_optimizations import _forced_node_states, _random_play_states  # noqa: E402

_SEED = 7_200_000
_SC = None


def _sc():
    global _SC
    if _SC is None:
        _SC = load_shanten_cache_flat()
    return _SC


def _np(tree):
    return jax.tree_util.tree_map(lambda x: np.array(x), tree)


def _copy(tree):
    return jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), tree)


COMMON = ['--side-envs', '8', '--side-steps', '4', '--d-model', '32', '--hidden', '64', '--attn-heads', '2',
          '--attn-dk', '16', '--use-tile-critic', '--seed', str(_SEED)]
ACTOR_ARGS = {'v7': ['--use-v7-actor', '--v7-n-blocks', '2', '--v7-ffn-dim', '48', '--v7-compute-dtype', 'f32'],
              'v4': ['--use-v4-actor', '--n-blocks', '2']}


def _setup(actor, extra=(), num_envs=8, rollout_len=16, mbs=32):
    args = parse_args(COMMON + ACTOR_ARGS[actor] + ['--obs-version', 'v7', '--num-envs', str(num_envs),
                                                    '--rollout-len', str(rollout_len), '--minibatch-size', str(mbs),
                                                    *extra])
    fns = build(args)
    n_tc, n_gd = OBS_DIMS[args.obs_version]
    if actor == 'v7':
        ap = set_init_bias_v7(init_actor_v7(jax.random.PRNGKey(_SEED), n_tc, n_gd, 32, 2, 48, 64, 2, 16),
                              pass_bias=1.5, riichi_bias=0.8)
    else:
        ap = init_actor_v4(jax.random.PRNGKey(_SEED), n_tc, n_gd, 32, 2, 64, 2, 16)
    cp = init_tile_critic(jax.random.PRNGKey(_SEED + 1), 64, 32)
    cp['aux_hand'] = init_aux_hand_v2(jax.random.PRNGKey(_SEED + 8), 32)
    gp = init_grp(jax.random.PRNGKey(_SEED + 2))
    return args, fns, ap, cp, gp


def _collect(fns, ap, cp, gp, seed=_SEED):
    side = fns['init_side'](jax.random.PRNGKey(seed + 3))
    carry = (*fns['init_carry'](jax.random.PRNGKey(seed + 4)), jax.random.PRNGKey(seed + 5),
             jax.random.PRNGKey(seed + 6))
    return fns['collect'](ap, cp, gp, side, ap, jnp.asarray(False), jnp.zeros((), jnp.float32), _sc(), carry)


def _update(args, fns, ap, cp, traj, v4, key_seed=_SEED + 12):
    ls = {'scale': jnp.asarray(args.loss_scale_init, jnp.float32), 'good': jnp.zeros((), jnp.int32)}
    ap_c, cp_c = _copy(ap), _copy(cp)
    aos, cos = fns['opt_a'].init(ap_c), fns['opt_c'].init(cp_c)
    out = fns['update'](ap_c, cp_c, aos, cos, ls, traj, v4, jax.random.PRNGKey(key_seed),
                        jnp.float32(args.ent_coef), jnp.float32(args.call_ent_coef), jnp.float32(1.0))
    return _np(out)


def _cmp(a, b):
    """-> (max |a - b| over every leaf, all leaves bit-identical); the trees must have the same structure."""
    la, ta = jax.tree_util.tree_flatten(a)
    lb, tb = jax.tree_util.tree_flatten(b)
    assert ta == tb, (ta, tb)
    md, same = 0.0, True
    for x, y in zip(la, lb):
        x, y = np.asarray(x), np.asarray(y)
        assert x.shape == y.shape and x.dtype == y.dtype, (x.shape, y.shape, x.dtype, y.dtype)
        if x.size:
            md = max(md, float(np.max(np.abs(x.astype(np.float64) - y.astype(np.float64)))))
        same &= bool(np.array_equal(x, y, equal_nan=True))
    return md, same


def _update_parts(out):
    ap, cp, aos, cos, ls, stats = out
    return {'actor': ap, 'critic': cp, 'opt_states': (aos, cos), 'loss_scale': ls, 'stats': stats}


# ------------------------------------------------------------------------------------------------------------------
class TestFusedUpdate(unittest.TestCase):
    def test_1_fused_update_parity(self):
        for compact in (False, True):
            extra = ['--ppo-epochs', '3'] + (['--compact-update'] if compact else [])
            args_l, fns_l, ap, cp, gp = _setup('v7', extra)
            args_f, fns_f, _, _, _ = _setup('v7', extra + ['--fused-update'])
            self.assertTrue(fns_f['use_fused_update'] and not fns_l['use_fused_update'])
            self.assertEqual(fns_l['n_mb'], 4)
            _, traj, v4, _ = _collect(fns_l, ap, cp, gp)
            for tkl in (0.0, 1e-12):
                with self.subTest(compact=compact, target_kl=tkl):
                    args_l.target_kl = args_f.target_kl = tkl  # read by update() at call time
                    out_l = _update_parts(_update(args_l, fns_l, ap, cp, traj, v4))
                    out_f = _update_parts(_update(args_f, fns_f, ap, cp, traj, v4))
                    self.assertEqual(set(out_l['stats']), set(out_f['stats']))
                    exp_ep = 3.0 if tkl == 0.0 else 1.0
                    for o in (out_l, out_f):
                        self.assertEqual(float(o['stats']['epochs_run']), exp_ep)
                        self.assertEqual(float(o['stats']['kl_halted']), 0.0 if tkl == 0.0 else 1.0)
                        self.assertEqual(float(o['stats']['finite']), 1.0)
                    msg = []
                    for part in out_l:
                        md, same = _cmp(out_l[part], out_f[part])
                        msg.append(f'{part}: max|diff|={md:.3g}{" (bit-identical)" if same else ""}')
                        self.assertLess(md, 1e-5, part)
                    moved, _ = _cmp(out_f['actor'], _np(ap))
                    self.assertGreater(moved, 0.0)
                    print(f'\n[fused] compact={compact} target_kl={tkl} epochs={exp_ep:.0f} n_mb=4: '
                          + '; '.join(msg), flush=True)


# ------------------------------------------------------------------------------------------------------------------
def _synthetic_states(st0, rng, lengths):
    """Real state ``st0`` with its action_history replaced by random event mixes of the given lengths (discards with
    tsumogiri 0/1 incl. red tiles, riichi of every seat, open calls, closed / added kans, PASS-like non-events;
    a full-length history is all discards)."""
    from mahjax.common.action import Action
    L = st0.round_state.action_history.shape[1]
    out = []
    for n in lengths:
        ah = np.full((3, L), -1, np.int64)
        for i in range(n):
            u, p = rng.random(), int(rng.integers(0, 4))
            if n == L or u < 0.70:  # a full 200-entry history is all discards -> ordinals 0 .. 199
                ah[:, i] = (p, int(rng.integers(0, 37)), int(rng.integers(0, 2)))
            elif u < 0.78:
                ah[:, i] = (p, int(Action.RIICHI), -1)
            elif u < 0.88:
                ah[:, i] = (p, int(rng.integers(int(Action.PON), int(Action.CHI_R_RED) + 1)), -1)
            elif u < 0.95:
                ah[:, i] = (p, int(rng.integers(37, 71)), -1)
            else:
                ah[:, i] = (p, int(rng.choice([int(Action.PASS), int(Action.TSUMO), int(Action.RON)])), -1)
        out.append(st0.replace(round_state=st0.round_state.replace(
            action_history=jnp.asarray(ah, st0.round_state.action_history.dtype))))
    return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *out)


class TestCompactRiverTok(unittest.TestCase):
    def test_2_compact_river_tok_bit_identical(self):
        rnd = _random_play_states(n_envs=16, n_steps=320, seed=_SEED + 50)  # half games, several kyoku per env
        frc = _forced_node_states(40, seed=_SEED + 60)  # riichi-heavy (post-riichi tsumogiri)
        st0 = jax.tree_util.tree_map(lambda x: x[5], rnd)
        rng = np.random.default_rng(_SEED + 70)
        lengths = [0, 1, 50, 95, 96, 97, 120, 150, 199, 200] + list(rng.integers(0, 201, size=22))
        syn = _synthetic_states(st0, rng, lengths)
        obs_fn = jax.jit(jax.vmap(fm.fast_observe_river_tokens))
        pack_fn = jax.jit(jax.vmap(fm.pack_river_tokens))
        unpack_fn = jax.jit(fm.unpack_river_tokens)
        tot = {}
        for name, sts in (('random_play', rnd), ('riichi_forced', frc), ('synthetic_long', syn)):
            ref = obs_fn(sts)
            pk = pack_fn(sts)
            self.assertEqual(pk.dtype, jnp.uint8)
            self.assertEqual(pk.shape[1:], (fm.RIVER_TOKENS, fm.RIVER_TOK_PACK_DIM))
            # the trainer packs the already computed bundle: pack(state) == pack_feats(observe(state))
            self.assertTrue(np.array_equal(np.asarray(pk), np.asarray(jax.jit(fm.pack_river_token_feats)(*ref))))
            got = unpack_fn(pk)
            for r, g, nm in zip(ref, got, ('feat', 'tile_id', 'valid')):
                r, g = np.asarray(r), np.asarray(g)
                self.assertEqual((r.dtype, r.shape), (g.dtype, g.shape), nm)
                md = float(np.max(np.abs(r.astype(np.float64) - g.astype(np.float64))))
                self.assertEqual(md, 0.0, f'{name}/{nm}')
                self.assertTrue(np.array_equal(r, g), f'{name}/{nm} not bit-identical')
            # trainer storage dtypes (f16 feat) also agree bit-exactly
            self.assertTrue(np.array_equal(np.asarray(ref[0].astype(jnp.float16)),
                                           np.asarray(got[0].astype(jnp.float16))))
            f, v = np.asarray(ref[0]), np.asarray(ref[2])
            nv = v.sum(-1)
            kinds = (f[..., 4:7] * v[..., None]).sum((0, 1))
            disc = (f[..., 4] * v)
            tot[name] = {'states': int(v.shape[0]), 'empty': int((nv == 0).sum()), 'full96': int((nv == 96).sum()),
                         'riichi_tok': int(kinds[1]), 'call_tok': int(kinds[2]),
                         'tsumogiri': int((disc * f[..., 7]).sum()), 'tedashi': int((disc * (1 - f[..., 7])).sum()),
                         'after_riichi_tok': int((f[..., 26:29].max(-1) * v).sum()),
                         'max_ordinal': int(np.asarray(pk)[..., 2].max())}
        n_all = sum(t['states'] for t in tot.values())
        self.assertGreaterEqual(n_all, 64)
        for k in ('empty', 'riichi_tok', 'call_tok', 'tsumogiri', 'tedashi', 'after_riichi_tok'):
            self.assertGreater(sum(t[k] for t in tot.values()), 0, k)
        self.assertGreater(tot['synthetic_long']['full96'], 0)
        self.assertEqual(tot['synthetic_long']['max_ordinal'], 199)
        late = int((np.asarray(obs_fn(rnd)[2]).sum(-1) >= 60).sum())  # late kyoku: >= 60 public events so far
        self.assertGreater(late, 0)
        south = int((np.asarray(rnd.round_state.round) >= 4).sum())  # informative only
        print(f'\n[tok] {n_all} states, max|unpack(pack) - observe| = 0.0 (bit-identical, f32 and f16); '
              f'late-kyoku (>=60 events) real states={late}, South-round states={south}; ' + json.dumps(tot), flush=True)

    def _collect_pair(self, actor, extra):
        args_off, fns_off, ap, cp, gp = _setup(actor, extra)
        args_on, fns_on, _, _, _ = _setup(actor, extra + ['--compact-river-tok'])
        self.assertTrue(fns_on['use_compact_river_tok'] and not fns_off['use_compact_river_tok'])
        c_off, traj_off, v4_off, st_off = _collect(fns_off, ap, cp, gp)
        c_on, traj_on, v4_on, st_on = _collect(fns_on, ap, cp, gp)
        # collect: identical rollout; only the token storage differs, and the packing is lossless
        self.assertEqual(set(traj_off) - set(traj_on), {'tok', 'tid', 'tv'})
        self.assertEqual(set(traj_on) - set(traj_off), {'tok_p'})
        for k in traj_on:
            if k != 'tok_p':
                self.assertEqual(_cmp(traj_off[k], traj_on[k]), (0.0, True), k)
        self.assertEqual(_cmp((v4_off, st_off, c_off), (v4_on, st_on, c_on))[1], True)
        self.assertEqual(traj_on['tok_p'].dtype, jnp.uint8)
        f, t, v = jax.jit(fm.unpack_river_tokens)(traj_on['tok_p'])
        self.assertTrue(np.array_equal(np.asarray(f.astype(jnp.float16)), np.asarray(traj_off['tok'])))
        self.assertTrue(np.array_equal(np.asarray(t.astype(jnp.int8)), np.asarray(traj_off['tid'])))
        self.assertTrue(np.array_equal(np.asarray(v > 0.5), np.asarray(traj_off['tv'])))
        b_off = sum(traj_off[k].nbytes for k in ('tok', 'tid', 'tv'))
        b_on = traj_on['tok_p'].nbytes
        self.assertGreater(float(traj_off['tv'].sum()), 0.0)
        return (args_off, fns_off, args_on, fns_on, ap, cp, traj_off, v4_off, traj_on, v4_on, b_off, b_on)

    def test_3_compact_river_tok_update_parity(self):
        for actor, extra, fused_too in (('v7', ['--ppo-epochs', '2', '--compact-update'], True),
                                        ('v4', ['--ppo-epochs', '2'], True)):
            with self.subTest(actor=actor, extra=extra):
                (args_off, fns_off, args_on, fns_on, ap, cp, traj_off, v4_off, traj_on, v4_on, b_off,
                 b_on) = self._collect_pair(actor, extra)
                out_off = _update_parts(_update(args_off, fns_off, ap, cp, traj_off, v4_off))
                runs = [('compact-river-tok', _update_parts(_update(args_on, fns_on, ap, cp, traj_on, v4_on)))]
                if fused_too:
                    args_x, fns_x, _, _, _ = _setup(actor, extra + ['--compact-river-tok', '--fused-update'])
                    runs.append(('compact-river-tok+fused-update',
                                 _update_parts(_update(args_x, fns_x, ap, cp, traj_on, v4_on))))
                for nm, out_on in runs:
                    msg = []
                    for part in out_off:
                        md, same = _cmp(out_off[part], out_on[part])
                        msg.append(f'{part}: max|diff|={md:.3g}{" (bit-identical)" if same else ""}')
                        self.assertLess(md, 1e-6, f'{nm}/{part}')
                    self.assertEqual(float(out_on['stats']['finite']), 1.0)
                    print(f'\n[tok-update] actor={actor} {" ".join(extra)} sym18=on [{nm}] vs legacy: '
                          + '; '.join(msg), flush=True)
                print(f'[tok-bytes] traj tok storage {b_off} B -> {b_on} B ({b_off / b_on:.2f}x) for '
                      f'{traj_on["tok_p"].shape[0] * traj_on["tok_p"].shape[1]} rows', flush=True)


# ------------------------------------------------------------------------------------------------------------------
class TestAllCombinedSmoke(unittest.TestCase):
    def test_4_all_combined_smoke(self):
        env = dict(os.environ, JAX_PLATFORMS='cpu', CUDA_VISIBLE_DEVICES='')
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            cmd = [sys.executable, str(_HERE / 'phase2d_arm_bplusplus_v2.py'),
                   '--obs-version', 'v7', '--use-v4-actor', '--use-tile-critic', '--compact-update', '--no-skip-forced',
                   '--fused-update', '--compact-river-tok', '--side-every', '4',
                   '--d-model', '32', '--n-blocks', '2', '--hidden', '64', '--attn-heads', '2', '--attn-dk', '16',
                   '--num-envs', '16', '--rollout-len', '8', '--minibatch-size', '64', '--ppo-epochs', '2',
                   '--side-envs', '8', '--side-steps', '4', '--grp-warmup-games', '0', '--log-every', '1',
                   '--train-seconds', '1e9', '--max-iters', '2', '--eval-every-sec', '1e9', '--save-every-sec', '0',
                   '--eval-seeds', '2', '--eval-max-steps', '32', '--eval-seed-base', str(_SEED + 900),
                   '--seed', str(_SEED + 1), '--v2-params', '/nonexistent', '--out-dir', str(out)]
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=3600, cwd=str(_HERE))
            self.assertEqual(r.returncode, 0, f'CLI failed:\n{r.stdout[-4000:]}\n{r.stderr[-4000:]}')
            rep = json.loads((out / 'phase2d_arm_bplusplus_v2_report.json').read_text())
            self.assertEqual(rep['iterations'], 2)
            for k in ('fused_update', 'compact_river_tok', 'compact_update', 'no_skip_forced', 'use_v4_actor'):
                self.assertTrue(rep['args'][k], k)
            self.assertEqual(rep['args']['side_every'], 4)
            self.assertIn('uint8 (96, 3)', rep['features']['traj_tok_storage'])
            self.assertEqual(len(rep['history']), 2)
            for row in rep['history']:
                self.assertEqual(row['finite'], 1.0, row['iter'])
                for k in ('pg', 'ent', 'approx_kl', 'vpub_loss', 'vpriv_loss', 'aux_def_loss', 'clipfrac'):
                    self.assertTrue(np.isfinite(row[k]), (row['iter'], k, row[k]))
            for fn in ('actor_params_Bplusplus_v2.pkl', 'critic_params_Bplusplus_v2.pkl'):
                with open(out / fn, 'rb') as fh:
                    tree = pickle.load(fh)
                leaves = [np.asarray(x) for x in jax.tree_util.tree_leaves(tree)]
                self.assertTrue(leaves and all(np.isfinite(x).all() for x in leaves if x.dtype.kind == 'f'), fn)
            print('\n[smoke] CLI 2 iters OK: ' + ' | '.join(
                f"it{row['iter']} pg={row['pg']:+.4f} ent={row['ent']:.3f} kl={row['approx_kl']:.5f} "
                f"vpub={row['vpub_loss']:.4f} vpriv={row['vpriv_loss']:.4f}" for row in rep['history'])
                + f"; compile={rep['compile_sec_excluded']}s; checkpoint saved + loadable", flush=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
