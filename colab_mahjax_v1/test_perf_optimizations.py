"""CPU equivalence tests for the 2026-12-07 compute-efficiency optimisations of phase2d_arm_bplusplus_v2.py.

  #1 --compact-update   : PPO minibatches gather only w > 0 rows into a static capacity (w = 0 padding).
                          - minibatch loss / gradients == the uncompacted minibatch holding the same active rows;
                          - full update() with one minibatch == legacy update() (stats + parameters);
                          - start / count are traced: no recompilation across different active counts;
                          - every active row is used exactly once per epoch, exactly n_mb optimizer steps.
  #2 --no-skip-forced   : forced one-legal-action nodes are ordinary scan steps with GAE pass-through.
                          - per_player_gae on a trajectory with inserted pass-through rows is BIT-identical, on the
                            real rows, to the legacy GAE of the folded trajectory (gamma < 1, dones on forced rows,
                            --fix-boundary-ood on/off); forced rows get keep = False, adv = 0;
                          - real collect: forced rows have exactly one legal action, the stored action is it, they are
                            never learner decisions (lrn / w / call telemetry), and collect -> update is finite.
  #3 call_shanten dedup : obs_bundle_with_cs == obs_bundle + call_shanten_table (0.0 diff) for v6 / v7 / v7_oracle;
                          guard masks + non-advancing telemetry from the reused table are bit-identical; a whole
                          guarded collect (traj + stats) is bit-identical with --disable-cs-dedup.
Both obs v7 (Tile-Transformer v7 actor) and v7_oracle are exercised.

Run: JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= /tmp/mjtrain-venv/bin/python -m unittest test_perf_optimizations -v
"""
from __future__ import annotations

import functools
import os
import sys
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
from call_shanten import call_shanten_table, guard_blocked_from_table  # noqa: E402
from fast_mahjax import FAST_GLOB_DIM_V6, FAST_GLOB_DIM_V7, load_shanten_cache_flat  # noqa: E402
from phase2_ab_trainer import init_grp  # noqa: E402
from phase2d_arm_bplusplus_v2 import (OBS_DIMS, build, init_aux_hand_v2, obs_bundle,  # noqa: E402
                                      obs_bundle_with_cs, parse_args)
from phase3_v4_modules import init_tile_critic  # noqa: E402
from phase4_v7_modules import init_actor_v7, set_init_bias_v7  # noqa: E402

FAST_GLOB_DIM_ORACLE = oo.FAST_GLOB_DIM_ORACLE
# Smoke-test seeds: none of them is in a docs/SEED_LEDGER.md range (train 2026120x / 2027..., holdouts 2e6 / 3e6).
_SEED = 7_100_000

_SC = None


def _sc():
    global _SC
    if _SC is None:
        _SC = load_shanten_cache_flat()
    return _SC


def _np(tree):
    return jax.tree_util.tree_map(lambda x: np.array(x), tree)


TINY = ['--side-envs', '8', '--side-steps', '4', '--d-model', '32', '--v7-n-blocks', '2', '--v7-ffn-dim', '48',
        '--hidden', '64', '--attn-heads', '2', '--attn-dk', '16', '--use-v7-actor', '--use-tile-critic',
        '--v7-compute-dtype', 'f32', '--seed', str(_SEED)]


def _setup(obs_version, extra=(), num_envs=8, rollout_len=16, mbs=32, riichi_bias=0.8):
    args = parse_args(TINY + ['--obs-version', obs_version, '--num-envs', str(num_envs), '--rollout-len',
                              str(rollout_len), '--minibatch-size', str(mbs), *extra])
    fns = build(args)
    n_tc, n_gd = OBS_DIMS[args.obs_version]
    ap = set_init_bias_v7(init_actor_v7(jax.random.PRNGKey(_SEED), n_tc, n_gd, 32, 2, 48, 64, 2, 16),
                          pass_bias=1.5, riichi_bias=riichi_bias)
    if obs_version == oo.ORACLE_OBS_VERSION:
        ap[oo.ORACLE_MARKER_KEY] = jnp.zeros((0,), jnp.float32)
    cp = init_tile_critic(jax.random.PRNGKey(_SEED + 1), 64, 32)
    cp['aux_hand'] = init_aux_hand_v2(jax.random.PRNGKey(_SEED + 8), 32)
    gp = init_grp(jax.random.PRNGKey(_SEED + 2))
    return args, fns, ap, cp, gp


def _collect(args, fns, ap, cp, gp, opp_live=False, seed=_SEED):
    side = fns['init_side'](jax.random.PRNGKey(seed + 3))
    carry = (*fns['init_carry'](jax.random.PRNGKey(seed + 4)), jax.random.PRNGKey(seed + 5),
             jax.random.PRNGKey(seed + 6))
    return fns['collect'](ap, cp, gp, side, ap, jnp.asarray(opp_live), jnp.zeros((), jnp.float32), _sc(), carry)


def _opt_states(args, fns, ap, cp):
    ls = {'scale': jnp.asarray(args.loss_scale_init, jnp.float32), 'good': jnp.zeros((), jnp.int32)}
    return fns['opt_a'].init(ap), fns['opt_c'].init(cp), ls


def _random_play_states(n_envs=24, n_steps=60, seed=_SEED + 50):
    """Batch of (n_envs * n_steps) red_4p half-game states from uniformly random legal play (call nodes included)."""
    import mahjax
    env = mahjax.make('red_4p', round_mode='half', order_points=[0, 0, 0, 0])
    k = jax.random.PRNGKey(seed)
    st = jax.vmap(env.init)(jax.random.split(k, n_envs))

    def body(st, kk):
        ka, ks = jax.random.split(kk)
        lg = jnp.where(st.legal_action_mask, 0.0, -1e9)
        a = jax.random.categorical(ka, lg)
        st_n = jax.vmap(env.step)(st, a, jax.random.split(ks, n_envs))
        fresh = jax.vmap(env.init)(jax.random.split(jax.random.fold_in(kk, 1), n_envs))
        st_n = jax.tree_util.tree_map(
            lambda f, s: jnp.where(st_n.terminated.reshape((-1,) + (1,) * (s.ndim - 1)), f, s), fresh, st_n)
        return st_n, st

    _, sts = jax.jit(lambda s: jax.lax.scan(body, s, jax.random.split(jax.random.fold_in(k, 2), n_steps)))(st)
    return jax.tree_util.tree_map(lambda x: x.reshape((n_envs * n_steps,) + x.shape[2:]), sts)


def _forced_node_states(n, n_envs=32, n_steps=300, seed=_SEED + 60):
    """``n`` single-round states that ARE forced nodes (exactly one legal action, mostly post-riichi tsumogiri),
    harvested from shanten-greedy play that always declares riichi (forced nodes are ~0.9 % of such play and ~0.03 % of
    uniform random play, so a short test rollout from fresh deals would contain none)."""
    import mahjax
    from mahjax.common.action import Action
    from mahjax_ppo_v1 import shanten_greedy_action
    env = mahjax.make('red_4p', round_mode='single', order_points=[0, 0, 0, 0])
    st = jax.vmap(env.init)(jax.random.split(jax.random.PRNGKey(seed), n_envs))

    def body(st, kk):
        m = st.legal_action_mask
        a = jax.vmap(shanten_greedy_action)(jax.vmap(env.observe)(st), m)
        a = jnp.where(m[:, Action.RIICHI], Action.RIICHI, a)
        st_n = jax.vmap(env.step)(st, a, jax.random.split(kk, n_envs))
        fresh = jax.vmap(env.init)(jax.random.split(jax.random.fold_in(kk, 1), n_envs))
        st_n = jax.tree_util.tree_map(
            lambda f, s: jnp.where(st_n.terminated.reshape((-1,) + (1,) * (s.ndim - 1)), f, s), fresh, st_n)
        return st_n, st

    _, sts = jax.jit(lambda s: jax.lax.scan(body, s, jax.random.split(jax.random.fold_in(jax.random.PRNGKey(seed), 2),
                                                                      n_steps)))(st)
    flat = jax.tree_util.tree_map(lambda x: x.reshape((n_envs * n_steps,) + x.shape[2:]), sts)
    forced = np.flatnonzero(np.asarray((~flat.terminated) & (flat.legal_action_mask.sum(-1) == 1)))
    assert len(forced) >= n, len(forced)
    return jax.tree_util.tree_map(lambda x: x[forced[:n]], flat)


# ======================================================================================================
# #3 call_shanten_table deduplication
# ======================================================================================================
class TestCallShantenDedup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.states = _random_play_states()
        call_lo, call_hi = 75, 83  # PON .. CHI_R_RED
        cls.n_call_nodes = int(np.asarray(cls.states.legal_action_mask[:, call_lo:call_hi + 1].any(-1)).sum())

    def test_1_obs_bundle_with_cs_bit_identical(self):
        self.assertGreater(self.n_call_nodes, 20, 'random play produced too few call nodes for a meaningful test')
        sc = _sc()
        cs_ref = jax.jit(jax.vmap(call_shanten_table, in_axes=(0, None)))(self.states, sc)
        for gd in (FAST_GLOB_DIM_V6, FAST_GLOB_DIM_V7, FAST_GLOB_DIM_ORACLE):
            with self.subTest(glob_dim=gd):
                ref = jax.jit(jax.vmap(functools.partial(obs_bundle, glob_dim=gd), in_axes=(0, None)))(self.states, sc)
                got, cs = jax.jit(jax.vmap(functools.partial(obs_bundle_with_cs, glob_dim=gd), in_axes=(0, None)))(
                    self.states, sc)
                for a, b in zip(jax.tree_util.tree_leaves(ref), jax.tree_util.tree_leaves(got)):
                    self.assertEqual(a.dtype, b.dtype)
                    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
                for a, b in zip(cs_ref, cs):
                    self.assertEqual(a.dtype, b.dtype)
                    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        # v5 bundle computes no table -> None (the trainer then computes it itself, as before)
        _, cs5 = obs_bundle_with_cs(jax.tree_util.tree_map(lambda x: x[0], self.states), sc, 60)
        self.assertIsNone(cs5)

    def test_2_guard_and_nonadv_from_reused_table_bit_identical(self):
        sc = _sc()
        for obs_version in ('v7', oo.ORACLE_OBS_VERSION):
            for guard in ('off', 'advance_or_tenpai', 'strict_advance', 'advance_normal_or_yakuhai'):
                with self.subTest(obs=obs_version, guard=guard):
                    args = parse_args(TINY + ['--obs-version', obs_version, '--num-envs', '8', '--rollout-len', '4',
                                              '--minibatch-size', '32', '--train-call-shanten-guard', guard])
                    fns = build(args)
                    legacy = jax.jit(lambda st: fns['call_guard_masks'](st, sc))(self.states)
                    _, cs = jax.jit(lambda st: fns['obs_cs_v'](st, sc))(self.states)
                    self.assertIsNotNone(cs)
                    reused = jax.jit(lambda st, c: fns['call_guard_masks'](st, sc, c))(self.states, cs)
                    for a, b in zip(legacy, reused):
                        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
                    if guard == 'advance_or_tenpai':  # sanity: the guard / telemetry actually fire on this batch
                        self.assertGreater(int(np.asarray(legacy[1]).sum()), 0)
                        cur, after, legal = cs
                        np.testing.assert_array_equal(
                            np.asarray(legacy[1]),
                            np.asarray(guard_blocked_from_table(cur, after, legal, self.states.legal_action_mask,
                                                                'advance_or_tenpai')))

    def test_3_guarded_collect_bit_identical_vs_disable_cs_dedup(self):
        for obs_version in ('v7', oo.ORACLE_OBS_VERSION):
            with self.subTest(obs=obs_version):
                outs = []
                for extra in ([], ['--disable-cs-dedup']):
                    args, fns, ap, cp, gp = _setup(obs_version, ['--train-call-shanten-guard', 'advance_or_tenpai',
                                                                 '--rollout-len', '24', *extra])
                    _, traj, v4, stats = _collect(args, fns, ap, cp, gp)
                    outs.append((_np(traj), np.asarray(v4), {k: float(v) for k, v in stats.items()}))
                (t0, v0, s0), (t1, v1, s1) = outs
                self.assertEqual(sorted(t0), sorted(t1))
                for k in t0:
                    np.testing.assert_array_equal(t0[k], t1[k], err_msg=k)
                np.testing.assert_array_equal(v0, v1)
                self.assertEqual(s0, s1)

    def test_4_guarded_eval_bit_identical_vs_disable_cs_dedup(self):
        from phase2d_arm_bplusplus_v2 import build_eval
        outs = []
        for extra in ([], ['--disable-cs-dedup']):
            args, _, ap, _, _ = _setup('v7', ['--train-call-shanten-guard', 'advance_or_tenpai', '--eval-max-steps',
                                              '40', *extra])
            make = build_eval(args)
            run = make('self', lambda p, o: (jnp.zeros(o[0].shape[:1] + (87,)), None, None))
            res = run(ap, jnp.zeros(()), jax.random.split(jax.random.PRNGKey(_SEED + 9), 2), _sc())
            outs.append([np.asarray(r) for r in res])
        for a, b in zip(*outs):
            np.testing.assert_array_equal(a, b)


# ======================================================================================================
# #2 --no-skip-forced: GAE pass-through + collect
# ======================================================================================================
def _fold_and_insert(rng, T, B, n_ins, done_on_forced_frac=0.5):
    """Random legacy trajectory (T, B) and the equivalent --no-skip-forced trajectory (T + n_ins, B): n_ins forced
    rows inserted per env AFTER legacy rows i (i < T - 1). Inserted rows have a random acting seat, r4 = 0, and with
    probability ``done_on_forced_frac`` take over the done flag + terminal reward of the legacy row they follow (in
    the legacy run the forced chain was folded into that transition, so the episode ended inside it)."""
    old = {'r4': rng.normal(0, 0.3, (T, B, 4)).astype(np.float32),
           'val': rng.normal(0, 0.2, (T, B)).astype(np.float32),
           'done': rng.random((T, B)) < 0.12,
           'cp': rng.integers(0, 4, (T, B)).astype(np.int32),
           'forced': np.zeros((T, B), bool)}
    old['r4'] = np.where(old['done'][..., None], old['r4'], 0.0).astype(np.float32)
    Tn = T + n_ins
    new = {k: np.zeros((Tn,) + v.shape[1:], v.dtype) for k, v in old.items()}
    new['skip'] = np.zeros((Tn, B), bool)
    real_pos = np.zeros((T, B), np.int64)
    for b in range(B):
        after = np.sort(rng.choice(T - 1, size=n_ins, replace=True))  # insert after legacy row `after`
        j = 0
        for i in range(T):
            for k in old:
                new[k][j, b] = old[k][i, b]
            real_pos[i, b] = j
            j += 1
            for _ in range(int((after == i).sum())):
                new['skip'][j, b] = True
                new['cp'][j, b] = rng.integers(0, 4)
                new['val'][j, b] = rng.normal(0, 5.0)  # garbage value: must never be bootstrapped
                if old['done'][i, b] and rng.random() < done_on_forced_frac:
                    # the episode actually ended on this forced node: move done + reward onto it
                    new['done'][j, b], new['r4'][j, b] = True, new['r4'][real_pos[i, b], b]
                    new['done'][real_pos[i, b], b], new['r4'][real_pos[i, b], b] = False, 0.0
                j += 1
        assert j == Tn
    return old, new, real_pos


class TestNoSkipForced(unittest.TestCase):
    def test_1_gae_pass_through_bit_identical(self):
        rng = np.random.default_rng(_SEED)
        T, B = 40, 8
        for extra in ([], ['--fix-boundary-ood'], ['--gamma-single', '0.9'], ['--gamma-single', '0.97',
                                                                             '--gae-lambda', '0.8']):
            with self.subTest(extra=extra):
                args, fns, _, _, _ = _setup('v7', ['--no-skip-forced', '--num-envs', str(B), *extra])
                old, new, pos = _fold_and_insert(rng, T, B, n_ins=7)
                end_cp = rng.integers(0, 4, (B,)).astype(np.int32)
                v4_last = jnp.asarray(rng.normal(0, 0.2, (B, 4)), jnp.float32)
                to_j = lambda d: {k: jnp.asarray(v) for k, v in d.items()}  # noqa: E731
                adv_o, ret_o, keep_o = fns['per_player_gae']({**to_j(old), 'end_cp': jnp.asarray(end_cp)}, v4_last)
                adv_n, ret_n, keep_n = fns['per_player_gae']({**to_j(new), 'end_cp': jnp.asarray(end_cp)}, v4_last)
                adv_o, ret_o, keep_o, adv_n, ret_n, keep_n = map(np.asarray, (adv_o, ret_o, keep_o, adv_n, ret_n,
                                                                              keep_n))
                bi = np.arange(B)[None, :]
                np.testing.assert_array_equal(adv_n[pos, bi], adv_o)  # exact (0.0 diff) on every real row
                np.testing.assert_array_equal(ret_n[pos, bi], ret_o)
                np.testing.assert_array_equal(keep_n[pos, bi], keep_o)
                self.assertFalse(bool(keep_n[new['skip']].any()))
                self.assertTrue(bool((adv_n[new['skip']] == 0.0).all()))
                self.assertGreater(int(new['done'][new['skip']].sum()), 0)  # dones on forced rows were exercised

    def test_2_legacy_gae_unchanged_without_skip_key(self):
        """Without traj['skip'] (legacy collect) the GAE is the pre-change one (test_step2_foundation test_1 too)."""
        rng = np.random.default_rng(_SEED + 1)
        args, fns, _, _, _ = _setup('v7')
        old, new, _ = _fold_and_insert(rng, 24, 8, n_ins=0)
        v4 = jnp.asarray(rng.normal(0, 0.2, (8, 4)), jnp.float32)
        a0 = fns['per_player_gae']({k: jnp.asarray(v) for k, v in old.items()}, v4)
        a1 = fns['per_player_gae']({k: jnp.asarray(v) for k, v in new.items()}, v4)  # all-False skip
        for x, y in zip(a0, a1):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))

    def _check_collect_update(self, obs_version):
        # PFSP half on (B_opp = 4 envs, opponents = frozen snapshot): learner AND opponent rows exist
        args, fns, ap, cp, gp = _setup(obs_version, ['--no-skip-forced', '--rollout-len', '64', '--ppo-epochs', '2',
                                                     '--train-call-shanten-guard', 'advance_or_tenpai',
                                                     '--compact-update'], mbs=64, riichi_bias=12.0)
        # riichi_bias 12: the actor declares riichi whenever legal, so forced post-riichi tsumogiri nodes (THE forced
        # node type; random play has ~0.03 %) occur in this short rollout
        # start every env on a harvested forced node (post-riichi: its later turns are forced again)
        side = fns['init_side'](jax.random.PRNGKey(_SEED + 3))
        st0, ctx0, lseat0, anc0 = fns['init_carry'](jax.random.PRNGKey(_SEED + 4))
        st_f = _forced_node_states(args.num_envs)
        st_f = st_f.replace(round_state=st_f.round_state.replace(init_wind=st0.round_state.init_wind))
        carry = (st_f, ctx0, lseat0, anc0, jax.random.PRNGKey(_SEED + 5), jax.random.PRNGKey(_SEED + 6))
        _, traj, v4, stats = fns['collect'](ap, cp, gp, side, ap, jnp.asarray(False), jnp.zeros((), jnp.float32),
                                            _sc(), carry)
        t = _np(traj)
        self.assertTrue(bool(t['skip'][0].all()))  # step 0: every env sits on a forced node
        skip, lrn, mask, a = t['skip'], t['lrn'], t['mask'], t['a']
        n_skip = int(skip.sum())
        self.assertGreater(n_skip, 0, 'no forced node in the rollout: test is vacuous')
        self.assertTrue((mask[skip].sum(-1) == 1).all())  # exactly one legal action
        self.assertTrue(mask[skip][np.arange(n_skip), a[skip]].all())  # ... and it is the stored action
        self.assertFalse(bool(lrn[skip].any()))  # never a learner decision
        self.assertAlmostEqual(float(stats['learner_frac']), float(lrn.mean()), places=6)
        self.assertAlmostEqual(float(stats['skip_frac']), float(skip.mean()), places=6)
        self.assertEqual(float(stats['guard_empty_rows']), 0.0)
        # w = lrn & keep: zero on every forced row -> excluded from the PPO loss AND the bucket statistics
        _, _, _, w_f, _, _, nstats = fns['prep_update'](traj, v4, jax.random.PRNGKey(_SEED + 7))
        w = np.asarray(w_f).reshape(skip.shape)
        self.assertEqual(float(w[skip].sum()), 0.0)
        self.assertEqual(int(nstats['n_active']), int((w > 0).sum()))
        aos, cos, ls = _opt_states(args, fns, ap, cp)
        ap0 = _np(ap)
        ap2, cp2, *_, ustats = fns['update'](ap, cp, aos, cos, ls, traj, v4, jax.random.PRNGKey(_SEED + 7),
                                             jnp.float32(args.ent_coef), jnp.float32(args.call_ent_coef),
                                             jnp.float32(1.0))
        self.assertEqual(float(ustats['finite']), 1.0)
        for k, v in ustats.items():
            self.assertTrue(np.isfinite(float(v)), k)
        for x in jax.tree_util.tree_leaves((ap2, cp2)):
            self.assertTrue(bool(jnp.all(jnp.isfinite(x))))
        self.assertGreater(max(float(np.abs(np.asarray(x) - y).max()) for x, y in
                               zip(jax.tree_util.tree_leaves(ap2), jax.tree_util.tree_leaves(ap0)) if y.size), 0.0)
        # side_run with --no-skip-forced (+ guard) runs and fills the GRP buffer bookkeeping
        side = fns['init_side'](jax.random.PRNGKey(_SEED + 3))
        side2, _, _ = fns['side_run'](ap2, side, jax.random.PRNGKey(1), jax.random.PRNGKey(2), _sc())
        self.assertTrue(bool(jnp.all(side2['nslot'] >= 1)))
        return n_skip

    def test_3_collect_update_v7(self):
        self._check_collect_update('v7')

    def test_4_collect_update_v7_oracle(self):
        self._check_collect_update(oo.ORACLE_OBS_VERSION)

    def test_5_first_transition_matches_step_skip_forced(self):
        """step_single == step_skip_forced whenever the successor is not a forced node (same k0 key split)."""
        import mahjax
        from fast_mahjax import step_single, step_skip_forced
        env = mahjax.make('red_4p', round_mode='single', order_points=[0, 0, 0, 0])
        st = _random_play_states(n_envs=16, n_steps=12)
        n = st.terminated.shape[0]
        lg = jnp.where(st.legal_action_mask, 0.0, -1e9)
        a = jax.random.categorical(jax.random.PRNGKey(3), lg)
        live = ~np.asarray(st.terminated)
        keys = jax.random.split(jax.random.PRNGKey(4), n)
        s1, _ = jax.jit(jax.vmap(functools.partial(step_single, env)))(st, a, keys)
        s0, _ = jax.jit(jax.vmap(functools.partial(step_skip_forced, env)))(st, a, keys)
        not_forced = live & ~(np.asarray(s1.legal_action_mask.sum(-1) == 1) & ~np.asarray(s1.terminated))
        self.assertGreater(int(not_forced.sum()), 0)
        for x, y in zip(jax.tree_util.tree_leaves(s1), jax.tree_util.tree_leaves(s0)):
            np.testing.assert_array_equal(np.asarray(x)[not_forced], np.asarray(y)[not_forced])


# ======================================================================================================
# #1 --compact-update
# ======================================================================================================
class TestCompactUpdate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # PFSP on: opponents' rows have w = 0 (the case compaction targets)
        cls.data = {}
        for obs_version in ('v7', oo.ORACLE_OBS_VERSION):
            args, fns, ap, cp, gp = _setup(obs_version, ['--rollout-len', '16'])
            _, traj, v4, _ = _collect(args, fns, ap, cp, gp)
            cls.data[obs_version] = (_np(traj), np.asarray(v4))

    def test_1_minibatch_grads_match_uncompacted(self):
        for obs_version in ('v7', oo.ORACLE_OBS_VERSION):
            with self.subTest(obs=obs_version):
                traj_np, v4 = self.data[obs_version]
                args, fns, ap, cp, _ = _setup(obs_version, ['--rollout-len', '16', '--disable-sym18',
                                                            '--compact-update'], mbs=32)
                traj = {k: jnp.asarray(v) for k, v in traj_np.items()}
                flat, adv_f, ret_f, w_f, orders, mkeys, nstats = fns['prep_update'](traj, jnp.asarray(v4),
                                                                                   jax.random.PRNGKey(11))
                w = np.asarray(w_f)
                Ntot = w.shape[0]
                self.assertTrue(0 < int(nstats['n_active']) < Ntot)
                # an uncompacted minibatch (legacy: mbs rows incl. w = 0 ones) vs. its active rows compacted + padded
                rng = np.random.default_rng(_SEED)
                idx_full = rng.permutation(Ntot)[:32]
                act = idx_full[w[idx_full] > 0]
                self.assertTrue(0 < len(act) < 32)
                cap = fns['mbs_c']
                idx_c = np.concatenate([act, np.full(cap - len(act), idx_full[w[idx_full] == 0][0])])
                valid_c = np.arange(cap) < len(act)
                args_c = (jnp.float32(args.ent_coef), jnp.float32(args.call_ent_coef))
                aux0, ga0, gc0 = fns['mb_grads_at'](ap, cp, jnp.float32(4096.0), flat, adv_f, ret_f, w_f,
                                                    jnp.asarray(idx_full), jnp.ones((32,), bool), mkeys[0, 0], *args_c)
                aux1, ga1, gc1 = fns['mb_grads_at'](ap, cp, jnp.float32(4096.0), flat, adv_f, ret_f, w_f,
                                                    jnp.asarray(idx_c), jnp.asarray(valid_c), mkeys[0, 0], *args_c)
                for k in aux0:
                    np.testing.assert_allclose(float(aux1[k]), float(aux0[k]), rtol=2e-5, atol=1e-7, err_msg=k)
                for g0, g1 in zip(jax.tree_util.tree_leaves((ga0, gc0)), jax.tree_util.tree_leaves((ga1, gc1))):
                    g0, g1 = np.asarray(g0), np.asarray(g1)
                    if g0.size == 0:  # e.g. the (0,) oracle marker leaf
                        continue
                    self.assertTrue(np.isfinite(g1).all())
                    np.testing.assert_allclose(g1, g0, rtol=1e-4, atol=1e-6 * max(1.0, float(np.abs(g0).max())))

    def test_2_full_update_matches_legacy_single_minibatch(self):
        """n_mb = 1, 1 epoch, no sym: legacy and compacted minibatch hold the same active rows -> same update."""
        for obs_version in ('v7', oo.ORACLE_OBS_VERSION):
            with self.subTest(obs=obs_version):
                traj_np, v4 = self.data[obs_version]
                Ntot = traj_np['a'].size
                res = []
                for flag in ([], ['--compact-update']):
                    args, fns, ap, cp, _ = _setup(obs_version, ['--rollout-len', '16', '--disable-sym18',
                                                                '--ppo-epochs', '1', *flag], mbs=Ntot)
                    self.assertEqual(fns['n_mb'], 1)
                    aos, cos, ls = _opt_states(args, fns, ap, cp)
                    ap0 = _np(ap)
                    traj = {k: jnp.asarray(v) for k, v in traj_np.items()}
                    ap2, cp2, _, _, _, st = fns['update'](ap, cp, aos, cos, ls, traj, jnp.asarray(v4),
                                                          jax.random.PRNGKey(12), jnp.float32(args.ent_coef),
                                                          jnp.float32(args.call_ent_coef), jnp.float32(1.0))
                    res.append((ap0, _np(ap2), _np(cp2), {k: float(v) for k, v in st.items()}))
                (p0, a_l, c_l, s_l), (_, a_c, c_c, s_c) = res
                self.assertLess(s_c['upd_active_frac'], 1.0)
                self.assertLessEqual(s_c['upd_mb_cap'], Ntot)
                for k, v in s_l.items():
                    np.testing.assert_allclose(s_c[k], v, rtol=2e-5, atol=1e-7, err_msg=k)
                # Adam's first step is ~lr * sign(g): elements whose gradient is pure fp noise (|g| ~ 1e-12) may
                # flip sign under a different reduction order -> compare the update, allowing a tiny such fraction.
                n_bad = n_all = 0
                for x, y, z in zip(jax.tree_util.tree_leaves((a_l, c_l)), jax.tree_util.tree_leaves((a_c, c_c)),
                                   jax.tree_util.tree_leaves((p0, c_l))):
                    self.assertTrue(np.isfinite(y).all())
                    n_bad += int((np.abs(x - y) > 1e-6).sum())
                    n_all += x.size
                self.assertLess(n_bad / n_all, 2e-3, f'{n_bad}/{n_all} parameter elements differ')
                moved = sum(float(np.abs(x - y).sum()) for x, y in zip(jax.tree_util.tree_leaves(a_c),
                                                                       jax.tree_util.tree_leaves(p0)) if y.size)
                self.assertGreater(moved, 0.0)

    def test_3_epoch_partition_and_no_recompilation(self):
        obs_version = 'v7'
        traj_np, v4 = self.data[obs_version]
        args, fns, ap, cp, _ = _setup(obs_version, ['--rollout-len', '16', '--ppo-epochs', '2', '--compact-update',
                                                    '--compact-mb-frac', '0.75'], mbs=32)
        traj = {k: jnp.asarray(v) for k, v in traj_np.items()}
        flat, adv_f, ret_f, w_f, orders, mkeys, nstats = fns['prep_update'](traj, jnp.asarray(v4),
                                                                           jax.random.PRNGKey(13))
        w = np.asarray(w_f)
        n_act, n_mb = int(nstats['n_active']), fns['n_mb']
        self.assertEqual(n_act, int((w > 0).sum()))
        for ep in range(args.ppo_epochs):
            o = np.asarray(orders[ep])
            self.assertEqual(sorted(o.tolist()), list(range(w.size)))  # a permutation
            self.assertTrue((w[o[:n_act]] > 0).all() and (w[o[n_act:]] == 0).all())  # active rows first
            bounds = [(m * n_act) // n_mb for m in range(n_mb + 1)]
            used = np.concatenate([o[bounds[m]:bounds[m + 1]] for m in range(n_mb)])
            self.assertEqual(sorted(used.tolist()), sorted(np.flatnonzero(w > 0).tolist()))  # each once
            self.assertLessEqual(max(np.diff(bounds)), fns['mbs_c'])
        # traced start / count: different active counts reuse ONE compiled executable per capacity
        aos, cos, ls = _opt_states(args, fns, ap, cp)
        step = fns['mb_step_compact']
        sizes = []
        for start, count in ((0, 5), (3, 17), (0, 0), (10, fns['mbs_c'])):
            ap, cp, aos, cos, ls, aux = step(ap, cp, aos, cos, ls, flat, adv_f, ret_f, w_f, orders[0],
                                             jnp.int32(start), jnp.int32(count), mkeys[0, 0],
                                             jnp.float32(args.ent_coef), jnp.float32(args.call_ent_coef),
                                             jnp.float32(1.0), cap=fns['mbs_c'])
            self.assertEqual(float(aux['finite']), 1.0)
            for k, v in aux.items():
                self.assertTrue(np.isfinite(float(v)), k)
            sizes.append(step._cache_size())
        self.assertEqual(len(set(sizes)), 1, f'recompiled across active counts: cache sizes {sizes}')
        # full update(): exactly n_mb optimizer steps per epoch (Adam count == legacy)
        args2, fns2, ap2, cp2, _ = _setup(obs_version, ['--rollout-len', '16', '--ppo-epochs', '2',
                                                        '--compact-update', '--target-kl', '0'], mbs=32)
        aos2, cos2, ls2 = _opt_states(args2, fns2, ap2, cp2)
        _, _, aos2, _, _, st = fns2['update'](ap2, cp2, aos2, cos2, ls2, traj, jnp.asarray(v4),
                                              jax.random.PRNGKey(14), jnp.float32(args.ent_coef),
                                              jnp.float32(args.call_ent_coef), jnp.float32(1.0))
        counts = [int(np.asarray(x)) for x in jax.tree_util.tree_leaves(aos2)
                  if np.asarray(x).ndim == 0 and np.issubdtype(np.asarray(x).dtype, np.integer)]
        self.assertTrue(counts and all(c == 2 * fns2['n_mb'] for c in counts), counts)
        self.assertEqual(float(st['finite']), 1.0)

    def test_4_flag_validation(self):
        with self.assertRaises(ValueError):
            parse_args(['--compact-update', '--use-v6-moe'])
        with self.assertRaises(ValueError):
            parse_args(['--compact-update', '--compact-mb-frac', '0'])
        a = parse_args([])
        self.assertFalse(a.compact_update or a.no_skip_forced or a.disable_cs_dedup)


if __name__ == '__main__':
    unittest.main()
