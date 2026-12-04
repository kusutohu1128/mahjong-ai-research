"""CPU regression checks for the shared deal-in risk decoding (risk_decode.py).

  1. Action / feature layout: TSUMOGIRI and RIICHI are distinct named actions (import-time asserts).
  2. apply_deal_in_risk == an independent reference written with named actions, for the external-evaluator
     and ladder configurations.
  3. The pre-2026-12-04 trainer copy (penalty written to index 72) differs from the reference exactly on the
     TSUMOGIRI and RIICHI columns.
  4. (--env) On random-play Mahjax states: RIICHI is never legal at shanten >= 1, i.e. the legacy penalty on
     index 72 landed on an illegal action whenever it was non-zero, and TSUMOGIRI was simply left unpenalised.
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import jax
import jax.numpy as jnp
import numpy as np
from mahjax.common.action import Action

from risk_decode import A_RIICHI, A_TSUMOGIRI, RED_ROWS, apply_deal_in_risk, cur_shanten_of
from fast_mahjax import GC_CUR_SHANTEN

T, R = int(Action.TSUMOGIRI), int(Action.RIICHI)


def _reference(lg, zt, zd, gf, ld, a2, a1, a0, thr, tsumogiri_col):
    lg = np.array(lg, dtype=np.float64)
    p_ten = 1.0 / (1.0 + np.exp(-np.asarray(zt, dtype=np.float64)))
    p_deal = 1.0 / (1.0 + np.exp(-np.asarray(zd, dtype=np.float64)))
    for b in range(lg.shape[0]):
        sh = round(float(gf[b, GC_CUR_SHANTEN]) * 8.0)
        a = (a2 if sh >= 2 else a1 if sh >= 1 else a0) * float(p_ten[b].max() >= thr)
        lg[b, 0:34] -= a * p_deal[b]
        for i, row in enumerate(RED_ROWS):
            lg[b, 34 + i] -= a * p_deal[b, row]
        d = int(ld[b])
        if d >= 0:
            lg[b, tsumogiri_col] -= a * p_deal[b, (d - 34) * 9 + 4 if d >= 34 else d]
    return lg


def check_unit():
    assert (A_TSUMOGIRI, A_RIICHI) == (T, R) and T != R
    rng = np.random.default_rng(0)
    B = 512
    lg = rng.normal(size=(B, 87)).astype(np.float32)
    zt = rng.normal(size=(B, 3)).astype(np.float32)
    zd = rng.normal(size=(B, 34)).astype(np.float32)
    gf = np.zeros((B, 60), np.float32)
    gf[:, GC_CUR_SHANTEN] = rng.integers(0, 5, size=B) / 8.0
    ld = rng.integers(-1, 37, size=B).astype(np.int32)
    for name, (a2, a1, a0, thr) in {'default(a60)': (60.0, 60.0, 0.0, 0.0), 'sh35_110': (110.0, 35.0, 0.0, 0.0),
                                    'tenpai+thresh': (60.0, 30.0, 10.0, 0.5)}.items():
        got = np.asarray(apply_deal_in_risk(jnp.asarray(lg), jnp.asarray(zt), jnp.asarray(zd), jnp.asarray(gf),
                                            jnp.asarray(ld), alpha_sh2=a2, alpha_sh1=a1, alpha_tenpai=a0,
                                            threat_thresh=thr))
        ref = _reference(lg, zt, zd, gf, ld, a2, a1, a0, thr, T)
        err = float(np.abs(got - ref).max())
        assert err < 1e-3, (name, err)
        legacy = _reference(lg, zt, zd, gf, ld, a2, a1, a0, thr, 72)
        cols = sorted(set(np.nonzero(np.abs(legacy - ref).max(0) > 1e-6)[0].tolist()))
        assert cols == sorted({T, R}), cols
        print(f'[unit] {name}: max|new-ref|={err:.2e}; legacy(index 72) differs only on columns {cols} '
              f'(TSUMOGIRI={T}, RIICHI={R})')
    sh = np.asarray(cur_shanten_of(jnp.asarray(gf)))
    assert np.array_equal(sh, np.round(gf[:, GC_CUR_SHANTEN] * 8.0))


def check_env(n_envs: int, n_steps: int, seed: int):
    import mahjax
    from fast_mahjax import load_shanten_cache_flat, step_skip_forced, fast_observe_v5
    import functools

    env = mahjax.make('red_4p', round_mode='half', order_points=[0, 0, 0, 0])
    sc = load_shanten_cache_flat()
    step_v = jax.vmap(functools.partial(step_skip_forced, env))
    obs_v = jax.vmap(fast_observe_v5, in_axes=(0, None))

    @jax.jit
    def run(key):
        k0, key = jax.random.split(key)
        st = jax.vmap(env.init)(jax.random.split(k0, n_envs))

        def body(c, _):
            st, key = c
            key, ka, ks = jax.random.split(key, 3)
            m = st.legal_action_mask
            _, gf = obs_v(st, sc)
            sh = cur_shanten_of(gf)
            live = ~st.terminated
            r_legal = live & m[:, R]
            t_legal = live & m[:, T]
            stats = jnp.stack([
                r_legal.sum(), (r_legal & (sh >= 1.0)).sum(),
                (t_legal & (sh >= 1.0)).sum(), (live & (sh >= 1.0) & m[:, 0:37].any(-1)).sum()])
            # random play, but take RIICHI / calls often enough to visit those states
            lg = jnp.where(m, 0.0, -1e9) + jnp.where(m[:, R], 2.0, 0.0)[:, None] * jax.nn.one_hot(R, 87)
            a = jax.random.categorical(ka, lg)
            st2, _ = step_v(st, a, jax.random.split(ks, n_envs))
            return (st2, key), stats

        _, stats = jax.lax.scan(body, (st, key), None, length=n_steps)
        return stats.sum(0)

    r_legal, r_legal_sh1, t_legal_sh1, disc_sh1 = (int(x) for x in np.asarray(run(jax.random.PRNGKey(seed))))
    print(f'[env] decisions with RIICHI legal: {r_legal}; of those at shanten>=1: {r_legal_sh1}')
    print(f'[env] shanten>=1 discard decisions: {disc_sh1}; of those with TSUMOGIRI legal: {t_legal_sh1} '
          f'({100.0 * t_legal_sh1 / max(disc_sh1, 1):.1f}%)')
    assert r_legal > 0, 'no RIICHI-legal state visited; increase --steps'
    assert r_legal_sh1 == 0, 'RIICHI legal at shanten>=1: legacy index-72 penalty was NOT a no-op'


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--env', action='store_true', help='also run the Mahjax random-play legality check (slow JIT)')
    ap.add_argument('--envs', type=int, default=64)
    ap.add_argument('--steps', type=int, default=600)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    check_unit()
    if a.env:
        check_env(a.envs, a.steps, a.seed)
    print('ALL PASS')
