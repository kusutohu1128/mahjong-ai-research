"""Standalone workload extracted from the historical TPU benchmark; no resource allocation."""

import functools, json, time, sys

import jax
import jax.numpy as jnp
import numpy as np
import mahjax
import fast_mahjax as fm

print("JAX version:", jax.__version__, "devices:", jax.devices(), flush=True)
results = {
    "jax_version": jax.__version__,
    "devices": [str(d) for d in jax.devices()],
    "device_kinds": [getattr(d, "device_kind", str(d)) for d in jax.devices()],
    "benchmarks": {},
}

env_single = mahjax.make("red_4p", round_mode="single")
sc = fm.load_shanten_cache_flat()

for B in (1024, 2048, 4096):
    T = 64
    init_v = jax.jit(jax.vmap(env_single.init))
    step_one = functools.partial(fm.step_skip_forced, env_single)

    def step_and_obs(st, key):
        ks = jax.random.split(key, B)
        logits = jnp.where(st.legal_action_mask, 0.0, -1e9)
        g = jax.random.gumbel(ks[0], logits.shape)
        act = jnp.argmax(logits + g, axis=-1).astype(jnp.int32)
        st2, acc = jax.vmap(step_one)(st, act, ks)
        kr = jax.random.split(ks[1], B)
        fresh = jax.vmap(env_single.init)(kr)
        st_next = jax.tree.map(
            lambda n, o: jnp.where(st2.terminated.reshape((B,) + (1,) * (n.ndim - 1)), n, o),
            fresh, st2,
        )
        tf, gf = jax.vmap(fm.fast_observe)(st_next)
        pv = jax.vmap(fm.fast_observe_privileged)(st_next)
        return st_next, (tf.sum() + gf.sum() + pv.sum() + acc.sum(), st2.terminated.sum())

    @jax.jit
    def rollout(st, key):
        return jax.lax.scan(step_and_obs, st, jax.random.split(key, T))

    st = init_v(jax.random.split(jax.random.PRNGKey(42), B))
    t0 = time.perf_counter()
    st, (outs, terms) = rollout(st, jax.random.PRNGKey(1))
    jax.block_until_ready(outs)
    compile_s = time.perf_counter() - t0

    times = []
    tot_terms = 0
    for i in range(3):
        t0 = time.perf_counter()
        st, (outs, terms) = rollout(st, jax.random.PRNGKey(10 + i))
        jax.block_until_ready(outs)
        times.append(time.perf_counter() - t0)
        tot_terms += int(terms.sum())

    med_s = float(np.median(times))
    sps = (B * T) / med_s
    kph = (tot_terms / sum(times)) * 3600.0
    print(f"[v5e-1 B={B:4d}] compile={compile_s:5.1f}s | {sps:9.0f} dec-steps/s | {kph:10.0f} kyoku/hr | med={med_s:.3f}s", flush=True)
    results["benchmarks"][f"fast_single_obs_priv_B{B}"] = {
        "B": B, "T": T, "compile_s": round(compile_s, 2),
        "med_s": round(med_s, 4), "decision_steps_per_sec": round(sps, 1),
        "kyoku_per_hr": round(kph, 1),
    }

with open("tpu_v5e_bench.json", "w") as f:
    json.dump(results, f, indent=2)
print("TPU_BENCH_DONE", flush=True)
