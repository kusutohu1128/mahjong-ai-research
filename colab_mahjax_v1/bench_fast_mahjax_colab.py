"""Colab T4 verification + throughput benchmark for fast_mahjax.py."""

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
OUT_JSON = BASE_DIR / "fast_mahjax_bench.json"

BENCH_REMOTE_SCRIPT = r'''
import functools, json, time, sys
sys.path.insert(0, "/content")
import jax
import jax.numpy as jnp
import numpy as np
import mahjax
import fast_mahjax as fm

print("JAX devices:", jax.devices(), flush=True)

# 1. Run check_fast_mahjax.py first
exec(open("/content/check_fast_mahjax.py").read(), {"__name__": "__main__"})
print("[CHECK] check_fast_mahjax.py PASSED!", flush=True)

# 2. Throughput benchmark (B=1024, T=128 steps, warm-up + timed)
B = 1024
T = 128
results = {"device": str(jax.devices()[0]), "B": B, "T": T}

def bench_variant(name, env, use_fast_obs, use_skip, include_priv=False):
    init_v = jax.jit(jax.vmap(env.init))
    if use_skip:
        step_one = functools.partial(fm.step_skip_forced, env)
        def step_and_obs(st, key):
            ks = jax.random.split(key, B)
            # random legal action via Gumbel-max (rbg)
            logits = jnp.where(st.legal_action_mask, 0.0, -1e9)
            g = jax.random.gumbel(ks[0], logits.shape)
            act = jnp.argmax(logits + g, axis=-1).astype(jnp.int32)
            st2, acc = jax.vmap(step_one)(st, act, ks)
            # autoreset terminated envs
            kr = jax.random.split(ks[1], B)
            fresh = jax.vmap(env.init)(kr)
            st_next = jax.tree.map(
                lambda n, o: jnp.where(st2.terminated.reshape((B,) + (1,) * (n.ndim - 1)), n, o),
                fresh, st2,
            )
            tf, gf = jax.vmap(fm.fast_observe)(st_next)
            out = tf.sum() + gf.sum() + acc.sum()
            if include_priv:
                pv = jax.vmap(fm.fast_observe_privileged)(st_next)
                out = out + pv.sum()
            return st_next, (out, st2.terminated.sum())
    else:
        def step_and_obs(st, key):
            ks = jax.random.split(key, B)
            logits = jnp.where(st.legal_action_mask, 0.0, -1e9)
            g = jax.random.gumbel(ks[0], logits.shape)
            act = jnp.argmax(logits + g, axis=-1).astype(jnp.int32)
            st2 = jax.vmap(env.step)(st, act, ks)
            kr = jax.random.split(ks[1], B)
            fresh = jax.vmap(env.init)(kr)
            st_next = jax.tree.map(
                lambda n, o: jnp.where(st2.terminated.reshape((B,) + (1,) * (n.ndim - 1)), n, o),
                fresh, st2,
            )
            if use_fast_obs:
                tf, gf = jax.vmap(fm.fast_observe)(st_next)
                out = tf.sum() + gf.sum()
            else:
                od = jax.vmap(env.observe)(st_next)
                out = sum(v.astype(jnp.float32).sum() for v in jax.tree.leaves(od))
            return st_next, (out, st2.terminated.sum())

    @jax.jit
    def rollout(st, key):
        keys = jax.random.split(key, T)
        return jax.lax.scan(step_and_obs, st, keys)

    key = jax.random.PRNGKey(42)
    st = init_v(jax.random.split(key, B))
    # Warmup / compile
    t0 = time.perf_counter()
    st, (outs, terms) = rollout(st, jax.random.PRNGKey(1))
    jax.block_until_ready(outs)
    compile_s = time.perf_counter() - t0

    # Timed runs (3x)
    times = []
    tot_terms = 0
    for i in range(3):
        t0 = time.perf_counter()
        st, (outs, terms) = rollout(st, jax.random.PRNGKey(10 + i))
        jax.block_until_ready(outs)
        times.append(time.perf_counter() - t0)
        tot_terms += int(terms.sum())

    med_s = float(np.median(times))
    steps_per_sec = (B * T) / med_s
    episodes_per_hr = (tot_terms / (sum(times))) * 3600.0
    print(f"[{name:24s}] compile={compile_s:5.1f}s | {steps_per_sec:8.0f} dec-steps/s | {episodes_per_hr:8.0f} eps/hr | med={med_s:.3f}s", flush=True)
    results[name] = {
        "compile_s": round(compile_s, 2),
        "med_s": round(med_s, 4),
        "decision_steps_per_sec": round(steps_per_sec, 1),
        "episodes_per_hr": round(episodes_per_hr, 1),
    }

env_half = mahjax.make("red_4p", round_mode="half")
env_single = mahjax.make("red_4p", round_mode="single")

bench_variant("stock_half_obs", env_half, use_fast_obs=False, use_skip=False)
bench_variant("fast_half_obs_noskip", env_half, use_fast_obs=True, use_skip=False)
bench_variant("fast_half_obs_skip", env_half, use_fast_obs=True, use_skip=True)
bench_variant("fast_single_obs_skip", env_single, use_fast_obs=True, use_skip=True)
bench_variant("fast_single_obs_priv", env_single, use_fast_obs=True, use_skip=True, include_priv=True)

with open("/content/fast_mahjax_bench.json", "w") as f:
    json.dump(results, f, indent=2)
print("BENCH_DONE", flush=True)
'''


def run(cmd, input_text=None, timeout=600):
    print(f"$ {' '.join(cmd)}", flush=True)
    p = subprocess.run(cmd, input=input_text, text=True, capture_output=False, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(cmd)}")


def main():
    sess = f"mj-fm-{uuid.uuid4().hex[:8]}"
    try:
        run(["colab", "--auth", "adc", "new", "--session", sess, "--gpu", "T4"], timeout=180)
        run(
            ["colab", "--auth", "adc", "exec", "--session", sess, "--timeout", "300"],
            input_text="import subprocess; subprocess.check_call(['pip', 'install', '-q', 'mahjax==0.3.3']); print('Installed mahjax')",
            timeout=330,
        )
        run(["colab", "--auth", "adc", "upload", "--session", sess, str(BASE_DIR / "fast_mahjax.py"), "/content/fast_mahjax.py"])
        run(["colab", "--auth", "adc", "upload", "--session", sess, str(BASE_DIR / "check_fast_mahjax.py"), "/content/check_fast_mahjax.py"])

        # Write remote benchmark script and run via subprocess with PREALLOCATE=false, streaming output
        remote_driver = (
            "import subprocess, os, sys\n"
            f"open('/content/run_bench.py', 'w').write({BENCH_REMOTE_SCRIPT!r})\n"
            "env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE='false')\n"
            "p = subprocess.Popen(['python3', '-u', '/content/run_bench.py'], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n"
            "for line in p.stdout:\n"
            "    print(line, end='', flush=True)\n"
            "rc = p.wait()\n"
            "if rc != 0:\n"
            "    raise SystemExit(rc)\n"
        )
        run(
            ["colab", "--auth", "adc", "exec", "--session", sess, "--timeout", "900"],
            input_text=remote_driver,
            timeout=960,
        )
        run(["colab", "--auth", "adc", "download", "--session", sess, "/content/fast_mahjax_bench.json", str(OUT_JSON)])
        print(f"Saved {OUT_JSON}", flush=True)
    finally:
        try:
            run(["colab", "--auth", "adc", "stop", "--session", sess], timeout=120)
        except Exception as e:
            print(f"Warning: stop failed: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
