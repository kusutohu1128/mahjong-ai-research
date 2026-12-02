"""Step 1: Fast Colab GPU API Audit & Benchmark for Mahjax (single XLA compile, B=1024)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

OUT_JSON = Path(__file__).resolve().parent / 'mahjax_bench_result.json'

SETUP_AND_AUDIT = r'''
import json, subprocess, sys

print("[1/2] Checking preinstalled JAX and installing mahjax...", flush=True)
import jax
print("Preinstalled JAX:", jax.__version__, "devices:", jax.devices(), flush=True)

# Install mahjax without clobbering Colab's preinstalled CUDA jax/jaxlib
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "mahjax"])
import mahjax

info = {
    "jax_version": jax.__version__,
    "devices": [str(d) for d in jax.devices()],
    "mahjax_version": getattr(mahjax, "__version__", "unknown"),
    "mahjax_exports": [x for x in dir(mahjax) if not x.startswith("_")],
}
env_ids = list(mahjax.available_envs()) if hasattr(mahjax, "available_envs") else []
info["available_envs"] = [str(e) for e in env_ids]
print("mahjax version:", info["mahjax_version"], "exports:", info["mahjax_exports"], flush=True)
print("available_envs:", info["available_envs"], flush=True)

# Instantiate 4p red-fives hanchan env
import inspect
print("make sig:", inspect.signature(mahjax.make), flush=True)
print("GameConfig:", inspect.signature(mahjax.GameConfig), flush=True)
chosen = "red_4p"
env = mahjax.make(chosen)

info["chosen_env"] = chosen
info["env_type"] = type(env).__name__
info["num_actions"] = int(env.num_actions)
info["num_players"] = int(env.num_players)
info["observation_shape"] = list(env.observation_shape)
info["env_attrs"] = [x for x in dir(env) if not x.startswith("_")]

st0 = env.init(jax.random.PRNGKey(0))
obs0 = env.observe(st0) if hasattr(env, "observe") else getattr(st0, "observation", None)
if obs0 is not None and hasattr(obs0, "shape"):
    info["obs0_shape"] = list(obs0.shape)
    info["obs0_dtype"] = str(obs0.dtype)
state_fields = {}
for f in dir(st0):
    if f.startswith("_"):
        continue
    v = getattr(st0, f)
    if hasattr(v, "shape"):
        state_fields[f] = {"shape": list(v.shape), "dtype": str(v.dtype)}
info["state_fields"] = state_fields
print("Chosen env:", chosen, "| num_actions:", info["num_actions"], "| obs_shape:", info["observation_shape"], flush=True)
print("State fields:", json.dumps(state_fields), flush=True)

with open("/content/mahjax_bench_result.json", "w") as fh:
    json.dump(info, fh, indent=2)
print("[AUDIT_OK]", flush=True)
'''

BENCH_CODE = r'''
import json, time
import jax
import jax.numpy as jnp
import mahjax

with open("/content/mahjax_bench_result.json") as fh:
    info = json.load(fh)

chosen = info["chosen_env"]
env = mahjax.make(chosen) if hasattr(mahjax, "make") else getattr(mahjax, chosen)()

BATCH = 1024
N_STEPS = 500

@jax.jit
def select_random_legal(mask, rng_key):
    logits = jnp.where(mask, 0.0, -1e9)
    return jax.random.categorical(rng_key, logits)

init_fn = jax.jit(jax.vmap(env.init))
step_fn = jax.jit(jax.vmap(env.step))
act_fn = jax.jit(jax.vmap(select_random_legal))

@jax.jit
def run_n_steps(state, rng_key):
    def body(carry, _):
        st, k = carry
        k, k_act, k_step, k_rst = jax.random.split(k, 4)
        acts = act_fn(st.legal_action_mask, jax.random.split(k_act, BATCH))
        st_next = step_fn(st, acts, jax.random.split(k_step, BATCH))
        st_reset = init_fn(jax.random.split(k_rst, BATCH))
        done = st_next.terminated
        st_out = jax.tree_util.tree_map(
            lambda a, b: jnp.where(done.reshape((-1,) + (1,) * (a.ndim - 1)), b, a),
            st_next, st_reset,
        )
        return (st_out, k), done.sum()
    (st_final, _), dones = jax.lax.scan(body, (state, rng_key), None, length=N_STEPS)
    return st_final, dones.sum()

print(f"[2/2] Compiling & warming up B={BATCH} x {N_STEPS} steps...", flush=True)
t_comp = time.perf_counter()
st = init_fn(jax.random.split(jax.random.PRNGKey(42), BATCH))
st, _ = run_n_steps(st, jax.random.PRNGKey(1))
jax.block_until_ready(st.terminated)
compile_sec = time.perf_counter() - t_comp
print(f"Compile + warmup done in {compile_sec:.1f}s", flush=True)

t0 = time.perf_counter()
st, total_dones = run_n_steps(st, jax.random.PRNGKey(2))
jax.block_until_ready(st.terminated)
elapsed = time.perf_counter() - t0

total_steps = BATCH * N_STEPS
sps = total_steps / elapsed
dones_val = int(total_dones)
gps = dones_val / elapsed
bench = {
    "batch_size": BATCH,
    "n_steps": N_STEPS,
    "compile_sec": round(compile_sec, 2),
    "elapsed_sec": round(elapsed, 3),
    "steps_per_sec": round(sps, 1),
    "completed_games": dones_val,
    "games_per_sec": round(gps, 2),
    "est_games_per_hour": round(gps * 3600.0, 0),
}
info["benchmark"] = bench
with open("/content/mahjax_bench_result.json", "w") as fh:
    json.dump(info, fh, indent=2)
print(f"[BENCH_OK] {sps:,.0f} steps/s | {gps:.2f} games/s (~{gps*3600:,.0f} games/hr) | elapsed={elapsed:.2f}s", flush=True)
'''


def run_colab(args_list: list[str], timeout: int = 300, input_text: str | None = None, check: bool = True):
    cmd = ['colab', '--auth', 'adc'] + args_list
    env = os.environ.copy()
    env['COLAB_CLI_ASSIGN_RETRIES'] = '0'
    print('$ ' + ' '.join(cmd), flush=True)
    try:
        res = subprocess.run(cmd, input=input_text, text=True, capture_output=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired as exc:
        out_s = exc.stdout.decode('utf-8', errors='replace') if isinstance(exc.stdout, bytes) else (exc.stdout or '')
        err_s = exc.stderr.decode('utf-8', errors='replace') if isinstance(exc.stderr, bytes) else (exc.stderr or '')
        if out_s:
            print(out_s, end='', flush=True)
        if err_s:
            print(err_s, end='', file=sys.stderr, flush=True)
        raise
    if res.stdout:
        print(res.stdout, end='', flush=True)
    if res.stderr:
        print(res.stderr, end='', file=sys.stderr, flush=True)
    if check and res.returncode != 0:
        raise RuntimeError(f'Command failed ({res.returncode}): {" ".join(cmd)}')
    return res


def main():
    sess = f'mj-mhj-{uuid.uuid4().hex[:8]}'
    allocated = False
    try:
        for r in range(1, 4):
            for g in ('T4', 'L4', 'A100'):
                res = run_colab(['new', '--session', sess, '--gpu', g], timeout=120, check=False)
                if res.returncode == 0:
                    allocated = True
                    print(f'[BENCH] Allocated Colab {g} session: {sess}', flush=True)
                    break
            if allocated:
                break
            if r < 3:
                time.sleep(15)
        if not allocated:
            raise RuntimeError('Could not allocate any Colab GPU (503).')

        run_colab(['exec', '--session', sess, '--timeout', '300'], timeout=360, input_text=SETUP_AND_AUDIT)
        run_colab(['exec', '--session', sess, '--timeout', '480'], timeout=540, input_text=BENCH_CODE)
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        run_colab(['download', '--session', sess, '/content/mahjax_bench_result.json', str(OUT_JSON)], timeout=120)
        print(f'[BENCH] Saved report to {OUT_JSON}', flush=True)
    finally:
        if allocated:
            run_colab(['stop', '--session', sess], timeout=60, check=False)


if __name__ == '__main__':
    main()
