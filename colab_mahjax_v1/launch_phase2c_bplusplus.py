"""Colab L4/T4 launcher for Phase 2C Arm B++ (phase2c_arm_bplusplus.py) with XLA flags & cache."""

import argparse
import subprocess
import sys
import uuid
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
V2_PARAMS = BASE_DIR / "run_ppo_v2_ppgae" / "mahjax_ppo_v1_params.pkl"
ARM_B_PARAMS = BASE_DIR / "phase2_ab_600s" / "actor_params_B.pkl"
ARM_BPLUS_PARAMS = BASE_DIR / "phase2b_bplus_600s" / "actor_params_Bplus.pkl"


def run(cmd, input_text=None, timeout=1800):
    print(f"$ {' '.join(cmd)}", flush=True)
    p = subprocess.run(cmd, input=input_text, text=True, capture_output=False, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(cmd)}")


def allocate_session(gpu_order):
    last_err = None
    for gpu in gpu_order:
        sess = f"mj-bpp-{gpu.lower()}-{uuid.uuid4().hex[:6]}"
        try:
            run(["colab", "--auth", "adc", "new", "--session", sess, "--gpu", gpu], timeout=240)
            return sess, gpu
        except Exception as e:
            print(f"[ALLOC] GPU {gpu} unavailable ({e}); trying fallback...", flush=True)
            last_err = e
    raise RuntimeError(f"Failed to allocate any GPU in {gpu_order}: {last_err}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-seconds", type=int, default=600)
    ap.add_argument("--eval-seeds", type=int, default=32)
    ap.add_argument("--gpu", default="T4", help="Primary GPU (falls back to T4 if L4 fails)")
    ap.add_argument("--out-subdir", default="phase2c_bplusplus_600s")
    ap.add_argument("--bplus-params", default=str(ARM_BPLUS_PARAMS))
    ap.add_argument("--extra-args", nargs=argparse.REMAINDER, default=[])
    args = ap.parse_args()

    out_dir = BASE_DIR / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu_order = [args.gpu] if args.gpu == "T4" else [args.gpu, "T4"]
    sess, actual_gpu = allocate_session(gpu_order)
    cache_tar = BASE_DIR / f"jax_cache_bplusplus_{actual_gpu.lower()}.tar.gz"
    print(f"[LAUNCH] Allocated {actual_gpu} session: {sess}", flush=True)

    try:
        run(
            ["colab", "--auth", "adc", "exec", "--session", sess, "--timeout", "300"],
            input_text=(
                "import subprocess, os\n"
                "os.makedirs('/content/jax_cache', exist_ok=True)\n"
                "os.makedirs('/content/out', exist_ok=True)\n"
                "subprocess.check_call(['pip', 'install', '-q', 'mahjax==0.3.3', 'optax'])\n"
                "print('Packages installed', flush=True)\n"
            ),
            timeout=330,
        )
        if cache_tar.exists():
            print(f"[CACHE] Restoring {cache_tar.name} ({cache_tar.stat().st_size // 1024} KB)...", flush=True)
            run(["colab", "--auth", "adc", "upload", "--session", sess, str(cache_tar), "/content/jax_cache.tar.gz"])
            run(
                ["colab", "--auth", "adc", "exec", "--session", sess, "--timeout", "120"],
                input_text="import subprocess; subprocess.check_call(['tar', '-xzf', '/content/jax_cache.tar.gz', '-C', '/content/jax_cache']); print('Cache restored')",
                timeout=150,
            )

        for fname in (
            "fast_mahjax.py",
            "mahjax_ppo_v1.py",
            "phase2_ab_trainer.py",
            "phase2b_arm_bplus.py",
            "phase2c_arm_bplusplus.py",
        ):
            run(["colab", "--auth", "adc", "upload", "--session", sess, str(BASE_DIR / fname), f"/content/{fname}"])
        run(["colab", "--auth", "adc", "upload", "--session", sess, str(V2_PARAMS), "/content/v2_ppgae_params.pkl"])
        if ARM_B_PARAMS.exists():
            run(["colab", "--auth", "adc", "upload", "--session", sess, str(ARM_B_PARAMS), "/content/actor_params_B.pkl"])
        bplus_path = Path(args.bplus_params)
        if bplus_path.exists():
            run(["colab", "--auth", "adc", "upload", "--session", sess, str(bplus_path), "/content/actor_params_Bplus.pkl"])

        cmd_list = [
            "python3", "-u", "/content/phase2c_arm_bplusplus.py",
            "--train-seconds", str(args.train_seconds),
            "--eval-seeds", str(args.eval_seeds),
            "--v2-params", "/content/v2_ppgae_params.pkl",
            "--out-dir", "/content/out",
        ]
        if ARM_B_PARAMS.exists():
            cmd_list += ["--arm-b-params", "/content/actor_params_B.pkl"]
        if bplus_path.exists():
            cmd_list += ["--arm-bplus-params", "/content/actor_params_Bplus.pkl"]
        cmd_list += list(args.extra_args)

        xla_flags = "--xla_gpu_triton_gemm_any=True --xla_gpu_enable_latency_hiding_scheduler=true"
        remote_driver = (
            "import subprocess, os\n"
            "env = dict(os.environ,\n"
            "    XLA_PYTHON_CLIENT_PREALLOCATE='false',\n"
            "    JAX_COMPILATION_CACHE_DIR='/content/jax_cache',\n"
            "    JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES='all',\n"
            f"    XLA_FLAGS={xla_flags!r},\n"
            ")\n"
            f"p = subprocess.Popen({cmd_list!r}, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n"
            "for line in p.stdout:\n"
            "    print(line, end='', flush=True)\n"
            "rc = p.wait()\n"
            "if rc != 0:\n"
            "    raise SystemExit(rc)\n"
        )
        exec_timeout = max(1500, args.train_seconds + 1200)
        run(
            ["colab", "--auth", "adc", "exec", "--session", sess, "--timeout", str(exec_timeout)],
            input_text=remote_driver,
            timeout=exec_timeout + 120,
        )

        for fname in (
            "phase2c_arm_bplusplus_report.json",
            "actor_params_Bplusplus.pkl",
            "critic_params_Bplusplus.pkl",
            "grp_params_Bplusplus.pkl",
            "grp_target_params_Bplusplus.pkl",
        ):
            try:
                run(["colab", "--auth", "adc", "download", "--session", sess, f"/content/out/{fname}", str(out_dir / fname)])
            except Exception as e:
                print(f"[DL] Note: {fname} skipped: {e}", flush=True)

        try:
            run(
                ["colab", "--auth", "adc", "exec", "--session", sess, "--timeout", "180"],
                input_text="import subprocess; subprocess.check_call(['tar', '-czf', '/content/jax_cache_out.tar.gz', '-C', '/content/jax_cache', '.']); print('Cache packed')",
                timeout=210,
            )
            run(["colab", "--auth", "adc", "download", "--session", sess, "/content/jax_cache_out.tar.gz", str(cache_tar)])
            print(f"[CACHE] Saved {cache_tar} ({cache_tar.stat().st_size // 1024} KB)", flush=True)
        except Exception as e:
            print(f"[CACHE] Save skipped: {e}", flush=True)
    finally:
        try:
            run(["colab", "--auth", "adc", "stop", "--session", sess], timeout=120)
        except Exception as e:
            print(f"Warning: stop failed: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
