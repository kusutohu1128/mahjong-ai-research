"""Colab T4 launcher for Phase 2 A/B/C trainer (phase2_ab_trainer.py)."""

import argparse
import os
import subprocess
import sys
import uuid
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
V2_PARAMS = BASE_DIR / "run_ppo_v2_ppgae" / "mahjax_ppo_v1_params.pkl"


def run(cmd, input_text=None, timeout=1800):
    print(f"$ {' '.join(cmd)}", flush=True)
    p = subprocess.run(cmd, input=input_text, text=True, capture_output=False, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(cmd)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    ap.add_argument("--train-seconds", type=int, default=600)
    ap.add_argument("--eval-seeds", type=int, default=64)
    ap.add_argument("--gpu", default="T4")
    ap.add_argument("--out-subdir", default="phase2_ab_results")
    ap.add_argument("--extra-args", nargs=argparse.REMAINDER, default=[])
    args = ap.parse_args()

    out_dir = BASE_DIR / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_tar = BASE_DIR / f"jax_cache_{args.gpu.lower()}.tar.gz"
    sess = f"mj-p2-{uuid.uuid4().hex[:8]}"

    try:
        run(["colab", "--auth", "adc", "new", "--session", sess, "--gpu", args.gpu], timeout=240)
        run(
            ["colab", "--auth", "adc", "exec", "--session", sess, "--timeout", "300"],
            input_text=(
                "import subprocess, os\n"
                "os.makedirs('/content/jax_cache', exist_ok=True)\n"
                "subprocess.check_call(['pip', 'install', '-q', 'mahjax==0.3.3', 'optax'])\n"
                "print('Packages installed', flush=True)\n"
            ),
            timeout=330,
        )
        if cache_tar.exists():
            print(f"[CACHE] Uploading persisted XLA cache {cache_tar.name} ({cache_tar.stat().st_size // 1024} KB)...", flush=True)
            run(["colab", "--auth", "adc", "upload", "--session", sess, str(cache_tar), "/content/jax_cache.tar.gz"])
            run(
                ["colab", "--auth", "adc", "exec", "--session", sess, "--timeout", "120"],
                input_text="import subprocess; subprocess.check_call(['tar', '-xzf', '/content/jax_cache.tar.gz', '-C', '/content/jax_cache']); print('Cache restored')",
                timeout=150,
            )
        for fname in ("fast_mahjax.py", "mahjax_ppo_v1.py", "phase2_ab_trainer.py"):
            run(["colab", "--auth", "adc", "upload", "--session", sess, str(BASE_DIR / fname), f"/content/{fname}"])
        run(["colab", "--auth", "adc", "upload", "--session", sess, str(V2_PARAMS), "/content/v2_ppgae_params.pkl"])

        for arm in args.arms:
            cmd_list = [
                "python3", "-u", "/content/phase2_ab_trainer.py",
                "--arm", arm,
                "--train-seconds", str(args.train_seconds),
                "--eval-seeds", str(args.eval_seeds),
                "--v2-params", "/content/v2_ppgae_params.pkl",
                "--out-dir", "/content/out",
            ] + list(args.extra_args)
            remote_driver = (
                "import subprocess, os\n"
                "os.makedirs('/content/out', exist_ok=True)\n"
                "os.makedirs('/content/jax_cache', exist_ok=True)\n"
                "env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE='false', "
                "JAX_COMPILATION_CACHE_DIR='/content/jax_cache')\n"
                f"p = subprocess.Popen({cmd_list!r}, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n"
                "for line in p.stdout:\n"
                "    print(line, end='', flush=True)\n"
                "rc = p.wait()\n"
                "if rc != 0:\n"
                "    raise SystemExit(rc)\n"
            )
            exec_timeout = max(1200, args.train_seconds + 900)
            run(
                ["colab", "--auth", "adc", "exec", "--session", sess, "--timeout", str(exec_timeout)],
                input_text=remote_driver,
                timeout=exec_timeout + 120,
            )
            for dl in (f"phase2_arm_{arm}_report.json", f"actor_params_{arm}.pkl"):
                run([
                    "colab", "--auth", "adc", "download", "--session", sess,
                    f"/content/out/{dl}", str(out_dir / dl),
                ])
            if arm in ("B", "C"):
                try:
                    run([
                        "colab", "--auth", "adc", "download", "--session", sess,
                        f"/content/out/grp_params_{arm}.pkl", str(out_dir / f"grp_params_{arm}.pkl"),
                    ])
                except Exception as e:
                    print(f"Note: grp_params_{arm}.pkl download skipped: {e}", flush=True)

        # Persist XLA compilation cache back to local disk for future sessions
        try:
            run(
                ["colab", "--auth", "adc", "exec", "--session", sess, "--timeout", "180"],
                input_text="import subprocess; subprocess.check_call(['tar', '-czf', '/content/jax_cache_out.tar.gz', '-C', '/content/jax_cache', '.']); print('Cache packed')",
                timeout=210,
            )
            run(["colab", "--auth", "adc", "download", "--session", sess, "/content/jax_cache_out.tar.gz", str(cache_tar)])
            print(f"[CACHE] Persisted XLA cache to {cache_tar} ({cache_tar.stat().st_size // 1024} KB)", flush=True)
        except Exception as e:
            print(f"[CACHE] Note: cache save skipped: {e}", flush=True)
    finally:
        try:
            run(["colab", "--auth", "adc", "stop", "--session", sess], timeout=120)
        except Exception as e:
            print(f"Warning: stop failed: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
