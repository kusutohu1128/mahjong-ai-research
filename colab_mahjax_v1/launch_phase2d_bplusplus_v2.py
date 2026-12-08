"""Colab L4/T4 launcher for Phase 2D Arm B++ v2 (phase2d_arm_bplusplus_v2.py: river cross-attention + anchor mixing)
with XLA flags & a persistent JAX cache (jax_cache_bplusplus_v2[_<tag>]_<gpu>.tar.gz).

Model / obs scaling goes through --extra-args, e.g. the Arm B++ v3 2M-param run:
    python launch_phase2d_bplusplus_v2.py --gpu L4 --train-seconds 2700 --out-subdir phase2d_bplusplus_v3_2m_2700s \
        --extra-args --obs-version v4 --d-model 192 --n-blocks 8 --hidden 384 --attn-heads 6 --attn-dk 16
--cache-tag auto (default) keeps the legacy cache file for the original 820k v3 config and derives a separate tag
(e.g. v4_d192x8_h384_a6x16) for anything else, so a 2M v4 run never overwrites the 820k cache.
"""

import argparse
import subprocess
import sys
import uuid
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
V2_PARAMS = BASE_DIR / "run_ppo_v2_ppgae" / "mahjax_ppo_v1_params.pkl"
ARM_B_PARAMS = BASE_DIR / "phase2_ab_600s" / "actor_params_B.pkl"
CHAMPION_PARAMS = BASE_DIR / "phase2c_bplusplus_v12_1800s" / "actor_params_Bplusplus.pkl"  # previous champion (B++ v1.2)
ANCHOR_PARAMS = BASE_DIR / "phase2b_bplus_1800s" / "actor_params_Bplus.pkl"  # frozen call-style anchor


# trainer defaults (phase2d_arm_bplusplus_v2.parse_args); LEGACY_ARCH = the config the untagged cache was built for
TRAINER_DEFAULTS = {"obs_version": "v4", "d_model": 128, "n_blocks": 6, "hidden": 256, "attn_heads": 4, "attn_dk": 16}
LEGACY_ARCH = {**TRAINER_DEFAULTS, "obs_version": "v3"}
ORACLE_OBS_VERSION = "v7_oracle"  # == oracle_omniscient.ORACLE_OBS_VERSION (OMNISCIENT cheat experiment)
RESUME_FILES = ("actor_params_Bplusplus_v2.pkl", "critic_params_Bplusplus_v2.pkl", "grp_params_Bplusplus_v2.pkl",
                "grp_target_params_Bplusplus_v2.pkl")


def arch_from_extra_args(extra):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--obs-version", default=TRAINER_DEFAULTS["obs_version"])
    for k in ("d_model", "n_blocks", "hidden", "attn_heads", "attn_dk"):
        p.add_argument("--" + k.replace("_", "-"), type=int, default=TRAINER_DEFAULTS[k])
    known, _ = p.parse_known_args(list(extra))
    return vars(known)


def v7_arch_from_extra_args(extra):
    """{'v7_n_blocks', 'v7_ffn_dim'} when --use-v7-actor is among the extra args (trainer defaults 5 / 288), else None."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--use-v7-actor", action="store_true")
    p.add_argument("--v7-n-blocks", type=int, default=5)
    p.add_argument("--v7-ffn-dim", type=int, default=288)
    known, _ = p.parse_known_args(list(extra))
    return {"v7_n_blocks": known.v7_n_blocks, "v7_ffn_dim": known.v7_ffn_dim} if known.use_v7_actor else None


def is_oracle_extra_args(extra):
    return arch_from_extra_args(extra)["obs_version"] == ORACLE_OBS_VERSION


def cache_tag_for(tag, extra):
    if tag != "auto":
        return tag
    a = arch_from_extra_args(extra)
    v7 = v7_arch_from_extra_args(extra)
    if a == LEGACY_ARCH and v7 is None:
        return ""
    base = f"{a['obs_version']}_d{a['d_model']}x{a['n_blocks']}_h{a['hidden']}_a{a['attn_heads']}x{a['attn_dk']}"
    if v7 is not None:  # the v7 Tile-Transformer ignores --n-blocks; its depth / FFN width come from --v7-*
        base += f"_v7tx{v7['v7_n_blocks']}f{v7['v7_ffn_dim']}"
    return base


def run(cmd, input_text=None, timeout=1800):
    print(f"$ {' '.join(cmd)}", flush=True)
    p = subprocess.run(cmd, input=input_text, text=True, capture_output=False, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(cmd)}")


def allocate_session(gpu_order):
    last_err = None
    for gpu in gpu_order:
        sess = f"mj-bpp2-{gpu.lower()}-{uuid.uuid4().hex[:6]}"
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
    ap.add_argument("--no-gpu-fallback", action="store_true", help="Require exact --gpu without falling back to smaller GPUs")
    ap.add_argument("--out-subdir", default="phase2d_bplusplus_v2_600s")
    ap.add_argument("--bplus-params", default=str(CHAMPION_PARAMS), help="previous champion (head-to-head eval)")
    ap.add_argument("--anchor-params", default=str(ANCHOR_PARAMS), help="frozen call-style anchor opponent")
    ap.add_argument("--anchor-frac", type=float, default=0.15)
    ap.add_argument("--cache-tag", default="auto",
                    help="JAX cache file tag: 'auto' (derived from --extra-args arch/obs; legacy name for the 820k v3 "
                         "config), '' (legacy name) or any string -> jax_cache_bplusplus_v2_<tag>_<gpu>.tar.gz")
    ap.add_argument("--resume-dir", default="",
                    help="local dir with actor/critic/grp[/grp_target]_params_Bplusplus_v2.pkl -> uploaded to "
                         "/content/resume and passed as --resume-dir (continuation run)")
    ap.add_argument("--extra-args", nargs=argparse.REMAINDER, default=[])
    args = ap.parse_args()

    if is_oracle_extra_args(args.extra_args):
        # Keep OMNISCIENT cheat checkpoints out of fair-looking result directories.
        if "oracle" not in args.out_subdir.lower():
            raise ValueError(f"--extra-args --obs-version {ORACLE_OBS_VERSION} requires an --out-subdir containing 'oracle' "
                             f"(got {args.out_subdir!r})")
        print(f"[LAUNCH] !!! OMNISCIENT ORACLE CHEAT RUN ({ORACLE_OBS_VERSION}) -> {args.out_subdir} !!!", flush=True)
    out_dir = BASE_DIR / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    resume_files = []
    if args.resume_dir:
        rd = Path(args.resume_dir)
        for fname in RESUME_FILES:
            if (rd / fname).exists():
                resume_files.append(rd / fname)
            elif fname != "grp_target_params_Bplusplus_v2.pkl":  # grp_target is optional (falls back to grp)
                raise FileNotFoundError(f"--resume-dir {rd}: required checkpoint {fname} missing")
        print(f"[LAUNCH] resume from {rd}: {[p.name for p in resume_files]}", flush=True)
    if args.no_gpu_fallback:
        gpu_order = [args.gpu]
    elif args.gpu == "A100":
        gpu_order = ["A100", "L4", "T4"]
    elif args.gpu == "L4":
        gpu_order = ["L4", "T4"]
    else:
        gpu_order = [args.gpu]
    sess, actual_gpu = allocate_session(gpu_order)
    tag = cache_tag_for(args.cache_tag, args.extra_args)
    cache_tar = BASE_DIR / f"jax_cache_bplusplus_v2_{tag + '_' if tag else ''}{actual_gpu.lower()}.tar.gz"
    print(f"[LAUNCH] arch/obs={arch_from_extra_args(args.extra_args)} cache={cache_tar.name}", flush=True)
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
            "phase2d_arm_bplusplus_v2.py",
            "phase3_v4_modules.py",
            "phase3_moe_modules.py",
            "phase4_v7_modules.py",
            "oracle_omniscient.py",
            "crn_branch_module.py",
            "risk_decode.py",
            "call_shanten.py",
            "provenance_meta.py",
        ):
            run(["colab", "--auth", "adc", "upload", "--session", sess, str(BASE_DIR / fname), f"/content/{fname}"])
        run(["colab", "--auth", "adc", "upload", "--session", sess, str(V2_PARAMS), "/content/v2_ppgae_params.pkl"])
        if ARM_B_PARAMS.exists():
            run(["colab", "--auth", "adc", "upload", "--session", sess, str(ARM_B_PARAMS), "/content/actor_params_B.pkl"])
        bplus_path = Path(args.bplus_params)
        if bplus_path.exists():
            run(["colab", "--auth", "adc", "upload", "--session", sess, str(bplus_path), "/content/actor_params_champion.pkl"])
        anchor_path = Path(args.anchor_params)
        if anchor_path.exists():
            run(["colab", "--auth", "adc", "upload", "--session", sess, str(anchor_path), "/content/actor_params_anchor.pkl"])
        else:
            print(f"[LAUNCH] WARNING: anchor {anchor_path} not found -> anchor mixing OFF", flush=True)
        if resume_files:
            run(["colab", "--auth", "adc", "exec", "--session", sess, "--timeout", "60"],
                input_text="import os; os.makedirs('/content/resume', exist_ok=True); print('resume dir ready')",
                timeout=90)
            for p in resume_files:
                run(["colab", "--auth", "adc", "upload", "--session", sess, str(p), f"/content/resume/{p.name}"])

        cmd_list = [
            "python3", "-u", "/content/phase2d_arm_bplusplus_v2.py",
            "--train-seconds", str(args.train_seconds),
            "--eval-seeds", str(args.eval_seeds),
            "--v2-params", "/content/v2_ppgae_params.pkl",
            "--out-dir", "/content/out",
        ]
        if ARM_B_PARAMS.exists():
            cmd_list += ["--arm-b-params", "/content/actor_params_B.pkl"]
        if bplus_path.exists():
            cmd_list += ["--arm-bplus-params", "/content/actor_params_champion.pkl"]
        if anchor_path.exists():
            cmd_list += ["--anchor-params", "/content/actor_params_anchor.pkl", "--anchor-frac", str(args.anchor_frac)]
        if resume_files:
            cmd_list += ["--resume-dir", "/content/resume"]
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
        exec_timeout = max(1800, args.train_seconds + 1800)  # 2-3 h runs (7200-10800 s) + JIT/eval headroom
        run(
            ["colab", "--auth", "adc", "exec", "--session", sess, "--timeout", str(exec_timeout)],
            input_text=remote_driver,
            timeout=exec_timeout + 120,
        )

        for fname in (
            "phase2d_arm_bplusplus_v2_report.json",
            "actor_params_Bplusplus_v2.pkl",
            "critic_params_Bplusplus_v2.pkl",
            "grp_params_Bplusplus_v2.pkl",
            "grp_target_params_Bplusplus_v2.pkl",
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
