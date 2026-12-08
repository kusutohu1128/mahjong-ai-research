"""Provenance metadata recorded in result JSONs (trainer, pure-JAX ladder, external Mortal evaluator).

  sha256_file          SHA-256 of a file (None when absent).
  module_sha256s       SHA-256 of the shared core modules next to the entry script (absent files omitted).
  git_provenance       code commit + dirty flag of the checkout holding the script (None outside Git).
  mahjax_provenance    Mahjax / JAX versions and the environment id / round modes in use.
  lineage_provenance   parent checkpoint hashes + training seconds accumulated along the resume chain.

Never raises on missing Git, missing files or unreadable parent reports: provenance must not break a run.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ACTOR_CKPT = 'actor_params_Bplusplus_v2.pkl'
CRITIC_CKPT = 'critic_params_Bplusplus_v2.pkl'
TRAIN_REPORT = 'phase2d_arm_bplusplus_v2_report.json'
# Core modules whose code changes alter observations, decoding or training even when the entry script is unchanged.
CORE_MODULES = ('fast_mahjax.py', 'risk_decode.py', 'call_shanten.py', 'phase3_v4_modules.py',
                'phase4_v7_modules.py', 'phase2d_arm_bplusplus_v2.py', 'oracle_omniscient.py')


def sha256_file(path) -> str | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def module_sha256s(module_dir, names=CORE_MODULES) -> dict:
    """{file name: SHA-256} for every name in ``names`` that exists as a file in ``module_dir``."""
    d = Path(module_dir)
    out = {}
    for n in names:
        h = sha256_file(d / n)
        if h is not None:
            out[n] = h
    return out


def _git(work_dir, *args) -> str | None:
    try:
        r = subprocess.run(['git', '-C', str(work_dir), *args], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def git_provenance(work_dir) -> dict:
    head = _git(work_dir, 'rev-parse', 'HEAD')
    if not head or not head.strip():
        return {'git_commit': None, 'git_dirty': None}
    status = _git(work_dir, 'status', '--porcelain')
    return {'git_commit': head.strip(), 'git_dirty': None if status is None else bool(status.strip())}


def mahjax_provenance(env_id: str = 'red_4p', round_modes=None) -> dict:
    import jax
    try:
        import mahjax
        mahjax_version = getattr(mahjax, '__version__', None)
    except ImportError:
        mahjax_version = None
    return {'mahjax_version': mahjax_version, 'jax_version': jax.__version__, 'env_id': env_id,
            'round_modes': list(round_modes) if round_modes else None}


def _train_report(run_dir: Path) -> dict | None:
    try:
        rep = json.loads((run_dir / TRAIN_REPORT).read_text())
    except (OSError, ValueError):
        return None
    return rep if isinstance(rep, dict) else None


def _resume_dir_of(rep: dict) -> str:
    feats = rep.get('features') if isinstance(rep.get('features'), dict) else {}
    resume = feats.get('resume') if isinstance(feats.get('resume'), dict) else {}
    args = rep.get('args') if isinstance(rep.get('args'), dict) else {}
    return resume.get('dir') or args.get('resume_dir') or ''


def lineage_provenance(resume_dir, cur_train_sec: float) -> dict:
    """Hash the parent checkpoint and sum `train_sec_used` over the parent and every ancestor reachable through
    the reports' recorded resume directory. `lineage_chain_complete` is False when an ancestor report is missing
    or unreadable (the sum then covers only the reachable part) or when the chain loops."""
    cur = round(float(cur_train_sec), 1)
    if not resume_dir:
        return {'parent_dir': None, 'parent_actor_sha256': None, 'parent_critic_sha256': None,
                'parent_cumulative_train_sec': 0.0, 'cumulative_lineage_train_sec': cur,
                'lineage_chain_complete': True}
    parent = Path(resume_dir)
    total, complete, seen = 0.0, True, set()
    d: Path | None = parent
    while d is not None:
        key = str(d.resolve())
        if key in seen:
            complete = False
            break
        seen.add(key)
        rep = _train_report(d)
        sec = rep.get('train_sec_used') if rep else None
        if not isinstance(sec, (int, float)) or isinstance(sec, bool):
            complete = False
            break
        total += float(sec)
        nxt = _resume_dir_of(rep)
        d = Path(nxt) if nxt else None
    total = round(total, 1)
    return {'parent_dir': str(resume_dir), 'parent_actor_sha256': sha256_file(parent / ACTOR_CKPT),
            'parent_critic_sha256': sha256_file(parent / CRITIC_CKPT),
            'parent_cumulative_train_sec': total, 'cumulative_lineage_train_sec': round(total + cur, 1),
            'lineage_chain_complete': complete}
