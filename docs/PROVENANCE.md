# Provenance, disclosure limits, dependencies and rights

## Where this comes from

This public repository consolidates selected original code and a research narrative from a **larger private working tree** on the project owner's machine. It is not a mirror of that working tree. The research archive had many dated phase documents, machine-readable run receipts, notebooks and historical debugging logs. The Nov 15 overview and Nov 17 critical review are the main integration inputs.

### Origin categories

| Public content | Internal source family | Publication treatment |
| --- | --- | --- |
| `mahjong_ai.py`, baseline / verification | Initial local project, 2026-10-26 | Direct original source snapshot |
| `transformer_v1/`, `scaling_v2/` | Event-memory architecture and size comparison | Selected original `.py` files |
| `training_v4/`, `training_v5/` | Teacher distillation and student-state pass | Selected original Python source, no weights or corpus |
| `distributed_v3/` | Distributed protocol/evidence checks | Selected source, no hosted worker scripts |
| `browser_game/` | UI, adapter, replay, test harness | Selected code and attributable SVG assets only |
| `jev_agent/` | Hosted agent prototypes, committee and exams | Original `.py` files and tests, no private results/credentials |
| `experiments/fs7/`, `experiments/fs9/` | Later fixed-protocol study | Select policy, contract and analysis source; **not full runners** |
| `docs/*.md` and `data/experiment_index.csv` | Dated study reports, critical review, archived calculations | Newly consolidated public summaries; transcribed figures |

The original project had approximately **27 files under its docs directory**, **561 under its research directory**, and **931 Markdown files in a separate Codex research task tree** at inspection time. Many of those are duplicate historical checkpoints and operational notes. Those numbers are inventory counts, **not the number of documents republished here**.

## Why raw artifacts are not all public

- No API tokens, `.env` files, raw cloud receipts, storage identifiers, account-specific paths, provider access credentials or sensitive live-operator records.
- No model `.pt`, `.pth`, checkpoints, raw training datasets, private game traces, internal storage backup shards or complete cloud archives.
- No vendored Mortal code or third-party checkpoint binaries. They have independent rights and redistribution requirements. This project is **not** a license grant for external models or datasets.
- Public model reference / research result is not proof of rights to redistribute model weights.
- Some scripts require those omitted dependencies and are therefore **source for examination**, not a complete runnable reproduction kit.

Do not misrepresent this source snapshot as a fully runnable S24/FS9 study. Reviewers can examine the algorithms and tests, and the reported experiment outcomes, but full bitwise reproduction requires private evidence and licensed dependencies.

## Dependency notes

- RiichiEnv: https://github.com/smly/RiichiEnv
- Mortal upstream: https://github.com/Equim-chan/Mortal
- Third-party public checkpoint used as one opponent/study initializer: sourced separately, not redistributed.
- Tiles: `browser_game/static/tiles-LICENSE-NOTE.txt` attributes OFL-derived glyph outlines. No fonts are included.
- PyTorch, NumPy and `mahjong` versions: `requirements.txt`

Source is published for technical review and evaluation. **No project-wide open-source license is granted** by this showcase. Dependencies and individual assets retain their own applicable rights.

## Claims deliberately not made

We do not claim a proven self-trained improvement over the frozen benchmark, a verified 1.5s p99 decision latency, complete independent reproduction from this repository alone, or that the browser game's public opponent is our own trained policy. We also do not claim a closed/finished FS9 study.

The best entrypoints for reviewing any headline claim are [RESULTS](RESULTS.md), [FAILURE_ANALYSIS](FAILURE_ANALYSIS.md), and [REPRODUCIBILITY](REPRODUCIBILITY.md).

## December 2 extension

The new `colab_mahjax_v1/` source and selected numerical reports, `research_os/` source and mock tests, and the Dec 2 research summary come from the current private working tree. Local absolute launcher paths were made relative. Mahjax 0.3.3 is an external dependency (upstream Apache-2.0); no vendor tree is included. Original private weights, full logs, frozen real specs and cloud receipts remain excluded. The November documents above retain their original cutoff. Current results and TPU research plans are in [MAHJAX_RESEARCH_20261202.md](MAHJAX_RESEARCH_20261202.md).

## December 3 extension

Selected B++ training/diagnostic/evaluation sources and sanitized numerical results are added. Machine-local paths were replaced with portable paths or placeholders; per-game records and wall-seed lists were omitted. The TPU benchmark workload was extracted without its cloud account configuration or provisioning wrapper. TPU performance values are transcribed from the internal December 3 progress report, not independently rerun. The December 2 reports are historical. See [December 3 findings](MAHJAX_RESEARCH_20261203.md).

## December 4 extension

Updated B++ trainer/launcher/v4 module sources, the new Soft-MoE module (`phase3_moe_modules.py`), pure-JAX 4,096-game internal ladder evaluator (`eval_ladder_mahjax.py`), foundation test script (`test_step2_foundation.py`), and sanitized numerical reports under `colab_mahjax_v1/results/20261204/` are added. Machine-local paths are replaced with `<WORKSPACE>` or portable relative paths, and per-game records and wall-seed lists are omitted from external evaluation JSONs. Earlier December 2 and December 3 summaries remain as historical snapshots. See [December 4 findings](MAHJAX_RESEARCH_20261204.md).

## December 4 corrections

After an external code review, `risk_decode.py` (single shared risk-decoding implementation), `check_risk_decode.py` and `paired_block_diff.py` were added, the CRN documentation was corrected, and [ERRATA](ERRATA.md) was created. Published result JSONs were not altered.

`provenance_meta.py` was then added so that new result JSONs record the code commit, script / checkpoint SHA-256, Mahjax / JAX versions and (for training) the resume lineage with cumulative training time ([E5](ERRATA.md)). `provenance.lineage.parent_dir` is a machine-local path and is sanitized like `args` before publication. The [seed ledger](SEED_LEDGER.md) records every evaluation seed range and its status.

Later on December 4, the D-26 log-diagnosis summaries, the D1 call-guard reports, the two `T1'` training reports, the `T1'` ladder, the three Dev-1000 external evaluations and two bridge self-test records (`self_test: true`) were added under `colab_mahjax_v1/results/20261204/`, together with the [`T1'` pre-registration](PREREG_T1_PRIME_20261204.md). They follow the same sanitization: `<WORKSPACE>` for machine-local paths in `args`, `actor` / `mortal` paths, `features.resume.dir` and `provenance.lineage.parent_dir`; `<LOCAL_LOG_DIR>` for `--keep-logs`; and removal of per-game records (`games`), wall-seed lists (`block_seeds`) and `bridge.fallback_examples` from libriichi reports, keeping `block_ranks` / `block_pts` so that `paired_block_diff.py` gives the same output as on the unsanitized sources. No other field was changed.

## December 5–6 extension

Updated `call_shanten.py` (guard v2 `advance_normal_or_yakuhai`), `crn_branch_module.py`, `phase2d_arm_bplusplus_v2.py`, deep Dev-1000 diagnostic scripts (`diag_dev1000_deep.py`, `test_diag_dev1000_deep.py`, `diag_yaku_audit_dev1000.py`, `diag_phase0_opus_followup.py`, `diag_d0e_early_rule.py`), and the RiichiLab online client (`riichilab_bot.py`, `test_riichilab_bot.py`) are added from the working tree. Sanitized numerical reports for Dev-1000 R1–R4, T2a, T2b (both training reports and external evaluations), D0-b, Phase 0 Q-regret / saturation / yaku diagnostics, and the RiichiLab validation match are published under `colab_mahjax_v1/results/20261206/` using the same sanitization rules as December 4. Private model weights, raw game logs, and RiichiLab credentials remain excluded. See [MAHJAX_RESEARCH_20261206.md](MAHJAX_RESEARCH_20261206.md).
