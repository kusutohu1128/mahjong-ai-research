# Pre-Registration: Experiment T1' (2026-12-04 JST)

Written and frozen BEFORE launching GPU training, following `AGENTS.md` (D-23..D-26, Seed Ledger, and Fable 5.2 pre-training audit).

## 1. One-Line Specification (D-23)
- **Comparison**: `T1'-Treat` (`--train-call-shanten-guard advance_or_tenpai`) vs `T1'-Ctrl` (`--train-call-shanten-guard off`), both resumed from `step5_pool_45m` with `--obs-version v6` (68-dim zero-row warm-start), E1-fixed `risk_decode.py`, and `OPEN_KAN` excluded from `anc_o == 5` boost.
- **Single variable changed between arms (D-24)**: `--train-call-shanten-guard` (`off` vs `advance_or_tenpai`). Note: `advance_or_tenpai` constrains the legal action space across all seats in `collect` (learner, PFSP snapshots, `anc` variants) and `side_run` as a population-level constraint; individual seat contributions are bundled by design.
- **Compute budget**: `2,700` training seconds (45 min, excluding JIT & eval) per arm on the same local RTX 3080 Ti, sequentially with exclusive GPU access; training seed `20261207` (1-seed provisional screening; seed `20261208` reserved in `SEED_LEDGER.md` for replication if non-null).
- **Pre-registered evaluation & criteria**:
  1. **Descriptive mechanism check on `T1'-Ctrl`** (not a pure `v6`-only causal test since continued training is bundled): compare `it=1` `lrn_nonadv_call_rate` against pooled `lrn_nonadv_calls / lrn_calls` over `train_sec in [2400, 2700]`.
  2. **Primary external criterion (`Dev-1000`, `seed_start=1,100,000`, `seed_key=2026120501`, 1,000 blocks = 4,000 hanchans vs 3x Mortal V4)**: evaluate BOTH `T1'-Treat` and `T1'-Ctrl` under the identical inference setting (`--risk-alpha 60.0 --call-shanten-guard advance_or_tenpai`). Co-adaptation gain is supported (provisional 1-seed) if paired block-bootstrap 95% CI of `mean_rank(T1'-Treat) - mean_rank(T1'-Ctrl)` excludes `0` (`< 0`); intervals including `0` are reported as inconclusive (MDE ~0.06).
