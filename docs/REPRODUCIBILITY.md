# Reproducibility and experimental integrity

## What was verified in the private studies

- **Observation/legal-action guards:** acting-player observations, abstract action IDs, physical tile choices and engine legality were checked; model decision inputs intentionally exclude opponents' hidden hands and future wall.
- **Independent native replay:** stored action traces are independently replayed without rerunning the policy, checking legal actions, public state, scores and final ranks.
- **Cross-checking model decisions:** selected traces were additionally re-inferred against the frozen model to check decisions and action mappings; this does not mean *every* study used a full policy re-inference of *every* action.
- **Immutable inputs:** code versions/source hashes, initial checkpoints, evaluation seed blocks and experiment plans were pinned before comparisons; evaluation case IDs and stored artifacts were checked against those pins.
- **State preservation:** where specified, checkpoints captured optimizer, model pieces, Python/NumPy/Torch CPU/CUDA/seat RNG, progress and checkpoint dependency manifests. S22 reproduced the tested next batch byte-for-byte on a second Colab L4 VM. That is a scoped result, not a universal cross-hardware guarantee.
- **Lossless history:** S23 reconstructed the original bytes and SHA for 20 studied game histories after compression/storage round-trip. This does not certify all future logs.

## Avoid misleading counts

A paired evaluation rotates a chosen policy through the four player seats on a shared random wall block. Those four games can share correlated outcomes. The unit of resampling is normally a **wall seed / block** (and training root where appropriate), not every seat/game/action as an independent observation.

Examples:

- S24: 3 roots per method × 512 training hanchan and 1,792 development cases across initial and endpoints.
- FS7C: 4 policies × 128 development cases, with common 16 blocks / 2 frozen peer types / 4 seat rotations.
- FS8: 12 wall blocks / 48 diagnostic physical games; exploratory variance analysis, not rank/holdout proof.

A paired seed does not guarantee identical tile trajectories after policies diverge.

## Evidence, training and publication separation

The private archive stores raw histories, model weights, source manifests, checksum-linked artifacts, GPU ownership/cleanup receipts, restored-state evidence and cost ledgers. They are necessary for full replay, but **not published** here due size, third-party rights, private storage identifiers and security.

This repository includes **transcribed result tables and selected source implementations**. It is suitable for code review and independent critique of the documented methodology, **not independent bit-for-bit verification of the full experiments**.

Actual repeatable runs would additionally require:

1. Authorized compatible third-party model/checkpoint access and verified license terms.
2. The exact experiment source snapshot and configuration.
3. Correct native simulation/runtime versions and system dependencies.
4. Frozen source/initial-model/data fingerprints and separate development/holdout seeds.
5. A documented budget, save/recovery contract and observed job ownership.
6. Raw trace archives and independent replay/score audits.

Full hidden ground truth may be used offline to judge predictions, never as live policy input.

## Holdout discipline

The final held-out evaluation must remain sealed until a model, selection procedure, dataset, metric and decision boundary are chosen. "No statistically significant result" is not proof of equivalence. Confidence-interval plots from 3 roots and a few shared wall blocks are exploratory.

## How to review the code

The repo carries `verify.py`, a memory-model verification suite, training/data-audit code, browser-game tests, and hosted-agent safety checks. Some checks require external packages or unshipped model assets; see [provenance](PROVENANCE.md). Avoid reporting "all tests pass" without executing them on the matching environment and dependencies.
