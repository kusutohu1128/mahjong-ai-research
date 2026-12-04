# 2026-12-04 研究進捗 / Research update

> **訂正 (2026-12-04 午後)**: 本ページの学習ラン（`v5` 系すべて・`v6-MoE`・`step4〜6`）は、学習時の「自己由来守備相手」のリスク減点がツモ切りに掛かっていない不具合（[ERRATA E1](ERRATA.md)）の影響下で学習されている。評価手順と評価値そのものは正しいが、相手構成が設計どおりでなかった。再学習は未実施。CRNの「不偏」という記述も誤りだった（[E3](ERRATA.md)）。

## 現在地

外部人間牌譜や既存AIの蒸留を使わない純ゼロベースJAX自己対戦系統を継続。12月3日深夜〜12月4日にかけて、強化版CRN継続学習（`v5` CRN強化・2時間）、4-Expert Soft-MoE試作（`v6-MoE`・363.5万パラメータ・L4 60分）、4,096半荘の純JAX内部Duplicateラダー（`eval_ladder_mahjax.py`）、学習率上限とリセットプール倍率の統制比較（`step4_ctrl` vs `step4_treat`）、および自己生成の多様対戦相手プール学習（`step5_pool` / `step6_pool_fcall25`）を実施した。

また、従来の開発seed群（`seed_start=1000000`）とは牌山が重複しない**未使用Holdout 400半荘（`seed_start=2000000`、100牌山×4席回転）**による対3×Mortal V4評価を実施し、`step5_pool` が推論時リスク調整なし（`alpha=0`）で平均順位 2.7975、リスク調整あり（`alpha=60`）で平均順位 2.7900（順位点 -21.15、和了率 17.77%、放銃率 13.15%、副露率 28.18%）を記録した。基準2.50（Mortal V4互角）には未達であり、Holdout上の `step5_pool` と `crnv2_2h` の対応付き差も95%区間が0を含む。Holdoutは開発結果を見たあとに選んだ2モデル×2推論設定の計4回だけ回しており、上の値はその中の最良値である。`v5` 初期45分モデルはHoldoutで評価していない。

**内部ラダーと外部成績は一致していない。** 内部ラダーでは `v5初期 < crnv2_2h < step5_pool` の順に有意差が出ているが、対Mortal V4の開発400半荘では `step5_pool` は `v5` 初期45分に対し `alpha=0` で対応付き差 -0.0250（95%区間 [-0.1675, +0.1200]）、`alpha=60` では +0.0550（[-0.0775, +0.1850]、点推定は悪化）で、改善は確認できない。内部ラダーは同系統モデル間の相対指標であり、外部棋力の代用にはならない。

## 外部エンジンの対戦評価（libriichi・400半荘 Duplicate）

候補1席 vs 凍結Mortal V4 3席、100牌山seed×4席回転＝400半荘。平均順位は低いほど良い。天鳳風順位点は `[90, 45, 0, -135]`。全件で `fallback_count = 0`、手牌・対象トラッカー不一致 `0`。

### 未使用Holdout（`seed_start=2000000`・100牌山×4席＝400半荘）

| モデル | 推論設定 | 平均順位 | 95% bootstrap CI | 順位点/半荘 | 和了率 (打点) | 放銃率 | 立直率 / 副露率 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `v5` CRN強化 2h (`crnv2_2h`) | `alpha=0` | 2.8250 | [2.7200, 2.9300] | -24.08 | 16.98% (7,699) | 15.75% | 31.75% / 19.82% |
| `v5` CRN強化 2h (`crnv2_2h`) | `alpha=60` | 2.8325 | [2.7325, 2.9300] | -22.39 | 16.93% (7,573) | 14.14% | 31.35% / 20.56% |
| `step5_pool` 45m | `alpha=0` | 2.7975 | [2.7050, 2.8900] | -23.74 | 17.83% (7,112) | 14.01% | 27.97% / 27.82% |
| `step5_pool` 45m | `alpha=60` | 2.7900 | [2.6925, 2.8900] | -21.15 | 17.77% (7,031) | 13.15% | 27.27% / 28.18% |

- 同一100 Holdoutブロック上の対応付き差（`step5_pool − crnv2_2h`、10,000回 percentile bootstrap、seed `20261204`）：
  - `alpha=0`：平均順位差 **-0.0275**（95%区間 `[-0.1600, +0.1000]`）、順位点差 **+0.34**（`[-10.46, +11.25]`）
  - `alpha=60`：平均順位差 **-0.0425**（95%区間 `[-0.1700, +0.0850]`）、順位点差 **+1.24**（`[-9.79, +12.04]`）
- いずれも95%区間が0を含み、外部Holdout上での有意な改善確定とはいえない。一方、`step5_pool` では副露率が `19.8〜20.6% → 27.8〜28.2%` へ増加し、立直過多の緩和（`31.4〜31.8% → 27.3〜28.0%`）と放銃率の低下（`14.14% → 13.15%`、`alpha=60`）が観測された。
- `step5_pool`（`alpha=60`）の推論bridgeレイテンシは per-decision `p50 = 1.746ms` / `p99 = 4.033ms`、初回JIT等を含むbatch最大時間は `2576.788ms` であり、全ターン1.5秒保証とは区別する。

### 開発評価（`seed_start=1000000`・100牌山×4席＝400半荘）

| モデル | 推論設定 | 平均順位 | 95% bootstrap CI | 順位点/半荘 | 和了率 (打点) | 放銃率 | 立直率 / 副露率 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `v5` 初期 45m | `alpha=0` | 2.9275 | [2.8200, 3.0300] | -35.66 | 16.85% (7,728) | 17.71% | 33.10% / 15.03% |
| `v5` 初期 45m | `alpha=60` | 2.8050 | [2.6975, 2.9125] | -24.75 | 16.99% (7,656) | 15.53% | 32.24% / 14.54% |
| `v5` CRN初版 90m | `alpha=0` | 2.9225 | [2.8249, 3.0200] | -33.64 | 15.65% (7,530) | 14.99% | 29.70% / 18.62% |
| `v5` CRN強化 2h (`crnv2_2h`) | `alpha=0` | 2.8550 | [2.7499, 2.9625] | -29.02 | 17.02% (7,434) | 16.76% | 30.78% / 19.19% |
| `v5` CRN強化 2h (`crnv2_2h`) | `alpha=60` | 2.8300 | [2.7250, 2.9350] | -24.98 | 16.89% (7,578) | 15.10% | 30.53% / 19.87% |
| `v6-MoE` 3.64M (L4 60m) | `alpha=60` | 2.8550 | [2.7525, 2.9550] | -28.57 | 16.21% (7,961) | 13.99% | 30.77% / 18.18% |
| `step5_pool` 45m | `alpha=0` | 2.9025 | [2.8000, 3.0025] | -31.84 | 17.29% (7,200) | 15.96% | 27.83% / 27.34% |
| `step5_pool` 45m | `alpha=60` | 2.8600 | [2.7625, 2.9550] | -27.90 | 17.61% (7,172) | 15.16% | 28.01% / 27.71% |

開発seedを再利用した比較であり、単独でのモデル採択根拠にはしない。Dev上では `v5` 初期45m（`alpha=60`）が2.8050、リスク調整なし（`alpha=0`）では `crnv2_2h` が2.8550（`v5` 初期45mの2.9275に対し対応付き差 `-0.0725`、CI `[-0.2100, +0.0625]`）となった。`v6-MoE`（4-Expert Soft-MoE・3,635,489パラメータ）はL4 60分（+148,387局）で平均和了打点 `7,961`、per-decision `p50 = 2.370ms` / `p99 = 6.003ms` を記録した。

## 純JAX内部4,096半荘ラダー評価（`eval_ladder_mahjax.py`）

`seed_base=70000000` の1,024牌山×4席回転＝4,096半荘（1v3 Duplicate、すべて `risk_alpha=0.0`）により、約0.03順位差を高検出力で検証した。同一シミュレータ内の相対強さであり、外部Mortal戦の成績と自動一致するものではない。

| 挑戦者 vs 基準 (3席) | 平均順位 | 95% bootstrap CI | 順位点/半荘 | `p` (vs 2.5) | 要点 |
| --- | ---: | --- | ---: | ---: | --- |
| `crnv2_2h` vs `v5` 初期45m | **2.3859** | [2.3536, 2.4179] | +8.28 | <0.0001 | 強化CRN継続学習が初期45mに有意勝利 |
| `step4_treat` vs `step4_ctrl` | **2.3672** | [2.3341, 2.3997] | +8.78 | <0.0001 | `adaptive_kl_max_lr` 抑制 (`0.0006→0.0002`) + `reset_pool_mult` 6倍が完勝 |
| `step4_ctrl` vs `crnv2_2h` | 2.5475 | [2.5169, 2.5780] | -2.05 | 0.0028 | 高上限LRの対照条件は有意に退行 |
| `step4_treat` vs `crnv2_2h` | 2.4852 | [2.4534, 2.5179] | +1.74 | 0.3838 | 退行を解消し互角以上 |
| **`step5_pool` vs `crnv2_2h`** | **2.4540** | [2.4235, 2.4849] | **+4.09** | **0.0036** | 自己生成多様プール（`self_yaku_call` / `self_sel_riichi` 各15%）が有意勝利 |
| `step5_pool` vs `step4_treat` | 2.4890 | [2.4570, 2.5200] | +1.30 | 0.4942 | 有意差なし |
| `step6_pool_fcall25` vs `crnv2_2h` | 2.4786 | [2.4475, 2.5106] | +1.77 | 0.1894 | 強制役鳴き25%混合は `step5_pool` より弱い点推定 |
| `step6_pool_fcall25` vs `step5_pool` | 2.4800 | [2.4479, 2.5115] | +0.67 | 0.2050 | 統計的有意差なし |
| `step6_pool_fcall25` vs `step4_treat` | 2.4983 | [2.4646, 2.5300] | +0.25 | 0.9102 | 親モデルに対し差なし |
| `step6_pool_fcall25` 途中 (`it242`, 902秒) vs `crnv2_2h` | 2.4872 | [2.4554, 2.5192] | +2.18 | 0.4320 | 途中チェックポイント。有意差なし |

実行した10件すべてを掲載している。p値は10,000回bootstrapによるもので、`<0.0001` は「10,000回中0回」を意味する。10件とも同じ1,024牌山を再利用しており、多重比較の補正はしていない。ラダーは「挑戦者1 vs 基準3」の組ごとに相手が異なるため、数値は共通の尺度に乗っていない（非推移性があり得る）。同着は内部ラダーでは按分、libriichi側は席順で決まり、扱いが異なる。

## 自己対戦の継続実験サマリー

| 実験 | 計算機 | パラメータ数 | 当該段階の学習時間 | 局episode | 対初期PPO (`vs_v2`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `v5` CRN強化 2h (`crnv2_2h`) | RTX 3080 Ti | 2,219,427 | 7,200.6秒 | 692,473 | 1.8594 |
| `v6-MoE` CRN 60m | Colab L4 | 3,635,489 | 3,604.4秒 | 148,387 | 1.6836 |
| `step4_ctrl` 45m | RTX 3080 Ti | 2,219,427 | 2,702.1秒 | 316,154 | 1.8086 |
| `step4_treat` 45m | RTX 3080 Ti | 2,219,427 | 2,700.0秒 | 382,156 | 1.7266 |
| `step5_pool` 45m | RTX 3080 Ti | 2,219,427 | 2,701.4秒 | 388,489 | 1.7812 |
| `step6_pool_fcall25` 45m | RTX 3080 Ti | 2,219,427 | 2,702.1秒 | 390,813 | 1.7891 |

時間はJITコンパイルと評価を除く。局episodeは半荘数ではない。いずれも単一系統の継続チェックポイントを用いた実験であり、複数独立学習seedによる完全アブレーションは未実施。「当該段階の学習時間」は親チェックポイントまでの学習時間を含まない（次節）。

## 系統累積学習時間と対戦相手プール先行モデルの学習時間

各学習レポートの `train_sec_used`（JITコンパイル・評価を除く学習時間）を、`features.resume.dir` に記録された親ディレクトリを辿って合算した。`v5` 初期45mは `--resume-dir` なし（ランダム初期化）で、Phase 2のモデルからパラメータは継承していない。計算機はすべてRTX 3080 Ti。

| モデル | 学習ラン | 親 | 当該段階 `train_sec_used` | 系統累積 |
| --- | --- | --- | ---: | ---: |
| `v5` 初期 45m | `phase3_bplusplus_v5_local_2700s` | なし | 2,700.4秒 | 2,700.4秒（0.75時間） |
| `v5` +3h | `phase3_bplusplus_v5_cont3h` | `v5` 初期 45m | 10,800.6秒 | 13,501.0秒（3.75時間） |
| `v5` CRN初版 90m | `phase3_bplusplus_v5_crn_90m` | `v5` +3h | 5,402.3秒 | 18,903.3秒（5.25時間） |
| `v5` CRN強化 2h (`crnv2_2h`) | `phase3_bplusplus_v5_crn_v2_2h` | CRN初版 90m | 7,200.6秒 | 26,103.9秒（7.25時間） |
| `step4_ctrl` 45m | `step4_ctrl_45m` | `crnv2_2h` | 2,702.1秒 | 28,806.0秒（8.00時間） |
| `step4_treat` 45m | `step4_treat_45m` | `crnv2_2h` | 2,700.0秒 | 28,803.9秒（8.00時間） |
| **`step5_pool` 45m** | `step5_pool_45m` | `step4_treat` | 2,701.4秒 | **31,505.3秒（8.75時間）** |
| `step6_pool_fcall25` 45m | `step6_pool_fcall25_45m` | `step4_treat` | 2,702.1秒 | 31,506.0秒（8.75時間） |

各段階のJITコンパイル（114〜544秒）と定期評価の時間は含まない。`v6-MoE` CRN 60m（3,604.4秒、Colab L4）は親が `/content/resume` としか記録されておらず、系統を辿れない（親の学習時間は不明）。

学習ロールアウトまたは定期内部評価に登場する、`v5` 系統とは別に学習した先行モデルは以下。いずれもゼロから学習しており、`v5` 系統のパラメータには入っていない。

| 先行モデル | 学習ラン | 学習時間 | `v5` 系統での役割 |
| --- | --- | ---: | --- |
| B+ 30m | `phase2b_bplus_1800s` | 1,800.3秒（`train_sec_used`、Colab T4） | **学習ロールアウトの凍結相手**（call-style anchor、`--anchor-params`、`anchor_frac=0.2`：PFSP側の対局のうち20%で相手3席をB+が担当）。`v5` 初期45m〜`step4_*` の全段階で使用。`step5_pool` / `step6_pool_fcall25` 自体は `anchor_frac=0.0` だが、親の `step4_treat` までは使用 |
| B++ v1.2 30m | `phase2c_bplusplus_v12_1800s` | 1,806.5秒（`train_sec_used`、Colab T4） | 定期内部評価の相手（`vs_bplus`、"previous champion"）のみ |
| Phase 2 Arm B 10m | `phase2_ab_600s` | 601.6秒（`train_sec_used`、機種は `cuda:0` とのみ記録） | 定期内部評価の相手（`vs_armb`）のみ |
| PPO v2（per-player GAE） | `run_ppo_v2_ppgae` | 1,454.4秒（`elapsed_sec`：JITと途中評価を含む学習ループの壁時計。`train_sec_used` 欄なし） | 定期内部評価の相手（`vs_v2`）のみ |

学習時のPFSPスナップショットプール（`pool_size=24`）は学習中モデル自身の過去スナップショットであり、上の先行モデルは含まない。自己由来の守備・選択立直・役鳴き相手（`self_*_frac`）も学習中モデルから派生する。

- `step5_pool` の系統累積 31,505.3秒に、学習相手として使ったB+の1,800.3秒を加えると **33,305.6秒（9.25時間）**。
- さらに評価専用の3モデル（3,862.5秒、PPO v2のみ測り方が異なる）を加えると 37,168.1秒（10.32時間）。計算機と時間の測り方が混在するため、計算量の目安であって厳密な同一単位ではない。
- B++ v1.2の学習時に評価相手として読み込んだB+がどのファイルだったかは、当時のレポートが `/content/actor_params_Bplus.pkl` というパスしか記録していないため確定できない（ランチャー既定値は `phase2b_bplus_600s`、605.7秒）。

2026-12-04以降、学習・ラダー・外部評価の結果JSONには `provenance`（コードのGit commitとdirtyフラグ、スクリプトとチェックポイントのSHA-256、Mahjax/JAXのバージョン、環境ID）を、学習レポートにはさらに親チェックポイントのSHA-256と `cumulative_lineage_train_sec` を自動記録する（`colab_mahjax_v1/provenance_meta.py`）。上の表は既存のレポートから手作業で集計したもので、既存JSON自体は再生成していない。変更前に起動した `step7_pool_dora_2h`（`step5_pool` からの継続）のレポートにはこの欄は入らない。

## 検出力の目安

対応付きブロック差（1ブロック＝1牌山×4席）の標準偏差は、公開済み400半荘ペアで約0.65〜0.73だった（`paired_block_diff.py` で再計算可能）。標準偏差0.65・有意水準5%・検出力80%とすると、必要ブロック数は概算で以下になる。

| 検出したい平均順位差 | 必要ブロック数 | 半荘数 |
| ---: | ---: | ---: |
| 0.10 | 約330 | 約1,300 |
| 0.05 | 約1,300 | 約5,300 |
| 0.03 | 約3,700 | 約14,700 |

現在の100ブロック（400半荘）では約0.18未満の差は見分けられない。これまでの外部評価の差はすべてこの範囲内にある。

## 今後の焦点

1. **テスト時探索の活用**: 推論レイテンシは現在 `p99 ≈ 4.0ms/手` であり、目標上限 `1.5s/手` に対し余裕がある。重要分岐（立直/ダマ・副露判断・高脅威時の押し引き）に限定したテスト時PIMC/CRN先読みの効果を検証する。
2. **表現・報酬の改善と複数seed検証**: ドラ関連・攻撃効率（和了率 `17.8%` vs Mortal `23.3%`）のギャップを縮める学習改善、および複数独立seed・同一計算予算での厳密アブレーション。
3. **未使用Holdoutでの最終判定**: 開発時のハイパーパラメータ探索・推論補正選択と分離した未使用牌山での統計的判定を維持する。seed範囲の用途・状態と封印Holdoutの事前登録ルールは [Seed台帳](SEED_LEDGER.md) に記録する。12月4日のHoldout（`seed_start=2000000`）は4回実行したため退役済み。

## English summary

The December 4 experiments add a 2-hour strengthened CRN continuation (`crnv2_2h`), a 3.64M-parameter 4-expert Soft-MoE prototype (`v6-MoE`), a 4,096-game pure-JAX Duplicate internal ladder (`eval_ladder_mahjax.py`), a controlled learning-rate/reset-pool comparison (`step4_treat` vs `step4_ctrl`: mean rank 2.3672, p<0.0001), and self-generated diverse opponent-pool runs (`step5_pool`, `step6_pool_fcall25`). On the internal 4,096-game ladder, `step5_pool` beat `crnv2_2h` (mean rank 2.4540, 95% CI [2.4235, 2.4849], p=0.0036). On a separate 400-game external libriichi holdout (`seed_start=2000000`) against three frozen Mortal V4 opponents, `step5_pool` reached mean rank 2.7975 (`alpha=0`) and 2.7900 (`alpha=60`, -21.15 Tenhou pt/game, 17.77% win rate, 13.15% deal-in rate, 28.18% call rate), compared with 2.8250 / 2.8325 for `crnv2_2h`. Paired holdout differences (-0.0275 at `alpha=0`, CI [-0.1600, +0.1000]; -0.0425 at `alpha=60`, CI [-0.1700, +0.0850]) still include zero, and all policies remain weaker than the 2.50 equal-strength reference. The holdout was run four times after development selection, and the internal ladder gain of `step5_pool` is not confirmed against Mortal V4 on the development set (vs the v5 initial checkpoint: -0.025 at `alpha=0`, +0.055 at `alpha=60`). All v5-lineage runs are subject to [erratum E1](ERRATA.md). See [sanitized December 4 evidence](../colab_mahjax_v1/results/20261204/).

Training time per stage in the tables above excludes the parent checkpoints. Summing `train_sec_used` (JIT and evaluation excluded, RTX 3080 Ti) along the recorded resume chain gives 2,700.4 s for the v5 initial checkpoint, 26,103.9 s (7.25 h) for `crnv2_2h`, 28,803.9 s for `step4_treat` and 31,505.3 s (8.75 h) for `step5_pool` (v5 initial 2,700.4 + 3 h 10,800.6 + CRN 90 min 5,402.3 + CRN v2 2 h 7,200.6 + `step4_treat` 2,700.0 + `step5_pool` 2,701.4). The v5 lineage starts from random initialization. A separately trained B+ checkpoint (`phase2b_bplus_1800s`, 1,800.3 s on a Colab T4) was a frozen training opponent (call-style anchor, `anchor_frac=0.2`) in every stage up to `step4_*`; including it gives 33,305.6 s (9.25 h) for `step5_pool`. B++ v1.2 (1,806.5 s), Phase 2 Arm B (601.6 s) and PPO v2 (1,454.4 s wall clock including JIT and evaluation) were evaluation opponents only. The `v6-MoE` parent is recorded only as `/content/resume` and cannot be traced. From 2026-12-04 the trainer, the ladder and the external evaluator write a `provenance` block (Git commit and dirty flag, script and checkpoint SHA-256, Mahjax/JAX versions, environment id) and the trainer also writes parent-checkpoint hashes and `cumulative_lineage_train_sec`; earlier JSONs were not regenerated, and the already-running `step7_pool_dora_2h` will not contain it. Seed ranges, their status and the sealed-holdout pre-registration rules are in the [seed ledger](SEED_LEDGER.md); the December 4 holdout range is retired.
