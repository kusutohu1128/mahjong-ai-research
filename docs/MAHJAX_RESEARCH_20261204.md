# 2026-12-04 研究進捗 / Research update

> **訂正 (2026-12-04 午後)**: 本ページの学習ラン（`v5` 系すべて・`v6-MoE`・`step4〜7`）は、学習時の「自己由来守備相手」のリスク減点がツモ切りに掛かっていない不具合（[ERRATA E1](ERRATA.md)）の影響下で学習されている。評価手順と評価値そのものは正しいが、相手構成が設計どおりでなかった。再学習は未実施。CRNの「不偏」という記述も誤りだった（[E3](ERRATA.md)）。12月4日夜の事前登録実験 `T1'` は当該段階のみE1修正済みのコードで学習したが、親 `step5_pool` までの系統はE1の影響下にある。

## 現在地

外部人間牌譜や既存AIの蒸留を使わない純ゼロベースJAX自己対戦系統を継続。12月3日深夜〜12月4日にかけて、強化版CRN継続学習（`v5` CRN強化・2時間）、4-Expert Soft-MoE試作（`v6-MoE`・363.5万パラメータ・L4 60分）、4,096半荘の純JAX内部Duplicateラダー（`eval_ladder_mahjax.py`）、境界OOD切断・学習率上限・ロールアウト長等5項目を同梱した基盤比較（`step4_ctrl` vs `step4_treat`）、および自己生成の多様対戦相手プール学習（`step5_pool` / `step6_pool_fcall25`）を実施した。

また、従来の開発seed群（`seed_start=1000000`）とは牌山が重複しない**未使用Holdout 400半荘（`seed_start=2000000`、100牌山×4席回転）**による対3×Mortal V4評価を実施し、`step5_pool` が推論時リスク調整なし（`alpha=0`）で平均順位 2.7975、リスク調整あり（`alpha=60`）で平均順位 2.7900（順位点 -21.15、和了率 17.77%、放銃率 13.15%、副露率 28.18%）を記録した。基準2.50（Mortal V4互角）には未達であり、Holdout上の `step5_pool` と `crnv2_2h` の対応付き差も95%区間が0を含む。Holdoutは開発結果を見たあとに選んだ2モデル×2推論設定の計4回だけ回しており、上の値はその中の最良値である。`v5` 初期45分モデルはHoldoutで評価していない。

**内部ラダーと外部成績は一致していない。** 内部ラダーでは `v5初期 < crnv2_2h < step5_pool` の順に有意差が出ているが、対Mortal V4の開発400半荘では `step5_pool` は `v5` 初期45分に対し `alpha=0` で対応付き差 -0.0250（95%区間 [-0.1675, +0.1200]）、`alpha=60` では +0.0550（[-0.0775, +0.1850]、点推定は悪化）で、改善は確認できない。内部ラダーは同系統モデル間の相対指標であり、外部棋力の代用にはならない。

**`step7_pool_dora_2h`（12月4日午後）**: `step5_pool` から2時間継続学習し（`--self-yaku-call-min-dora 1.0`、`lr = 1.2e-4` 固定）、30/60/90/120分の4チェックポイントを内部ラダーで `step5_pool` と比較した。いずれも有意差はなく（最良点推定は90分の `it1470`：2.4758、`p=0.1522`）、`it1470` は `crnv2_2h` に対しては2.4689（`p=0.0462`、多重比較未補正）だった。対Mortal V4 開発400半荘では `it1470` が平均順位 2.8800（`alpha=0`）/ 2.8325（`alpha=60`）、和了率 18.11% / 18.04% で、`step5_pool` および `v5` 初期45mとの対応付き差はすべて95%区間が0を含む。このランもE1修正前に起動しており、同じE1の影響下にある。

**D-26 診断・D1・事前登録実験 `T1'`・`Dev-1000`（12月4日夜）**: 外部成績が動かないため、部品を足す前に対局ログで原因を調べた（D-26）。`step7` `it1470` は `v5` 初期45mに比べ、門前・立直・対リーチ守備・オーラスの収支はすべて改善していた。しかし `v5` までの観測には副露ノードで「その鳴きでシャンテンが進むか」を表す特徴がなく（`v6` で追加した副露シャンテン8次元に相当する入力はゼロ）、副露の35.0%がシャンテンを進めない鳴きで、副露1回あたりの収支 `-572.8` 点が改善分を相殺していた。同じ重みに推論時の副露シャンテンガードを足すだけ（実験D1）で、開発400半荘の平均順位は `alpha=60` で 2.8325 → 2.7425（対応付き差 -0.0900、95%区間 [-0.1650, -0.0125]）になった。続いて、副露シャンテン特徴（`v6`、68次元）を入れ、E1修正済みのコードで `step5_pool` から各45分学習した事前登録実験 `T1'`（[事前登録文書](PREREG_T1_PRIME_20261204.md)、変える1変数は学習時ガード `off` / `advance_or_tenpai`）を、新しい大規模開発セット `Dev-1000`（1,000牌山×4席＝4,000半荘、`v5` 初期45mを含む3本で計12,000半荘）で評価した。事前登録した主比較 `T1'-Treat − T1'-Ctrl` は -0.0150（95%区間 [-0.0560, +0.0258]）で0を含み、学習時ガードの効果は確認できなかった（1 seed・45分）。一方、両群とも `v5` 初期45mに対しては -0.1273 / -0.1423 で区間が0を含まない。ただしこれは系統の継続学習（`step5_pool` まではE1影響下）・`v6` 特徴・推論時ガードを同梱した比較で、個別の寄与は分離していない。最良の `T1'-Treat` でも平均順位 2.7653（[2.7335, 2.7973]）で、互角基準2.50よりは依然として弱い。内部4,096半荘ラダーでは D1（2.5114、`p=0.4308`）・`T1'`（2.5043、`p=0.7968`）とも有意差は出ていない。詳細は[後述](#d-26-対局ログ診断開発400半荘alpha60)。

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
| `step7_pool_dora` 90m (`it1470`) | `alpha=0` | 2.8800 | [2.7725, 2.9825] | -30.60 | 18.11% (7,047) | 15.96% | 28.31% / 25.53% |
| `step7_pool_dora` 90m (`it1470`) | `alpha=60` | 2.8325 | [2.7450, 2.9200] | -26.21 | 18.04% (7,086) | 15.54% | 28.15% / 26.06% |
| `step7` `it1470` + 推論時ガード（D1） | `alpha=0` | 2.7975 | [2.7025, 2.8925] | -23.51 | 17.99% (7,321) | 15.39% | 29.89% / 17.96% |
| `step7` `it1470` + 推論時ガード（D1） | `alpha=60` | 2.7425 | [2.6525, 2.8325] | -18.79 | 18.08% (7,397) | 14.43% | 30.02% / 18.11% |

開発seedを再利用した比較であり、単独でのモデル採択根拠にはしない。Dev上では `v5` 初期45m（`alpha=60`）が2.8050（同じ重み・同じ設定を別の1,000牌山で評価した `Dev-1000` では 2.9075 [2.8748, 2.9403]、[後述](#dev-1000seed_start1100000seed_key20261205011000牌山4席4000半荘-vs-3mortal-v4)）、リスク調整なし（`alpha=0`）では `crnv2_2h` が2.8550（`v5` 初期45mの2.9275に対し対応付き差 `-0.0725`、CI `[-0.2100, +0.0625]`）となった。`v6-MoE`（4-Expert Soft-MoE・3,635,489パラメータ）はL4 60分（+148,387局）で平均和了打点 `7,961`、per-decision `p50 = 2.370ms` / `p99 = 6.003ms` を記録した。

`step7_pool_dora` 90m（`it1470`）の同一100開発ブロック上の対応付き差（`paired_block_diff.py`、10,000回 percentile bootstrap、seed `20261204`）：

| 比較 | 推論設定 | 平均順位差 | 95%区間 | 順位点差 | 95%区間 |
| --- | --- | ---: | --- | ---: | --- |
| `step7` it1470 − `step5_pool` | `alpha=0` | -0.0225 | [-0.1625, +0.1150] | +1.24 | [-9.68, +12.26] |
| `step7` it1470 − `step5_pool` | `alpha=60` | -0.0275 | [-0.1400, +0.0850] | +1.69 | [-7.31, +10.58] |
| `step7` it1470 − `v5` 初期45m | `alpha=0` | -0.0475 | [-0.1875, +0.0975] | +5.06 | [-6.75, +16.65] |
| `step7` it1470 − `v5` 初期45m | `alpha=60` | +0.0275 | [-0.1025, +0.1575] | -1.46 | [-11.93, +8.89] |

4件とも95%区間が0を含み、100ブロックの検出力（約0.18未満の差は見分けられない、後述）の範囲内である。`alpha=60` では `v5` 初期45m に対し点推定でも劣後している。一方、和了率は `v5` 初期45m の 16.85〜16.99%、`step5_pool` の 17.29〜17.61% から 18.04〜18.11% へ上がった。ただし平均和了打点は `step5_pool` の 7,172〜7,200 から 7,047〜7,086 へ下がり、副露率は 27.3〜27.7% から 25.5〜26.1% へ下がった。放銃率は `alpha=0` で同値（15.96%）、`alpha=60` で 15.16% → 15.54% と悪化した。`it1470` は4チェックポイントの内部ラダー結果を見て選んだ1点であり、他の3チェックポイントは外部評価していない。

## D-26 対局ログ診断（開発400半荘・`alpha=60`）

`diag_mortal_breakdown.py` で、開発400半荘（`seed_start=1000000`）の対局ログを局単位に分解した（[`diag_mortal_breakdown_v5_vs_step7_400h.json`](../colab_mahjax_v1/results/20261204/diag_mortal_breakdown_v5_vs_step7_400h.json)、D1行は [`diag_mortal_breakdown_d1_step7_guard_400h.json`](../colab_mahjax_v1/results/20261204/diag_mortal_breakdown_d1_step7_guard_400h.json)）。各列とも1回の400半荘で、区間は付けていない記述統計である。

| 自分の局の指標 | `v5` 初期45m | `step7` `it1470` | `step7` `it1470` + ガード（D1） | 参考: Mortal V4（`step7` 戦の3席） |
| --- | ---: | ---: | ---: | ---: |
| 局数 | 4,231 | 4,274 | 4,291 | 12,822 |
| 局あたり収支（点） | -404.2 | -411.7 | **-318.5** | +136.1 |
| 和了率 / 放銃率 | 16.99% / 15.53% | 18.04% / 15.54% | 18.08% / 14.43% | 22.41% / 11.75% |
| 門前・非立直局の局あたり収支 | -1,543.0 | -1,486.7 | -1,456.6 | -987.2 |
| 立直1回あたり収支 | +1,379.4 | +1,486.2 | +1,511.5 | +2,535.5 |
| 対リーチ（自分は非聴牌）の現物選択率 | 70.13% | 78.71% | 78.90% | 82.66% |
| 立直者への放銃（局あたり） | 6.22% | 5.50% | 5.38% | 5.12% |
| オーラスの局あたり収支 | -121.5 | +153.7 | +147.4 | -26.5 |
| 副露率 | 14.54% | 26.06% | 18.11% | 28.90% |
| **副露1回あたり収支** | -189.9 | **-572.8** | -91.2 | +536.7 |
| 副露後の和了率 / 放銃率 | 28.94% / 17.56% | 25.04% / 18.58% | 30.76% / 16.73% | 34.74% / 13.74% |
| 自分の放銃のうち副露中の割合 | 16.44% | 31.48% | 21.16% | 34.40% |

`v5` 初期45m → `step7` `it1470` で、門前・立直・対リーチ守備・オーラスはすべて改善していた。それでも局あたり収支が -404.2 → -411.7 と動かなかったのは、副露率が 14.54% → 26.06% に増え、副露1回あたり収支が -189.9 → -572.8 点に悪化したためである。`v5` までの観測には、副露ノードで「その鳴きの後の最良打牌でシャンテンが進むか」を表す特徴がない（`v6` で追加した副露シャンテン8次元に相当する入力がゼロ）。`diag_call_shanten_logs.py`（`call_shanten.py` と同じ定義で、副露1回ごとに副露前後のシャンテンを比較）で `step7` `it1470`（`alpha=60`）の対局ログを調べると、副露の35.0%がシャンテンを進めない鳴きだった。この35.0%は当時の実行出力から転記した値で、対局ログと出力JSONは保存していないため、公開JSONからは再計算できない。

## 実験 D1：推論時の副露シャンテンガード（同一重み）

`step7` `it1470`（actor SHA-256 先頭 `98b31f78fc877e98`）の重みはそのままに、推論時に `--call-shanten-guard advance_or_tenpai` を足した。副露後の最良の喰い替え合法打牌でシャンテンが下がる鳴き、または聴牌を維持する鳴きだけを残し、それ以外のチー・ポン・大明槓を合法手から外す。変えたのはガードの有無だけである。

| 評価 | 推論設定 | ガードなし | ガードあり | 対応付き差（あり − なし） | 95%区間 | 順位点差 | 95%区間 |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| Dev-100（同一100ブロック） | `alpha=0` | 2.8800 | 2.7975 | **-0.0825** | [-0.1625, -0.0025] | +7.09 | [+0.00, +14.06] |
| Dev-100（同一100ブロック） | `alpha=60` | 2.8325 | 2.7425 | **-0.0900** | [-0.1650, -0.0125] | +7.43 | [+1.13, +13.73] |

- 対応付き差は `paired_block_diff.py`（10,000回 percentile bootstrap、seed `20261204`）。ブロック差の標準偏差は 0.42 / 0.39 で、同じ重み同士の比較のため、別モデル間（約0.59〜0.73）より小さい。
- `alpha=0` と `alpha=60` は同じ100牌山・同じ重みでの確認で、互いに強く相関しており、独立した2回の再現ではない。
- ブロック差の t 区間では `alpha=0` が [-0.1659, +0.0009]（上限 `+0.001`）で0をわずかに含み、境界線上である。`alpha=60` は [-0.1668, -0.0132]。
- `alpha=60` の局あたり収支は -411.7 → -318.5（+93.2点/局）。副露率 26.06% → 18.11%、副露1回あたり収支 -572.8 → -91.2、放銃率 15.54% → 14.43%。ガードがモデルの最善手を変えたのはモデル判断の 1.34%（787 / 58,703、`alpha=0`）/ 1.37%（820 / 59,719、`alpha=60`）。
- 内部4,096半荘ラダー（`alpha=0`、ガードあり1席 vs 同じ重みのガードなし3席）は 2.5114（[2.4836, 2.5397]、順位点 -1.02、`p=0.4308`）で差は検出されなかった。内部と外部の不一致は、相手系統とシミュレータが同時に変わるため交絡しており（[解釈の限界2](ERRATA.md#interpretation-limits-that-the-tables-do-not-show)）、原因は分離していない。
- Dev-100は何度も再利用した開発セットで、D1はD-26診断を見てから立てた仮説の確認である。採択の根拠にはしない。
- D1は既副露手の `cur_sh` 修正（A-1）**前**のガードで実行した。当時は既に副露している手でも副露を無視した `Shanten.number` を `cur_sh` に使っていたため、そのような手では前進する鳴きを止めることがあった。D1の3件のJSONには `module_sha256s` が無く（記録追加前）、現在の `call_shanten.py` ではビット単位で再現しない（[ERRATA E9](ERRATA.md)）。

## 事前登録実験 `T1'`（E1修正済みコード・`v6` 特徴・学習時ガード）

学習開始前に [事前登録文書](PREREG_T1_PRIME_20261204.md) を固定し、学習前に別エージェントによる二重レビューを通してから実行した。

- **共通条件**: 親 `step5_pool_45m`（E1影響下で学習された系統、系統累積 31,505.3秒）から再開。`--obs-version v6`（`v5` の60次元 + 副露シャンテン8次元＝68次元。追加列の重みはゼロで初期化し、開始時の出力は `v5` と同一）、E1修正済みの `risk_decode.py`（SHA-256 先頭 `2488b8cec58e`）、`OPEN_KAN` を `anc_o == 5` のブースト対象から除外、学習seed `20261207`、`--train-seconds 2700`、`lr = 1.5e-4`、同じ RTX 3080 Ti で逐次・排他実行。`T1'` と `Dev-1000` の全JSONの `call_shanten.py` SHA-256（先頭 `f11d79b28ce1`）は公開版と同一（A-1修正後）。
- **変える1変数**: `--train-call-shanten-guard`（`T1'-Ctrl`: `off`、`T1'-Treat`: `advance_or_tenpai`）。Treatではガードが `collect` の全席（学習者、PFSPスナップショット、`anc` 変種）と `side_run` に掛かる集団レベルの制約で、席ごとの寄与は事前登録どおり分離しない。定期内部評価（自席）にも同じガードが掛かる。
- 学習seedは1つで、暫定スクリーニングである。再現用の seed `20261208` は予約のまま未使用。

| 群 | `train_sec_used` | 反復 | 局episode | 系統累積（自動記録） | `vs_v2`（128半荘） |
| --- | ---: | ---: | ---: | ---: | ---: |
| `T1'-Ctrl`（学習時ガード `off`） | 2,701.2秒 | 687 | 368,449 | 34,206.5秒（9.50時間） | 1.5469 |
| `T1'-Treat`（学習時ガード `advance_or_tenpai`） | 2,702.2秒 | 685 | 369,109 | 34,207.5秒（9.50時間） | 1.5742 |

**記述指標①（事前登録、`T1'-Ctrl`）**: 学習者の非前進副露率は `it=1` で 35.08%（335 / 955）、終盤プール値で 33.79%（14,192 / 42,004）にとどまった。`v6` 特徴を与えて45分継続学習しただけでは、自己対戦中の非前進副露はほとんど減らなかった（継続学習を同梱しているので `v6` 単独の因果効果ではない）。なお学習レポートの `history` は50反復ごとの記録で、`train_sec ∈ [2400, 2700]` に入る記録点は `it650`（2,555.6秒）だけのため、このプール値は実際には直前の記録点 `it600`（2,358.4秒）からの差分（反復601〜650）である。残りの区間（2,555.6〜2,701.2秒、`totals` との差分）は 33.83%（10,552 / 31,191）、全期間累積は 35.55%（226,454 / 637,030）。`T1'-Treat` は同じ区間で 0 / 32,307（ガードにより構造的に0）。

### `Dev-1000`（`seed_start=1100000`、`seed_key=2026120501`、1,000牌山×4席＝4,000半荘 vs 3×Mortal V4）

| モデル | 学習時ガード | 推論設定 | 平均順位 | 95% bootstrap CI | 順位点/半荘 | 和了率 (打点) | 放銃率 | 立直率 / 副露率 | 1位率 / 4位率 |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `v5` 初期 45m | - | `alpha=60`、ガード `off` | 2.9075 | [2.8748, 2.9403] | -32.31 | 16.87% (7,578) | 15.99% | 32.10% / 15.62% | 14.82% / 40.52% |
| `T1'-Ctrl` | `off` | `alpha=60`、ガード `advance_or_tenpai` | 2.7803 | [2.7460, 2.8140] | -21.34 | 17.72% (7,575) | 14.22% | 31.37% / 17.25% | 17.30% / 34.70% |
| **`T1'-Treat`** | `advance_or_tenpai` | `alpha=60`、ガード `advance_or_tenpai` | **2.7653** | [2.7335, 2.7973] | **-20.13** | 17.99% (7,235) | **13.03%** | 27.95% / 21.98% | 17.27% / 34.10% |

参考: `T1'-Treat` 戦の Mortal V4 3席は和了率 22.55%、放銃率 12.40%、立直率 19.92%、副露率 29.20%。3本とも `fallback_count = 0`、手牌・対象トラッカー不一致 `0`。per-decision `p99` は 4.59〜4.65ms、一括呼び出しは `p50` 51.5〜53.6ms / `p99` 72.1〜74.4ms、初回JITを含む最大は 2,965〜3,737ms（平均バッチ約30.5）。

同一1,000ブロック上の対応付き差（`paired_block_diff.py`、10,000回 percentile bootstrap、seed `20261204`。公開JSONとソースJSONで同一の出力になることを確認済み）：

| 比較 | 平均順位差 | 95%区間 | 順位点差 | 95%区間 | ブロック差SD |
| --- | ---: | --- | ---: | --- | ---: |
| **主比較② `T1'-Treat − T1'-Ctrl`**（学習時ガードのみ） | -0.0150 | [-0.0560, +0.0258] | +1.22 | [-2.14, +4.50] | 0.650 |
| `T1'-Ctrl − v5` 初期45m（同梱比較） | **-0.1273** | [-0.1715, -0.0835] | +10.97 | [+7.37, +14.63] | 0.708 |
| `T1'-Treat − v5` 初期45m（同梱比較） | **-0.1423** | [-0.1845, -0.0995] | +12.18 | [+8.62, +15.66] | 0.685 |

- **主比較②は事前登録の判定基準（区間が0を含まず負）を満たさず、45分・1 seed では統計的に不確定**である。1,000ブロック・SD 0.65 で検出力80%の最小差は約0.058で、これより小さい効果は否定も肯定もできない。行動の変化は観測された：放銃率 14.22% → 13.03%、副露率 17.25% → 21.98%（推論時ガード下なので両群とも副露は前進または聴牌維持の鳴きだけ）、立直率 31.37% → 27.95%、平均和了打点 7,575 → 7,235。推論時ガードがモデルの最善手を変えた割合は Ctrl 1.00%（5,874 / 585,260）、Treat 1.81%（10,752 / 593,782）で、Treatの方が多い（Treatは学習中これらの手が合法手から外れていて、その確率を下げる勾配を受けていないためと考えられるが、未検証）。
- 内部4,096半荘ラダー（`alpha=0`、両者とも推論時ガードあり）でも `T1'-Treat` vs `T1'-Ctrl` は 2.5043（[2.4723, 2.5364]、順位点 +1.18、`p=0.7968`）で差はなかった。
- **対 `v5` 初期45mの差は同梱比較**である。`T1'` 側には、`v5` 初期45mからの系統の継続学習（`v5` +3h、CRN 2段階、`step4_treat`、`step5_pool`。ここまではE1影響下）、`T1'` 45分（E1修正済み）、`v6` 特徴、推論時ガード（`v5` 初期はガード `off` で評価）がすべて含まれ、どれが効いたかは分離していない。参考として、D1では推論時ガードだけで Dev-100 上 -0.09 前後だった。
- `v5` 初期45m（`alpha=60`）の Dev-100 の値 2.8050（[2.6975, 2.9125]）は、Dev-1000 では 2.9075（[2.8748, 2.9403]）で、Dev-1000 の区間の外にある。`alpha=60` は Dev-100 上で選んだ設定でもあり（[解釈の限界3](ERRATA.md#interpretation-limits-that-the-tables-do-not-show)）、Dev-100 で `v5` 初期が新しいモデルより良く見えた（例: `step5_pool − v5` 初期 = +0.055、`alpha=60`）のは、100ブロックの小標本の偏りと設定選択の効果によるものだったと考えられる。ただし `step5_pool` と `step7` 自体は Dev-1000 で評価していないので、それらと `v5` 初期の直接の再比較はしていない。
- 事前登録の判定対象は `T1'` の2群だけで、`v5` 初期45mの Dev-1000 評価は参照用に追加した基準であり、事前登録の判定基準には含まれない。
- Dev-1000 も開発セットで、今回3本を実行した（`ACTIVE DEV`）。3本とも `alpha=60` だけで評価しており、`alpha=0` は Dev-1000 で評価していない。採択の最終判定は封印Holdoutで行う（[Seed台帳](SEED_LEDGER.md)）。

### ブリッジ整合性セルフテスト（C-20、`self_test: true`）

外部評価ブリッジ（mjai状態トラッカー・特徴量・行動対応）が真の Mahjax 状態と一致することを、`eval_vs_mortal_libriichi.py --self-test` で確認した記録を公開した。

- [`self_test_parity_report.json`](../colab_mahjax_v1/results/20261204/self_test_parity_report.json): `step5_pool_45m`（`v5` 観測）、`risk_alpha=60`、`--parity-games 4`（`PRNGKey(777)`〜`PRNGKey(780)`）。3,295判断で特徴量・行動対応・トークン・打牌マスク・自手牌の不一致 0、1ブロックのアリーナ煙テスト（seed `999,900`、評価範囲外）で `fallback_count = 0`、トラッカー不一致 0。
- [`self_test_v6_trained_parity.json`](../colab_mahjax_v1/results/20261204/self_test_v6_trained_parity.json): 学習済み `T1'-Treat`（`v6` 観測）、`--call-shanten-guard advance_or_tenpai`、`--parity-games 4`、`--skip-arena`。3,482判断で上記の不一致 0、副露シャンテン 3,482件照合で不一致 0（副露ノード661）。`args` の `seed_start` / `seed_key` は既定値の記録で、`--skip-arena` のためアリーナ対局は行っていない。

## 純JAX内部4,096半荘ラダー評価（`eval_ladder_mahjax.py`）

`seed_base=70000000` の1,024牌山×4席回転＝4,096半荘（1v3 Duplicate、すべて `risk_alpha=0.0`）により、約0.03順位差を高検出力で検証した。同一シミュレータ内の相対強さであり、外部Mortal戦の成績と自動一致するものではない。

| 挑戦者 vs 基準 (3席) | 平均順位 | 95% bootstrap CI | 順位点/半荘 | `p` (vs 2.5) | 要点 |
| --- | ---: | --- | ---: | ---: | --- |
| `crnv2_2h` vs `v5` 初期45m | **2.3859** | [2.3536, 2.4179] | +8.28 | <0.0001 | 強化CRN継続学習が初期45mに有意勝利 |
| `step4_treat` vs `step4_ctrl` | **2.3672** | [2.3341, 2.3997] | +8.78 | <0.0001 | 5設定同梱（`fix_boundary_ood`、`rollout_len` 64→128、`reset_pool_mult` 3→6、`side_every` 1→4、`adaptive_kl_max_lr` 6e-4→2e-4）一式が完勝（個別寄与は未分離） |
| `step4_ctrl` vs `crnv2_2h` | 2.5475 | [2.5169, 2.5780] | -2.05 | 0.0028 | 高上限LRの対照条件は有意に退行 |
| `step4_treat` vs `crnv2_2h` | 2.4852 | [2.4534, 2.5179] | +1.74 | 0.3838 | 退行を解消し互角以上 |
| **`step5_pool` vs `crnv2_2h`** | **2.4540** | [2.4235, 2.4849] | **+4.09** | **0.0036** | 自己生成多様プール（`self_yaku_call` / `self_sel_riichi` 各15%）が有意勝利 |
| `step5_pool` vs `step4_treat` | 2.4890 | [2.4570, 2.5200] | +1.30 | 0.4942 | 有意差なし |
| `step6_pool_fcall25` vs `crnv2_2h` | 2.4786 | [2.4475, 2.5106] | +1.77 | 0.1894 | 強制役鳴き25%混合は `step5_pool` より弱い点推定 |
| `step6_pool_fcall25` vs `step5_pool` | 2.4800 | [2.4479, 2.5115] | +0.67 | 0.2050 | 統計的有意差なし |
| `step6_pool_fcall25` vs `step4_treat` | 2.4983 | [2.4646, 2.5300] | +0.25 | 0.9102 | 親モデルに対し差なし |
| `step6_pool_fcall25` 途中 (`it242`, 902秒) vs `crnv2_2h` | 2.4872 | [2.4554, 2.5192] | +2.18 | 0.4320 | 途中チェックポイント。有意差なし |
| `step7_pool_dora` 30m (`it496`, 1,800秒) vs `step5_pool` | 2.5055 | [2.4729, 2.5380] | -0.13 | 0.7280 | 有意差なし |
| `step7_pool_dora` 60m (`it995`, 3,600秒) vs `step5_pool` | 2.5109 | [2.4808, 2.5420] | -0.80 | 0.4884 | 有意差なし |
| `step7_pool_dora` 90m (`it1470`, 5,401秒) vs `step5_pool` | 2.4758 | [2.4429, 2.5088] | +1.94 | 0.1522 | 4チェックポイント中の最良点推定。有意差なし |
| `step7_pool_dora` 120m (final, 7,200秒) vs `step5_pool` | 2.5050 | [2.4745, 2.5355] | +0.15 | 0.7576 | 完走時点。有意差なし |
| `step7_pool_dora` 90m (`it1470`) vs `crnv2_2h` | 2.4689 | [2.4377, 2.4993] | +3.17 | 0.0462 | 5%水準で有意（未補正）。ラダー結果を見て選んだチェックポイントで、`step5_pool` vs `crnv2_2h`（2.4540）より点推定は小さい |
| D1: `step7` `it1470` + 推論時ガード vs 同じ重みのガードなし | 2.5114 | [2.4836, 2.5397] | -1.02 | 0.4308 | 有意差なし。A-1修正前のガード |
| `T1'-Treat` vs `T1'-Ctrl`（両者とも推論時ガードあり） | 2.5043 | [2.4723, 2.5364] | +1.18 | 0.7968 | 有意差なし。Dev-1000 の主比較②とも整合 |

実行した17件すべてを掲載している。p値は10,000回bootstrapによるもので、`<0.0001` は「10,000回中0回」を意味する。17件とも同じ1,024牌山を再利用しており、多重比較の補正はしていない。ラダーは「挑戦者1 vs 基準3」の組ごとに相手が異なるため、数値は共通の尺度に乗っていない（非推移性があり得る）。同着は内部ラダーでは按分、libriichi側は席順で決まり、扱いが異なる。

## 自己対戦の継続実験サマリー

| 実験 | 計算機 | パラメータ数 | 当該段階の学習時間 | 局episode | 対初期PPO (`vs_v2`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `v5` CRN強化 2h (`crnv2_2h`) | RTX 3080 Ti | 2,219,427 | 7,200.6秒 | 692,473 | 1.8594 |
| `v6-MoE` CRN 60m | Colab L4 | 3,635,489 | 3,604.4秒 | 148,387 | 1.6836 |
| `step4_ctrl` 45m | RTX 3080 Ti | 2,219,427 | 2,702.1秒 | 316,154 | 1.8086 |
| `step4_treat` 45m | RTX 3080 Ti | 2,219,427 | 2,700.0秒 | 382,156 | 1.7266 |
| `step5_pool` 45m | RTX 3080 Ti | 2,219,427 | 2,701.4秒 | 388,489 | 1.7812 |
| `step6_pool_fcall25` 45m | RTX 3080 Ti | 2,219,427 | 2,702.1秒 | 390,813 | 1.7891 |
| `step7_pool_dora_2h` | RTX 3080 Ti | 2,219,427 | 7,200.4秒 | 1,040,403 | 1.7539 |
| `T1'-Ctrl` 45m（`v6`、学習時ガード `off`） | RTX 3080 Ti | 2,224,035 | 2,701.2秒 | 368,449 | 1.5469 |
| `T1'-Treat` 45m（`v6`、学習時ガード `advance_or_tenpai`） | RTX 3080 Ti | 2,224,035 | 2,702.2秒 | 369,109 | 1.5742 |

`step7_pool_dora_2h` は `step5_pool` からの継続で、自己由来役鳴き相手の鳴きブーストを「鳴きで役が確定し、かつ鳴いた後のドラ枚数が1以上」の場合に限定した（`--self-yaku-call-min-dora 1.0`）。学習率は `lr = adaptive_kl_max_lr = 1.2e-4`（`cur_lr` は全期間 1.2e-4 で一定）、学習seed `20261206`、その他の自己由来相手設定（`self_def_frac=0.2`・`alpha=60`、`self_sel_riichi` / `self_yaku_call` 各15%、`anchor_frac=0.0`）は `step5_pool` と同じ。E1修正前に起動したランであり、同じE1の影響下にある。定期内部評価の `vs_v2` は `it496` 1.7227、`it995` 1.7422、`it1470` 1.5508、完走時 1.7539（各128半荘）。

`T1'` の2群は `step5_pool` からの継続で、条件は[前述](#事前登録実験-t1e1修正済みコードv6-特徴学習時ガード)のとおり。`T1'-Treat` の定期内部評価は自席に学習時と同じガードを掛けており、`vs_v2` は Ctrl と同条件ではない。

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
| `step7_pool_dora` 90m (`it1470`) | `step7_pool_dora_2h`（`ckpt_it1470_5401s`） | `step5_pool` | 5,401.3秒 | 36,906.6秒（10.25時間） |
| `step7_pool_dora_2h` 完走 | `step7_pool_dora_2h` | `step5_pool` | 7,200.4秒 | 38,705.7秒（10.75時間） |
| `T1'-Ctrl` 45m | `t1p_ctrl_v6_guardoff_45m` | `step5_pool` | 2,701.2秒 | 34,206.5秒（9.50時間） |
| `T1'-Treat` 45m | `t1p_treat_v6_guardon_45m` | `step5_pool` | 2,702.2秒 | 34,207.5秒（9.50時間） |

各段階のJITコンパイル（114〜544秒）と定期評価の時間は含まない。`it1470` の当該段階時間は学習レポートの `eval_checkpoints`（`label: it1470`）の `train_sec` で、チェックポイント名の `5401s` はその丸め値。`v6-MoE` CRN 60m（3,604.4秒、Colab L4）は親が `/content/resume` としか記録されておらず、系統を辿れない（親の学習時間は不明）。

学習ロールアウトまたは定期内部評価に登場する、`v5` 系統とは別に学習した先行モデルは以下。いずれもゼロから学習しており、`v5` 系統のパラメータには入っていない。

| 先行モデル | 学習ラン | 学習時間 | `v5` 系統での役割 |
| --- | --- | ---: | --- |
| B+ 30m | `phase2b_bplus_1800s` | 1,800.3秒（`train_sec_used`、Colab T4） | **学習ロールアウトの凍結相手**（call-style anchor、`--anchor-params`、`anchor_frac=0.2`：PFSP側の対局のうち20%で相手3席をB+が担当）。`v5` 初期45m〜`step4_*` の全段階で使用。`step5_pool` / `step6_pool_fcall25` / `step7_pool_dora_2h` 自体は `anchor_frac=0.0` だが、親の `step4_treat` までは使用 |
| B++ v1.2 30m | `phase2c_bplusplus_v12_1800s` | 1,806.5秒（`train_sec_used`、Colab T4） | 定期内部評価の相手（`vs_bplus`、"previous champion"）のみ |
| Phase 2 Arm B 10m | `phase2_ab_600s` | 601.6秒（`train_sec_used`、機種は `cuda:0` とのみ記録） | 定期内部評価の相手（`vs_armb`）のみ |
| PPO v2（per-player GAE） | `run_ppo_v2_ppgae` | 1,454.4秒（`elapsed_sec`：JITと途中評価を含む学習ループの壁時計。`train_sec_used` 欄なし） | 定期内部評価の相手（`vs_v2`）のみ |

学習時のPFSPスナップショットプール（`pool_size=24`）は学習中モデル自身の過去スナップショットであり、上の先行モデルは含まない。自己由来の守備・選択立直・役鳴き相手（`self_*_frac`）も学習中モデルから派生する。

- `step5_pool` の系統累積 31,505.3秒に、学習相手として使ったB+の1,800.3秒を加えると **33,305.6秒（9.25時間）**。
- 同様に `step7_pool_dora_2h` 完走時は 38,705.7 + 1,800.3 = **40,506.0秒（11.25時間）**、`it1470` は 38,706.9秒（10.75時間）。
- `T1'-Ctrl` / `T1'-Treat` の系統累積は学習レポートの `cumulative_lineage_train_sec`（`lineage_chain_complete: true`）で自動記録された値で、手作業の集計（31,505.3 + 2,701.2 / 2,702.2）と一致する。`T1'` 自体は `anchor_frac=0.0` だが、B+を加えると 36,006.8秒 / 36,007.8秒（10.00時間）。`T1'` 段階のみE1修正済みで、親 `step5_pool` までの 31,505.3秒はE1影響下で学習されている。
- さらに評価専用の3モデル（3,862.5秒、PPO v2のみ測り方が異なる）を加えると 37,168.1秒（10.32時間）。計算機と時間の測り方が混在するため、計算量の目安であって厳密な同一単位ではない。
- B++ v1.2の学習時に評価相手として読み込んだB+がどのファイルだったかは、当時のレポートが `/content/actor_params_Bplus.pkl` というパスしか記録していないため確定できない（ランチャー既定値は `phase2b_bplus_600s`、605.7秒）。

2026-12-04以降、学習・ラダー・外部評価の結果JSONには `provenance`（コードのGit commitとdirtyフラグ、スクリプトとチェックポイントのSHA-256、Mahjax/JAXのバージョン、環境ID）を、学習レポートにはさらに親チェックポイントのSHA-256と `cumulative_lineage_train_sec` を自動記録する（`colab_mahjax_v1/provenance_meta.py`）。上の表は既存のレポートから手作業で集計したもので、既存JSON自体は再生成していない。変更前に起動した `step7_pool_dora_2h`（`step5_pool` からの継続）の学習レポートにはこの欄が入っていない（公開JSONで確認済み）。一方、`step7` のラダー5件と外部評価2件は変更後に実行しており、`provenance` を含む（Git管理外で実行したため `git_commit` は `null`）。D1・`T1'`・`Dev-1000` の全JSONも `provenance` を含み、`T1'` 以降のJSONはさらに主要モジュールの SHA-256（`module_sha256s`）を含む（D1の3件は記録追加前で含まない）。`T1'` の学習レポートの `provenance.lineage.parent_dir` は公開時に `<WORKSPACE>` に置換した。

## 検出力の目安

対応付きブロック差（1ブロック＝1牌山×4席）の標準偏差は、公開済み400半荘ペアで約0.59〜0.73だった（`paired_block_diff.py` で再計算可能）。標準偏差0.65・有意水準5%・検出力80%とすると、必要ブロック数は概算で以下になる。

| 検出したい平均順位差 | 必要ブロック数 | 半荘数 |
| ---: | ---: | ---: |
| 0.10 | 約330 | 約1,300 |
| 0.05 | 約1,300 | 約5,300 |
| 0.03 | 約3,700 | 約14,700 |

100ブロック（400半荘）では約0.18未満の差は見分けられない。12月4日夕方までの外部評価の差はすべてこの範囲内にある（D1は同じ重み同士でブロック差SDが0.39〜0.42と小さいため、例外的に区間が0を含まなかった）。Dev-1000（1,000ブロック）の実測ブロック差SDは0.650〜0.708で、検出力80%の最小差は約0.058〜0.063だった。

## 今後の焦点

1. **テスト時探索の活用**: 推論レイテンシは現在 `p99 ≈ 4.0ms/手` であり、目標上限 `1.5s/手` に対し余裕がある。重要分岐（立直/ダマ・副露判断・高脅威時の押し引き）に限定したテスト時PIMC/CRN先読みの効果を検証する。
2. **表現・報酬の改善と複数seed検証**: ドラ関連・攻撃効率（和了率 `17.8%` vs Mortal `23.3%`）のギャップを縮める学習改善、および複数独立seed・同一計算予算での厳密アブレーション。
3. **`T1'` の扱い**: 事前登録では主比較②が非nullの場合に seed `20261208` で再現する計画だった。主比較②は不確定だったため、この条件は満たしていない。学習時ガードの効果を調べ直すなら、より長い学習か複数seedで事前登録し直す。E1影響下の系統（`step5_pool` まで）を修正済みコードで最初から学習し直す比較も未実施。
4. **未使用Holdoutでの最終判定**: 開発時のハイパーパラメータ探索・推論補正選択と分離した未使用牌山での統計的判定を維持する。seed範囲の用途・状態と封印Holdoutの事前登録ルールは [Seed台帳](SEED_LEDGER.md) に記録する。12月4日のHoldout（`seed_start=2000000`）は4回実行したため退役済み。

## English summary

The December 4 experiments add a 2-hour strengthened CRN continuation (`crnv2_2h`), a 3.64M-parameter 4-expert Soft-MoE prototype (`v6-MoE`), a 4,096-game pure-JAX Duplicate internal ladder (`eval_ladder_mahjax.py`), a bundled five-setting foundation comparison (`step4_treat` vs `step4_ctrl`: `fix_boundary_ood`, `rollout_len` 64→128, `reset_pool_mult` 3→6, `side_every` 1→4, `adaptive_kl_max_lr` 6e-4→2e-4; mean rank 2.3672, p<0.0001), and self-generated diverse opponent-pool runs (`step5_pool`, `step6_pool_fcall25`). On the internal 4,096-game ladder, `step5_pool` beat `crnv2_2h` (mean rank 2.4540, 95% CI [2.4235, 2.4849], p=0.0036). On a separate 400-game external libriichi holdout (`seed_start=2000000`) against three frozen Mortal V4 opponents, `step5_pool` reached mean rank 2.7975 (`alpha=0`) and 2.7900 (`alpha=60`, -21.15 Tenhou pt/game, 17.77% win rate, 13.15% deal-in rate, 28.18% call rate), compared with 2.8250 / 2.8325 for `crnv2_2h`. Paired holdout differences (-0.0275 at `alpha=0`, CI [-0.1600, +0.1000]; -0.0425 at `alpha=60`, CI [-0.1700, +0.0850]) still include zero, and all policies remain weaker than the 2.50 equal-strength reference. The holdout was run four times after development selection, and the internal ladder gain of `step5_pool` is not confirmed against Mortal V4 on the development set (vs the v5 initial checkpoint: -0.025 at `alpha=0`, +0.055 at `alpha=60`). All v5-lineage runs are subject to [erratum E1](ERRATA.md). See [sanitized December 4 evidence](../colab_mahjax_v1/results/20261204/).

Training time per stage in the tables above excludes the parent checkpoints. Summing `train_sec_used` (JIT and evaluation excluded, RTX 3080 Ti) along the recorded resume chain gives 2,700.4 s for the v5 initial checkpoint, 26,103.9 s (7.25 h) for `crnv2_2h`, 28,803.9 s for `step4_treat` and 31,505.3 s (8.75 h) for `step5_pool` (v5 initial 2,700.4 + 3 h 10,800.6 + CRN 90 min 5,402.3 + CRN v2 2 h 7,200.6 + `step4_treat` 2,700.0 + `step5_pool` 2,701.4). The v5 lineage starts from random initialization. A separately trained B+ checkpoint (`phase2b_bplus_1800s`, 1,800.3 s on a Colab T4) was a frozen training opponent (call-style anchor, `anchor_frac=0.2`) in every stage up to `step4_*`; including it gives 33,305.6 s (9.25 h) for `step5_pool`. B++ v1.2 (1,806.5 s), Phase 2 Arm B (601.6 s) and PPO v2 (1,454.4 s wall clock including JIT and evaluation) were evaluation opponents only. The `v6-MoE` parent is recorded only as `/content/resume` and cannot be traced. From 2026-12-04 the trainer, the ladder and the external evaluator write a `provenance` block (Git commit and dirty flag, script and checkpoint SHA-256, Mahjax/JAX versions, environment id) and the trainer also writes parent-checkpoint hashes and `cumulative_lineage_train_sec`; earlier JSONs were not regenerated, and the already-running `step7_pool_dora_2h` will not contain it. Seed ranges, their status and the sealed-holdout pre-registration rules are in the [seed ledger](SEED_LEDGER.md); the December 4 holdout range is retired.

`step7_pool_dora_2h` continued `step5_pool` for 7,200.4 s (1,040,403 round episodes, RTX 3080 Ti) with `--self-yaku-call-min-dora 1.0` (the self-derived yaku-call opponent's call boost applies only when the call confirms a yaku and the post-call dora count is at least 1) and a constant learning rate of `1.2e-4` (`lr = adaptive_kl_max_lr`). It was started before the E1 fix and is subject to the same erratum. Cumulative lineage training time is 38,705.7 s (10.75 h) at the end of the run and 36,906.6 s (10.25 h) at the 90-minute checkpoint `it1470`. All five ladder comparisons that were run are listed: against `step5_pool` the 30/60/90/120-minute checkpoints scored 2.5055 (p=0.7280), 2.5109 (p=0.4884), 2.4758 (CI [2.4429, 2.5088], p=0.1522) and 2.5050 (p=0.7576), none significant; `it1470` against `crnv2_2h` scored 2.4689 (CI [2.4377, 2.4993], p=0.0462, uncorrected), a smaller margin than `step5_pool` against `crnv2_2h` (2.4540). On the 400-game development set against three Mortal V4 (`seed_start=1000000`), `it1470` reached mean rank 2.8800 (`alpha=0`, 18.11% win rate) and 2.8325 (`alpha=60`, 18.04% win rate). Paired differences on the same 100 blocks all include zero: vs `step5_pool` -0.0225 (CI [-0.1625, +0.1150]) at `alpha=0` and -0.0275 ([-0.1400, +0.0850]) at `alpha=60`; vs the v5 initial checkpoint -0.0475 ([-0.1875, +0.0975]) and +0.0275 ([-0.1025, +0.1575]). The win rate rose to the 18% range (from 16.85-16.99% for the v5 initial checkpoint and 17.29-17.61% for `step5_pool`), while the average winning hand fell (7,047-7,086 vs 7,172-7,200 for `step5_pool`) and the `alpha=60` deal-in rate rose (15.16% to 15.54%). `it1470` was chosen for external evaluation after seeing the ladder results of all four checkpoints.

**Late December 4: log diagnosis (D-26), inference-time call guard (D1), pre-registered `T1'` and Dev-1000.** Before adding components, the 400-game development logs were broken down per round (`diag_mortal_breakdown_v5_vs_step7_400h.json`). From the v5 initial checkpoint to `step7` `it1470` (`alpha=60`), closed-hand, riichi, defence against riichi and all-last results all improved, but net points per round did not (-404.2 to -411.7): the call rate rose from 14.54% to 26.06% and net points per call fell from -189.9 to -572.8. The v5 observation has no call-node feature for whether a call advances shanten (the eight call-shanten inputs added in `v6` are zero), and in the `step7` logs 35.0% of calls did not advance shanten (`diag_call_shanten_logs.py`; this figure is transcribed from the run output, the logs and its output JSON were not kept). **D1** added only `--call-shanten-guard advance_or_tenpai` at inference to the same `it1470` weights (calls are kept only if the best kuikae-legal discard after the call lowers shanten or keeps tenpai). On the same 100 development blocks the paired difference was -0.0900 (CI [-0.1650, -0.0125], 2.8325 to 2.7425) at `alpha=60` and -0.0825 ([-0.1625, -0.0025], 2.8800 to 2.7975) at `alpha=0`. The two settings share walls and weights, so they are correlated confirmations, not two independent replications, and the `alpha=0` t-interval upper bound is +0.001 (borderline). Net points per round rose from -411.7 to -318.5 (+93.2). On the internal ladder the guard showed no difference (2.5114, CI [2.4836, 2.5397], p=0.4308). D1 used the guard before the A-1 fix (meld-blind `cur_sh` on already-open hands, [E9](ERRATA.md)). **`T1'`** ([pre-registration](PREREG_T1_PRIME_20261204.md)) resumed `step5_pool` for 2,700 s per arm with `v6` features (68 dims, zero-initialised new weights), the E1-fixed `risk_decode.py` and training seed `20261207`; the single variable was the training-time guard (`T1'-Ctrl` `off`, `T1'-Treat` `advance_or_tenpai`). Only this stage uses E1-fixed code; the `step5_pool` lineage (31,505.3 s) was trained under E1. Cumulative lineage training time is 34,206.5 s (Ctrl) and 34,207.5 s (Treat). Pre-registered descriptive check: the learner's non-advancing call rate in `T1'-Ctrl` was 35.08% at `it=1` and 33.79% (14,192 / 42,004) in the late pool, so the `v6` features with 45 minutes of training did not remove non-advancing calls in self-play (the history is logged every 50 iterations, so this pool is iterations 601-650, 2,358.4-2,555.6 s; the remaining 2,555.6-2,701.2 s give 33.83%). On **Dev-1000** (`seed_start=1100000`, key `2026120501`, 1,000 walls x 4 seats = 4,000 games vs 3x Mortal V4, three runs = 12,000 games, all at `alpha=60`, zero fallbacks), the v5 initial checkpoint (guard off) scored 2.9075 ([2.8748, 2.9403], -32.31 pt), `T1'-Ctrl` 2.7803 ([2.7460, 2.8140], -21.34 pt) and `T1'-Treat` 2.7653 ([2.7335, 2.7973], -20.13 pt, deal-in 13.03% vs 12.40% for Mortal), the latter two with the inference guard. The pre-registered primary comparison `T1'-Treat − T1'-Ctrl` was -0.0150 (CI [-0.0560, +0.0258]; +1.22 pt [-2.14, +4.50]), inconclusive with one seed and 45 minutes, although deal-in fell from 14.22% to 13.03% and the call rate rose from 17.25% to 21.98%; the internal ladder agrees (2.5043, p=0.7968). Against the v5 initial checkpoint both arms improved (-0.1273 [-0.1715, -0.0835] and -0.1423 [-0.1845, -0.0995]), but this bundles about 8.0 h of additional E1-affected lineage training after the v5 initial checkpoint (up to `step5_pool`), the 45-minute E1-fixed `T1'` stage, the `v6` features and the inference guard (the v5 initial checkpoint was evaluated without it). The v5 initial Dev-100 value at `alpha=60` (2.8050) lies outside its Dev-1000 interval, so its apparent Dev-100 advantage over later checkpoints is best explained by small-sample noise plus the selection of `alpha=60` on Dev-100; `step5_pool` and `step7` themselves were not run on Dev-1000. All policies remain weaker than the 2.50 parity reference, and Dev-1000 is a development set, not a holdout. Bridge parity self-tests with `self_test: true` are published ([`self_test_parity_report.json`](../colab_mahjax_v1/results/20261204/self_test_parity_report.json), [`self_test_v6_trained_parity.json`](../colab_mahjax_v1/results/20261204/self_test_v6_trained_parity.json): zero feature, action-map and call-shanten mismatches). The ladder table now lists all 17 comparisons.
