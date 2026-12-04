# 2026-12-03 研究進捗 / Research update

> Historical snapshot / 過去の記録。最新状況: [2026-12-04](MAHJAX_RESEARCH_20261204.md).

## 現在地

人間牌譜や既存AIの模倣を使わないJAX自己対戦系統を継続。凍結Mortal V4は外部評価の比較対象として使用する。過去のMortal初期化研究とは別系統。最新のB++ v5は約222万パラメータ、42牌特徴、60大域特徴、公開河イベント96個のCross-Attention、18種対称性、過去モデル対戦、局単位GRP、学習時特権Criticを備える。

## 外部エンジンの対戦評価

libriichiで候補1席、Mortal V4 3席、牌山seedごとに4席回転。平均順位は低いほど良い。天鳳風順位点は[90,45,0,-135]。

| モデル | 半荘 | 平均順位 | 95% bootstrap CI | 順位点/半荘 |
| --- | ---: | ---: | --- | ---: |
| B++ v1.2 10分 | 100 | 3.33 | [3.17,3.49] | -68.85 |
| B++ v1.2 30分 | 100 | 3.09 | [2.87,3.29] | -48.15 |
| B++ v2.1 45分 | 100 | 3.15 | [2.95,3.34] | -50.85 |
| B++ v3 2.21M 45分 L4 | 100 | 2.87 | [2.66,3.07] | -31.05 |
| B++ v3 + 推論時risk alpha=60 | 100 | 2.85 | [2.67,3.02] | -23.85 |
| B++ v4 45分 | 100 | 3.03 | [2.81,3.25] | -43.65 |
| B++ v5 2.22M 45分 3080 Ti | 100 | 2.84 | [2.57,3.10] | -27.90 |
| B++ v5 + risk alpha=60 | 100 | 2.83 | [2.60,3.06] | -24.75 |
| B++ v5 追加3時間 + risk alpha=60 | 400 | 2.93 | [2.8425,3.0175] | -33.75 |
| B++ v5 CRN追加90分 + risk alpha=60 | 400 | 2.845 | [2.74,2.9475] | -27.45 |

同じ評価seedを再利用した開発比較であり、独立holdoutではない。400半荘の評価も100半荘とseedが重複する。risk調整やモデル選択を行った結果を採択根拠にしない。v5追加3時間の400半荘では順位点95%区間[-40.95,-26.55]、fallback 0、和了率15.82%、放銃率14.98%、推論bridgeのper-decision p99 4.089msを記録。初回JITを含むbatch最大時間は2568.571msであり、全ターンの1.5秒保証とは異なる。

CRN版は1位率14.75%、4位率38.25%、和了率16.14%、放銃率13.50%、副露率19.07%。fallbackと手牌・対象トラッカー不一致は0、per-decision p99は4.163ms、batch最大時間は2785.608ms。

## 自己対戦の継続実験

| 実験 | 計算機 | 当該段階の学習時間 | 局episode | 対初期PPO平均順位 |
| --- | --- | ---: | ---: | ---: |
| v5 初期学習 | RTX 3080 Ti | 2700.4秒 | 313,674 | 1.7539 |
| v5 追加学習 | RTX 3080 Ti | 10800.6秒 | 1,294,014 | 1.7578 |
| v5 CRN追加学習 | RTX 3080 Ti | 5402.3秒 | 584,916 | 1.8047 |

時間はJITと評価を除く。局episodeは半荘ではない。継続学習では独立した学習seedではなく、前段階のチェックポイントを利用する。CRN追加版の対ルールAIは平均順位1.0312、1位率97.66%、4位率0%（128半荘）。対初期PPOでは1.8047で、前段階の1.7578より改善していない。外部評価は23:39に完了。同一100牌山、4席回転の400半荘、平均順位2.845、順位点-27.45。前段階との対応付き平均順位差は-0.085（95%区間[-0.2125,0.045]）、順位点差+6.30（[-4.1625,16.7625]）。100クラスターを単位とする10,000回のpercentile bootstrap（乱数seed 20261203）による探索的比較。いずれも0を含み、改善確定とはいえない。CRNの効果と追加学習の効果は分離できない。最新モデルを最強と断定しない。

## Cloud TPUの実測

12月3日の内部進捗レポートに基づく、fast_single_obs_priv ワークロードの記録。原始TPU JSONは本公開スナップショットに含まれない。

| 構成 | バッチ | decision steps/s | 局/時間 |
| --- | ---: | ---: | ---: |
| T4 | 1024 | 25,699 | 972,549 |
| TPU v5e-1 | 1024 | 3,087 | 111,097 |
| TPU v5e-1 | 2048 | 2,679 | 97,333 |

現状はT4の約8.3倍の速度差（同バッチ）。整数テーブルへのアクセスや動的分岐がボトルネックの候補であり、原因の分離実験は未完了。ハードウェア全体の性能比や学習性能比とは異なる。アカウント固有のVM作成・削除コードは公開せず、ベンチマークの計算部分のみ抽出して掲載。

## 今後のTPU研究計画（提案）

1. シミュレータのプロファイル、整数gatherや制御フローの改善、GPU/TPUで同条件の再計測。
2. シミュレーションとニューラルネットワーク学習を分離し、バッチ学習をTPUに配置する構成を検証。通信・転送・待機・コンパイルも計上する。
3. 複数の独立学習seed、同一計算予算のアブレーションで、CRN、GRP、対称性、Critic、過去モデル対戦の有効性を比較。
4. 開発時のモデル・推論設定を凍結し、未使用牌山による独立評価で棋力と推論時間を判定。
5. 成功・失敗を含む再現条件、実測値、学習コードを公開し、新規性に応じてプレプリントを検討。

## English summary

The December 3 experiments extend the JAX-only from-scratch policy line to approximately 2.22M actor parameters and an external libriichi evaluation against frozen Mortal V4. The 100-game v5 result (2.83 with risk adjustment) and the matched 400-game continuation results (2.93 before, 2.845 after CRN) remain weaker than the equal-strength reference of 2.5. The paired rank change is -0.085 (95% exploratory bootstrap interval [-0.2125, 0.045]); the improvement is not established. Reused development seeds and policy sweeps are not sealed holdout evidence. The initial TPU v5e-1 benchmark was slower than T4 for this branch-heavy simulation workload; future TPU work is proposed around profiling and separating dense learner updates from environment stepping. See [sanitized recorded evidence](../colab_mahjax_v1/results/20261203/).
