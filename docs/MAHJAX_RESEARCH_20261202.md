# 最新研究概要 / Latest research update (2026-12-02 JST)

> Historical snapshot / 過去の記録。最新状況: [2026-12-04](MAHJAX_RESEARCH_20261204.md).

## 研究目的

四人打ちリーチ麻雀を題材に、外部牌譜や教師モデルに依存しない自己対戦強化学習を研究する。部分観測・確率的な報酬・長期の信用割り当てを持つ環境で、計算資源あたりの棋力向上を評価する。旧Mortal改良系統とは区別する。

## 実測結果

| 実験 | 結果 |
| --- | --- |
| T4シミュレーション | 30,190.2 steps/s、1024並列環境、500 step、計測16.959秒、65完了半荘 |
| PPO v1 | 対ルールAI平均順位 2.2186 → 2.2240、10,751半荘 |
| PPO per-player GAE | 371,784 parameters、10,142半荘、9,830,400 steps、1,454.4秒、平均順位2.2186 → 1.7510 |
| Phase 2 A | 半荘単位PPO、603.0秒、対ルールAI 2.1406、対PPO 3.4102 |
| Phase 2 B | 局単位GRP＋特権Critic、601.6秒、対ルールAI 1.6680、対PPO 3.4258 |
| Phase 2 C | B＋CRN分岐、608.3秒、対ルールAI 3.3633、対PPO 3.8203 |
| Phase 2 B+ | 812,389 actor parameters、605.7秒、対ルールAI 1.2031、対PPO 2.8750、対B 1.8633 |

B+はシャンテン特徴、18種類の対称変換、過去モデルとの対戦、GRP学習増強などをまとめて導入した。対ルールAIの1位率85.94%、4位率1.56%。各対戦条件128半荘（32牌山seed、4席回転）で、B+の対ルールAI平均順位の探索的95%区間は[1.1103, 1.2959]。対PPOは[2.6933, 3.0567]。学習seedは単一で、各追加要素の寄与は未分離。B+のGPU機種は保存された評価JSONのみでは確定できない。時間はPhase 2ではJITと評価を除いた学習時間。局単位のepisode数は半荘数ではない。

Phase 1の診断で、局単位GRP＋CRNは半荘MCに対しSNR/GPU秒の比143.67を報告した。ただし参照推定量・有限サンプル・計測条件に依存する診断値であり、実際の学習速度や棋力の改善倍率ではない。Phase 2 Cは棋力で退行している。無偏性や高速化の保証を主張しない。

## 既存Mortal改良系統（別実験）

11月30日のローカル研究では約28,672学習半荘を報告。Anchored FQI候補は独立評価1,024半荘で平均順位2.5205となり不採用。12月1日の決定化探索の教師検証は128半荘で2.578125、12月2日のOracle RL v3c/v4は各1,024半荘で2.5068359375 / 2.5107421875。いずれも基準2.5を上回る棋力向上は確認できていない。比較条件を横断した直接順位付けはできない。

## 次の研究（提案）

- 1か月目: Cloud TPU互換性、BF16/FP32混合精度、XLAコンパイル時間、メモリ、GPU/TPU処理性能の測定。
- 2–3か月目: 同一計算予算・複数独立学習seedによる局単位GRP、Critic、対称性、過去対戦相手のアブレーション。CRNは診断値だけで採用しない。
- 4–5か月目: 有効な手法のみを大型化し、自己対戦・リーグ学習を拡張。イベント履歴・対戦相手予測メモリも評価。
- 6か月目: ルール差の監査、未知牌山の独立評価、成果・失敗・再現条件・TPU性能の公開。新規性が得られた場合はプレプリントを検討。

これは計画であり、TPU採択、学習速度、棋力、論文発表の保証ではない。18種の厳密対称性（スート置換×三元牌巡回）を用いる現行実装を優先する。反転や追加の牌置換はドラ・行動・ルール整合性を検証してから扱う。

## Evidence and scope (English)

The source snapshot and recorded reports are available in [colab_mahjax_v1](../colab_mahjax_v1/). The current training results demonstrate promising improvement against a rule-based opponent, not a state-of-the-art result. Prior Mortal-initialized studies remain negative on sealed holdouts. The six-month TPU plan is proposed, not completed. The private trajectories, weights, sealed evaluation manifests and full cloud receipts are not published. No independent rerun was performed for this release.
