# 麻雀AI研究 — JAXネイティブ自己対戦 (`mahjong-ai-research`)

> **English:** [README.en.md](README.en.md) · **最新研究ノート:** [2026-12-06](docs/MAHJAX_RESEARCH_20261206.md) · **Seed台帳:** [SEED_LEDGER.md](docs/SEED_LEDGER.md) · **誤記・制約:** [ERRATA.md](docs/ERRATA.md)

## このリポジトリについて

四人打ちリーチ麻雀を題材に、**人間の牌譜や既存強豪AIの模倣に頼らず、ランダム初期化からの自己対戦強化学習だけでどこまで強くなれるか**を検証する独立研究リポジトリです。

JAX ネイティブの高速麻雀シミュレータ（Mahjax）上の学習コード、強豪ベースライン（Mortal V4）に対する厳密な評価・統計比較基盤、対局ログの精密診断ツール、オンライン対戦クライアント（`HakuZero`）、およびこれまでの**成功・失敗・有意差なしの全実験記録**をまとめて公開しています。

## 研究の意義・狙い

1. **多人数・不完全情報・高分散ゲームの難問に挑む**
   麻雀は「4人対戦」「他家の手牌が見えない不完全情報」「配牌・ツモによる高い運要素」「半荘（複数局）を通じた長期的な着順最適化」という、強化学習にとって極めて難しい要素をすべて備えたテストベッドです。
2. **個人・単一GPU規模でも回る計算効率の追求**
   大規模クラスタや膨大な教師データに頼るのではなく、**1枚のGPU（RTX 3080 Ti / Colab 等）でも現実的な時間で検証できる手法**（局単位の順位予測 GRP、学習時のみ非公開情報を使う非対称クリティック、18倍対称性、分散低減など）を開拓します。
3. **「強くなったと錯覚しない」再現可能な実験基盤の確立**
   麻雀は運の分散が大きく、少数の対局やシードの使い回しで「改善したように見える錯覚」が簡単に起きます。本研究では、**同一牌山・4席回転によるペア比較、Seed台帳による封印Holdout管理、事前登録、失敗結果やバグ（Errata）の透明な公開**を徹底し、科学的に検証可能な研究プロセス自体を重視しています。

---

## 現在地（2026-12-06 JST）

ゼロ初期化からの自己対戦（JAX / Mahjax）は、強豪ベースラインである **3× Mortal V4（対等ライン `2.50`）には依然として到達していません**。一方で、大規模開発セット（Dev-1000: 4,000半荘）において自己最高値を更新し、停滞の根本原因を特定して次フェーズ（`HakuZero-v7`）のゼロベース再設計へ移行する段階に入っています。

| 指標 | 最新値（`T2b-Treat`, 2026-12-06） | 備考 |
| --- | --- | --- |
| **対 3× Mortal V4（Dev-1000, 4,000半荘）** | 平均順位 **`2.7245`** `[2.6930, 2.7560]` / 天鳳pt **`-17.30`** | 初期 `v5`（`2.9075`）から累積 **`-0.1830`**（`+15.01pt`）改善 |
| **2時間 CRN 対照比較（`T2b-Treat − Ctrl`）** | `Δrank = -0.0355` `[-0.0768, +0.0065]` / **`Δpt = +3.85`** `[+0.60, +7.05]` | 1学習 seed（`20261208`）暫定・順位 CI は 0 を跨ぐ |
| **RiichiLab オンラインランク戦（`HakuZero`）** | 153半荘完了・平均順位 **`2.2876`** / `fallbacks = 0` | CPU 推論（検証 `p99 = 5.43 ms`）。混合対戦相手のため Mortal 比較の代替ではない |
| **封印 Holdout（`3,000,000..3,000,999`）** | **未使用（温存中）** | 事前登録プロトコル（[SEED_LEDGER.md](docs/SEED_LEDGER.md)）に従い管理 |

> **注意（研究上の制約）:** 上記の Dev-1000 は開発セットであり最終採択根拠ではありません。過去の `v5` 系譜には E1 バグ（ツモ切りペナルティ未適用）や CRN 表現誤記などの制約があります（詳細: [ERRATA.md](docs/ERRATA.md)）。

---

## 最新の主要結果（Dev-1000: 1,000牌山 × 4席 = 各4,000半荘）

| 方策 / 実験 | 推論設定（`alpha`, guard） | 平均順位 | 95% Bootstrap CI | 天鳳 pt/半荘 | 和了 / 放銃 / 副露 |
| --- | --- | ---: | --- | ---: | ---: |
| `v5` initial (45m) | `a60`, `off` | 2.9075 | [2.8748, 2.9402] | -32.31 | 16.87% / 15.99% / 15.62% |
| R4: `step5_pool` (45m) | `a60`, `v1` | 2.7925 | [2.7615, 2.8245] | -23.11 | 17.73% / 13.90% / 20.10% |
| R1: `T1'-Treat` (45m) | `a0`, `v1` | 2.7643 | [2.7342, 2.7950] | -19.68 | 18.21% / 13.74% / 21.61% |
| T2a: `T1'-Treat` | `a0`, `v2` | 2.7625 | [2.7320, 2.7938] | -19.73 | 18.62% / 14.01% / 27.95% |
| `T2b-Ctrl` (2h, CRNなし) | `a0`, `v2` | 2.7600 | [2.7280, 2.7927] | -21.15 | 18.95% / 15.26% / 30.75% |
| **`T2b-Treat` (2h, CRNあり)** | `a0`, `v2` | **2.7245** | **[2.6930, 2.7560]** | **-17.30** | 18.99% / 14.62% / 29.17% |

- **寄与分解（R1〜R4）**: `step5_pool` 系譜学習そのものが **`-0.1048 [-0.1483, -0.0620]`** の純粋な改善を生んでいたことを確認。一方 `risk_alpha=60` の効果は `-0.0010` と実質ゼロだったため、`alpha=0` を標準化しました。
- **詳細・全ペア差**: [2026-12-06 研究ノート](docs/MAHJAX_RESEARCH_20261206.md) · [結果JSON一式](colab_mahjax_v1/results/20261206/)

---

## 特定された構造ボトルネックと次フェーズ（`HakuZero-v7`）

学習コストゼロの **Phase 0 精密診断（D0-a〜D0-f）** により、`2.72` 付近で頭打ちになる根本原因を特定しました：

1. **序盤の面前打牌が最大の損失源**: Mortal V4 基準の Q 後悔分解（59,073判断）で、全後悔の **`90.9%` が打牌**（うち序盤 `t<=5, sh>=2` の面前打牌だけで **`54.3%`**）。
2. **字牌の入力表現欠陥（オタ風異常保持）**: 34牌テンソルに牌ごとの自風・場風・役牌フラグがなく、序盤に孤立オタ風を残す率が **`59.5%`**（Mortal `22.1%` の2.7倍）。
3. **オーラス状況感応度ゼロ**: 南4局オーラスの副露率がトップ目 `26.2%` vs ラス目 `26.0%` と無反応で、ラス確和了率が **`45.7%`**（Mortal `16.1%` の2.8倍）。
4. **ロジット過飽和と外付けガード依存**: 非リーチ打牌の **`53.2%`** が `p_top1 > 0.99` に飽和。外付けガード撤去で 400半荘 `2.7775 → 2.8350` と悪化。
5. **1手先読みでは壁を越えない**: 上位3候補 × 4並列ロールアウト（96半荘）で `2.5104 [2.333, 2.688]`（ベースと互角）。探索より先に表現・構造刷新が必要と確定。

**次フェーズ（`HakuZero-v7`）** では、11.5時間継承してきた v5〜v6 重みを一度リセットし、牌ごとの風・役牌・数牌位置チャネル（`fast_observe_v7`）＋ 18×対称不変 `Tile-Transformer v7` ＋ Top-Down FiLM（局・順位・点差変調）によるゼロベース再設計へ進みます。

---

## 研究ログ・タイムライン

| 日付 | 主な内容 | ドキュメント |
| --- | --- | --- |
| **2026-12-05〜06** | Dev-1000 寄与分解（R1–R4）、ガード v2、2h CRN 対照（`T2b`）、RiichiLab 稼働、Phase 0 精密診断、`v7` 設計方針 | [MAHJAX_RESEARCH_20261206.md](docs/MAHJAX_RESEARCH_20261206.md) |
| **2026-12-04** | 400半荘 Holdout（退役済み）、4,096半荘内部ラダー、D-26 鳴き診断、D1 ガード、事前登録 `T1'` | [MAHJAX_RESEARCH_20261204.md](docs/MAHJAX_RESEARCH_20261204.md) |
| **2026-12-03** | B++ v1–v5 自己対戦、libriichi / Mortal 外部評価、TPU v5e-1 vs T4 ベンチマーク | [MAHJAX_RESEARCH_20261203.md](docs/MAHJAX_RESEARCH_20261203.md) |
| **2026-12-02** | Mahjax シミュレーション速度検証、Per-player GAE PPO、Phase 2 A/B/C/B+ パイロット | [MAHJAX_RESEARCH_20261202.md](docs/MAHJAX_RESEARCH_20261202.md) |
| **2026-10〜11** | PyTorch イベント記憶 Transformer、Mortal 蒸留・追加学習（S24 / FS3–FS9）、LLM 判断実験、ブラウザ麻雀 | [OVERVIEW_JA.md](docs/OVERVIEW_JA.md) · [RESULTS.md](docs/RESULTS.md) |

---

## ディレクトリ構成

### 現行トラック（12月〜：JAXネイティブ自己対戦）

| パス | 役割 |
| --- | --- |
| [colab_mahjax_v1/](colab_mahjax_v1/) | 現行コア実装（`fast_mahjax.py`, `call_shanten.py`, `risk_decode.py`, `crn_branch_module.py`, `phase2d_arm_bplusplus_v2.py`）、Mortal 外部評価、内部ラダー、診断スクリプト（`diag_*.py`）、RiichiLab クライアント（`riichilab_bot.py`）、CPU 回帰テスト |
| [colab_mahjax_v1/results/](colab_mahjax_v1/results/) | サニタイズ済み実験結果 JSON（`20261203/`, `20261204/`, `20261206/`） |
| [research_os/](research_os/) | 実験 DAG・判定ルール・`INVALID` / `FAIL` 分離およびモックテスト |
| [docs/](docs/) | 研究ノート、事前登録、Seed 台帳（[SEED_LEDGER.md](docs/SEED_LEDGER.md)）、誤記一覧（[ERRATA.md](docs/ERRATA.md)）、来歴（[PROVENANCE.md](docs/PROVENANCE.md)）、索引（[SOURCE_INDEX.md](docs/SOURCE_INDEX.md)） |
| [data/experiment_index.csv](data/experiment_index.csv) | 10月〜12月6日までの主要比較 49 件の機械可読インデックス |
| [AGENTS.md](AGENTS.md) | 実験規律（D-23〜D-26）、学習前二重レビューゲート、必須 CPU テスト手順 |

### 凍結済み・別系統トラック（10〜11月）

| パス | 役割 |
| --- | --- |
| [browser_game/](browser_game/) | 人間 vs 3× Mortal V4 のローカル対局・牌譜再生アプリ（[解説](docs/BROWSER_GAME.md)） |
| [jev_agent/](jev_agent/) | 外部 LLM API による判断実験・ルール理解 100 問テスト（[解説](docs/LLM_AGENTS.md)） |
| `transformer_v1/`, `scaling_v2/`, `distributed_v3/`, `training_v4/`, `training_v5/`, `experiments/` | 10〜11月期の PyTorch モデル・蒸留・Mortal 追加学習スナップショット（[旧README](docs/README_20261119.md)） |

---

## セットアップとテスト（CPU）

対象環境: Python 3.11+、`mahjax==0.3.3`、JAX、Optax。

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r colab_mahjax_v1/requirements.txt

# 必須 CPU 回帰テスト（AGENTS.md §4）
cd colab_mahjax_v1
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python check_call_shanten.py
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python -m unittest test_step2_foundation test_diag_call_shanten_logs test_diag_dev1000_deep -v
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python check_risk_decode.py
cd .. && JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python research_os/test_os.py
```

---

## 研究の透明性と公開範囲

- 失敗した仮説や有意差の出なかった実験もすべて公開しています。
- 認証情報、ローカル絶対パス、第三者のモデル重み、未加工の全対局ログ、重いチェックポイント（`*.pkl` / `*.npz`）はリポジトリに含めていません。詳細は [PROVENANCE.md](docs/PROVENANCE.md) を参照してください。
