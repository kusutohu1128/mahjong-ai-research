# AGENTS.md — 開発・実験ルール（エージェント／人間共通）

このリポジトリでコード変更・学習・評価を行うすべてのエージェントと人間が守る規律。違反した結果は採択根拠に使わない。

## 1. 役割分担と学習前二重レビュー（必須ゲート）

- コード実装は実装担当サブエージェント `opus-dev`（Claude Opus 5.5 High）が行う。
- **GPU 学習ジョブは、起動前に実装者とは別のサブエージェント `fable-reviewer`（Claude Fable 5.2 High）による二重レビューを通過していなければ実行しない。**
  1. **実装バグ監査**: 添字・型・dtype、境界条件（全 False マスク、空バッチ、終局ステップ、副露済み手牌など）、情報リーク（非公開情報が方策入力に入っていないか）。
  2. **実験思想・設計監査**: 交絡がないか、検出力が足りるか、報酬勾配でその変更が学習可能か。
- レビュー指摘は修正するか、修正しない理由を書いて記録する。コード変更後は該当部分を再レビューする。

## 2. 実験設計規律（D-23〜D-26）

- **D-23 1行仕様**: 実行前に「比較対象・変える1変数・事前に決めた判定基準・計算予算」を1行で書き、実験ログに残す。
- **D-24 1変数比較**: 同一親・同一学習時間（同一 `--train-seconds`）・1変数変更を原則とする。複数の設定を同時に変えた場合は「同梱比較であり、個別の寄与は未分離」と明記する。学習スループットを変えるコード変更（テレメトリ追加など）も交絡になり得るので記載する。
- **D-25 複数 seed**: 最終採択には独立した学習 seed を複数使う（1 seed の結果は暫定扱い）。
- **D-26 診断を先に**: 外部成績が動かないうちは部品を足さない。先に対局ログで原因を調べる（例: `colab_mahjax_v1/diag_call_shanten_logs.py`、`diag_mortal_breakdown.py`）。

## 3. 来歴と seed 台帳（B-6, B-7, C-12）

- すべての結果 JSON に `colab_mahjax_v1/provenance_meta.py` の来歴を入れる: コード commit と dirty フラグ、エントリスクリプトとコアモジュールの SHA-256（`module_sha256s`）、チェックポイント SHA-256、Mahjax / JAX のバージョン、resume 連鎖をさかのぼった累積学習秒数。
- `docs/SEED_LEDGER.md` の用途区分を守る。
  - 新しい seed 範囲は使う前に台帳へ登録する。スモークテストとデバッグは登録済みのどの範囲とも重ならない seed を使う。
  - 退役（CONSUMED / RETIRED）した Holdout は二度と使わない。
  - 封印 Holdout は台帳の事前登録手順（actor SHA-256、推論設定、ブロック数、主要指標）を踏まずに実行しない。
  - 実行した比較はすべて台帳か結果文書の表に載せる。都合のよい結果だけを選ばない。
- 公開物にはローカル絶対パスや個人名を入れない（`args` / `provenance.lineage.parent_dir` などは公開前にサニタイズする）。

## 4. CPU テスト必須

変更後は次の回帰テスト一式を **CPU で** 通してから完了とする（GPU を掴まないよう必ず `JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=` を付ける）。

```bash
cd colab_mahjax_v1
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python check_call_shanten.py
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python -m unittest test_step2_foundation test_diag_call_shanten_logs -v
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python check_risk_decode.py
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python eval_vs_mortal_libriichi.py --self-test --skip-arena \
    --actor-params <actor_params_Bplusplus_v2.pkl> --out-json /tmp/selftest.json   # parity, mismatch 0 required
cd .. && JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python research_os/test_os.py
```

前提: Python 3.11、`mahjax==0.3.3`、JAX（CPU で可）、optax。`eval_vs_mortal_libriichi.py` の自己テストは actor チェックポイントが必要（公開リポジトリには含まれない）。

## 5. Git

- エージェントは明示的に頼まれない限り `git commit` / `git push` しない。
- チェックポイント、ログ、`*.npz` などの重い成果物はコミットしない（`.gitignore` を参照）。
