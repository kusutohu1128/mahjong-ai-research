"""Summarize a completed comparison; never choose size from training loss alone."""
from pathlib import Path
import hashlib,json,math
from pipeline import write_json

def main():
    root=Path.cwd();run=root/'runs'
    status=json.loads((run/'scaling-v2-status.json').read_text())
    if status.get('running') is not None or 'finished_at' not in status:
        raise RuntimeError('Comparison is not complete')
    epochs=status['epochs']
    rows=[];split=None;test_seeds=None;cases=None
    for size in ['tiny','medium','large']:
        training=json.loads((run/f'scaling-v2-training-{size}.json').read_text())
        test=json.loads((run/f'scaling-v2-test-{size}.json').read_text())
        timing=json.loads((run/f'scaling-v2-fixed-latency-{size}.json').read_text())
        game=json.loads((run/f'scaling-v2-eval-{size}.json').read_text())
        key=(training['data_sha256'],training['train_games'],training['validation_games'],
             training['batch'],training['unroll'],training['lr'],training['amp'],training['grad_checkpoint'])
        if split is None:split=key
        else:assert key==split
        if test_seeds is None:test_seeds=test['independent_test_seeds']
        else:assert test_seeds==test['independent_test_seeds']
        paired=(timing['corpus_sha256'],timing['case_ids'])
        if cases is None:cases=paired
        else:assert cases==paired
        assert test['epochs']==epochs and len(training['history'])==epochs
        assert all(math.isfinite(v) for v in test['metrics'].values())
        row=dict(size=size,parameters=training['parameters'],epochs=epochs,
            training_seconds=sum(h['seconds'] for h in training['history']),
            peak_training_allocated_gib=max(h['peak_cuda_bytes'] for h in training['history'])/2**30,
            test=test['metrics'],constant_memory=test['constant_memory'],
            paired_response_p95_ms=timing['p95_ms'],paired_response_max_ms=timing['max_ms'],
            paired_cases=timing['n'],paired_deadline_misses=timing['over_1500'],
            actual_game_response=game['response_including_pending_events'],
            checkpoint='checkpoints/scaling-v2-'+size+'.pt',
            checkpoint_sha256=test['checkpoint_sha256'])
        rows.append(row)
    initial=json.loads((root/'scaling_v2/v1-source-hashes.json').read_text())
    protected={n:hashlib.sha256((root/'transformer_v1'/n).read_bytes()).hexdigest()==value
               for n,value in initial.items()}
    protected['CNN']=hashlib.sha256((root/'mahjong_ai.py').read_bytes()).hexdigest()=='1d77d8c44d439946e1a283cf6ee41d3ac9983e93e780cd7124b1b1e8d25ba072'
    result=dict(rows=rows,protected_files_unchanged=protected,
        data_check=json.loads((run/'scaling-v2-data-check.json').read_text()),
        train_games=len(split[1]),validation_games=len(split[2]),test_games=len(test_seeds),
        caveat='Initial common-epoch comparison on synthetic heuristic data. Not converged, no per-size tuning, no human strength or final optimal-size claim.')
    write_json(run/'scaling-v2-comparison.json',result)
    lines=['# 麻雀AI：モデル規模の初期比較','',
        '2026-10-26。既存v1を残してscaling_v2/へ追加。','',
        '## 条件','',
        f'128単局9,833判断を対局単位で{len(split[1])}局の訓練と{len(split[2])}局の検証に分離。',
        '別seedの16単局1,208判断を独立テストとして使用。3サイズで同じデータと分割。',
        '教師は簡易のシャンテン・受け入れ方策。行動を15%ランダムにしても教師の正解は変更しない。',
        f'全サイズ{epochs}epoch、batch8、unroll2、AdamW lr=1e-4、BF16、activation checkpointing。',
        '同じデータ回数の比較であり、同じ計算時間ではない。幅・深さ・ヘッド数も異なる。','',
        '## 独立テストと学習コスト','',
        '| 規模 | 打牌の教師一致率 | 聴牌Brier ↓ | 待ちBrier ↓ | 牌枚数MAE ↓ | 学習時間 | GPU割当ピーク |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        m=r['test']
        lines.append(f"| {r['parameters']:,} | {m['discard_accuracy']:.2%} | {m['tenpai_brier']:.6f} | {m['wait_brier']:.6f} | {m['hand_count_mae']:.4f} | {r['training_seconds']:.1f}秒 | {r['peak_training_allocated_gib']:.2f}GiB |")
    m=rows[0]['test']
    lines+=['',f"常に0を出す基準のBrier: 聴牌={m['tenpai_always_zero_brier']:.6f}、待ち={m['wait_always_zero_brier']:.6f}。",
        'Brierは小さいほど良い。公開されたリーチ等の効果と、出現率の偏りを含む。確率校正や高度な読みを保証しない。',
        '待ちは手の構造上の完成牌。役・フリテン・実際のロン可否とは別。','',
        '## 固定した同じ局面での速度','',
        '同じ独立テストの公開イベント列と観測を固定して、GPUのウォーム推論で比較。',
        '入力転送・記憶更新・候補/予測出力のCPU転送を含む。',
        'プロセス起動、モデルロード、GUI、通信、JSON表示、日本語文章生成は含まない。','',
        '| 規模 | 件数 | 応答p95 | 最大 | 1.5秒超過 |','|---|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['parameters']:,} | {r['paired_cases']} | {r['paired_response_p95_ms']:.2f}ms | {r['paired_response_max_ms']:.2f}ms | {r['paired_deadline_misses']} |")
    lines+=['',
        '別途、各モデルを簡易教師3席と4東風戦させた動作・応答時間の測定も実施。',
        '実対局ではモデルごとに選ぶ牌と局面列が変わるため、速度の厳密比較には上の固定局面を用いる。',
        '順位は少数試行のため実力比較には使わない。','',
        '## メモリの診断','',
        '| 規模 | 継続記憶ありの打牌一致率 | 記憶を定数にした一致率 |','|---|---:|---:|']
    for r in rows:
        lines.append(f"| {r['parameters']:,} | {r['test']['discard_accuracy']:.2%} | {r['constant_memory']['discard_accuracy']:.2%} |")
    lines+=['',
        'この置換だけでメモリの効果を断定しない。unroll2の初期学習で、長期履歴への学習は限定的。','',
        '## 解釈と制約','',
        '- 2億モデルも学習・推論が可能かを実測した。GPU割当ピークはPyTorchのallocatedで、CUDA context、他アプリ等を含むGPU全体の使用量ではない。',
        f'- {epochs}epochの初期学習であり、収束までの比較やサイズごとのハイパーパラメーター調整ではない。',
        '- 打牌一致率は簡易教師をどれだけ模倣したかであり、麻雀の勝率や段位ではない。',
        '- 予測は未校正。入力は公開情報と自分の手牌のみ、隠れた手牌は正解ラベル専用。',
        '- 同じコーパス・分割・テスト・固定速度ケースが3サイズで一致することを検査。',
        '- 非公開情報のマスク、全行の合法教師ラベル、牌枚数の制約、記憶復元等の検査を実施。',
        '- 強いAIの蒸留・自己対局・自然言語の理由生成・定型経路はまだ追加していない。',
        '- 次に学習量と教師の品質を上げ、予測・履歴・メモリの設計を検証する。モデル規模の最終決定は保留。','',
        '## ファイル','',
        '- scaling_v2/README.md: 実行方法とモデル構成。',
        '- scaling_v2/Colab_Compare.ipynb: ソース内包のColab用。Drive保存・再開に対応。Colab実行自体は未検証。',
        '- checkpoints/scaling-v2-{tiny,medium,large}.pt: 学習結果と最適化器等。',
        '- runs/scaling-v2-comparison.json: 比較の数値。',
        '- runs/scaling-v2-training-*.json: 学習・検証履歴。',
        '- runs/scaling-v2-test-*.json: 独立テスト。',
        '- runs/scaling-v2-fixed-latency-*.json: 同じ局面での速度。',
        '- runs/scaling-v2-eval-*.json、trace-*.jsonl: 実対局の動作と判断記録。','',
        '元のv1/CNNファイルが保存時点から変わっていないか: '+json.dumps(protected,ensure_ascii=False)]
    report=root/'docs/scaling-v2-comparison-20261026.md'
    report.write_text('\n'.join(lines)+'\n')
    print(report)
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
