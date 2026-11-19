"""Finish the already-running training experiment: local verification and fixed-opponent matches."""
import gc,hashlib,json,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'scaling_v2'))
from core import load_model
from pipeline import train_batches
name='mortal-v4-student-202m-01'
status=dict(phase='waiting-for-cloud',started=time.time())
sp=ROOT/'runs/training-v4-postprocess.json'
def save():sp.write_text(json.dumps(status,indent=2))
def file_sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def choice_discard(metrics,audit):
 all_n=audit['all_discards'];choice_n=audit['choice_discards']
 return (round(metrics['discard_accuracy']*all_n)-(all_n-choice_n))/choice_n
def main():
 torch.set_num_threads(2);save();deadline=time.monotonic()+7000
 while True:
  r=json.loads((ROOT/'runs/training-v4-cloud-launch.json').read_text())
  if r['phase']=='failed':raise RuntimeError('Cloud training failed: '+r.get('error','unknown'))
  if r['phase']=='complete':break
  if time.monotonic()>deadline:raise TimeoutError('Cloud training did not finish within experiment budget')
  time.sleep(5)
 # Completion is saved immediately before VM cleanup; read cleanup status after it lands.
 for _ in range(20):
  latest=json.loads((ROOT/'runs/training-v4-cloud-launch.json').read_text())
  if 'stop' in latest:
   r=latest;break
  time.sleep(.5)
 report=json.loads((ROOT/'runs'/(name+'.json')).read_text())
 best=ROOT/'checkpoints'/name/'best.pt';last=ROOT/'checkpoints'/name/'last.pt'
 assert file_sha(best)==report['best_checkpoint_sha256']
 artifact_map={i['relative']:i for i in r['artifacts']}
 assert file_sha(last)==artifact_map[str(last.relative_to(ROOT))]['sha256']
 # Safe-load the preserved training state as well as the inference weights.
 saved=torch.load(last,map_location='cpu',weights_only=True)
 assert saved['parameters']==202138913 and saved['optimizer'] and saved['epoch']>=report['best_epoch']
 del saved;gc.collect()
 status['phase']='baseline-on-heldout-data';save()
 baseline,old=load_model(ROOT/'checkpoints/scaling-v2-large.pt','cuda');del old
 test=torch.load(ROOT/'data/mortal-v4-test.pt',weights_only=True)
 lanes=[lane for g in test['games'] for lane in g['trajectories'] if lane]
 with torch.inference_mode():old_metrics=train_batches(baseline,lanes,'cuda',32,4,amp=False)
 del baseline;gc.collect();torch.cuda.empty_cache()
 status['phase']='local-inference-latency';save()
 model,model_state=load_model(best,'cuda');params=sum(p.numel() for p in model.parameters())
 assert params==202138913 and model_state['epoch']==report['best_epoch']
 fixed=torch.load(ROOT/'data/scaling-v2-test.pt',weights_only=True)
 fixed_lanes=[lane[:16] for g in fixed['games'][:2] for lane in g['trajectories'] if lane]
 elapsed=[];legal=True
 with torch.inference_mode():
  row=fixed_lanes[0][0];m=model.empty_memory()
  for tok in row['events']:m=model.update(m,tok[None].cuda())
  model.decide(m,row['x'][None].cuda().float(),row['mask'][None].cuda(),row['unseen'][None].cuda());torch.cuda.synchronize()
  for lane in fixed_lanes:
   m=model.empty_memory()
   for row in lane:
    torch.cuda.synchronize();tick=time.perf_counter()
    for tok in row['events']:m=model.update(m,tok[None].cuda())
    output=model.decide(m,row['x'][None].cuda().float(),row['mask'][None].cuda(),row['unseen'][None].cuda())
    copied={k:v.cpu() for k,v in output.items()};torch.cuda.synchronize()
    elapsed.append((time.perf_counter()-tick)*1000)
    legal=legal and bool(row['mask'][int(copied['logits'].argmax())])
 latency=dict(n=len(elapsed),p50_ms=float(np.percentile(elapsed,50)),p95_ms=float(np.percentile(elapsed,95)),
  max_ms=max(elapsed),over_1500=sum(t>1500 for t in elapsed),all_legal=legal,
  note='Warm FP32 RTX3080Ti, includes pending public-event updates and input/output copies; excludes GUI/network/language generation')
 assert legal
 del model,model_state;gc.collect();torch.cuda.empty_cache()
 status['phase']='paired-matches';save()
 game_report=ROOT/'runs/training-v4-games-student.json'
 log=ROOT/'runs/training-v4-games-student.log'
 if not game_report.exists():
  with log.open('w') as f:
   p=subprocess.run([sys.executable,str(ROOT/'training_v4/play_eval.py'),'--checkpoint',str(best),
      '--report',str(game_report),'--blocks','4'],stdout=f,stderr=subprocess.STDOUT,timeout=900)
  if p.returncode:raise RuntimeError('Student gameplay evaluation failed; see '+str(log))
 new_game=json.loads(game_report.read_text());old_game=json.loads((ROOT/'runs/training-v4-games-baseline.json').read_text())
 assert new_game['phase']==old_game['phase']=='complete'
 before={(g['seed'],g['seat']):g for g in old_game['games']};after={(g['seed'],g['seat']):g for g in new_game['games']}
 assert before.keys()==after.keys()
 pairs=[dict(seed=k[0],seat=k[1],rank_before=before[k]['rank'],rank_after=after[k]['rank'],
    rank_change=after[k]['rank']-before[k]['rank'],score_change=after[k]['score_delta']-before[k]['score_delta']) for k in sorted(before)]
 audit=json.loads((ROOT/'runs/training-v4-data-audit.json').read_text())
 summary=dict(parameters=params,best_epoch=report['best_epoch'],completed_epochs=len(report['history']),
  training_report=str(ROOT/'runs'/(name+'.json')),best_checkpoint=str(best),last_checkpoint=str(last),
  teacher_checkpoint_sha256=report['teacher_sha256'],best_checkpoint_sha256=file_sha(best),
  baseline_test=old_metrics,student_test=report['test'],student_test_constant_memory=report['test_constant_memory'],
  baseline_choice_discard_accuracy=choice_discard(old_metrics,audit['test']),
  student_choice_discard_accuracy=choice_discard(report['test'],audit['test']),
  local_latency=latency,baseline_games=dict(mean_rank=old_game['mean_rank'],mean_score_delta=old_game['mean_score_delta']),
  student_games=dict(mean_rank=new_game['mean_rank'],mean_score_delta=new_game['mean_score_delta']),
  paired_games=pairs,independent_wall_seed_blocks=4,matches_each=16,
  colab_released=r.get('stop',{}).get('code')==0,
  dataset_scope=audit['scope'],
  caveat='Small first-stage imitation experiment; 16 matches per model with only four wall-seed blocks. Not a reliable ranking/strength estimate.')
 (ROOT/'runs/training-v4-summary.json').write_text(json.dumps(summary,indent=2))
 text=f"""# 麻雀AI: Mortal教師による最初の2億モデル学習

教師: 公開Mortal V4 582500互換モデル。上流ソースと重みのハッシュを固定し、AGPLライセンスと帰属を保存。
モデル: {params:,}パラメーターの専用イベント記憶Transformer。
Mortalからのhard-action蒸留を新規seed 42の学習系列として開始。過去モデルは別途保持。

## データと学習

384局・23,040判断。学習256局14,983判断、検証64局4,185判断、最終テスト64局3,872判断。
局seed単位で分離。相手の配牌とツモを教師・学生の入力から除外。全教師行動が合法、変換失敗0。
初回の基礎データは東1局・同点開始。南場や開始時の点差判断を網羅する学習ではない。

L4 1台、batch 32、TBPTT unroll 4、AdamW 3e-5、最大6epoch、patience 3。
検証用打牌一致率を主基準として最良epochを選び、最終テストは選択後に評価。
完了epoch {len(report['history'])}、採用epoch {report['best_epoch']}。
推論用best.ptとoptimizerを含むlast.ptをPCへ取得し、SHA256と安全な読み込みを検証。

## 教師一致率（独立テスト64局）

| 指標 | 以前の簡易教師モデル | 今回のMortal蒸留モデル |
|---|---:|---:|
| 複数候補がある全判断 | {old_metrics['multi_choice_accuracy']:.1%} | {report['test']['multi_choice_accuracy']:.1%} |
| 複数候補がある打牌 | {summary['baseline_choice_discard_accuracy']:.1%} | {summary['student_choice_discard_accuracy']:.1%} |
| 全打牌（強制打牌含む） | {old_metrics['discard_accuracy']:.1%} | {report['test']['discard_accuracy']:.1%} |

一致率は教師の模倣の指標で、勝率や段位ではない。今回の比較は教師・データ量・学習設定が異なる学習系列間の比較であり、単独要因の因果効果を切り分けるものではない。
記憶を固定した対照結果もruns/training-v4-summary.jsonに保存。

## 対局と速度

Mortal教師3人を相手に、同じ4つの配牌seedと全席順を使い各16半荘。
平均順位: 以前 {old_game['mean_rank']:.3f}、今回 {new_game['mean_rank']:.3f}。
平均得点差（25000点開始）: 以前 {old_game['mean_score_delta']:.1f}、今回 {new_game['mean_score_delta']:.1f}。
同じseedの4席は相関する比較ブロック。独立標本16件として扱わない。小標本の動作・傾向確認であり、強さの確証ではない。

3080 Tiの123局面: p95 {latency['p95_ms']:.2f} ms、最大 {latency['max_ms']:.2f} ms、1.5秒超過 {latency['over_1500']}件。
暖機後のFP32。公開イベント更新・入出力転送を含む。起動、GUI、ネットワーク、自然言語生成は除外。

## 保存先

- 推論: checkpoints/{name}/best.pt
- 学習状態: checkpoints/{name}/last.pt
- 学習履歴: runs/{name}.json
- 比較: runs/training-v4-summary.json
- 原データ監査: runs/training-v4-data-audit.json
- 教師の出典: https://huggingface.co/Yuchen1457/mortal-582500
- Mortal上流: https://github.com/Equim-chan/Mortal

途中で発見したtorchバージョン情報の保存形式を修正し、初回ジョブを停止・再実行した。再実行分のみをこの結果に含める。初回ジョブのログはmetadata-retry名で保持。
"""
 (ROOT/'docs/training-v4-first-distillation-20261026.md').write_text(text)
 status.update(phase='complete',finished=time.time(),summary=str(ROOT/'runs/training-v4-summary.json'));save()
 print(json.dumps(summary),flush=True)
try:main()
except Exception as e:
 status.update(phase='failed',error=type(e).__name__+': '+str(e)[-1500:]);save();raise
