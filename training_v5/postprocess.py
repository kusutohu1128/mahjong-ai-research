"""Frozen phase-2 evaluation: common decoder, fresh wall-seed blocks, no selection on games."""
import gc,hashlib,json,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'scaling_v2'))
from core import load_model
from batches import train_batches
plan=json.loads((ROOT/'training_v5/plan.json').read_text());name=plan['name']
status=dict(phase='waiting-for-data',started=time.time())
sp=ROOT/'runs/training-v5-postprocess.json'
def save():sp.write_text(json.dumps(status,indent=2))
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def matches(label,path):
 target=ROOT/'runs'/f'training-v5-games-{label}.json'
 if target.exists():
  if json.loads(target.read_text())['phase']=='complete':return json.loads(target.read_text())
  raise RuntimeError('Partial game report exists; explicit recovery required')
 with (ROOT/'runs'/f'training-v5-games-{label}.log').open('w') as f:
  p=subprocess.run([sys.executable,str(ROOT/'training_v5/play_eval.py'),'--checkpoint',str(path),
    '--report',str(target),'--blocks',str(plan['final_gameplay']['blocks']),
    '--seed-base',str(plan['final_gameplay']['seed_base'])],stdout=f,stderr=subprocess.STDOUT,timeout=1200)
 if p.returncode:raise RuntimeError('Gameplay failed: '+label)
 return json.loads(target.read_text())
def main():
 torch.set_num_threads(2);save();deadline=time.monotonic()+9600
 while True:
  d=json.loads((ROOT/'runs/training-v5-data-status.json').read_text())
  if d['phase']=='failed':raise RuntimeError('Data collection failed')
  if d['phase']=='ready':break
  if time.monotonic()>deadline:raise TimeoutError('Data not ready')
  time.sleep(5)
 # These evaluation results never feed the training/selection process.
 game={}
 for label,path in [('v2',ROOT/'checkpoints/scaling-v2-large.pt'),('v4',ROOT/plan['warm_start'])]:
  status.update(phase='baseline-matches',current_model=label);save()
  game[label]=matches(label,path)
 status['phase']='waiting-for-cloud';save()
 while True:
  cloud=json.loads((ROOT/'runs/training-v5-cloud-launch.json').read_text())
  if cloud['phase']=='failed':raise RuntimeError('Cloud training failed: '+cloud.get('error','unknown'))
  if cloud['phase']=='complete':break
  if time.monotonic()>deadline:raise TimeoutError('Cloud experiment exceeded budget')
  time.sleep(5)
 report=json.loads((ROOT/'runs'/(name+'.json')).read_text())
 best=ROOT/'checkpoints'/name/'best.pt';last=ROOT/'checkpoints'/name/'last.pt'
 assert sha(best)==report['best_checkpoint_sha256']
 expected={x['relative']:x for x in cloud['artifacts']}
 assert sha(last)==expected[str(last.relative_to(ROOT))]['sha256']
 saved=torch.load(last,map_location='cpu',weights_only=True)
 assert saved['parameters']==202138913 and saved['optimizer'] and saved['epoch']>=report['best_epoch']
 del saved;gc.collect()
 status['phase']='held-out-metrics';save()
 data=torch.load(ROOT/'data/mortal-v5-test.pt',weights_only=True)
 lanes=[lane for g in data['games'] for lane in g['trajectories'] if lane]
 metrics={}
 for label,path in [('v2',ROOT/'checkpoints/scaling-v2-large.pt'),('v4',ROOT/plan['warm_start'])]:
  model,s=load_model(path,'cuda');del s
  with torch.inference_mode():metrics[label]=train_batches(model,lanes,'cuda',32,4,amp=False)
  del model;gc.collect();torch.cuda.empty_cache()
 metrics['v5']=report['test']
 status['phase']='local-latency';save()
 model,s=load_model(best,'cuda')
 assert sum(p.numel() for p in model.parameters())==202138913
 fixed=torch.load(ROOT/'data/scaling-v2-test.pt',weights_only=True)
 fixed_lanes=[l[:16] for g in fixed['games'][:2] for l in g['trajectories'] if l]
 times=[];legal=True
 with torch.inference_mode():
  r=fixed_lanes[0][0];m=model.empty_memory()
  for t in r['events']:m=model.update(m,t[None].cuda())
  model.decide(m,r['x'][None].cuda().float(),r['mask'][None].cuda(),r['unseen'][None].cuda());torch.cuda.synchronize()
  for lane in fixed_lanes:
   m=model.empty_memory()
   for r in lane:
    torch.cuda.synchronize();tick=time.perf_counter()
    for t in r['events']:m=model.update(m,t[None].cuda())
    z=model.decide(m,r['x'][None].cuda().float(),r['mask'][None].cuda(),r['unseen'][None].cuda())
    out={k:v.cpu() for k,v in z.items()};torch.cuda.synchronize();times.append((time.perf_counter()-tick)*1000)
    legal=legal and bool(r['mask'][int(out['logits'].argmax())])
 latency=dict(n=len(times),p50_ms=float(np.percentile(times,50)),p95_ms=float(np.percentile(times,95)),
   max_ms=max(times),over_1500=sum(x>1500 for x in times),all_legal=legal,
   scope='Warm FP32 RTX3080Ti including pending public events and input/output transfer; no GUI/network/language generation.')
 del model,s;gc.collect();torch.cuda.empty_cache()
 status['phase']='candidate-matches';save();game['v5']=matches('v5',best)
 keysets=[{(x['seed'],x['seat']) for x in g['games']} for g in game.values()]
 assert keysets[0]==keysets[1]==keysets[2]
 summary=dict(name=name,best_epoch=report['best_epoch'],completed_epochs=len(report['history']),
  metrics=metrics,local_latency=latency,
  matches={k:{z:v[z] for z in ('mean_rank','mean_score_delta','independent_wall_seed_blocks','decoder')} for k,v in game.items()},
  paired_block_ranks={k:v['blocks'] for k,v in game.items()},
  data_audit=json.loads((ROOT/'runs/training-v5-data-audit.json').read_text()),
  weights=str(best),training_state=str(last),weights_sha256=sha(best),
  colab_released=cloud.get('stop',{}).get('code')==0,
  candidate_status='Experimental; gameplay results descriptive on eight fixed wall seeds, not a precise strength estimate.',
  caveat='New full-half-game data, student rollouts, replay, warm start and a common physical-action decoder; not a single-factor causal ablation.')
 (ROOT/'runs/training-v5-summary.json').write_text(json.dumps(summary,indent=2))
 lines=['# 麻雀AI: 半荘全体と学生ロールアウトによる第2段階学習','',
  '約2億パラメーター。前回のMortal蒸留モデルから重みを引き継ぎ、新しいAdamWで継続。',
  '教師の半荘と学生が実際に進めた半荘を集約。学生席の判断には常にMortal教師のラベルを付与し、旧学習データも再利用。',
  '点数・局情報は既存74チャンネルに含まれることを確認。追加の非公開入力なし。',
  '既存82行動IDを維持し、同じIDの通常5/赤5・ツモ切り・鳴きの実行規則を全比較モデルで統一。',
  '実行中と記録したイベントを再生した判断は、事前確認64局面で一致。','',
  f'最大4epoch、採用epoch {report["best_epoch"]}。開始時epoch 0も選択対象。',
  '検証の非強制判断のpolicy NLLで選択。対局結果をモデル選択に使わない。','',
  '| モデル | 選択肢のある打牌一致率 | 最終比較の平均順位 |',
  '|---|---:|---:|']
 for label in ('v2','v4','v5'):
  lines.append(f'| {label} | {metrics[label]["choice_discard_accuracy"]:.1%} | {game[label]["mean_rank"]:.3f} |')
 lines+=['','各モデル32半荘。配牌seed8個×全4席。各seedの4席は相関する比較ブロックとして扱う。',
  '対局は未学習の同一8seed、Mortal3体、共通の実行規則。小標本の暫定比較であり、確定的な強さや段位を示さない。','',
  f'3080Ti、123局面のp95 {latency["p95_ms"]:.2f} ms、最大 {latency["max_ms"]:.2f} ms。1.5秒超過{latency["over_1500"]}。',
  '暖機後のFP32。公開イベント更新と入出力転送を含む。起動・GUI・通信・文章生成は含まない。','',
  f'推論用: checkpoints/{name}/best.pt',
  f'学習状態: checkpoints/{name}/last.pt',
  '詳細: runs/training-v5-summary.json',
  'データ監査: runs/training-v5-data-audit.json',
  '事前固定した条件: training_v5/plan.json',
  '方法の参考: https://proceedings.mlr.press/v15/ross11a.html',
  '一回のDAgger型データ集約であり、論文の保証をそのまま主張するものではない。']
 (ROOT/'docs/training-v5-half-dagger-20261026.md').write_text('\n'.join(lines)+'\n')
 status.update(phase='complete',finished=time.time(),summary=str(ROOT/'runs/training-v5-summary.json'));save()
 print(json.dumps(summary),flush=True)
try:main()
except Exception as e:
 status.update(phase='failed',error=type(e).__name__+': '+str(e)[-1500:]);save();raise
