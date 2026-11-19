"""Verify downloaded shared-Drive weights and measure local event+decision latency."""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'scaling_v2'))
from core import load_model
sys.path.insert(0,str(ROOT/'distributed_v3'))
from protocol import weight_hash
torch.set_num_threads(2)
live=json.loads((ROOT/'runs/colab-drive-live-v3.json').read_text())
expected=live['local_checkpoint']
checkpoint=Path(expected['path'])
assert hashlib.file_digest(checkpoint.open('rb'),'sha256').hexdigest()==expected['sha256']
model,state=load_model(checkpoint,'cuda')
assert state['weight_hash']==expected['weight_hash']==weight_hash(state['model'])
parameters=sum(p.numel() for p in model.parameters())
assert parameters==202138913
corpus=ROOT/'data/scaling-v2-test.pt'
data=torch.load(corpus,weights_only=True)
assert not set(state['train_games']).intersection(g['seed'] for g in data['games'])
lanes=[t[:16] for g in data['games'][:2] for t in g['trajectories'] if t]
latency=[];case_ids=[];legal=True
with torch.inference_mode():
 r=lanes[0][0];m=model.empty_memory()
 for token in r['events']:m=model.update(m,token[None].cuda())
 model.decide(m,r['x'][None].cuda().float(),r['mask'][None].cuda(),r['unseen'][None].cuda())
 torch.cuda.synchronize()
 torch.cuda.reset_peak_memory_stats()
 for i,lane in enumerate(lanes):
  memory=model.empty_memory()
  for j,row in enumerate(lane):
   torch.cuda.synchronize();start=time.perf_counter()
   for token in row['events']:memory=model.update(memory,token[None].cuda())
   output=model.decide(memory,row['x'][None].cuda().float(),row['mask'][None].cuda(),row['unseen'][None].cuda())
   copied={k:v.cpu() for k,v in output.items()}
   torch.cuda.synchronize();latency.append((time.perf_counter()-start)*1000)
   choice=int(copied['logits'].argmax(-1))
   legal=legal and bool(row['mask'][choice])
   case_ids.append([i,j])
assert legal and all(np.isfinite(latency))
result=dict(checkpoint=str(checkpoint),parameters=parameters,weight_hash=expected['weight_hash'],
 gpu=torch.cuda.get_device_name(),torch=torch.__version__,samples=len(latency),
 corpus_sha256=hashlib.file_digest(corpus.open('rb'),'sha256').hexdigest(),case_ids=case_ids,
 p50_ms=float(np.percentile(latency,50)),p95_ms=float(np.percentile(latency,95)),
 p99_ms=float(np.percentile(latency,99)),max_ms=max(latency),over_1500=sum(t>1500 for t in latency),
 all_actions_legal=legal,peak_cuda_bytes=torch.cuda.max_memory_allocated(),raw_ms=latency,
 note='Warm FP32 local inference including all intervening public event updates and input/output transfer. Excludes process startup, network, GUI and language generation; this is latency verification, not playing strength.')
(ROOT/'runs/colab-drive-v3-local-inference.json').write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k not in ('case_ids','raw_ms')}),flush=True)
