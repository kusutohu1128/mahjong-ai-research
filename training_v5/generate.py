"""Generate fixed per-half-game shards; aggregate only after all split checks pass."""
import hashlib,json,subprocess,sys,time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent.parent
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
plan=json.loads((ROOT/'training_v5/plan.json').read_text())
status=dict(phase='collecting',started=time.time(),completed=[],plan=plan)
sp=ROOT/'runs/training-v5-data-status.json'
def save():sp.write_text(json.dumps(status,indent=2))
save()
data_root=ROOT/'data/training_v5';data_root.mkdir(exist_ok=True)
for split,counts in plan['splits'].items():
 files=[]
 for source,n in [('expert',counts['expert']),('student',counts['student'])]:
  seed=counts['seed']+(100 if source=='student' else 0)
  for i in range(0,n,4):
   output=data_root/f'{split}-{source}-{i:03d}.pt';files.append(output)
   if output.exists():
    meta=json.loads(Path(str(output)+'.json').read_text())
    if meta['sha256']!=sha(output):raise ValueError('Existing shard corrupted')
   else:
    log=ROOT/'runs'/f'training-v5-collect-{split}-{source}-{i:03d}.log'
    cmd=[sys.executable,str(ROOT/'training_v5/collect.py'),'--games',str(min(4,n-i)),
       '--seed',str(seed+i),'--source',source,'--beta',str(plan['beta']),'--output',str(output)]
    with log.open('w') as f:p=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    if p.returncode:
     status.update(phase='failed',error=dict(log=str(log),code=p.returncode));save();raise SystemExit(p.returncode)
   meta=json.loads(Path(str(output)+'.json').read_text())
   status['completed'].append(dict(split=split,source=source,path=str(output),**{k:meta[k] for k in
     ('games','rounds','decisions','student_seat_decisions','student_teacher_disagreements','south_decisions','unequal_score_decisions')}))
   save();print('SHARD',split,source,i,meta['decisions'],flush=True)
 merged=None;games=[]
 for path in files:
  d=torch.load(path,weights_only=True)
  if merged is None:merged={k:v for k,v in d.items() if k!='games'}
  games.extend(d['games'])
 merged.update(games=games,source_shards=[dict(path=str(p.relative_to(ROOT)),sha256=sha(p)) for p in files])
 out=ROOT/'data'/f'mortal-v5-{split}.pt'
 if out.exists():raise FileExistsError('Combined split exists; do not silently overwrite')
 torch.save(merged,out)
 status[split]=dict(path=str(out),sha256=sha(out),games=len(games));save()
print('DATA_READY',flush=True)
status.update(phase='ready',finished=time.time());save()
