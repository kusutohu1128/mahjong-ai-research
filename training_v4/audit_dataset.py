import hashlib,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent.parent
torch.set_num_threads(2)
out={};seen=set()
for split in ('train','validation','test'):
 p=ROOT/'data'/('mortal-v4-'+split+'.pt');d=torch.load(p,weights_only=True)
 seeds={g['seed'] for g in d['games']}
 assert len(seeds)==len(d['games']) and not seeds&seen
 seen.update(seeds);n=0;forced=0;discard=0;choice_discard=0;events=[]
 for g in d['games']:
  for lane in g['trajectories']:
   for r in lane:
    assert r['mask'].shape==(82,) and r['mask'][r['action']]
    assert r['x'].shape==(74,34) and torch.isfinite(r['x']).all()
    assert torch.isfinite(r['unseen']).all() and ((r['unseen']>=0)&(r['unseen']<=1)).all()
    assert r['events'].shape[1]==9
    events.append(r['events'])
    n+=1;single=int(r['mask'].sum())==1;forced+=single
    discard+=bool(r['discard']);choice_discard+=bool(r['discard']) and not single
 t=torch.cat(events)
 hidden_draw=(t[:,0]==3)&(t[:,1]!=1)
 assert not (t[hidden_draw,2]!=0).any()
 out[split]=dict(games=len(seeds),decisions=n,forced_decisions=forced,all_discards=discard,
    choice_discards=choice_discard,opponent_draws_masked=int(hidden_draw.sum()),
    targets_legal=True,sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest())
out['split_by_seed_disjoint']=True;out['mode']='4p-red-single'
out['scope']='Foundation corpus: East 1 at equal starting scores. Does not cover South-round placement or varied opening score pressure.'
(ROOT/'runs/training-v4-data-audit.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out))
