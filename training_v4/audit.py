import copy,json,sys
from pathlib import Path
import torch
from teacher import visible_event
ROOT=Path(__file__).resolve().parent.parent
start={'type':'start_kyoku','tehais':[['1m']*13,['2m']*13,['3m']*13,['4m']*13],
       'seed':'must not copy','wall':['5m']*136}
changed=copy.deepcopy(start);changed['tehais'][1]=['9s']*13
assert visible_event(start,0)==visible_event(changed,0)
assert 'seed' not in visible_event(start,0) and 'wall' not in visible_event(start,0)
assert visible_event({'type':'tsumo','actor':1,'pai':'1m'},0)==visible_event({'type':'tsumo','actor':1,'pai':'9s'},0)
assert visible_event({'type':'tsumo','actor':0,'pai':'1m'},0)['pai']=='1m'
d=torch.load(ROOT/'data/mortal-v4-smoke.pt',weights_only=True)
n=0
for g in d['games']:
 for lane in g['trajectories']:
  for row in lane:
   assert row['mask'][row['action']]
   assert torch.isfinite(row['x']).all()
   assert ((row['unseen']>=0)&(row['unseen']<=1)).all()
   n+=1
print(json.dumps(dict(public_input_invariance=True,smoke_decisions=n,all_targets_legal=True)))
