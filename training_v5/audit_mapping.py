"""Audit the teacher's MJAI-to-physical-action conversion."""
import json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'training_v4'))
from teacher import Teacher
from riichienv import RiichiEnv
torch.set_num_threads(2)
teacher=Teacher('cuda');stats=dict(decisions=0,discard_red_mismatch=0,call_consumed_mismatch=0,discard_ambiguities=0,red_discard_ambiguities=0,examples=[])
for i in range(16):
 seed=960000+i;e=RiichiEnv(game_mode='4p-red-single',seed=seed);obs=e.reset(seed=seed);teacher.reset()
 while not e.done():
  ts=teacher.actions(e.mjai_log,obs);actions={}
  for p,o in obs.items():
   a,raw=ts[p];selected=json.loads(a.to_mjai());stats['decisions']+=1
   if raw and raw['type']=='dahai':
    candidates=[x for x in o.legal_actions() if x.encode()==a.encode()]
    stats['discard_ambiguities']+=len(candidates)>1
    if len({json.loads(x.to_mjai())['pai'] for x in candidates})>1:stats['red_discard_ambiguities']+=1
    if raw['pai']!=selected.get('pai'):
     stats['discard_red_mismatch']+=1
     if len(stats['examples'])<5:stats['examples'].append(dict(raw=raw,selected=selected))
   if raw and raw.get('consumed') and sorted(raw['consumed'])!=sorted(selected.get('consumed',[])):
    stats['call_consumed_mismatch']+=1
   actions[p]=a
  obs=e.step(actions)
(ROOT/'runs/training-v5-action-mapping-audit.json').write_text(json.dumps(stats,indent=2))
print(json.dumps(stats))
