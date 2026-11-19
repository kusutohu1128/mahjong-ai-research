"""Audit full-game coverage, split integrity and public event encoding."""
import hashlib,json
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent.parent
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
out={};seen=set();torch.set_num_threads(2)
for split in ('train','validation','test'):
 p=ROOT/'data'/f'mortal-v5-{split}.pt';d=torch.load(p,weights_only=True)
 seeds=[g['seed'] for g in d['games']]
 assert len(seeds)==len(set(seeds)) and not seen&set(seeds);seen.update(seeds)
 n=0;student=0;disagree=0;south=0;unequal=0;forced=0;choice_discards=0;tokens=[]
 for g in d['games']:
  assert g['mode']=='4p-red-half' and len(g['lane_meta'])==len(g['trajectories'])
  for lane in g['trajectories']:
   for r in lane:
    assert r['mask'].shape==(82,) and r['mask'][r['action']]
    assert r['mask'][r['behavior_action']]
    assert r['x'].shape==(74,34) and r['x'].dtype==torch.float32 and torch.isfinite(r['x']).all()
    assert ((r['unseen']>=0)&(r['unseen']<=1)).all()
    n+=1;student+=r['is_student_seat'];disagree+=r['is_student_seat'] and r['action']!=r['behavior_action']
    south+=r['context']['bakaze']=='S';unequal+=len(set(r['context']['current_scores']))>1
    single=int(r['mask'].sum())==1;forced+=single
    choice_discards+=r['discard'] and not single
    tokens.append(r['events'])
 t=torch.cat(tokens);hidden=(t[:,0]==3)&(t[:,1]!=1)
 assert not (t[hidden,2]!=0).any()
 assert south>0 and unequal>0 and student>0 and disagree>0
 out[split]=dict(half_games=len(seeds),rounds=sum(g['rounds'] for g in d['games']),
   decisions=n,student_decisions=student,student_teacher_disagreements=disagree,
   south_decisions=south,unequal_score_decisions=unequal,forced=forced,choice_discards=choice_discards,
   expert_half_games=sum(g['source']=='expert' for g in d['games']),
   student_half_games=sum(g['source']=='student' for g in d['games']),
   masked_opponent_draws=int(hidden.sum()),sha256=sha(p))
replay=torch.load(ROOT/'data/mortal-v4-train.pt',weights_only=True)
assert not seen&{g['seed'] for g in replay['games']}
plan=json.loads((ROOT/'training_v5/plan.json').read_text())
eval_seeds=set(range(plan['final_gameplay']['seed_base'],plan['final_gameplay']['seed_base']+plan['final_gameplay']['blocks']))
assert not seen&eval_seeds
out['split_integrity']='All game seeds disjoint, replay training only, final gameplay seeds unused'
out['scope']='One DAgger-style aggregation using frozen v4 student; no claim of exact DAgger guarantees'
(ROOT/'runs/training-v5-data-audit.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out))
