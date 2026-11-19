"""Full half-game expert and learner-visited data, preserving chronological per-hand sequences."""
import argparse,hashlib,json,random,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'scaling_v2'));sys.path.insert(0,str(ROOT/'training_v4'))
from core import SCHEMA,event_token,observation_arrays,load_model
from pipeline import hidden_labels,atomic_save
from teacher import Teacher
from riichienv import RiichiEnv
from policy import CanonicalAgent,resolve
def digest(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def collect(a):
 if Path(a.output).exists():raise FileExistsError(a.output)
 torch.set_num_threads(2);teacher=Teacher('cuda')
 checkpoint=ROOT/'checkpoints/mortal-v4-student-202m-01/best.pt'
 model,state=load_model(checkpoint,'cuda');del state
 games=[];started=time.perf_counter()
 stats=dict(games=0,rounds=0,decisions=0,student_seat_decisions=0,student_executed=0,
  student_teacher_disagreements=0,south_decisions=0,unequal_score_decisions=0,canonical_changes=0,
  teacher_actions={},behavior_actions={},parity=None)
 for i in range(a.games):
  seed=a.seed+i;rng=random.Random(seed);student_seat=seed%4 if a.source=='student' else None
  env=RiichiEnv(game_mode='4p-red-half',seed=seed);obs=env.reset(seed=seed)
  teacher.reset();agent=CanonicalAgent(model,student_seat,'cuda') if student_seat is not None else None
  agent_cursor=0;cursors=[0]*4;current=[[] for _ in range(4)];lanes=[];lane_meta=[]
  round_serial=-1;context={};parity=[];parity_closed=False
  for step in range(20000):
   log=env.mjai_log
   for ev in log[agent_cursor:]:
    if ev['type']=='start_kyoku':
     round_serial+=1
     context={k:ev[k] for k in ('bakaze','kyoku','honba','scores')}
   if agent is not None:
    for eid in range(agent_cursor,len(log)):agent.on_event(log[eid],eid)
   agent_cursor=len(log)
   targets=teacher.actions(log,obs);actions={p:t[0] for p,t in targets.items()}
   learner_choice=None;neural=False;executed_by_student=False
   if student_seat in obs:
    o=obs[student_seat];legal=o.legal_actions()
    win=next((x for x in legal if str(x.action_type).endswith(('.RON','.TSUMO'))),None)
    if win is not None:learner_choice=win
    elif len(legal)==1:learner_choice=legal[0]
    else:
     learner_choice,tr=agent.act(o,len(log)-1);neural=True
     stats['canonical_changes']+=int(tr.get('canonical_changed',False))
    stats['student_seat_decisions']+=1
    stats['student_teacher_disagreements']+=learner_choice.encode()!=targets[student_seat][0].encode()
    if rng.random()>=a.beta:
     actions[student_seat]=learner_choice;executed_by_student=True;stats['student_executed']+=1
   for seat,o in obs.items():
    target,raw=targets[seat];behavior=actions[seat]
    x,mask,unseen=observation_arrays(o)
    tokens=torch.tensor([event_token(e,seat) for e in log[cursors[seat]:]],dtype=torch.long)
    if not len(tokens):raise ValueError('Empty event history')
    if (tokens[:,0]==2).any() and current[seat]:
     lanes.append(current[seat]);lane_meta.append(dict(seat=seat));current[seat]=[]
    cursors[seat]=len(log)
    key=str(target.action_type);bkey=str(behavior.action_type)
    stats['teacher_actions'][key]=stats['teacher_actions'].get(key,0)+1
    stats['behavior_actions'][bkey]=stats['behavior_actions'].get(bkey,0)+1
    row=dict(events=tokens,x=torch.tensor(x,dtype=torch.float32),mask=torch.tensor(mask),
      unseen=torch.tensor(unseen),action=target.encode(),behavior_action=behavior.encode(),
      discard=key.endswith('.DISCARD'),labels=hidden_labels(env,seat),action_kind=key,
      behavior_kind=bkey,is_student_seat=seat==student_seat,
      teacher_mjai=json.loads(target.to_mjai()),behavior_mjai=json.loads(behavior.to_mjai()),
      context=dict(**context,current_scores=list(o.scores),round_serial=round_serial))
    current[seat].append(row);stats['decisions']+=1
    stats['south_decisions']+=context.get('bakaze')=='S'
    stats['unequal_score_decisions']+=len(set(o.scores))>1
    if a.parity and i==0 and seat==student_seat and len(parity)<64:
     parity.append(dict(row=row,expected_memory=agent.memory.detach().clone(),
       expected_id=learner_choice.encode(),neural=neural))
   obs=env.step(actions)
   if env.done():break
  else:raise RuntimeError('Half-game exceeded step limit')
  for seat in range(4):
   if current[seat]:lanes.append(current[seat]);lane_meta.append(dict(seat=seat))
  if parity:
   memory=model.empty_memory();max_error=0.;decision_mismatches=0;half_mismatches=0;choices=0
   with torch.inference_mode():
    for p in parity:
     r=p['row']
     for tok in r['events']:memory=model.update(memory,tok[None].cuda())
     max_error=max(max_error,float((memory-p['expected_memory']).abs().max()))
     if not p['neural']:continue
     choices+=1
     def choose(x):
      z=model.decide(memory,x[None].cuda().float(),r['mask'][None].cuda(),r['unseen'][None].cuda())
      return int(z['logits'].argmax())
     decision_mismatches+=choose(r['x'])!=p['expected_id']
     half_mismatches+=choose(r['x'].half())!=p['expected_id']
   if max_error>1e-5 or decision_mismatches:raise ValueError('Offline/live parity mismatch')
   stats['parity']=dict(cases=len(parity),neural_choices=choices,memory_max_error=max_error,
      fp32_decision_mismatches=decision_mismatches,float16_roundtrip_mismatches=half_mismatches)
  games.append(dict(seed=seed,trajectories=lanes,lane_meta=lane_meta,scores=list(env.scores()),
    mode='4p-red-half',source=a.source,student_seat=student_seat,beta=a.beta if student_seat is not None else None,
    rounds=round_serial+1))
  stats['games']+=1;stats['rounds']+=round_serial+1
  print(json.dumps(dict(seed=seed,source=a.source,**stats)),flush=True)
 assets=json.loads((ROOT/'training_v4/teacher-assets.json').read_text())
 atomic_save(a.output,dict(schema=SCHEMA,games=games,teacher='mortal-582500 hard-action distillation',
  teacher_identity=assets,teacher_private_input=False,mode='4p-red-half',
  rollout_student_checkpoint_sha256=digest(checkpoint),beta=a.beta,decoder='canonical-v5',
  note='One DAgger-style aggregation round. Every input is public/own-hand only; hidden labels are targets.'))
 stats.update(output=a.output,sha256=digest(a.output),forced_action_fallbacks=teacher.forced,
  seconds=time.perf_counter()-started)
 Path(str(a.output)+'.json').write_text(json.dumps(stats,indent=2));print(json.dumps(stats),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--games',type=int,required=True);p.add_argument('--seed',type=int,required=True)
 p.add_argument('--source',choices=['expert','student'],required=True);p.add_argument('--beta',type=float,default=.25)
 p.add_argument('--parity',action='store_true');p.add_argument('--output',required=True);a=p.parse_args()
 if not 0<=a.beta<=1:p.error('beta must lie in [0,1]')
 collect(a)
