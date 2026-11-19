"""Seat-balanced local matches against three fixed Mortal opponents. No test-based model selection."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'scaling_v2'))
from core import EventAgent,load_model
sys.path.insert(0,str(ROOT/'training_v4'))
from teacher import Teacher
from policy import CanonicalAgent
from riichienv import RiichiEnv
def evaluate(checkpoint,report,blocks=8,seed_base=1020000,decoder="canonical"):
    if Path(report).exists():raise FileExistsError(report)
    torch.set_num_threads(2)
    model,state=load_model(checkpoint,'cuda');opponents=Teacher('cuda')
    result=dict(checkpoint=str(checkpoint),parameters=sum(p.numel() for p in model.parameters()),
        opponent='three mortal-582500 public-observation bots',mode='4p-red-half',
        templates='Both compared models take legal RON/TSUMO and sole legal action immediately',
        independent_wall_seed_blocks=blocks,seed_base=seed_base,decoder=decoder,games=[],phase='running',
        caveat='Small paired game test. Four seats of one seed are a correlated block; not four independent samples. No established strength claim.')
    def save():Path(report).write_text(json.dumps(result,indent=2))
    save()
    for block in range(blocks):
        seed=seed_base+block
        for seat in range(4):
            env=RiichiEnv(game_mode='4p-red-half',seed=seed);obs=env.reset(seed=seed)
            opponents.reset();agent=(CanonicalAgent if decoder=='canonical' else EventAgent)(model,seat,'cuda')
            cursor=0;started=time.perf_counter();n=0;templates=0;max_ms=0.;canonical_changes=0;red_preserved=0
            for step in range(20000):
                log=env.mjai_log
                for eid in range(cursor,len(log)):agent.on_event(log[eid],eid)
                cursor=len(log)
                teacher_actions=opponents.actions(log,{p:o for p,o in obs.items() if p!=seat})
                actions={p:a for p,(a,_) in teacher_actions.items()}
                if seat in obs:
                    legal=obs[seat].legal_actions()
                    win=next((a for a in legal if str(a.action_type).endswith(('.RON','.TSUMO'))),None)
                    if win is not None:actions[seat]=win;templates+=1
                    elif len(legal)==1:actions[seat]=legal[0];templates+=1
                    else:
                        tick=time.perf_counter();action,trace=agent.act(obs[seat],cursor-1)
                        torch.cuda.synchronize();max_ms=max(max_ms,(time.perf_counter()-tick)*1000)
                        actions[seat]=action
                        canonical_changes+=int(trace.get('canonical_changed',False));red_preserved+=int(trace.get('red_preserved',False))
                    n+=1
                obs=env.step(actions)
                if env.done():break
            else:raise RuntimeError('Game exceeded step limit')
            scores=list(env.scores());score=scores[seat]
            rank=1+sum(s>score for s in scores)+(sum(s==score for s in scores)-1)/2
            row=dict(seed=seed,seat=seat,scores=scores,rank=rank,
                score_delta=score-25000,decisions=n,templates=templates,canonical_changes=canonical_changes,red_preserved=red_preserved,max_decision_ms=max_ms,
                seconds=time.perf_counter()-started)
            result['games'].append(row);save();print(json.dumps(row),flush=True)
    result.update(phase='complete',mean_rank=float(np.mean([g['rank'] for g in result['games']])),
        mean_score_delta=float(np.mean([g['score_delta'] for g in result['games']])),
        blocks=[dict(seed=seed_base+b,mean_rank=float(np.mean([g['rank'] for g in result['games'] if g['seed']==seed_base+b]))) for b in range(blocks)])
    save()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--report',required=True)
    p.add_argument('--blocks',type=int,default=8);p.add_argument('--seed-base',type=int,default=1020000);p.add_argument('--decoder',choices=['canonical','legacy'],default='canonical');a=p.parse_args();evaluate(a.checkpoint,a.report,a.blocks,a.seed_base,a.decoder)
