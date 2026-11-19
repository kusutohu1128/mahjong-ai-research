"""On-policy teacher self-play, split by round seed; hidden hands are targets only."""
import argparse,hashlib,json,random,sys,time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'scaling_v2'))
from core import SCHEMA,event_token,observation_arrays
from pipeline import hidden_labels,atomic_save
from teacher import Teacher
from riichienv import RiichiEnv
def collect(games,seed,output,device='cuda'):
    if Path(output).exists():raise FileExistsError(output)
    teacher=Teacher(device);result=[];started=time.perf_counter();n=0
    kinds={}
    for i in range(games):
        s=seed+i;env=RiichiEnv(game_mode='4p-red-single',seed=s);obs=env.reset(seed=s)
        teacher.reset();trajectories=[[] for _ in range(4)];cursors=[0]*4
        for step in range(20000):
            log=env.mjai_log;targets=teacher.actions(log,obs);actions={}
            for seat,o in obs.items():
                action,raw=targets[seat]
                x,mask,unseen=observation_arrays(o)
                tokens=[event_token(e,seat) for e in log[cursors[seat]:]]
                if not tokens:raise ValueError('Empty event group')
                cursors[seat]=len(log)
                key=str(action.action_type);kinds[key]=kinds.get(key,0)+1
                row=dict(events=torch.tensor(tokens,dtype=torch.long),
                    x=torch.tensor(x,dtype=torch.float16),mask=torch.tensor(mask),
                    unseen=torch.tensor(unseen),action=action.encode(),behavior_action=action.encode(),
                    discard=key.endswith('.DISCARD'),labels=hidden_labels(env,seat))
                trajectories[seat].append(row);actions[seat]=action;n+=1
            obs=env.step(actions)
            if env.done():break
        else:raise RuntimeError('Game exceeded step limit')
        result.append(dict(seed=s,trajectories=trajectories,scores=list(env.scores())))
        print(json.dumps(dict(game=i+1,games=games,decisions=n,seconds=time.perf_counter()-started)),flush=True)
    assets=json.loads((ROOT/'training_v4/teacher-assets.json').read_text())
    atomic_save(output,dict(schema=SCHEMA,games=result,teacher='mortal-582500 hard-action distillation',
        teacher_identity=assets,random_mix=0.,mode='4p-red-single',
        teacher_private_input=False,note='On-policy teacher self-play. Hidden labels are supervised targets only.'))
    report=dict(games=games,decisions=n,forced_action_fallbacks=teacher.forced,action_types=kinds,
        seconds=time.perf_counter()-started,output=str(output),
        sha256=hashlib.file_digest(Path(output).open('rb'),'sha256').hexdigest())
    Path(str(output)+'.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    p=argparse.ArgumentParser();p.add_argument('--games',type=int,required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--output',required=True);p.add_argument('--device',default='cuda');a=p.parse_args()
    collect(a.games,a.seed,a.output,a.device)
