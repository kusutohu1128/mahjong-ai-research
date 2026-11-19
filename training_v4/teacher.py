"""Public-observation Mortal V4 teacher. Weights and runtime identity are pinned."""
import copy,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'vendor/Mortal/mortal'))
from model import Brain,DQN
from engine import MortalEngine
from libriichi.mjai import Bot
KEYS={'type','actor','target','pai','consumed','tsumogiri','bakaze','dora_marker',
      'kyoku','honba','kyotaku','oya','scores','tehais','deltas','ura_markers','names'}
def visible_event(event,seat):
    e={k:copy.deepcopy(v) for k,v in event.items() if k in KEYS}
    if e['type']=='start_kyoku':
        e['tehais']=[hand if p==seat else ['?']*13 for p,hand in enumerate(e['tehais'])]
    if e['type']=='tsumo' and e['actor']!=seat:e['pai']='?'
    # Never copy simulator wall seeds, invisible state, or omniscient metadata.
    return e
class AuditedEngine(MortalEngine):
    def react_batch(self,obs,masks,invisible_obs):
        if invisible_obs is not None:raise ValueError('Oracle input prohibited')
        return super().react_batch(obs,masks,invisible_obs)
class Teacher:
    def __init__(self,device='cuda'):
        p=ROOT/'checkpoints/teacher-mortal-582500/mortal_582500.pth'
        s=torch.load(p,weights_only=True,map_location='cpu');c=s['config']
        if c['control'].get('version')!=4:raise ValueError('Mortal V4 required')
        brain=Brain(version=4,**c['resnet']);dqn=DQN(version=4)
        brain.load_state_dict(s['mortal'],strict=True);dqn.load_state_dict(s['current_dqn'],strict=True)
        self.engine=AuditedEngine(brain,dqn,is_oracle=False,version=4,device=torch.device(device),
            enable_amp=False,enable_quick_eval=True,enable_rule_based_agari_guard=True,
            name='mortal-582500')
        self.forced=0;self.decisions=0;self.reset()
    def reset(self):
        self.bots=[Bot(self.engine,p) for p in range(4)]
        self.cursors=[0]*4
    def actions(self,log,observations):
        result={}
        for seat,bot in enumerate(self.bots):
            pending=log[self.cursors[seat]:];reaction=None
            for j,e in enumerate(pending):
                reaction=bot.react(json.dumps(visible_event(e,seat)),
                    can_act=seat in observations and j==len(pending)-1)
            self.cursors[seat]=len(log)
            if seat not in observations:continue
            obs=observations[seat];legal=obs.legal_actions()
            if any(hand for p,hand in enumerate(obs.hands) if p!=seat):raise ValueError('Hidden student input')
            raw=json.loads(reaction) if reaction else None
            action=obs.select_action_from_mjai(json.dumps(raw)) if raw else None
            if action is None:
                if len(legal)!=1:
                    raise ValueError(f'Unmapped teacher action: {raw}, legal={[json.loads(a.to_mjai()) for a in legal]}')
                action=legal[0];self.forced+=1
            if action.encode() not in {a.encode() for a in legal}:raise ValueError('Illegal teacher target')
            result[seat]=(action,raw);self.decisions+=1
        return result
