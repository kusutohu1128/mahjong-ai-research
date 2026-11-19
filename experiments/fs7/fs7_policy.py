"""Native-policy collection and terminal-rank PPO; actual execution only Colab."""
from pathlib import Path
if not Path.cwd().resolve().is_relative_to('/content'):
    raise PermissionError('policy tensors and games require Colab')
from collections import defaultdict,deque,Counter
import copy
import gzip
import hashlib
import json
import math
import time
import numpy as np
import torch
from engine import MortalEngine
from libriichi.dataset import GameplayLoader
from fs2_protocol import POLICY as S
from fs2_runtime import ENGINE_KW,row_key,equal

def log_policy(q,mask,temperature):
    if not temperature>0 or not bool(mask.any(-1).all()):raise ValueError('positive temperature and legal support required')
    z=(q.double()/temperature).masked_fill(~mask,-torch.inf)
    ordinary=torch.log_softmax(z,dim=-1)
    uniform=math.log(S['uniform_mixture'])-mask.sum(-1,keepdim=True).double().log()
    mixed=torch.logaddexp(ordinary+math.log1p(-S['uniform_mixture']),uniform).masked_fill(~mask,-torch.inf)
    if not bool(torch.isfinite(mixed[mask]).all()):raise ValueError('all legal probabilities must have full finite support')
    return mixed

def calibrate(q,mask):
    selected=mask.sum(-1)>1
    best=q.topk(2,dim=-1).values
    selected &= (best[:,0]-best[:,1])>1e-7
    q=q[selected];mask=mask[selected]
    if len(q)<S['calibration_min_rows']:raise ValueError('insufficient unforced unique-greedy calibration states')
    def mass(t):return float(log_policy(q,mask,t).exp().max(-1).values.mean())
    lo=S['calibration_T_lower'];hi=S['calibration_T_upper'];target=S['calibration_target_greedy_mass']
    if not mass(lo)>=target>=mass(hi):raise ValueError('fixed calibration temperature bracket does not contain target')
    for _ in range(S['calibration_bisections']):
        mid=(lo+hi)/2
        if mass(mid)>target:lo=mid
        else:hi=mid
    temperature=(lo+hi)/2;logs=log_policy(q,mask,temperature)
    if not torch.equal(logs.argmax(-1),q.argmax(-1)):raise ValueError('initial stochastic policy changes native greedy actions')
    return temperature,dict(temperature=temperature,eligible_states=len(q),target_greedy_mass=target,
        measured_greedy_mass=mass(temperature),native_greedy_all_equal=True,teacher_rank_or_action_labels_added=0,
        rule='single deterministic probability calibration on frozen public Q; no rank-based tuning')

class Collection:
    def __init__(self,brain,head,temperature,collector,emit):
        self.brain=brain;self.head=head;self.temperature=temperature;self.collector=collector;self.emit=emit;self.reset()
    def reset(self,cases=None):
        self.rows=[];self.proofs=[];self.groups=[];self.last_progress=0.
        self.cases={} if cases is None else {v['seat']:v for v in cases}
        if cases is not None and (len(cases)!=4 or set(self.cases)!=set(range(4))):raise ValueError('four own case contexts required')
    def engine(self,name):
        owner=self
        # play() renames engine.name. Capture the construction role separately.
        if name not in ('trainee','self-peer'):raise ValueError('fixed all-seat role required')
        role=name
        class PolicyEngine(MortalEngine):
            def __init__(self):super().__init__(owner.brain,owner.head,name=name,**ENGINE_KW)
            def react_batch(self,obs,masks,invisible_obs):
                raise ValueError('training requires explicit native case/player contexts')
            def react_batch_with_context(self,obs,masks,invisible_obs,contexts):
                if invisible_obs is not None:raise ValueError('hidden information forbidden')
                if not len(obs)==len(masks)==len(contexts) or not obs or len(owner.cases)!=4:raise ValueError('native context/observation coverage differs')
                mapped=[];seen=set();peer_seats=(1,2,3,0,2,3,0,1,3,0,1,2)
                for index,actor,kan in contexts:
                    if type(index)is not int or type(actor)is not int or type(kan)is not bool:raise ValueError('native context types differ')
                    split=index if role=='trainee' else index//3
                    if role=='trainee':valid=0<=index<4 and actor==index
                    else:valid=0<=index<12 and actor==peer_seats[index]
                    if not valid or (index,kan) in seen:raise ValueError('native actor/index context differs')
                    seen.add((index,kan));mapped.append((split,actor,kan,index))
                if any((index,False) not in seen for index,kan in seen):raise ValueError('auxiliary selector lacks same native normal proposal')
                order=sorted(range(len(obs)),key=lambda i:(mapped[i][0],mapped[i][1],not mapped[i][2]))
                with torch.inference_mode():
                    x=torch.as_tensor(np.stack([obs[i] for i in order]),device='cuda',dtype=torch.float32)
                    m=torch.as_tensor(np.stack([masks[i] for i in order]),device='cuda',dtype=torch.bool)
                    phi=owner.brain(x);q=owner.head(phi,m);logs=log_policy(q,m,owner.temperature)
                    features=phi.cpu().numpy().copy();values=q.cpu().numpy();log_values=logs.cpu().numpy().copy();prob=logs.exp().cpu().numpy()
                actions=[None]*len(obs);qs=[None]*len(obs);returned=[None]*len(obs);greedy=[None]*len(obs);batch=[]
                group=len(owner.groups);owner.groups.append(len(obs))
                for position,native_row in enumerate(order):
                    ob=obs[native_row];mask=np.asarray(masks[native_row],dtype=np.bool_)
                    weights=prob[position].copy();weights[~mask]=0.;weights/=weights.sum()
                    draw=owner.collector.random();cumulative=0.;a=int(np.flatnonzero(mask)[-1])
                    for candidate,weight in enumerate(weights):
                        cumulative+=float(weight)
                        if draw<cumulative:a=candidate;break
                    if not mask[a] or not math.isfinite(float(values[position,a])):raise ValueError('illegal/nonfinite sampled action')
                    split,actor,kan,index=mapped[native_row];key=row_key(ob,mask,a)
                    proof=dict(key=key,action=a,old_logp=math.log(float(weights[a])),forward_group=group,group_row=position,
                        case_ID=owner.cases[split]['id'],player_id=actor,case_split=split,native_agent_role=role,native_agent_index=index,
                        native_group_row=native_row,at_kan_select=kan,context_not_network_input=True,
                        feature_SHA256=hashlib.sha256(features[position].tobytes()).hexdigest(),mask_bits=np.packbits(mask).tobytes().hex())
                    batch.append((features[position],a,mask.copy(),log_values[position],proof))
                    actions[native_row]=a;qs[native_row]=values[position].tolist();returned[native_row]=mask.tolist();greedy[native_row]=a==int(values[position].argmax())
                main={v[4]['native_agent_index']:v[1] for v in batch if not v[4]['at_kan_select']}
                for row in batch:
                    proof=row[4];proof['normal_proposal_action']=main[proof['native_agent_index']]
                    proof['used_by_native_policy']=not proof['at_kan_select'] or proof['normal_proposal_action']==42
                    owner.rows.append(row);owner.proofs.append(proof)
                if time.monotonic()-owner.last_progress>=10:
                    owner.emit('FS7_native_policy_collection',current_batch_decisions=len(owner.proofs));owner.last_progress=time.monotonic()
                return actions,qs,returned,greedy
        return PolicyEngine()

def native_rows(folder,cases,collection):
    # Native GameplayLoader censors some proposals after call/ron arbitration.
    # Reward ownership therefore comes from native callback context, not row matching.
    files=sorted(folder.glob('*.json.gz'));case_by_seat={v['case']['seat']:v for v in cases}
    if len(files)!=4 or len(cases)!=4 or set(case_by_seat)!=set(range(4)):raise ValueError('four complete context-owned games required')
    loader=GameplayLoader(version=4,oracle=False,player_names=['trainee'],augmented=False)
    reward_by_owner={};trajectories=[];file_proofs=[]
    for file in files:
        with gzip.open(file,'rt') as stream:first=json.loads(next(stream))
        focal=first['names'].index('trainee');case=case_by_seat[focal]
        if case['log_name']!=file.name or case['log_SHA256']!=hashlib.sha256(file.read_bytes()).hexdigest():raise ValueError('terminal native file identity differs')
        games=loader.load_gz_log_files([str(file)])
        if len(games)!=1 or len(games[0])!=1:raise ValueError('one focal actor-free terminal reconstruction required')
        game=games[0][0];seat=int(game.take_player_id());grp=game.take_grp()
        ranks=list(map(int,grp.take_rank_by_player()));scores=list(map(int,grp.take_final_scores()))
        if seat!=focal or sorted(ranks)!=[0,1,2,3] or scores!=case['final_scores'] or ranks[focal]+1!=case['rank']:raise ValueError('own terminal ranks/scores differ')
        for actor in range(4):
            key=(case['case']['id'],actor)
            if key in reward_by_owner:raise ValueError('duplicate case/player terminal reward')
            reward=S['rank_points'][ranks[actor]];reward_by_owner[key]=reward
            trajectories.append(dict(case_ID=key[0],player_id=actor,rank=ranks[actor]+1,reward=reward))
        file_proofs.append(dict(case_ID=case['case']['id'],focal_player=focal,rank_by_player=ranks,final_scores=scores,log_SHA256=case['log_SHA256']))
    rows=[];excluded=[];counts=Counter()
    for phi,a,mask,old_logs,proof in collection.rows:
        owner=(proof['case_ID'],proof['player_id'])
        if owner not in reward_by_owner or proof['case_ID']!=collection.cases[proof['case_split']]['id']:raise ValueError('callback lacks its own terminal context')
        if not mask[a] or proof['feature_SHA256']!=hashlib.sha256(phi.tobytes()).hexdigest() or not math.isfinite(proof['old_logp']):raise ValueError('callback legality/feature/logp differs')
        if not proof['used_by_native_policy']:
            if not proof['at_kan_select'] or proof['normal_proposal_action']==42:raise ValueError('only explicitly unused native auxiliary selector may be omitted')
            excluded.append(dict(key=proof['key'],case_ID=owner[0],player_id=owner[1],forward_group=proof['forward_group'],
                normal_proposal_action=proof['normal_proposal_action'],unused_auxiliary_selector=True))
            continue
        rows.append((phi,a,mask,float(reward_by_owner[owner]),float(proof['old_logp']),old_logs,proof['key']));counts[owner]+=1
    for value in trajectories:value['eligible_rows']=counts[(value['case_ID'],value['player_id'])]
    if len(rows)+len(excluded)!=len(collection.proofs) or not rows or len(trajectories)!=16:raise ValueError('callback ownership coverage differs')
    if any(sum(v['reward'] for v in trajectories if v['case_ID']==case['case']['id'])!=0 for case in cases):raise ValueError('per-table rank reward sum differs')
    return rows,dict(all_actual_actor_rows_matched_once=True,all_original_callback_rows_accounted_for=True,
        original_callback_rows=len(collection.proofs),eligible_rows=len(rows),all_four_own_terminal_rewards=True,
        trajectories=trajectories,terminal_native_files=file_proofs,explicitly_unused_auxiliary_selectors=excluded,
        normal_proposals_retained_even_when_other_players_win_arbitration=True,
        probability_one_normal_proposals_retained=True,canonical_inference_and_sampling_order='case_split,player_id,kan_before_normal',
        provenance='native atomic observation/context pairing; own case/player final rank from actor-free native logs',
        callback_proofs=collection.proofs,forward_group_sizes=collection.groups)

def train(head,initial,optimizer,rows,temperature,emit):
    device='cuda';n=len(rows);records=[];actual_calls=0;stopped=False
    for epoch in range(S['epochs']):
        before=copy.deepcopy(head.state_dict());old_opt=copy.deepcopy(optimizer.state_dict())
        optimizer.zero_grad(set_to_none=True);head.requires_grad_(True);loss_value=0.;largest_error=0.
        for lo in range(0,n,S['microbatch']):
            chunk=rows[lo:lo+S['microbatch']];x=torch.as_tensor(np.stack([v[0] for v in chunk]),device=device,dtype=torch.float32)
            masks=torch.as_tensor(np.stack([v[2] for v in chunk]),device=device,dtype=torch.bool)
            actions=torch.tensor([v[1] for v in chunk],device=device);adv=torch.tensor([v[3] for v in chunk],device=device,dtype=torch.float64)
            old=torch.tensor([v[4] for v in chunk],device=device,dtype=torch.float64)
            logs=log_policy(head(x,masks),masks,temperature);chosen=logs.gather(1,actions[:,None]).squeeze(1)
            if epoch==0:largest_error=max(largest_error,float((chosen.detach()-old).abs().max()))
            with torch.no_grad():base=log_policy(initial(x,masks),masks,temperature)
            difference=(logs-base).masked_fill(~masks,0.);kl=(logs.exp()*difference).sum(-1)
            ratio=(chosen-old).exp();surrogate=torch.minimum(ratio*adv,ratio.clamp(1-S['clip_ratio'],1+S['clip_ratio'])*adv)
            loss=-surrogate.sum()/S['loss_denominator']+S['initial_KL_coefficient']*kl.sum()/n
            if not bool(torch.isfinite(loss)):raise ValueError('nonfinite policy objective')
            loss.backward();loss_value+=float(loss.detach())
        if epoch==0 and largest_error>S['sampling_logp_tolerance']:raise ValueError('recorded sampling logp differs from actual policy recomputation')
        gradient=torch.nn.utils.clip_grad_norm_(head.parameters(),S['clip_grad_norm'],error_if_nonfinite=True)
        if not math.isfinite(float(gradient)) or float(gradient)<=0:raise ValueError('finite nonzero policy gradient required')
        saved_grads=[p.grad.detach().clone() for p in head.parameters()];trials=[];accepted=False
        for scale in S['backtracking_scales']:
            head.load_state_dict(before);optimizer.load_state_dict(copy.deepcopy(old_opt))
            for p,g in zip(head.parameters(),saved_grads):p.grad=g.clone()
            for group in optimizer.param_groups:group['lr']=S['lr']*scale
            optimizer.step();actual_calls+=1;optimizer.zero_grad(set_to_none=True)
            kl_old=0.;kl_initial=0.
            with torch.no_grad():
                for lo in range(0,n,S['microbatch']):
                    chunk=rows[lo:lo+S['microbatch']];x=torch.as_tensor(np.stack([v[0] for v in chunk]),device=device,dtype=torch.float32)
                    masks=torch.as_tensor(np.stack([v[2] for v in chunk]),device=device,dtype=torch.bool)
                    logs=log_policy(head(x,masks),masks,temperature);base=log_policy(initial(x,masks),masks,temperature)
                    old_logs=torch.as_tensor(np.stack([v[5] for v in chunk]),device=device,dtype=torch.float64)
                    kl_old+=float((logs.exp()*(logs-old_logs).masked_fill(~masks,0.)).sum())/n
                    kl_initial+=float((logs.exp()*(logs-base).masked_fill(~masks,0.)).sum())/n
            accepted=math.isfinite(kl_old) and math.isfinite(kl_initial) and kl_old<=S['maximum_old_KL'] and kl_initial<=S['maximum_initial_KL']
            trials.append(dict(scale=scale,candidate_to_behavior_KL=kl_old,candidate_to_initial_KL=kl_initial,accepted=accepted))
            if accepted:break
        for group in optimizer.param_groups:group['lr']=S['lr']
        if not accepted:
            head.load_state_dict(before);optimizer.load_state_dict(old_opt);optimizer.zero_grad(set_to_none=True);stopped=True
        if any(p.grad is not None for p in head.parameters()):raise ValueError('clean gradient boundary required')
        records.append(dict(epoch=epoch,rows=n,objective=loss_value,gradient_norm_before_clip=float(gradient),
            maximum_recorded_logp_error=largest_error if epoch==0 else None,backtracking=trials,
            accepted=accepted,clean_gradient_boundary=True,head_changed=not equal(before,head.state_dict()) if accepted else False))
        emit('FS7_policy_epoch_returned',epoch=epoch,accepted=accepted,actual_optimizer_calls=actual_calls)
        if stopped:break
    head.requires_grad_(False);head.eval()
    return records,actual_calls,stopped
