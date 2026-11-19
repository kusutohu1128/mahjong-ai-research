"""Small, independently trained riichi policy; not a Suphx reproduction."""
import argparse, json, os, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from riichienv import RiichiEnv, Observation

SCHEMA = "riichienv-0.4.10-74x34-82-v1"

class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Conv1d(74,64,3,padding=1),nn.ReLU(),
            nn.Conv1d(64,64,3,padding=1),nn.ReLU(),nn.Flatten(),
            nn.Linear(64*34,128),nn.ReLU())
        self.actor = nn.Linear(128,82)
        self.critic = nn.Linear(128,1)
    def forward(self,x,mask):
        z=self.body(x)
        return self.actor(z).masked_fill(~mask,-1e9),self.critic(z).squeeze(-1)

def features(obs):
    x=np.frombuffer(obs.encode(),dtype=np.float32).reshape(74,34).copy()
    mask=np.zeros(82,dtype=np.bool_)
    for a in obs.legal_actions():
        mask[a.encode()]=True
    assert mask.any() and np.isfinite(x).all()
    return x,mask

def choose(model,obs,device,sample=False):
    x,m=features(obs)
    with torch.no_grad():
        logits,_=model(torch.tensor(x,device=device)[None],torch.tensor(m,device=device)[None])
        idx=int(Categorical(logits=logits).sample().item()) if sample else int(logits.argmax().item())
    action=next(a for a in obs.legal_actions() if a.encode()==idx)
    return action,(x,m,idx)

def save(path,model,opt,episode,mode):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    state=dict(schema=SCHEMA,model=model.state_dict(),optimizer=opt.state_dict(),
        episode=episode,mode=mode,torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        python_rng=random.getstate())
    tmp=path.with_suffix(".tmp")
    torch.save(state,tmp);os.replace(tmp,path)

def load(path,model,opt=None,restore_rng=False):
    # Only load our own trusted checkpoints: optimizer/RNG metadata uses pickle.
    s=torch.load(path,map_location="cpu",weights_only=False)
    if s["schema"]!=SCHEMA: raise ValueError("Checkpoint feature schema mismatch")
    model.load_state_dict(s["model"])
    if opt is not None: opt.load_state_dict(s["optimizer"])
    if restore_rng:
        torch.set_rng_state(s["torch_rng"]);random.setstate(s["python_rng"])
        if torch.cuda.is_available() and s.get("cuda_rng"):torch.cuda.set_rng_state_all(s["cuda_rng"])
    return s

def train(args):
    random.seed(args.seed);torch.manual_seed(args.seed)
    device=torch.device(args.device)
    model=Policy().to(device);opt=torch.optim.Adam(model.parameters(),lr=3e-4)
    start=0
    if args.resume:
        s=load(args.checkpoint,model,opt,True);start=s["episode"]
        if s["mode"]!=args.mode:raise ValueError("Resume mode mismatch")
    # Episodes is the TOTAL target, including resumed episodes.
    for episode in range(start,args.episodes):
        env=RiichiEnv(game_mode=args.mode,seed=args.seed+episode)
        obs=env.reset(seed=args.seed+episode)
        initial=np.asarray(env.scores(),dtype=np.float32)
        rows=[]
        for step in range(20000):
            actions={}
            for pid,o in obs.items():
                action,row=choose(model,o,device,sample=True)
                actions[pid]=action;rows.append((pid,*row))
            obs=env.step(actions)
            if env.done():break
        else:raise RuntimeError("Episode exceeded safety bound")
        final=np.asarray(env.scores(),dtype=np.float32)
        # Single-round mode trains score change; match modes train final rank.
        if args.mode.endswith("single"): reward=(final-initial)/10000.
        else:
            ranks=np.asarray(env.ranks(),dtype=np.float32)
            reward=-(ranks-ranks.mean()) # same reward under 0- or 1-based ranks
        x=torch.tensor(np.stack([r[1] for r in rows]),device=device)
        masks=torch.tensor(np.stack([r[2] for r in rows]),device=device)
        actions=torch.tensor([r[3] for r in rows],device=device)
        targets=torch.tensor([reward[r[0]] for r in rows],dtype=torch.float32,device=device)
        logits,values=model(x,masks);dist=Categorical(logits=logits)
        advantage=targets-values.detach()
        loss=-(dist.log_prob(actions)*advantage).mean()+0.5*(values-targets).square().mean()-0.01*dist.entropy().mean()
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        if (episode+1)%args.save_every==0 or episode+1==args.episodes:
            save(args.checkpoint,model,opt,episode+1,args.mode)
            print(json.dumps(dict(episode=episode+1,decisions=len(rows),loss=round(loss.item(),5),
                scores=final.tolist(),device=str(device))),flush=True)

def evaluate(args):
    model=Policy();s=load(args.checkpoint,model);model.eval()
    records=[]
    for i in range(args.games):
        seat=i%4;env=RiichiEnv(game_mode=args.mode,seed=args.seed+i)
        obs=env.reset(seed=args.seed+i);rng=random.Random(args.seed+i)
        for step in range(20000):
            actions={}
            for pid,o in obs.items():
                actions[pid]=choose(model,o,"cpu")[0] if pid==seat else rng.choice(o.legal_actions())
            obs=env.step(actions)
            if env.done():break
        else:raise RuntimeError("Evaluation exceeded bound")
        scores=list(env.scores())
        # Average rank for ties avoids bias from seat order.
        rank=1+sum(v>scores[seat] for v in scores)+(sum(v==scores[seat] for v in scores)-1)/2
        records.append(dict(seed=args.seed+i,seat=seat,score=scores[seat],rank=rank))
    result=dict(checkpoint_episode=s["episode"],opponent="uniform-random",
        mode=args.mode,games=args.games,mean_rank=float(np.mean([r["rank"] for r in records])),
        note="Small samples and random opponents do not establish playing strength.",records=records)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if args.output:Path(args.output).write_text(json.dumps(result,indent=2))

def supervised(args):
    # JSONL: game_id, observation (RiichiEnv base64), action_id. Split BY GAME.
    rows=[json.loads(line) for line in Path(args.data).read_text().splitlines() if line.strip()]
    ids=sorted(set(r["game_id"] for r in rows))
    if len(ids)<2:raise ValueError("At least two distinct games required")
    random.Random(args.seed).shuffle(ids);validation=set(ids[:max(1,len(ids)//5)])
    data=[[],[]]
    for r in rows:
        o=Observation.deserialize_from_base64(r["observation"]);x,m=features(o);a=int(r["action_id"])
        if a<0 or a>=82 or not m[a]:raise ValueError("Illegal demonstration action")
        data[int(r["game_id"] in validation)].append((x,m,a))
    model=Policy().to(args.device);opt=torch.optim.Adam(model.parameters(),lr=3e-4)
    for epoch in range(args.epochs):
        random.Random(args.seed+epoch).shuffle(data[0]);model.train()
        for k in range(0,len(data[0]),256):
            b=data[0][k:k+256]
            x=torch.tensor(np.stack([r[0] for r in b]),device=args.device)
            m=torch.tensor(np.stack([r[1] for r in b]),device=args.device)
            a=torch.tensor([r[2] for r in b],device=args.device)
            logits,_=model(x,m);loss=nn.functional.cross_entropy(logits,a)
            opt.zero_grad();loss.backward();opt.step()
        model.eval();correct=total=0
        with torch.no_grad():
            for k in range(0,len(data[1]),256):
                b=data[1][k:k+256]
                logits,_=model(torch.tensor(np.stack([r[0] for r in b]),device=args.device),
                    torch.tensor(np.stack([r[1] for r in b]),device=args.device))
                correct+=int((logits.argmax(-1).cpu()==torch.tensor([r[2] for r in b])).sum());total+=len(b)
        save(args.checkpoint,model,opt,0,args.mode)
        print(json.dumps(dict(epoch=epoch+1,validation_accuracy=correct/total,
            train_games=len(ids)-len(validation),validation_games=len(validation))),flush=True)

def play(args):
    model=Policy();load(args.checkpoint,model);model.eval()
    env=RiichiEnv(game_mode="4p-red-single",seed=args.seed);obs=env.reset(seed=args.seed)
    while not env.done():
        actions={}
        for pid,o in obs.items():
            if pid==0:
                print("Your hand (136 tile IDs):",o.hand,"Scores:",o.scores)
                legal=o.legal_actions()
                if len(legal)==1:actions[pid]=legal[0];continue
                for i,a in enumerate(legal):print(i,a.to_mjai())
                while True:
                    try:
                        j=int(input("Action index> "))
                        if 0<=j<len(legal):actions[pid]=legal[j];break
                    except ValueError:pass
            else:actions[pid]=choose(model,o,"cpu")[0]
        obs=env.step(actions)
    print("Final scores:",env.scores())

def main():
    torch.set_num_threads(2)
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="command",required=True)
    for name in ["train","eval","supervised","play"]:
        q=sub.add_parser(name);q.add_argument("--checkpoint",default="checkpoints/latest.pt")
        q.add_argument("--seed",type=int,default=314159 if name=="eval" else 42)
        q.add_argument("--mode",default="4p-red-east")
        if name in ("train","supervised"):q.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
        if name=="train":
            q.add_argument("--episodes",type=int,default=1000);q.add_argument("--save-every",type=int,default=10)
            q.add_argument("--resume",action="store_true")
        if name=="eval":q.add_argument("--games",type=int,default=40);q.add_argument("--output")
        if name=="supervised":q.add_argument("--data",required=True);q.add_argument("--epochs",type=int,default=10)
    a=p.parse_args()
    if a.command=="train" and (a.save_every<1 or a.episodes<1):p.error("episodes/save-every must be positive")
    if a.command=="eval" and a.games<1:p.error("games must be positive")
    {"train":train,"eval":evaluate,"supervised":supervised,"play":play}[a.command](a)
if __name__=="__main__":main()
