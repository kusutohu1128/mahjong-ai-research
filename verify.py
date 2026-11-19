"""Integration checks for legality, observation privacy and checkpoint continuation."""
import subprocess,sys,tempfile
from pathlib import Path
import numpy as np,torch
from riichienv import RiichiEnv
from mahjong_ai import Policy,features,choose,load
torch.set_num_threads(2)
e=RiichiEnv(seed=11);obs=e.reset(seed=11);model=Policy()
for _ in range(150):
    if e.done():break
    actions={}
    for pid,o in obs.items():
        assert all(not hand for q,hand in enumerate(o.hands) if q!=pid),"Private hand exposed"
        x,m=features(o)
        assert x.shape==(74,34) and m.shape==(82,)
        a,_=choose(model,o,"cpu")
        assert a.encode() in {a.encode() for a in o.legal_actions()}
        actions[pid]=a
    obs=e.step(actions)
with tempfile.TemporaryDirectory() as d:
    a=Path(d)/"continuous.pt";b=Path(d)/"resumed.pt"
    def run(path,n,resume=False):
        cmd=[sys.executable,"mahjong_ai.py","train","--checkpoint",str(path),
            "--episodes",str(n),"--save-every","1","--mode","4p-red-single","--device","cpu"]
        if resume:cmd+=["--resume"]
        subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL)
    run(a,2);run(b,1);run(b,2,True)
    sa=torch.load(a,weights_only=False);sb=torch.load(b,weights_only=False)
    assert all(torch.equal(v,sb["model"][k]) for k,v in sa["model"].items()),"Resume differs"
print("PASS: observation privacy, legal actions, checkpoint resume equals uninterrupted training")
