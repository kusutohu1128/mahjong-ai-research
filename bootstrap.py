"""Generate modest heuristic demonstrations locally. No downloaded human logs."""
import argparse,json
from pathlib import Path
from collections import Counter
from functools import lru_cache
from mahjong.shanten import Shanten
from riichienv import RiichiEnv
from mahjong_ai import features

@lru_cache(maxsize=100000)
def shanten(counts):
    return Shanten().calculate_shanten(list(counts))

def teacher(obs):
    legal=obs.legal_actions()
    for kind in ("RON","TSUMO","RIICHI"):
        for a in legal:
            if str(a.action_type).endswith("."+kind):return a
    discards=[a for a in legal if str(a.action_type).endswith(".DISCARD")]
    if discards:
        counts=Counter(t//4 for t in obs.hand)
        def quality(a):
            c=[counts[i] for i in range(34)];c[a.tile//4]-=1
            s=shanten(tuple(c))
            # Prefer wider acceptance among choices with the same shanten.
            accept=0
            for t in range(34):
                if c[t]>=4:continue
                c[t]+=1
                if shanten(tuple(c))<s:accept+=4-c[t]+1
                c[t]-=1
            return (s,-accept,a.tile)
        return min(discards,key=quality)
    for a in legal:
        if str(a.action_type).endswith(".PASS"):return a
    return legal[0]

def main():
    p=argparse.ArgumentParser();p.add_argument("--games",type=int,default=40)
    p.add_argument("--output",default="data/heuristic.jsonl");p.add_argument("--seed",type=int,default=80000)
    a=p.parse_args();out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w") as f:
        for i in range(a.games):
            e=RiichiEnv(game_mode="4p-red-single",seed=a.seed+i);obs=e.reset(seed=a.seed+i)
            for step in range(20000):
                actions={}
                for pid,o in obs.items():
                    action=teacher(o);actions[pid]=action
                    f.write(json.dumps(dict(game_id=str(a.seed+i),observation=o.serialize_to_base64(),action_id=action.encode()))+"\n")
                obs=e.step(actions)
                if e.done():break
            else:raise RuntimeError("Step bound exceeded")
            print(json.dumps(dict(game=i+1,scores=list(e.scores()))),flush=True)
if __name__=="__main__":main()
