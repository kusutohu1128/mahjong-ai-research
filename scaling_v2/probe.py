"""One process per size: measure training memory and event/decision latency."""
import argparse,gc,json,time
from pathlib import Path
import random
import torch
import numpy as np
from riichienv import RiichiEnv
from core import PRESETS,MemoryTransformer,EventAgent
from pipeline import train_batches,write_json

def stats(xs):
    return dict(n=len(xs),p50_ms=float(np.percentile(xs,50)),p95_ms=float(np.percentile(xs,95)),
        p99_ms=float(np.percentile(xs,99)),max_ms=max(xs),over_1500=sum(x>1500 for x in xs))

def main():
    torch.set_num_threads(2)
    p=argparse.ArgumentParser();p.add_argument('--size',choices=list(PRESETS),required=True)
    a=p.parse_args()
    torch.manual_seed(42)
    corpus=torch.load('data/scaling-v2.pt',weights_only=True)
    lanes=[t[:2] for g in corpus['games'][:2] for t in g['trajectories'] if t]
    torch.cuda.reset_peak_memory_stats()
    model=MemoryTransformer(PRESETS[a.size]).cuda()
    model.gradient_checkpointing=True
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,foreach=False)
    start=time.perf_counter()
    train_metrics=train_batches(model,lanes,'cuda',8,2,opt,amp=True)
    torch.cuda.synchronize()
    train_seconds=time.perf_counter()-start
    peak=torch.cuda.max_memory_allocated()
    model.zero_grad(set_to_none=True);del opt;gc.collect();torch.cuda.empty_cache()
    lat=[];updates=[];responses=[]
    model.eval()
    for game in range(4):
        env=RiichiEnv(game_mode='4p-red-single',seed=530000+game)
        obs=env.reset(seed=530000+game);agent=EventAgent(model,0,'cuda');cursor=0
        rng=random.Random(530000+game)
        for step in range(2000):
            start=time.perf_counter()
            for eid in range(cursor,len(env.mjai_log)):
                begin=time.perf_counter();agent.on_event(env.mjai_log[eid],eid)
                torch.cuda.synchronize();updates.append((time.perf_counter()-begin)*1000)
            cursor=len(env.mjai_log);actions={}
            for pid,o in obs.items():
                if pid==0:
                    act,trace=agent.act(o,cursor-1)
                    lat.append(trace['decision_ms']);responses.append((time.perf_counter()-start)*1000)
                    actions[pid]=act
                else:actions[pid]=rng.choice(o.legal_actions())
            obs=env.step(actions)
            if env.done():break
        else:raise RuntimeError('Probe step bound')
    result=dict(size=a.size,parameters=sum(p.numel() for p in model.parameters()),
        training_probe=dict(seconds=train_seconds,peak_cuda_allocated_bytes=peak,
            decisions=sum(map(len,lanes)),batch=8,unroll=2,bf16=True,activation_checkpointing=True,
            metrics=train_metrics),
        inference_fp32=dict(decision=stats(lat),event=stats(updates),response=stats(responses)),
        note='Probe weights only; not a trained strength comparison. Model initialization/loading excluded. First-use kernel costs can be included.')
    write_json('runs/scaling-v2-probe-'+a.size+'.json',result)
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
