"""Independent held-out metrics and comparison summary. No hidden inputs."""
import argparse,hashlib,json,time
from pathlib import Path
import torch
from core import load_model
from pipeline import train_batches,write_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--size',required=True);p.add_argument('--data',default='data/scaling-v2-test.pt');p.add_argument('--checkpoint');p.add_argument('--report');a=p.parse_args()
    torch.set_num_threads(2)
    path=Path(a.checkpoint or 'checkpoints/scaling-v2-'+a.size+'.pt')
    model,state=load_model(path,'cuda')
    data=torch.load(a.data,weights_only=True)
    seeds={g['seed'] for g in data['games']}
    assert not seeds.intersection(set(state['train_games'])|set(state['validation_games']))
    lanes=[t for g in data['games'] for t in g['trajectories'] if t]
    started=time.perf_counter()
    with torch.no_grad():
        metrics=train_batches(model,lanes,'cuda',8,2,amp=False)
        without=train_batches(model,lanes,'cuda',8,2,amp=False,ablate_memory=True)
    result=dict(size=a.size,parameters=state['parameters'],epochs=state['epoch'],
        independent_test_seeds=sorted(seeds),metrics=metrics,constant_memory=without,
        checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        seconds=time.perf_counter()-started,
        caveat='16 held-out synthetic games from a simple heuristic; not a human strength benchmark.')
    write_json(a.report or 'runs/scaling-v2-test-'+a.size+'.json',result)
    print(json.dumps(result),flush=True)
if __name__=='__main__':main()
