"""Read-only held-out ablation; memory benefit is measured, not assumed."""
import json
from pathlib import Path
import torch
from core import load_model
from pipeline import train_batches, write_json


def main():
    torch.set_num_threads(2)
    model,state=load_model('checkpoints/transformer-v1.pt')
    dataset=torch.load('data/transformer-v1.pt',weights_only=True)
    validation=set(state['validation_games'])
    lanes=[lane for g in dataset['games'] if g['seed'] in validation
           for lane in g['trajectories'] if lane]
    with torch.no_grad():
        full=train_batches(model,lanes,'cpu',8,4)
        ablated=train_batches(model,lanes,'cpu',8,4,ablate_memory=True)
    result=dict(validation_games=sorted(validation),full=full,
        constant_memory=ablated,
        caveat='Same validation sample; not an independent test. One small initial training run does not establish memory benefit.')
    write_json('runs/transformer-memory-ablation.json',result)
    print(json.dumps(result))

if __name__=='__main__':main()
