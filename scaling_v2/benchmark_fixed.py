"""Identical held-out event streams for latency comparison; no gameplay divergence."""
import argparse,gc,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from core import load_model
from pipeline import write_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--size',choices=['tiny','medium','large'],required=True);a=p.parse_args()
    torch.set_num_threads(2)
    model,state=load_model('checkpoints/scaling-v2-'+a.size+'.pt','cuda')
    corpus=Path('data/scaling-v2-test.pt')
    data=torch.load(corpus,weights_only=True)
    lanes=[t[:16] for g in data['games'][:2] for t in g['trajectories'] if t]
    latency=[];case_ids=[]
    # Warm GPU kernels; timing is warm inference, not process startup.
    with torch.inference_mode():
        r=lanes[0][0];m=model.empty_memory()
        for token in r['events']:m=model.update(m,token[None].cuda())
        model.decide(m,r['x'][None].cuda().float(),r['mask'][None].cuda(),r['unseen'][None].cuda())
        torch.cuda.synchronize()
        for i,lane in enumerate(lanes):
            memory=model.empty_memory()
            for j,row in enumerate(lane):
                torch.cuda.synchronize();start=time.perf_counter()
                for token in row['events']:memory=model.update(memory,token[None].cuda())
                output=model.decide(memory,row['x'][None].cuda().float(),
                    row['mask'][None].cuda(),row['unseen'][None].cuda())
                # Include output copies like the actual controller, without JSON rendering.
                copied=[v.cpu() for v in output.values()]
                torch.cuda.synchronize();latency.append((time.perf_counter()-start)*1000)
                case_ids.append([i,j])
    result=dict(size=a.size,parameters=state['parameters'],n=len(latency),
        corpus_sha256=hashlib.sha256(corpus.read_bytes()).hexdigest(),case_ids=case_ids,
        p50_ms=float(np.percentile(latency,50)),p95_ms=float(np.percentile(latency,95)),
        p99_ms=float(np.percentile(latency,99)),max_ms=max(latency),
        over_1500=sum(t>1500 for t in latency),raw_ms=latency,
        note='Identical public event groups and current observations; warm FP32 GPU inference including input/output transfer. No network, GUI, JSON rendering or language generation.')
    write_json('runs/scaling-v2-fixed-latency-'+a.size+'.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['case_ids','raw_ms']}),flush=True)
if __name__=='__main__':main()
