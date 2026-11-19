"""Two-worker Local-Adam with versioned, checksummed, int8 delta exchange.

Shared-folder transport: local filesystem for integration tests; mounted Drive in Colab.
One publisher per worker ID, and worker 0 is the sole reducer. Not a distributed lock.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time
import uuid

import torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'scaling_v2'))
from core import SCHEMA, PRESETS, MemoryTransformer
from pipeline import train_batches

PROTOCOL='mahjong-local-adam-q8-v1'


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def weight_hash(weights):
    h=hashlib.sha256()
    for k in sorted(weights):
        t=weights[k].detach().cpu().contiguous()
        h.update(k.encode());h.update(str(t.dtype).encode());h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def publish_json(path,obj):
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2))
    tmp.replace(path)


def publish_payload(root,prefix,obj):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='mahjong-publish-') as d:
        local=Path(d)/'payload.pt';torch.save(obj,local)
        name=prefix+'-'+uuid.uuid4().hex+'.pt'
        sha=digest(local);size=local.stat().st_size
        shutil.copyfile(local,root/name)
    return dict(file=name,sha256=sha,bytes=size)


def wait_json(path,timeout):
    stop=time.monotonic()+timeout
    while True:
        try:return json.loads(Path(path).read_text())
        except (FileNotFoundError,json.JSONDecodeError):
            if time.monotonic()>stop:raise TimeoutError(str(path))
            time.sleep(.2)


def load_payload(root,manifest,timeout=180):
    name=manifest['file']
    if Path(name).name!=name:raise ValueError('Invalid payload path')
    # Read once through Drive into local storage; verify before deserializing.
    with tempfile.TemporaryDirectory(prefix='mahjong-load-') as d:
        p=Path(d)/'payload.pt'
        deadline=time.monotonic()+timeout
        attempt=0
        while True:
            try:
                shutil.copyfile(Path(root)/name,p)
                if p.stat().st_size==manifest['bytes'] and digest(p)==manifest['sha256']:break
            except FileNotFoundError:pass
            if time.monotonic()>=deadline:raise ValueError('Missing or corrupt payload')
            time.sleep(min(.5*(attempt+1),5,max(0,deadline-time.monotonic())))
            attempt+=1
        return torch.load(p,map_location='cpu',weights_only=True)


def quantize_difference(local,base):
    if set(local)!=set(base):raise ValueError('State keys differ')
    q={};scales={};max_error=0.
    for k,b in base.items():
        t=local[k].detach().cpu().float()
        if t.shape!=b.shape or not torch.isfinite(t).all():raise ValueError('Invalid state tensor')
        delta=t-b
        scale=float(delta.abs().max())/127
        if scale==0:q[k]=torch.zeros_like(delta,dtype=torch.int8)
        else:q[k]=(delta/scale).round().clamp(-127,127).to(torch.int8)
        scales[k]=scale
        max_error=max(max_error,float((delta-q[k].float()*scale).abs().max()))
    return dict(q=q,scales=scales,max_quantization_error=max_error)


def apply_delta(base,pack):
    if set(pack['q'])!=set(base) or set(pack['scales'])!=set(base):raise ValueError('Delta keys differ')
    result={}
    for k,b in base.items():
        q=pack['q'][k];s=pack['scales'][k]
        if q.dtype!=torch.int8 or q.shape!=b.shape or not math.isfinite(s) or s<0:
            raise ValueError('Invalid quantized delta')
        result[k]=b+q.float()*s
    return result


def reduce_updates(base,updates):
    total=sum(u['samples'] for u in updates)
    if total<=0:raise ValueError('No training samples')
    averaged={}
    for k,b in base.items():
        value=torch.zeros_like(b)
        for u in updates:
            if set(u['q'])!=set(base):raise ValueError('Update keys differ')
            q=u['q'][k];s=u['scales'][k]
            if q.shape!=b.shape or q.dtype!=torch.int8 or not math.isfinite(s) or s<0:
                raise ValueError('Invalid update tensor')
            value.add_(q.float(),alpha=s*u['samples']/total)
        averaged[k]=b+value
    # Quantize the aggregate as well: workers exchange deltas after the first base.
    pack=quantize_difference(averaged,base)
    target=apply_delta(base,pack)
    return pack,weight_hash(target)


def initialize(root,data,checkpoint=None,size='large',rounds=2,decisions=4,seed=42):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    if (root/'config.json').exists():raise FileExistsError('Existing run: use worker to resume')
    torch.manual_seed(seed)
    if checkpoint:
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if saved['schema']!=SCHEMA or saved['config']!=asdict(PRESETS[size]):raise ValueError('Wrong model')
        if saved['data_sha256']!=digest(data):raise ValueError('Warm-start corpus mismatch')
        weights=saved['model'];train_seeds=saved['train_games'];val_seeds=saved['validation_games']
        del saved
    else:
        model=MemoryTransformer(PRESETS[size]);weights=model.state_dict()
        corpus=torch.load(data,weights_only=True)
        ids=list(range(len(corpus['games'])));random.Random(seed).shuffle(ids)
        n=max(1,len(ids)//5)
        val_seeds=[corpus['games'][i]['seed'] for i in ids[:n]]
        train_seeds=[corpus['games'][i]['seed'] for i in ids[n:]]
    corpus=torch.load(data,weights_only=True)
    if corpus['schema']!=SCHEMA or len(train_seeds)<2:raise ValueError('Invalid corpus')
    target=root/'data.pt'
    if target.resolve()!=Path(data).resolve():
        if target.exists():raise FileExistsError(target)
        shutil.copyfile(data,target)
    base_hash=weight_hash(weights)
    initial=publish_payload(root,'initial',dict(model=weights))
    cfg=dict(protocol=PROTOCOL,run_id=uuid.uuid4().hex,schema=SCHEMA,size=size,
        config=asdict(PRESETS[size]),workers=2,rounds=rounds,seed=seed,
        decisions=decisions,batch=8,unroll=2,lr=1e-4,optimizer='AdamW reset each round',
        compression='symmetric int8 per tensor, no error feedback',data_sha256=digest(target),
        initial=initial,initial_weight_hash=base_hash,train_seeds=train_seeds,validation_seeds=val_seeds,
        warm_start=bool(checkpoint))
    publish_json(root/'config.json',cfg)
    print(json.dumps(dict(event='initialized',run_id=cfg['run_id'],base_bytes=initial['bytes'])),flush=True)
    return cfg


def validate_update(meta,cfg,round_id,base_hash,worker_id):
    expected=dict(protocol=PROTOCOL,run_id=cfg['run_id'],round=round_id,
        base_hash=base_hash,worker=worker_id)
    if any(meta.get(k)!=v for k,v in expected.items()):raise ValueError('Stale or mismatched worker update')
    if meta.get('samples',0)<=0:raise ValueError('Invalid sample count')


def worker(root,worker_id,device='cuda',timeout=180):
    root=Path(root);cfg=wait_json(root/'config.json',timeout)
    if cfg['protocol']!=PROTOCOL or cfg['schema']!=SCHEMA or worker_id not in (0,1):
        raise ValueError('Invalid worker configuration')
    data=root/'data.pt'
    # Copy once from shared storage, then hash and deserialize locally.
    with tempfile.TemporaryDirectory(prefix='mahjong-data-') as d:
        cached=Path(d)/'data.pt';shutil.copyfile(data,cached)
        if digest(cached)!=cfg['data_sha256']:raise ValueError('Corpus hash mismatch')
        corpus=torch.load(cached,weights_only=True)
    allowed=sorted(cfg['train_seeds']);shard=set(allowed[worker_id::2])
    if shard.intersection(cfg['validation_seeds']):raise ValueError('Validation leakage')
    lanes=[lane for g in corpus['games'] if g['seed'] in shard for lane in g['trajectories'] if lane]
    if not lanes:raise ValueError('Empty worker shard')
    base=load_payload(root,cfg['initial'])['model']
    base_hash=weight_hash(base)
    if base_hash!=cfg['initial_weight_hash']:raise ValueError('Wrong initial model')
    model=MemoryTransformer(PRESETS[cfg['size']]).to(device)
    model.gradient_checkpointing=True
    amp=device.startswith('cuda') and torch.cuda.is_bf16_supported()
    for round_id in range(cfg['rounds']):
        next_path=root/f'round-{round_id+1:04d}.json'
        own_path=root/f'update-{round_id:04d}-w{worker_id}.json'
        if not next_path.exists():
            if not own_path.exists():
                started=time.perf_counter();torch.manual_seed(cfg['seed']+round_id*100+worker_id)
                model.load_state_dict(base);model.train()
                opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],foreach=False)
                order=list(lanes);random.Random(cfg['seed']+round_id*100+worker_id).shuffle(order)
                selected=[lane[:cfg['decisions']] for lane in order[:cfg['batch']]]
                if device.startswith('cuda'):torch.cuda.reset_peak_memory_stats()
                metrics=train_batches(model,selected,device,cfg['batch'],cfg['unroll'],opt,amp=amp)
                if not all(math.isfinite(v) for v in metrics.values()):raise ValueError('Nonfinite metrics')
                pack=quantize_difference(model.state_dict(),base)
                del opt;model.zero_grad(set_to_none=True)
                meta=dict(protocol=PROTOCOL,run_id=cfg['run_id'],round=round_id,
                    base_hash=base_hash,worker=worker_id,samples=metrics['samples'],
                    train_seeds=sorted(shard),metrics=metrics,amp=amp,
                    peak_cuda_bytes=torch.cuda.max_memory_allocated() if device.startswith('cuda') else 0,
                    seconds=time.perf_counter()-started,max_quantization_error=pack['max_quantization_error'])
                payload=publish_payload(root,f'update-{round_id:04d}-w{worker_id}',pack)
                publish_json(own_path,dict(**meta,**payload))
                print(json.dumps(dict(event='update',worker=worker_id,round=round_id,bytes=payload['bytes'])),flush=True)
                del pack
            if worker_id==0 and not next_path.exists():
                updates=[];manifests=[]
                for wid in (0,1):
                    m=wait_json(root/f'update-{round_id:04d}-w{wid}.json',timeout)
                    validate_update(m,cfg,round_id,base_hash,wid)
                    u=load_payload(root,m);u['samples']=m['samples'];updates.append(u);manifests.append(m)
                merged,target_hash=reduce_updates(base,updates)
                payload=publish_payload(root,f'round-{round_id+1:04d}',merged)
                publish_json(next_path,dict(protocol=PROTOCOL,run_id=cfg['run_id'],
                    round=round_id+1,base_hash=base_hash,target_hash=target_hash,
                    workers=[m['worker'] for m in manifests],samples=sum(m['samples'] for m in manifests),
                    max_quantization_error=merged['max_quantization_error'],**payload))
                del updates,merged
        next_meta=wait_json(next_path,timeout)
        if any(next_meta.get(k)!=v for k,v in dict(protocol=PROTOCOL,run_id=cfg['run_id'],
                round=round_id+1,base_hash=base_hash).items()):raise ValueError('Wrong global round')
        base=apply_delta(base,load_payload(root,next_meta));base_hash=weight_hash(base)
        if base_hash!=next_meta['target_hash']:raise ValueError('Global state hash mismatch')
        print(json.dumps(dict(event='synchronized',worker=worker_id,round=round_id+1,weight_hash=base_hash)),flush=True)
    done=root/f'done-w{worker_id}.json'
    result=dict(worker=worker_id,rounds=cfg['rounds'],weight_hash=base_hash,run_id=cfg['run_id'])
    if done.exists():
        if json.loads(done.read_text())!=result:raise ValueError('Completed state differs')
    else:publish_json(done,result)
    return result



def export_checkpoint(root,output,timeout=180):
    root=Path(root);output=Path(output)
    if output.exists():raise FileExistsError(output)
    cfg=wait_json(root/'config.json',timeout)
    if cfg['protocol']!=PROTOCOL or cfg['schema']!=SCHEMA:raise ValueError('Wrong protocol')
    weights=load_payload(root,cfg['initial'],timeout)['model']
    base_hash=weight_hash(weights)
    if base_hash!=cfg['initial_weight_hash']:raise ValueError('Initial hash mismatch')
    for round_id in range(cfg['rounds']):
        m=wait_json(root/f'round-{round_id+1:04d}.json',timeout)
        expected=dict(protocol=PROTOCOL,run_id=cfg['run_id'],round=round_id+1,base_hash=base_hash)
        if any(m.get(k)!=v for k,v in expected.items()):raise ValueError('Wrong global round')
        weights=apply_delta(weights,load_payload(root,m,timeout));base_hash=weight_hash(weights)
        if base_hash!=m['target_hash']:raise ValueError('Global hash mismatch')
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp=output.with_name(output.name+'.'+uuid.uuid4().hex+'.tmp')
    torch.save(dict(schema=SCHEMA,config=cfg['config'],model=weights,weight_hash=base_hash,
        protocol=PROTOCOL,run_id=cfg['run_id'],rounds=cfg['rounds'],data_sha256=cfg['data_sha256'],
        train_games=cfg['train_seeds'],validation_games=cfg['validation_seeds'],
        note='Weights only; Local-Adam optimizer resets each round; lossy int8 deltas'),tmp)
    tmp.replace(output)
    return dict(file=str(output),bytes=output.stat().st_size,weight_hash=base_hash)


def main():
    torch.set_num_threads(2)
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    i=sub.add_parser('init');i.add_argument('--root',required=True);i.add_argument('--data',required=True)
    i.add_argument('--checkpoint');i.add_argument('--size',choices=list(PRESETS),default='large')
    i.add_argument('--rounds',type=int,default=2);i.add_argument('--decisions',type=int,default=4)
    w=sub.add_parser('worker');w.add_argument('--root',required=True);w.add_argument('--id',type=int,required=True)
    w.add_argument('--device',default='cuda');w.add_argument('--timeout',type=int,default=180)
    e=sub.add_parser('export');e.add_argument('--root',required=True);e.add_argument('--output',required=True)
    e.add_argument('--timeout',type=int,default=180)
    a=p.parse_args()
    if a.command=='init':
        if a.rounds<1 or a.decisions<1:p.error('rounds and decisions must be positive')
        initialize(a.root,a.data,a.checkpoint,a.size,a.rounds,a.decisions)
    elif a.command=='worker':worker(a.root,a.id,a.device,a.timeout)
    else:print(json.dumps(export_checkpoint(a.root,a.output,a.timeout)),flush=True)
if __name__=='__main__':main()
