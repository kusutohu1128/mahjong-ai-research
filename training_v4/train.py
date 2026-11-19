"""202M hard-action distillation. Frozen game splits; validation selects best epoch."""
import argparse,gc,hashlib,json,random,sys,time
from dataclasses import asdict
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'scaling_v2'))
from core import SCHEMA,PRESETS,MemoryTransformer,load_model
from pipeline import train_batches,atomic_save,write_json
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def datasets():
    loaded={};seeds={};hashes={}
    for split in ('train','validation','test'):
        p=ROOT/'data'/('mortal-v4-'+split+'.pt');d=torch.load(p,weights_only=True)
        if d['schema']!=SCHEMA or d['teacher']!='mortal-582500 hard-action distillation':raise ValueError('Wrong corpus')
        if d['teacher_identity']['teacher']['sha256']!='738e0d6e3c0ce9671629554ad39abd147d2ffbac676e80b194c83f2acc0fea20':raise ValueError('Wrong teacher')
        seeds[split]=[g['seed'] for g in d['games']]
        if len(seeds[split])!=len(set(seeds[split])):raise ValueError('Duplicate game seeds')
        for g in d['games']:
            for lane in g['trajectories']:
                for row in lane:
                    if not row['mask'][row['action']]:raise ValueError('Illegal target')
        loaded[split]=[lane for g in d['games'] for lane in g['trajectories'] if lane];hashes[split]=sha(p)
    if any(set(seeds[a])&set(seeds[b]) for a,b in [('train','validation'),('train','test'),('validation','test')]):
        raise ValueError('Data leakage')
    return loaded,seeds,hashes
def run(args):
    torch.set_num_threads(2);torch.manual_seed(42)
    loaded,seeds,hashes=datasets()
    dest=ROOT/'checkpoints'/args.name;dest.mkdir(parents=True,exist_ok=True)
    report=ROOT/'runs'/(args.name+'.json');report.parent.mkdir(exist_ok=True)
    if (dest/'last.pt').exists():raise FileExistsError('Use a new name; existing runs are preserved')
    model=MemoryTransformer(PRESETS['large']).to(args.device)
    model.gradient_checkpointing=True
    amp=args.device.startswith('cuda') and torch.cuda.is_bf16_supported()
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01,foreach=False)
    meta=dict(schema=SCHEMA,config=asdict(PRESETS['large']),parameters=sum(p.numel() for p in model.parameters()),
        teacher='mortal-582500 hard-action distillation',initialization='scratch seed 42, new distillation lineage',
        teacher_sha256='738e0d6e3c0ce9671629554ad39abd147d2ffbac676e80b194c83f2acc0fea20',
        train_games=seeds['train'],validation_games=seeds['validation'],test_games=seeds['test'],
        data_hashes=hashes,source_hashes={str(p.relative_to(ROOT)):sha(p) for p in
        [Path(__file__),ROOT/'scaling_v2/core.py',ROOT/'scaling_v2/pipeline.py']},
        size='large',batch=args.batch,unroll=args.unroll,lr=args.lr,amp=amp,seed=42,
        gpu=torch.cuda.get_device_name() if args.device.startswith('cuda') else 'cpu',
        torch=str(torch.__version__),selection='Highest validation discard accuracy, then lowest validation joint loss',
        epochs_requested=args.epochs,patience=3)
    history=[];status=dict(**meta,phase='initial-validation',history=history)
    def save():write_json(report,status)
    save();started=time.perf_counter()
    with torch.inference_mode():
        initial=train_batches(model,loaded['validation'],args.device,args.batch,args.unroll,amp=amp)
    status['initial_validation']=initial;status['phase']='training';save()
    best=(-1.,float('-inf'));best_epoch=None;stale=0
    for epoch in range(1,args.epochs+1):
        tick=time.perf_counter();lanes=list(loaded['train']);random.Random(42+epoch).shuffle(lanes)
        if args.device.startswith('cuda'):torch.cuda.reset_peak_memory_stats()
        train=train_batches(model,lanes,args.device,args.batch,args.unroll,opt,amp=amp)
        with torch.inference_mode():
            validation=train_batches(model,loaded['validation'],args.device,args.batch,args.unroll,amp=amp)
        row=dict(epoch=epoch,seconds=time.perf_counter()-tick,train=train,validation=validation,
            peak_cuda_bytes=torch.cuda.max_memory_allocated() if args.device.startswith('cuda') else 0)
        if not all(torch.isfinite(torch.tensor(v)) for v in [*train.values(),*validation.values()]):raise ValueError('Nonfinite metrics')
        history.append(row);score=(validation['discard_accuracy'],-validation['loss'])
        checkpoint=dict(**meta,epoch=epoch,history=history)
        if score>best:
            best=score;best_epoch=epoch;stale=0
            atomic_save(dest/'best.pt',dict(**checkpoint,model=model.state_dict()))
        else:stale+=1
        status.update(phase='training',best_epoch=best_epoch,completed_epoch=epoch,seconds=time.perf_counter()-started)
        save()
        # Full optimizer checkpoint supports a later explicit continuation.
        atomic_save(dest/'last.pt',dict(**checkpoint,model=model.state_dict(),optimizer=opt.state_dict(),
            rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))
        print('MAHJONG_EPOCH '+json.dumps(dict(**row,best_epoch=best_epoch)),flush=True)
        if stale>=3:break
    del opt,model;gc.collect()
    if args.device.startswith('cuda'):torch.cuda.empty_cache()
    best_model,best_state=load_model(dest/'best.pt',args.device)
    with torch.inference_mode():
        test=train_batches(best_model,loaded['test'],args.device,args.batch,args.unroll,amp=False)
        constant_memory=train_batches(best_model,loaded['test'],args.device,args.batch,args.unroll,
            amp=False,ablate_memory=True)
    status.update(phase='complete',best_epoch=best_epoch,test=test,test_constant_memory=constant_memory,
        seconds=time.perf_counter()-started,best_checkpoint=str(dest/'best.pt'),
        best_checkpoint_sha256=sha(dest/'best.pt'),
        caveat='Teacher-action imitation, not established playing strength. Test evaluated only after validation selection.')
    save();print('MAHJONG_TRAIN_COMPLETE '+json.dumps(status),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='mortal-v4-student-202m-01')
    p.add_argument('--epochs',type=int,default=6);p.add_argument('--batch',type=int,default=32)
    p.add_argument('--unroll',type=int,default=4);p.add_argument('--lr',type=float,default=3e-5)
    p.add_argument('--device',default='cuda');a=p.parse_args();run(a)
