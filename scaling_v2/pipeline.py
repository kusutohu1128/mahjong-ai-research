"""Synthetic teacher collection, recurrent supervised training, and local evaluation."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
from torch import nn
from riichienv import RiichiEnv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bootstrap import teacher, shanten
from core import (SCHEMA, PRESETS, Config, MemoryTransformer, EventAgent, event_token,
                  observation_arrays, load_model)


def write_json(path, value):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2))


def atomic_save(path, state):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp'); torch.save(state, tmp); os.replace(tmp, p)


def hidden_labels(env, seat):
    """Training-only labels. This function is NEVER used by inference."""
    counts, tenpai, waits, valid = [], [], [], []
    for offset in (1, 2, 3):
        hand = env.hands[(seat + offset) % 4]
        c = np.bincount([t // 4 for t in hand], minlength=34)
        counts.append(c / 4)
        ok = len(hand) % 3 == 1
        s = shanten(tuple(c)) if ok else 8
        tenpai.append(float(ok and s == 0)); valid.append(ok)
        w = np.zeros(34, np.float32)
        if ok and s == 0:
            for tile in range(34):
                if c[tile] < 4:
                    c[tile] += 1
                    w[tile] = float(shanten(tuple(c)) == -1)
                    c[tile] -= 1
        waits.append(w)
    return dict(counts=torch.tensor(np.stack(counts), dtype=torch.float32),
        tenpai=torch.tensor(tenpai), waits=torch.tensor(np.stack(waits)),
        valid=torch.tensor(valid))


def collect(args):
    if Path(args.output).exists():
        raise FileExistsError('Choose a new output; do not overwrite a corpus')
    games = []; started = time.perf_counter()
    for i in range(args.games):
        seed = args.seed + i
        env = RiichiEnv(game_mode='4p-red-single', seed=seed)
        obs = env.reset(seed=seed)
        rng = random.Random(seed)
        trajectories = [[] for _ in range(4)]; cursors = [0] * 4
        for step in range(20000):
            actions = {}; log = env.mjai_log
            for seat, o in obs.items():
                # Mix in diverse calls/discards; teacher imitation labels remain legal.
                target_action = teacher(o)
                action = rng.choice(o.legal_actions()) if rng.random() < args.random_mix else target_action
                x, mask, unseen = observation_arrays(o)
                tokens = [event_token(ev, seat) for ev in log[cursors[seat]:]]
                cursors[seat] = len(log)
                if not tokens:
                    raise RuntimeError('Decision without new event')
                row = dict(events=torch.tensor(tokens, dtype=torch.long),
                    x=torch.tensor(x, dtype=torch.float16), mask=torch.tensor(mask),
                    unseen=torch.tensor(unseen), action=target_action.encode(), behavior_action=action.encode(),
                    discard=str(target_action.action_type).endswith('.DISCARD'),
                    labels=hidden_labels(env, seat))
                trajectories[seat].append(row); actions[seat] = action
            obs = env.step(actions)
            if env.done(): break
        else: raise RuntimeError('Collection exceeded step bound')
        games.append(dict(seed=seed, trajectories=trajectories, scores=list(env.scores())))
        print(json.dumps(dict(game=i+1, steps=step+1, seconds=round(time.perf_counter()-started,2))), flush=True)
    atomic_save(args.output, dict(schema=SCHEMA, games=games, teacher='shanten-ukeire-heuristic (random behavior, clean teacher targets)',
        random_mix=args.random_mix, note='Not strong-AI distillation. Hidden labels are training-only.'))


def train_batches(model, trajectories, device, batch_size, unroll, optimizer=None, ablate_memory=False, amp=False):
    """Recur through each trajectory, TBPTT at decision boundaries, no future input."""
    training = optimizer is not None
    totals = dict(n=0, correct=0, multi_n=0, multi_correct=0, discard_n=0,
        discard_correct=0, tenpai_n=0, brier_sum=0., tenpai_positive=0.,
        wait_n=0, wait_brier_sum=0., wait_positive=0., hand_n=0, hand_abs_sum=0., loss=0., loss_n=0)
    model.train(training)
    for start in range(0, len(trajectories), batch_size):
        lanes = trajectories[start:start+batch_size]
        memory = model.empty_memory(len(lanes))
        loss_terms = []
        length = max(map(len, lanes))
        for t in range(length):
            active = [i for i, lane in enumerate(lanes) if t < len(lane)]
            rows = [lanes[i][t] for i in active]
            events = torch.zeros(len(lanes), max(len(r['events']) for r in rows), 9,
                                 dtype=torch.long, device=device)
            for i, row in zip(active, rows):
                events[i, :len(row['events'])] = row['events'].to(device)
            for j in range(events.shape[1]):
                with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=amp):
                    memory = model.update(memory, events[:, j])
            board = torch.stack([r['x'] for r in rows]).to(device, dtype=torch.float32)
            mask = torch.stack([r['mask'] for r in rows]).to(device)
            unseen = torch.stack([r['unseen'] for r in rows]).to(device)
            a = torch.tensor([r['action'] for r in rows], device=device)
            decision_memory = model.empty_memory(len(rows)) if ablate_memory else memory[active]
            with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=amp):
                pred = model.decide(decision_memory, board, mask, unseen)
            labels = {k: torch.stack([r['labels'][k] for r in rows]).to(device)
                      for k in ('counts', 'tenpai', 'waits', 'valid')}
            # Optional teacher_probs permits future soft-target distillation.
            soft = torch.stack([r.get('teacher_probs', nn.functional.one_hot(
                torch.tensor(r['action']),82).float()) for r in rows]).to(device)
            if (soft[~mask] != 0).any() or not torch.allclose(soft.sum(-1), torch.ones(len(rows),device=device)):
                raise ValueError('Invalid soft teacher target')
            action_loss = -(soft * pred['logits'].log_softmax(-1)).sum(-1).mean()
            valid = labels['valid']
            tp = nn.functional.binary_cross_entropy_with_logits(
                pred['tenpai_logits'], labels['tenpai'], reduction='none')
            wl = nn.functional.binary_cross_entropy_with_logits(
                pred['wait_logits'], labels['waits'], reduction='none').mean(-1)
            denom = valid.sum().clamp_min(1)
            aux = ((tp + wl) * valid).sum() / denom
            hand_loss = (pred['hand_counts']-labels['counts']).square().mean()
            loss = action_loss + .3 * aux + .3 * hand_loss
            if training: loss_terms.append(loss)
            with torch.no_grad():
                guess = pred['logits'].argmax(-1); hits = guess.eq(a)
                multi = mask.sum(-1) > 1
                discard = torch.tensor([r['discard'] for r in rows],device=device)
                totals['n'] += len(rows); totals['correct'] += int(hits.sum())
                totals['multi_n'] += int(multi.sum()); totals['multi_correct'] += int((hits & multi).sum())
                totals['discard_n'] += int(discard.sum()); totals['discard_correct'] += int((hits & discard).sum())
                totals['tenpai_n'] += int(valid.sum())
                totals['brier_sum'] += float(((pred['tenpai_logits'].sigmoid()-labels['tenpai']).square()*valid).sum())
                totals['tenpai_positive'] += float((labels['tenpai']*valid).sum())
                totals['wait_n'] += int(valid.sum())*34
                totals['wait_brier_sum'] += float(((pred['wait_logits'].sigmoid()-labels['waits']).square()*valid[:,:,None]).sum())
                totals['wait_positive'] += float((labels['waits']*valid[:,:,None]).sum())
                totals['hand_n'] += len(rows)*3*34
                totals['hand_abs_sum'] += float((pred['hand_counts']-labels['counts']).abs().sum())*4
                totals['loss'] += float(loss.detach())*len(rows); totals['loss_n'] += len(rows)
            if (t+1) % unroll == 0 or t+1 == length:
                if training:
                    optimizer.zero_grad()
                    torch.stack(loss_terms).mean().backward()
                    nn.utils.clip_grad_norm_(model.parameters(),1.)
                    optimizer.step(); loss_terms=[]
                memory = memory.detach()
    metrics = dict(action_accuracy=totals['correct']/max(1,totals['n']),
        multi_choice_accuracy=totals['multi_correct']/max(1,totals['multi_n']),
        discard_accuracy=totals['discard_correct']/max(1,totals['discard_n']),
        tenpai_brier=totals['brier_sum']/max(1,totals['tenpai_n']),
        tenpai_always_zero_brier=totals['tenpai_positive']/max(1,totals['tenpai_n']),
        wait_brier=totals['wait_brier_sum']/max(1,totals['wait_n']),
        wait_always_zero_brier=totals['wait_positive']/max(1,totals['wait_n']),
        hand_count_mae=totals['hand_abs_sum']/max(1,totals['hand_n']),
        loss=totals['loss']/max(1,totals['loss_n']), samples=totals['n'])
    return metrics


def train(args):
    device = args.device; torch.manual_seed(args.seed)
    raw = Path(args.data).read_bytes(); digest = hashlib.sha256(raw).hexdigest()
    dataset = torch.load(args.data, weights_only=True)
    if dataset['schema'] != SCHEMA: raise ValueError('Dataset schema mismatch')
    games = dataset['games']
    if len(games) < 5: raise ValueError('At least 5 games required')
    ids = list(range(len(games))); random.Random(args.seed).shuffle(ids)
    vset = ids[:max(1,len(ids)//5)]; tset = ids[len(vset):]
    training = [lane for i in tset for lane in games[i]['trajectories'] if lane]
    validation = [lane for i in vset for lane in games[i]['trajectories'] if lane]
    if args.resume:
        model, state = load_model(args.checkpoint,device)
        if state['config'] != asdict(PRESETS[args.size]):raise ValueError('Resume size mismatch')
        if any(state.get(k) != getattr(args,k) for k in ['batch','unroll','lr','amp','grad_checkpoint']):raise ValueError('Resume training settings mismatch')
        if state['data_sha256'] != digest or state['seed'] != args.seed:
            raise ValueError('Resume requires identical dataset and seed')
    else:
        if Path(args.checkpoint).exists(): raise FileExistsError('Use --resume or a new checkpoint')
        model = MemoryTransformer(PRESETS[args.size]).to(device); state=dict(epoch=0,history=[])
    model.gradient_checkpointing=args.grad_checkpoint
    if args.amp and not device.startswith('cuda'):raise ValueError('AMP requires CUDA')
    opt = torch.optim.AdamW(model.parameters(),lr=args.lr,foreach=False)
    if args.resume:
        opt.load_state_dict(state['optimizer']);torch.set_rng_state(state['rng'])
        if device.startswith('cuda') and state.get('cuda_rng'):
            torch.cuda.set_rng_state_all(state['cuda_rng'])
    metadata = dict(schema=SCHEMA,config=asdict(model.config),data_sha256=digest,
        seed=args.seed,train_games=[games[i]['seed'] for i in tset],
        validation_games=[games[i]['seed'] for i in vset],teacher=dataset['teacher'],
        parameters=sum(p.numel() for p in model.parameters()),lr=args.lr,batch=args.batch,unroll=args.unroll,
        size=args.size,amp=args.amp,grad_checkpoint=args.grad_checkpoint)
    print(json.dumps(metadata),flush=True)
    history = state['history']
    for epoch in range(state['epoch'],args.epochs):
        started=time.perf_counter()
        order=list(training);random.Random(args.seed+epoch).shuffle(order)
        if device.startswith('cuda'):torch.cuda.reset_peak_memory_stats()
        train_metrics=train_batches(model,order,device,args.batch,args.unroll,opt,amp=args.amp)
        with torch.no_grad(): val=train_batches(model,validation,device,args.batch,args.unroll,amp=args.amp)
        result=dict(epoch=epoch+1,seconds=time.perf_counter()-started,train=train_metrics,validation=val,
            peak_cuda_bytes=torch.cuda.max_memory_allocated() if device.startswith('cuda') else 0)
        history.append(result)
        atomic_save(args.checkpoint,dict(**metadata,model=model.state_dict(),optimizer=opt.state_dict(),
            epoch=epoch+1,history=history,rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []))
        write_json(args.report,dict(**metadata,history=history,
            caveat='Heuristic imitation and prediction metrics, not established playing strength.'))
        print(json.dumps(result),flush=True)


def evaluate(args):
    model,state=load_model(args.checkpoint,args.device)
    latency=[];event_latency=[];end_to_end=[];games=[];traces=[];overruns=0;fallbacks=0
    # Warm-up is measured separately and included in raw records.
    for i in range(args.games):
        seat=i%4;seed=args.seed+i
        env=RiichiEnv(game_mode=args.mode,seed=seed);obs=env.reset(seed=seed)
        if args.deadline_worker:
            from deadline import DeadlineAgent
            agent=DeadlineAgent(args.checkpoint,seat,args.device)
        else:agent=EventAgent(model,seat,args.device)
        cursor=0;rng=random.Random(seed)
        game_started=time.perf_counter()
        for step in range(20000):
            start=time.perf_counter();log=env.mjai_log
            for eid in range(cursor,len(log)):
                tick=time.perf_counter();agent.on_event(log[eid],eid)
                if args.device.startswith('cuda'):torch.cuda.synchronize()
                event_latency.append((time.perf_counter()-tick)*1000)
            cursor=len(log);actions={}
            for pid,o in obs.items():
                if pid==seat:
                    action,trace=agent.act(o,cursor-1);latency.append(trace['decision_ms'])
                    end_to_end.append((time.perf_counter()-start)*1000)
                    overruns+=int(end_to_end[-1]>1500);fallbacks+=int(trace['fallback'])
                    trace['seed']=seed;trace['response_with_pending_events_ms']=end_to_end[-1]
                    traces.append(trace);actions[pid]=action
                elif args.opponent=='heuristic':actions[pid]=teacher(o)
                else:actions[pid]=rng.choice(o.legal_actions())
            obs=env.step(actions)
            if env.done():break
        else:raise RuntimeError('Evaluation step limit')
        if args.deadline_worker:agent.close()
        scores=list(env.scores());score=scores[seat]
        rank=1+sum(v>score for v in scores)+(sum(v==score for v in scores)-1)/2
        games.append(dict(seed=seed,seat=seat,scores=scores,rank=rank,seconds=time.perf_counter()-game_started))
    def stats(x):return dict(n=len(x),p50_ms=float(np.percentile(x,50)),p95_ms=float(np.percentile(x,95)),
        p99_ms=float(np.percentile(x,99)),max_ms=max(x),over_1500=sum(v>1500 for v in x))
    result=dict(device=args.device,parameters=state['parameters'],epoch=state['epoch'],
        opponent=args.opponent,mode=args.mode,games=games,
        mean_rank=float(np.mean([g['rank'] for g in games])),decision=stats(latency),
        event_update=stats(event_latency),response_including_pending_events=stats(end_to_end),
        deadline_misses=overruns,fallbacks=fallbacks,deadline_worker=args.deadline_worker,
        caveat='Local synchronous measurement only; no network/UI latency. No hard real-time guarantee. Small sample, no strength claim.')
    write_json(args.report,result)
    Path(args.trace).parent.mkdir(parents=True,exist_ok=True)
    Path(args.trace).write_text(''.join(json.dumps(t,ensure_ascii=False)+'\n' for t in traces))
    print(json.dumps(result),flush=True)


def main():
    torch.set_num_threads(2)
    p=argparse.ArgumentParser();subs=p.add_subparsers(dest='cmd',required=True)
    c=subs.add_parser('collect');c.add_argument('--games',type=int,default=32)
    c.add_argument('--seed',type=int,default=120000);c.add_argument('--random-mix',type=float,default=.15)
    c.add_argument('--output',default='data/scaling-v2.pt')
    t=subs.add_parser('train');t.add_argument('--data',default='data/scaling-v2.pt')
    t.add_argument('--checkpoint',default='checkpoints/scaling-v2.pt');t.add_argument('--resume',action='store_true')
    t.add_argument('--epochs',type=int,default=5);t.add_argument('--seed',type=int,default=42)
    t.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    t.add_argument('--batch',type=int,default=8);t.add_argument('--unroll',type=int,default=4)
    t.add_argument('--lr',type=float,default=1e-4);t.add_argument('--report',default='runs/scaling-v2-training.json')
    t.add_argument('--size',choices=list(PRESETS),default='tiny')
    t.add_argument('--amp',action='store_true');t.add_argument('--grad-checkpoint',action='store_true')
    e=subs.add_parser('eval');e.add_argument('--checkpoint',default='checkpoints/scaling-v2.pt')
    e.add_argument('--games',type=int,default=8);e.add_argument('--seed',type=int,default=240000)
    e.add_argument('--mode',default='4p-red-east');e.add_argument('--opponent',choices=['random','heuristic'],default='heuristic')
    e.add_argument('--device',default='cpu');e.add_argument('--report',default='runs/transformer-eval.json')
    e.add_argument('--trace',default='runs/transformer-trace.jsonl')
    e.add_argument('--deadline-worker',action='store_true',help='Bound parent wait with separate inference process')
    a=p.parse_args()
    if hasattr(a,'games') and a.games<1:p.error('games must be positive')
    if a.cmd=='collect' and not 0<=a.random_mix<=1:p.error('random-mix must be in [0,1]')
    if a.cmd=='train' and min(a.epochs,a.batch,a.unroll)<1:p.error('epochs/batch/unroll must be positive')
    {'collect':collect,'train':train,'eval':evaluate}[a.cmd](a)

if __name__=='__main__':main()
