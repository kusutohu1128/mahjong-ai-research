import torch
from torch import nn

def validate_teacher_targets(soft, mask):
    if (soft.shape != mask.shape or not torch.isfinite(soft).all()
            or (soft < 0).any() or (soft[~mask] != 0).any()
            or not torch.allclose(soft.sum(-1), torch.ones(len(soft), device=soft.device))):
        raise ValueError('Invalid soft teacher target')

def train_batches(model, trajectories, device, batch_size, unroll, optimizer=None, ablate_memory=False, amp=False):
    """Recur through each trajectory, TBPTT at decision boundaries, no future input."""
    training = optimizer is not None
    totals = dict(n=0, correct=0, multi_n=0, multi_correct=0, discard_n=0,
        discard_correct=0, tenpai_n=0, brier_sum=0., tenpai_positive=0.,
        wait_n=0, wait_brier_sum=0., wait_positive=0., hand_n=0, hand_abs_sum=0., loss=0., loss_n=0)
    totals.update(policy_nll_sum=0.,choice_n=0,choice_discard_n=0,choice_discard_hits=0,choice_discard_nll_sum=0.)
    totals.update(call_offer_n=0, call_target_n=0, call_pass_n=0, call_pred_n=0,
        call_recalled=0, call_exact=0, call_pass_correct=0, call_nll_sum=0., call_target_nll_sum=0.)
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
            validate_teacher_targets(soft, mask)
            nll = -(soft * pred['logits'].log_softmax(-1)).sum(-1)
            action_loss = nll.mean()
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
                eligible = multi & discard
                # Reaction contexts with a legal call and no immediate win.
                offered = multi & mask[:, 81] & mask[:, 38:79].any(-1) & ~mask[:, 79]
                target_call = offered & a.ge(38) & a.lt(79)
                target_pass = offered & a.eq(81)
                predicted_call = offered & guess.ge(38) & guess.lt(79)
                totals['call_offer_n'] += int(offered.sum())
                totals['call_target_n'] += int(target_call.sum())
                totals['call_pass_n'] += int(target_pass.sum())
                totals['call_pred_n'] += int(predicted_call.sum())
                totals['call_recalled'] += int((target_call & predicted_call).sum())
                totals['call_exact'] += int((target_call & hits).sum())
                totals['call_pass_correct'] += int((target_pass & hits).sum())
                totals['call_nll_sum'] += float(nll[offered].sum())
                totals['call_target_nll_sum'] += float(nll[target_call].sum())
                totals['policy_nll_sum'] += float(nll[multi].sum())
                totals['choice_n'] += int(multi.sum())
                totals['choice_discard_n'] += int(eligible.sum())
                totals['choice_discard_hits'] += int((hits & eligible).sum())
                totals['choice_discard_nll_sum'] += float(nll[eligible].sum())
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
    metrics.update(policy_nll=totals['policy_nll_sum']/max(1,totals['choice_n']),
        choice_discard_accuracy=totals['choice_discard_hits']/max(1,totals['choice_discard_n']),
        choice_discard_nll=totals['choice_discard_nll_sum']/max(1,totals['choice_discard_n']),
        choice_discard_n=totals['choice_discard_n'])
    metrics.update(call_offer_n=totals['call_offer_n'],
        call_offer_teacher_call_n=totals['call_target_n'],
        call_offer_teacher_pass_n=totals['call_pass_n'],
        call_offer_predicted_call_n=totals['call_pred_n'],
        call_offer_target_call_recall=totals['call_recalled']/max(1,totals['call_target_n']),
        call_offer_target_call_id_accuracy=totals['call_exact']/max(1,totals['call_target_n']),
        call_offer_call_precision=totals['call_recalled']/max(1,totals['call_pred_n']),
        call_offer_pass_accuracy=totals['call_pass_correct']/max(1,totals['call_pass_n']),
        call_offer_nll=totals['call_nll_sum']/max(1,totals['call_offer_n']),
        call_offer_target_call_nll=totals['call_target_nll_sum']/max(1,totals['call_target_n']))
    return metrics
