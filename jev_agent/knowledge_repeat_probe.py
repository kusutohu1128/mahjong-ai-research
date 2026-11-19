"""Run a frozen Form B choice-order probe, without exposing answer keys to model."""
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path
from .knowledge_eval import body_for, PRICE
from .council_transport import CouncilExtendedTimeoutClient

def main():
    root=Path(__file__).resolve().parent/'runs'
    paths=sorted(root.glob('knowledge-live-20261112-*/results.json'))
    if len(paths)!=1:
        raise RuntimeError('Expected exactly one full original knowledge examination')
    orig=json.loads(paths[0].read_text(encoding='utf-8'))
    source=[r for r in orig['rows'] if r['phase']=='baseline_B']
    if len(source)!=100 or any(r['status']!='answered' for r in source):
        raise RuntimeError('Original Form B is not complete')
    out=root/'KNOWLEDGE_IDENTICAL_ORDER_REPEAT_20261112.jsonl'
    client=CouncilExtendedTimeoutClient(live=True,max_calls=300,max_input_tokens=500000,
                                      max_cost_usd=Decimal('0.10'),timeout=15.0,invalid_answer_retries=2)
    rows=[]
    with out.open('x',encoding='utf-8') as f:
        f.write(json.dumps({'type':'config','source':str(paths[0]),'model':'gpt-6-luna',
                            'transform':'identical questions and identical option order; stateless repeat to estimate response variability'},ensure_ascii=False)+'\n')
        f.flush()
        for item in source:
            q=item['question']
            choices=q['choices']
            if len(choices) not in (3,4):raise ValueError('Expected three or four choices')
            options=list(choices)
            question=dict(q,choices=options)
            try:
                chosen=client.decide(body_for(question,primer=None))
                selected_index=int(chosen[1:])
                selected=options[selected_index]
                correct=selected==choices[q['answer_index']]
                status='answered'
                category=None
            except Exception:
                selected_index=None;selected=None;correct=None;status='unanswered'
                category=client.records[-1].get('error_category') if client.records else 'unavailable'
            baseline_choice=choices[item['selected_index']]
            row={'question_id':q['id'],'domain':q['domain'],'tier':q['tier'],
                 'status':status,'correct':correct,
                 'original_correct':item['correct'],'original_selected_text':baseline_choice,
                 'rotated_selected_text':selected,
                 'selected_index':selected_index,
                 'same_answer_text':selected==baseline_choice if selected is not None else None,
                 'error_category':category}
            rows.append(row)
            f.write(json.dumps({'type':'item',**row},ensure_ascii=False)+'\n');f.flush()
            if status=='unanswered':
                break
        answered=[r for r in rows if r['status']=='answered']
        by_domain={}
        for domain in sorted({r['domain'] for r in answered}):
            items=[r for r in answered if r['domain']==domain]
            by_domain[domain]={'items':len(items),'old_correct':sum(r['original_correct'] for r in items),
                               'new_correct':sum(r['correct'] for r in items),
                               'same_answer_text':sum(r['same_answer_text'] for r in items)}
        summary={'type':'summary','complete':len(answered)==100,
                 'answered':len(answered),'original_correct':sum(r['original_correct'] for r in answered),
                 'rotated_correct':sum(r['correct'] for r in answered),
                 'answer_text_stable':sum(r['same_answer_text'] for r in answered),
                 'rotated_position0_count':sum(r['selected_index']==0 for r in answered),
                 'domains':by_domain,'calls':client.calls,
                 'input_tokens':client.input_tokens,'api_errors':client.errors,
                 'input_cost_est_usd':str(PRICE*client.input_tokens)}
        f.write(json.dumps(summary,ensure_ascii=False)+'\n');f.flush()
    print(json.dumps(summary,ensure_ascii=False))
    return 0 if summary['complete'] else 1
if __name__=='__main__':
    raise SystemExit(main())
