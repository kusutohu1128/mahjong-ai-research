"""Run a stateless, offline-scored knowledge exam. Mock unless --live is explicit."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
import time
import uuid

from .knowledge_exam import DOMAINS, TIERS, NOTATION, PRIMERS, generate_form

MODEL='gpt-6-luna'
PRICE=Decimal('0.10')/Decimal(1_000_000)  # Existing Decisions transport's input-token price assumption.
PHASES=('baseline_A','baseline_B','tutored_B')

def body_for(q, primer=None):
    instructions=NOTATION + (' Rules reference: '+primer if primer else '')
    return {'model':MODEL,'state':q['prompt'],'questions':{'action':{'type':'choice',
            'instructions':instructions,'criteria':{f'a{i}':v for i,v in enumerate(q['choices'])}}}}

def targeted_domains(rows):
    a=[r for r in rows if r['phase']=='baseline_A']
    if len(a)!=100 or any(r['status']!='answered' for r in a):
        raise ValueError('complete answered baseline_A required for tutoring selection')
    scores={d:sum(r['correct'] for r in a if r['domain']==d)/20 for d in DOMAINS}
    weak=[d for d in DOMAINS if scores[d]<0.90]
    return weak or sorted(DOMAINS,key=lambda d:(scores[d],DOMAINS.index(d)))[:2]

def score_summary(rows):
    def cell(rr):
        answered=[r for r in rr if r['status']=='answered']; correct=sum(r['correct'] for r in answered)
        return {'questions':len(rr),'answered':len(answered),'unanswered':len(rr)-len(answered),
                'correct':correct,'accuracy_answered':correct/len(answered) if answered else None}
    return {'overall':cell(rows),'domains':{d:cell([r for r in rows if r['domain']==d]) for d in DOMAINS},
            'tiers':{t:cell([r for r in rows if r['tier']==t]) for t in TIERS},
            'domain_by_tier':{d:{t:cell([r for r in rows if r['domain']==d and r['tier']==t]) for t in TIERS} for d in DOMAINS}}

def paired(rows):
    left={r['question_id']:r for r in rows if r['phase']=='baseline_B'}
    right={r['question_id']:r for r in rows if r['phase']=='tutored_B'}
    counts=Counter(); domains={d:Counter() for d in DOMAINS}
    for qid in left.keys() & right.keys():
        x,y=left[qid],right[qid]
        if x['status']!='answered' or y['status']!='answered': key='unanswered_pair'
        elif x['correct']==y['correct']: key='unchanged_correct' if x['correct'] else 'unchanged_wrong'
        else: key='improved' if y['correct'] else 'regressed'
        counts[key]+=1; domains[x['domain']][key]+=1
    keys=('improved','regressed','unchanged_correct','unchanged_wrong','unanswered_pair')
    def pack(counter):
        return {**{k:counter[k] for k in keys},'unchanged':counter['unchanged_correct']+counter['unchanged_wrong']}
    return {'overall':pack(counts),'domains':{d:pack(domains[d]) for d in DOMAINS}}

def append(file, obj):
    file.write(json.dumps(obj,ensure_ascii=False,sort_keys=True)+'\n'); file.flush()

def choose(client, body, journal, phase, qid, mock):
    # One event is persisted before every attempted transport call. Never save provider text.
    for attempt in range(3):
        append(journal,{'event':'attempt_start','phase':phase,'question_id':qid,'attempt':attempt+1})
        before=len(client.records); start=time.monotonic()
        try:
            value=client.decide(body)
            status='answered'; error=None
        except Exception:
            value=None; status='error'; error='decision_failed'
        records=client.records[before:]
        record=dict(records[-1]) if records else {'latency_ms':round((time.monotonic()-start)*1000,2),'input_tokens':None,'cached_tokens':None}
        event={'event':'attempt_end','phase':phase,'question_id':qid,'attempt':attempt+1,'status':status,
               'latency_ms':record.get('latency_ms'),'input_tokens':record.get('input_tokens'),
               'cached_tokens':record.get('cached_tokens'),'error_category':record.get('error_category',error)}
        append(journal,event)
        if status=='answered':
            if not isinstance(value,str) or value not in body['questions']['action']['criteria']:
                return None,'invalid_answer'
            return int(value[1:]),None
        if (mock or attempt==2 or record.get('error_category')!='invalid_answer'
                or client.unknown_usage): return None,event['error_category']
        client.stopped=False
        # Retry independently; no prior answer or provider response is included.
        body={**body,'questions':{'action':{**body['questions']['action'],
              'instructions':body['questions']['action']['instructions']+' Return exactly one supplied choice.'}}}
    raise AssertionError('unreachable')

def render_japanese(result):
    lines=['# 麻雀ルール理解診断', '', 'これはルール知識と形式的な条件処理の測定で、総合的な麻雀の実力を示すものではありません。',
           f"モデル: {MODEL} / モード: {'live' if result['live'] else 'mock'}", '']
    for phase,summary in result['summaries'].items():
        overall=summary['overall']; acc=overall['accuracy_answered']; shown='未回答' if acc is None else f'{acc:.1%}'
        lines.append(f"## {phase}\n\n正解 {overall['correct']} / 回答 {overall['answered']}（{shown}）、未回答 {overall['unanswered']}")
        for d,v in summary['domains'].items():
            rate='—' if v['accuracy_answered'] is None else f"{v['accuracy_answered']:.1%}"
            lines.append(f"- {d}: {v['correct']}/{v['answered']}（{rate}、未回答 {v['unanswered']}）")
        lines.append('')
        lines.append('分野 × 問題種別（正解 / 回答、未回答は分母に含めない）:')
        lines.append('| 分野 | fact | board_reading | integration |')
        lines.append('|---|---:|---:|---:|')
        for d in DOMAINS:
            cells=[summary['domain_by_tier'][d][t] for t in TIERS]
            lines.append('| '+d+' | '+' | '.join(f"{v['correct']}/{v['answered']}" for v in cells)+' |')
        lines.append('')
    lines.append('対象ルール: '+(', '.join(result['targeted_domains']) or 'なし'))
    for d,primer in result['rule_pack'].items(): lines.append(f'- {d}: {primer}')
    lines.append('対 B 比較: '+json.dumps(result['paired']['overall'],ensure_ascii=False))
    lines.append('通信・予算: '+json.dumps(result['usage'],ensure_ascii=False))
    for row in [r for r in result['rows'] if r['status']=='answered' and not r['correct']][:5]:
        lines.append(f"- 誤答例 {row['phase']} / {row['question_id']}: {row['question']['prompt']} 正解: {row['question']['choices'][row['question']['answer_index']]} / 回答: {row['question']['choices'][row['selected_index']]}")
    lines.extend(['','ルール参照は各 API リクエストに含まれる一時的な文脈であり、モデルの学習ではありません。',''])
    return '\n'.join(lines)

def run(args):
    if args.live and (args.max_calls is None or args.max_tokens is None or args.max_cost is None):
        raise ValueError('live requires explicit --max-calls, --max-tokens, --max-cost')
    calls=1200 if args.max_calls is None else args.max_calls
    tokens=2_000_000 if args.max_tokens is None else args.max_tokens
    cost=Decimal('3') if args.max_cost is None else args.max_cost
    if (not 1<=calls<=1200 or not 1<=tokens<=2_000_000 or not cost.is_finite() or not Decimal(0)<cost<=Decimal(3)
        or not 0<args.timeout<=15): raise ValueError('invalid budget or timeout')
    phases=list(PHASES) if args.all else [args.phase]
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,60}',args.prefix): raise ValueError('invalid prefix')
    baseline=[]
    if args.phase=='tutored_B' and not args.all:
        if not args.baseline_a: raise ValueError('tutored_B requires --baseline-a results.json')
        data=json.loads(Path(args.baseline_a).read_text(encoding='utf8'))
        if bool(data['live']) != args.live: raise ValueError('baseline mode mismatch')
        baseline=data['rows']; expected={q['id']:q for q in generate_form('A')}
        for r in baseline:
            if r['phase']=='baseline_A':
                q=expected.get(r['question_id']); idx=r.get('selected_index')
                if not q or json.dumps(r['question'],sort_keys=True)!=json.dumps(q,sort_keys=True) or type(idx)!=int or not 0<=idx<len(q['choices']) or r['correct']!=(idx==q['answer_index']):
                    raise ValueError('baseline does not match examination')
        base_ids=[r['question_id'] for r in baseline if r['phase']=='baseline_A']
        if len(base_ids)!=100 or set(base_ids)!=set(expected): raise ValueError('baseline IDs invalid')
        if any(r['domain']!=expected[r['question_id']]['domain'] or r['tier']!=expected[r['question_id']]['tier'] for r in baseline if r['phase']=='baseline_A'): raise ValueError('baseline metadata invalid')
        targeted_domains(baseline)
    # Every invocation owns a unique directory; it is never resumed or overwritten.
    root=Path(__file__).parent/'runs'; root.mkdir(exist_ok=True)
    run_dir=root/(args.prefix+'-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'-'+uuid.uuid4().hex[:10]); run_dir.mkdir()
    if args.live:
        from .council_transport import CouncilExtendedTimeoutClient
        client=CouncilExtendedTimeoutClient(live=True,max_calls=calls,max_input_tokens=tokens,max_cost_usd=cost,timeout=args.timeout,invalid_answer_retries=0)
    else:
        from .openai_decisions import MockDecisionsClient
        client=MockDecisionsClient()
    rows=[]; selected=[]; failed=False
    with (run_dir/'events.jsonl').open('x',encoding='utf8') as journal:
        append(journal,{'event':'run_start','model':MODEL,'live':args.live,'phases':phases,'max_calls':calls,'max_input_tokens':tokens,'max_cost_usd':str(cost),'timeout_s':args.timeout})
        for phase in phases:
            if phase=='tutored_B': selected=targeted_domains(baseline+rows)
            form=generate_form('A' if phase=='baseline_A' else 'B')
            for q in form:
                if client.calls>=calls:
                    answer=None; error='budget_exhausted'
                elif failed:
                    answer=None; error='run_stopped'
                else:
                    primer=PRIMERS[q['domain']] if phase=='tutored_B' and q['domain'] in selected else None
                    answer,error=choose(client,body_for(q,primer),journal,phase,q['id'],not args.live)
                row={'phase':phase,'question_id':q['id'],'domain':q['domain'],'tier':q['tier'],
                     'status':'answered' if answer is not None else 'unanswered','selected_index':answer,
                     'correct':answer==q['answer_index'] if answer is not None else None,
                     'error_category':error,'question':q}
                rows.append(row); append(journal,{'event':'scored',**row})
                if error: failed=True
            if failed: break
        append(journal,{'event':'run_end','completed':not failed})
    event_attempts=[json.loads(line) for line in (run_dir/'events.jsonl').read_text(encoding='utf8').splitlines() if json.loads(line).get('event')=='attempt_end']
    usage={'calls':client.calls,'input_tokens':client.input_tokens if args.live else None,
           'cached_tokens':client.cached_tokens if args.live else None,
           'estimated_input_cost_usd':str(PRICE*client.input_tokens) if args.live and not client.unknown_usage else None,
           'unknown_usage':client.unknown_usage,'latency_ms_sum':round(sum((r.get('latency_ms') or 0) for r in event_attempts),2),
           'max_calls':calls,'max_input_tokens':tokens,'max_cost_usd':str(cost),'timeout_s':args.timeout}
    result={'version':1,'model':MODEL,'live':args.live,'complete':not failed,'phases':phases,'rows':rows,
            'targeted_domains':selected,'rule_pack':{d:PRIMERS[d] for d in selected},
            'summaries':{p:score_summary([r for r in rows if r['phase']==p]) for p in phases if any(r['phase']==p for r in rows)},
            'paired':paired(rows),'usage':usage,'attempts':event_attempts}
    with (run_dir/'results.json').open('x',encoding='utf8') as f: json.dump(result,f,ensure_ascii=False,indent=2)
    with (run_dir/'report.ja.md').open('x',encoding='utf8') as f: f.write(render_japanese(result))
    print(str(run_dir)); return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True); g.add_argument('--all',action='store_true'); g.add_argument('--phase',choices=PHASES)
    p.add_argument('--baseline-a'); p.add_argument('--prefix',default='knowledge'); p.add_argument('--live',action='store_true')
    p.add_argument('--max-calls',type=int); p.add_argument('--max-tokens',type=int); p.add_argument('--max-cost',type=Decimal); p.add_argument('--timeout',type=float,default=15)
    args=p.parse_args()
    try: result=run(args)
    except (ValueError,InvalidOperation,KeyError,TypeError): p.error('invalid run configuration or baseline')
    return 0 if result['complete'] else 1

if __name__=='__main__': raise SystemExit(main())
