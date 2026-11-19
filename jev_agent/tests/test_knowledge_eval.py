import argparse
import io
import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch
from jev_agent import knowledge_eval as ev
from jev_agent.knowledge_exam import generate_form, PRIMERS
from jev_agent.openai_decisions import payload_for

class KnowledgeEvalTest(unittest.TestCase):
    def test_payload_contains_no_oracle(self):
        for q in generate_form('A')+generate_form('B'):
            for primer in (None,PRIMERS[q['domain']]):
                payload=payload_for(ev.body_for(q,primer)); serialized=json.dumps(payload)
                for field in ('answer_index','oracle_description','oracle_facts','question_id'): self.assertNotIn(field,serialized)
                self.assertEqual(payload['input'],q['prompt'])
                self.assertEqual([x['description'] for x in payload['questions'][0]['choices']],q['choices'])

    def test_mock_full_run_no_credentials_or_network(self):
        args=argparse.Namespace(live=False,max_calls=1200,max_tokens=2000000,max_cost=Decimal('3'),timeout=15,all=True,phase=None,baseline_a=None,prefix='offline')
        with tempfile.TemporaryDirectory() as tmp, patch.object(ev,'__file__',str(Path(tmp)/'knowledge_eval.py')), patch('os.environ.get',side_effect=AssertionError('credential access')), patch('urllib.request.urlopen',side_effect=AssertionError('network access')):
            result=ev.run(args)
            self.assertTrue(result['complete']); self.assertEqual(result['usage']['calls'],300)
            self.assertEqual(len(result['rows']),300); self.assertEqual(len(result['attempts']),300)
            self.assertEqual(result['paired']['overall']['unchanged_correct']+result['paired']['overall']['unchanged_wrong'],100)
            b=[r['question'] for r in result['rows'] if r['phase']=='baseline_B']; t=[r['question'] for r in result['rows'] if r['phase']=='tutored_B']; self.assertEqual(b,t)
            events=list((Path(tmp)/'runs').glob('*/events.jsonl'))[0].read_text()
            self.assertEqual(events.count('attempt_start'),300); self.assertEqual(events.count('attempt_end'),300)

    def test_failure_is_sanitized_and_unanswered(self):
        class Bad:
            records=[]; unknown_usage=True
            def decide(self,body): raise RuntimeError('secret-provider-text')
        journal=io.StringIO(); value,error=ev.choose(Bad(),ev.body_for(generate_form('A')[0]),journal,'baseline_A','x',False)
        self.assertIsNone(value); self.assertEqual(error,'decision_failed'); self.assertNotIn('secret-provider-text',journal.getvalue())

    def test_weak_domains_and_fallback(self):
        rows=[{'phase':'baseline_A','domain':q['domain'],'status':'answered','correct':True} for q in generate_form('A')]
        self.assertEqual(ev.targeted_domains(rows),['tile_dora','yaku_legality'])
        rows[20]['correct']=False; rows[21]['correct']=False; rows[22]['correct']=False
        self.assertEqual(ev.targeted_domains(rows),['yaku_legality'])
        rows[0]['status']='unanswered'
        with self.assertRaises(ValueError): ev.targeted_domains(rows)

if __name__=='__main__': unittest.main()

class RetryAndPhaseTest(unittest.TestCase):
    def test_known_usage_invalid_retries(self):
        class Fake:
            def __init__(self): self.records=[]; self.unknown_usage=False; self.stopped=False; self.n=0
            def decide(self,body):
                self.n+=1
                if self.n<3:
                    self.records.append({'input_tokens':5,'error_category':'invalid_answer'}); self.stopped=True
                    raise RuntimeError('private text')
                self.records.append({'input_tokens':5}); return 'a1'
        f=Fake(); journal=io.StringIO(); selected,error=ev.choose(f,ev.body_for(generate_form('A')[0]),journal,'baseline_A','x',False)
        self.assertEqual((selected,error),(1,None)); self.assertEqual(f.n,3)
        self.assertEqual(journal.getvalue().count('attempt_start'),3); self.assertNotIn('private text',journal.getvalue())

    def test_separate_tutored_phase_accepts_saved_baseline(self):
        def args(phase,baseline=None):
            return argparse.Namespace(live=False,max_calls=1200,max_tokens=2000000,max_cost=Decimal('3'),timeout=15,all=False,phase=phase,baseline_a=baseline,prefix='separate')
        with tempfile.TemporaryDirectory() as tmp, patch.object(ev,'__file__',str(Path(tmp)/'knowledge_eval.py')):
            a=ev.run(args('baseline_A')); paths=list((Path(tmp)/'runs').glob('*/results.json'))
            self.assertEqual(len(paths),1); b=ev.run(args('tutored_B',str(paths[0])))
            self.assertTrue(a['complete'] and b['complete']); self.assertEqual(len(b['rows']),100)
