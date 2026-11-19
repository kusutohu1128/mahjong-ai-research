import unittest
from collections import Counter
from mahjong.shanten import Shanten
from jev_agent.evidence import KINDS, INDEX, counts, normalize, dora_next
from jev_agent.knowledge_exam import DOMAINS, generate_form

class KnowledgeExamTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.forms=[generate_form('A'),generate_form('B')]

    def test_shape_balance_reproducibility_and_distinct_questions(self):
        allq=sum(self.forms,[])
        self.assertEqual(len(allq),200)
        self.assertEqual(len({q['prompt'] for q in allq}),200)
        self.assertEqual(len({q['id'] for q in allq}),200)
        for form,qs in zip('AB',self.forms):
            self.assertEqual(qs,generate_form(form))
            self.assertEqual(Counter(q['domain'] for q in qs),{d:20 for d in DOMAINS})
            for domain in DOMAINS:
                self.assertEqual(Counter(q['answer_index'] for q in qs if q['domain']==domain),{0:5,1:5,2:5,3:5})
            for q in qs:
                self.assertEqual(len(q['choices']),4)
                self.assertEqual(len(set(q['choices'])),4)
                self.assertIn(q['tier'],('fact','board_reading','integration'))
                self.assertTrue(q['oracle_description'])

    def test_tile_oracle(self):
        for q in sum(self.forms,[]):
            if q['domain']!='tile_dora': continue
            f=q['oracle_facts']; case=f['case']; choice=q['choices'][q['answer_index']]
            if case=='successor': self.assertEqual(choice,dora_next(f['indicator']))
            elif case=='red_count':
                self.assertLessEqual(max(counts(f['hand'])),4)
                self.assertEqual(int(choice),sum(normalize(x)==dora_next(f['indicator']) for x in f['hand'])+sum(x.endswith('r') for x in f['hand']))
            elif case=='copies': self.assertEqual(choice,'4')
            elif case=='red_kind': self.assertEqual(choice,normalize(f['kind']))
            else: self.fail(case)

    def test_public_and_multi_predicates(self):
        red_examples=0
        for q in sum(self.forms,[]):
            f=q['oracle_facts']; domain=q['domain']
            if domain=='public_safety':
                river={normalize(t) for t in f['target_discards']}
                winners=[i for i,x in enumerate(q['choices']) if normalize(x) in river]
                self.assertEqual(winners,[q['answer_index']])
                red_examples+=sum(x.endswith('r') for x in f['target_discards'])
            if domain=='multi_constraint':
                a={normalize(x) for x in f['a_discards']}; b={normalize(x) for x in f['b_discards']}
                dora=dora_next(f['indicator']); case=f['case']
                allowed=[(i,x) for i,x in enumerate(q['choices']) if normalize(x) in a&b]
                if case=='safe_max_dora':
                    score=lambda x: int(normalize(x)==dora)+int(x.endswith('r'))
                    best=max(score(x) for _,x in allowed); winners=[i for i,x in allowed if score(x)==best]
                else: winners=[i for i,x in allowed if (normalize(x)==dora)==(case=='safe_dora')]
                self.assertEqual(winners,[q['answer_index']])
        self.assertGreaterEqual(red_examples,2)

    def test_shanten_and_ukeire_recomputed(self):
        calculator=Shanten()
        for q in sum(self.forms,[]):
            if q['domain']!='shanten_efficiency': continue
            f=q['oracle_facts']; own=counts(f['hand']); self.assertEqual(sum(own),14)
            self.assertTrue(all(0<=n<=4 for n in own))
            metrics={}
            for tile in f['candidates']:
                c=own.copy(); self.assertGreater(c[INDEX[tile]],0); c[INDEX[tile]]-=1
                s=calculator.calculate_shanten(c); ukeire=0
                for i in range(34):
                    if own[i]<4:
                        c[i]+=1
                        if calculator.calculate_shanten(c)<s: ukeire+=4-own[i]
                        c[i]-=1
                metrics[tile]=(s,ukeire)
            answer=q['choices'][q['answer_index']]
            if f['mode']==0: self.assertEqual(int(answer),metrics[f['candidates'][0]][0])
            elif f['mode']==1:
                m=min(x[0] for x in metrics.values()); self.assertEqual([k for k,v in metrics.items() if v[0]==m],[answer])
            else:
                m=min(x[0] for x in metrics.values()); best=max(v[1] for v in metrics.values() if v[0]==m)
                self.assertEqual([k for k,v in metrics.items() if v==(m,best)],[answer])

    def test_yaku_correct_options(self):
        for q in sum(self.forms,[]):
            if q['domain']!='yaku_legality': continue
            f=q['oracle_facts']; answer=q['choices'][q['answer_index']]; case=f['case']
            if case=='guest':
                self.assertEqual(answer,f['guest']); self.assertNotIn(answer,(f['seat'],f['round']))
            elif case=='dragon': self.assertEqual(answer,'triplet '+f['dragon'])
            elif case=='tanyao': self.assertEqual(answer,f['terminal']); self.assertTrue(answer in 'ESWNPFC' or answer[0] in '19')
            elif case=='open_no_yaku': self.assertEqual(answer,'It cannot win on dora alone')
            elif case=='closed_required': self.assertEqual(answer,f['target'])
            else: self.fail(case)

if __name__=='__main__': unittest.main()
