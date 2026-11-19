"""Integration invariants: hidden information, recurrence, ordering and replay."""
import copy
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from riichienv import RiichiEnv
from core import (Config, MemoryTransformer, EventAgent, public_event,
                  event_token, observation_arrays, EVENTS)
from pipeline import hidden_labels, train_batches


class Invariants(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5);torch.set_num_threads(2)
        self.model=MemoryTransformer(Config(width=48,heads=4,event_layers=1,board_layers=1,memory_slots=3)).eval()
        self.env=RiichiEnv(seed=9);self.obs=self.env.reset(seed=9)[0]

    def agent(self):
        a=EventAgent(self.model,0)
        for eid,event in enumerate(self.env.mjai_log):a.on_event(event,eid)
        return a

    def test_hidden_input_invariance(self):
        a=event_token(dict(type='tsumo',actor=1,pai='1m'),0)
        b=event_token(dict(type='tsumo',actor=1,pai='9s'),0)
        self.assertEqual(a,b)
        e=copy.deepcopy(self.env.mjai_log[1]);e['tehais'][1]=['C']*13
        self.assertEqual(event_token(e,0),event_token(self.env.mjai_log[1],0))
        self.assertNotIn('tehais',public_event(e,0))
        before=observation_arrays(self.obs)
        hands=self.env.hands;hands[1],hands[2]=hands[2],hands[1];self.env.hands=hands
        after=observation_arrays(self.env.get_observations([0])[0])
        for x,y in zip(before,after):np.testing.assert_array_equal(x,y)

    def test_snapshot_legality_and_stale_rejection(self):
        a=self.agent();state=a.snapshot();action,t=a.act(self.obs,a.event_id)
        a.restore(state);action2,t2=a.act(self.obs,a.event_id)
        self.assertEqual(action.encode(),action2.encode())
        self.assertEqual(t['candidates'],t2['candidates'])
        self.assertEqual(t['opponents'],t2['opponents'])
        self.assertIn(action.encode(),[x.encode() for x in self.obs.legal_actions()])
        with self.assertRaises(ValueError):a.act(self.obs,a.event_id-1)
        with self.assertRaises(ValueError):a.on_event(dict(type='reach',actor=1),a.event_id)

    def test_event_changes_memory_reset_and_padding(self):
        a=self.agent();before=a.memory.clone()
        eid=a.event_id+1;a.on_event(dict(type='reach',actor=1),eid)
        self.assertFalse(torch.equal(before,a.memory))
        with torch.inference_mode():
            pad=torch.zeros(1,9,dtype=torch.long)
            self.assertTrue(torch.equal(a.memory,self.model.update(a.memory,pad)))
            reset=torch.tensor([event_token(dict(type='start_kyoku'),0)])
            x=self.model.update(before,reset);y=self.model.update(a.memory,reset)
            torch.testing.assert_close(x,y,rtol=0,atol=0)

    def test_exact_visible_counter_for_called_tile(self):
        # One physical tile is visible in both a river and a called meld: count once.
        class Obs:
            player_id=0
            hand=[0,4];hands=[[0,4],[],[],[]];dora_indicators=[16]
            discards=[[8],[],[],[]]
            melds=[[],[SimpleNamespace(tiles=[8,9,10])],[],[]]
            def encode(self):return np.zeros((74,34),np.float32).tobytes()
            def legal_actions(self):return []
        _,_,unseen=observation_arrays(Obs())
        self.assertEqual(unseen[2],.25)
        self.assertEqual(unseen[0],.75)

    def test_label_wait_and_recurrent_gradient(self):
        # 1112223334445m is structurally tenpai, including a 5m completion.
        hand=[0,1,2,4,5,6,8,9,10,12,13,14,16]
        labels=hidden_labels(SimpleNamespace(hands=[hand,hand,hand,hand]),0)
        self.assertTrue(labels['valid'].all())
        self.assertEqual(labels['tenpai'][0].item(),1)
        self.assertEqual(labels['waits'][0,4].item(),1)
        m=self.model;m.train();memory=m.empty_memory()
        for event in [dict(type='start_kyoku'),dict(type='dahai',actor=1,pai='3p',tsumogiri=False)]:
            memory=m.update(memory,torch.tensor([event_token(event,0)]))
        x,mask,unseen=observation_arrays(self.obs)
        out=m.decide(memory,torch.tensor(x[None]),torch.tensor(mask[None]),torch.tensor(unseen[None]))
        out['logits'][0,mask].sum().backward()
        self.assertGreater(float(m.event_emb[0].weight.grad.abs().sum()),0)
        self.assertGreater(float(m.initial_memory.grad.abs().sum()),0)


if __name__=='__main__':unittest.main(verbosity=2)
