import tempfile,unittest
from pathlib import Path
import torch
from protocol import (quantize_difference,apply_delta,reduce_updates,weight_hash,
    publish_payload,load_payload,validate_update,PROTOCOL)

class Tests(unittest.TestCase):
 def test_q8_and_weighted_mean(self):
  base={'w':torch.zeros(2)}
  p=quantize_difference({'w':torch.tensor([1.,3.])},base);p['samples']=1
  q=quantize_difference({'w':torch.tensor([3.,5.])},base);q['samples']=3
  merged,h=reduce_updates(base,[p,q]);out=apply_delta(base,merged)
  torch.testing.assert_close(out['w'],torch.tensor([2.5,4.5]),atol=.04,rtol=0)
  self.assertEqual(h,weight_hash(out));self.assertEqual(merged['q']['w'].dtype,torch.int8)
 def test_zero_delta_and_shape_guard(self):
  base={'w':torch.ones(3)};p=quantize_difference(base,base)
  self.assertTrue(torch.equal(apply_delta(base,p)['w'],base['w']))
  p['q']['w']=torch.ones(2,dtype=torch.int8)
  with self.assertRaises(ValueError):apply_delta(base,p)
 def test_stale_run_round_and_base(self):
  cfg={'run_id':'a'};m=dict(protocol=PROTOCOL,run_id='a',round=0,base_hash='hash',worker=0,samples=8)
  validate_update(m,cfg,0,'hash',0)
  for key,value in [('run_id','b'),('round',1),('base_hash','bad'),('worker',1)]:
   bad=dict(m);bad[key]=value
   with self.assertRaises(ValueError):validate_update(bad,cfg,0,'hash',0)
 def test_corruption_is_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   m=publish_payload(d,'test',{'x':torch.ones(2)})
   self.assertTrue(torch.equal(load_payload(d,m)['x'],torch.ones(2)))
   with (Path(d)/m['file']).open('ab') as f:f.write(b'corrupt')
   with self.assertRaises(ValueError):load_payload(d,m,timeout=.02)
if __name__=='__main__':unittest.main(verbosity=2)
