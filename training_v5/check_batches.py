import copy,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'scaling_v2'))
from core import MemoryTransformer,PRESETS
from pipeline import train_batches as original
from batches import train_batches as revised
torch.set_num_threads(2);torch.manual_seed(23)
data=torch.load(ROOT/'data/mortal-v4-smoke.pt',weights_only=True)
lanes=[lane[:2] for g in data['games'][:1] for lane in g['trajectories'] if lane][:2]
a=MemoryTransformer(PRESETS['tiny']);b=copy.deepcopy(a)
oa=torch.optim.AdamW(a.parameters(),lr=1e-4);ob=torch.optim.AdamW(b.parameters(),lr=1e-4)
x=original(a,lanes,'cpu',2,2,oa,amp=False)
y=revised(b,lanes,'cpu',2,2,ob,amp=False)
for k in x:assert abs(x[k]-y[k])<1e-6,(k,x[k],y[k])
for k,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[k],rtol=0,atol=0)
assert y['policy_nll']>=0
print(json.dumps(dict(original_metrics_unchanged=True,optimizer_update_identical=True,new_metrics={k:y[k] for k in ('policy_nll','choice_discard_accuracy','choice_discard_nll','choice_discard_n')})))
