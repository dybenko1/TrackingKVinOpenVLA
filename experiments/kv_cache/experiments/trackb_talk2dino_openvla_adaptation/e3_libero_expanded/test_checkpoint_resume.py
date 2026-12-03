#!/usr/bin/env python3
"""Bounded CPU checkpoint/resume determinism check for the optimizer state."""
import tempfile
import torch

torch.manual_seed(123)
x=torch.randn(8,4); y=torch.randn(8,2)
def model(): return torch.nn.Linear(4,2)
def step(m,opt):
 opt.zero_grad(); loss=(m(x)-y).square().mean();loss.backward();opt.step();return float(loss)
torch.manual_seed(789);full=model();of=torch.optim.AdamW(full.parameters(),lr=1e-3)
step(full,of);step(full,of);expected={k:v.detach().clone() for k,v in full.state_dict().items()}
torch.manual_seed(789);resumed=model();orr=torch.optim.AdamW(resumed.parameters(),lr=1e-3);step(resumed,orr)
with tempfile.NamedTemporaryFile(suffix='.pt') as f:
 torch.save({'model':resumed.state_dict(),'optimizer':orr.state_dict(),'rng':torch.get_rng_state()},f.name)
 payload=torch.load(f.name,map_location='cpu',weights_only=False);resumed.load_state_dict(payload['model']);orr.load_state_dict(payload['optimizer']);torch.set_rng_state(payload['rng']);step(resumed,orr)
assert all(torch.equal(v,expected[k]) for k,v in resumed.state_dict().items())
print('Checkpoint/resume deterministic equivalence passed')
