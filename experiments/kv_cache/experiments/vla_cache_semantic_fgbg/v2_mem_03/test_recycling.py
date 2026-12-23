import unittest
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from analyze_recycling import simulate_rows, should_refresh_statistics

class RecyclingInvariantTests(unittest.TestCase):
 def test_runtime_float32_boundary(self):
  schedule=np.zeros(32,dtype=np.float32);schedule[2]=.5;schedule[6]=np.float32(.939393937587738);schedule[9]=.8;schedule[11]=.7
  mask=simulate_rows(np.arange(99),schedule)
  self.assertEqual(int((~mask[6]).sum()),93)
  self.assertEqual(int((~mask[31]).sum()),93)
 def test_prefix_nested_and_dense_earliest_layers(self):
  schedule=np.zeros(32,dtype=np.float32);schedule[[2,6,9,11]]=[.2,.7,.3,.9]
  mask=simulate_rows(np.arange(100),schedule)
  self.assertTrue(mask[:2].all())
  self.assertEqual([int((~mask[i]).sum()) for i in (2,6,9,11)],[20,70,70,90])
  self.assertTrue(all(np.all(mask[i] | ~mask[i+1]) for i in range(31)))
 def test_interval_two_respects_previous_decision_attention(self):
  # Saved consumed top masks correspond to attention captured one decision earlier.
  # First selective decision uses D1; second still uses D1; third can use D3.
  interval=2;has=False;age=0;source=None;used=[]
  for decision,consumed_source in ((2,1),(3,2),(4,3),(5,4)):
   if should_refresh_statistics(has,age,interval):
    source=consumed_source;has=True;age=0
   used.append((decision,source))
   age+=1
  self.assertEqual(used,[(2,1),(3,1),(4,3),(5,3)])
 def test_interval_one_consumes_each_current_recorded_ranking(self):
  has=False;age=0;source=None;used=[]
  for decision,consumed_source in ((2,1),(3,2),(4,3)):
   if should_refresh_statistics(has,age,1):source=consumed_source;has=True;age=0
   used.append(source);age+=1
  self.assertEqual(used,[1,2,3])
if __name__=='__main__':unittest.main()
