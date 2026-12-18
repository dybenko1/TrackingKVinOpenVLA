import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from analyze_mem02_temporal import TAU, analyze, load_dataset


class Mem02TemporalTest(unittest.TestCase):
    def setUp(self):
        self.tmp=Path(tempfile.mkdtemp());self.mem=self.tmp/"memory"/"V2-E3-Gripper"/"libero_spatial"/"4_0"
        self.ep=self.tmp/"episodes"/"libero_spatial";self.mem.mkdir(parents=True);self.ep.mkdir(parents=True)
        rng=np.random.default_rng(42);self.features=rng.normal(size=(256,1024)).astype(np.float16)
        self.decisions=[];source_step=np.zeros((32,256),np.int32)
        for step in range(3):
            grip=np.zeros(256,bool);grip[:4]=1
            fg=np.zeros(256,bool);fg[4:20]=1
            bgc=~(grip|fg);taskrel=np.zeros(256,bool);taskrel[20:32]=step>0
            reusable=bgc&~taskrel
            full=step==0
            cats=np.full(256,255 if full else 3,np.uint8);cats[fg]=1;cats[grip]=0
            if not full:cats[taskrel]=2
            processed=np.ones((32,256),bool) if full else np.broadcast_to((~reusable)[None,:],(32,256)).copy()
            age_before=np.full((32,256),-1,np.int32) if step==0 else step-source_step
            if processed.any():source_step[processed]=step
            age_after=np.broadcast_to(step-source_step,(32,256)).copy()
            feat=self.features.copy()
            if step==2:feat[:,0:16] += .25
            np.savez_compressed(self.mem/f"{step:04}.npz",features=feat,scores=np.zeros((4,256),np.float32),categories=cats,
                foreground=fg,gripper=grip,background_candidates=bgc,task_relevant_background=taskrel,
                selector_reusable=reusable,processed_by_layer=processed,age_before=age_before,age_after=age_after,
                consecutive_cosine_distance=np.zeros(256,np.float32),source_relative_cosine_distance=np.zeros((32,256),np.float32))
            self.decisions.append({"policy_decision":step,"full_refresh_decision":full,"full_refresh_fallback":False})
        (self.ep/"4_0.json").write_text(json.dumps({"suite":"libero_spatial","task_id":4,"initial_state_id":0,"decisions":self.decisions}))

    def test_load_and_analyze(self):
        records,warnings,available=load_dataset(self.tmp/"memory",self.tmp/"episodes")
        self.assertEqual(len(records),3);self.assertFalse(warnings)
        self.assertEqual(records[1]["age_before"][0,0],0)
        self.assertEqual(records[1]["age_after"][0,0],0)
        out=self.tmp/"out";summary=analyze(records,out,warnings,available)
        self.assertEqual(summary["tau_frozen"],TAU)
        self.assertEqual(summary["action_deviation_analysis"], "reported separately in mem02e_action_deviations.csv")
        self.assertTrue((out/"mem02a_update_frequency.csv").exists())
        self.assertTrue((out/"mem02g_semantic_transitions.csv").exists())
        with (out/"mem02d_e_f_reference_analysis.json").open() as f:
            self.assertIn("analyze_mem02_references.py", json.load(f)["available"])


if __name__=="__main__":unittest.main()
