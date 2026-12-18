# Configuration lineage

- Scientific parent: frozen V2-E3-Gripper / V2-MEM-01, parent commit `b4c19b5087d206094f67196fadecc0f52f2f4603`.
- GEN-01 arms: F0 official Fresh, V0 unmodified VLA-Cache, and V2 frozen E3 epoch 26 + gripper detector + adaptive layer cache.
- Four suites, 50 matched task/state scenarios per suite, three arms, 600 episodes total; seed 7; 10 settling steps; suite horizon specified in the frozen scenario manifest.
- MEM-02 is passive instrumentation plus sampled matched Fresh references; it does not change the selector or cache policy.
- Frozen E3 threshold 0.475; attention layer 15; relevance top-k 120; drift cutoff 0.05570436269044876.
- Task overlap is not zero: see `data_overlap_audit.json` (40 task identities; 16 overlap the E3 training manifest). Do not describe this as task-disjoint generalization.
