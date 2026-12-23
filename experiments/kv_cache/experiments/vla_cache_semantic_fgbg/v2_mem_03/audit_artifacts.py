#!/usr/bin/env python3
"""Inventory local MEM-03 source artifacts; no inference or source mutation."""
import argparse,csv,hashlib,json,subprocess
from collections import Counter
from pathlib import Path
import numpy as np

def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--gen',type=Path,required=True);p.add_argument('--mem02',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();g=a.gen; o=a.out;o.mkdir(parents=True,exist_ok=True)
 partition=o/'partition_manifest.json';part=json.loads(partition.read_text());tasks=part['tasks']; keycounts=Counter((x['suite'],x['partition']) for x in tasks); ids=[e for x in tasks for e in x['episode_ids']]
 checks=[{'name':str(p),'sha256':digest(p),'bytes':p.stat().st_size} for p in (g/'scenario_results.csv',g/'scenario_manifest.json',g/'data_overlap_audit.json',g/'experiment_configuration.json',g/'checkpoint_manifest.json',partition)]
 h={Path(x['name']).name:x['sha256'] for x in checks}; partition_checks={'scenario_results_sha256_match':h['scenario_results.csv']==part['source_scenario_sha256'],'overlap_sha256_match':h['data_overlap_audit.json']==part['source_overlap_sha256'],'unique_episodes':len(set(ids))==len(ids),'unique_tasks':len({(x['suite'],x['task_id']) for x in tasks})==len(tasks),'counts':{f'{s}/{p}':v for (s,p),v in sorted(keycounts.items())},'episode_count':len(ids)}
 c=Counter(); per_suite={};sample=None; reference_count=0
 for suite in sorted((g/'closed_loop').glob('libero_*')):
  v=suite/'V2-E3-Gripper'; n=0
  for ep in sorted((v/'episodes').glob('*.json')):
   d=json.loads(ep.read_text());c['episodes']+=1
   for row in d['decisions']:
    n+=1;s=row.get('schedule');code='complete_schedule' if isinstance(s,list) and len(s)==32 else ('initial_without_schedule' if row['policy_decision']==0 else 'later_without_schedule');c[code]+=1
    if code=='later_without_schedule':c['later_missing_full_refresh']+=bool(row.get('full_refresh_decision'));c['later_missing_fallback']+=bool(row.get('full_refresh_fallback'))
  files=list((v/'memory').glob('*/*.npz')); refs=list((v/'mem02_reference').glob('*.npz'));reference_count+=len(refs);per_suite[suite.name]={'episodes':len(list((v/'episodes').glob('*.json'))),'decision_records':n,'npz_count':len(files),'reference_npz_count':len(refs)}
  if sample is None and files:
   with np.load(files[0],allow_pickle=False) as z:sample={'path':str(files[0]),'fields':{k:{'shape':list(z[k].shape),'dtype':str(z[k].dtype)} for k in z.files},'note':'One representative NPZ inspected; does not establish every record schema or numerical correctness.'}
 derived=list((o/'derived').glob('*/*.npz'))
 result={'source_parent_commit':'ca137163972a2f09eaf6bd36233c6df89b2fd494','source_root':str(g),'mem02_root':str(a.mem02),'counts':dict(c),'suites':per_suite,'total_decision_npz':sum(x['npz_count'] for x in per_suite.values()),'total_reference_npz':reference_count,'derived_episode_files_present_at_audit':len(derived),'partition_validation':partition_checks,'source_checksums':checks,'sample_schema':sample,'checksum_scope':'SHA-256 computed for compact provenance files listed; raw NPZ corpus not individually hashed in this quick inventory. Previous artifact manifest is retained under GEN-01.','limits':['Counts do not prove schema or content integrity for all NPZ files.','A 32-entry recorded schedule does not alone establish baseline reconstruction.','Direct K/V comparisons apply to saved sampled reference decisions.']}
 (o/'ARTIFACT_PROVENANCE_INVENTORY.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps({'counts':result['counts'],'per_suite':per_suite,'partition_validation':partition_checks,'derived_count':len(derived)},indent=2))
if __name__=='__main__':main()
