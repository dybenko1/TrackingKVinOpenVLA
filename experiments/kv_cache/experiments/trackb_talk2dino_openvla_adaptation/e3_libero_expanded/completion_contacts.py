"""Audit gripper contact on the exact recorded state, independently of patches."""
from collections import Counter,defaultdict
import csv
import json
import os

import h5py
import numpy as np

import prepare
import train
from completion_metrics import OUT,Targets,csv_write,scores


def near_grid(footprint, other):
    padded=np.pad(np.asarray(footprint).reshape(16,16),1)
    expanded=np.logical_or.reduce([padded[y:y+16,x:x+16] for y in range(3) for x in range(3)])
    return bool((expanded.reshape(256)&other).any())


def main():
    os.environ.setdefault('LIBERO_CACHE_DIR','/opt/openvla/cache/libero')
    os.environ.setdefault('NUMBA_CACHE_DIR','/tmp/numba-cache-e3-completion')
    os.makedirs(os.environ['NUMBA_CACHE_DIR'],exist_ok=True)
    helper=prepare.helper_load()
    manifest=json.loads((train.CACHE/'dataset_manifest.json').read_text())
    tasks={x['task_id']:x for x in manifest['task_disjoint_final_task_assignments']}
    arrays=train.load_arrays()
    refs=scores('epoch26','task_disjoint')
    indices=refs['indices']
    target=Targets(arrays,indices)
    records=manifest['records']
    entries=defaultdict(list)
    for b,j in zip(target.instance_rows,target.instance_cols):
        if target.instance_roles[b,j] not in (0,1):continue
        rec=records[int(indices[b])]
        instance=next(x for x in rec['instance_annotations'] if x['instance_index']==j)
        entries[rec['task_id'],rec['demo']].append((b,j,rec,instance))
    cache=train.CACHE/'completion'
    results={}
    hashes_checked=set()
    for (task_id,demo),items in sorted(entries.items()):
        key=prepare.slug(task_id)+'_'+demo
        fragment=cache/f'contacts_{key}.json'
        if fragment.exists():
            results.update(json.loads(fragment.read_text()))
            continue
        task=tasks[task_id]
        if task_id not in hashes_checked:
            if train.sha(task['hdf5_path'])!=task['hdf5_sha256']:
                raise ValueError(f'Recorded state archive checksum changed for {task_id}')
            hashes_checked.add(task_id)
        with h5py.File(task['hdf5_path'],'r') as f:
            g=f[f'data/{demo}']
            xml=g.attrs['model_file']
            states=np.asarray(g['states'],np.float64)
        if isinstance(xml,bytes):xml=xml.decode()
        env,names,_=prepare.prepare_replay_env(helper,task,xml)
        section={}
        try:
            canon=prepare.canonical_instance_names(env,names,task)
            aliases=dict(zip(names,canon))
            sim=env.env.sim
            mapping={int(k):aliases.get(v,v) for k,v in env.env.model.geom_ids_to_instances.items()}
            grippers={k for k,v in mapping.items() if 'gripper' in v.lower()}
            if not grippers:raise RuntimeError(f'Missing gripper geometry in {task_id} / {demo}')
            by_frame=defaultdict(list)
            for row in items:by_frame[row[2]['simulator_state_index']].append(row)
            for state,frame in sorted(by_frame.items()):
                assert 0<=state<len(states)
                sim.set_state_from_flattened(states[state])
                sim.forward()
                touching=set()
                for i in range(sim.data.ncon):
                    con=sim.data.contact[i]
                    if float(con.dist)>0:continue
                    a,b=int(con.geom1),int(con.geom2)
                    if a in grippers and b in mapping:touching.add(mapping[b])
                    if b in grippers and a in mapping:touching.add(mapping[a])
                for b,j,rec,ins in frame:
                    assert rec['frame_index']+1==state
                    inst=ins['canonical_instance_id']
                    other=target.instances[b]>0
                    same_class=[k['instance_index'] for k in rec['instance_annotations']
                        if k.get('instance_index') is not None and k['instance_index']!=j and
                           k['canonical_object_type']==ins['canonical_object_type'] and
                           k['visibility_status']=='visible']
                    neighbor=any(near_grid(other[j],other[k]) for k in same_class)
                    section[f"{rec['uid']}|{j}"]=dict(contact=inst in touching if inst in mapping.values() else None,
                          similar_neighbor=neighbor,state_index=int(state),canonical_instance=inst)
        finally:
            env.close()
        train.atomic_json(fragment,section)
        results.update(section)
        print(f'[CONTACT] {task_id} / {demo}: {len(section)} valid role instances',flush=True)
    assert len(results)==sum(len(items) for items in entries.values())
    fail_file=OUT/'failure_analysis.csv'
    with fail_file.open() as stream:fail=list(csv.DictReader(stream))
    for item in fail:
        evidence=results[item['uid']+'|'+item['instance_index']]
        item['simulator_gripper_contact']=evidence['contact']
        item['similar_visible_neighbor_within_one_patch']=evidence['similar_neighbor']
        item['simulator_state_index_verified']=evidence['state_index']
    csv_write(fail_file,fail)
    notes=OUT/'failure_analysis_report.md'
    original=notes.read_text().split('\n## Recorded-state contact\n')[0].rstrip()
    notes.write_text(original+'\n\n## Recorded-state contact\n\n'+
        f'Checked {len(results)} visible manipulated/destination instances across {len(entries)} recorded demonstrations. '+
        'Physical contact uses nonpositive distance in the MuJoCo contact list at the paired state. '+
        'The table also stratifies similar visible neighbors by one native patch of proximity.\n')
    strat=defaultdict(Counter)
    with (OUT/'object_size_stratified_metrics.csv').open() as stream:
        old=list(csv.DictReader(stream))
    lookup={item['uid']+'|'+item['instance_index']:item for item in fail}
    for b,j in zip(target.instance_rows,target.instance_cols):
        role=int(target.instance_roles[b,j])
        if role not in (0,1):continue
        key=f"{records[int(indices[b])]['uid']}|{j}"
        evidence=results[key]
        for model in ('e2','epoch26'):
            for dimension,flag in [('simulator_gripper_contact',evidence['contact']),
                                  ('similar_visible_neighbor_within_one_patch',evidence['similar_neighbor'])]:
                bucket=strat[(model,train.ROLE_NAMES[role],dimension,str(flag))]
                item=lookup.get(key,{})
                bucket.update(n=1,own_misses=int(item.get(model+'_own_recall')=='0.0'),
                              union_misses=int(item.get(model+'_union_recall')=='0.0'),
                              unmatched=int(int(target.instance_query[b,j])<0))
    extra=[dict(model=k[0],role=k[1],dimension=k[2],stratum=k[3],**v) for k,v in sorted(strat.items())]
    csv_write(OUT/'object_size_stratified_metrics.csv',[r for r in old if r['dimension'] not in
              ('simulator_gripper_contact','similar_visible_neighbor_within_one_patch')]+extra)
    train.atomic_json(OUT/'contact_validation.json',dict(status='passed',instances=len(results),demonstrations=len(entries),
               missing_contact_mapping=sum(r['contact'] is None for r in results.values()),
               method='Recorded XML and exact observation t to state t+1. MuJoCo forward computes contacts; geometry distance must be nonpositive. No rendering, environment step, action, or policy call.'))


if __name__=='__main__':main()
