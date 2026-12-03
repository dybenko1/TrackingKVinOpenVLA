#!/usr/bin/env python3
"""One-state simulator replay test for the official salad-dressing alias task."""
import glob, h5py, json, sys
import numpy as np
from pathlib import Path
SRC=Path(__file__).resolve().parent
ROOT=SRC.parents[4]
sys.path[:0]=[str(SRC),str(ROOT),'/opt/openvla']
from prepare import helper_load, prepare_replay_env, canonical_instance_names, direct_mapping_audit

def main():
    task_plan=json.loads((ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_libero_expanded/dataset_plan_preflight.json').read_text())
    task_row=next(r for r in task_plan['training_tasks'] if 'stack_the_left_bowl' in r[1])
    path=Path(glob.glob('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded/hdf5/libero_90/*stack_the_left_bowl*_demo.hdf5')[0])
    task={'suite':task_row[0],'file_name':task_row[1],'task_id':task_row[2]}
    with h5py.File(path,'r') as f:
        demo='demo_0';group=f[f'data/{demo}'];state=group['states'][1];source=group['obs/agentview_rgb'][0];xml=group.attrs['model_file'];xml=xml.decode() if isinstance(xml,bytes) else xml
    helper=helper_load();env,environment_names,mode=prepare_replay_env(helper,task,xml);names=canonical_instance_names(env,environment_names,task)
    try:
        assert len(state)==len(env.env.sim.get_state().flatten()),(len(state),len(env.env.sim.get_state().flatten()))
        env.env.sim.set_state_from_flattened(state);env.env.sim.forward();env.check_success();env.env._post_process();env.env._update_observables(force=True);obs=env.env._get_observations()
        assert obs['agentview_image'].shape==(224,224,3)
        seg=obs['agentview_segmentation_instance'].squeeze(-1).copy();rgb=obs['agentview_image'].copy()
        assert seg.shape==(224,224)
        audit=direct_mapping_audit(env,{'agentview_image':rgb,'agentview_segmentation_instance':seg[...,None]},environment_names,224)
        assert audit['rgb_direct_render_aligned'] is True
        assert audit['rendered_label_convention']=='instance_order_index + 1; 0 background'
        from PIL import Image
        source224=np.asarray(Image.fromarray(source).resize((224,224),Image.Resampling.BICUBIC))
        rgb_mae=float(np.abs(source224.astype(np.float32)-rgb.astype(np.float32)).mean())
        conv=1
        from robosuite import macros
        from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING
        conv=IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]
        raw=env.env.sim.render(camera_name='agentview',width=128,height=128,depth=False);raw=raw[0] if isinstance(raw,tuple) else raw
        direct128=np.asarray(raw)[::conv]
        rgb_mae_128=float(np.abs(direct128.astype(np.float32)-source.astype(np.float32)).mean())
        assert rgb_mae_128<=4.0, f'official observation[0]/state[1] alignment MAE too high: {rgb_mae_128:.3f}/255'
        assert len(names)==len(environment_names) and len(set(names))==len(names)
        assert names[environment_names.index('salad_dressing_1')]=='new_salad_dressing_1'
        print(json.dumps({'task_id':task['task_id'],'demo':demo,'mode':mode,'state_width':len(state),'instance_count':len(names),'canonical_alias':'salad_dressing_1 -> new_salad_dressing_1','observation_index':0,'simulator_state_index':1,'state_observation_alignment':'observation_t_to_state_t_plus_1','direct_rgb_audit':audit,'direct_128_hdf5_rgb_mae':rgb_mae_128,'hdf5_rgb_bicubic_224_mae_diagnostic_only':rgb_mae,'label_convention':audit['rendered_label_convention'],'canonical_names':names},sort_keys=True))
    finally:
        env.close();temp_dir=getattr(env,'_e3_temp_bddl_dir',None)
        if temp_dir is not None:temp_dir.cleanup()
if __name__=='__main__':main()
