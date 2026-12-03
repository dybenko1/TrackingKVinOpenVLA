#!/usr/bin/env python3
"""CPU regression test for pixel-first fractional union across semantic roles."""
from __future__ import annotations
import importlib.util, sys
from pathlib import Path
import numpy as np

SRC=Path(__file__).resolve().parent
sys.path.insert(0,str(SRC))
spec=importlib.util.spec_from_file_location('e3_prepare_test',SRC/'prepare.py')
prepare=importlib.util.module_from_spec(spec);sys.modules[spec.name]=prepare;spec.loader.exec_module(prepare)
helper=prepare.helper_load()

class Roles:
    @staticmethod
    def bddl_instance_roles(names, _):
        return {'cup_1':'manipulated_objects','tray_1':'task_relevant_fixtures'}

labels=np.zeros((224,224),np.int32)
# Two different semantic roles occupy opposite halves of the same 14x14 patch.
labels[0:14,0:7]=1
labels[0:14,7:14]=2
names=['cup_1','tray_1']
role_info={'objects_by_type':{'cup':['cup_1']},'fixtures_by_type':{'tray':['tray_1']},
           'object_ids':['cup_1'],'fixture_ids':['tray_1'],
           'role_instance_names':{'manipulated_objects':['cup_1'],'destination_objects':[],
             'task_relevant_fixtures':['tray_1'],'task_relevant_objects':[]}}
geometry={'resize_size':[224,224],'resize_interpolation':3,'crop_size':(224,224),
          'letterbox':False,'letterbox_fill':None,'resize_strategy':'resize-naive',
          'processor_type':'PrismaticImageProcessor'}
legacy=helper.grid_masks(labels,names,role_info,geometry)[2]
out=prepare.build_pixel_targets(Roles(),labels,names,role_info,[],geometry,legacy)
assert abs(float(out['task_fg'][0])-1.0)<1e-6
assert abs(float(legacy[0,0])-.5)<1e-6
assert out['audit']['mixed_instance_patch_count']==1
assert abs(out['audit']['expected_cross_role_pooling_underestimate_patch_equivalents']-.5)<1e-6
assert out['audit']['pixel_union_vs_independent_role_sum_patch_mae']<1e-6
assert out['audit']['legacy_rolewise_oracle_patch_mae']<1e-6
print('Pixel-first union test passed; legacy rolewise max undercount correctly explained.')
