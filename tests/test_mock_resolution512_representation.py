"""Post-test development diagnostic definitions; no trained model or canonical TEST inference."""
import numpy as np
from scripts.compare_mock_phase9_representation import compute_native
from scripts.analyze_mock_resolution512 import representation_stats


def test_same512_groups_and_statistics_reproduce_frozen_definition():
    y=np.zeros((512,512),np.int64);y[100:104,200]=1;valid=np.ones_like(y,bool)
    f=np.zeros((16,512,512),np.float32);f[:,y==1]=2
    z=np.zeros((9,512,512),np.float32);z[1,y==1]=1
    original=representation_stats(f,z,y,valid,1);paired=compute_native(f,z,y,valid,1)
    assert original['groups']==paired['groups'] and original['comparisons']==paired['comparisons']


def test_native256_baseline_is_not_upsampled_or_reclassified():
    y=np.zeros((256,256),np.int64);y[60:63,100]=3;v=np.ones_like(y,bool)
    f=np.zeros((16,256,256),np.float32);f[:,y==3]=2
    z=np.zeros((9,256,256),np.float32);z[3,y==3]=3
    result=compute_native(f,z,y,v,3)
    assert result['groups']['gt_foreground']['available_pixels']==3
    assert result['comparisons']['gt_foreground_vs_general_background']['centroid_distance']==8
    assert result['groups']['gt_foreground']['correct_vs_background_raw_margin']['mean']==3
