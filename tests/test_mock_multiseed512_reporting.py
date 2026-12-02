"""Post-launch pure report math tests, not training or model-quality evidence."""
from scripts.report_mock_phase10 import trajectory,table_rows
from backend.app.ai.mock_multiseed512 import statistics


def history(values):
    return [dict(epoch=i,validation=dict(metrics=dict(per_class={
        'broken_or_loose_yarn':dict(tp=y),'foreign_fiber':dict(tp=f)},
        collapse=dict(gt_present_classes_dice_gt0=8 if y and f else 6)))) for i,(y,f) in enumerate(values)]


def test_trajectory_does_not_label_initial_zeros_as_recollapse():
    result=trajectory(history([(0,0),(0,0),(1,0),(0,0),(2,0)]))
    yarn=result['rare_classes']['broken_or_loose_yarn'];foreign=result['rare_classes']['foreign_fiber']
    assert yarn['first_epoch_with_tp']==2 and yarn['zero_tp_after_first_recovery']==[3]
    assert yarn['epochs_with_tp']==2
    assert foreign['never_recovered'] and foreign['zero_tp_after_first_recovery']==[]


def test_report_stats_keeps_individual_null_and_defined_denominator():
    row=table_rows(statistics([None,2.,4.]))
    assert len(row)==8 and row[0]=='null' and row[-1]=='2'
    assert row[3]=='3.000000000' and row[4]=='1.000000000'
