"""Pure report aggregation tests; no data decoding, training, or TEST evidence."""
from scripts.report_mock_phase9 import rare_geometry_summary


def spatial(pixels,areas,width,height,edt):
    return dict(foreground_pixels=pixels,connected_components=len(areas),
        components=[dict(area=value) for value in areas],bbox_xywh=[0,0,width,height],
        inside_edt=dict(count=pixels,mean=edt),local_thickness_2edt=dict(count=pixels,mean=2*edt),
        raster_width_proxy=dict(count=pixels,mean=2*edt-1))


def test_report_geometry_pixel_weighted_not_image_mean():
    first=spatial(1,[1],2,3,1)
    second=spatial(3,[1,2],4,5,2)
    audit=dict(per_image=[dict(class_id=1,sizes={'256':dict(spatial=first),'512':dict(spatial=first)}),
        dict(class_id=1,sizes={'256':dict(spatial=second),'512':dict(spatial=second)})])
    row=rare_geometry_summary(audit)['rows'][0]
    assert row['images']==2 and row['total_connected_components']==3
    assert row['component_area']==dict(count=3,mean=4/3,median=1,minimum=1,maximum=2)
    assert row['image_bbox_width']['mean']==3 and row['image_bbox_height']['mean']==4
    assert row['foreground_pixel_weighted_means']['inside_edt']==1.75
    assert row['foreground_pixel_weighted_means']['local_thickness_2edt']==3.5


def test_report_geometry_empty_class_stays_null_not_fabricated():
    result=rare_geometry_summary(dict(per_image=[]))
    assert len(result['rows'])==4
    for row in result['rows']:
        assert row['images']==row['foreground_pixels']==row['total_connected_components']==0
        assert row['component_area']['mean'] is None
        assert row['foreground_pixel_weighted_means']['inside_edt'] is None
