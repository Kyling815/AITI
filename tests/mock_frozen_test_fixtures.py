"""40 temporary software images/masks, never canonical Mock TEST pixels."""
from pathlib import Path
import numpy as np
from PIL import Image
from backend.app.ai.mock_frozen_test import FrozenMockTestSource,SPLIT_SHA
from backend.app.core.mock_segmentation_data import MockSegmentationTaxonomy
from backend.app.core.segmentation_data import SegmentationSample
from backend.app.services.mock_dataset_audit import CLASSES,sha_file


def fixture_source(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    source=object.__new__(FrozenMockTestSource)
    source.root=root;source.taxonomy=MockSegmentationTaxonomy();source.split_sha256=SPLIT_SHA
    records=[];assignments={}
    for i in range(40):
        sid=f'software_fixture_{i:03}';label=i%9
        image=np.random.default_rng(i).integers(0,256,(20,30,3),dtype=np.uint8)
        image_path=root/(sid+'.png');Image.fromarray(image).save(image_path)
        mask_path=root/(sid+'_mask.png');mask=np.zeros((20,30),np.uint8)
        if label:mask[6:10,8:14]=255;Image.fromarray(mask).save(mask_path)
        sample=SegmentationSample(sample_id=sid,fabric_id='software_fixture',
            image_path=image_path.name,image_sha256=sha_file(image_path),
            mask_path=mask_path.name if label else None,mask_sha256=sha_file(mask_path) if label else None,
            label='defect' if label else 'normal',defect_classes=(CLASSES[label],) if label else (),
            mask_encoding='binary_255' if label else 'class_ids',binary_class_name=CLASSES[label] if label else None,
            mask_coordinates='raw_image',origin='synthetic',annotation_source='synthetic_fixture',
            source_id=sid,source_sha256=sha_file(image_path),split='test')
        records.append((sample,image_path.name));assignments[sid]='test'
    source.records=tuple(records);source.allowed={s.sample_id:(s,p) for s,p in records}
    source.split={'assignments':assignments}
    source.check_metadata=lambda:None  # Only fixture metadata, not the canonical adapter.
    return source
