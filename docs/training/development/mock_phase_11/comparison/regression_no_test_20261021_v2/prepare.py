"""Metadata-only strict regression policy. Never open/hash canonical TEST payloads."""
import csv
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shutil

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[5]


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def write_new(path,value):
    with path.open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')


def prepare():
    if (HERE/'policy.json').exists():raise FileExistsError('Do not overwrite an existing policy/run')
    mock=ROOT/'Data/Mock_Data';manifest=mock/'metadata/mock_supervised_manifest_v1.csv';split_path=mock/'metadata/mock_split_v1.json'
    split=json.loads(split_path.read_text(encoding='utf-8'))
    with manifest.open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
    test=[r for r in rows if split['assignments'][r['sample_id']]=='test']
    allowed=[r for r in rows if split['assignments'][r['sample_id']] in ('train','validation')]
    def physical(relative):return os.path.normcase(str((mock/relative).resolve()))
    denied={physical(r[k]) for r in test for k in ('image_path','mask_path','source_image_path') if r[k]}
    permitted={physical(r[k]) for r in allowed for k in ('image_path','mask_path','source_image_path') if r[k]}
    if denied&permitted:raise ValueError('Physical TRAIN/VAL/TEST overlap; STOP before any payload reads')
    protocol=json.loads((HERE.parent/'protocol.json').read_text(encoding='utf-8'))
    original=json.loads((ROOT/protocol['preflight_path']).read_text(encoding='utf-8'))
    # Expand known duplicate IMAGE/source paths using HISTORICAL inventory hashes,
    # NOT re-reading payloads. Identical geometric masks in TRAIN are not TEST data.
    image_digests={r[k] for r in test for k in ('image_sha256','source_sha256') if r[k]}
    for row in original['protected_files']:
        if row['path'].startswith('Data/') and row['sha256'] in image_digests:denied.add(os.path.normcase(str((ROOT/row['path']).resolve())))
    if denied&permitted:raise ValueError('Known duplicate image/source crosses allowed partitions')
    inodes=[]
    for value in sorted(denied):
        stat=Path(value).stat();inodes.append([stat.st_dev,stat.st_ino]) # Filesystem metadata only.
    snapshot=HERE/'original_evidence';snapshot.mkdir(exist_ok=False)
    sources=[ROOT/'docs/training/mock_phase_11_research_benchmark_report.md',ROOT/'docs/training/mock_phase_11_research_benchmark_report.json',
             HERE.parents[1]/'artifact_manifest_sha256.json']
    copies=[]
    for source in sources:
        destination=snapshot/source.name;shutil.copyfile(source,destination)
        copies.append(dict(source=source.relative_to(ROOT).as_posix(),snapshot=destination.relative_to(ROOT).as_posix(),sha256=digest(destination)))
    policy=dict(root=str(ROOT),data_root=str(ROOT/'Data'),evidence_dir=str(HERE),created_utc=datetime.now(timezone.utc).isoformat(),
        deny_physical_paths=sorted(denied),deny_file_identities=inodes,canonical_test_samples=40,
        allowed_partitions=['synthetic temporary fixtures','canonical TRAIN172','canonical VALIDATION38'],
        metadata_only_inputs=dict(manifest_sha256=digest(manifest),split_sha256=digest(split_path)),
        canonical_test_payloads_opened_during_prepare=0,metadata_only=True,original_evidence_copies=copies,
        preflight_path=protocol['preflight_path'],scientific_caution='Canonical TEST was consumed at Phase7; freezing now does not restore an untouched holdout. A fresh untouched dataset is required for unbiased final evidence.')
    write_new(HERE/'policy.json',policy)
    print(json.dumps(dict(policy_ready=True,canonical_test_samples=40,denied_physical_paths=len(denied),test_payloads_opened=0)))


if __name__=='__main__':prepare()
