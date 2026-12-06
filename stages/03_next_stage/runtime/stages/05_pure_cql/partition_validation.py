"""Validate baseline ego split and explicitly admitted independent recordings."""
import hashlib,json
from pathlib import Path
from functools import lru_cache
import numpy as np
from setup_data import HERE,split_indices

@lru_cache(maxsize=1)
def admitted_recordings():
    path=HERE/'external/training_manifest.json'
    raw=path.read_bytes();manifest=json.loads(raw)
    allowed={}
    for item in manifest['recordings']:
        if item['scene_id'] not in (1,2) or item['matching_original_rows_1mm']!=0:
            raise ValueError('Additional recording has not passed the fixed admission protocol')
        source=HERE/Path(item['filename'].replace(chr(92),'/'))
        if hashlib.sha256(source.read_bytes()).hexdigest()!=item['sha256']:
            raise ValueError('Additional source recording was modified')
        allowed[item['scene_id']]=np.asarray(item['vehicle_ids'])
    return hashlib.sha256(raw).hexdigest(),allowed

def validate_partition(pack):
    vehicles=pack['vehicle']
    if 'scene_id' not in pack:
        if not np.isin(vehicles,split_indices('train',True)).all():
            raise ValueError('Data leaks heldout ego vehicles')
        return
    scene=pack['scene_id']
    if scene.shape!=vehicles.shape:raise ValueError('Recording identity shape mismatch')
    base=scene==0
    if not np.isin(vehicles[base],split_indices('train',True)).all():
        raise ValueError('Baseline recording leaks heldout ego vehicles')
    digest,allowed=admitted_recordings()
    if str(pack['partition_manifest_sha256'])!=digest:raise ValueError('Admission manifest mismatch')
    for key in np.unique(scene[~base]):
        if int(key) not in allowed or not np.isin(vehicles[scene==key],allowed[int(key)]).all():
            raise ValueError('Unapproved recording or ego vehicle')
