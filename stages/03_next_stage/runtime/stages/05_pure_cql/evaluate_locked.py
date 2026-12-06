"""Evaluate immutable selections once, preserving episode-level evidence."""
import argparse,hashlib,json
from datetime import datetime,timezone
from pathlib import Path
from setup_data import save_json
from trace_policy import replay

def evaluate(selection):
    record=json.loads((selection/'locked.json').read_text())
    for item in record['models']:
        path=selection/'models'/item['model_file']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:raise ValueError('Locked model modified')
    stamp=selection/'evaluation_started.json'
    if not stamp.exists():save_json(stamp,dict(utc=datetime.now(timezone.utc).isoformat(),splits=['test','usa_ep0']))
    for split in ('test','usa_ep0'):
        for item in record['models']:
            name=f'{item["family"]}_seed{item["seed"]}'
            folder=selection/'heldout'/split/name
            receipt=folder/'evaluation_complete.json'
            if receipt.exists():
                old=json.loads(receipt.read_text())
                if old['model_sha256']!=item['sha256']:raise ValueError('Evaluation model mismatch')
                continue
            replay(selection/'models'/item['model_file'],split,folder)
            save_json(receipt,dict(model_sha256=item['sha256'],split=split,utc=datetime.now(timezone.utc).isoformat()))
    save_json(selection/'evaluation_complete.json',dict(utc=datetime.now(timezone.utc).isoformat()))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('selection',type=Path)
    evaluate(p.parse_args().selection)

