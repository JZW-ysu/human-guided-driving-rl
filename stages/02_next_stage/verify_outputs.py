"""Check finished comparison artifacts against the fixed protocol and dashboard."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from experiment import OUT, Scene, SPLITS, save_json
from src.dashboard_data import scan_runs, build_replay

def main():
    df=pd.read_csv(OUT/'all_results.csv');main=df[df.main_comparison]
    assert len(main)==12
    assert main.groupby('group').seed.apply(lambda x:set(x)=={0,1,2}).all()
    assert (main.success_count+main.collision_count+main.timeout_count==103).all()
    runs={r['directory'].name:r for r in scan_runs(OUT)};scene=Scene();verified=[]
    for row in main.itertuples():
        folder=OUT/row.run;run=runs[row.run]
        selection=json.loads((folder/'selection.json').read_text(encoding='utf-8'))
        ev=next(e for e in run['evaluations'] if e.split=='test')
        assert ev.step==selection['step']==row.selected_step
        assert hashlib.sha256((folder/'best.pt').read_bytes()).hexdigest()==row.checkpoint_sha256
        ep=pd.read_csv(ev.episodes_path)
        assert set(ep.vehicle_id)==set(SPLITS['test_vehicles'])
        trace=pd.read_csv(ev.traces_path)
        assert len(trace)==int(ep.steps.sum())
        assert np.isfinite(trace[['x','y','speed','acceleration']]).all().all()
        first=int(ep.vehicle_id.iloc[0]);rep=build_replay(scene,[(row.run,ev)],first)
        assert rep['end_step']==int(ep.iloc[0].steps)
        collision=ep[ep.result=='collision']
        if len(collision):
            vid=int(collision.vehicle_id.iloc[0]);rep=build_replay(scene,[(row.run,ev)],vid)
            assert rep['collision_step']==int(collision.iloc[0].steps)
            assert rep['models'][0]['collision_partner'] is not None
        verified.append(dict(run=row.run,step=ev.step,vehicles=len(ep),frames=len(trace),dashboard_compatible=True))
    save_json(OUT/'verification.json',dict(passed=True,main_runs=12,checks=verified))
    print('PASS: 12 runs, fixed test IDs, checkpoint hashes, complete traces and collision replay.')

if __name__=='__main__':main()
