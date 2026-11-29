"""Post-hoc risk exposure on saved test traces, without changing any policy."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
import pandas as pd
from experiment import Scene,OUT,save_json
from safety_reward import FOLLOW,risk_features

def one(folder):
    dests=list(folder.glob('evaluations/*_test'))
    if len(dests)!=1:raise ValueError(f'Expected one selected test evaluation: {folder}')
    dest=dests[0]
    if (dest/'risk_summary.json').exists():return dict(run=folder.name,**json.loads((dest/'risk_summary.json').read_text()))
    scene=Scene();tr=pd.read_csv(dest/'traces.csv.gz');ep=pd.read_csv(dest/'episodes.csv').set_index('vehicle_id');rows=[]
    for vehicle,g in tr.groupby('vehicle_id'):
        g=g.sort_values('step');original=scene.tracks[int(vehicle)];first=original.iloc[0]
        previous=float(first.speed);states=[]
        for r in g.itertuples():
            states.append(scene.encode(int(vehicle),int(r.time_ms),r.x,r.y,r.heading,r.speed,previous,
                                       float(first.length),float(first.width),reference_xy=(r.reference_x,r.reference_y)))
            previous=r.speed
        risk=risk_features(np.array(states));mask=np.ones(len(g),bool)
        # Exclude the collision terminal frame from pre-collision exposure.
        if ep.loc[vehicle,'result']=='collision':mask[-1]=False
        if mask.any():
            low=float((risk['ttc_seconds'][mask]<2).mean());ttcr=float(risk['ttc_risk'][mask].mean());head=float(risk['headway_risk'][mask].mean())
        else:low=ttcr=head=np.nan
        rows.append(dict(vehicle_id=int(vehicle),preterminal_observations=int(mask.sum()),ttc_below_2s_fraction=low,
                         mean_ttc_risk=ttcr,mean_headway_risk=head,
                         terminal_observed_overlap=bool(risk['geometric_overlap'][-1])))
    df=pd.DataFrame(rows);df.to_csv(dest/'risk_episodes.csv',index=False)
    # Average vehicles equally; do not give long episodes extra weight.
    m={k:float(df[k].mean()) if df[k].notna().any() else None for k in ('ttc_below_2s_fraction','mean_ttc_risk','mean_headway_risk')}
    m.update(aggregation='unweighted mean over vehicles with preterminal observations; collision terminal frame excluded',
             risk_scope='five observed neighbours; constant-velocity proxy, not collision probability',vehicles=len(df),
             zero_preterminal_observation_vehicles=int((df.preterminal_observations==0).sum()))
    save_json(dest/'risk_summary.json',m);return dict(run=folder.name,**m)

def main():
    folders=sorted(FOLLOW.glob('*_seed*_s30000'))+sorted(OUT.glob('bc_acceleration_acceleration_seed*_s30000'))
    with ProcessPoolExecutor(max_workers=8) as pool:rows=list(pool.map(one,folders))
    pd.DataFrame(rows).to_csv(FOLLOW/'risk_comparison.csv',index=False)
    print('Risk audit completed:',len(rows),'fixed-policy test runs')

if __name__=='__main__':main()
