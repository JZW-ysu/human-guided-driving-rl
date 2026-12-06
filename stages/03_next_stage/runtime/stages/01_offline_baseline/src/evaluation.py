"""Open-loop prediction and explicit closed-loop replay evaluation."""
import pandas as pd
from .experiment import seed_all
from .simulator import ReplayEnv


def rollout_set(scene,vehicles,agent=None,baseline=None,seed=2026):
    metrics=[]
    traces=[]
    for i,vehicle_id in enumerate(vehicles):
        # Separate, repeatable random stream per vehicle for stochastic BC.
        seed_all(seed+int(vehicle_id))
        env=ReplayEnv(scene,int(vehicle_id))
        while env.result=='running':
            state=env.state()
            if baseline=='current_speed':
                action=env.car.speed/25
            elif baseline=='recorded_target_speed':
                action=float(env.track.speed.iloc[env.row+1]/25)
            else:
                action=float(agent.act(state).cpu().numpy()[0,0])
            env.step(action)
        metrics.append(env.metrics())
        # Preserve every step for independent verification and making trajectory plots.
        for record in env.records:
            traces.append(dict(vehicle_id=int(vehicle_id),**record))
        if (i+1)%25==0:
            print(f'evaluated {i+1}/{len(vehicles)} vehicles',flush=True)
    return pd.DataFrame(metrics),pd.DataFrame(traces)


def aggregate(df):
    return dict(episodes=len(df),success_count=int((df.result=='success').sum()),
        collision_count=int((df.result=='collision').sum()),timeout_count=int((df.result=='time_exceed').sum()),
        success_rate=float((df.result=='success').mean()),collision_rate=float((df.result=='collision').mean()),
        timeout_rate=float((df.result=='time_exceed').mean()),mean_return=float(df.return_sum.mean()),
        mean_speed_mps=float(df.mean_speed_mps.mean()),mean_ade_m=float(df.ade_m.mean()),
        mean_fde_m=float(df.fde_m.mean()),mean_abs_acc_mps2=float(df.mean_abs_acc_mps2.mean()),
        initially_overlapping_episodes=int(df.initial_collision.sum()))

