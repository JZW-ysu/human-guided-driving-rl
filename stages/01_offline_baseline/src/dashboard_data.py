"""Read-only discovery of legacy and live experiment artifacts for the dashboard."""
from dataclasses import dataclass
from pathlib import Path
import io
import json
import math
import numpy as np
import pandas as pd
from .data import ROOT, Scene
from .simulator import rectangle_corners, rectangles_intersect


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def read_live_csv(path):
    """Ignore a writer's unfinished last row; never invent a missing metric."""
    try:
        raw = Path(path).read_bytes()
        if not raw.endswith(b'\n'):
            raw = raw[:raw.rfind(b'\n')+1]
        if not raw.strip():
            return pd.DataFrame()
        return pd.read_csv(io.BytesIO(raw), on_bad_lines='skip')
    except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return pd.DataFrame()


@dataclass(frozen=True)
class Evaluation:
    key: str
    run: str
    step: int
    split: str
    metrics_path: Path
    episodes_path: Path
    traces_path: Path

    @property
    def label(self):
        return f'{self.step:,} 步 · {"验证集" if self.split=="validation" else "测试集"}'


def evaluations(directory):
    directory = Path(directory)
    found = []
    for marker in sorted((directory/'evaluations').glob('step_*/complete.json')):
        folder = marker.parent
        complete, metrics = read_json(marker), read_json(folder/'metrics.json')
        if not complete.get('completed') or not metrics or complete.get('step')!=metrics.get('training_steps'):
            continue
        if not all((folder/f).exists() for f in ('episodes.csv','traces.csv.gz')):
            continue
        found.append(Evaluation(str(folder.resolve()),directory.name,int(complete['step']),complete['split'],
            folder/'metrics.json',folder/'episodes.csv',folder/'traces.csv.gz'))
    # Legacy evaluations are shared between the six original run directories.
    for split in ('test','validation'):
        folder = directory.parent/f'evaluation_{split}'
        metrics = folder/f'{directory.name}_metrics.json'
        row = read_json(metrics)
        paths = [folder/f'{directory.name}_episodes.csv',folder/f'{directory.name}_traces.csv.gz']
        if row and all(p.exists() for p in paths):
            found.append(Evaluation(str(metrics.resolve()),directory.name,int(row['training_steps']),split,metrics,*paths))
    return sorted(found,key=lambda e:(e.step,e.split,e.key))


def scan_runs(root=ROOT/'results'):
    root = Path(root).expanduser()
    if not root.is_dir():
        return []
    configs = sorted(root.rglob('config.json'))
    runs=[]
    for config_path in configs:
        config = read_json(config_path)
        if config.get('algorithm') not in ('bc','cql'):
            continue
        folder = config_path.parent
        history = read_live_csv(folder/'training.csv')
        step = int(history.step.max()) if not history.empty and 'step' in history else 0
        completion = read_json(folder/'completion.json')
        monitor = read_json(folder/'monitor.json')
        phase = monitor.get('phase','unknown')
        if completion.get('completed') and int(completion.get('steps',0))>=step:
            phase='completed'
        runs.append(dict(id=str(folder.resolve()),name=str(folder.relative_to(root)) if folder!=root else folder.name,
            directory=folder,config=config,history=history,validation=read_live_csv(folder/'validation.csv'),
            step=max(step,int(monitor.get('step',0)),int(completion.get('steps',0))),phase=phase,monitor=monitor,
            evaluations=evaluations(folder),evaluation_errors=list((folder/'evaluations').glob('step_*/error.json'))))
    return runs


def catalog_signature(runs):
    """Only new runs/evaluations change selector options; log updates do not reset replay."""
    return tuple((r['id'],tuple((e.key,e.metrics_path.stat().st_mtime_ns) for e in r['evaluations'])) for r in runs)


def episode_options(evaluation):
    return pd.read_csv(evaluation.episodes_path)


def collision_partner(scene, vehicle_id, row, length, width):
    ego = rectangle_corners(row['x'],row['y'],row['heading'],length,width)
    for other in scene.frames.get(int(row['time_ms']),[]):
        if int(other[0])==vehicle_id:
            continue
        if np.linalg.norm(other[1:3]-[row['x'],row['y']])>math.hypot(length,width)+math.hypot(other[6],other[7]):
            continue
        if rectangles_intersect(ego,rectangle_corners(other[1],other[2],other[5],other[6],other[7])):
            return int(other[0])
    return None


def build_replay(scene, items, vehicle_id):
    """items is a sequence of (display_name, Evaluation); all use the same vehicle."""
    truth = scene.tracks[int(vehicle_id)].copy()
    models=[]
    for label, evaluation in items:
        episodes = episode_options(evaluation)
        match = episodes[episodes.vehicle_id==int(vehicle_id)]
        if match.empty:
            raise ValueError(f'{label} 没有车辆 {vehicle_id} 的评估记录。')
        episode = match.iloc[0].to_dict()
        trace = pd.read_csv(evaluation.traces_path)
        trace = trace[trace.vehicle_id==int(vehicle_id)].sort_values('step').copy()
        if trace.empty or not np.array_equal(trace.step.to_numpy(),np.arange(1,len(trace)+1)):
            raise ValueError(f'{label} 的逐帧记录不完整。')
        if len(trace)!=int(episode['steps']):
            raise ValueError(f'{label} 的终止帧与回合记录不一致。')
        if not np.array_equal(trace.time_ms.to_numpy(),truth.timestamp_ms.to_numpy()[1:len(trace)+1]):
            raise ValueError('评估轨迹与原始场景的时间戳不一致，不能叠加回放。')
        first=truth.iloc[0]
        initial=dict(step=0,time_ms=int(first.timestamp_ms),x=first.x,y=first.y,heading=first.psi_rad,
            speed=first.speed,displacement_error=0.,target_speed=np.nan,acceleration=0.,reward=0.)
        if 'acceleration_command' in trace:
            initial['acceleration_command']=np.nan  # No policy action has been applied at frame zero.
        frames = pd.concat([pd.DataFrame([initial]),trace],ignore_index=True)
        event=int(episode['steps']) if episode['result']=='collision' else None
        partner=collision_partner(scene,int(vehicle_id),trace.iloc[-1],first.length,first.width) if event else None
        models.append(dict(name=label,evaluation=evaluation,episode=episode,frames=frames,
                           collision_step=event,collision_partner=partner))
    events=[m['collision_step'] for m in models if m['collision_step'] is not None]
    last=max(int(m['episode']['steps']) for m in models)
    return dict(vehicle_id=int(vehicle_id),truth=truth,models=models,
                collision_step=min(events) if events else None,end_step=min(events) if events else last)


def playback_position(current, advance, end_step, collision_step=None):
    """Clamp to the first collision even if fast playback skips several frames."""
    limit=min(end_step,collision_step) if collision_step is not None else end_step
    step=max(0,min(int(current+advance),int(limit)))
    collision=collision_step is not None and step>=collision_step
    return step, bool(collision), bool(step>=limit)
