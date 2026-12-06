"""Public data, 49-feature encoding, vehicle-level splits, and integrity checks.

Feature order follows upstream offlinedata/create_demo.py.  Indices are zero based.
No synthetic transitions are inserted; all 108,311 released transitions are kept.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BUFFER = ROOT / 'data/buffer'
TRACKS = ROOT / 'data/tracks/DR_CHN_Merging_ZS/vehicle_tracks_000.csv'
KEYS = ('state', 'action', 'next_state', 'reward', 'not_done')


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def load_arrays(dtype=np.float32):
    return {k: np.load(BUFFER / (k + '.npy'), allow_pickle=False).astype(dtype, copy=False) for k in KEYS}


class Scene:
    """Frame columns: id, x, y, vx, vy, heading, length, width, speed."""
    def __init__(self, path=TRACKS):
        self.df = pd.read_csv(path).iloc[:, :11]
        self.df['speed'] = np.hypot(self.df.vx, self.df.vy)
        self.tracks = {int(k): g.sort_values('timestamp_ms').reset_index(drop=True)
                       for k, g in self.df.groupby('track_id', sort=False)}
        cols = ['track_id', 'x', 'y', 'vx', 'vy', 'psi_rad', 'length', 'width', 'speed']
        self.frames = {int(k): g[cols].to_numpy(dtype=np.float64)
                       for k, g in self.df.groupby('timestamp_ms', sort=False)}

    def encode(self, ego_id, time_ms, x, y, heading, speed, old_speed,
               length, width, reference_xy=None):
        """Match upstream neighbors: 30 m radius, longitudinal distance > -12 m, nearest 5.

        Local x is left; local y is forward. Mask includes ego. The one-second
        straight-line projection is [0, speed], not a measured future position.
        """
        c, s = np.cos(heading), np.sin(heading)
        state = np.zeros(49, dtype=np.float64)
        if reference_xy is not None:
            dx, dy = np.asarray(reference_xy) - [x, y]
            state[:2] = [dy*c - dx*s, dy*s + dx*c]
        state[2:8] = [old_speed, speed, 0., speed, length, width]
        frame = self.frames.get(int(time_ms), np.empty((0, 9)))
        dx, dy = frame[:, 1]-x, frame[:, 2]-y
        lateral, forward = dy*c-dx*s, dy*s+dx*c
        dist2 = dx*dx+dy*dy
        mask = (frame[:, 0] != ego_id) & (dist2 <= 900.) & (forward > -12.)
        indices = np.flatnonzero(mask)
        indices = indices[np.argsort(dist2[indices], kind='stable')[:5]]
        for j, i in enumerate(indices):
            dh = frame[i, 5]-heading
            state[8+7*j:15+7*j] = [frame[i, 6], frame[i, 7], lateral[i], forward[i],
                                    frame[i, 8], np.cos(dh), np.sin(dh)]
        state[43:44+len(indices)] = 1.
        return state

