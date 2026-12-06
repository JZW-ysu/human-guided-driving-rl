"""Integration checks for frozen Stage 3 logs and collision-safe replay."""
from pathlib import Path
import sys
import time
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / 'stages/01_offline_baseline'
THIRD = ROOT / 'stages/03_next_stage'
sys.path.insert(0, str(STAGE))
from src.dashboard_data import scan_runs, build_replay, read_json
from src.dashboard_charts import evaluation_curve
from src.data import Scene


class Stage3DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = scan_runs(THIRD / 'dashboard_results')
        cls.scene = Scene()

    def app(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(STAGE / 'dashboard.py'), default_timeout=45).run()
        self.assertEqual(len(app.exception), 0)
        return app

    def test_all_exports_match_reference_and_frame_contract(self):
        self.assertEqual(len(self.runs), 4)
        expected = {'cql_seed0': (65, 26, 12), 'cql_seed1': (64, 26, 13),
                    'cql_seed2': (64, 28, 11), 'initial_bc_seed0': (59, 28, 16)}
        for run in self.runs:
            self.assertEqual(len(run['evaluations']), 2)
            for ev in run['evaluations']:
                eps = pd.read_csv(ev.episodes_path)
                traces = pd.read_csv(ev.traces_path)
                self.assertEqual(len(eps), 103)
                self.assertEqual(set(eps.vehicle_id), set(traces.vehicle_id))
                self.assertEqual(len(traces), eps.steps.sum())
                for row in eps.itertuples():
                    tr = traces[traces.vehicle_id == row.vehicle_id]
                    self.assertEqual(tr.step.tolist(), list(range(1, row.steps + 1)))
                    self.assertEqual(tr.time_ms.tolist(), self.scene.tracks[row.vehicle_id].timestamp_ms.iloc[1:row.steps+1].tolist())
                metrics = read_json(ev.metrics_path)
                if ev.split == 'test':
                    self.assertEqual(tuple(metrics[k] for k in ('success_count','collision_count','timeout_count')), expected[run['name']])
                    ref = pd.read_csv(THIRD / 'evidence/heldout/test' / run['name'] / 'episodes.csv')
                    cols = ['vehicle_id', 'result', 'steps']
                    pd.testing.assert_frame_equal(eps[cols].sort_values('vehicle_id').reset_index(drop=True),
                                                  ref[cols].sort_values('vehicle_id').reset_index(drop=True))

    def test_historical_curves_do_not_invent_replay_checkpoints(self):
        for run in self.runs:
            fig = evaluation_curve([run], 'validation', 'success_rate')
            self.assertEqual(len(fig.data[0].x), len(run['validation']))
            self.assertEqual(list(fig.data[1].x), [run['config']['selected_step']])
            if run['config']['algorithm'] == 'cql':
                self.assertEqual(run['step'], 16000)
                self.assertEqual(len(run['history']), 64)
                self.assertEqual(len(fig.data[0].x), 16)
            else:
                self.assertTrue(run['history'].empty)

    def test_model_split_switch_and_collision_pause_survive_refresh(self):
        app = self.app()
        app.radio(key='page').set_value('车辆轨迹回放').run()
        for run in self.runs:
            app.multiselect(key='replay_runs').set_value([run['id']]).run()
            app.selectbox(key='replay_split').set_value('validation').run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(app.session_state.frame, 0)
        run = next(r for r in self.runs if r['name'] == 'cql_seed1')
        app.multiselect(key='replay_runs').set_value([run['id']]).run()
        app.selectbox(key='replay_split').set_value('test').run()
        ev = next(e for e in run['evaluations'] if e.split == 'test')
        collisions = pd.read_csv(ev.episodes_path).query('result == "collision"')
        collision = collisions.iloc[0]
        vehicle = int(collision.vehicle_id)
        replay = build_replay(self.scene, [(run['name'], ev)], vehicle)
        self.assertIsNotNone(replay['models'][0]['collision_partner'])
        app.selectbox(key='replay_vehicle').set_value(vehicle).run()
        app.selectbox(key='replay_rate').set_value(4.).run()
        app.button(key='play_button').click().run()
        app.session_state.last_tick = time.monotonic() - 100
        app.run()
        for _ in range(2):
            self.assertEqual(app.session_state.frame, int(collision.steps))
            self.assertFalse(app.session_state.playing)
            self.assertTrue(app.button(key='play_button').disabled)
            self.assertTrue(any('碰撞！回放已自动暂停' in msg.value for msg in app.error))
            app.run()
        app.button(key='restart_button').click().run()
        self.assertEqual(app.session_state.frame, 0)
        app.selectbox(key='project_version').set_value('第一版 · BC/CQL 基线').run()
        self.assertEqual(len(app.exception), 0)
        self.assertFalse(app.session_state.playing)

    def test_two_models_stop_at_first_collision(self):
        app = self.app()
        app.radio(key='page').set_value('车辆轨迹回放').run()
        runs = [r for r in self.runs if r['name'] in ('cql_seed0','cql_seed2')]
        items = [(r['name'],next(e for e in r['evaluations'] if e.split=='test')) for r in runs]
        ep = pd.read_csv(items[0][1].episodes_path)
        vehicle = int(ep.query('result == "collision"').iloc[0].vehicle_id)
        replay = build_replay(self.scene, items, vehicle)
        app.multiselect(key='replay_runs').set_value([r['id'] for r in runs]).run()
        app.selectbox(key='replay_vehicle').set_value(vehicle).run()
        app.button(key='play_button').click().run()
        app.session_state.last_tick = time.monotonic() - 100
        app.run()
        self.assertEqual(app.session_state.frame, replay['collision_step'])
        self.assertFalse(app.session_state.playing)
        self.assertEqual(len(app.exception), 0)


if __name__ == '__main__':
    unittest.main()
