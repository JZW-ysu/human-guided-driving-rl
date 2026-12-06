"""Replay regression checks; run with the local dashboard environment and assets."""
from pathlib import Path
import importlib.util
import sys
import time
import unittest


STAGE = Path(__file__).resolve().parents[1] / 'stages/01_offline_baseline'
AVAILABLE = (importlib.util.find_spec('streamlit') is not None and
             (STAGE / 'results/evaluation_test/bc_seed2_traces.csv.gz').exists())


@unittest.skipUnless(AVAILABLE, 'Requires dashboard dependencies and local evaluation assets')
class ReplayTests(unittest.TestCase):
    def app(self, run='bc_seed2', vehicle=617):
        from streamlit.testing.v1 import AppTest
        if str(STAGE) not in sys.path:
            sys.path.insert(0, str(STAGE))
        app = AppTest.from_file(str(STAGE / 'dashboard.py'), default_timeout=30).run()
        app.selectbox(key='project_version').set_value('第一版 · BC/CQL 基线').run()
        app.radio(key='page').set_value('车辆轨迹回放').run()
        app.multiselect(key='replay_runs').set_value([str(STAGE / 'results' / run)]).run()
        app.selectbox(key='replay_vehicle').set_value(vehicle).run()
        self.assertEqual(len(app.exception), 0)
        return app

    def test_late_slider_event_does_not_stop_or_rewind(self):
        app = self.app()
        app.button(key='play_button').click().run()
        self.assertTrue(app.slider[0].disabled)
        app.session_state.last_tick = time.monotonic() - 2
        app.run()
        before = app.session_state.frame
        self.assertGreater(before, 0)
        # Reproduce a browser's stale frame-0 event arriving after Play.
        app.slider[0].set_value(0).run()
        self.assertTrue(app.session_state.playing)
        self.assertGreaterEqual(app.session_state.frame, before)
        self.assertEqual(len(app.exception), 0)

    def test_end_frame_survives_refresh_and_controls_still_work(self):
        app = self.app()
        app.button(key='play_button').click().run()
        app.session_state.last_tick = time.monotonic() - 40
        app.run()
        for _ in range(2):
            self.assertEqual(app.session_state.frame, 328)
            self.assertFalse(app.session_state.playing)
            self.assertEqual(app.slider[0].value, 328)
            self.assertTrue(app.button(key='play_button').disabled)
            app.run()
        app.slider[0].set_value(100).run()
        self.assertEqual(app.session_state.frame, 100)
        app.button(key='next_button').click().run()
        self.assertEqual(app.session_state.frame, 101)
        app.button(key='previous_button').click().run()
        self.assertEqual(app.session_state.frame, 100)
        app.button(key='restart_button').click().run()
        self.assertEqual(app.session_state.frame, 0)
        self.assertEqual(len(app.exception), 0)

    def test_fast_playback_stops_exactly_at_collision(self):
        app = self.app('cql_seed0', 12)
        app.selectbox(key='replay_rate').set_value(4.).run()
        app.button(key='play_button').click().run()
        app.session_state.last_tick = time.monotonic() - 10
        app.run()
        self.assertEqual(app.session_state.frame, 51)
        self.assertFalse(app.session_state.playing)
        self.assertTrue(any('碰撞！回放已自动暂停' in e.value for e in app.error))
        app.run()
        self.assertEqual(app.session_state.frame, 51)
        self.assertFalse(app.session_state.playing)
        self.assertEqual(len(app.exception), 0)


if __name__ == '__main__':
    unittest.main()
