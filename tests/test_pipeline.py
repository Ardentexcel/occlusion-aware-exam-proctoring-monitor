"""Unit tests for smoothing, occlusion handling, behavior detection, and report generation."""

from __future__ import annotations

import math
import unittest

from src.behavior_detector import BehaviorDetector
from src.config import MonitorConfig
from src.event_logger import SessionLogger
from src.llm_reporter import generate_proctor_report
from src.occlusion_handler import OcclusionHandler
from src.smoothing import PoseSmoother


class TestExamProctoringPipeline(unittest.TestCase):
    def test_pose_smoother_reduces_noise_and_predicts_on_dropout(self) -> None:
        smoother = PoseSmoother(ema_alpha=0.35)
        outputs = []
        for i in range(15):
            noisy_yaw = 20.0 + (6.0 if i % 2 == 0 else -6.0)
            outputs.append(smoother.update((noisy_yaw, 0.0, 0.0), dt=0.1)[0])
        # Smoothed output variance should be noticeably smaller than raw +/-6 swing
        tail = outputs[5:]
        self.assertLess(max(tail) - min(tail), 6.0)

        predicted = smoother.predict_only(dt=0.1)
        self.assertIsNotNone(predicted)
        assert predicted is not None
        self.assertTrue(10.0 < predicted[0] < 30.0)

    def test_brief_occlusion_does_not_trigger_alert(self) -> None:
        config = MonitorConfig(max_occlusion_bridge_seconds=1.5)
        occ = OcclusionHandler(config)
        det = BehaviorDetector(config)
        events = []

        # Stable tracking
        for i in range(20):
            st = occ.process(i * 0.1, (0.0, 0.0, 0.0))
            events.extend(det.update(i * 0.1, st))

        # 0.9s brief occlusion (< 1.5s threshold)
        for i in range(20, 29):
            st = occ.process(i * 0.1, None, "hand_passing")
            self.assertEqual(st.state, "OCCLUDED_BRIEF")
            events.extend(det.update(i * 0.1, st))

        self.assertEqual(events, [])
        self.assertEqual(occ.total_brief_occlusions, 1)
        self.assertEqual(occ.total_sustained_occlusions, 0)

    def test_sustained_occlusion_emits_face_occluded_alert(self) -> None:
        config = MonitorConfig(max_occlusion_bridge_seconds=1.5)
        occ = OcclusionHandler(config)
        det = BehaviorDetector(config)
        events = []

        for i in range(10):
            st = occ.process(i * 0.1, (0.0, 0.0, 0.0))
            events.extend(det.update(i * 0.1, st))

        # 2.5s sustained dropout -> triggers one FACE_OCCLUDED event
        for i in range(10, 35):
            st = occ.process(i * 0.1, None, "camera_covered")
            events.extend(det.update(i * 0.1, st))

        types = [e.event_type for e in events]
        self.assertEqual(types, ["FACE_OCCLUDED"])
        self.assertGreaterEqual(events[0].duration_sec, 1.5)

    def test_prolonged_looking_away_triggers_once_per_episode(self) -> None:
        config = MonitorConfig(yaw_threshold_deg=22.0, gaze_hold_seconds=2.0)
        occ = OcclusionHandler(config)
        det = BehaviorDetector(config)
        events = []

        for i in range(10):
            st = occ.process(i * 0.1, (0.0, 0.0, 0.0))
            events.extend(det.update(i * 0.1, st))

        # Look right for 4.5s
        for i in range(10, 55):
            st = occ.process(i * 0.1, (32.0, 0.0, 0.0))
            events.extend(det.update(i * 0.1, st))

        self.assertEqual([e.event_type for e in events], ["LOOKING_RIGHT"])

    def test_single_glance_does_not_trigger_alert(self) -> None:
        config = MonitorConfig(yaw_threshold_deg=22.0, gaze_hold_seconds=2.0)
        occ = OcclusionHandler(config)
        det = BehaviorDetector(config)
        events = []

        # Quick 0.8s glance to the left
        for i in range(8):
            st = occ.process(i * 0.1, (-30.0, 0.0, 0.0))
            events.extend(det.update(i * 0.1, st))
        for i in range(8, 20):
            st = occ.process(i * 0.1, (0.0, 0.0, 0.0))
            events.extend(det.update(i * 0.1, st))

        self.assertEqual(events, [])

    def test_repeated_nodding_triggers_alert(self) -> None:
        config = MonitorConfig(nod_window_seconds=5.0, nod_min_amplitude_deg=10.0, nod_min_reversals=4)
        occ = OcclusionHandler(config)
        det = BehaviorDetector(config)
        events = []

        # 5 seconds of clear nodding (~0.7 Hz, +/- 18 deg pitch)
        for i in range(50):
            t = i * 0.1
            pitch = 18.0 * math.sin(2.0 * math.pi * 0.7 * t)
            st = occ.process(t, (0.0, pitch, 0.0))
            events.extend(det.update(t, st))

        self.assertIn("REPEATED_NODDING", [e.event_type for e in events])

    def test_logger_and_fallback_report_generation(self) -> None:
        config = MonitorConfig()
        occ = OcclusionHandler(config)
        logger = SessionLogger(source_label="unit_test")
        payload = logger.build_payload(session_duration_sec=60.0, occlusion_handler=occ)
        report, provider = generate_proctor_report(payload, provider="fallback")
        self.assertEqual(provider, "rule_based_fallback")
        self.assertIn("Review Priority", report)


if __name__ == "__main__":
    unittest.main()
