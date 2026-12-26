import io
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from src.alert_system import AlertSystem
from src.drowsiness_detection import DrowsinessDetectorEngine
from src.temporal_analysis import TemporalDrowsinessAnalyzer
from src.video_analysis import analyze, uploaded_frames


class TimingTests(unittest.TestCase):
    def setUp(self):
        self.t = TemporalDrowsinessAnalyzer()

    def test_startup_blink_at_60fps(self):
        for i in range(24):
            snap = self.t.update(i / 60, True, False)
            self.assertEqual(snap.status, "NORMAL")
            self.assertEqual(snap.risk_score, 0)
        self.assertEqual(self.t.update(0.4, False, False).blink_count, 1)

    def test_closure_and_missing_face(self):
        self.t.update(0, True, False)
        self.assertEqual(self.t.update(.9, True, False).status, "WARNING")
        self.assertEqual(self.t.update(1.8, True, False).status, "DROWSY")
        self.assertEqual(self.t.update(2, False, False, False).status, "UNKNOWN")
        after = self.t.update(12, True, False)
        self.assertEqual((after.status, after.closed_duration, after.perclos), ("NORMAL", 0, 0))
        self.assertEqual(after.drowsy_event_count, 1)

    def test_interrupted_yawn(self):
        self.t.update(0, False, True)
        self.t.update(.5, False, False, False)
        self.assertEqual(self.t.update(4, False, True).yawn_duration, 0)
        self.assertEqual(self.t.update(5.5, False, True).status, "WARNING")
        self.assertEqual(self.t.update(7, False, True).status, "DROWSY")
        self.assertEqual(self.t.update(8, False, True).yawn_event_count, 1)

    def test_time_weighting_and_window_boundary(self):
        for ts in [0, .01, .02, .03, .04]:
            self.t.update(ts, True, False)
        self.t.update(1, False, False)
        self.assertEqual(self.t.update(5, False, False).perclos, .2)
        self.assertEqual(self.t.update(15.25, False, False).perclos, .05)

    def test_perclos_alert_requires_observation(self):
        self.t.update(0, True, False)
        self.assertEqual(self.t.update(3, False, False).status, "NORMAL")
        self.assertEqual(self.t.update(5, False, False).status, "DROWSY")

    def test_audio_cooldown(self):
        alerts = AlertSystem(audio_enabled=False)
        self.assertTrue(alerts.update("DROWSY", 0)["triggered"])
        self.assertFalse(alerts.update("DROWSY", 4.9)["triggered"])
        self.assertTrue(alerts.update("DROWSY", 5)["triggered"])
        self.assertFalse(alerts.update("UNKNOWN", 10)["triggered"])


class VideoTests(unittest.TestCase):
    def test_upload_failure_cleans_up(self):
        upload = io.BytesIO(b"invalid")
        upload.name = "bad.mp4"
        with tempfile.TemporaryDirectory() as folder, patch("tempfile.tempdir", folder):
            with self.assertRaises(ValueError):
                list(uploaded_frames(upload, 3, 5))
            self.assertFalse(list(Path(folder).iterdir()))

    def test_no_face_is_not_a_zero_score(self):
        with patch("src.drowsiness_detection.FaceDetector") as detector:
            detector.return_value.detect.return_value = None
            detector.return_value.backend = "test"
            with closing(DrowsinessDetectorEngine(eye_model=object(), use_yawn_model=False)) as engine:
                source = ((i, np.zeros((120, 160, 3), np.uint8), 1) for i in range(2))
                report = analyze(engine, source, lambda *_: None)
            self.assertTrue(report.frames.status.eq("UNKNOWN").all())
            self.assertTrue(report.frames.risk_score.isna().all())
            self.assertTrue(report.frames.eye_closed_prob.isna().all())
            self.assertFalse(report.events)
            detector.return_value.close.assert_called_once()

    def test_sample_timestamps(self):
        upload = io.BytesIO(b"clip")
        upload.name = "sample.mov"
        with patch("src.video_analysis.cv2.VideoCapture") as mock:
            cap = mock.return_value
            cap.get.side_effect = lambda prop: 10 if prop == cv2.CAP_PROP_FPS else 100
            cap.retrieve.return_value = True, np.zeros((5, 5, 3), np.uint8)
            samples = list(uploaded_frames(upload, 3, 1))
            self.assertEqual([ts for ts, _, _ in samples], [0, .3, .6, .9])
            cap.release.assert_called_once()
