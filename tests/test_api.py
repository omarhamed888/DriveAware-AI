import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from backend.main import app, Settings
from src.alert_system import AlertSystem


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_info(self):
        r = self.client.get("/api/info")
        self.assertEqual(r.status_code, 200)
        self.assertIn("mobilenetv2", [x["key"] for x in r.json()["models"]])
        self.assertIn("yawn_cnn", r.json()["results"])

    def test_invalid_settings(self):
        with self.assertRaises(ValueError):
            Settings(eye_warning_seconds=2, eye_drowsy_seconds=1)

    def test_video_settings(self):
        self.assertEqual(self.client.post("/api/video", data={"stride": 0}).status_code, 422)

    @patch("backend.main.build_engine", side_effect=ValueError("Model missing"))
    def test_live_error(self, _):
        with self.client.websocket_connect("/ws/live") as ws:
            ws.send_json({"model": "missing"})
            self.assertEqual(ws.receive_json()["error"], "Model missing")

    def test_audio_cooldown(self):
        alert = AlertSystem(cooldown_seconds=5)
        values = [alert.update("DROWSY", now=t, play_local_audio=False)["triggered"] for t in (0,1,5,10)]
        self.assertEqual(values, [True,False,True,True])
        self.assertEqual(alert.alert_count, 3)
