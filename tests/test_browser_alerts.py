import unittest
from unittest.mock import Mock

from streamlit.testing.v1 import AppTest

from src.alert_system import play_browser_chime


class BrowserAlertTests(unittest.TestCase):
    def test_repeated_alerts_in_one_streamlit_run(self):
        app = AppTest.from_string("""
import streamlit as st
from src.alert_system import AlertSystem, play_browser_chime

alerts = AlertSystem(cooldown_seconds=5)
slot = st.empty()
for t in (0, 1, 5, 10):
    event = alerts.update("DROWSY", now=t, play_local_audio=False)
    if event["triggered"]:
        play_browser_chime(slot, event["alert_count"])
st.text(str(alerts.alert_count))
""").run(timeout=15)
        self.assertFalse(app.exception)
        self.assertFalse(app.warning)
        self.assertEqual(app.text[0].value, "3")
        self.assertEqual(len(app.get("audio")), 1)

    def test_audio_error_keeps_visual_monitoring_available(self):
        slot = Mock()
        slot.audio.side_effect = OSError("Unavailable audio file")
        with self.assertLogs("src.alert_system", level="ERROR"):
            self.assertFalse(play_browser_chime(slot, 1))
        slot.warning.assert_called_once()
