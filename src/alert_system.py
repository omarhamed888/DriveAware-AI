"""Audio and visual alert controller with cooldown suppression."""

from __future__ import annotations

import base64
import logging
import platform
import threading
import time
from pathlib import Path

from .config import ALERT_WAV_PATH
from .temporal_analysis import STATE_DROWSY, STATE_WARNING


class AlertSystem:
    """Manages non-blocking drowsiness audio alerts and Streamlit visual banner state."""

    def __init__(
        self,
        wav_path: Path = ALERT_WAV_PATH,
        cooldown_seconds: float = 5.0,
        audio_enabled: bool = True,
    ) -> None:
        self.wav_path = Path(wav_path)
        self.cooldown_seconds = cooldown_seconds
        self.audio_enabled = audio_enabled
        self._last_alert_time: float = -1e9
        self._audio_lock = threading.Lock()
        self.alert_count: int = 0

    def reset(self) -> None:
        self._last_alert_time = -1e9
        self.alert_count = 0

    def update(self, status: str, now: float | None = None, play_local_audio: bool = True) -> dict:
        """Evaluate whether a visual/audio alert should fire right now.

        Returns a dict describing alert state for UI rendering.
        """
        ts = time.monotonic() if now is None else now
        triggered = False

        if status == STATE_DROWSY and (ts - self._last_alert_time) >= self.cooldown_seconds:
            triggered = True
            self._last_alert_time = ts
            self.alert_count += 1
            if self.audio_enabled and play_local_audio:
                self._play_async()

        message = ""
        if status == STATE_DROWSY:
            message = "DROWSINESS ALERT — Take a break immediately!"
        elif status == STATE_WARNING:
            message = "WARNING — Early signs of fatigue detected. Stay focused."

        return {
            "status": status,
            "triggered": triggered,
            "message": message,
            "alert_count": self.alert_count,
            "cooldown_remaining": max(0.0, self.cooldown_seconds - (ts - self._last_alert_time)) if status == STATE_DROWSY else 0.0,
        }

    def _play_async(self) -> None:
        """Play alert sound asynchronously without blocking video frames."""
        def _worker() -> None:
            if not self._audio_lock.acquire(blocking=False):
                return
            try:
                if platform.system() == "Windows":
                    import winsound

                    if self.wav_path.exists():
                        winsound.PlaySound(str(self.wav_path), winsound.SND_FILENAME | winsound.SND_NODEFAULT)
                    else:
                        winsound.Beep(880, 350)
                        winsound.Beep(1100, 350)
                else:
                    # Portable terminal bell fallback on Linux/macOS
                    print("\a", end="", flush=True)
            except Exception:
                pass
            finally:
                self._audio_lock.release()

        threading.Thread(target=_worker, daemon=True).start()

    def get_html_audio_tag(self) -> str:
        """Return a hidden HTML5 audio autoplay tag for browser-side playback in Streamlit."""
        if not self.audio_enabled or not self.wav_path.exists():
            return ""
        audio_b64 = base64.b64encode(self.wav_path.read_bytes()).decode("ascii")
        return (
            f'<audio autoplay="true" style="display:none;">'
            f'<source src="data:audio/wav;base64,{audio_b64}" type="audio/wav">'
            f"</audio>"
        )


def play_browser_chime(slot, alert_count: int | None = None) -> bool:
    """Render one browser alert without interrupting the camera on audio errors."""
    # Streamlit includes alt in the autoplay player ID. Each event needs a
    # distinct ID even when the WAV and the placeholder stay the same.
    label = "Test warning chime" if alert_count is None else f"Drowsiness warning chime {alert_count}"
    try:
        slot.audio(str(ALERT_WAV_PATH), autoplay=True, alt=label)
    except Exception:
        logging.getLogger(__name__).exception("Unable to render the browser chime")
        slot.warning("Audio unavailable. Visual alerts are still active." if alert_count is not None
                     else "Unable to play the test sound. Check the alert file.")
        return False
    return True
