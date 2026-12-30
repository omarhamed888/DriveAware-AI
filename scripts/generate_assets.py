"""Generate clean synthesized audio alert asset (assets/alert.wav) for DriveAware AI."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
ALERT_PATH = ROOT_DIR / "assets" / "alert.wav"


def generate_alert_wav(output_path: Path = ALERT_PATH, sample_rate: int = 22050) -> Path:
    """Create a crisp dual-beep automotive warning chime (no external binaries needed)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    segments = [
        (880.0, 0.22, 0.65),   # Tone 1
        (0.0, 0.08, 0.0),      # Pause
        (1174.66, 0.28, 0.72), # Higher urgent tone (D6)
        (0.0, 0.10, 0.0),      # Pause
        (1174.66, 0.28, 0.72), # Repeat
    ]

    frames = bytearray()
    for freq, duration, amp in segments:
        n_samples = int(sample_rate * duration)
        fade = max(1, int(sample_rate * 0.015))
        for i in range(n_samples):
            if freq <= 0:
                val = 0.0
            else:
                env = 1.0
                if i < fade:
                    env = i / fade
                elif i > n_samples - fade:
                    env = (n_samples - i) / fade
                t = i / sample_rate
                # Blend fundamental + gentle 2nd harmonic for automotive chime feel
                val = amp * env * (0.75 * math.sin(2 * math.pi * freq * t) + 0.25 * math.sin(2 * math.pi * 2 * freq * t))
            sample = max(-32767, min(32767, int(val * 32767)))
            frames.extend(struct.pack("<h", sample))

    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))

    return output_path


if __name__ == "__main__":
    path = generate_alert_wav()
    print(f"Generated alert chime at: {path} ({path.stat().st_size} bytes)")
