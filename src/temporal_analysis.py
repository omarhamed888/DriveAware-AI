"""Temporal drowsiness analysis state machine for DriveAware AI.

Tracks driver eye closure and yawning over real elapsed time (not raw frame counts)
so short natural blinks never trigger false alarms and detection remains consistent
across varying webcam frame rates.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Tuple

from .config import MonitoringConfig


STATE_NORMAL = "NORMAL"
STATE_WARNING = "WARNING"
STATE_DROWSY = "DROWSY"


@dataclass
class TemporalSnapshot:
    """Instantaneous temporal analysis output for one processed frame."""

    timestamp: float
    status: str
    risk_score: float                # 0.0 to 100.0
    closed_duration: float           # Continuous closed-eye seconds
    yawn_duration: float             # Continuous yawning seconds
    perclos: float                   # Fraction of rolling window with eyes closed (0..1)
    yawn_rate: float                 # Fraction of rolling window yawning (0..1)
    blink_count: int                 # Completed natural blinks (< blink_max_seconds)
    yawn_event_count: int            # Completed sustained yawns
    drowsy_event_count: int          # Entries into DROWSY state
    reasons: List[str] = field(default_factory=list)


class TemporalDrowsinessAnalyzer:
    """Monitors eye-closure and yawn signals over time into NORMAL / WARNING / DROWSY."""

    def __init__(self, config: MonitoringConfig | None = None) -> None:
        self.config = config or MonitoringConfig()
        self.reset()

    def reset(self) -> None:
        self._eye_closed_start: float | None = None
        self._yawn_start: float | None = None
        self._yawn_counted_this_episode: bool = False
        self._prev_status: str = STATE_NORMAL

        self._eye_history: Deque[Tuple[float, bool]] = deque()
        self._yawn_history: Deque[Tuple[float, bool]] = deque()

        self.blink_count: int = 0
        self.yawn_event_count: int = 0
        self.drowsy_event_count: int = 0
        self.events: List[Dict[str, object]] = []

    def update(
        self,
        timestamp: float,
        eyes_closed: bool,
        is_yawning: bool,
        face_detected: bool = True,
    ) -> TemporalSnapshot:
        """Advance temporal state using the current frame's classification results."""
        if not face_detected:
            # Pause episode accumulation gracefully without throwing false alarms
            self._prune_history(timestamp)
            return TemporalSnapshot(
                timestamp=timestamp,
                status=STATE_NORMAL,
                risk_score=0.0,
                closed_duration=0.0,
                yawn_duration=0.0,
                perclos=self._fraction(self._eye_history),
                yawn_rate=self._fraction(self._yawn_history),
                blink_count=self.blink_count,
                yawn_event_count=self.yawn_event_count,
                drowsy_event_count=self.drowsy_event_count,
                reasons=["No face detected"],
            )

        cfg = self.config

        # --- Continuous eye-closure duration & natural blink counting ---
        closed_duration = 0.0
        if eyes_closed:
            if self._eye_closed_start is None:
                self._eye_closed_start = timestamp
            closed_duration = max(0.0, timestamp - self._eye_closed_start)
        else:
            if self._eye_closed_start is not None:
                ep_dur = max(0.0, timestamp - self._eye_closed_start)
                if 0.05 <= ep_dur <= cfg.blink_max_seconds:
                    self.blink_count += 1
            self._eye_closed_start = None

        # --- Continuous yawning duration & event counting ---
        yawn_duration = 0.0
        if is_yawning:
            if self._yawn_start is None:
                self._yawn_start = timestamp
                self._yawn_counted_this_episode = False
            yawn_duration = max(0.0, timestamp - self._yawn_start)
            if yawn_duration >= cfg.yawn_warning_seconds and not self._yawn_counted_this_episode:
                self.yawn_event_count += 1
                self._yawn_counted_this_episode = True
                self.events.append({
                    "time_s": round(timestamp, 2),
                    "type": "YAWN",
                    "duration_s": round(yawn_duration, 2),
                })
        else:
            self._yawn_start = None
            self._yawn_counted_this_episode = False

        # --- Rolling history (PERCLOS & yawn rate) ---
        self._eye_history.append((timestamp, bool(eyes_closed)))
        self._yawn_history.append((timestamp, bool(is_yawning)))
        self._prune_history(timestamp)

        perclos = self._fraction(self._eye_history)
        yawn_rate = self._fraction(self._yawn_history)

        # --- Determine driver monitoring state (ignore brief normal blinks) ---
        reasons: List[str] = []
        status = STATE_NORMAL

        if closed_duration >= cfg.eye_drowsy_seconds:
            status = STATE_DROWSY
            reasons.append(f"Eyes closed for {closed_duration:.1f}s")
        elif perclos >= cfg.perclos_drowsy and len(self._eye_history) >= 10:
            status = STATE_DROWSY
            reasons.append(f"High eye-closure ratio (PERCLOS {perclos * 100:.0f}%)")
        elif yawn_duration >= cfg.yawn_drowsy_seconds:
            status = STATE_DROWSY
            reasons.append(f"Prolonged yawn ({yawn_duration:.1f}s)")

        if status != STATE_DROWSY:
            if closed_duration >= cfg.eye_warning_seconds:
                status = STATE_WARNING
                reasons.append(f"Extended eye closure ({closed_duration:.1f}s)")
            elif yawn_duration >= cfg.yawn_warning_seconds:
                status = STATE_WARNING
                reasons.append(f"Sustained yawning ({yawn_duration:.1f}s)")
            elif perclos >= cfg.perclos_warning and len(self._eye_history) >= 10:
                status = STATE_WARNING
                reasons.append(f"Elevated closure ratio (PERCLOS {perclos * 100:.0f}%)")

        if not reasons:
            if 0.0 < closed_duration <= cfg.blink_max_seconds:
                reasons.append("Normal blink detected (ignored)")
            else:
                reasons.append("Driver alert and attentive")

        if status == STATE_DROWSY and self._prev_status != STATE_DROWSY:
            self.drowsy_event_count += 1
            self.events.append({
                "time_s": round(timestamp, 2),
                "type": "DROWSY",
                "reason": "; ".join(reasons),
            })
        elif status == STATE_WARNING and self._prev_status == STATE_NORMAL:
            self.events.append({
                "time_s": round(timestamp, 2),
                "type": "WARNING",
                "reason": "; ".join(reasons),
            })

        self._prev_status = status

        # --- Smooth, interpretable risk score (0–100) ---
        eye_component = min(1.0, max(0.0, (closed_duration - cfg.blink_max_seconds) / max(0.3, cfg.eye_drowsy_seconds - cfg.blink_max_seconds))) * 60.0
        perclos_component = min(1.0, perclos / max(0.1, cfg.perclos_drowsy)) * 25.0
        yawn_component = min(1.0, yawn_duration / max(0.5, cfg.yawn_drowsy_seconds)) * 30.0
        risk_score = float(min(100.0, max(0.0, eye_component + perclos_component + yawn_component)))

        return TemporalSnapshot(
            timestamp=timestamp,
            status=status,
            risk_score=round(risk_score, 1),
            closed_duration=round(closed_duration, 2),
            yawn_duration=round(yawn_duration, 2),
            perclos=round(perclos, 3),
            yawn_rate=round(yawn_rate, 3),
            blink_count=self.blink_count,
            yawn_event_count=self.yawn_event_count,
            drowsy_event_count=self.drowsy_event_count,
            reasons=reasons,
        )

    def _prune_history(self, timestamp: float) -> None:
        cutoff = timestamp - self.config.window_seconds
        while self._eye_history and self._eye_history[0][0] < cutoff:
            self._eye_history.popleft()
        while self._yawn_history and self._yawn_history[0][0] < cutoff:
            self._yawn_history.popleft()

    @staticmethod
    def _fraction(history: Deque[Tuple[float, bool]]) -> float:
        if not history:
            return 0.0
        return sum(1 for _, flag in history if flag) / len(history)
