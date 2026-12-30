"""Temporal drowsiness analysis state machine for DriveAware AI.

Tracks driver eye closure and yawning over real elapsed time (not raw frame counts)
to filter brief closures and keep timing consistent across varying frame rates.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Tuple

from .config import MonitoringConfig


STATE_UNKNOWN = "UNKNOWN"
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
            # An unobserved interval cannot be part of a blink or a sustained event.
            self._eye_closed_start = self._yawn_start = None
            self._yawn_counted_this_episode = False
            self._prev_status = STATE_UNKNOWN
            self._eye_history.clear()
            self._yawn_history.clear()
            return TemporalSnapshot(
                timestamp=timestamp,
                status=STATE_UNKNOWN,
                risk_score=0.0,
                closed_duration=0.0,
                yawn_duration=0.0,
                perclos=0.0,
                yawn_rate=0.0,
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

        # Let a few seconds accumulate before using the ratio for alerts.
        # Otherwise one normal blink at startup could fill the entire window.
        ready = timestamp - self._eye_history[0][0] >= min(5.0, cfg.window_seconds)

        # --- Determine driver monitoring state (ignore brief normal blinks) ---
        reasons: List[str] = []
        status = STATE_NORMAL

        if closed_duration >= cfg.eye_drowsy_seconds:
            status = STATE_DROWSY
            reasons.append(f"Eyes closed for {closed_duration:.1f}s")
        elif perclos >= cfg.perclos_drowsy and ready:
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
            elif perclos >= cfg.perclos_warning and ready:
                status = STATE_WARNING
                reasons.append(f"Elevated closure ratio (PERCLOS {perclos * 100:.0f}%)")

        if not reasons:
            if 0.0 < closed_duration <= cfg.blink_max_seconds:
                reasons.append("Brief eye closure")
            else:
                reasons.append("No sustained fatigue signs")

        if status == STATE_DROWSY and self._prev_status != STATE_DROWSY:
            self.drowsy_event_count += 1
            self.events.append({
                "time_s": round(timestamp, 2),
                "type": "DROWSY",
                "reason": "; ".join(reasons),
            })
        elif status == STATE_WARNING and self._prev_status in (STATE_NORMAL, STATE_UNKNOWN):
            self.events.append({
                "time_s": round(timestamp, 2),
                "type": "WARNING",
                "reason": "; ".join(reasons),
            })

        self._prev_status = status

        # --- Smooth, interpretable risk score (0–100) ---
        eye_component = min(1.0, max(0.0, (closed_duration - cfg.blink_max_seconds) / max(0.3, cfg.eye_drowsy_seconds - cfg.blink_max_seconds))) * 60.0
        perclos_component = min(1.0, perclos / max(0.1, cfg.perclos_drowsy)) * 25.0 if ready else 0.0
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
        for history in (self._eye_history, self._yawn_history):
            # Keep the sample in effect at the left edge of the window.
            while len(history) > 1 and history[1][0] <= cutoff:
                history.popleft()

    def _fraction(self, history: Deque[Tuple[float, bool]]) -> float:
        """Integrate each observation until the next, even at uneven frame rates."""
        end = history[-1][0]
        start = max(history[0][0], end - self.config.window_seconds)
        if end <= start:
            return 0.0
        active = 0.0
        prev, flag = history[0]
        for ts, next_flag in list(history)[1:]:
            if flag:
                active += ts - max(start, prev)
            prev, flag = ts, next_flag
        return active / (end - start)
