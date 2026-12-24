"""Structured session event logger and metrics summary helper."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Union

from src.behavior_detector import AlertEvent
from src.occlusion_handler import OcclusionHandler


class SessionLogger:
    """Stores AlertEvents during a monitoring session and saves a JSON log."""

    def __init__(self, source_label: str = "webcam") -> None:
        self.source_label = source_label
        self.started_at_iso = datetime.now(timezone.utc).isoformat()
        self.events: List[AlertEvent] = []

    def add_events(self, events: List[AlertEvent]) -> None:
        self.events.extend(events)

    def build_payload(self, session_duration_sec: float, occlusion_handler: OcclusionHandler) -> Dict[str, object]:
        counts = Counter(e.event_type for e in self.events)
        dropout_ratio = (
            occlusion_handler.total_dropout_frames / occlusion_handler.total_frames
            if occlusion_handler.total_frames > 0
            else 0.0
        )
        return {
            "session_started_utc": self.started_at_iso,
            "source": self.source_label,
            "duration_sec": round(session_duration_sec, 2),
            "stats": {
                "total_frames": occlusion_handler.total_frames,
                "dropout_frames": occlusion_handler.total_dropout_frames,
                "dropout_ratio": round(dropout_ratio, 4),
                "brief_occlusions_bridged": occlusion_handler.total_brief_occlusions,
                "sustained_occlusions": occlusion_handler.total_sustained_occlusions,
                "total_alerts": len(self.events),
                "alerts_by_type": dict(counts),
            },
            "events": [e.to_dict() for e in self.events],
        }

    def save_json(
        self,
        output_path: Union[str, Path],
        session_duration_sec: float,
        occlusion_handler: OcclusionHandler,
    ) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.build_payload(session_duration_sec, occlusion_handler)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path
