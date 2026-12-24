"""Webcam-free end-to-end simulation demo.

Runs the full smoothing -> occlusion handler -> behavior detector -> logger ->
LLM/fallback summary pipeline using synthetic head-pose sequences so you can
verify and showcase the logic even without a camera.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List, Optional, Tuple

from src.behavior_detector import BehaviorDetector
from src.config import MonitorConfig
from src.event_logger import SessionLogger
from src.llm_reporter import generate_proctor_report
from src.occlusion_handler import OcclusionHandler


def generate_synthetic_stream(fps: int = 10) -> List[Tuple[float, Optional[Tuple[float, float, float]], str]]:
    """Create a 28-second synthetic exam timeline with realistic edge cases."""
    stream: List[Tuple[float, Optional[Tuple[float, float, float]], str]] = []
    t = 0.0
    dt = 1.0 / fps

    def add_segment(duration_sec: float, pose_fn) -> None:
        nonlocal t
        steps = int(round(duration_sec * fps))
        for i in range(steps):
            raw_pose, reason = pose_fn(i * dt)
            stream.append((t, raw_pose, reason))
            t += dt

    # 0-4s: Normal attentive posture with mild jitter
    add_segment(4.0, lambda s: ((1.5 * math.sin(s * 2.0), 1.0 * math.cos(s * 1.5), 0.5), ""))
    # 4-8s: Looking right (~30 deg) for 4 seconds -> should trigger LOOKING_RIGHT
    add_segment(4.0, lambda s: ((30.0 + math.sin(s * 3.0), 2.0, 1.0), ""))
    # 8-9s: Brief hand-over-face occlusion (1.0s) -> OCCLUDED_BRIEF, NO false alert
    add_segment(1.0, lambda _: (None, "hand_over_face_brief"))
    # 9-12s: Return to normal
    add_segment(3.0, lambda s: ((0.5 * math.sin(s), 0.5, 0.0), ""))
    # 12-17s: Repeated nodding (oscillating pitch +/- 18 deg) -> REPEATED_NODDING
    add_segment(5.0, lambda s: ((0.0, 18.0 * math.sin(2.0 * math.pi * 0.65 * s), 0.0), ""))
    # 17-20s: Normal posture
    add_segment(3.0, lambda s: ((0.0, 0.0, 0.0), ""))
    # 20-23.5s: Sustained face occlusion (3.5s) -> FACE_OCCLUDED alert
    add_segment(3.5, lambda _: (None, "camera_blocked_or_face_covered"))
    # 23.5-28s: Recovered attentive posture
    add_segment(4.5, lambda s: ((1.0 * math.sin(s), -0.5, 0.0), ""))

    return stream


def main() -> None:
    config = MonitorConfig()
    occlusion_handler = OcclusionHandler(config)
    behavior_detector = BehaviorDetector(config)
    logger = SessionLogger(source_label="synthetic_demo_simulation")

    stream = generate_synthetic_stream(fps=10)
    print("Running synthetic 28-second exam monitoring simulation...\n")

    for timestamp, raw_pose, reason in stream:
        tracking = occlusion_handler.process(timestamp, raw_pose, reason)
        new_events = behavior_detector.update(timestamp, tracking)
        if new_events:
            logger.add_events(new_events)
            for ev in new_events:
                print(f"[{ev.timestamp_sec:5.1f}s] ALERT -> {ev.event_type:<18} ({ev.severity}) | {ev.details}")

    session_duration = stream[-1][0] if stream else 0.0
    out_path = Path("logs") / "demo_simulation_events.json"
    saved_path = logger.save_json(out_path, session_duration, occlusion_handler)
    payload = json.loads(saved_path.read_text(encoding="utf-8"))

    print("\nSession Stats:")
    print(json.dumps(payload["stats"], indent=2))

    report, provider_used = generate_proctor_report(payload, provider="auto")
    print(f"\n=== Proctor Review Summary (provider: {provider_used}) ===")
    print(report)
    print(f"\nSaved simulation log to: {saved_path}")


if __name__ == "__main__":
    main()
