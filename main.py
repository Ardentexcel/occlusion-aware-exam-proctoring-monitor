"""CLI entrypoint for the Occlusion-Aware Exam Proctoring Monitor.

Examples:
  # Live webcam monitoring (press 'q' to quit, 'c' to recalibrate, 'o' to test occlusion)
  python main.py

  # Run on a recorded video file and generate an LLM/fallback summary report
  python main.py --source path/to/video.mp4 --no-display --generate-report

  # Generate a summary directly from an existing session JSON log
  python main.py --report-only sample_data/sample_events.json --llm-provider auto
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from src.behavior_detector import BehaviorDetector
from src.config import MonitorConfig
from src.event_logger import SessionLogger
from src.llm_reporter import generate_proctor_report
from src.occlusion_handler import OcclusionHandler


def _load_dotenv_if_available() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Occlusion-Aware Exam Proctoring Monitor (OpenCV + MediaPipe + LLM)"
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Camera index (e.g., 0) or path to a video file.",
    )
    parser.add_argument(
        "--output-log",
        default="",
        help="Path to save session JSON log (defaults to logs/session_<timestamp>.json).",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run headless without opening an OpenCV window.",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=0.0,
        help="Optional time limit in seconds (0 = run until video ends or 'q' is pressed).",
    )
    parser.add_argument(
        "--simulate-occlusion",
        action="store_true",
        help="Start with simulated face occlusion enabled (useful for testing).",
    )
    parser.add_argument(
        "--generate-report",
        action="store_true",
        help="Generate a proctor review summary after the session finishes.",
    )
    parser.add_argument(
        "--report-only",
        default="",
        help="Skip camera/video processing and summarize an existing session JSON log.",
    )
    parser.add_argument(
        "--llm-provider",
        default="auto",
        choices=("auto", "openai", "ollama", "fallback"),
        help="LLM backend used for the proctor summary report.",
    )
    parser.add_argument(
        "--yaw-threshold",
        type=float,
        default=22.0,
        help="Yaw angle threshold (degrees) for looking left/right.",
    )
    parser.add_argument(
        "--pitch-down-threshold",
        type=float,
        default=18.0,
        help="Pitch angle threshold (degrees) for looking down.",
    )
    return parser.parse_args()


def _print_and_save_report(session_data: dict, provider: str, save_path: Optional[Path] = None) -> None:
    report_text, provider_used = generate_proctor_report(session_data, provider=provider)
    header = f"\n=== Proctor Review Summary (provider: {provider_used}) ==="
    print(header)
    print(report_text)
    print("=" * len(header.strip()))
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(f"{report_text}\n", encoding="utf-8")
        print(f"Saved summary report to: {save_path}")


def run_report_only(json_path: str, provider: str) -> int:
    path = Path(json_path)
    if not path.exists():
        print(f"Error: log file not found: {path}", file=sys.stderr)
        return 1
    session_data = json.loads(path.read_text(encoding="utf-8"))
    report_path = path.with_name(f"{path.stem}_report.txt")
    _print_and_save_report(session_data, provider, report_path)
    return 0


def run_monitor(args: argparse.Namespace) -> int:
    try:
        import cv2
    except ImportError:
        print(
            "Missing OpenCV. Install dependencies first:\n"
            "  pip install -r requirements.txt\n"
            "Or run the webcam-free simulation right now:\n"
            "  python3 demo_simulate.py",
            file=sys.stderr,
        )
        return 1

    from src.head_pose import HeadPoseEstimator
    from src.landmark_detector import FaceLandmarkDetector
    from src.overlay import draw_hud

    config = MonitorConfig(
        yaw_threshold_deg=args.yaw_threshold,
        pitch_down_threshold_deg=args.pitch_down_threshold,
    )

    is_webcam = args.source.isdigit()
    capture_src = int(args.source) if is_webcam else args.source
    cap = cv2.VideoCapture(capture_src)
    if not cap.isOpened():
        print(f"Error: could not open video source '{args.source}'.", file=sys.stderr)
        return 1

    detector = FaceLandmarkDetector()
    print(f"MediaPipe backend: {detector.backend_name}")
    pose_estimator = HeadPoseEstimator(
        calibration_frames=config.calibration_frames,
        min_inframe_ratio=config.min_inframe_landmark_ratio,
    )
    occlusion_handler = OcclusionHandler(config)
    behavior_detector = BehaviorDetector(config)
    logger = SessionLogger(source_label=f"camera:{args.source}" if is_webcam else args.source)

    simulated_occlusion = args.simulate_occlusion
    start_time = time.monotonic()
    prev_frame_time = start_time
    fps = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            now = time.monotonic()
            elapsed = now - start_time
            if args.max_seconds > 0 and elapsed >= args.max_seconds:
                break

            dt = max(1e-3, now - prev_frame_time)
            prev_frame_time = now
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)

            if is_webcam:
                frame = cv2.flip(frame, 1)

            raw_pose = None
            nose_pt = None
            nose_end_pt = None
            missing_reason = ""

            if simulated_occlusion:
                missing_reason = "simulated_occlusion"
            else:
                landmarks, det_reason = detector.detect(frame)
                if landmarks is None:
                    missing_reason = det_reason
                else:
                    raw_pose, nose_pt, nose_end_pt, pose_reason = pose_estimator.estimate(
                        landmarks, frame.shape[:2]
                    )
                    missing_reason = pose_reason

            tracking = occlusion_handler.process(elapsed, raw_pose, missing_reason)
            new_events = behavior_detector.update(elapsed, tracking)
            if new_events:
                logger.add_events(new_events)
                for ev in new_events:
                    print(f"[{ev.timestamp_sec:6.1f}s] {ev.event_type} ({ev.severity}): {ev.details}")

            if not args.no_display:
                hud = draw_hud(
                    frame,
                    tracking=tracking,
                    active_flags=behavior_detector.active_flags,
                    fps=fps,
                    calibrated=pose_estimator.is_calibrated,
                    nose_pt=nose_pt,
                    nose_end_pt=nose_end_pt,
                    simulated_occlusion=simulated_occlusion,
                )
                cv2.imshow("Occlusion-Aware Exam Proctoring Monitor", hud)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("c"):
                    pose_estimator.reset_calibration()
                    occlusion_handler.reset_smoother()
                    print("Recalibrating neutral head pose...")
                if key == ord("o"):
                    simulated_occlusion = not simulated_occlusion
                    print(f"Simulated occlusion: {'ON' if simulated_occlusion else 'OFF'}")
    except KeyboardInterrupt:
        print("\nInterrupted by user; saving session log...")
    finally:
        cap.release()
        detector.close()
        if not args.no_display:
            cv2.destroyAllWindows()

    session_duration = time.monotonic() - start_time
    if args.output_log:
        out_path = Path(args.output_log)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = Path("logs") / f"session_{stamp}.json"

    saved_log = logger.save_json(out_path, session_duration, occlusion_handler)
    print(f"\nSaved session log to: {saved_log}")

    if args.generate_report:
        session_data = json.loads(saved_log.read_text(encoding="utf-8"))
        report_path = saved_log.with_name(f"{saved_log.stem}_report.txt")
        _print_and_save_report(session_data, args.llm_provider, report_path)

    return 0


def main() -> int:
    _load_dotenv_if_available()
    args = parse_args()
    if args.report_only:
        return run_report_only(args.report_only, args.llm_provider)
    return run_monitor(args)


if __name__ == "__main__":
    raise SystemExit(main())
