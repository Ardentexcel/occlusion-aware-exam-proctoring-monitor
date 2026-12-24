# Occlusion-Aware Exam Proctoring Monitor

A lightweight, real-time Computer Vision + LLM tool built with **Python, OpenCV, MediaPipe, NumPy**, and pluggable **LLM summarization** (OpenAI API, local Ollama, or offline fallback).

It estimates 3D head orientation (**yaw, pitch, roll**) from a standard webcam or video file, handles **face occlusion** gracefully without firing misleading gaze alerts, flags sustained attention anomalies (looking away, looking down, repeated nodding), and summarizes timestamped events into a concise review report for a **human proctor**.

> **Design principle:** This tool **never** labels a student as "cheating." Head turns, nodding, or occlusions often have innocent causes (thinking, posture, coughing, lighting, scratch paper). All flags are strictly for **human-in-the-loop review**.

---

## Architecture

```mermaid
flowchart LR
    A["Webcam / Video Frame"] --> B["MediaPipe Face Mesh / FaceLandmarker"]
    B --> C["OpenCV solvePnP (Yaw, Pitch, Roll)"]
    C --> D["Kalman + EMA Smoother"]
    D --> E["Occlusion Handler<br/>(Brief Bridge vs. FACE_OCCLUDED)"]
    E --> F["Rolling-Window Behavior Detector<br/>(Gaze Hold & Repeated Nodding)"]
    F --> G["JSON Event Logger"]
    G --> H["LLM Proctor Review Summary<br/>(OpenAI / Ollama / Fallback)"]
```

---

## Key Features

- **3D Head Pose Estimation (`src/head_pose.py`):** Uses 6 stable facial landmarks with `cv2.solvePnP` to compute yaw (left/right), pitch (up/down nodding), and roll (tilt), plus **neutral-pose auto-calibration** so slightly tilted laptop webcams still center near `(0, 0, 0)`.
- **Occlusion-Aware Tracking (`src/occlusion_handler.py` & `src/smoothing.py`):**
  - **Brief dropout (< 1.5s):** Bridged via velocity-damped Kalman prediction (`OCCLUDED_BRIEF`) — pauses gaze timers to avoid false positives when a hand briefly crosses the face.
  - **Sustained dropout (≥ 1.5s):** Emits a dedicated **`FACE_OCCLUDED`** alert instead of mislabeling visibility loss as looking away.
  - Also detects partial tracking loss when key landmarks leave the frame bounds.
- **Debounced Behavior Rules (`src/behavior_detector.py`):**
  - Prolonged `LOOKING_LEFT` / `LOOKING_RIGHT` / `LOOKING_DOWN` / `LOOKING_UP` (hold-duration threshold prevents single-frame flicker).
  - `REPEATED_NODDING` via pitch peak-reversal detection inside a rolling 5-second window.
- **Dual MediaPipe API Support (`src/landmark_detector.py`):** Works with `mp.solutions.face_mesh` (pinned `mediapipe < 0.10.30`) and falls back automatically to MediaPipe Tasks `FaceLandmarker` on newer releases.
- **LLM Proctor Summary (`src/llm_reporter.py`):** Turns structured session logs into a neutral review brief via **OpenAI API**, local **Ollama**, or a built-in deterministic fallback.
- **Webcam-Free Verification:** Includes `demo_simulate.py` and `tests/test_pipeline.py` using Python stdlib only.

---

## Project Structure

```text
occlusion-aware-exam-proctoring-monitor/
├── main.py                      # CLI entrypoint (webcam, video, report-only)
├── demo_simulate.py             # Webcam-free 28s synthetic pipeline demo
├── requirements.txt             # Pinned CV dependencies
├── .env.example                 # Optional OpenAI / Ollama env config
├── sample_data/
│   └── sample_events.json       # Example session log for instant report testing
├── src/
│   ├── config.py                # Thresholds, windows, and smoothing params
│   ├── landmark_detector.py     # MediaPipe Face Mesh / Tasks wrapper
│   ├── head_pose.py             # cv2.solvePnP 3D pose + neutral calibration
│   ├── smoothing.py             # Scalar Kalman filter + EMA PoseSmoother
│   ├── occlusion_handler.py     # Brief bridge vs. sustained FACE_OCCLUDED state machine
│   ├── behavior_detector.py     # Gaze hold & repeated nodding detector
│   ├── event_logger.py          # JSON event & stability stats logger
│   ├── llm_reporter.py          # OpenAI / Ollama / fallback summary generator
│   └── overlay.py               # OpenCV HUD overlay
└── tests/
    └── test_pipeline.py         # Unit tests (stdlib unittest)
```

---

## Quick Start

### 1. Create a virtual environment & install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate      # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Run the unit tests & webcam-free simulation (no extra packages needed)

```bash
python3 -m unittest discover -s tests -v
python3 demo_simulate.py
```

### 3. Run live webcam monitoring

```bash
python3 main.py --generate-report
```

**Live window hotkeys:**
- `q` — quit and save session JSON log
- `c` — recalibrate neutral head pose
- `o` — toggle **simulated occlusion** on/off (great for live demos!)

### 4. Run on a recorded video or existing log

```bash
# Headless video processing + summary report
python3 main.py --source path/to/video.mp4 --no-display --generate-report

# Summarize the bundled sample log
python3 main.py --report-only sample_data/sample_events.json --llm-provider auto
```

### 5. Enable an LLM provider (optional)

Copy `.env.example` to `.env` and set **either**:
- **OpenAI:** `OPENAI_API_KEY=...` (default model: `gpt-4o-mini`)
- **Local Ollama (free/private):** `OLLAMA_MODEL=llama3.2` (default URL: `http://localhost:11434`)

If neither is configured, the script transparently uses `rule_based_fallback` so every command still runs end-to-end.

---

## Sample Output (`python3 demo_simulate.py`)

```text
[  4.1s] ALERT -> LOOKING_RIGHT      (MEDIUM) | Sustained looking right (yaw=+30.0 deg, pitch=+2.0 deg)
[ 15.1s] ALERT -> REPEATED_NODDING   (MEDIUM) | Detected 4 pitch reversals (>= 8 deg) within 5.0s window
[ 20.0s] ALERT -> FACE_OCCLUDED      (HIGH)   | Sustained face occlusion / visibility loss (camera_blocked_or_face_covered)
```

Notice that the **1.0s hand-over-face dropout** at `8.0–9.0s` is bridged as `OCCLUDED_BRIEF` with **no false positive alert**, while the **3.5s sustained block** at `20.0s` triggers a dedicated `FACE_OCCLUDED` review flag.

---

## Limitations & Ethical Considerations

- Head pose is **not** eye-gaze tracking: a student looking down at scratch paper or turning toward a dual-monitor setup can trigger alerts.
- Extreme lighting, heavy glasses/masks, or off-axis webcams reduce landmark accuracy.
- `sEMG` / biometric hardware is intentionally out of scope for standard webcam proctoring.
- Designed strictly as a **decision-support aid for human proctors**, never for automated grading or penalties.

---

## Push to GitHub

1. Create a new empty repository on GitHub (e.g., `occlusion-aware-exam-proctoring-monitor`).
2. From inside this project folder, run:

```bash
git init
git add .
git commit -m "Initial commit: occlusion-aware exam proctoring monitor"
git branch -M main
git remote add origin https://github.com/<your-username>/occlusion-aware-exam-proctoring-monitor.git
git push -u origin main
```
