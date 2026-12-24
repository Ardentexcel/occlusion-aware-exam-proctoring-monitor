"""LLM proctor review summary generator (OpenAI API, local Ollama, or offline fallback)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Dict, List, Optional, Tuple


SYSTEM_PROMPT = (
    "You are an assistant helping a human exam proctor review automated webcam attention flags. "
    "Be objective and neutral: never accuse a student of cheating. Mention that head-pose and "
    "occlusion alerts can have innocent causes (notes, lighting, posture, coughing) and simply "
    "highlight timestamped moments worth human review in 3-5 concise bullet points plus a "
    "one-line overall review priority (Low / Medium / High)."
)


def _format_timestamp(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def build_prompt(session_data: Dict[str, object]) -> str:
    stats = session_data.get("stats", {})
    events = session_data.get("events", [])
    compact_lines = [
        f"Session duration: {session_data.get('duration_sec', 0)}s",
        f"Stats: {json.dumps(stats)}",
        "Events:",
    ]
    if isinstance(events, list) and events:
        for ev in events:
            if isinstance(ev, dict):
                ts = _format_timestamp(float(ev.get("timestamp_sec", 0)))
                compact_lines.append(
                    f"- [{ts}] {ev.get('event_type')} "
                    f"(duration={ev.get('duration_sec')}s, severity={ev.get('severity')}): {ev.get('details')}"
                )
    else:
        compact_lines.append("- None")
    return "\n".join(compact_lines)


def _call_openai(prompt: str, api_key: str, model: str) -> str:
    url = "https://api.openai.com/v1/chat/completions"
    body = json.dumps(
        {
            "model": model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip()


def _call_ollama(prompt: str, base_url: str, model: str) -> str:
    url = f"{base_url.rstrip('/')}/api/generate"
    body = json.dumps(
        {
            "model": model,
            "prompt": f"{SYSTEM_PROMPT}\n\n{prompt}",
            "stream": False,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data.get("response", "")).strip()


def _rule_based_summary(session_data: Dict[str, object]) -> str:
    stats = session_data.get("stats", {})
    events: List[Dict[str, object]] = session_data.get("events", [])  # type: ignore[assignment]
    duration = float(session_data.get("duration_sec", 0))
    brief_occ = int(stats.get("brief_occlusions_bridged", 0)) if isinstance(stats, dict) else 0
    sustained_occ = int(stats.get("sustained_occlusions", 0)) if isinstance(stats, dict) else 0

    if not events:
        return (
            f"Session Summary ({_format_timestamp(duration)} total)\n"
            "- No sustained gaze deviations, repeated nodding, or face occlusions were flagged.\n"
            f"- Brief tracking dropouts bridged smoothly: {brief_occ}.\n"
            "- Review Priority: Low (routine spot-check only)."
        )

    high_count = sum(1 for e in events if e.get("severity") == "HIGH")
    med_count = sum(1 for e in events if e.get("severity") == "MEDIUM")
    priority = "High" if high_count > 0 or len(events) >= 4 else ("Medium" if med_count > 0 else "Low")

    lines = [
        f"Session Summary ({_format_timestamp(duration)} total, {len(events)} alert(s) for human review)",
        f"- Tracking stability: {brief_occ} brief occlusion(s) smoothed; {sustained_occ} sustained occlusion alert(s).",
    ]
    for ev in events[:6]:
        ts = _format_timestamp(float(ev.get("timestamp_sec", 0)))
        ev_type = str(ev.get("event_type", "EVENT")).replace("_", " ").title()
        ev_dur = float(ev.get("duration_sec", 0))
        lines.append(f"- [{ts}] {ev_type} ({ev_dur:.1f}s) — check clip for benign context (lighting, posture, notes).")
    if len(events) > 6:
        lines.append(f"- ...and {len(events) - 6} additional event(s) in the JSON log.")
    lines.append(f"- Review Priority: {priority} (automated flag only; requires human proctor verification).")
    return "\n".join(lines)


def generate_proctor_report(
    session_data: Dict[str, object],
    provider: str = "auto",
) -> Tuple[str, str]:
    """Generate a proctor review summary.

    Returns (report_text, provider_used) where provider_used is one of:
    "openai", "ollama", or "rule_based_fallback".
    """
    prompt = build_prompt(session_data)
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
    ollama_model = os.getenv("OLLAMA_MODEL", "llama3.2").strip()

    chosen = provider.lower().strip()

    if chosen in ("openai", "auto") and api_key:
        try:
            return _call_openai(prompt, api_key, openai_model), "openai"
        except (urllib.error.URLError, KeyError, TimeoutError, json.JSONDecodeError) as exc:
            if chosen == "openai":
                return f"[OpenAI unavailable: {exc}]\n\n{_rule_based_summary(session_data)}", "rule_based_fallback"

    if chosen == "ollama" or (chosen == "auto" and os.getenv("OLLAMA_MODEL")):
        try:
            return _call_ollama(prompt, ollama_url, ollama_model), "ollama"
        except (urllib.error.URLError, KeyError, TimeoutError, json.JSONDecodeError) as exc:
            if chosen == "ollama":
                return f"[Ollama unavailable: {exc}]\n\n{_rule_based_summary(session_data)}", "rule_based_fallback"

    return _rule_based_summary(session_data), "rule_based_fallback"
