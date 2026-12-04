"""Pure timeline math: scene counts, durations, crossfade-aware timelines, SRT.

Everything here is side-effect free so it can be unit tested without FFmpeg,
models or network access.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

MIN_SCENE_SEC = 2.0
MAX_SCENE_SEC = 14.0
DURATION_TOLERANCE = 0.10  # +/- 10% of the requested duration
DEFAULT_TRANSITION = 0.45


def plan_scene_count(total_sec: float) -> int:
    """Scene count scales with duration (10s ~ 3, 30s ~ 7, 1min ~ 12)."""
    if total_sec <= 12:
        return 3
    if total_sec <= 20:
        return 5
    if total_sec <= 35:
        return 7
    if total_sec <= 50:
        return 10
    if total_sec <= 75:
        return 12
    # longer videos: roughly one scene per 5-6 seconds, capped for sanity
    return max(3, min(90, int(round(total_sec / 5.5))))


def words_for_duration(duration_sec: float) -> int:
    """~2.5 spoken words per second."""
    return max(3, int(round(duration_sec * 2.5)))


def plan_durations(total_sec: float, count: int) -> list[float]:
    """Even, deterministic duration plan that sums exactly to total_sec."""
    if count <= 0:
        return []
    base = total_sec / count
    durations = [round(base, 2) for _ in range(count)]
    durations[-1] = round(total_sec - sum(durations[:-1]), 2)
    if durations[-1] <= 0:
        durations[-1] = round(base, 2)
    return durations


def scene_duration_bounds(total_sec: float) -> tuple[float, float]:
    """Allowed per-scene duration range for the duration validator."""
    lower = MIN_SCENE_SEC if total_sec >= 12 else 1.0
    upper = max(MAX_SCENE_SEC, math.ceil(total_sec / 3))
    return lower, upper


def total_duration(durations: Iterable[float]) -> float:
    return round(sum(float(d) for d in durations), 3)


def validate_durations(
    durations: Sequence[float], target_sec: float, tolerance: float = DURATION_TOLERANCE
) -> bool:
    if not durations or target_sec <= 0:
        return False
    total = total_duration(durations)
    return abs(total - target_sec) <= target_sec * tolerance + 0.01


def repair_durations(
    durations: Sequence[float],
    target_sec: float,
    tolerance: float = DURATION_TOLERANCE,
) -> list[float]:
    """Scale out-of-range durations so the total matches the target.

    Deterministic auto-repair used when a model returns a bad total; keeps every
    scene inside a sane per-scene range.
    """
    if not durations:
        return []
    if validate_durations(durations, target_sec, tolerance):
        return [round(float(d), 2) for d in durations]

    lower, upper = scene_duration_bounds(target_sec)
    values = [max(lower, min(upper, float(d))) for d in durations]
    scale = target_sec / sum(values)
    repaired = [round(max(lower, min(upper, d * scale)), 2) for d in values]

    # push the rounding residual onto the longest scene, then re-check bounds
    residual = round(target_sec - sum(repaired), 2)
    if abs(residual) > 0.001:
        idx = max(range(len(repaired)), key=lambda i: repaired[i])
        candidate = round(repaired[idx] + residual, 2)
        if lower <= candidate <= upper:
            repaired[idx] = candidate
        else:
            # fall back to a single uniform distribution
            repaired = plan_durations(target_sec, len(values))
    return repaired


def compute_timeline(
    durations: Sequence[float], transition: float = DEFAULT_TRANSITION
) -> list[dict]:
    """Scene start/end times for a crossfade-chained video.

    Consecutive clips overlap by `transition` seconds, so the next scene starts
    `transition` before the previous one ends.
    """
    transition = max(0.0, float(transition))
    timeline: list[dict] = []
    start = 0.0
    for i, dur in enumerate(durations):
        dur = float(dur)
        timeline.append(
            {
                "index": i,
                "start": round(start, 3),
                "end": round(start + dur, 3),
                "duration": round(dur, 3),
            }
        )
        start += dur
        if i < len(durations) - 1:
            start -= transition
    return timeline


def timeline_total(durations: Sequence[float], transition: float = DEFAULT_TRANSITION) -> float:
    if not durations:
        return 0.0
    tl = compute_timeline(durations, transition)
    return tl[-1]["end"]


def srt_timestamp(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def split_caption(text: str, max_chars: int = 84) -> list[str]:
    """Split narration into readable subtitle lines without cutting words."""
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]
    words = cleaned.split(" ")
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) > max_chars and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def build_srt(scenes: Sequence[dict], transition: float = DEFAULT_TRANSITION) -> str:
    """Build an SRT body from scenes carrying `narration` and `duration_sec`."""
    durations = [float(s.get("duration_sec", 0) or 0) for s in scenes]
    timeline = compute_timeline(durations, transition)
    blocks: list[str] = []
    counter = 1
    for scene, slot in zip(scenes, timeline):
        lines = split_caption(scene.get("narration", ""))
        if not lines:
            continue
        # end slightly before the overlap so captions do not collide
        end = max(slot["start"] + 0.4, slot["end"] - transition * 0.5)
        span = (end - slot["start"]) / max(1, len(lines))
        for i, line in enumerate(lines):
            a = slot["start"] + span * i
            b = slot["start"] + span * (i + 1)
            blocks.append(
                f"{counter}\n{srt_timestamp(a)} --> {srt_timestamp(b)}\n{line}\n"
            )
            counter += 1
    return "\n".join(blocks)


def fit_audio_durations(
    scenes: Sequence[dict],
    audio_lengths: Sequence[float],
    padding: float = 0.35,
    minimum: float = 1.2,
) -> list[float]:
    """Grow scene durations where narration is longer than the slot."""
    out: list[float] = []
    for scene, audio_len in zip(scenes, audio_lengths):
        planned = float(scene.get("duration_sec", 0) or 0)
        needed = float(audio_len) + padding
        out.append(round(max(planned, needed, minimum), 2))
    return out
