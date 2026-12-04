"""Script generation: outline first, then scenes in small batches.

Small models (3B Q4) cannot emit a valid 14-scene JSON document in one shot, so
we ask for an outline, then for 3-6 scenes at a time, and repair the result.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from . import planning
from .providers import AllProvidersFailed
from .utils import json_loads_lenient

SCHEMA_HELP = """{"title": string, "mood": string, "music_style": string, "keywords": [string], "scenes": [{"id": int, "narration": string, "image_prompt": string, "keywords": [string], "duration_sec": number}]}"""

OUTLINE_SYSTEM = (
    "You are a short-form video script planner. You answer ONLY with valid JSON. "
    "No prose, no markdown fences, no comments."
)

SCENE_SYSTEM = (
    "You write scenes for a narrated short video. Answer ONLY with valid JSON "
    "matching the requested schema. No prose, no markdown fences."
)


def _short_history(scenes: list[dict], count: int = 2) -> str:
    recent = scenes[-count:]
    if not recent:
        return "(this is the opening)"
    return "\n".join(f"- {s.get('narration', '')[:180]}" for s in recent)


def build_outline_prompt(prompt: str, duration: float, language: str, style: str) -> str:
    return f"""Topic prompt: {prompt}
Target length: {duration:.0f} seconds. Language for narration: {language}. Visual style: {style}.

Write the video concept. Return JSON exactly like:
{{"title": "short punchy title", "mood": "one word (calm/epic/upbeat/sad/mysterious/warm/funny)", "music_style": "e.g. ambient piano, cinematic orchestral, lo-fi beat", "keywords": ["6-10 search keywords for tags and stock images"]}}

Rules: title under 60 characters. keywords are single words or short phrases, no hashtags. Everything in {language} except the music_style (English)."""


def build_scenes_prompt(
    *,
    prompt: str,
    outline: dict,
    batch_ids: list[int],
    batch_durations: list[float],
    previous: list[dict],
    language: str,
    style: str,
    total_scenes: int,
) -> str:
    dur_lines = "\n".join(
        f"- scene {sid}: {dur:.1f} seconds (~{planning.words_for_duration(dur)} words of narration)"
        for sid, dur in zip(batch_ids, batch_durations)
    )
    return f"""Video: "{outline.get('title', '')}" - mood: {outline.get('mood', '')}. Original request: {prompt}
Visual style: {style}. Narration language: {language}. Total scenes in the video: {total_scenes}.
Already written narration (continue the story, do not repeat it):
{_short_history(previous)}

Write these scenes:
{dur_lines}

Return JSON exactly like:
{{"scenes": [{{"id": {batch_ids[0]}, "narration": "spoken text, no stage directions", "image_prompt": "single vivid visual description, no text in image", "keywords": ["3-5 visual keywords"], "duration_sec": {batch_durations[0]:.1f}}}]}}

Rules:
- narration is spoken aloud: natural sentences, no scene numbers, no emoji, no quotes around it.
- keep each narration within the word budget above.
- image_prompt describes ONE frame: subject, setting, lighting, camera. Never ask for text/letters/watermarks.
- duration_sec must equal the value listed for that scene.
- exactly {len(batch_ids)} scenes, ids {batch_ids[0]}..{batch_ids[-1]}."""


def coerce_script(data: Any, fallback_title: str, target_duration: float) -> dict:
    """Normalise whatever the model produced into our script shape."""
    if isinstance(data, list):
        data = {"scenes": data}
    if not isinstance(data, dict):
        data = {}

    def as_list(value: Any) -> list:
        if isinstance(value, list):
            return value
        if isinstance(value, str) and value.strip():
            return [v.strip() for v in re.split(r"[,\n]", value) if v.strip()]
        return []

    scenes_in = data.get("scenes") or data.get("scene") or []
    if not isinstance(scenes_in, list):
        scenes_in = []
    scenes: list[dict] = []
    for i, raw in enumerate(scenes_in[:90]):
        if not isinstance(raw, dict):
            continue
        narration = str(
            raw.get("narration") or raw.get("text") or raw.get("voiceover") or ""
        ).strip()
        image_prompt = str(
            raw.get("image_prompt") or raw.get("image") or raw.get("visual") or narration
        ).strip()
        if not narration and not image_prompt:
            continue
        try:
            dur = float(raw.get("duration_sec") or raw.get("duration") or 0)
        except (TypeError, ValueError):
            dur = 0.0
        scenes.append(
            {
                "id": i + 1,
                "narration": narration or image_prompt,
                "image_prompt": image_prompt or narration,
                "keywords": [str(k) for k in as_list(raw.get("keywords"))][:8],
                "duration_sec": round(max(1.0, dur), 2) if dur else 0.0,
            }
        )

    if not scenes:
        raise ValueError("model returned no usable scenes")

    durations = [s["duration_sec"] for s in scenes]
    if any(d <= 0 for d in durations):
        even = planning.plan_durations(target_duration, len(scenes))
        for scene, dur in zip(scenes, even):
            if scene["duration_sec"] <= 0:
                scene["duration_sec"] = dur
        durations = [s["duration_sec"] for s in scenes]

    keyword_list = [str(k) for k in as_list(data.get("keywords"))][:12]
    if not keyword_list:
        keyword_list = [w for w in re.findall(r"[A-Za-z]{4,}", " ".join(s["image_prompt"] for s in scenes))][:8]

    return {
        "title": str(data.get("title") or fallback_title).strip()[:90] or fallback_title,
        "mood": str(data.get("mood") or "cinematic").strip().lower()[:40],
        "music_style": str(data.get("music_style") or "ambient cinematic").strip()[:80],
        "keywords": keyword_list,
        "scenes": scenes,
    }


def generate_script(
    *,
    prompt: str,
    duration: float,
    language: str,
    style: str,
    chain,
    profile: str = "low",
    log: Callable[[str], None] = lambda msg: None,
    on_switch: Callable[[str, str], None] | None = None,
) -> dict:
    """Outline -> batched scenes -> duration validation/repair."""
    n = planning.plan_scene_count(duration)
    planned = planning.plan_durations(duration, n)
    log(f"Script plan: {n} scenes, {duration:.0f}s total.")

    def ask(system: str, user: str, max_tokens: int, temperature: float) -> str:
        """Ask the chain; a dead/rate-limited provider never kills the script."""
        try:
            return chain.call(
                "complete", system, user, max_tokens=max_tokens,
                temperature=temperature, json_mode=True, on_switch=on_switch,
            )
        except AllProvidersFailed as exc:
            log(f"No LLM answered ({str(exc)[:160]}) - continuing with a simple draft.")
            return ""

    outline_raw = ask(
        OUTLINE_SYSTEM, build_outline_prompt(prompt, duration, language, style), 500, 0.9
    )
    try:
        outline = json_loads_lenient(outline_raw)
        if not isinstance(outline, dict):
            raise ValueError("outline is not an object")
    except ValueError:
        log("Outline JSON was invalid - continuing with defaults.")
        outline = {}
    outline = {
        "title": str(outline.get("title") or prompt[:60]),
        "mood": str(outline.get("mood") or "cinematic"),
        "music_style": str(outline.get("music_style") or "ambient cinematic"),
        "keywords": [str(k) for k in (outline.get("keywords") or [])][:12],
    }
    log(f"Title: {outline['title']} | mood: {outline['mood']} | music: {outline['music_style']}")

    batch_size = 3 if profile == "low" else 5
    scenes: list[dict] = []
    next_id = 1
    guard = 0
    while len(scenes) < n and guard < n + 4:
        guard += 1
        remaining = n - len(scenes)
        take = min(batch_size, remaining)
        ids = list(range(next_id, next_id + take))
        durations = planned[len(scenes) : len(scenes) + take]
        user = build_scenes_prompt(
            prompt=prompt,
            outline=outline,
            batch_ids=ids,
            batch_durations=durations,
            previous=scenes,
            language=language,
            style=style,
            total_scenes=n,
        )
        raw = ask(SCENE_SYSTEM, user, 180 + 130 * take, 0.85)
        parsed = None
        if raw:
            try:
                parsed = coerce_script(json_loads_lenient(raw), outline["title"], duration)
            except ValueError as exc:
                log(f"Scene batch {ids[0]}-{ids[-1]} invalid ({exc}); retrying compactly.")
                retry_user = (
                    user + "\n\nIMPORTANT: previous answer was not valid JSON. "
                    "Return only the JSON object."
                )
                raw = ask(SCENE_SYSTEM, retry_user, 180 + 130 * take, 0.6)
                if raw:
                    try:
                        parsed = coerce_script(json_loads_lenient(raw), outline["title"], duration)
                    except ValueError:
                        parsed = None
        if not parsed:
            log("Model could not produce this batch - generating a light fallback batch.")
            parsed = {
                "scenes": [
                    {
                        "id": 0,
                        "narration": f"{prompt.strip().rstrip('.')}. Part {len(scenes) + i + 1}.",
                        "image_prompt": f"{outline['title']}, {style}, {prompt}",
                        "keywords": [],
                        "duration_sec": durations[i],
                    }
                    for i in range(take)
                ]
            }

        for scene, dur, sid in zip(parsed["scenes"][:take], durations, ids):
            scene["id"] = sid
            scene["duration_sec"] = round(float(scene["duration_sec"]) if scene["duration_sec"] else dur, 2)
            scenes.append(scene)
        next_id = len(scenes) + 1
        log(f"Scenes written: {len(scenes)}/{n}")

    scenes = scenes[:n]
    for i, scene in enumerate(scenes, start=1):
        scene["id"] = i
        if not scene["narration"].strip():
            scene["narration"] = f"{outline['title']}. Scene {i}."
        if not scene["image_prompt"].strip():
            scene["image_prompt"] = f"{scene['narration'][:160]}, {style}"

    raw_durations = [s["duration_sec"] for s in scenes]
    if not planning.validate_durations(raw_durations, duration):
        repaired = planning.repair_durations(raw_durations, duration)
        log(
            f"Duration mismatch ({planning.total_duration(raw_durations):.1f}s vs {duration:.0f}s target) "
            "- auto-repaired."
        )
        for scene, dur in zip(scenes, repaired):
            scene["duration_sec"] = dur

    script = {
        "title": outline["title"],
        "mood": outline["mood"],
        "music_style": outline["music_style"],
        "keywords": outline["keywords"],
        "scenes": scenes,
        "duration_sec": duration,
        "language": language,
        "style": style,
        "prompt": prompt,
    }
    total = planning.total_duration([s["duration_sec"] for s in scenes])
    log(f"Script ready: {len(scenes)} scenes, {total:.1f}s of planned narration.")
    return script


def script_to_srt(script: dict, transition: float = planning.DEFAULT_TRANSITION) -> str:
    return planning.build_srt(script.get("scenes", []), transition)


def keywords_text(script: dict) -> str:
    lines = ["# Keywords", "", "## Global", ", ".join(script.get("keywords", [])), ""]
    lines.append("## Per scene")
    for scene in script.get("scenes", []):
        lines.append(f"{scene.get('id')}. {', '.join(scene.get('keywords', [])) or '-'}")
    lines.append("")
    lines.append(f"# Title\n{script.get('title', '')}")
    lines.append(f"\n# Mood\n{script.get('mood', '')}")
    lines.append(f"\n# Music style\n{script.get('music_style', '')}")
    return "\n".join(lines)


def dump_script(script: dict) -> str:
    return json.dumps(script, indent=2, ensure_ascii=False)
