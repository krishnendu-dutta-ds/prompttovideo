"""Script shape helpers. Kept dependency-free so tests can use them directly."""

from __future__ import annotations

from typing import Any

REQUIRED_SCENE_FIELDS = ("id", "narration", "image_prompt", "keywords", "duration_sec")


def validate_script(data: Any) -> tuple[bool, str]:
    if not isinstance(data, dict):
        return False, "script must be an object"
    for key in ("title", "mood", "music_style", "keywords", "scenes"):
        if key not in data:
            return False, f"missing field: {key}"
    if not isinstance(data["keywords"], list):
        return False, "keywords must be a list"
    scenes = data["scenes"]
    if not isinstance(scenes, list) or not scenes:
        return False, "scenes must be a non-empty list"
    for i, scene in enumerate(scenes):
        if not isinstance(scene, dict):
            return False, f"scene {i} is not an object"
        for field in REQUIRED_SCENE_FIELDS:
            if field not in scene:
                return False, f"scene {i} missing {field}"
        if not str(scene["narration"]).strip():
            return False, f"scene {i} has empty narration"
        try:
            if float(scene["duration_sec"]) <= 0:
                return False, f"scene {i} has non-positive duration"
        except (TypeError, ValueError):
            return False, f"scene {i} duration is not a number"
    return True, "ok"
