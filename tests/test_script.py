"""Script normalisation from messy small-model output."""

import pytest

from app import planning
from app.providers import AllProvidersFailed, ProviderError
from app.schemas import validate_script
from app.scriptgen import coerce_script, generate_script, keywords_text


def test_coerce_handles_messy_model_output():
    raw = {
        "title": "The Lighthouse",
        "mood": "epic",
        "music_style": "orchestral",
        "keywords": "storm, sea, lighthouse",
        "scenes": [
            {"narration": "A storm gathers.", "image_prompt": "dark clouds over a cliff",
             "keywords": ["storm", "cliff"], "duration_sec": "4"},
            {"text": "The keeper climbs the stairs.", "visual": "spiral staircase, warm lamp",
             "duration_sec": 0},
        ],
    }
    script = coerce_script(raw, fallback_title="fallback", target_duration=10)
    assert script["title"] == "The Lighthouse"
    assert script["keywords"] == ["storm", "sea", "lighthouse"]
    assert len(script["scenes"]) == 2
    assert script["scenes"][0]["duration_sec"] == 4.0
    # zero durations get a planned value
    assert script["scenes"][1]["duration_sec"] > 0
    assert script["scenes"][1]["narration"].startswith("The keeper")
    assert script["scenes"][1]["image_prompt"].startswith("spiral staircase")
    assert [s["id"] for s in script["scenes"]] == [1, 2]


def test_coerce_rejects_empty_output():
    with pytest.raises(ValueError):
        coerce_script({"scenes": []}, "x", 10)


def test_coerce_accepts_bare_list():
    script = coerce_script(
        [{"narration": "Hello there.", "image_prompt": "sunrise", "duration_sec": 2}],
        "Title", 5,
    )
    assert script["scenes"][0]["narration"] == "Hello there."


def test_validate_script_catches_missing_fields():
    ok, reason = validate_script({"title": "x", "mood": "y", "music_style": "z",
                                  "keywords": [], "scenes": []})
    assert not ok and "scenes" in reason

    good = {
        "title": "x", "mood": "y", "music_style": "z", "keywords": ["a"],
        "scenes": [{"id": 1, "narration": "n", "image_prompt": "p",
                    "keywords": [], "duration_sec": 2}],
    }
    assert validate_script(good) == (True, "ok")


class FlakyChain:
    """Answers the outline, fails the first scene batch, then works again."""

    def __init__(self):
        self.calls = 0
        self.last_provider = "fake"

    def call(self, method, system, prompt, **kwargs):
        self.calls += 1
        if self.calls == 1:
            return '{"title": "Rain", "mood": "calm", "music_style": "piano", "keywords": ["rain"]}'
        if self.calls == 2:
            raise AllProvidersFailed([ProviderError("gemini", "HTTP 429: quota", kind="quota")], "complete")
        return '{"scenes": [{"id": 1, "narration": "A calm line.", "image_prompt": "rain on a roof", "keywords": ["rain"], "duration_sec": 2}]}'


def test_generate_script_survives_a_dead_provider():
    chain = FlakyChain()
    script = generate_script(
        prompt="rain at dawn", duration=10, language="English", style="cinematic",
        chain=chain, profile="low",
    )
    assert len(script["scenes"]) == planning.plan_scene_count(10)
    assert script["title"] == "Rain"
    assert all(s["narration"].strip() for s in script["scenes"])
    assert all(s["duration_sec"] > 0 for s in script["scenes"])


def test_keywords_text_contains_global_and_scene_tags():
    script = {
        "title": "T", "mood": "calm", "music_style": "piano",
        "keywords": ["sea", "calm"],
        "scenes": [{"id": 1, "keywords": ["waves"], "narration": "n",
                    "image_prompt": "p", "duration_sec": 2}],
    }
    text = keywords_text(script)
    assert "sea, calm" in text
    assert "1. waves" in text
    assert "# Title" in text
