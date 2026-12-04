"""API keys: persisted keys are seen immediately, and typed-but-unsaved keys work."""

import io
import urllib.error

from app import llm
from app.config import Settings


def make_settings(tmp_path, **values):
    settings = Settings(tmp_path / "settings.db")
    settings.update(values)
    return settings


def test_saved_key_is_visible_to_providers(tmp_path):
    settings = make_settings(tmp_path)
    assert settings.secret("gemini_key") == ""
    assert llm.GeminiLLM(settings.secret("gemini_key")).available is False

    settings.set("gemini_key", "AIzaSaved")

    assert settings.secret("gemini_key") == "AIzaSaved"
    assert llm.GeminiLLM(settings.secret("gemini_key")).available is True


def test_clearing_key_removes_it(tmp_path):
    settings = make_settings(tmp_path, gemini_key="AIzaSaved")
    settings.update({"gemini_key": None})
    assert settings.secret("gemini_key") == ""


def test_settings_are_masked_in_public_view(tmp_path):
    settings = make_settings(tmp_path, gemini_key="AIzaSaved")
    public = settings.public()
    assert public["gemini_key"] == ""
    assert public["_secrets_set"]["gemini_key"] is True


def test_gemini_falls_back_to_a_working_model(monkeypatch):
    """A dead/rate-limited model must not produce a placeholder script."""
    calls = []

    def fake_http_json(url, payload=None, headers=None, timeout=60, **kwargs):
        calls.append(url)
        if "gemini-4-hydrogen" in url:
            raise urllib.error.HTTPError(url, 503, "high demand", {}, io.BytesIO(b"busy"))
        return {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}

    monkeypatch.setattr(llm, "http_json", fake_http_json)
    provider = llm.GeminiLLM("AIzaTyped", "gemini-4-hydrogen")

    assert provider.complete("sys", "prompt") == "ok"
    assert len(calls) == 2
    assert provider.model == "gemini-3.5-flash-lite"


def test_gemini_switches_model_when_thinking_eats_the_budget(monkeypatch):
    """finish=MAX_TOKENS with no text must not end the job while a lite model works."""
    def fake_http_json(url, payload=None, headers=None, timeout=60, **kwargs):
        if "gemini-4-hydrogen" in url:
            return {"candidates": [{"content": {"parts": []}, "finishReason": "MAX_TOKENS"}]}
        return {"candidates": [{"content": {"parts": [{"text": "real text"}]},
                                "finishReason": "STOP"}]}

    monkeypatch.setattr(llm, "http_json", fake_http_json)
    provider = llm.GeminiLLM("AIzaTyped", "gemini-4-hydrogen")

    assert provider.complete("sys", "prompt", max_tokens=200) == "real text"
    assert provider.model == "gemini-3.5-flash-lite"


def test_test_endpoint_uses_typed_key_before_save(tmp_path, monkeypatch):
    """The Settings -> Test button must work on a key that is not saved yet."""
    settings = make_settings(tmp_path)
    sent = {}

    def fake_http_json(url, payload=None, headers=None, timeout=60, **kwargs):
        sent["url"] = url
        sent["headers"] = headers or {}
        return {"candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}]}

    monkeypatch.setattr(llm, "http_json", fake_http_json)

    result = llm.test_provider(
        settings,
        "gemini",
        overrides={"gemini_key": "AIzaTyped", "gemini_model": "gemini-2.5-flash"},
    )

    assert result["ok"] is True
    assert sent["headers"]["x-goog-api-key"] == "AIzaTyped"
    assert "gemini-2.5-flash" in sent["url"]
    # Testing must not persist anything.
    assert settings.secret("gemini_key") == ""
