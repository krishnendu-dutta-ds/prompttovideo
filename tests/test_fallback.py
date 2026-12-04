"""Fallback chain behaviour: order, retries, switching and total failure."""

import pytest

from app.providers import (
    AllProvidersFailed,
    ProviderChain,
    ProviderError,
    ProviderUnavailable,
)


class Recorder:
    def __init__(self):
        self.calls = 0


class Failing:
    available = True

    def __init__(self, recorder, error):
        self.recorder = recorder
        self.error = error

    def complete(self, *args, **kwargs):
        self.recorder.calls += 1
        raise self.error


class Flaky:
    """Fails `times` times, then succeeds."""

    available = True

    def __init__(self, recorder, times):
        self.recorder = recorder
        self.times = times
        self.seen = 0

    def complete(self, *args, **kwargs):
        self.recorder.calls += 1
        self.seen += 1
        if self.seen <= self.times:
            raise ProviderError("flaky", "temporary", kind="network", retryable=True)
        return "ok"


class Working:
    available = True

    def __init__(self, recorder, label="ok"):
        self.recorder = recorder
        self.label = label

    def complete(self, *args, **kwargs):
        self.recorder.calls += 1
        return self.label


class Unconfigured:
    available = False

    def __init__(self, recorder):
        self.recorder = recorder

    def complete(self, *args, **kwargs):  # pragma: no cover - must never run
        self.recorder.calls += 1
        return "should not happen"


def build(entries, **kwargs):
    return ProviderChain(entries, retries=2, backoff=0, **kwargs)


def test_falls_back_to_next_provider():
    recorder = Recorder()
    switched = []
    chain = build([
        ("primary", lambda: Failing(recorder, ProviderError("primary", "quota", kind="quota"))),
        ("secondary", lambda: Working(recorder, "from-secondary")),
    ])
    result = chain.call("complete", "sys", "prompt", on_switch=lambda a, b: switched.append((a, b)))
    assert result == "from-secondary"
    assert chain.last_provider == "secondary"
    assert switched == [("primary", "secondary")]
    assert recorder.calls == 2


def test_retryable_errors_are_retried_then_succeed():
    recorder = Recorder()
    chain = build([("flaky", lambda: Flaky(recorder, times=2))])
    assert chain.call("complete", "s", "p") == "ok"
    assert recorder.calls == 3  # 1 failure + 2 retries


def test_non_retryable_is_not_retried():
    recorder = Recorder()
    chain = build([
        ("primary", lambda: Failing(recorder, ProviderError("primary", "bad key", kind="quota"))),
        ("secondary", lambda: Working(recorder)),
    ])
    chain.call("complete", "s", "p")
    assert recorder.calls == 2  # one attempt each, no retries


def test_unconfigured_providers_are_skipped_without_calls():
    recorder = Recorder()
    chain = build([
        ("not-set", lambda: Unconfigured(recorder)),
        ("ready", lambda: Working(recorder, "ready")),
    ])
    assert chain.call("complete", "s", "p") == "ready"
    assert recorder.calls == 1


def test_unavailable_factory_is_skipped():
    recorder = Recorder()

    def missing():
        raise ProviderUnavailable("gemini", "no API key")

    chain = build([("gemini", missing), ("ollama", lambda: Working(recorder, "local"))])
    assert chain.call("complete", "s", "p") == "local"


def test_all_providers_failed_raises_with_errors():
    recorder = Recorder()
    chain = build([
        ("a", lambda: Failing(recorder, ProviderError("a", "boom"))),
        ("b", lambda: Failing(recorder, ProviderError("b", "bang"))),
    ])
    with pytest.raises(AllProvidersFailed) as excinfo:
        chain.call("complete", "s", "p")
    assert len(excinfo.value.errors) == 2
    assert "a: boom" in str(excinfo.value)


def test_max_retries_respected():
    recorder = Recorder()
    chain = build([("always", lambda: Flaky(recorder, times=99))])
    with pytest.raises(AllProvidersFailed):
        chain.call("complete", "s", "p")
    assert recorder.calls == 3  # initial + 2 retries


def test_non_provider_exception_does_not_abort_chain():
    recorder = Recorder()

    class Exploding:
        available = True

        def complete(self, *args, **kwargs):
            raise RuntimeError("unexpected")

    chain = build([("bad", lambda: Exploding()), ("good", lambda: Working(recorder, "safe"))])
    assert chain.call("complete", "s", "p") == "safe"
