"""Generic, testable provider fallback chain with exponential backoff.

Providers are constructed lazily (a factory per entry) so heavy local models are
never loaded unless they are actually reached.
"""

from __future__ import annotations

import time
from typing import Any, Callable


class ProviderError(RuntimeError):
    kind = "error"

    def __init__(self, provider: str, message: str, kind: str = "error",
                 retryable: bool = False, status: int | None = None):
        super().__init__(f"{provider}: {message}")
        self.provider = provider
        self.message = message
        self.kind = kind
        self.retryable = retryable
        self.status = status


class ProviderUnavailable(ProviderError):
    """Provider is not configured / not installed - skip without retrying."""

    kind = "unavailable"

    def __init__(self, provider: str, message: str):
        super().__init__(provider, message, kind="unavailable", retryable=False)


class AllProvidersFailed(RuntimeError):
    def __init__(self, errors: list[ProviderError], what: str = "request"):
        self.errors = errors
        detail = "; ".join(f"{e.provider}: {e.message}" for e in errors[-4:])
        super().__init__(f"All providers failed for {what}. {detail}")
        self.what = what


class ProviderChain:
    """Ordered providers; first success wins. Retries transient failures only."""

    def __init__(
        self,
        entries: list[tuple[str, Callable[[], Any]]],
        log: Callable[[str], None] | None = None,
        retries: int = 2,
        backoff: float = 0.7,
        max_backoff: float = 6.0,
    ):
        self.entries = entries
        self._log = log or (lambda msg: None)
        self.retries = retries
        self.backoff = backoff
        self.max_backoff = max_backoff
        self.last_provider: str | None = None

    def names(self) -> list[str]:
        return [name for name, _ in self.entries]

    def call(self, method: str, *args, on_switch: Callable[[str, str], None] | None = None,
             **kwargs) -> Any:
        errors: list[ProviderError] = []
        first_attempted: str | None = None

        for name, factory in self.entries:
            try:
                provider = factory()
            except ProviderError as exc:
                self._log(f"Skipping {name}: {exc.message}")
                errors.append(exc)
                continue
            except Exception as exc:  # import errors etc.
                self._log(f"Skipping {name}: {type(exc).__name__}")
                errors.append(ProviderError(name, str(exc), kind="unavailable"))
                continue

            if not getattr(provider, "available", True):
                self._log(f"Skipping {name}: not configured")
                errors.append(ProviderUnavailable(name, "not configured"))
                continue

            # Only a provider that actually attempted the work counts as the
            # origin, so skipping unconfigured providers never fires a toast.
            first_attempted = first_attempted or name

            for attempt in range(self.retries + 1):
                try:
                    result = getattr(provider, method)(*args, **kwargs)
                    self.last_provider = name
                    if on_switch and name != first_attempted:
                        on_switch(first_attempted, name)
                    return result
                except ProviderError as exc:
                    errors.append(exc)
                    self._log(f"{name} failed ({exc.kind}): {exc.message[:180]}")
                    if exc.retryable and attempt < self.retries:
                        delay = min(self.backoff * (2**attempt), self.max_backoff)
                        time.sleep(delay)
                        continue
                    break
                except Exception as exc:  # defensive: never let a provider kill the job
                    errors.append(ProviderError(name, str(exc)))
                    self._log(f"{name} crashed: {type(exc).__name__}: {exc}")
                    break
            self._log(f"Falling back from {name}...")

        raise AllProvidersFailed(errors, what=method)
