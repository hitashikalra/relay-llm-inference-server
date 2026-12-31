"""Bounded inference service with request accounting."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
import time

from relay.backend import ModelBackend
from relay.schemas import GenerationRequest, GenerationResponse


@dataclass
class ServiceStats:
    requests: int = 0
    errors: int = 0
    active: int = 0
    total_seconds: float = 0.0


class InferenceService:
    def __init__(self, backend: ModelBackend, max_concurrent: int = 2) -> None:
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be positive")
        self.backend = backend
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self.stats = ServiceStats()

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        async with self._semaphore:
            self.stats.active += 1
            started = time.perf_counter()
            try:
                result = await asyncio.to_thread(
                    self.backend.generate, request.prompt,
                    max_new_tokens=request.max_new_tokens,
                    temperature=request.temperature, top_p=request.top_p,
                    stop=request.stop,
                )
                self.stats.requests += 1
                return GenerationResponse(
                    text=result.text, model=self.backend.model_name,
                    prompt_tokens=result.prompt_tokens,
                    completion_tokens=result.completion_tokens,
                    finish_reason=result.finish_reason,
                )
            except Exception:
                self.stats.errors += 1
                raise
            finally:
                self.stats.active -= 1
                self.stats.total_seconds += time.perf_counter() - started

    async def stream(self, request: GenerationRequest) -> AsyncIterator[str]:
        async with self._semaphore:
            self.stats.active += 1
            started = time.perf_counter()
            try:
                iterator = iter(self.backend.stream(
                    request.prompt, max_new_tokens=request.max_new_tokens,
                    temperature=request.temperature, top_p=request.top_p,
                    stop=request.stop,
                ))
                while True:
                    chunk = await asyncio.to_thread(_next_or_none, iterator)
                    if chunk is None:
                        break
                    yield chunk
                self.stats.requests += 1
            except Exception:
                self.stats.errors += 1
                raise
            finally:
                self.stats.active -= 1
                self.stats.total_seconds += time.perf_counter() - started

    def metrics(self) -> dict[str, int | float]:
        return {
            "requests_total": self.stats.requests,
            "errors_total": self.stats.errors,
            "requests_active": self.stats.active,
            "inference_seconds_total": round(self.stats.total_seconds, 6),
        }


def _next_or_none(iterator):
    try:
        return next(iterator)
    except StopIteration:
        return None
