"""Inference service with bounded micro-batching and request accounting."""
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
    batches: int = 0


class InferenceService:
    def __init__(self, backend: ModelBackend, max_concurrent: int = 2,
                 max_batch_size: int = 4, batch_window_ms: float = 8.0) -> None:
        if max_concurrent < 1 or max_batch_size < 1 or batch_window_ms < 0:
            raise ValueError("concurrency and batch size must be positive; batch window cannot be negative")
        self.backend = backend
        self.max_batch_size = max_batch_size
        self.batch_window = batch_window_ms / 1000.0
        self._stream_semaphore = asyncio.Semaphore(max_concurrent)
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=max_batch_size * 16)
        self._worker: asyncio.Task | None = None
        self.stats = ServiceStats()

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        loop = asyncio.get_running_loop()
        if self._worker is None or self._worker.done():
            self._worker = loop.create_task(self._batch_worker())
        future: asyncio.Future = loop.create_future()
        await self._queue.put((request, future))
        return await future

    async def _batch_worker(self) -> None:
        while True:
            first = await self._queue.get()
            if first is None:
                self._queue.task_done()
                return
            batch = [first]
            deferred = []
            signature = _signature(first[0])
            deadline = asyncio.get_running_loop().time() + self.batch_window
            while len(batch) < self.max_batch_size:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    break
                try:
                    item = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                except TimeoutError:
                    break
                if item is None:
                    deferred.append(item)
                    break
                if _signature(item[0]) == signature:
                    batch.append(item)
                else:
                    deferred.append(item)
            for item in deferred:
                self._queue.task_done()
                await self._queue.put(item)
            started = time.perf_counter()
            self.stats.active += len(batch)
            try:
                request = batch[0][0]
                results = await asyncio.to_thread(
                    self.backend.generate_many,
                    [item[0].prompt for item in batch],
                    max_new_tokens=request.max_new_tokens,
                    temperature=request.temperature,
                    top_p=request.top_p,
                    stop=request.stop,
                )
                if len(results) != len(batch):
                    raise RuntimeError("backend returned a different number of batch results")
                self.stats.requests += len(batch)
                self.stats.batches += 1
                for (_, future), result in zip(batch, results):
                    if not future.cancelled():
                        future.set_result(GenerationResponse(
                            text=result.text, model=self.backend.model_name,
                            prompt_tokens=result.prompt_tokens,
                            completion_tokens=result.completion_tokens,
                            finish_reason=result.finish_reason,
                        ))
            except Exception as exc:
                self.stats.errors += len(batch)
                for _, future in batch:
                    if not future.cancelled():
                        future.set_exception(exc)
            finally:
                self.stats.active -= len(batch)
                self.stats.total_seconds += time.perf_counter() - started
                for _ in batch:
                    self._queue.task_done()

    async def stream(self, request: GenerationRequest) -> AsyncIterator[str]:
        async with self._stream_semaphore:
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
            "batches_total": self.stats.batches,
            "inference_seconds_total": round(self.stats.total_seconds, 6),
        }


def _signature(request: GenerationRequest) -> tuple:
    return (request.max_new_tokens, request.temperature, request.top_p, tuple(request.stop))


def _next_or_none(iterator):
    try:
        return next(iterator)
    except StopIteration:
        return None
