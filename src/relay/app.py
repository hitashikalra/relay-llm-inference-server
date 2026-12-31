"""FastAPI application factory for Relay."""
from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from relay import __version__
from relay.backend import TransformersBackend
from relay.schemas import GenerationRequest
from relay.service import InferenceService


def create_app(service: InferenceService | None = None) -> FastAPI:
    inference = service or InferenceService(
        TransformersBackend(os.getenv("RELAY_MODEL")),
        max_concurrent=int(os.getenv("RELAY_MAX_CONCURRENT", "2")),
        max_batch_size=int(os.getenv("RELAY_MAX_BATCH_SIZE", "4")),
        batch_window_ms=float(os.getenv("RELAY_BATCH_WINDOW_MS", "8")),
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            await inference.close()

    app = FastAPI(title="Relay Inference Server", version=__version__, lifespan=lifespan)
    app.state.inference = inference

    @app.get("/health", tags=["operations"])
    async def health():
        return {"status": "ok", "service": "relay", "version": __version__}

    @app.get("/metrics", tags=["operations"])
    async def metrics():
        return inference.metrics()

    @app.post("/v1/completions", tags=["inference"])
    async def completions(request: GenerationRequest):
        try:
            return await inference.generate(request)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail="Generation failed") from exc

    @app.post("/v1/completions/stream", tags=["inference"])
    async def completions_stream(request: GenerationRequest):
        async def events():
            try:
                async for chunk in inference.stream(request):
                    yield f"data: {json.dumps({'text': chunk})}\n\n"
                yield "data: [DONE]\n\n"
            except Exception:
                yield f"data: {json.dumps({'error': 'Generation failed'})}\n\n"
        return StreamingResponse(events(), media_type="text/event-stream")

    return app


app = create_app()
