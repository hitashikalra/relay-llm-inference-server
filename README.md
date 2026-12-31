# Relay — LLM Inference Server

Relay is an experimental HTTP inference server for decoder-only language models. It separates the API, model backend, and request service so model execution can be tested independently from HTTP handling.

## Features

- FastAPI endpoints for health, metrics, standard completions, and server-sent-event streaming.
- Lazy Hugging Face Transformers model loading.
- Greedy or temperature/top-p sampled generation.
- Stop-string handling.
- Bounded concurrent request execution using an async semaphore.
- Pluggable backend interface and deterministic fake backend for tests.
- CI checks for tests and linting.

> Scope note: this release provides bounded concurrent request handling. It does not claim continuous batching, a custom paged KV cache, multi-GPU scheduling, or production-grade cancellation. Those require a scheduler and model-runtime integration beyond this MVP.

## Quick start

Python 3.10+ is required.

```bash
git clone https://github.com/hitashikalra/relay-llm-inference-server.git
cd relay-llm-inference-server
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
pytest -q
```

Start the API without downloading model weights:

```bash
uvicorn relay.app:app --app-dir src --reload
```

The health endpoint is available at `http://127.0.0.1:8000/health`. Generation requests load the configured model lazily.

## Load a Hugging Face model

```bash
python -m pip install -e '.[model,dev]'
export RELAY_MODEL=TinyLlama/TinyLlama-1.1B-Chat-v1.0
export RELAY_MAX_CONCURRENT=2
uvicorn relay.app:app --app-dir src
```

Model weights are downloaded by Transformers on the first generation request. Hardware memory requirements depend on the chosen model and precision.

## API

### Health

`GET /health`

### Metrics

`GET /metrics` returns process-local request counts, active requests, errors, and accumulated inference time.

### Completion

`POST /v1/completions`

```json
{
  "prompt": "Explain the role of a KV cache.",
  "max_new_tokens": 128,
  "temperature": 0.7,
  "top_p": 0.95,
  "stop": ["</answer>"]
}
```

### Streaming completion

`POST /v1/completions/stream` returns server-sent events with JSON text chunks and a final `[DONE]` event.

## Configuration

| Variable | Default | Description |
|---|---|---|
| `RELAY_MODEL` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | Hugging Face model identifier |
| `RELAY_MAX_CONCURRENT` | `2` | Maximum in-flight generation calls per process |

## Architecture

- `backend.py`: abstract backend and optional Transformers implementation.
- `service.py`: concurrency bound, async thread offloading, and metrics.
- `schemas.py`: validated request/response contracts.
- `app.py`: HTTP routes and SSE transport.

## Tests and quality

```bash
pytest -q
ruff check src tests
```

Tests use a fake backend and do not download model weights. For a real model smoke test, install the `model` extra and send a completion request to a running server.

## Limitations and next steps

- No continuous batching or cross-request token-step scheduler.
- No custom KV-cache allocator or paged attention.
- No authentication, quotas, persistent metrics, or distributed deployment.
- Streaming depends on the Transformers streamer and is experimental.
- Stop strings are applied to decoded text; token-level stop matching is not implemented.

## License

MIT.
