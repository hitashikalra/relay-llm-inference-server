# Relay — LLM Inference Server

Relay is an experimental HTTP inference server for decoder-only language models. It separates the API, model backend, and request service so model execution can be tested independently from HTTP handling.

## Features

- FastAPI endpoints for health, metrics, standard completions, and server-sent-event streaming.
- Lazy Hugging Face Transformers model loading.
- Greedy or temperature/top-p sampled generation and stop strings.
- Dynamic micro-batching: compatible requests arriving within a short batch window are grouped into one model batch. The Transformers backend performs batched prefill and generation; fallback backends may process a batch sequentially.
- Bounded streaming concurrency, request accounting, and batch metrics.
- Client-side benchmark harness for latency and streaming time-to-first-token.
- Docker image definition and GitHub Actions CI.

> Scope note: this release implements dynamic request micro-batching, not continuous token-step batching. It does not claim a custom paged KV cache, multi-GPU scheduling, or production-grade cancellation. Those require a more advanced scheduler and model-runtime integration.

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
export RELAY_MAX_BATCH_SIZE=4
export RELAY_BATCH_WINDOW_MS=8
uvicorn relay.app:app --app-dir src
```

Model weights are downloaded by Transformers on the first generation request. Hardware memory requirements depend on the chosen model and precision.

## API

- `GET /health`: process-level health.
- `GET /metrics`: process-local request counts, active requests, errors, batch count, and accumulated inference time.
- `POST /v1/completions`: JSON completion request.
- `POST /v1/completions/stream`: server-sent events containing JSON text chunks and a final `[DONE]` event.

Example completion body:

```json
{
  "prompt": "Explain the role of a KV cache.",
  "max_new_tokens": 128,
  "temperature": 0.7,
  "top_p": 0.95,
  "stop": ["</answer>"]
}
```

## Configuration

| Variable | Default | Description |
|---|---|---|
| `RELAY_MODEL` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | Hugging Face model identifier |
| `RELAY_MAX_CONCURRENT` | `2` | Maximum concurrent streaming calls |
| `RELAY_MAX_BATCH_SIZE` | `4` | Maximum prompts grouped in one generation batch |
| `RELAY_BATCH_WINDOW_MS` | `8` | Maximum time the scheduler waits to form a batch |

Requests with different generation parameters are placed in separate batches. The short batching window trades a small amount of queueing latency for more efficient batch execution.

## Benchmark

With a model server running:

```bash
python scripts/benchmark.py --requests 20 --concurrency 4 --max-new-tokens 128
python scripts/benchmark.py --requests 20 --concurrency 4 --stream
```

The script records client-observed latency and, for streaming, time-to-first-event. Save results with `--output results/run.json`. Record model ID, hardware, warmup policy, and server settings separately. No performance results are claimed in this repository.

## Docker

```bash
docker build -t relay-inference .
docker run --rm -p 8000:8000 relay-inference
```

The default image installs the API package but not the optional model dependencies. For real inference, build an image with the `model` extra or install those dependencies in the image; this keeps the default image small and avoids pulling a heavyweight runtime by default.

## Architecture

- `backend.py`: abstract backend, default batch fallback, and optional Transformers batch implementation.
- `service.py`: micro-batch queue, batch window, streaming concurrency, and metrics.
- `schemas.py`: validated request/response contracts.
- `app.py`: HTTP routes and SSE transport.
- `scripts/benchmark.py`: concurrent client load and latency measurements.

## Tests and quality

```bash
pytest -q
ruff check src tests scripts
```

Tests use a fake backend and do not download model weights. They cover health, validation, standard completions, streaming, and batching behavior. For a real model smoke test, install the `model` extra and send a completion request to a running server.

## Limitations and next steps

- Dynamic micro-batching is not continuous token-step batching.
- No custom KV-cache allocator or paged attention.
- No authentication, quotas, persistent metrics, or distributed deployment.
- Streaming depends on the Transformers streamer and is experimental.
- Stop strings are applied to decoded text; token-level stop matching is not implemented.

## License

MIT.
