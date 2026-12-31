# Relay — LLM Inference Server

Relay is an experimental, Python-based LLM inference service focused on the systems challenges behind serving multiple generation requests efficiently.

The project is being developed incrementally. Features are added with focused commits and tests; no production-readiness or performance claims are made without evidence.

## Project goals

- Expose a documented HTTP API for text generation.
- Keep model loading and request execution separate from the API layer.
- Add streaming and concurrent request handling with explicit lifecycle management.
- Explore KV-cache-aware scheduling and continuous batching.
- Measure latency and throughput with reproducible benchmarks.

## Planned architecture

```text
Client
  |
  v
FastAPI application
  |
  v
Inference service
  |
  +--> Model/tokenizer adapter
  |
  +--> Request scheduler (planned)
          |
          +--> Generation workers (planned)
```

## Development milestones

1. Project scaffold and dependency setup.
2. Health endpoint and API configuration.
3. Model/tokenizer loading behind an adapter.
4. Single-request generation.
5. Streaming generation.
6. Bounded concurrent request handling.
7. KV-cache-aware scheduling and continuous batching experiments.
8. Benchmark harness, correctness checks, and documentation.

## Current status

- [x] Project scaffold and dependency setup.
- [x] FastAPI application factory and `GET /health` endpoint.
- [x] Initial health endpoint test.
- [ ] Model/tokenizer adapter and model lifecycle.
- [ ] Text generation, streaming, and scheduling.
- [ ] Reproducible performance benchmarks.

The current API exposes only the health endpoint. Model inference is not implemented yet.

## Local setup

Use Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pip install -e .
pytest
```

Run the API locally:

```bash
uvicorn relay.app:app --app-dir src --reload
```

Then check `http://127.0.0.1:8000/health`.

## Reproducibility

Performance numbers will only be published after the benchmark harness, model, hardware, configuration, and measurement procedure are recorded. No benchmark results are claimed at this stage.

## License

MIT. See [LICENSE](LICENSE).
