# Relay — LLM Inference Server

Relay is an experimental, Python-based LLM inference service focused on the systems challenges behind serving multiple generation requests efficiently.

The project will be developed incrementally. The initial scaffold intentionally contains no claim of production readiness or benchmark performance.

## Project goals

- Expose a small, documented HTTP API for text generation.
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

Each milestone will be implemented and tested before the next is added.

## Current status

**Milestone 1: project scaffold.** Runtime endpoints and model execution are not implemented yet.

## Local setup

Use Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The dependency list is a starting point and will be expanded only when a milestone needs it.

## Reproducibility

Performance numbers will only be published after the benchmark harness, model, hardware, configuration, and measurement procedure are recorded. No benchmark results are claimed at this stage.

## License

MIT. See [LICENSE](LICENSE).
