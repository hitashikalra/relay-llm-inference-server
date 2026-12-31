#!/usr/bin/env python3
"""Run a real Hugging Face model through Relay's single, batched, and streaming paths."""
from __future__ import annotations

import os

from relay.backend import TransformersBackend


def main() -> int:
    model_name = os.getenv("RELAY_MODEL", "sshleifer/tiny-gpt2")
    backend = TransformersBackend(model_name)
    common = {"max_new_tokens": 8, "temperature": 0.0, "top_p": 1.0, "stop": []}

    single = backend.generate("Relay integration test:", **common)
    if not single.text.strip():
        raise RuntimeError("single-request generation returned empty text")
    print(f"single generation: PASS ({single.completion_tokens} generated tokens)")

    batch = backend.generate_many(["First prompt:", "Second prompt:"], **common)
    if len(batch) != 2 or any(not item.text.strip() for item in batch):
        raise RuntimeError("batched generation returned missing or empty results")
    print("two-prompt batched generation: PASS")

    chunks = list(backend.stream("Streaming integration test:", **common))
    if not "".join(chunks).strip():
        raise RuntimeError("streaming generation returned empty text")
    print(f"streaming generation: PASS ({len(chunks)} chunks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
