import asyncio
from collections.abc import Iterator

from fastapi.testclient import TestClient

from relay.app import create_app
from relay.backend import Generation, ModelBackend
from relay.schemas import GenerationRequest
from relay.service import InferenceService


class FakeBackend(ModelBackend):
    model_name = "fake-test-model"

    def generate(self, prompt, *, max_new_tokens, temperature, top_p, stop):
        return Generation(f"reply:{prompt}", len(prompt.split()), 2)

    def stream(self, prompt, *, max_new_tokens, temperature, top_p, stop) -> Iterator[str]:
        yield "hello"
        yield " world"


def test_health_and_generation():
    client = TestClient(create_app(InferenceService(FakeBackend())))
    assert client.get("/health").json()["status"] == "ok"
    response = client.post("/v1/completions", json={"prompt": "hi"})
    assert response.status_code == 200
    assert response.json()["text"] == "reply:hi"
    assert response.json()["model"] == "fake-test-model"
    assert client.get("/metrics").json()["requests_total"] == 1


def test_streaming_sends_chunks_and_done():
    client = TestClient(create_app(InferenceService(FakeBackend())))
    response = client.post("/v1/completions/stream", json={"prompt": "hi"})
    assert response.status_code == 200
    assert '"text": "hello"' in response.text
    assert "[DONE]" in response.text


def test_request_validation():
    client = TestClient(create_app(InferenceService(FakeBackend())))
    assert client.post("/v1/completions", json={"prompt": ""}).status_code == 422


class BatchRecordingBackend(FakeBackend):
    def __init__(self):
        self.batch_sizes = []

    def generate_many(self, prompts, *, max_new_tokens, temperature, top_p, stop):
        self.batch_sizes.append(len(prompts))
        return [Generation(f"reply:{prompt}", len(prompt.split()), 2) for prompt in prompts]


def test_concurrent_requests_are_microbatched():
    backend = BatchRecordingBackend()
    service = InferenceService(backend, max_batch_size=4, batch_window_ms=20)
    requests = [GenerationRequest(prompt=f"prompt {i}") for i in range(3)]

    async def run_batch():
        return await asyncio.gather(*(service.generate(r) for r in requests))

    responses = asyncio.run(run_batch())
    assert [response.text for response in responses] == [f"reply:prompt {i}" for i in range(3)]
    assert backend.batch_sizes == [3]
    assert service.metrics()["batches_total"] == 1
