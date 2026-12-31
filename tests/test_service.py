from collections.abc import Iterator

from fastapi.testclient import TestClient

from relay.app import create_app
from relay.backend import Generation, ModelBackend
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
