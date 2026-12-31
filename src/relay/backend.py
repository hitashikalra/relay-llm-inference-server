"""Model backend abstraction and optional Hugging Face implementation."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
import os
import threading


@dataclass(frozen=True)
class Generation:
    text: str
    prompt_tokens: int | None
    completion_tokens: int | None
    finish_reason: str = "stop"


class ModelBackend(ABC):
    model_name: str

    @abstractmethod
    def generate(self, prompt: str, *, max_new_tokens: int, temperature: float,
                 top_p: float, stop: list[str]) -> Generation:
        raise NotImplementedError

    def generate_many(self, prompts: list[str], *, max_new_tokens: int,
                      temperature: float, top_p: float, stop: list[str]) -> list[Generation]:
        """Fallback for backends without native batch generation."""
        return [self.generate(prompt, max_new_tokens=max_new_tokens,
                              temperature=temperature, top_p=top_p, stop=stop)
                for prompt in prompts]

    @abstractmethod
    def stream(self, prompt: str, *, max_new_tokens: int, temperature: float,
               top_p: float, stop: list[str]) -> Iterator[str]:
        raise NotImplementedError


class TransformersBackend(ModelBackend):
    """Lazy-loaded causal LM backend. Install the `model` extra to use it."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or os.getenv("RELAY_MODEL", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
        self._model = None
        self._tokenizer = None
        self._lock = threading.Lock()
        self._generation_lock = threading.Lock()

    def _load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is None:
                try:
                    import torch
                    from transformers import AutoModelForCausalLM, AutoTokenizer
                except ImportError as exc:
                    raise RuntimeError("Install Relay with `pip install '.[model]'` to load a model") from exc
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    torch_dtype="auto",
                    device_map="auto" if torch.cuda.is_available() else None,
                )
                if self._tokenizer.pad_token_id is None:
                    self._tokenizer.pad_token = self._tokenizer.eos_token
                self._tokenizer.padding_side = "left"

    def generate(self, prompt: str, *, max_new_tokens: int, temperature: float,
                 top_p: float, stop: list[str]) -> Generation:
        return self.generate_many([prompt], max_new_tokens=max_new_tokens,
                                  temperature=temperature, top_p=top_p, stop=stop)[0]

    def generate_many(self, prompts: list[str], *, max_new_tokens: int,
                      temperature: float, top_p: float, stop: list[str]) -> list[Generation]:
        if not prompts:
            return []
        self._load()
        import torch
        encoded = self._tokenizer(prompts, return_tensors="pt", padding=True)
        device = next(self._model.parameters()).device
        encoded = {key: value.to(device) for key, value in encoded.items()}
        kwargs = {"max_new_tokens": max_new_tokens, "pad_token_id": self._tokenizer.pad_token_id}
        if temperature > 0:
            kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
        else:
            kwargs.update(do_sample=False)
        with self._generation_lock, torch.inference_mode():
            output = self._model.generate(**encoded, **kwargs)
        prompt_width = encoded["input_ids"].shape[1]
        results = []
        for index in range(len(prompts)):
            generated = output[index][prompt_width:]
            text = _apply_stop(self._tokenizer.decode(generated, skip_special_tokens=True), stop)
            results.append(Generation(text, int(encoded["attention_mask"][index].sum()),
                                      int(generated.shape[0])))
        return results

    def stream(self, prompt: str, *, max_new_tokens: int, temperature: float,
               top_p: float, stop: list[str]) -> Iterator[str]:
        self._load()
        from transformers import TextIteratorStreamer
        from threading import Thread
        inputs = self._tokenizer(prompt, return_tensors="pt")
        device = next(self._model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        streamer = TextIteratorStreamer(self._tokenizer, skip_prompt=True, skip_special_tokens=True)
        kwargs = dict(inputs, streamer=streamer, max_new_tokens=max_new_tokens,
                      pad_token_id=self._tokenizer.pad_token_id)
        if temperature > 0:
            kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
        else:
            kwargs.update(do_sample=False)

        def generate_in_worker():
            with self._generation_lock:
                self._model.generate(**kwargs)

        worker = Thread(target=generate_in_worker, daemon=True)
        worker.start()
        emitted = ""
        for chunk in streamer:
            emitted += chunk
            clipped = _apply_stop(emitted, stop)
            if len(clipped) > len(emitted) - len(chunk):
                yield clipped[len(emitted) - len(chunk):]
            if clipped != emitted:
                break
        worker.join(timeout=5)


def _apply_stop(text: str, stop: list[str]) -> str:
    positions = [text.find(s) for s in stop if s and text.find(s) >= 0]
    return text[:min(positions)] if positions else text
