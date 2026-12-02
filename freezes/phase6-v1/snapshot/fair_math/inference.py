"""Common model-call interface with explicit, auditable usage accounting."""
import copy
import json
import os
import time
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from uuid import uuid4


class Provider(Protocol):
    def generate(self, prompt: str, model: dict) -> dict:
        """Return response, resolved_model, usage, and provider metadata."""


class ProviderError(RuntimeError):
    """Sanitized provider failure safe for persistent logs."""


class MockProvider:
    """Pipeline fixture only: no reasoning, reference access, or real token counts."""
    def generate(self, prompt, model):
        return {"response": "Synthetic pipeline fixture; not a model solution.\n#### 0",
                "resolved_model": "mock-v1", "input_tokens": len(prompt.split()), "output_tokens": 10,
                "usage_status": "synthetic", "finish_reason": "stop", "provider_response_id": None}


class ChatCompletionsProvider:
    """One non-streaming HTTP request per call; no hidden retries."""
    def __init__(self, base_url="https://api.openai.com/v1", api_key_env="OPENAI_API_KEY",
                 timeout_seconds=60, token_parameter="max_completion_tokens"):
        parsed = urlparse(base_url)
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Base URL must not contain credentials, query, or fragment")
        if parsed.scheme != "https" and not (parsed.scheme == "http" and parsed.hostname in ("localhost", "127.0.0.1", "::1")):
            raise ValueError("Use HTTPS or a loopback HTTP endpoint")
        if token_parameter not in ("max_completion_tokens", "max_tokens"):
            raise ValueError("Unsupported output-token parameter")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.key = os.environ.get(api_key_env)
        if not self.key and parsed.hostname not in ("localhost", "127.0.0.1", "::1"):
            raise ValueError(f"Set {api_key_env} locally before live inference")
        self.timeout = timeout_seconds
        self.token_parameter = token_parameter

    def generate(self, prompt, model):
        settings = model["settings"]
        body = {"model": model["model_id"], "messages": [{"role": "user", "content": prompt}],
                "stream": False, self.token_parameter: settings["max_output_tokens"]}
        for field in ("temperature", "top_p", "seed"):
            if settings[field] is not None:
                body[field] = settings[field]
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        request = Request(self.url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
        try:
            with urlopen(request, timeout=self.timeout) as response:
                payload = json.load(response)
        except HTTPError as exc:
            # Do not log raw bodies/headers; servers may echo credentials.
            raise ProviderError(f"Provider HTTP {exc.code}; no automatic retry") from None
        except (URLError, TimeoutError, OSError) as exc:
            raise ProviderError(f"Provider transport failure ({type(exc).__name__}); usage unknown") from None
        choice = payload["choices"][0]
        usage = payload.get("usage") or {}
        incoming, outgoing = usage.get("prompt_tokens"), usage.get("completion_tokens")
        known = all(type(v) is int and v >= 0 for v in (incoming, outgoing))
        if known and usage.get("total_tokens", incoming + outgoing) != incoming + outgoing:
            known = False
        return {"response": choice["message"].get("content") or "",
                "resolved_model": payload.get("model"), "provider_response_id": payload.get("id"),
                "finish_reason": choice.get("finish_reason"),
                "input_tokens": incoming if known else None, "output_tokens": outgoing if known else None,
                "usage_status": "reported" if known else "unknown"}


class OllamaProvider:
    """Local Ollama chat with explicit generation settings and usage accounting."""
    def __init__(self, base_url="http://localhost:11434", timeout_seconds=300, think=False):
        parsed = urlparse(base_url)
        if (parsed.scheme != "http" or parsed.hostname not in ("localhost", "127.0.0.1", "::1")
                or parsed.username or parsed.password or parsed.query or parsed.fragment):
            raise ValueError("Ollama requires a loopback HTTP URL without credentials, query, or fragment")
        self.url = base_url.rstrip("/") + "/api/chat"
        self.timeout = timeout_seconds
        self.think = think

    def generate(self, prompt, model):
        settings = model["settings"]
        options = {"num_predict": settings["max_output_tokens"]}
        for field in ("temperature", "top_p", "seed"):
            if settings[field] is not None:
                options[field] = settings[field]
        body = {"model": model["model_id"], "messages": [{"role": "user", "content": prompt}],
                "stream": False, "think": self.think, "options": options}
        request = Request(self.url, data=json.dumps(body).encode("utf-8"),
                          headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urlopen(request, timeout=self.timeout) as response:
                payload = json.load(response)
        except HTTPError as exc:
            raise ProviderError(f"Ollama HTTP {exc.code}; no automatic retry") from None
        except (URLError, TimeoutError, OSError) as exc:
            raise ProviderError(f"Ollama transport failure ({type(exc).__name__}); usage unknown") from None
        if payload.get("error"):
            raise ProviderError("Ollama returned an error; usage unknown")
        incoming, outgoing = payload.get("prompt_eval_count"), payload.get("eval_count")
        known = all(type(v) is int and v >= 0 for v in (incoming, outgoing))
        return {"response": payload["message"].get("content") or "",
                "resolved_model": payload.get("model"), "provider_response_id": None,
                "finish_reason": payload.get("done_reason") if payload.get("done") is True else None,
                "input_tokens": incoming if known else None, "output_tokens": outgoing if known else None,
                "usage_status": "reported" if known else "unknown"}


def make_provider(config):
    if config.get("frozen"):
        from .freeze import verify_freeze
        verify_freeze(config, check_model=True)
    provider = config["model"]["provider"]
    if provider == "mock":
        if config["model"]["model_id"] != "mock-v1":
            raise ValueError("Mock provider requires model_id mock-v1")
        return MockProvider()
    if provider == "ollama":
        return OllamaProvider(**config.get("transport", {}))
    if provider == "openai_compatible":
        if config["model"]["model_id"] == "SET_MODEL_ID":
            raise ValueError("Set a real model_id in the live configuration")
        return ChatCompletionsProvider(**config.get("transport", {}))
    raise ValueError(f"Unsupported provider: {provider}")


def call_model(provider, prompt, model, purpose):
    call = {"call_id": str(uuid4()), "purpose": purpose, "model": copy.deepcopy(model), "prompt": prompt,
            "response": "", "status": "failed", "error": None, "input_tokens": None,
            "output_tokens": None, "total_tokens": None, "latency_ms": 0,
            "usage_status": "unknown", "resolved_model": None, "provider_response_id": None, "finish_reason": None}
    start = time.perf_counter()
    try:
        result = provider.generate(prompt, copy.deepcopy(model))
        call.update(result)
        if not isinstance(call["response"], str):
            raise ValueError("Provider response must be text")
        if call["input_tokens"] is not None and call["output_tokens"] is not None:
            call["total_tokens"] = call["input_tokens"] + call["output_tokens"]
        if not call["response"].strip():
            call["error"] = "Empty or refused provider response"
        elif call["finish_reason"] != "stop":
            call["error"] = "Incomplete response: finish_reason=" + str(call["finish_reason"])
        else:
            call["status"] = "success"
    except Exception as exc:
        # Known transport messages are sanitized above; other errors reveal only type.
        call["error"] = str(exc) if isinstance(exc, ProviderError) else f"Provider failure ({type(exc).__name__})"
    finally:
        call["latency_ms"] = round((time.perf_counter() - start) * 1000, 3)
    return call


def totals(calls):
    fields = ("input_tokens", "output_tokens", "total_tokens", "latency_ms")
    return {field: None if any(c[field] is None for c in calls) else sum(c[field] for c in calls) for field in fields}
