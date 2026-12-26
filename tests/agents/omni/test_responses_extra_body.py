# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Tests that vLLM-only sampling fields are gated on the endpoint.

``top_k``, ``min_p`` and ``chat_template_kwargs`` are vLLM extensions;
hosted OpenAI endpoints reject them with HTTP 400, so they must only be
sent to local/vLLM endpoints.
"""

import asyncio
from types import SimpleNamespace
from typing import Any, cast

import pytest
from openai import AsyncOpenAI

from magentic_ui.teams.omniagent._responses import (
    OmniResponses,
    _vllm_extra_body,
)

_VLLM_EXTRA_BODY = {
    "top_k": 20,
    "min_p": 0,
    "chat_template_kwargs": {"enable_thinking": False},
}


class _FakeStream:
    async def __aenter__(self) -> "_FakeStream":
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    def __aiter__(self) -> "_FakeStream":
        return self

    async def __anext__(self) -> Any:
        raise StopAsyncIteration

    async def get_final_completion(self) -> Any:
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
            usage=SimpleNamespace(
                prompt_tokens=1, completion_tokens=1, total_tokens=2
            ),
        )


class _FakeCompletions:
    def __init__(self, calls: list[dict[str, Any]]) -> None:
        self._calls = calls

    def stream(self, **kwargs: Any) -> _FakeStream:
        self._calls.append(kwargs)
        return _FakeStream()


class _FakeClient:
    """Minimal AsyncOpenAI stand-in recording the stream kwargs."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=_FakeCompletions(self.calls))


def _stream_kwargs(base_url: str) -> dict[str, Any]:
    client = _FakeClient(base_url)
    responses = OmniResponses(
        cast(AsyncOpenAI, client),
        model="test-model",
        system_prompt="You are a helpful assistant.",
    )
    assert asyncio.run(responses.generate("Say hello.")) == "ok"
    assert len(client.calls) == 1
    return client.calls[0]


def test_openai_endpoint_omits_vllm_extra_body() -> None:
    kwargs = _stream_kwargs("https://api.openai.com/v1")
    # ``extra_body=None`` is the SDK default and is omitted from the request.
    assert kwargs["extra_body"] is None


def test_local_vllm_endpoint_keeps_vllm_extra_body() -> None:
    kwargs = _stream_kwargs("http://localhost:8000/v1")
    assert kwargs["extra_body"] == _VLLM_EXTRA_BODY


@pytest.mark.parametrize(
    "base_url",
    [
        "http://127.0.0.1:8000/v1",
        "http://[::1]:8000/v1",
        "http://192.168.1.20:8000/v1",
        "http://10.0.0.5:8000/v1",
        "http://my-workstation.local:8000/v1",
        "https://vllm.example.com/v1",
    ],
)
def test_local_or_vllm_endpoints_keep_extra_body(base_url: str) -> None:
    assert _vllm_extra_body(base_url) == _VLLM_EXTRA_BODY


@pytest.mark.parametrize(
    "base_url",
    [
        "https://api.openai.com/v1",
        "https://api.example.com/v1",
        None,
        "",
    ],
)
def test_hosted_endpoints_omit_extra_body(base_url: str | None) -> None:
    assert _vllm_extra_body(base_url) is None
