"""A stand-in for the Messages API, for tests: an httpx2 transport the real
``anthropic`` SDK talks to. It answers ``POST /v1/messages`` with the
server-sent-event stream the API sends, built from a scripted ``FakeStep``,
and records every request body. No network, no key.
"""
from __future__ import annotations

import asyncio
import json

import httpx2

from cellquant.ai.providers.fake import FakeStep, RawJson
from cellquant.ai.types import Usage

_STATUS = {"auth": (401, "authentication_error"), "bad_request": (400, "invalid_request_error"),
           "rate_limited": (429, "rate_limit_error"), "overloaded": (529, "overloaded_error"),
           "not_signed_in": (401, "authentication_error")}


def _sse(event: str, data: dict) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()


def _usage(u: Usage, output: int | None = None) -> dict:
    return {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens if output is None else output,
            "cache_read_input_tokens": u.cache_read, "cache_creation_input_tokens": u.cache_write}


class FakeMessagesApi:
    def __init__(self, thinking: bool = False):
        self.thinking = thinking  # start every reply with a (signed, empty) thinking block
        self.steps: list[FakeStep] = []
        self.bodies: list[dict] = []
        self.headers: list[dict] = []
        self.urls: list[str] = []
        self._n = 0

    def transport(self) -> httpx2.MockTransport:
        return httpx2.MockTransport(self._handle)

    async def _handle(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        self.bodies.append(body)
        self.headers.append({k.lower(): v for k, v in request.headers.items()})
        self.urls.append(str(request.url))
        step = self.steps.pop(0)
        n = self._n
        self._n += 1
        err = step.error
        if err is not None and err.code == "unavailable":
            raise httpx2.ConnectError("connection refused", request=request)
        if err is not None and step.failure_usage is None:
            status, kind = _STATUS[err.code]
            headers = {"content-type": "application/json"}
            if err.retry_after is not None:
                headers["retry-after"] = str(int(err.retry_after))
            return httpx2.Response(status, headers=headers, json={
                "type": "error", "error": {"type": kind, "message": "scripted"}})
        return httpx2.Response(200, headers={"content-type": "text/event-stream"},
                               content=self._events(step, body, n))

    async def _events(self, step: FakeStep, body: dict, n: int):
        start_usage = step.failure_usage or step.usage
        yield _sse("message_start", {"type": "message_start", "message": {
            "id": f"msg_{n}", "type": "message", "role": "assistant", "model": body.get("model", ""),
            "content": [], "stop_reason": None, "stop_sequence": None, "usage": _usage(start_usage)}})
        if step.delay_s:
            await asyncio.sleep(step.delay_s)
        if step.error is not None:  # an error after the stream started: usage already known
            _, kind = _STATUS.get(step.error.code, (500, "api_error"))
            yield _sse("error", {"type": "error", "error": {"type": kind, "message": "scripted"}})
            return
        index = 0
        if self.thinking:
            yield _sse("content_block_start", {"type": "content_block_start", "index": index,
                                               "content_block": {"type": "thinking", "thinking": "", "signature": ""}})
            yield _sse("content_block_delta", {"type": "content_block_delta", "index": index,
                                               "delta": {"type": "signature_delta", "signature": "sig-1"}})
            yield _sse("content_block_stop", {"type": "content_block_stop", "index": index})
            index += 1
        if step.text:
            half = len(step.text) // 2
            yield _sse("content_block_start", {"type": "content_block_start", "index": index,
                                               "content_block": {"type": "text", "text": ""}})
            for i, part in enumerate((step.text[:half], step.text[half:])):
                if part:
                    yield _sse("content_block_delta", {"type": "content_block_delta", "index": index,
                                                       "delta": {"type": "text_delta", "text": part}})
                if i == 0 and step.stream_delay_s:
                    await asyncio.sleep(step.stream_delay_s)  # mid-stream: after the first half
                if i == 0 and step.break_stream:
                    raise httpx2.RemoteProtocolError("peer closed connection without sending complete message body")
            yield _sse("content_block_stop", {"type": "content_block_stop", "index": index})
            index += 1
        for i, (name, inp) in enumerate(step.tool_calls):
            yield _sse("content_block_start", {"type": "content_block_start", "index": index, "content_block": {
                "type": "tool_use", "id": f"toolu_{n}_{i}", "name": name, "input": {}}})
            text = inp.text if isinstance(inp, RawJson) else json.dumps(inp)
            yield _sse("content_block_delta", {"type": "content_block_delta", "index": index,
                                               "delta": {"type": "input_json_delta", "partial_json": text}})
            yield _sse("content_block_stop", {"type": "content_block_stop", "index": index})
            index += 1
        stop = step.stop or ("tool_use" if step.tool_calls else "end_turn")
        yield _sse("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
                                     "usage": _usage(step.usage)})
        yield _sse("message_stop", {"type": "message_stop"})
