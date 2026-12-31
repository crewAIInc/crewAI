"""Structured streaming with tool calls in Chat Completions (sync & async)."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

from crewai.events.event_bus import crewai_event_bus
from crewai.events.types import llm_events as le, tool_usage_events as te
from crewai.llms.providers.openai.completion import OpenAICompletion
from crewai.utilities.types import LLMMessage
import httpx
import openai
from pydantic import BaseModel, ValidationError
import pytest

from tests.utils import wait_for_event_handlers


MSG: list[LLMMessage] = [{"role": "user", "content": "Weather in Lisbon?"}]


class StructuredAnswer(BaseModel):
    city: str
    summary: str


def _tool(name: str) -> dict[str, Any]:
    params = {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    }
    return {
        "type": "function",
        "function": {"name": name, "description": name, "parameters": params},
    }


WEATHER_TOOL = [_tool("get_weather")]
PARALLEL_TOOLS = [WEATHER_TOOL[0], _tool("get_time")]


def _exp(cid: str, name: str, args: str, idx: int = 0) -> dict[str, Any]:
    fn = {"name": name, "arguments": args}
    return {"id": cid, "type": "function", "function": fn, "index": idx}


def _of(events: list[Any], cls: type[Any]) -> list[Any]:
    return [e for e in events if isinstance(e, cls)]


def _chunk(
    delta: Any = None,
    cid: str = "chatcmpl-1",
    finish: str | None = None,
    usage: Any = None,
    choices: bool = True,
) -> dict[str, Any]:
    ch = (
        [{"index": 0, "delta": delta or {}, "finish_reason": finish}] if choices else []
    )
    out: dict[str, Any] = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o-mini",
        "choices": ch,
    }
    return {**out, "usage": usage} if usage is not None else out


def _tc(idx: int, args: str, cid: str = "", name: str = "") -> dict[str, Any]:
    fn = {"arguments": args, **({"name": name} if name else {})}
    return {
        "index": idx,
        "function": fn,
        **({"id": cid, "type": "function"} if cid else {}),
    }


def _single_chunks(
    *,
    preamble: tuple[str, ...] = (),
    args: tuple[str, ...] = ('{"city": ', '"Lisbon"}'),
    finish: str | None = "tool_calls",
    with_usage: bool = True,
) -> list[dict[str, Any]]:
    chunks = [_chunk({"role": "assistant", "content": t}) for t in preamble]
    for i, part in enumerate(args):
        cid = "call_weather_1" if i == 0 else ""
        name = "get_weather" if i == 0 else ""
        role = {"role": "assistant"} if i == 0 and not preamble else {}
        chunks.append(_chunk({"tool_calls": [_tc(0, part, cid, name)], **role}))
    usage = {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20}
    if finish is not None or with_usage:
        chunks.append(_chunk(finish=finish, usage=usage if with_usage else None))
    return [*chunks, _chunk(choices=False)] if with_usage else chunks


def _sse_llm(
    *responses: list[dict[str, Any]], extra: dict[str, Any] | None = None
) -> tuple[OpenAICompletion, list[dict[str, Any]]]:
    cap: list[dict[str, Any]] = []
    streams = iter(responses)

    def handler(req: httpx.Request) -> httpx.Response:
        cap.append(json.loads(req.content.decode("utf-8")))
        chunks = next(streams, responses[-1])
        sse = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        hdr = {"content-type": "text/event-stream"}
        return httpx.Response(200, content=sse.encode("utf-8"), headers=hdr)

    tr, url = httpx.MockTransport(handler), "https://api.openai.com/v1"
    llm_kw: dict[str, Any] = {"api_key": "sk-test", "stream": True}
    llm = OpenAICompletion(model="gpt-4o-mini", additional_params=extra or {}, **llm_kw)
    llm._client = openai.OpenAI(
        api_key="sk-test", base_url=url, http_client=httpx.Client(transport=tr)
    )
    llm._async_client = openai.AsyncOpenAI(
        api_key="sk-test", base_url=url, http_client=httpx.AsyncClient(transport=tr)
    )
    return llm, cap


async def _run(llm: OpenAICompletion, mode: str, **kw: Any) -> tuple[Any, list[Any]]:
    events: list[Any] = []
    etypes = (
        le.LLMStreamChunkEvent,
        le.LLMCallCompletedEvent,
        le.LLMCallFailedEvent,
        te.ToolUsageStartedEvent,
        te.ToolUsageFinishedEvent,
    )
    with crewai_event_bus.scoped_handlers():
        for cls in etypes:
            crewai_event_bus.on(cls)(lambda _s, ev: events.append(ev))
        res = llm.call(MSG, **kw) if mode == "sync" else await llm.acall(MSG, **kw)
        wait_for_event_handlers()
    return res, events


def _weather_fn(mode: str, calls: list[str]) -> Any:
    def sync_fn(city: str) -> str:
        calls.append(city)
        return f"Sunny in {city}"

    async def async_fn(city: str) -> str:
        await asyncio.sleep(0)
        calls.append(city)
        return f"Sunny in {city}"

    return sync_fn if mode == "sync" else async_fn


def _assert_tool_ok(
    llm: OpenAICompletion,
    events: list[Any],
    res: Any,
    exp: list[dict[str, Any]],
    texts: list[str],
    cid: str,
    p: int,
    c: int,
) -> list[Any]:
    tcs = [
        e
        for e in _of(events, le.LLMStreamChunkEvent)
        if e.call_type == le.LLMCallType.TOOL_CALL
    ]
    assert [e.chunk for e in tcs] == texts
    done = _of(events, le.LLMCallCompletedEvent)
    assert len(done) == 1 and done[0].call_type is le.LLMCallType.TOOL_CALL
    assert _of(events, le.LLMCallFailedEvent) == []
    if isinstance(res, str):
        assert [e.output for e in _of(events, te.ToolUsageFinishedEvent)] == [res]
        assert len(_of(events, te.ToolUsageStartedEvent)) == 1
    else:
        assert res == exp and done[0].response == exp
        assert (done[0].finish_reason, done[0].response_id) == ("tool_calls", cid)
        assert done[0].usage and done[0].usage["total_tokens"] == p + c
    u = llm.get_token_usage_summary()
    assert (u.prompt_tokens, u.completion_tokens, u.total_tokens) == (p, c, p + c)
    assert u.successful_requests == 1
    return tcs


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("with_fn", [True, False])
@pytest.mark.parametrize(
    "preamble", [(), ("Let me check",), ("Let me ", "check"), ("{}",)]
)
async def test_structured_streaming_single_tool_call_and_preambles(
    mode: str, with_fn: bool, preamble: tuple[str, ...]
) -> None:
    """Sync & async handle response_model tool calls, preambles, and non-mutation."""
    ok = [_chunk({"role": "assistant", "content": "ok"}), _chunk(finish="stop")]
    llm, cap = _sse_llm(_single_chunks(preamble=preamble), ok, extra={"seed": 1})
    calls: list[str] = []
    avail = {"get_weather": _weather_fn(mode, calls)} if with_fn else None
    ckw = {"tools": WEATHER_TOOL, "available_functions": avail}
    res, events = await _run(llm, mode, response_model=StructuredAnswer, **ckw)

    assert (
        cap[0]["stream"] is True and cap[0]["response_format"]["type"] == "json_schema"
    )
    assert llm.response_format is None and llm.additional_params == {"seed": 1}

    exp = [_exp("call_weather_1", "get_weather", '{"city": "Lisbon"}')]
    tcs = _assert_tool_ok(
        llm, events, res, exp, ['{"city": ', '"Lisbon"}'], "chatcmpl-1", 12, 8
    )
    assert tcs[-1].tool_call.function.arguments == '{"city": "Lisbon"}'
    assert tcs[-1].response_id == "chatcmpl-1"
    if with_fn:
        assert res == "Sunny in Lisbon" and calls == ["Lisbon"]
        started = _of(events, te.ToolUsageStartedEvent)
        assert [e.tool_args for e in started] == [{"city": "Lisbon"}]

    followup, _ = await _run(llm, mode)
    assert followup == "ok" and "response_format" not in cap[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("with_fn", [True, False])
async def test_structured_streaming_parallel_tool_calls_interleaved(
    mode: str, with_fn: bool
) -> None:
    """Interleaved parallel tool calls emit per-index chunks and execute/return cleanly."""
    cid = "chatcmpl-par"
    u = {"prompt_tokens": 15, "completion_tokens": 10, "total_tokens": 25}
    t0 = _tc(0, '{"city": ', "call_w", "get_weather")
    chunks = [
        _chunk({"role": "assistant", "tool_calls": [t0]}, cid),
        _chunk({"tool_calls": [_tc(1, '{"city": ', "call_t", "get_time")]}, cid),
        _chunk({"tool_calls": [_tc(0, '"Tokyo"}')]}, cid),
        _chunk({"tool_calls": [_tc(1, '"Paris"}')]}, cid),
        _chunk(cid=cid, finish="tool_calls", usage=u),
        _chunk(cid=cid, choices=False),
    ]
    llm, cap = _sse_llm(chunks)
    calls: list[str] = []
    avail = {"get_time": _weather_fn(mode, calls)} if with_fn else None
    ckw = {"tools": PARALLEL_TOOLS, "available_functions": avail}
    res, events = await _run(llm, mode, response_model=StructuredAnswer, **ckw)

    assert cap[0]["response_format"]["type"] == "json_schema"
    exp = [
        _exp("call_w", "get_weather", '{"city": "Tokyo"}', 0),
        _exp("call_t", "get_time", '{"city": "Paris"}', 1),
    ]
    texts = ['{"city": ', '{"city": ', '"Tokyo"}', '"Paris"}']
    tcs = _assert_tool_ok(llm, events, res, exp, texts, cid, 15, 10)
    assert [c.tool_call.index for c in tcs if c.tool_call] == [0, 1, 0, 1]
    if with_fn:
        assert res == "Sunny in Paris" and calls == ["Paris"]
        started = _of(events, te.ToolUsageStartedEvent)
        assert [e.tool_name for e in started] == ["get_time"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_structured_streaming_valid_json_text_control(mode: str) -> None:
    """Valid structured JSON text returns BaseModel with single-counted usage."""
    cid = "chatcmpl-json"
    u = {"prompt_tokens": 10, "completion_tokens": 6, "total_tokens": 16}
    chunks = [
        _chunk({"role": "assistant", "content": '{"city": "Rome", '}, cid),
        _chunk({"content": '"summary": "Clear skies"}'}, cid),
        _chunk(cid=cid, finish="stop", usage=u),
        _chunk(cid=cid, choices=False),
    ]
    llm, cap = _sse_llm(chunks)
    tool_calls: list[str] = []
    avail = {"get_weather": lambda c: tool_calls.append(c)}
    res, events = await _run(
        llm,
        mode,
        tools=WEATHER_TOOL,
        available_functions=avail,
        response_model=StructuredAnswer,
    )

    assert cap[0]["response_format"]["type"] == "json_schema" and tool_calls == []
    assert res == StructuredAnswer(city="Rome", summary="Clear skies")
    done = _of(events, le.LLMCallCompletedEvent)
    assert len(done) == 1 and done[0].call_type is le.LLMCallType.LLM_CALL
    assert (done[0].finish_reason, done[0].response_id) == ("stop", cid)
    assert done[0].usage and done[0].usage["total_tokens"] == 16
    s = llm.get_token_usage_summary()
    assert (s.prompt_tokens, s.completion_tokens, s.total_tokens) == (10, 6, 16)
    assert s.successful_requests == 1


@pytest.mark.parametrize(
    ("args", "finish", "expected"),
    [
        (('{"city": ',), None, '{"city": '),
        (('{"city": ', '"bad'), "tool_calls", '{"city": "bad'),
    ],
)
def test_sync_structured_streaming_malformed_strict_tool_args(
    args: tuple[str, ...], finish: str | None, expected: str
) -> None:
    """Malformed strict=True tool arguments recover from get_final_completion and mid-stream."""
    llm, _ = _sse_llm(_single_chunks(args=args, finish=finish, with_usage=False))
    res = llm.call(MSG, tools=WEATHER_TOOL, response_model=StructuredAnswer)
    assert res == [_exp("call_weather_1", "get_weather", expected)]


def _txt(content: str, finish: str = "stop") -> list[dict[str, Any]]:
    return [_chunk({"role": "assistant", "content": content}), _chunk(finish=finish)]


_LEN_ERR = openai.LengthFinishReasonError
_CF_ERR = openai.ContentFilterFinishReasonError


@pytest.mark.parametrize(
    ("chunks", "exc"),
    [
        (_txt("{}"), ValidationError),
        (_txt("Let me check"), ValueError),
    ],
)
def test_sync_structured_streaming_propagates_parse_errors(
    chunks: list[dict[str, Any]], exc: type[BaseException]
) -> None:
    """Parse errors without tool_calls propagate cleanly in sync structured streaming."""
    llm, _ = _sse_llm(chunks)
    with pytest.raises(exc):
        llm.call(MSG, tools=WEATHER_TOOL, response_model=StructuredAnswer)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("with_fn", [True, False])
@pytest.mark.parametrize(
    ("chunks", "exc"),
    [
        (_txt('{"x"', "length"), _LEN_ERR),
        (_txt('{"x"', "content_filter"), _CF_ERR),
        (_single_chunks(preamble=("hi",), finish="length"), _LEN_ERR),
        (_single_chunks(preamble=("hi",), finish="content_filter"), _CF_ERR),
        (_single_chunks(finish="length"), _LEN_ERR),
        (_single_chunks(finish="content_filter"), _CF_ERR),
    ],
)
async def test_structured_streaming_propagates_finish_errors(
    mode: str, with_fn: bool, chunks: list[dict[str, Any]], exc: type[BaseException]
) -> None:
    """Sync and async structured streaming reject length/content_filter even with tool calls."""
    called: list[str] = []
    avail = {"get_weather": _weather_fn(mode, called)} if with_fn else None
    llm, _ = _sse_llm(chunks)
    with pytest.raises(exc):
        await _run(
            llm,
            mode,
            tools=WEATHER_TOOL,
            available_functions=avail,
            response_model=StructuredAnswer,
        )
    assert called == []


@pytest.mark.asyncio
@pytest.mark.parametrize("finish", ["length", "content_filter"])
async def test_async_unstructured_streaming_does_not_raise_finish_error(
    finish: str,
) -> None:
    """Non-structured async tool streaming preserves existing behavior for finish reasons."""
    llm, _ = _sse_llm(_single_chunks(finish=finish))
    res = await llm.acall(MSG, tools=WEATHER_TOOL)
    assert res == [_exp("call_weather_1", "get_weather", '{"city": "Lisbon"}')]


@pytest.mark.asyncio
async def test_async_non_basemodel_response_model_skips_model_validate() -> None:
    """Non-BaseModel response_model on acall skips model_validate_json safely."""

    class NotAModel:
        pass

    llm, _ = _sse_llm(_txt("plain text"))
    assert await llm.acall(MSG, response_model=NotAModel) == "plain text"  # type: ignore[arg-type]


def _patch_stream(
    llm: OpenAICompletion, events: list[Any], final: Any = None, err: Any = None
) -> Any:
    s = MagicMock(__enter__=MagicMock(), __exit__=MagicMock(return_value=None))
    s.__enter__.return_value, s.__iter__ = s, MagicMock(return_value=iter(events))
    s.get_final_completion = MagicMock(return_value=final, side_effect=err)
    return patch.object(
        llm._get_sync_client().beta.chat.completions, "stream", return_value=s
    )


def _ns_tc(cid: str, city: str) -> SimpleNamespace:
    fn = SimpleNamespace(name="get_weather", arguments=f'{{"city": "{city}"}}')
    return SimpleNamespace(index=0, id=cid, function=fn)


def _ns_usage(p: int, c: int) -> SimpleNamespace:
    d = {"prompt_tokens_details": None, "completion_tokens_details": None}
    return SimpleNamespace(
        prompt_tokens=p, completion_tokens=c, total_tokens=p + c, **d
    )


@pytest.mark.parametrize("with_fn", [True, False])
def test_sync_mock_stream_empty_iter_final_completion_fallback(with_fn: bool) -> None:
    """Empty stream iterator falls back to final_completion.choices[0].message.tool_calls."""
    llm = OpenAICompletion(model="gpt-4o-mini", api_key="sk-test", stream=True)
    msg = SimpleNamespace(parsed=None, tool_calls=[_ns_tc("call_final", "Madrid")])
    ch = [SimpleNamespace(finish_reason="tool_calls", message=msg)]
    final = SimpleNamespace(id="chatcmpl-empty", choices=ch, usage=_ns_usage(7, 3))
    avail = {"get_weather": lambda city: f"Warm in {city}"} if with_fn else None
    kw: dict[str, Any] = {"tools": WEATHER_TOOL, "available_functions": avail}
    with _patch_stream(llm, [], final):
        res = llm.call(MSG, response_model=StructuredAnswer, **kw)
    exp = [_exp("call_final", "get_weather", '{"city": "Madrid"}')]
    assert res == ("Warm in Madrid" if with_fn else exp)
    assert llm.get_token_usage_summary().total_tokens == 10


def test_sync_mock_stream_validation_error_and_magicmock_usage_safety() -> None:
    """Stream state survives get_final_completion ValidationError and never coerces MagicMock usage."""
    llm = OpenAICompletion(model="gpt-4o-mini", api_key="sk-test", stream=True)
    delta = SimpleNamespace(tool_calls=[_ns_tc("call_mm_1", "Vienna")])
    ch = [SimpleNamespace(finish_reason="tool_calls", delta=delta)]
    ev_valid = SimpleNamespace(
        type="chunk",
        chunk=SimpleNamespace(id="cmpl-1", choices=ch, usage=_ns_usage(8, 4)),
    )
    ev_mm = SimpleNamespace(
        type="chunk",
        chunk=SimpleNamespace(id="cmpl-2", choices=ch, usage=MagicMock()),
    )
    ve = ValidationError.from_exception_data("StructuredAnswer", [])

    with _patch_stream(llm, [ev_valid], err=ve):
        res = llm.call(MSG, tools=WEATHER_TOOL, response_model=StructuredAnswer)
    assert res == [_exp("call_mm_1", "get_weather", '{"city": "Vienna"}')]
    assert llm.get_token_usage_summary().total_tokens == 12

    for ev in (ev_valid, ev_mm):
        with _patch_stream(llm, [ev], MagicMock(choices=[])):
            llm.call(MSG, tools=WEATHER_TOOL, response_model=StructuredAnswer)
        assert llm.get_token_usage_summary().total_tokens == 24
