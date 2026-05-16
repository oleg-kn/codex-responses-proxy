"""Tests for Responses API <-> Chat Completions translation."""

import asyncio
import json
from unittest import mock

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

import role_proxy
from role_proxy import (
    responses_to_chat,
    chat_to_response_events,
    build_sse_event,
    make_usage,
)


# ============================================================
# Pure-function helpers
# ============================================================

def _run(coro):
    return asyncio.get_event_loop().run_until_complete(coro)


def _fake_upstream(text="", tool_calls=None):
    """Build a mock vLLM response body."""
    tc = tool_calls or []
    msg = {"content": text}
    if tc:
        msg["tool_calls"] = tc
    return json.dumps({
        "choices": [{"message": msg}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
    }).encode()


# --- Mock classes for ClientSession ---

class _MockSession:
    def __init__(self, body, status=200):
        self._body = body
        self._status = status
    async def __aenter__(self):
        return self
    async def __aexit__(self, *exc):
        pass
    def post(self, url, json=None):
        return _MockResponse(self._status, self._body)


class _MockResponse:
    def __init__(self, status, body):
        self.status = status
        self._body = body
    async def __aenter__(self):
        return self
    async def __aexit__(self, *exc):
        pass
    async def read(self):
        return self._body


class _MockSessionError:
    def __init__(self, side_effect):
        self._side_effect = side_effect
    async def __aenter__(self):
        return self
    async def __aexit__(self, *exc):
        pass
    def post(self, url, json=None):
        return _MockResponseError(self._side_effect)


class _MockResponseError:
    def __init__(self, side_effect):
        self.status = 200
        self._side_effect = side_effect
    async def __aenter__(self):
        return self
    async def __aexit__(self, *exc):
        pass
    async def read(self):
        raise self._side_effect


def _mock_session(body):
    return mock.Mock(return_value=_MockSession(body))

def _mock_session_error(eff):
    return mock.Mock(return_value=_MockSessionError(eff))

def _mock_session_non_200(status, body):
    return mock.Mock(return_value=_MockSession(body, status=status))


def _make_app():
    app = web.Application()
    app.router.add_route("*", "/{path:.*}", role_proxy.handle)
    return app


# ============================================================
# Existing tests: responses_to_chat tool inputs (7)
# ============================================================

class TestResponsesToChatToolInputs:
    """Test converting Responses API tool items to Chat Completions messages."""

    def test_function_call_becomes_assistant_with_tool_calls(self):
        body = {
            "model": "test",
            "input": [
                {"type": "message", "role": "user", "content": "What's in main.py?"},
                {
                    "type": "function_call",
                    "id": "item_1", "call_id": "call_abc",
                    "name": "read_file", "arguments": '{"path": "main.py"}',
                },
            ],
        }
        result = responses_to_chat(body)
        last = result["messages"][-1]
        assert last["role"] == "assistant"
        assert last["content"] is None
        assert len(last["tool_calls"]) == 1
        assert last["tool_calls"][0]["id"] == "call_abc"
        assert last["tool_calls"][0]["type"] == "function"
        assert last["tool_calls"][0]["function"]["name"] == "read_file"
        assert last["tool_calls"][0]["function"]["arguments"] == '{"path": "main.py"}'

    def test_function_call_output_becomes_tool_role(self):
        body = {
            "model": "test",
            "input": [
                {"type": "message", "role": "user", "content": "Run ls"},
                {"type": "function_call", "id": "item_1", "call_id": "call_xyz",
                 "name": "run_command", "arguments": '{"command": "ls"}'},
                {"type": "function_call_output", "call_id": "call_xyz",
                 "output": "file1.py\nfile2.py"},
            ],
        }
        result = responses_to_chat(body)
        last = result["messages"][-1]
        assert last["role"] == "tool"
        assert last["tool_call_id"] == "call_xyz"
        assert last["content"] == "file1.py\nfile2.py"

    def test_full_roundtrip_request(self):
        body = {
            "model": "test", "instructions": "You are helpful",
            "input": [
                {"type": "message", "role": "user", "content": "Read foo.txt"},
                {"type": "function_call", "id": "item_1", "call_id": "call_1",
                 "name": "read_file", "arguments": '{"path": "foo.txt"}'},
                {"type": "function_call_output", "call_id": "call_1", "output": "Hello World"},
            ],
        }
        result = responses_to_chat(body)
        assert len(result["messages"]) == 4
        assert result["messages"][0] == {"role": "system", "content": "You are helpful"}
        assert result["messages"][1]["role"] == "user"
        assert result["messages"][2]["role"] == "assistant"
        assert result["messages"][2]["tool_calls"][0]["id"] == "call_1"
        assert result["messages"][3]["role"] == "tool"
        assert result["messages"][3]["content"] == "Hello World"

    def test_roundtrip_with_output_after_tool_call(self):
        body = {
            "model": "test", "instructions": "Be concise",
            "input": [
                {"type": "message", "role": "user", "content": "Read file"},
                {"type": "function_call", "id": "item_1", "call_id": "call_1",
                 "name": "read_file", "arguments": '{"path": "a.txt"}'},
                {"type": "function_call_output", "call_id": "call_1", "output": "contents here"},
            ],
        }
        result = responses_to_chat(body)
        assert len(result["messages"]) == 4
        assert result["messages"][2]["role"] == "assistant"
        assert result["messages"][3]["role"] == "tool"
        assert result["messages"][3]["tool_call_id"] == "call_1"

    def test_multiple_parallel_tool_calls(self):
        body = {
            "model": "test",
            "input": [
                {"type": "message", "role": "user", "content": "Read two files"},
                {"type": "function_call", "id": "item_1", "call_id": "call_1",
                 "name": "read_file", "arguments": '{"path": "a.txt"}'},
                {"type": "function_call", "id": "item_2", "call_id": "call_2",
                 "name": "read_file", "arguments": '{"path": "b.txt"}'},
                {"type": "function_call_output", "call_id": "call_1", "output": "content A"},
                {"type": "function_call_output", "call_id": "call_2", "output": "content B"},
            ],
        }
        result = responses_to_chat(body)
        assistant_msgs = [m for m in result["messages"] if m["role"] == "assistant"]
        tool_msgs = [m for m in result["messages"] if m["role"] == "tool"]
        assert len(assistant_msgs) == 1
        assert len(assistant_msgs[0]["tool_calls"]) == 2
        assert len(tool_msgs) == 2

    def test_custom_tool_call(self):
        body = {
            "model": "test",
            "input": [
                {"type": "message", "role": "user", "content": "Do something"},
                {"type": "custom_tool_call", "id": "item_1", "call_id": "call_custom",
                 "name": "freeform_tool", "input": '{"action": "write", "path": "test.txt"}'},
                {"type": "custom_tool_call_output", "call_id": "call_custom",
                 "output": "Written successfully"},
            ],
        }
        result = responses_to_chat(body)
        assistant_msgs = [m for m in result["messages"] if m["role"] == "assistant"]
        tool_msgs = [m for m in result["messages"] if m["role"] == "tool"]
        assert len(assistant_msgs) == 1
        assert assistant_msgs[0]["tool_calls"][0]["id"] == "call_custom"
        assert len(tool_msgs) == 1
        assert tool_msgs[0]["content"] == "Written successfully"

    def test_function_call_output_with_structured_content(self):
        body = {
            "model": "test",
            "input": [
                {"type": "message", "role": "user", "content": "Search"},
                {"type": "function_call", "id": "item_1", "call_id": "call_1",
                 "name": "search", "arguments": '{"query": "test"}'},
                {"type": "function_call_output", "call_id": "call_1",
                 "output": [{"type": "input_text", "text": "Found 3 results"}]},
            ],
        }
        result = responses_to_chat(body)
        tool_msgs = [m for m in result["messages"] if m["role"] == "tool"]
        assert len(tool_msgs) == 1
        assert isinstance(tool_msgs[0]["content"], str)


# ============================================================
# Existing tests: chat_to_response_events (4)
# ============================================================

class TestChatToResponseEvents:
    """Test converting Chat Completions response to Responses SSE events."""

    def test_text_response_events(self):
        vllm = {
            "choices": [{"message": {"role": "assistant", "content": "Hello!"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
        events = chat_to_response_events(vllm, "test-model")
        assert len(events) == 5  # created, added, delta, done, completed
        assert events[0]["type"] == "response.created"
        assert events[2]["type"] == "response.output_text.delta"
        assert events[2]["delta"] == "Hello!"
        assert events[4]["type"] == "response.completed"

    def test_tool_call_response_events(self):
        vllm = {
            "choices": [{
                "message": {
                    "role": "assistant", "content": None,
                    "tool_calls": [{
                        "id": "call_abc", "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path": "main.py"}'},
                    }],
                },
                "finish_reason": "tool_calls",
            }],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
        }
        events = chat_to_response_events(vllm, "test-model")
        assert events[0]["type"] == "response.created"
        added = events[1]
        assert added["type"] == "response.output_item.added"
        assert added["item"]["type"] == "function_call"
        delta = events[2]
        assert delta["type"] == "response.function_call_arguments.delta"
        assert delta["delta"] == '{"path": "main.py"}'
        done = events[3]
        assert done["type"] == "response.function_call_arguments.done"
        assert done["name"] == "read_file"
        assert done["call_id"] == "call_abc"
        item_done = events[4]
        assert item_done["type"] == "response.output_item.done"
        assert item_done["item"]["call_id"] == "call_abc"
        assert events[5]["type"] == "response.completed"
        completed_output = events[5]["response"]["output"]
        assert len(completed_output) == 1
        assert completed_output[0]["type"] == "function_call"

    def test_multiple_parallel_tool_calls(self):
        vllm = {
            "choices": [{
                "message": {
                    "role": "assistant", "content": None,
                    "tool_calls": [
                        {"id": "call_1", "type": "function",
                         "function": {"name": "read_file", "arguments": '{"path": "a"}'}},
                        {"id": "call_2", "type": "function",
                         "function": {"name": "read_file", "arguments": '{"path": "b"}'}},
                    ],
                },
                "finish_reason": "tool_calls",
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 15, "total_tokens": 25},
        }
        events = chat_to_response_events(vllm, "test-model")
        added_events = [e for e in events if e["type"] == "response.output_item.added"]
        assert len(added_events) == 2
        delta_events = [e for e in events if e["type"] == "response.function_call_arguments.delta"]
        assert len(delta_events) == 2
        completed = [e for e in events if e["type"] == "response.completed"][0]
        assert len(completed["response"]["output"]) == 2

    def test_tool_call_with_text_preamble(self):
        vllm = {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "Let me read that file for you.",
                    "tool_calls": [{"id": "call_x", "type": "function",
                                    "function": {"name": "read_file", "arguments": "{}"}}],
                },
                "finish_reason": "tool_calls",
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
        }
        events = chat_to_response_events(vllm, "test-model")
        added_events = [e for e in events if e["type"] == "response.output_item.added"]
        item_types = [e["item"]["type"] for e in added_events]
        assert "message" in item_types
        assert "function_call" in item_types


# ============================================================
# NEW: build_sse_event (4 tests)
# ============================================================

class TestBuildSseEvent:
    def test_basic_format(self):
        result = build_sse_event("test.event", {"key": "value"})
        assert result == b'event: test.event\ndata: {"key": "value"}\n\n'

    def test_empty_data(self):
        assert build_sse_event("x", {}) == b"event: x\ndata: {}\n\n"

    def test_special_characters_roundtrip(self):
        data = {"text": "hello\nworld", "quote": 'say "hi"', "snow": "\u2603"}
        result = build_sse_event("test", data)
        json_part = result.decode().split("data: ")[1].strip()
        assert json.loads(json_part) == data

    def test_nested_data(self):
        data = {"outer": {"inner": [1, 2, 3]}}
        result = build_sse_event("nested", data)
        json_part = result.decode().split("data: ")[1].strip()
        assert json.loads(json_part) == data


# ============================================================
# NEW: make_usage (5 tests)
# ============================================================

class TestMakeUsage:
    def test_none_input(self):
        result = make_usage(None)
        assert result["input_tokens"] == 0
        assert result["output_tokens"] == 0
        assert result["total_tokens"] == 0
        assert result["input_tokens_details"] is None
        assert result["output_tokens_details"] is None

    def test_empty_dict(self):
        assert make_usage({}) == {
            "input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
            "input_tokens_details": None, "output_tokens_details": None,
        }

    def test_full_mapping(self):
        usage = {
            "prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30,
            "prompt_tokens_details": {"cache_hit": 5},
            "completion_tokens_details": {"reasoning": 10},
        }
        result = make_usage(usage)
        assert result["input_tokens"] == 10
        assert result["output_tokens"] == 20
        assert result["total_tokens"] == 30
        assert result["input_tokens_details"] == {"cache_hit": 5}
        assert result["output_tokens_details"] == {"reasoning": 10}

    def test_partial_dict(self):
        result = make_usage({"prompt_tokens": 42})
        assert result["input_tokens"] == 42
        assert result["output_tokens"] == 0
        assert result["total_tokens"] == 0

    def test_details_fields_preserved(self):
        usage = {
            "prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3,
            "prompt_tokens_details": {"audio_tokens": 100},
            "completion_tokens_details": {"accepted_prediction_tokens": 50},
        }
        result = make_usage(usage)
        assert result["input_tokens_details"] == {"audio_tokens": 100}
        assert result["output_tokens_details"] == {"accepted_prediction_tokens": 50}


# ============================================================
# NEW: responses_to_chat edge cases (10 tests)
# ============================================================

class TestResponsesToChatEdgeCases:
    def _base(self, **kw):
        base = {"model": "m", "instructions": None, "input": [], "tools": []}
        base.update(kw)
        return base

    def test_string_items_in_input(self):
        result = responses_to_chat(self._base(input=["hello", "world"]))
        assert len(result["messages"]) == 2
        assert result["messages"][0] == {"role": "user", "content": "hello"}
        assert result["messages"][1] == {"role": "user", "content": "world"}

    def test_developer_role_skipping(self):
        result = responses_to_chat(self._base(input=[{"role": "developer", "content": "skip"}]))
        assert result["messages"] == []

    def test_structured_content_flattening(self):
        content = [
            {"type": "input_text", "text": "line1"},
            {"type": "input_image", "detail": "auto"},
            {"type": "input_text", "text": "line2"},
        ]
        result = responses_to_chat(self._base(input=[{"role": "user", "content": content}]))
        assert result["messages"][0]["content"] == "line1\nline2"

    def test_non_dict_items_skipped(self):
        result = responses_to_chat(self._base(input=[123, None, True, "keep"]))
        assert len(result["messages"]) == 1
        assert result["messages"][0]["content"] == "keep"

    def test_web_search_tool_filtered(self):
        result = responses_to_chat(self._base(tools=[
            {"type": "web_search", "name": "search"},
            {"type": "function", "name": "calc", "parameters": {"type": "object"}},
        ]))
        assert len(result["tools"]) == 1
        assert result["tools"][0]["function"]["name"] == "calc"

    def test_missing_tool_description(self):
        result = responses_to_chat(self._base(tools=[{"type": "function", "name": "f"}]))
        assert result["tools"][0]["function"]["description"] == ""

    def test_missing_tool_parameters(self):
        result = responses_to_chat(self._base(tools=[{"type": "function", "name": "f", "description": "d"}]))
        assert result["tools"][0]["function"]["parameters"] == {"type": "object", "properties": {}}

    def test_assistant_role_passthrough(self):
        result = responses_to_chat(self._base(input=[{"role": "assistant", "content": "I help"}]))
        assert result["messages"][0]["role"] == "assistant"
        assert result["messages"][0]["content"] == "I help"

    def test_default_role_no_role_field(self):
        result = responses_to_chat(self._base(input=[{"content": "no role"}]))
        assert result["messages"][0]["role"] == "user"

    def test_empty_and_missing_instructions(self):
        body = self._base()
        del body["instructions"]
        result = responses_to_chat(body)
        assert not any(m["role"] == "system" for m in result["messages"])

        result2 = responses_to_chat(self._base(instructions=""))
        assert not any(m["role"] == "system" for m in result2["messages"])


# ============================================================
# NEW: responses_to_chat basics (4 tests)
# ============================================================

class TestResponsesToChatBasic:
    def _base(self, **kw):
        base = {"model": "m", "instructions": None, "input": [], "tools": []}
        base.update(kw)
        return base

    def test_system_message_from_instructions(self):
        result = responses_to_chat(self._base(
            instructions="be nice", input=[{"role": "user", "content": "hi"}],
        ))
        assert result["messages"][0]["role"] == "system"
        assert result["messages"][0]["content"] == "be nice"

    def test_tools_passed_through(self):
        tools = [{"type": "function", "name": "add", "description": "adds", "parameters": {"type": "object"}}]
        result = responses_to_chat(self._base(tools=tools))
        assert len(result["tools"]) == 1
        assert result["tools"][0]["function"]["name"] == "add"

    def test_no_tools_when_empty(self):
        result = responses_to_chat(self._base(tools=[]))
        assert result["tools"] is None

    def test_stream_always_false(self):
        assert responses_to_chat(self._base())["stream"] is False


# ============================================================
# NEW: chat_to_response_events edge cases (4 tests)
# ============================================================

class TestChatToResponseEventsEdgeCases:
    def test_empty_choices(self):
        events = chat_to_response_events({"choices": [], "usage": None}, "m")
        types = [e["type"] for e in events]
        assert types == ["response.created", "response.completed"]

    def test_missing_message_in_choice(self):
        events = chat_to_response_events(
            {"choices": [{"finish_reason": "stop"}], "usage": None}, "m",
        )
        completed = events[-1]["response"]
        assert completed["output"] == []

    def test_missing_usage_defaults_to_zeros(self):
        events = chat_to_response_events(
            {"choices": [{"message": {"content": "x"}}]}, "m",
        )
        usage = events[-1]["response"]["usage"]
        assert usage["input_tokens"] == 0
        assert usage["output_tokens"] == 0

    def test_multiple_choices_produce_separate_events(self):
        vllm = {
            "choices": [
                {"message": {"content": "first "}},
                {"message": {"content": "second"}},
            ],
            "usage": None,
        }
        events = chat_to_response_events(vllm, "m")
        added = [e for e in events if e["type"] == "response.output_item.added"]
        assert len(added) == 2


# ============================================================
# NEW: handle error paths (4 tests)
# ============================================================

class TestHandleErrorPaths:
    def test_invalid_json_returns_400(self):
        async def _():
            async with TestClient(TestServer(_make_app())) as client:
                resp = await client.post("/v1/chat", data="not json",
                                        headers={"Content-Type": "application/json"})
                assert resp.status == 400
                assert "Invalid JSON" in await resp.text()
        _run(_())

    def test_upstream_timeout_returns_504(self):
        async def _():
            with mock.patch.object(role_proxy, "ClientSession", _mock_session_error(asyncio.TimeoutError())):
                async with TestClient(TestServer(_make_app())) as client:
                    resp = await client.post("/v1/chat", json={"model": "m", "input": []})
                    assert resp.status == 504
                    assert "timeout" in await resp.text()
        _run(_())

    def test_generic_exception_returns_500(self):
        async def _():
            with mock.patch.object(role_proxy, "ClientSession", _mock_session_error(RuntimeError("boom"))):
                async with TestClient(TestServer(_make_app())) as client:
                    resp = await client.post("/v1/chat", json={"model": "m", "input": []})
                    assert resp.status == 500
                    assert "boom" in await resp.text()
        _run(_())

    def test_non_200_upstream_passthrough(self):
        async def _():
            err = json.dumps({"error": {"message": "rate limited"}}).encode()
            with mock.patch.object(role_proxy, "ClientSession", _mock_session_non_200(429, err)):
                async with TestClient(TestServer(_make_app())) as client:
                    resp = await client.post("/v1/chat", json={"model": "m", "input": []})
                    assert resp.status == 429
                    assert "rate limited" in await resp.text()
        _run(_())


# ============================================================
# NEW: handle success path (3 tests)
# ============================================================

class TestHandleSuccessPath:
    def test_sse_streaming_response(self):
        async def _():
            upstream = _fake_upstream("hello there")
            with mock.patch.object(role_proxy, "ClientSession", _mock_session(upstream)):
                async with TestClient(TestServer(_make_app())) as client:
                    resp = await client.post("/v1/chat", json={"model": "m", "input": [{"role": "user", "content": "hi"}]})
                    assert resp.status == 200
                    assert "event-stream" in resp.headers["Content-Type"]
                    raw = await resp.read()
                    assert b"hello there" in raw
                    assert b"response.created" in raw
                    assert b"response.completed" in raw
        _run(_())

    def test_wildcard_route_matching(self):
        async def _():
            upstream = _fake_upstream("ok")
            with mock.patch.object(role_proxy, "ClientSession", _mock_session(upstream)):
                async with TestClient(TestServer(_make_app())) as client:
                    for path in ["/v1/chat/completions", "/openai/chat", "/anything/at/all"]:
                        resp = await client.post(path, json={"model": "m", "input": []})
                        assert resp.status == 200, f"{path} returned {resp.status}"
        _run(_())

    def test_tool_call_sse_events(self):
        async def _():
            tc = [{"id": "tc1", "type": "function", "function": {"name": "add", "arguments": "{}"}}]
            upstream = _fake_upstream("computing", tool_calls=tc)
            with mock.patch.object(role_proxy, "ClientSession", _mock_session(upstream)):
                async with TestClient(TestServer(_make_app())) as client:
                    resp = await client.post("/v1/chat", json={"model": "m", "input": []})
                    raw = await resp.read()
                    assert b"function_call" in raw
                    assert b"read_file" not in raw  # our mock uses "add"
                    assert b"add" in raw
        _run(_())


# ============================================================
# NEW: handle SSE / edge cases (6 tests)
# ============================================================

class TestHandleEdgeCases:
    def test_event_sequence_order(self):
        async def _():
            upstream = _fake_upstream("answer")
            with mock.patch.object(role_proxy, "ClientSession", _mock_session(upstream)):
                async with TestClient(TestServer(_make_app())) as client:
                    resp = await client.post("/v1/chat", json={"model": "m", "input": [{"role": "user", "content": "hi"}]})
                    raw = await resp.read()
                    expected = [
                        b"response.created",
                        b"response.output_item.added",
                        b"response.output_text.delta",
                        b"response.output_item.done",
                        b"response.completed",
                    ]
                    last = -1
                    for ev in expected:
                        pos = raw.find(ev)
                        assert pos > last, f"{ev} not in order"
                        last = pos
        _run(_())

    def test_response_completed_contains_usage(self):
        async def _():
            upstream = _fake_upstream("x")
            with mock.patch.object(role_proxy, "ClientSession", _mock_session(upstream)):
                async with TestClient(TestServer(_make_app())) as client:
                    resp = await client.post("/v1/chat", json={"model": "m", "input": []})
                    raw = await resp.read()
                    marker = b"event: response.completed\ndata: "
                    payload = raw.split(marker)[1].split(b"\n\n")[0].decode()
                    usage = json.loads(payload)["response"]["usage"]
                    assert usage["input_tokens"] == 5
                    assert usage["output_tokens"] == 10
                    assert usage["total_tokens"] == 15
        _run(_())

    def test_content_headers(self):
        async def _():
            upstream = _fake_upstream("x")
            with mock.patch.object(role_proxy, "ClientSession", _mock_session(upstream)):
                async with TestClient(TestServer(_make_app())) as client:
                    resp = await client.post("/v1/chat", json={"model": "m", "input": []})
                    assert "event-stream" in resp.headers["Content-Type"]
                    assert resp.headers["Cache-Control"] == "no-cache"
        _run(_())

    def test_response_id_format(self):
        async def _():
            upstream = _fake_upstream("x")
            with mock.patch.object(role_proxy, "ClientSession", _mock_session(upstream)):
                async with TestClient(TestServer(_make_app())) as client:
                    resp = await client.post("/v1/chat", json={"model": "m", "input": []})
                    raw = await resp.read()
                    marker = b"event: response.created\ndata: "
                    payload = raw.split(marker)[1].split(b"\n\n")[0].decode()
                    rid = json.loads(payload)["response"]["id"]
                    assert rid.startswith("resp_")
                    assert len(rid) == 29  # "resp_" + 24 hex
        _run(_())

    def test_model_in_completed_event(self):
        async def _():
            upstream = _fake_upstream("x")
            with mock.patch.object(role_proxy, "ClientSession", _mock_session(upstream)):
                async with TestClient(TestServer(_make_app())) as client:
                    resp = await client.post("/v1/chat", json={"model": "my-model", "input": []})
                    raw = await resp.read()
                    assert b"my-model" in raw
        _run(_())

    def test_empty_choices_returns_200(self):
        async def _():
            upstream = json.dumps({"choices": [], "usage": None}).encode()
            with mock.patch.object(role_proxy, "ClientSession", _mock_session(upstream)):
                async with TestClient(TestServer(_make_app())) as client:
                    resp = await client.post("/v1/chat", json={"model": "m", "input": []})
                    assert resp.status == 200
                    raw = await resp.read()
                    assert b"response.completed" in raw
        _run(_())
