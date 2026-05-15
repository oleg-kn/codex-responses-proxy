"""Tests for Responses API <-> Chat Completions translation."""

import json
import pytest
from role_proxy import responses_to_chat, chat_to_response_events


# --- responses_to_chat: tool input items -> Chat Completions ---

class TestResponsesToChatToolInputs:
    """Test converting Responses API tool items to Chat Completions messages."""

    def test_function_call_becomes_assistant_with_tool_calls(self):
        """FunctionCall item -> assistant message with tool_calls array."""
        body = {
            "model": "test",
            "input": [
                {"type": "message", "role": "user", "content": "What's in main.py?"},
                {
                    "type": "function_call",
                    "id": "item_1",
                    "call_id": "call_abc",
                    "name": "read_file",
                    "arguments": '{"path": "main.py"}',
                },
            ],
        }
        result = responses_to_chat(body)
        # Last message should be assistant with tool_calls
        last = result["messages"][-1]
        assert last["role"] == "assistant"
        assert last["content"] is None
        assert len(last["tool_calls"]) == 1
        assert last["tool_calls"][0]["id"] == "call_abc"
        assert last["tool_calls"][0]["type"] == "function"
        assert last["tool_calls"][0]["function"]["name"] == "read_file"
        assert last["tool_calls"][0]["function"]["arguments"] == '{"path": "main.py"}'

    def test_function_call_output_becomes_tool_role(self):
        """FunctionCallOutput item -> tool role message."""
        body = {
            "model": "test",
            "input": [
                {"type": "message", "role": "user", "content": "Run ls"},
                {
                    "type": "function_call",
                    "id": "item_1",
                    "call_id": "call_xyz",
                    "name": "run_command",
                    "arguments": '{"command": "ls"}',
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_xyz",
                    "output": "file1.py\nfile2.py",
                },
            ],
        }
        result = responses_to_chat(body)
        # Last message should be tool role
        last = result["messages"][-1]
        assert last["role"] == "tool"
        assert last["tool_call_id"] == "call_xyz"
        assert last["content"] == "file1.py\nfile2.py"

    def test_full_roundtrip_request(self):
        """Complete request: user -> function_call -> function_call_output."""
        body = {
            "model": "test",
            "instructions": "You are helpful",
            "input": [
                {"type": "message", "role": "user", "content": "Read foo.txt"},
                {
                    "type": "function_call",
                    "id": "item_1",
                    "call_id": "call_1",
                    "name": "read_file",
                    "arguments": '{"path": "foo.txt"}',
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": "Hello World",
                },
            ],
        }
        result = responses_to_chat(body)
        # system + user + assistant (tool_calls) + tool (output)
        assert len(result["messages"]) == 4
        assert result["messages"][0] == {"role": "system", "content": "You are helpful"}
        assert result["messages"][1]["role"] == "user"
        assert result["messages"][2]["role"] == "assistant"
        assert result["messages"][2]["tool_calls"][0]["id"] == "call_1"
        assert result["messages"][3]["role"] == "tool"
        assert result["messages"][3]["content"] == "Hello World"

    def test_roundtrip_with_output_after_tool_call(self):
        """Tool call followed by output produces assistant+tool message pair."""
        body = {
            "model": "test",
            "instructions": "Be concise",
            "input": [
                {"type": "message", "role": "user", "content": "Read file"},
                {
                    "type": "function_call",
                    "id": "item_1",
                    "call_id": "call_1",
                    "name": "read_file",
                    "arguments": '{"path": "a.txt"}',
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": "contents here",
                },
            ],
        }
        result = responses_to_chat(body)
        # system + user + assistant (tool_calls) + tool (output)
        assert len(result["messages"]) == 4
        assert result["messages"][2]["role"] == "assistant"
        assert result["messages"][3]["role"] == "tool"
        assert result["messages"][3]["tool_call_id"] == "call_1"

    def test_multiple_parallel_tool_calls(self):
        """Multiple function_call items -> separate assistant messages or combined."""
        body = {
            "model": "test",
            "input": [
                {"type": "message", "role": "user", "content": "Read two files"},
                {
                    "type": "function_call",
                    "id": "item_1",
                    "call_id": "call_1",
                    "name": "read_file",
                    "arguments": '{"path": "a.txt"}',
                },
                {
                    "type": "function_call",
                    "id": "item_2",
                    "call_id": "call_2",
                    "name": "read_file",
                    "arguments": '{"path": "b.txt"}',
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": "content A",
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_2",
                    "output": "content B",
                },
            ],
        }
        result = responses_to_chat(body)
        # Find assistant messages with tool_calls
        assistant_msgs = [m for m in result["messages"] if m["role"] == "assistant"]
        tool_msgs = [m for m in result["messages"] if m["role"] == "tool"]
        # Two parallel calls should be combined into one assistant message
        assert len(assistant_msgs) == 1
        assert len(assistant_msgs[0]["tool_calls"]) == 2
        # Two tool outputs
        assert len(tool_msgs) == 2

    def test_custom_tool_call(self):
        """CustomToolCall item -> assistant with tool_calls (same as FunctionCall)."""
        body = {
            "model": "test",
            "input": [
                {"type": "message", "role": "user", "content": "Do something"},
                {
                    "type": "custom_tool_call",
                    "id": "item_1",
                    "call_id": "call_custom",
                    "name": "freeform_tool",
                    "input": '{"action": "write", "path": "test.txt"}',
                },
                {
                    "type": "custom_tool_call_output",
                    "call_id": "call_custom",
                    "output": "Written successfully",
                },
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
        """FunctionCallOutput with content_items array -> serialized as string."""
        body = {
            "model": "test",
            "input": [
                {"type": "message", "role": "user", "content": "Search"},
                {
                    "type": "function_call",
                    "id": "item_1",
                    "call_id": "call_1",
                    "name": "search",
                    "arguments": '{"query": "test"}',
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": [
                        {"type": "input_text", "text": "Found 3 results"},
                    ],
                },
            ],
        }
        result = responses_to_chat(body)
        tool_msgs = [m for m in result["messages"] if m["role"] == "tool"]
        assert len(tool_msgs) == 1
        # Structured output should be flattened to string
        assert isinstance(tool_msgs[0]["content"], str)


# --- chat_to_response_events: vLLM tool_calls -> Responses SSE ---

class TestChatToResponseEvents:
    """Test converting Chat Completions response to Responses SSE events."""

    def test_text_response_events(self):
        """Plain text response produces message SSE events."""
        vllm_response = {
            "id": "chatcmpl-123",
            "choices": [
                {
                    "message": {"role": "assistant", "content": "Hello!"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
        events = chat_to_response_events(vllm_response, "test-model")
        assert len(events) == 5  # created, added, delta, done, completed
        assert events[0]["type"] == "response.created"
        assert events[2]["type"] == "response.output_text.delta"
        assert events[2]["delta"] == "Hello!"
        assert events[4]["type"] == "response.completed"

    def test_tool_call_response_events(self):
        """Tool call response produces function_call SSE events."""
        vllm_response = {
            "id": "chatcmpl-456",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_abc",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": '{"path": "main.py"}',
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
        }
        events = chat_to_response_events(vllm_response, "test-model")
        # created, output_item.added, func_args.delta, func_args.done,
        # output_item.done, completed
        assert events[0]["type"] == "response.created"
        # output_item.added with function_call type
        added = events[1]
        assert added["type"] == "response.output_item.added"
        assert added["item"]["type"] == "function_call"
        # function_call_arguments.delta
        delta = events[2]
        assert delta["type"] == "response.function_call_arguments.delta"
        assert delta["delta"] == '{"path": "main.py"}'
        # function_call_arguments.done
        done = events[3]
        assert done["type"] == "response.function_call_arguments.done"
        assert done["name"] == "read_file"
        assert done["arguments"] == '{"path": "main.py"}'
        assert done["call_id"] == "call_abc"
        # output_item.done
        item_done = events[4]
        assert item_done["type"] == "response.output_item.done"
        assert item_done["item"]["type"] == "function_call"
        assert item_done["item"]["call_id"] == "call_abc"
        assert item_done["item"]["name"] == "read_file"
        # response.completed
        assert events[5]["type"] == "response.completed"
        # completed response output should contain the function_call item
        completed_output = events[5]["response"]["output"]
        assert len(completed_output) == 1
        assert completed_output[0]["type"] == "function_call"
        assert completed_output[0]["call_id"] == "call_abc"

    def test_multiple_parallel_tool_calls(self):
        """Multiple tool calls produce separate function_call event groups."""
        vllm_response = {
            "id": "chatcmpl-789",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": '{"path": "a"}'},
                            },
                            {
                                "id": "call_2",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": '{"path": "b"}'},
                            },
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 15, "total_tokens": 25},
        }
        events = chat_to_response_events(vllm_response, "test-model")
        # Count function_call output items added
        added_events = [e for e in events if e["type"] == "response.output_item.added"]
        assert len(added_events) == 2
        # Count function_call_arguments.delta events
        delta_events = [e for e in events if e["type"] == "response.function_call_arguments.delta"]
        assert len(delta_events) == 2
        # completed response should have 2 function_call items
        completed = [e for e in events if e["type"] == "response.completed"][0]
        assert len(completed["response"]["output"]) == 2

    def test_tool_call_with_text_preamble(self):
        """Tool call with text content produces both text and function_call events."""
        vllm_response = {
            "id": "chatcmpl-999",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Let me read that file for you.",
                        "tool_calls": [
                            {
                                "id": "call_x",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": "{}"},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
        }
        events = chat_to_response_events(vllm_response, "test-model")
        # Should have both text and function_call output items
        added_events = [e for e in events if e["type"] == "response.output_item.added"]
        item_types = [e["item"]["type"] for e in added_events]
        assert "message" in item_types
        assert "function_call" in item_types
