#!/usr/bin/env python3
"""Proxy that bridges OpenAI Responses API to Chat Completions API.

Allows OpenAI Codex CLI (which uses Responses API) to work with local
inference servers like vLLM that only support Chat Completions.

Usage:
    VLLM_URL=http://your-vllm-server:8080 python3 role_proxy.py

Then configure Codex to use http://127.0.0.1:3000/v1 as the provider base_url.
"""

import asyncio
import json
import os
import sys
import time
import uuid

from aiohttp import web, ClientSession, ClientTimeout

VLLM_URL = os.environ.get("VLLM_URL", "http://localhost:8080")
BIND_PORT = int(os.environ.get("PROXY_PORT", "3000"))
TIMEOUT = ClientTimeout(total=300)


def responses_to_chat(body: dict) -> dict:
    """Convert Responses API request to Chat Completions format."""
    messages: list[dict] = []

    # Top-level instructions become system message
    if body.get("instructions"):
        messages.append({"role": "system", "content": body["instructions"]})

    # Input messages (skip developer role since instructions covers it)
    # Collect tool calls to combine parallel calls into single assistant messages
    pending_tool_calls: list[dict] = []

    def flush_tool_calls():
        nonlocal pending_tool_calls
        if not pending_tool_calls:
            return
        messages.append({
            "role": "assistant",
            "content": None,
            "tool_calls": pending_tool_calls,
        })
        pending_tool_calls = []

    for item in body.get("input", []):
        if isinstance(item, str):
            flush_tool_calls()
            messages.append({"role": "user", "content": item})
            continue
        if not isinstance(item, dict):
            continue

        item_type = item.get("type")

        # Handle Responses API tool call items
        if item_type in ("function_call", "custom_tool_call"):
            # Use "input" field for custom_tool_call, "arguments" for function_call
            args = item.get("arguments") or item.get("input", "")
            pending_tool_calls.append({
                "id": item["call_id"],
                "type": "function",
                "function": {
                    "name": item["name"],
                    "arguments": args,
                },
            })
            continue

        # Handle tool output items
        if item_type in ("function_call_output", "custom_tool_call_output"):
            flush_tool_calls()
            output = item.get("output", "")
            # Flatten structured output to string
            if isinstance(output, list):
                output = "\n".join(
                    c.get("text", "")
                    for c in output
                    if isinstance(c, dict) and c.get("type") == "input_text"
                )
            messages.append({
                "role": "tool",
                "tool_call_id": item["call_id"],
                "content": output,
            })
            continue

        # Regular message items
        role = item.get("role", "user")
        if role == "developer":
            # Skip - instructions field already carries system prompt
            continue
        flush_tool_calls()
        content = item.get("content", "")
        # Flatten structured content [{"type":"input_text","text":"..."}] to string
        if isinstance(content, list):
            content = "\n".join(
                c.get("text", "")
                for c in content
                if isinstance(c, dict) and c.get("type") == "input_text"
            )
        messages.append({"role": role, "content": content})

    # Flush any remaining tool calls at end
    flush_tool_calls()

    # Convert function tools to Chat Completions format
    tools: list[dict] = []
    for t in body.get("tools", []):
        if t.get("type") == "function":
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t.get(
                            "parameters", {"type": "object", "properties": {}}
                        ),
                    },
                }
            )
        # Skip web_search type (Responses API specific, no Chat Completions equivalent)

    return {
        "model": body["model"],
        "messages": messages,
        "stream": False,
        "tools": tools or None,
    }


def make_usage(vllm_usage: dict | None) -> dict:
    """Map vLLM usage fields to Responses API usage format."""
    if not vllm_usage:
        vllm_usage = {}
    return {
        "input_tokens": vllm_usage.get("prompt_tokens", 0),
        "output_tokens": vllm_usage.get("completion_tokens", 0),
        "total_tokens": vllm_usage.get("total_tokens", 0),
        "input_tokens_details": vllm_usage.get("prompt_tokens_details"),
        "output_tokens_details": vllm_usage.get("completion_tokens_details"),
    }


def chat_to_response_events(vllm_response: dict, model: str) -> list[dict]:
    """Convert Chat Completions response to Responses SSE events."""
    resp_id = uuid.uuid4().hex[:24]
    ts = int(time.time())
    usage = make_usage(vllm_response.get("usage"))

    events: list[dict] = []
    output_items: list[dict] = []
    output_index = 0

    # response.created
    events.append({
        "type": "response.created",
        "response": {
            "id": f"resp_{resp_id}",
            "object": "response",
            "created_at": ts,
            "status": "in_progress",
            "status_details": None,
            "output": [],
            "usage": None,
        },
    })

    for choice in vllm_response.get("choices", []):
        msg = choice.get("message", {})
        text = msg.get("content") or ""
        tool_calls = msg.get("tool_calls") or []

        # Emit text as message output item
        if text:
            msg_id = f"msg_{output_index}"
            events.append({
                "type": "response.output_item.added",
                "index": output_index,
                "item": {
                    "type": "message",
                    "id": msg_id,
                    "status": "in_progress",
                    "role": "assistant",
                    "content": [],
                },
            })
            events.append({
                "type": "response.output_text.delta",
                "item_id": msg_id,
                "output_index": output_index,
                "content_index": 0,
                "delta": text,
            })
            events.append({
                "type": "response.output_item.done",
                "index": output_index,
                "item": {
                    "type": "message",
                    "id": msg_id,
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": text,
                            "annotations": [],
                        }
                    ],
                    "end_turn": not tool_calls,
                },
            })
            output_items.append(events[-1]["item"])
            output_index += 1

        # Emit each tool call as function_call output item
        for tc in tool_calls:
            fc_id = f"fc_{tc['id']}"
            events.append({
                "type": "response.output_item.added",
                "index": output_index,
                "item": {
                    "type": "function_call",
                    "id": fc_id,
                    "call_id": tc["id"],
                    "name": tc["function"]["name"],
                    "arguments": tc["function"]["arguments"],
                },
            })
            events.append({
                "type": "response.function_call_arguments.delta",
                "item_id": fc_id,
                "output_index": output_index,
                "delta": tc["function"]["arguments"],
            })
            events.append({
                "type": "response.function_call_arguments.done",
                "item_id": fc_id,
                "output_index": output_index,
                "name": tc["function"]["name"],
                "arguments": tc["function"]["arguments"],
                "call_id": tc["id"],
            })
            events.append({
                "type": "response.output_item.done",
                "index": output_index,
                "item": {
                    "type": "function_call",
                    "id": fc_id,
                    "call_id": tc["id"],
                    "name": tc["function"]["name"],
                    "arguments": tc["function"]["arguments"],
                    "status": "completed",
                },
            })
            output_items.append(events[-1]["item"])
            output_index += 1

    # response.completed
    events.append({
        "type": "response.completed",
        "response": {
            "id": f"resp_{resp_id}",
            "object": "response",
            "created_at": ts,
            "status": "completed",
            "completed_at": ts,
            "error": None,
            "incomplete_details": None,
            "model": model,
            "output": output_items,
            "usage": usage,
        },
    })

    return events


def build_sse_event(name: str, data: dict) -> bytes:
    """Format a single SSE event with proper blank-line separator."""
    return f"event: {name}\ndata: {json.dumps(data)}\n\n".encode()


async def handle(request: web.Request) -> web.Response:
    """Handle incoming Requests API request, translate to Chat Completions."""
    raw = await request.read()
    try:
        body = json.loads(raw)
    except json.JSONDecodeError:
        return web.Response(status=400, text="Invalid JSON")

    chat_body = responses_to_chat(body)

    try:
        async with ClientSession(timeout=TIMEOUT) as session:
            async with session.post(
                f"{VLLM_URL}/v1/chat/completions", json=chat_body
            ) as resp:
                result = json.loads(await resp.read())
                msg_count = len(chat_body["messages"])
                choice_count = len(result.get("choices", []))
                print(
                    f"[PROXY] {msg_count} msgs -> {resp.status} ({choice_count} choices)",
                    file=sys.stderr,
                )

                if resp.status != 200:
                    return web.Response(status=resp.status, text=json.dumps(result))

                # Build SSE events from vLLM response (handles both text and tool calls)
                events = chat_to_response_events(result, body["model"])

                # Log summary
                completed = events[-1]["response"]  # response.completed
                output_items = completed.get("output", [])
                log_parts = [f"{len(output_items)} item(s)"]
                for item in output_items:
                    if item.get("type") == "message":
                        text = item["content"][0].get("text", "") if item.get("content") else ""
                        log_parts.append(f"text({len(text)} chars)")
                    elif item.get("type") == "function_call":
                        log_parts.append(f"tool_call({item.get('name')})")
                print(f"[PROXY] Done ({', '.join(log_parts)})", file=sys.stderr)

                # Send as streaming SSE (Codex expects streaming)
                resp_obj = web.StreamResponse(
                    status=200,
                    headers={
                        "Content-Type": "text/event-stream; charset=utf-8",
                        "Cache-Control": "no-cache",
                    },
                )
                await resp_obj.prepare(request)

                for event in events:
                    # Derive event name from the event type
                    event_name = event["type"]
                    await resp_obj.write(build_sse_event(event_name, event))

                # Keep connection alive briefly so Codex can drain the stream
                await asyncio.sleep(1)
                return resp_obj

    except asyncio.TimeoutError:
        print("[PROXY] Upstream timeout", file=sys.stderr)
        return web.Response(status=504, text="Upstream timeout")
    except Exception as e:
        print(f"[PROXY] ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return web.Response(status=500, text=str(e))


app = web.Application()
app.router.add_route("*", "/{path:.*}", handle)

if __name__ == "__main__":
    print(f"Proxy: http://0.0.0.0:{BIND_PORT} -> {VLLM_URL}", file=sys.stderr)
    web.run_app(app, host="0.0.0.0", port=BIND_PORT)
