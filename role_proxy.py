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
    for item in body.get("input", []):
        if isinstance(item, str):
            messages.append({"role": "user", "content": item})
        elif isinstance(item, dict):
            role = item.get("role", "user")
            if role == "developer":
                # Skip - instructions field already carries system prompt
                continue
            content = item.get("content", "")
            # Flatten structured content [{"type":"input_text","text":"..."}] to string
            if isinstance(content, list):
                content = "\n".join(
                    c.get("text", "")
                    for c in content
                    if isinstance(c, dict) and c.get("type") == "input_text"
                )
            messages.append({"role": role, "content": content})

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

                # Extract text from Chat Completions response
                full_text = ""
                for choice in result.get("choices", []):
                    msg = choice.get("message", {})
                    full_text += msg.get("content") or ""

                # Build Responses API response
                resp_id = uuid.uuid4().hex[:24]
                ts = int(time.time())
                usage = make_usage(result.get("usage"))

                resp_data = {
                    "id": f"resp_{resp_id}",
                    "object": "response",
                    "created_at": ts,
                    "status": "completed",
                    "completed_at": ts,
                    "error": None,
                    "incomplete_details": None,
                    "instructions": body.get("instructions"),
                    "model": body["model"],
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_0",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": full_text,
                                    "annotations": [],
                                }
                            ],
                            "end_turn": True,
                        }
                    ],
                    "parallel_tool_calls": True,
                    "previous_response_id": None,
                    "reasoning": {"effort": None, "summary": None},
                    "store": False,
                    "temperature": None,
                    "text": {"format": {"type": "text"}},
                    "tool_choice": "auto",
                    "tools": [],
                    "top_p": None,
                    "truncation": "disabled",
                    "usage": usage,
                    "user": None,
                    "metadata": {},
                }

                # Send as streaming SSE (Codex expects streaming)
                resp_obj = web.StreamResponse(
                    status=200,
                    headers={
                        "Content-Type": "text/event-stream; charset=utf-8",
                        "Cache-Control": "no-cache",
                    },
                )
                await resp_obj.prepare(request)

                for name, data in [
                    (
                        "response.created",
                        {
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
                        },
                    ),
                    (
                        "response.output_item.added",
                        {
                            "type": "response.output_item.added",
                            "index": 0,
                            "item": {
                                "type": "message",
                                "id": "msg_0",
                                "status": "in_progress",
                                "role": "assistant",
                                "content": [],
                            },
                        },
                    ),
                    (
                        "response.output_text.delta",
                        {
                            "type": "response.output_text.delta",
                            "item_id": "msg_0",
                            "output_index": 0,
                            "content_index": 0,
                            "delta": full_text,
                        },
                    ),
                    (
                        "response.output_item.done",
                        {
                            "type": "response.output_item.done",
                            "index": 0,
                            "item": {
                                "type": "message",
                                "id": "msg_0",
                                "status": "completed",
                                "role": "assistant",
                                "content": [
                                    {
                                        "type": "output_text",
                                        "text": full_text,
                                        "annotations": [],
                                    }
                                ],
                                "end_turn": True,
                            },
                        },
                    ),
                    (
                        "response.completed",
                        {"type": "response.completed", "response": resp_data},
                    ),
                ]:
                    await resp_obj.write(build_sse_event(name, data))

                print(f"[PROXY] Done ({len(full_text)} chars)", file=sys.stderr)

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
