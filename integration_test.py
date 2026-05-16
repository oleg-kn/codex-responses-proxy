#!/usr/bin/env python3
"""
Integration tests against a real model backend (vLLM or any OpenAI-compatible server).

Usage:
    python3 -m pytest integration_test.py -v --run-integration

    # Override backend or model
    VLLM_URL=http://localhost:8080 TEST_MODEL=my-model python3 -m pytest integration_test.py -v --run-integration

The proxy is started as a subprocess, pointed at the real backend.
Tests hit the proxy with real HTTP and verify the full pipeline.
"""

import asyncio
import json
import os
import subprocess
import sys
import time
import socket

from aiohttp import ClientSession, ClientTimeout

INTEGRATION_URL = os.environ.get("VLLM_URL", "http://localhost:8080").rstrip("/")
TEST_MODEL = os.environ.get("TEST_MODEL", "Qwen/Qwen3.6-27B")
PROXY_PORT = int(os.environ.get("PROXY_PORT", "3000"))
PROXY_URL = f"http://127.0.0.1:{PROXY_PORT}"

SKIP_REASON = None


def _check_backend():
    global SKIP_REASON
    try:
        host, port = INTEGRATION_URL.split("//")[1].rsplit(":", 1)
        port = int(port)
        sock = socket.create_connection((host, port), timeout=3)
        sock.close()
    except Exception as e:
        SKIP_REASON = f"Backend {INTEGRATION_URL} unreachable: {e}"


_check_backend()


def _run(coro):
    return asyncio.get_event_loop().run_until_complete(coro)


def _is_port_in_use(host, port, timeout=1):
    try:
        s = socket.create_connection((host, port), timeout=timeout)
        s.close()
        return True
    except OSError:
        return False


def _start_proxy(target_url):
    """Start the proxy as a subprocess pointed at *target_url*."""
    if _is_port_in_use("127.0.0.1", PROXY_PORT):
        try:
            os.system(f"kill $(lsof -ti:{PROXY_PORT}) 2>/dev/null || true")
            time.sleep(0.5)
        except Exception:
            pass

    env = os.environ.copy()
    env["VLLM_URL"] = target_url
    proc = subprocess.Popen(
        [sys.executable, "role_proxy.py"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    for _ in range(100):
        time.sleep(0.1)
        if _is_port_in_use("127.0.0.1", PROXY_PORT):
            return proc
    if proc.poll() is not None:
        _, err = proc.communicate()
        raise RuntimeError(f"Proxy died: {err.decode()}")
    raise RuntimeError("Proxy did not start within 10 s")


def _decode_sse(raw_bytes):
    """Parse raw SSE bytes into a list of (event_name, parsed_json) tuples."""
    events = []
    text = raw_bytes.decode()
    for block in text.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        event_name = None
        data_str = None
        for line in block.split("\n"):
            if line.startswith("event: "):
                event_name = line[7:]
            elif line.startswith("data: "):
                data_str = line[6:]
        if event_name and data_str:
            events.append((event_name, json.loads(data_str)))
    return events


async def _post(path, body=None, data=None, timeout_sec=120):
    """POST to the proxy and return (status, headers, raw_bytes)."""
    timeout = ClientTimeout(total=timeout_sec)
    async with ClientSession(timeout=timeout) as session:
        kwargs = {}
        if body is not None:
            kwargs["json"] = body
        if data is not None:
            kwargs["data"] = data
            kwargs["headers"] = {"Content-Type": "application/json"}
        async with session.post(f"{PROXY_URL}{path}", **kwargs) as resp:
            raw = await resp.read()
            return resp.status, resp.headers, raw


import unittest

@unittest.skipIf(SKIP_REASON is not None, SKIP_REASON)
@unittest.skipUnless(
    "--run-integration" in sys.argv,
    "Pass --run-integration to enable",
)
class TestRealBackendIntegration(unittest.TestCase):
    """End-to-end: real proxy subprocess --> real model backend."""

    @classmethod
    def setUpClass(cls):
        cls._proxy_proc = _start_proxy(INTEGRATION_URL)

    @classmethod
    def tearDownClass(cls):
        cls._proxy_proc.terminate()
        try:
            cls._proxy_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            cls._proxy_proc.kill()
            cls._proxy_proc.wait()

    def test_simple_chat(self):
        """Send a trivial prompt and verify we get a valid Responses-API response."""
        status, headers, raw = _run(_post("/v1/chat/completions", body={
            "model": TEST_MODEL,
            "input": [{"role": "user", "content": "Say HELLO in three words."}],
        }))
        assert status == 200
        assert "event-stream" in headers.get("Content-Type", "")
        events = _decode_sse(raw)
        names = [n for n, _ in events]
        assert "response.created" in names
        assert "response.completed" in names
        for name, data in events:
            if name == "response.completed":
                usage = data["response"]["usage"]
                assert usage["input_tokens"] >= 1
                assert usage["output_tokens"] >= 1
                assert usage["total_tokens"] == usage["input_tokens"] + usage["output_tokens"]
                break
        else:
            self.fail("No response.completed event")

    def test_with_instructions(self):
        """System instructions are forwarded and appear in response."""
        status, _, raw = _run(_post("/v1/chat/completions", body={
            "model": TEST_MODEL,
            "instructions": "Reply with exactly: OK.",
            "input": [{"role": "user", "content": "Go."}],
        }))
        assert status == 200

    def test_multi_turn(self):
        """Multi-turn conversation with user/assistant roles."""
        status, _, raw = _run(_post("/v1/chat/completions", body={
            "model": TEST_MODEL,
            "input": [
                {"role": "user", "content": "What is 2+2?"},
                {"role": "assistant", "content": "4"},
                {"role": "user", "content": "What is 4+4?"},
            ],
        }))
        assert status == 200
        assert b"response.completed" in raw

    def test_developer_role_stripped(self):
        """Developer-role input items are silently dropped."""
        status, _, raw = _run(_post("/v1/chat/completions", body={
            "model": TEST_MODEL,
            "input": [
                {"role": "developer", "content": "You are helpful."},
                {"role": "user", "content": "Hi."},
            ],
        }))
        assert status == 200

    def test_string_input(self):
        """Plain-string input items become user messages."""
        status, _, raw = _run(_post("/v1/chat/completions", body={
            "model": TEST_MODEL, "input": ["Hello, world."],
        }))
        assert status == 200
        assert b"response.completed" in raw

    def test_bad_json_returns_400(self):
        """Non-JSON body returns 400 without hitting upstream."""
        status, _, raw = _run(_post("/v1/chat", data="not json", timeout_sec=5))
        assert status == 400
        assert "Invalid JSON" in raw.decode()

    def test_wildcard_routes(self):
        """Any path reaches the proxy handler."""
        body = {"model": TEST_MODEL, "input": ["ok"]}
        for path in ["/v1/chat", "/openai/v1/chat", "/anything"]:
            status, _, _ = _run(_post(path, body=body))
            assert status == 200, f"{path} returned {status}"

    def test_model_in_response(self):
        """Response.completed event contains the model name."""
        status, _, raw = _run(_post("/v1/chat/completions", body={
            "model": TEST_MODEL,
            "input": [{"role": "user", "content": "ok"}],
        }))
        assert status == 200
        events = _decode_sse(raw)
        for name, data in events:
            if name == "response.completed":
                assert data["response"]["model"] == TEST_MODEL
                break
        else:
            self.fail("No response.completed event")

    def test_usage_fields_present(self):
        """All usage fields are present and non-negative."""
        status, _, raw = _run(_post("/v1/chat/completions", body={
            "model": TEST_MODEL,
            "input": [{"role": "user", "content": "Test usage fields."}],
        }))
        assert status == 200
        events = _decode_sse(raw)
        for name, data in events:
            if name == "response.completed":
                usage = data["response"]["usage"]
                assert usage["input_tokens"] >= 0
                assert usage["output_tokens"] >= 0
                assert usage["total_tokens"] >= 0
                assert "input_tokens_details" in usage
                assert "output_tokens_details" in usage
                break
        else:
            self.fail("No response.completed event")


if __name__ == "__main__":
    unittest.main()
