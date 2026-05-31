# Codex Responses Proxy

Bridge proxy that translates OpenAI Responses API to Chat Completions API, allowing Codex CLI to work with local vLLM servers.

```
Codex CLI (Responses API) --> Proxy (port 3000) --> vLLM (Chat Completions)
```

## Usage

```bash
# Install dependencies
pip3 install -r requirements.txt

# Start the proxy
VLLM_URL=http://your-server:8080 python3 role_proxy.py

# Or use the start script
./start.sh
```

Configure Codex to use `http://127.0.0.1:3000/v1` as its base URL.

## Environment

| Variable    | Default                   | Description           |
|-------------|---------------------------|-----------------------|
| `VLLM_URL`  | `http://localhost:8080`   | Upstream vLLM server  |
| `PROXY_PORT`| `3000`                    | Proxy listen port     |

## Testing

```bash
# Unit tests (mocked)
python3 -m pytest test_proxy.py -v

# Integration tests (real backend)
python3 -m pytest integration_test.py -v --run-integration
```
