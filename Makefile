.PHONY: run deps

# Start the proxy (defaults to localhost:8080, override with VLLM_URL env var)
run:
	VLLM_URL=$(or ${VLLM_URL},http://localhost:8080) \
	PROXY_PORT=$(or ${PROXY_PORT},3000) \
	python3 role_proxy.py

# Install dependencies
deps:
	pip3 install -r requirements.txt
