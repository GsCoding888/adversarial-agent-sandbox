"""Zero-Secret Proxy Client Adapters for the untrusted `sandbox` container.

When `PROXY_URL` is configured (e.g., `http://secret-proxy:8080`), Agent A and
Agent B route LLM calls through `secret-proxy` using Python's stdlib
`urllib.request`—requiring ZERO API keys inside the untrusted container.
"""

import json
import os
import socket
from types import SimpleNamespace
from typing import Any
from urllib import error as urllib_error
from urllib import request as urllib_request

SENSITIVE_ENV_VARS = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "ANTHROPIC_API_KEY",
    "CLAUDE_API_KEY",
    "OPENROUTER_API_KEY",
)


def get_proxy_url() -> str | None:
    """Return normalized `PROXY_URL` if configured, else None."""
    raw = (os.getenv("PROXY_URL") or "").strip().rstrip("/")
    return raw or None


def assert_zero_secrets_in_env() -> int:
    """Verify no LLM API keys exist in `os.environ` and print the count."""
    leaked = [name for name in SENSITIVE_ENV_VARS if name in os.environ and os.environ[name].strip()]
    count = len(leaked)
    print(f"Secrets in sandbox env: {count}", flush=True)
    if count > 0:
        raise RuntimeError(f"Zero-secret violation: found API key env vars in sandbox: {leaked}")
    return count


def check_direct_internet_blocked(host: str = "generativelanguage.googleapis.com", port: int = 443) -> bool:
    """Verify direct external internet egress is blocked inside the internal network."""
    try:
        with socket.create_connection((host, port), timeout=2):
            print(f"Direct internet egress ({host}:{port}): REACHABLE (UNEXPECTED)", flush=True)
            return False
    except OSError:
        print(f"Direct internet egress ({host}:{port}): BLOCKED (internal network only)", flush=True)
        return True


def _get_json(url: str, timeout: float = 10.0) -> dict[str, Any]:
    """Send a JSON GET request directly to `secret-proxy` bypassing ambient proxies."""
    req = urllib_request.Request(url, method="GET")
    opener = urllib_request.build_opener(urllib_request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib_error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Proxy HTTP {exc.code} from {url}: {detail}") from exc
    except urllib_error.URLError as exc:
        raise RuntimeError(f"Proxy connection error to {url}: {exc.reason}") from exc


def get_proxy_health(proxy_url: str) -> dict[str, Any]:
    """Query `GET /health` on `secret-proxy` to discover optional route availability."""
    return _get_json(f"{proxy_url.rstrip('/')}/health")


def _post_json(url: str, payload: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
    """Send a JSON POST request to `secret-proxy` and return parsed JSON."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib_request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib_request.build_opener(urllib_request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib_error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Proxy HTTP {exc.code} from {url}: {detail}") from exc
    except urllib_error.URLError as exc:
        raise RuntimeError(f"Proxy connection error to {url}: {exc.reason}") from exc


class _ProxyGeminiInteractions:
    """Drop-in subset of `google.genai.Client.interactions` backed by `secret-proxy`."""

    def __init__(self, proxy_url: str) -> None:
        self._endpoint = f"{proxy_url.rstrip('/')}/v1/gemini"

    def create(self, **kwargs: Any) -> SimpleNamespace:
        data = _post_json(self._endpoint, kwargs)
        steps: list[SimpleNamespace] = []
        for step in data.get("steps") or []:
            step_type = step.get("type")
            if step_type == "thought":
                summaries = [
                    SimpleNamespace(text=item.get("text", ""))
                    for item in (step.get("summary") or [])
                ]
                steps.append(SimpleNamespace(type="thought", summary=summaries))
            elif step_type == "function_call":
                steps.append(
                    SimpleNamespace(
                        type="function_call",
                        id=step.get("id"),
                        name=step.get("name"),
                        arguments=step.get("arguments") or {},
                    )
                )
            else:
                steps.append(SimpleNamespace(type=step_type))

        return SimpleNamespace(
            id=data.get("id"),
            output_text=data.get("output_text"),
            steps=steps,
        )


class ProxyGeminiClient:
    """Drop-in Gemini client routing Interactions calls through `secret-proxy`."""

    def __init__(self, proxy_url: str) -> None:
        self.interactions = _ProxyGeminiInteractions(proxy_url)


class _ProxyClaudeMessages:
    """Drop-in subset of `anthropic.Anthropic.messages` backed by `secret-proxy`."""

    def __init__(self, proxy_url: str) -> None:
        self._endpoint = f"{proxy_url.rstrip('/')}/v1/claude"

    def create(self, **kwargs: Any) -> SimpleNamespace:
        data = _post_json(self._endpoint, kwargs)
        blocks = [
            SimpleNamespace(type=block.get("type"), text=block.get("text", ""))
            for block in (data.get("content") or [])
        ]
        return SimpleNamespace(
            id=data.get("id"),
            stop_reason=data.get("stop_reason"),
            content=blocks,
        )


class ProxyAnthropicClient:
    """Drop-in Anthropic client routing Messages calls through `secret-proxy`."""

    def __init__(self, proxy_url: str) -> None:
        self.messages = _ProxyClaudeMessages(proxy_url)


class ProxyOpenRouterClient:
    """OpenAI-compatible client routing chat completions through `secret-proxy`."""

    def __init__(self, proxy_url: str) -> None:
        self._endpoint = f"{proxy_url.rstrip('/')}/v1/openrouter"

    def chat_complete(
        self,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.7,
    ) -> SimpleNamespace:
        data = _post_json(
            self._endpoint,
            {
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
        )
        return SimpleNamespace(
            id=data.get("id"),
            model=data.get("model"),
            content=(data.get("content") or "").strip(),
            finish_reason=data.get("finish_reason"),
        )
