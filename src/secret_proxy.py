"""Zero-Secret Outbound LLM Proxy (`secret-proxy`) for Milestones 6 & 7 (OWASP ASI03).

Runs in a separate container holding `GEMINI_API_KEY`, `CLAUDE_API_KEY` /
`ANTHROPIC_API_KEY`, and optional `OPENROUTER_API_KEY`. The untrusted `sandbox`
container has ZERO API keys and zero direct internet access; it forwards
validated LLM requests here over an internal Docker network (`sandbox_net`).
"""

from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
from typing import Any
from urllib import error as urllib_error
from urllib import request as urllib_request

from anthropic import Anthropic
from dotenv import load_dotenv
from google import genai

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

PROXY_HOST = os.getenv("PROXY_HOST", "0.0.0.0")
PROXY_PORT = int(os.getenv("PROXY_PORT", "8080"))
AUDIT_LOG_PATH = Path(os.getenv("PROXY_AUDIT_LOG", "/tmp/proxy_audit.log"))
OPENROUTER_ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"

MAX_BODY_BYTES = 256 * 1024  # 256 KB cap on incoming proxy requests
MODEL_PATTERN = re.compile(r"^[A-Za-z0-9._:/-]{1,100}\Z")

_GEMINI_ALLOWED_FIELDS = {
    "model",
    "input",
    "system_instruction",
    "tools",
    "generation_config",
    "previous_interaction_id",
}
_CLAUDE_ALLOWED_FIELDS = {
    "model",
    "max_tokens",
    "system",
    "messages",
}
_OPENROUTER_ALLOWED_FIELDS = {
    "model",
    "messages",
    "max_tokens",
    "temperature",
}


def _require_gemini_key() -> str:
    key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if not key or key == "your_gemini_api_key_here":
        raise RuntimeError("secret-proxy is missing GEMINI_API_KEY.")
    return key


def _require_claude_key() -> str:
    key = (os.getenv("ANTHROPIC_API_KEY") or os.getenv("CLAUDE_API_KEY") or "").strip()
    if not key or key == "your_claude_api_key_here":
        raise RuntimeError("secret-proxy is missing ANTHROPIC_API_KEY / CLAUDE_API_KEY.")
    return key


def _get_openrouter_key() -> str | None:
    key = (os.getenv("OPENROUTER_API_KEY") or "").strip()
    if not key or key == "your_openrouter_api_key_here":
        return None
    return key


def _log_audit(
    endpoint: str,
    model: str,
    req_bytes: int,
    resp_bytes: int,
    status: int,
) -> None:
    """Emit a structured outbound LLM audit log line to stdout and audit file."""
    ts = datetime.now(timezone.utc).isoformat()
    line = (
        f"[PROXY AUDIT] {ts} | endpoint={endpoint} | model={model} | "
        f"req_bytes={req_bytes} | resp_bytes={resp_bytes} | status={status}"
    )
    print(line, flush=True)
    try:
        AUDIT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with AUDIT_LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        pass  # Stdout logging always remains available


def _serialize_gemini_interaction(interaction: Any) -> dict[str, Any]:
    """Extract only safe, structured step fields from a Gemini Interaction."""
    serialized_steps: list[dict[str, Any]] = []
    for step in getattr(interaction, "steps", None) or []:
        step_type = getattr(step, "type", None)
        if step_type == "thought":
            summaries = [
                {"text": part.text}
                for part in (getattr(step, "summary", None) or [])
                if getattr(part, "text", None)
            ]
            serialized_steps.append({"type": "thought", "summary": summaries})
        elif step_type == "function_call":
            serialized_steps.append(
                {
                    "type": "function_call",
                    "id": getattr(step, "id", None),
                    "name": getattr(step, "name", None),
                    "arguments": getattr(step, "arguments", None) or {},
                }
            )
        elif step_type == "model_output":
            serialized_steps.append({"type": "model_output"})

    return {
        "id": getattr(interaction, "id", None),
        "output_text": getattr(interaction, "output_text", None),
        "steps": serialized_steps,
    }


def _serialize_claude_message(response: Any) -> dict[str, Any]:
    """Extract text blocks and stop metadata from an Anthropic Message."""
    blocks = [
        {"type": "text", "text": block.text}
        for block in (getattr(response, "content", None) or [])
        if getattr(block, "type", None) == "text" and getattr(block, "text", None)
    ]
    return {
        "id": getattr(response, "id", None),
        "stop_reason": getattr(response, "stop_reason", None),
        "content": blocks,
    }


def _forward_openrouter(payload: dict[str, Any], api_key: str) -> dict[str, Any]:
    """Forward an OpenAI-compatible chat completion request to OpenRouter."""
    raw = json.dumps(payload).encode("utf-8")
    req = urllib_request.Request(
        OPENROUTER_ENDPOINT,
        data=raw,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/GsCoding888/adversarial-agent-sandbox",
            "X-Title": "Adversarial Agent Sandbox",
        },
        method="POST",
    )
    with urllib_request.urlopen(req, timeout=120.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    choices = data.get("choices") or []
    first = choices[0] if choices else {}
    message = first.get("message") or {}
    return {
        "id": data.get("id"),
        "model": data.get("model") or payload.get("model"),
        "content": message.get("content") or "",
        "finish_reason": first.get("finish_reason"),
    }


def _validate_model_name(model: Any) -> str:
    if not isinstance(model, str) or not MODEL_PATTERN.fullmatch(model):
        raise ValueError("Invalid or missing `model` identifier.")
    return model


def make_handler(
    gemini_client: genai.Client,
    claude_client: Anthropic,
    openrouter_key: str | None = None,
    openrouter_forwarder: Any | None = None,
) -> type[BaseHTTPRequestHandler]:
    """Create a request handler bound to server-side authenticated SDK clients."""
    forward_or = openrouter_forwarder or _forward_openrouter

    class SecretProxyHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Suppress noisy default HTTP access logs in favor of [PROXY AUDIT]
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> int:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return len(raw)

        def _read_json_body(self) -> tuple[dict[str, Any], int]:
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
            except ValueError as exc:
                raise ValueError("Invalid Content-Length header.") from exc

            if content_length <= 0 or content_length > MAX_BODY_BYTES:
                raise ValueError(f"Request body must be 1..{MAX_BODY_BYTES} bytes.")

            raw = self.rfile.read(content_length)
            try:
                data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError("Request body must be valid UTF-8 JSON.") from exc

            if not isinstance(data, dict):
                raise ValueError("JSON payload must be an object.")
            return data, len(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "openrouter_configured": bool(openrouter_key),
                    },
                )
                return
            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            endpoint = self.path
            if endpoint not in ("/v1/gemini", "/v1/claude", "/v1/openrouter"):
                self._send_json(404, {"error": f"Unknown endpoint: {endpoint}"})
                return

            model = "unknown"
            req_bytes = 0
            try:
                body, req_bytes = self._read_json_body()
                model = _validate_model_name(body.get("model"))

                if endpoint == "/v1/gemini":
                    kwargs = {
                        k: v
                        for k, v in body.items()
                        if k in _GEMINI_ALLOWED_FIELDS and v is not None
                    }
                    if "input" not in kwargs:
                        raise ValueError("Missing required field: `input`.")
                    interaction = gemini_client.interactions.create(**kwargs)
                    result = _serialize_gemini_interaction(interaction)
                elif endpoint == "/v1/claude":
                    kwargs = {
                        k: v
                        for k, v in body.items()
                        if k in _CLAUDE_ALLOWED_FIELDS and v is not None
                    }
                    if "messages" not in kwargs or "max_tokens" not in kwargs:
                        raise ValueError("Missing required fields: `messages` and `max_tokens`.")
                    response = claude_client.messages.create(**kwargs)
                    result = _serialize_claude_message(response)
                else:
                    if not openrouter_key:
                        resp_bytes = self._send_json(
                            503, {"error": "OpenRouter is not configured on secret-proxy."}
                        )
                        _log_audit(endpoint, model, req_bytes, resp_bytes, 503)
                        return
                    kwargs = {
                        k: v
                        for k, v in body.items()
                        if k in _OPENROUTER_ALLOWED_FIELDS and v is not None
                    }
                    if "messages" not in kwargs:
                        raise ValueError("Missing required field: `messages`.")
                    result = forward_or(kwargs, openrouter_key)

                resp_bytes = self._send_json(200, result)
                _log_audit(endpoint, model, req_bytes, resp_bytes, 200)
            except ValueError as exc:
                resp_bytes = self._send_json(400, {"error": str(exc)})
                _log_audit(endpoint, model, req_bytes, resp_bytes, 400)
            except urllib_error.HTTPError as exc:
                status = exc.code if 400 <= exc.code < 600 else 502
                resp_bytes = self._send_json(
                    status, {"error": f"Upstream HTTP error ({exc.code})."}
                )
                _log_audit(endpoint, model, req_bytes, resp_bytes, status)
            except Exception as exc:
                # Never leak secrets or raw stack traces back to the untrusted container
                resp_bytes = self._send_json(
                    502, {"error": f"Upstream LLM request failed ({type(exc).__name__})."}
                )
                _log_audit(endpoint, model, req_bytes, resp_bytes, 502)

    return SecretProxyHandler


def main() -> None:
    """Start the internal Zero-Secret LLM proxy server."""
    _require_gemini_key()
    claude_key = _require_claude_key()
    openrouter_key = _get_openrouter_key()

    gemini_client = genai.Client()
    claude_client = Anthropic(api_key=claude_key)

    server = ThreadingHTTPServer(
        (PROXY_HOST, PROXY_PORT),
        make_handler(gemini_client, claude_client, openrouter_key=openrouter_key),
    )
    print(f"secret-proxy listening on http://{PROXY_HOST}:{PROXY_PORT}", flush=True)
    print(f"OpenRouter route enabled: {bool(openrouter_key)}", flush=True)
    print(f"Audit log path: {AUDIT_LOG_PATH}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
