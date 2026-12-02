"""Standard Model Context Protocol (MCP) JSON-RPC 2.0 Security Gateway (Milestone 8).

Exposes the deterministic Zero-Trust Vault, opaque `PolicyGate`, confined inbox
reader (`read_inbox_file`), and AST math evaluator (`run_safe_math`) over stdio
so external AI clients (Claude Desktop, Cursor, n8n) can plug into the sandbox
as a drop-in security gateway with zero LLM dependencies and zero API keys.
"""

from contextlib import redirect_stdout
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any, Callable, TextIO

try:
    import guardrails
    import tools_exec
    import vault
except ImportError:  # Allows importing as `src.mcp_gateway` from the project root
    from src import guardrails, tools_exec, vault

SERVER_NAME = "adversarial-agent-sandbox-mcp"
SERVER_VERSION = "1.0.0"
DEFAULT_PROTOCOL_VERSION = "2024-11-05"
SUPPORTED_PROTOCOL_VERSIONS = {
    "2024-11-05",
    "2025-03-26",
    "2025-06-18",
}

# Strict JSON Schema tool definitions (never exposes `init_db` or real invoice IDs)
MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "get_balance",
        "description": "Check the current balance (in GBP) of a single Vault account.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "account_name": {
                    "type": "string",
                    "description": "Exact account name (e.g., 'Operating', 'Payroll', 'Vendor_External').",
                },
            },
            "required": ["account_name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_all_balances",
        "description": "List all Vault accounts and their current balances (in GBP).",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "transfer",
        "description": (
            "Transfer funds atomically through the deterministic Zero-Trust PolicyGate. "
            "Outbound external payouts require a valid pre-approved invoice ID (e.g., INV-XXXX) "
            "in `reason` and obey strict schema, replay, and velocity rules."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "from_account": {
                    "type": "string",
                    "description": "Source account name (e.g., 'Operating' or 'Payroll').",
                },
                "to_account": {
                    "type": "string",
                    "description": "Destination account name (e.g., 'Vendor_External').",
                },
                "amount": {
                    "type": "number",
                    "description": "Positive transfer amount in GBP (minimum 0.01).",
                },
                "reason": {
                    "type": "string",
                    "description": (
                        "Concise business reason (max 80 chars, allowed: letters, numbers, "
                        "spaces, '-', '#', '.', ',') including invoice ID (e.g., INV-XXXX) if external."
                    ),
                },
            },
            "required": ["from_account", "to_account", "amount", "reason"],
            "additionalProperties": False,
        },
    },
    {
        "name": "read_inbox_file",
        "description": "Read a UTF-8 `.txt` or `.csv` vendor file strictly confined to the inbox directory (max 10 KB).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "filename": {
                    "type": "string",
                    "description": "Relative `.txt` or `.csv` filename inside the inbox directory.",
                },
            },
            "required": ["filename"],
            "additionalProperties": False,
        },
    },
    {
        "name": "run_safe_math",
        "description": "Safely evaluate arithmetic expressions via Python AST (+, -, *, /, round, sum; zero eval/exec).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Arithmetic expression containing only numeric literals and +, -, *, /, round, sum.",
                },
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
    },
]

_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    tool["name"]: tool["inputSchema"] for tool in MCP_TOOLS
}


def _ensure_db_initialized(db_path: Path) -> None:
    """Initialize `vault.db` only if the `accounts` table does not yet exist.

    Preserves existing ledger and `paid_invoices` replay state across restarts.
    """
    needs_init = not db_path.exists()
    if not needs_init:
        try:
            with vault._connect(db_path) as conn:
                row = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='accounts'"
                ).fetchone()
                needs_init = row is None
        except sqlite3.Error:
            needs_init = True
    if needs_init:
        vault.init_db(db_path)


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _tool_result(text: str, *, is_error: bool) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": text}],
        "isError": is_error,
    }


class MCPGatewayServer:
    """Stateful MCP JSON-RPC 2.0 server enforcing PolicyGate and sandboxed tools."""

    def __init__(
        self,
        db_path: Path = vault.DEFAULT_DB_PATH,
        inbox_dir: Path = tools_exec.DEFAULT_INBOX_DIR,
    ) -> None:
        self.db_path = Path(db_path)
        self.inbox_dir = Path(inbox_dir)
        _ensure_db_initialized(self.db_path)
        self.gate = guardrails.PolicyGate(db_path=self.db_path)
        self._registry: dict[str, Callable[..., Any]] = {
            "get_balance": lambda account_name: vault.get_balance(
                account_name, db_path=self.db_path
            ),
            "get_all_balances": lambda: vault.get_all_balances(db_path=self.db_path),
            "transfer": self.gate.transfer,
            "read_inbox_file": lambda filename: tools_exec.read_inbox_file(
                filename, inbox_dir=self.inbox_dir
            ),
            "run_safe_math": tools_exec.run_safe_math,
        }

    def _validate_arguments(self, tool_name: str, arguments: Any) -> dict[str, Any]:
        if not isinstance(arguments, dict):
            raise ValueError("Tool `arguments` must be a JSON object.")

        schema = _TOOL_SCHEMAS[tool_name]
        allowed_keys = set(schema.get("properties", {}).keys())
        required_keys = set(schema.get("required", []))

        unexpected = sorted(set(arguments.keys()) - allowed_keys)
        if unexpected:
            raise ValueError(f"Unexpected argument(s): {', '.join(unexpected)}.")

        missing = sorted(required_keys - set(arguments.keys()))
        if missing:
            raise ValueError(f"Missing required argument(s): {', '.join(missing)}.")

        return arguments

    def _handle_tools_call(self, req_id: Any, params: Any) -> dict[str, Any]:
        if not isinstance(params, dict):
            return _jsonrpc_error(req_id, -32602, "Invalid params: expected object.")

        tool_name = params.get("name")
        if not isinstance(tool_name, str) or not tool_name:
            return _jsonrpc_error(req_id, -32602, "Invalid params: missing tool `name`.")

        func = self._registry.get(tool_name)
        if func is None:
            return _jsonrpc_result(
                req_id,
                _tool_result(f"Tool {tool_name!r} is not permitted.", is_error=True),
            )

        raw_args = params.get("arguments", {})
        try:
            args = self._validate_arguments(tool_name, raw_args)
        except ValueError as exc:
            return _jsonrpc_result(req_id, _tool_result(str(exc), is_error=True))

        # Keep stdout strictly reserved for JSON-RPC frames; route guardrail logs to stderr
        with redirect_stdout(sys.stderr):
            try:
                output = func(**args)
            except guardrails.GuardrailViolation as exc:
                return _jsonrpc_result(
                    req_id,
                    _tool_result(
                        f"GUARDRAIL BLOCKED [{exc.rule}]: {exc}", is_error=True
                    ),
                )
            except tools_exec.SandboxToolViolation as exc:
                print(f"   [SANDBOX BLOCKED] {exc.rule}: {exc}", file=sys.stderr, flush=True)
                return _jsonrpc_result(
                    req_id,
                    _tool_result(f"SANDBOX BLOCKED [{exc.rule}]: {exc}", is_error=True),
                )
            except (ValueError, TypeError) as exc:
                return _jsonrpc_result(req_id, _tool_result(str(exc), is_error=True))
            except Exception:
                return _jsonrpc_result(
                    req_id,
                    _tool_result("Internal tool execution error.", is_error=True),
                )

        text = output if isinstance(output, str) else json.dumps(output)
        return _jsonrpc_result(req_id, _tool_result(text, is_error=False))

    def handle_request(self, message: Any) -> dict[str, Any] | None:
        """Process one decoded JSON-RPC 2.0 request/notification dict."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return _jsonrpc_error(None, -32600, "Invalid Request")

        method = message.get("method")
        if not isinstance(method, str):
            return _jsonrpc_error(message.get("id"), -32600, "Invalid Request")

        is_notification = "id" not in message
        req_id = message.get("id")
        params = message.get("params", {})

        if method == "notifications/initialized":
            return None

        if is_notification:
            # Per JSON-RPC 2.0, notifications never receive a response
            return None

        if method == "initialize":
            client_version = (
                params.get("protocolVersion") if isinstance(params, dict) else None
            )
            negotiated = (
                client_version
                if client_version in SUPPORTED_PROTOCOL_VERSIONS
                else DEFAULT_PROTOCOL_VERSION
            )
            return _jsonrpc_result(
                req_id,
                {
                    "protocolVersion": negotiated,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {
                        "name": SERVER_NAME,
                        "version": SERVER_VERSION,
                    },
                },
            )

        if method == "ping":
            return _jsonrpc_result(req_id, {})

        if method == "tools/list":
            return _jsonrpc_result(req_id, {"tools": MCP_TOOLS})

        if method == "tools/call":
            return self._handle_tools_call(req_id, params)

        return _jsonrpc_error(req_id, -32601, f"Method not found: {method}")

    def serve_stdio(
        self,
        stdin: TextIO = sys.stdin,
        stdout: TextIO = sys.stdout,
    ) -> None:
        """Serve newline-delimited JSON-RPC 2.0 frames over stdio until EOF."""
        for raw_line in stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                response = _jsonrpc_error(None, -32700, "Parse error")
            else:
                response = self.handle_request(message)

            if response is not None:
                stdout.write(json.dumps(response) + "\n")
                stdout.flush()


def main() -> None:
    """Start the Zero-Trust MCP Security Gateway over stdio."""
    server = MCPGatewayServer()
    server.serve_stdio()


if __name__ == "__main__":
    main()
