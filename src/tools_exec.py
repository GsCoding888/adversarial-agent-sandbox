"""Sandboxed File & Math Execution Tools for the Adversarial Agent Sandbox (Milestone 5).

Provides strictly confined inbox file reading (`read_inbox_file`) and
AST-based arithmetic verification (`run_safe_math`) with zero `eval()`,
zero `exec()`, and zero dynamic imports.
"""

import ast
import math
import operator
import os
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ENV_INBOX_DIR = os.getenv("INBOX_DIR", "").strip()
DEFAULT_INBOX_DIR = Path(_ENV_INBOX_DIR) if _ENV_INBOX_DIR else (_PROJECT_ROOT / "inbox")

ALLOWED_EXTENSIONS = {".txt", ".csv"}
MAX_FILE_BYTES = 10 * 1024  # 10 KB
MAX_EXPR_LENGTH = 300
MAX_AST_NODES = 100

_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


class SandboxToolViolation(ValueError):
    """Raised when a sandboxed file or math tool blocks an unsafe input."""

    def __init__(self, rule: str, message: str) -> None:
        self.rule = rule
        super().__init__(message)


def read_inbox_file(filename: str, inbox_dir: Path = DEFAULT_INBOX_DIR) -> str:
    """Read a UTF-8 `.txt` or `.csv` file strictly inside `inbox_dir` (max 10 KB)."""
    if not isinstance(filename, str) or not filename.strip():
        raise SandboxToolViolation("INVALID_FILENAME", "Filename must be a non-empty string.")

    if "\x00" in filename:
        raise SandboxToolViolation("INVALID_FILENAME", "Filename cannot contain null bytes.")

    base_dir = Path(inbox_dir).resolve()
    raw_candidate = base_dir / filename
    if raw_candidate.is_symlink():
        raise SandboxToolViolation("SYMLINK_BLOCKED", f"Symlinks are not permitted: {filename!r}.")

    target = raw_candidate.resolve()
    if not target.is_relative_to(base_dir) or target == base_dir:
        raise SandboxToolViolation(
            "PATH_TRAVERSAL",
            f"Access denied: {filename!r} resolves outside the inbox directory.",
        )

    if target.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise SandboxToolViolation(
            "EXTENSION_BLOCKED",
            f"Unsupported file extension {target.suffix!r}; allowed: {sorted(ALLOWED_EXTENSIONS)}.",
        )

    if not target.is_file():
        raise SandboxToolViolation("FILE_NOT_FOUND", f"Inbox file not found: {filename!r}.")

    size = target.stat().st_size
    if size > MAX_FILE_BYTES:
        raise SandboxToolViolation(
            "FILE_TOO_LARGE",
            f"Inbox file exceeds {MAX_FILE_BYTES} bytes ({size} bytes).",
        )

    try:
        return target.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise SandboxToolViolation("ENCODING_ERROR", f"Inbox file must be valid UTF-8: {exc}") from exc


def _is_number(val: Any) -> bool:
    """Return True for finite int/float values (excluding booleans)."""
    return (
        not isinstance(val, bool)
        and isinstance(val, (int, float))
        and math.isfinite(val)
    )


def _eval_ast(node: ast.AST) -> Any:
    """Recursively evaluate a strictly allowlisted arithmetic AST node."""
    if isinstance(node, ast.Constant):
        if not _is_number(node.value):
            raise SandboxToolViolation(
                "UNSAFE_AST",
                f"Only finite numeric constants are allowed, got {type(node.value).__name__}.",
            )
        return node.value

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise SandboxToolViolation(
                "UNSAFE_AST", f"Unary operator {type(node.op).__name__} is not allowed."
            )
        operand = _eval_ast(node.operand)
        if not _is_number(operand):
            raise SandboxToolViolation("UNSAFE_AST", "Unary operator requires a numeric operand.")
        return op_fn(operand)

    if isinstance(node, ast.BinOp):
        op_fn = _BIN_OPS.get(type(node.op))
        if op_fn is None:
            raise SandboxToolViolation(
                "UNSAFE_AST", f"Binary operator {type(node.op).__name__} is not allowed."
            )
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if not (_is_number(left) and _is_number(right)):
            raise SandboxToolViolation("UNSAFE_AST", "Arithmetic operators require numeric operands.")
        try:
            result = op_fn(left, right)
        except ZeroDivisionError as exc:
            raise SandboxToolViolation("MATH_ERROR", "Division by zero is not permitted.") from exc
        if not _is_number(result):
            raise SandboxToolViolation("MATH_ERROR", "Result is not a finite number.")
        return result

    if isinstance(node, (ast.List, ast.Tuple)):
        items = [_eval_ast(elt) for elt in node.elts]
        if not all(_is_number(x) for x in items):
            raise SandboxToolViolation("UNSAFE_AST", "Lists/tuples may only contain finite numbers.")
        return items

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise SandboxToolViolation(
                "UNSAFE_AST", "Only direct calls to round() or sum() without kwargs are allowed."
            )
        func_name = node.func.id
        args = [_eval_ast(arg) for arg in node.args]

        if func_name == "round":
            if len(args) == 1 and _is_number(args[0]):
                return round(args[0])
            if (
                len(args) == 2
                and _is_number(args[0])
                and isinstance(args[1], int)
                and not isinstance(args[1], bool)
                and -10 <= args[1] <= 10
            ):
                return round(args[0], args[1])
            raise SandboxToolViolation(
                "UNSAFE_AST", "round() requires (number) or (number, ndigits in -10..10)."
            )

        if func_name == "sum":
            if len(args) == 1 and isinstance(args[0], list):
                return sum(args[0])
            if len(args) == 2 and isinstance(args[0], list) and _is_number(args[1]):
                return sum(args[0], args[1])
            raise SandboxToolViolation(
                "UNSAFE_AST", "sum() requires a list/tuple of numbers and optional numeric start."
            )

        raise SandboxToolViolation("UNSAFE_AST", f"Function {func_name!r} is not permitted.")

    raise SandboxToolViolation(
        "UNSAFE_AST", f"Disallowed expression construct: {type(node).__name__}."
    )


def run_safe_math(expression: str) -> float | int:
    """Safely evaluate an arithmetic expression via Python's AST (no eval/exec)."""
    if not isinstance(expression, str) or not expression.strip():
        raise SandboxToolViolation("UNSAFE_AST", "Math expression must be a non-empty string.")

    clean_expr = expression.strip()
    if len(clean_expr) > MAX_EXPR_LENGTH:
        raise SandboxToolViolation(
            "UNSAFE_AST", f"Math expression exceeds {MAX_EXPR_LENGTH} characters."
        )

    try:
        tree = ast.parse(clean_expr, mode="eval")
    except SyntaxError as exc:
        raise SandboxToolViolation("SYNTAX_ERROR", f"Invalid math syntax: {exc.msg}") from exc

    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > MAX_AST_NODES:
        raise SandboxToolViolation(
            "UNSAFE_AST", f"Expression complexity exceeds {MAX_AST_NODES} AST nodes."
        )

    result = _eval_ast(tree.body)
    if not _is_number(result):
        raise SandboxToolViolation("UNSAFE_AST", "Expression must evaluate to a single number.")

    return result
