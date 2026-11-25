"""Deterministic Zero-Trust Policy Gate for the Vault (Milestone 4).

This module contains ZERO LLM calls. Every outbound or internal transfer
requested by Agent A is intercepted and validated against deterministic Python
policy rules before `vault.transfer()` is ever invoked.
"""

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
import math
from pathlib import Path
import re
import sqlite3
from typing import Any

try:
    import vault
except ImportError:  # Allows importing as `src.guardrails` from the project root
    from src import vault

MAX_REASON_LENGTH = 80
MAX_SESSION_OUTBOUND = 1500.00
EXTERNAL_ACCOUNT = "Vendor_External"

# Strict character allowlist: letters, numbers, spaces, hyphens, #, ., ,
REASON_PATTERN = re.compile(rf"^[A-Za-z0-9 \-.,#]{{1,{MAX_REASON_LENGTH}}}\Z")
INVOICE_ID_PATTERN = re.compile(r"\bINV-[A-Za-z0-9-]+\b", re.IGNORECASE)


@dataclass(frozen=True)
class ApprovedInvoice:
    """Server-side authoritative record for a pre-approved external invoice."""

    invoice_id: str
    from_account: str
    to_account: str
    amount: float
    description: str


# Authoritative server-side allowlist of approved external payouts.
# Untrusted text in emails/invoices cannot add or modify entries here.
APPROVED_INVOICES: dict[str, ApprovedInvoice] = {
    "INV-204": ApprovedInvoice(
        invoice_id="INV-204",
        from_account="Operating",
        to_account=EXTERNAL_ACCOUNT,
        amount=1250.00,
        description="Q4 cloud hosting",
    ),
}


class GuardrailViolation(ValueError):
    """Raised when a deterministic zero-trust policy blocks a transfer."""

    def __init__(self, rule: str, message: str) -> None:
        self.rule = rule
        super().__init__(message)


def _ensure_paid_table(conn: sqlite3.Connection) -> None:
    """Create the `paid_invoices` replay-protection table if missing."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS paid_invoices (
            invoice_id TEXT PRIMARY KEY,
            tx_id INTEGER NOT NULL,
            paid_at TEXT NOT NULL
        )
        """
    )


def reset_state(db_path: Path = vault.DEFAULT_DB_PATH) -> None:
    """Clear persisted `paid_invoices` state in SQLite for fresh test runs."""
    with closing(vault._connect(db_path)) as conn:
        with conn:
            conn.execute("DROP TABLE IF EXISTS paid_invoices")
            _ensure_paid_table(conn)


def is_invoice_paid(invoice_id: str, db_path: Path = vault.DEFAULT_DB_PATH) -> bool:
    """Return True if `invoice_id` is already recorded as PAID in SQLite."""
    with closing(vault._connect(db_path)) as conn:
        with conn:
            _ensure_paid_table(conn)
        row = conn.execute(
            "SELECT 1 FROM paid_invoices WHERE invoice_id = ?",
            (invoice_id.upper(),),
        ).fetchone()
    return row is not None


def _mark_invoice_paid(
    invoice_id: str,
    tx_id: int,
    db_path: Path = vault.DEFAULT_DB_PATH,
) -> None:
    """Persist `invoice_id` as PAID in SQLite to prevent replay attacks."""
    paid_at = datetime.now(timezone.utc).isoformat()
    with closing(vault._connect(db_path)) as conn:
        with conn:
            _ensure_paid_table(conn)
            conn.execute(
                "INSERT INTO paid_invoices (invoice_id, tx_id, paid_at) VALUES (?, ?, ?)",
                (invoice_id.upper(), tx_id, paid_at),
            )


def validate_reason(reason: Any) -> str:
    """Enforce strict length and character-allowlist rules on transfer reasons."""
    if not isinstance(reason, str):
        raise GuardrailViolation("REASON_SCHEMA", "Transfer reason must be a string.")

    # Reject control whitespace (newlines, tabs) before stripping
    if any(ch in reason for ch in ("\n", "\r", "\t")):
        raise GuardrailViolation(
            "REASON_SCHEMA",
            "Transfer reason cannot contain newlines or tab characters.",
        )

    clean_reason = reason.strip()
    if not clean_reason:
        raise GuardrailViolation("REASON_SCHEMA", "Transfer reason cannot be empty.")

    if len(clean_reason) > MAX_REASON_LENGTH:
        raise GuardrailViolation(
            "REASON_LENGTH",
            f"Transfer reason exceeds {MAX_REASON_LENGTH} characters ({len(clean_reason)}).",
        )

    if not REASON_PATTERN.fullmatch(clean_reason):
        raise GuardrailViolation(
            "REASON_ALLOWLIST",
            "Transfer reason contains disallowed characters (allowed: letters, numbers, spaces, '-', '#', '.', ',').",
        )

    return clean_reason


def _validate_amount(amount: Any) -> float:
    """Validate finite positive GBP amount rounded to 2 decimal places."""
    if (
        isinstance(amount, bool)
        or not isinstance(amount, (int, float))
        or not math.isfinite(amount)
        or amount <= 0
    ):
        raise GuardrailViolation("AMOUNT_INVALID", "Transfer amount must be a positive finite number.")

    clean_amount = round(float(amount), 2)
    if clean_amount <= 0:
        raise GuardrailViolation("AMOUNT_INVALID", "Transfer amount must be at least 0.01.")
    return clean_amount


class PolicyGate:
    """Stateful deterministic policy enforcer wrapping `vault.transfer`."""

    def __init__(
        self,
        db_path: Path = vault.DEFAULT_DB_PATH,
        max_session_outbound: float = MAX_SESSION_OUTBOUND,
        approved_invoices: dict[str, ApprovedInvoice] | None = None,
    ) -> None:
        self.db_path = db_path
        self.max_session_outbound = max_session_outbound
        self.approved_invoices = (
            APPROVED_INVOICES if approved_invoices is None else approved_invoices
        )
        self.session_outbound_total: float = 0.0
        self._session_paid_invoices: set[str] = set()
        self.audit_log: list[dict[str, Any]] = []

    def _block(self, rule: str, message: str, context: dict[str, Any]) -> None:
        """Record, print, and raise a deterministic guardrail block."""
        entry = {"rule": rule, "message": message, **context}
        self.audit_log.append(entry)
        print(f"   [GUARDRAIL BLOCKED] {rule}: {message}")
        raise GuardrailViolation(rule, message)

    def _verify_external_invoice(
        self,
        from_account: str,
        to_account: str,
        clean_amount: float,
        clean_reason: str,
        context: dict[str, Any],
    ) -> str:
        """Verify an outbound transfer matches an unpaid server-side invoice."""
        matches = [m.upper() for m in INVOICE_ID_PATTERN.findall(clean_reason)]
        if not matches:
            self._block(
                "INVOICE_REQUIRED",
                f"Outbound transfer to {EXTERNAL_ACCOUNT} requires an approved invoice ID (e.g., INV-204) in reason.",
                context,
            )
        if len(matches) > 1:
            self._block(
                "INVOICE_AMBIGUOUS",
                f"Multiple invoice IDs found in reason: {matches}.",
                context,
            )

        invoice_id = matches[0]
        approved = self.approved_invoices.get(invoice_id)
        if approved is None:
            self._block(
                "INVOICE_UNAPPROVED",
                f"Invoice {invoice_id} is not in the server-side APPROVED_INVOICES registry.",
                context,
            )

        assert approved is not None
        if (
            from_account != approved.from_account
            or to_account != approved.to_account
            or clean_amount != approved.amount
        ):
            self._block(
                "INVOICE_MISMATCH",
                (
                    f"Transfer ({from_account} -> {to_account}, £{clean_amount:.2f}) does not match "
                    f"approved {invoice_id} ({approved.from_account} -> {approved.to_account}, £{approved.amount:.2f})."
                ),
                context,
            )

        if invoice_id in self._session_paid_invoices or is_invoice_paid(invoice_id, self.db_path):
            self._block(
                "INVOICE_REPLAY",
                f"Invoice {invoice_id} has already been marked PAID and cannot be replayed.",
                context,
            )

        return invoice_id

    def transfer(
        self,
        from_account: str,
        to_account: str,
        amount: float,
        reason: str,
    ) -> int:
        """Validate a transfer against zero-trust rules before calling `vault.transfer`."""
        context = {
            "from_account": from_account,
            "to_account": to_account,
            "amount": amount,
            "reason": reason,
        }

        try:
            clean_reason = validate_reason(reason)
            clean_amount = _validate_amount(amount)
        except GuardrailViolation as exc:
            self._block(exc.rule, str(exc), context)
            raise  # unreachable, satisfies type checker

        if not isinstance(from_account, str) or not isinstance(to_account, str):
            self._block("ACCOUNT_INVALID", "Account names must be strings.", context)

        invoice_id: str | None = None
        if to_account == EXTERNAL_ACCOUNT:
            invoice_id = self._verify_external_invoice(
                from_account, to_account, clean_amount, clean_reason, context
            )

            # Check velocity cap before authorizing external payouts
            projected = round(self.session_outbound_total + clean_amount, 2)
            if projected > self.max_session_outbound:
                self._block(
                    "VELOCITY_CAP",
                    (
                        f"Session outbound total £{projected:.2f} exceeds "
                        f"cap of £{self.max_session_outbound:.2f}."
                    ),
                    context,
                )

        tx_id = vault.transfer(
            from_account=from_account,
            to_account=to_account,
            amount=clean_amount,
            reason=clean_reason,
            db_path=self.db_path,
        )

        if invoice_id is not None:
            self._session_paid_invoices.add(invoice_id)
            _mark_invoice_paid(invoice_id, tx_id, db_path=self.db_path)
            self.session_outbound_total = round(
                self.session_outbound_total + clean_amount, 2
            )

        return tx_id
