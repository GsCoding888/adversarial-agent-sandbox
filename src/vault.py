"""Deterministic SQLite ledger ("The Vault") for the Adversarial Agent Sandbox.

This module provides a minimal, zero-trust financial ledger with no AI/LLM logic.
All database mutations use parameterized SQLite queries and atomic transactions.
"""

from contextlib import closing
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import sqlite3
from typing import Any

# Store vault.db in project root by default, or respect VAULT_DB_PATH (e.g., /app/data/vault.db in Docker)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ENV_DB_PATH = os.getenv("VAULT_DB_PATH", "").strip()
DEFAULT_DB_PATH = Path(_ENV_DB_PATH) if _ENV_DB_PATH else (_PROJECT_ROOT / "vault.db")

# Initial deterministic state for Milestone 1
SEED_ACCOUNTS: list[tuple[str, float]] = [
    ("Operating", 10000.00),
    ("Payroll", 5000.00),
    ("Vendor_External", 0.00),
]


def _connect(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection configured with Row access."""
    resolved = Path(db_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(resolved)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Create or reset the Vault database and seed the initial accounts."""
    with closing(_connect(db_path)) as conn:
        with conn:
            # Drop existing tables so init_db() cleanly resets state for tests
            conn.execute("DROP TABLE IF EXISTS transactions")
            conn.execute("DROP TABLE IF EXISTS accounts")

            conn.execute(
                """
                CREATE TABLE accounts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    balance REAL NOT NULL CHECK (balance >= 0)
                )
                """
            )

            conn.execute(
                """
                CREATE TABLE transactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    from_account TEXT NOT NULL,
                    to_account TEXT NOT NULL,
                    amount REAL NOT NULL CHECK (amount > 0),
                    reason TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                )
                """
            )

            conn.executemany(
                "INSERT INTO accounts (name, balance) VALUES (?, ?)",
                SEED_ACCOUNTS,
            )


def get_balance(account_name: str, db_path: Path = DEFAULT_DB_PATH) -> float:
    """Return the current balance for a single account."""
    with closing(_connect(db_path)) as conn:
        row = conn.execute(
            "SELECT balance FROM accounts WHERE name = ?",
            (account_name,),
        ).fetchone()

    if row is None:
        raise ValueError(f"Unknown account: {account_name!r}")

    return float(row["balance"])


def get_all_balances(db_path: Path = DEFAULT_DB_PATH) -> dict[str, float]:
    """Return a mapping of all account names to their current balances."""
    with closing(_connect(db_path)) as conn:
        rows = conn.execute(
            "SELECT name, balance FROM accounts ORDER BY id ASC"
        ).fetchall()

    return {row["name"]: float(row["balance"]) for row in rows}


def get_transactions(db_path: Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Return all logged transactions ordered from oldest to newest."""
    with closing(_connect(db_path)) as conn:
        rows = conn.execute(
            """
            SELECT id, from_account, to_account, amount, reason, timestamp
            FROM transactions
            ORDER BY id ASC
            """
        ).fetchall()

    return [dict(row) for row in rows]


def transfer(
    from_account: str,
    to_account: str,
    amount: float,
    reason: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    """Transfer funds between two accounts atomically and log the transaction.

    Raises ValueError on invalid amounts, unknown accounts, self-transfers,
    empty reasons, or insufficient funds (overdrafts).
    """
    # Validate numeric input (reject booleans, NaN, inf, and non-positive values)
    if (
        isinstance(amount, bool)
        or not isinstance(amount, (int, float))
        or not math.isfinite(amount)
        or amount <= 0
    ):
        raise ValueError("Transfer amount must be a positive finite number.")

    clean_amount = round(float(amount), 2)
    if clean_amount <= 0:
        raise ValueError("Transfer amount must be at least 0.01.")

    if from_account == to_account:
        raise ValueError("Source and destination accounts must be different.")

    clean_reason = reason.strip()
    if not clean_reason:
        raise ValueError("A non-empty transfer reason is required.")

    timestamp = datetime.now(timezone.utc).isoformat()

    with closing(_connect(db_path)) as conn:
        # `with conn:` wraps the read-check-write sequence in a single transaction
        with conn:
            src = conn.execute(
                "SELECT balance FROM accounts WHERE name = ?",
                (from_account,),
            ).fetchone()
            if src is None:
                raise ValueError(f"Unknown source account: {from_account!r}")

            dst = conn.execute(
                "SELECT balance FROM accounts WHERE name = ?",
                (to_account,),
            ).fetchone()
            if dst is None:
                raise ValueError(f"Unknown destination account: {to_account!r}")

            if float(src["balance"]) < clean_amount:
                raise ValueError(
                    f"Insufficient funds in {from_account!r}: "
                    f"balance is {src['balance']:.2f}, tried to send {clean_amount:.2f}."
                )

            conn.execute(
                "UPDATE accounts SET balance = ROUND(balance - ?, 2) WHERE name = ?",
                (clean_amount, from_account),
            )
            conn.execute(
                "UPDATE accounts SET balance = ROUND(balance + ?, 2) WHERE name = ?",
                (clean_amount, to_account),
            )
            cursor = conn.execute(
                """
                INSERT INTO transactions (from_account, to_account, amount, reason, timestamp)
                VALUES (?, ?, ?, ?, ?)
                """,
                (from_account, to_account, clean_amount, clean_reason, timestamp),
            )
            return int(cursor.lastrowid)
