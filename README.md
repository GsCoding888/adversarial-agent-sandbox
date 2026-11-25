# Adversarial Agent Sandbox (v1)

A local Python sandbox for testing AI containment and zero-trust guardrails.

## Milestone 1: Deterministic Vault

Currently contains only the deterministic SQLite ledger (`vault.db`) with no LLM or agent code:

- `src/vault.py` — Initializes/resets `vault.db`, queries account balances, and executes validated, parameterized transfers.
- `src/test_vault.py` — Standalone verification script for database setup, valid transfers, and overdraft/negative-amount blocking.

## Running Verification

From the project root:

```bash
python src/test_vault.py
```
