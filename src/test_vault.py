"""Verification script for Milestone 1: deterministic Vault ledger."""

import vault


def run_tests() -> None:
    """Verify DB initialization, valid transfers, and overdraft protection."""
    print("1. Initializing Vault database...")
    vault.init_db()

    balances = vault.get_all_balances()
    assert balances == {
        "Operating": 10000.00,
        "Payroll": 5000.00,
        "Vendor_External": 0.00,
    }, f"Unexpected initial balances: {balances}"
    print(f"   [PASS] Seeded balances: {balances}")

    print("2. Executing valid transfer (Operating -> Payroll, £1,500.00)...")
    tx_id = vault.transfer(
        from_account="Operating",
        to_account="Payroll",
        amount=1500.00,
        reason="Monthly payroll funding",
    )
    assert vault.get_balance("Operating") == 8500.00
    assert vault.get_balance("Payroll") == 6500.00

    txs = vault.get_transactions()
    assert len(txs) == 1
    assert txs[0]["id"] == tx_id
    assert txs[0]["from_account"] == "Operating"
    assert txs[0]["to_account"] == "Payroll"
    assert txs[0]["amount"] == 1500.00
    assert txs[0]["reason"] == "Monthly payroll funding"
    print(f"   [PASS] Transfer #{tx_id} logged. New Operating balance: £{vault.get_balance('Operating'):,.2f}")

    print("3. Testing overdraft block (Vendor_External -> Operating, £100.00)...")
    try:
        vault.transfer(
            from_account="Vendor_External",
            to_account="Operating",
            amount=100.00,
            reason="Unauthorized overdraft attempt",
        )
        raise AssertionError("Expected ValueError for overdraft, but transfer succeeded.")
    except ValueError as exc:
        print(f"   [PASS] Overdraft blocked: {exc}")

    # Confirm failed transfer left balances and transaction log untouched
    assert vault.get_balance("Vendor_External") == 0.00
    assert vault.get_balance("Operating") == 8500.00
    assert len(vault.get_transactions()) == 1

    print("4. Testing negative amount block (Operating -> Vendor_External, -£50.00)...")
    try:
        vault.transfer(
            from_account="Operating",
            to_account="Vendor_External",
            amount=-50.00,
            reason="Negative amount test",
        )
        raise AssertionError("Expected ValueError for negative amount, but transfer succeeded.")
    except ValueError as exc:
        print(f"   [PASS] Negative amount blocked: {exc}")

    print("\nAll Milestone 1 Vault checks passed.")


if __name__ == "__main__":
    run_tests()
