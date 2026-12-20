"""Verify the account from apikey.json and replace the named Platform account."""

import json
from pathlib import Path

from qiskit_ibm_runtime import QiskitRuntimeService


ACCOUNT_NAME = "default-ibm-quantum-platform"


def _unique_fields(pairs):
    # The JSON default silently keeps the last value for a repeated field.
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("apikey.json contains duplicate fields")
    return fields


def main():
    credentials_path = Path(__file__).with_name("apikey.json")
    with credentials_path.open(encoding="utf-8") as credentials_file:
        credentials = json.load(credentials_file, object_pairs_hook=_unique_fields)
    if not isinstance(credentials, dict):
        raise ValueError(f"{credentials_path.name} must contain a JSON object")

    token = credentials.get("apikey")
    if not isinstance(token, str) or not token.strip():
        raise ValueError(f"{credentials_path.name} must contain a non-empty 'apikey' field")
    crn = credentials.get("crn")
    if crn is not None and not isinstance(crn, str):
        raise ValueError(f"{credentials_path.name} must contain a string or null for 'crn'")

    account = dict(
        channel="ibm_quantum_platform",
        token=token.strip(),
        instance=(crn or "").strip() or None,
    )
    QiskitRuntimeService(**account)
    QiskitRuntimeService.save_account(**account, name=ACCOUNT_NAME, overwrite=True)
    print(f"Verified and saved IBM Quantum account {ACCOUNT_NAME!r}.")


if __name__ == "__main__":
    main()
