"""Secret lookup and system keyring storage for API credentials.

Layer:
    Core / Security. Provides environment-variable-first, system-keyring-second
    credential access under the `"vesper"` keyring service name.

Boundaries:
    - Never writes secrets to disk, config files, logs, or SQLite.
    - Must not import daemon, STT, or LLM modules.

Feature flags:
    - None.

Concurrency:
    - Synchronous keyring / environment calls; invoked at client/backend
      initialisation or via `vesperctl`, not on the hot audio path.

Invariants:
    - Lookup order is always `<NAME>_API_KEY` environment variable first,
      then `keyring.get_password("vesper", name)`.
    - `KEYRING_SERVICE` is standardised on `"vesper"`.

Failure modes:
    - `get_secret()` raises `RuntimeError` when neither the environment
      variable nor the keyring contains a value.
    - `set_secret()` raises `ValueError` for blank values.

Side effects:
    - Reads/writes the OS secret service (e.g. KWallet / Freedesktop
      SecretService) via `keyring`.

References:
    - Design v2.0.6 (Security and privacy), `docs/setup.md`.
"""

import os

import keyring
from keyring.errors import PasswordDeleteError

KEYRING_SERVICE = "vesper"


def env_var_name(name: str) -> str:
    """Return the environment variable name (`<NAME>_API_KEY`) for `name`."""
    return f"{name.upper()}_API_KEY"


def get_secret(name: str) -> str:
    """Retrieve a secret from `<NAME>_API_KEY` or the `"vesper"` keyring.

    Raises:
        RuntimeError: If the secret is not set in either location.
    """
    value = os.environ.get(env_var_name(name)) or keyring.get_password(
        KEYRING_SERVICE, name
    )
    if not value:
        raise RuntimeError(
            f"No secret named {name!r}: set it in the keyring or the environment"
        )
    return value


def secret_source(name: str) -> str | None:
    """Return where `name` is configured ('env' or 'keyring'), or None if missing."""
    if os.environ.get(env_var_name(name)):
        return "env"
    if keyring.get_password(KEYRING_SERVICE, name):
        return "keyring"
    return None


def set_secret(name: str, value: str) -> None:
    """Store a trimmed secret value in the `"vesper"` system keyring.

    Raises:
        ValueError: If `value` is empty or whitespace-only.
    """
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"Secret value for {name!r} must not be empty")
    keyring.set_password(KEYRING_SERVICE, name, cleaned)


def delete_secret(name: str) -> bool:
    """Remove `name` from the system keyring. Returns False if it was not present."""
    try:
        keyring.delete_password(KEYRING_SERVICE, name)
    except PasswordDeleteError:
        return False
    return True
