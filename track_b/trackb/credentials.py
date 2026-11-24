"""TypeSafe API key loading. The key is never printed, logged or stored."""
from __future__ import annotations

import os
import re
from pathlib import Path

from .config import resolve_path

# `TYPESAFE_API_KEY=...` or `export TYPESAFE_API_KEY=...` (upper-case names only,
# so a raw key with trailing `=` padding is not mistaken for an assignment)
_ASSIGN_RE = re.compile(r"^(?:export\s+)?[A-Z][A-Z0-9_]*\s*=\s*")


class Secret:
    """Wraps a credential so accidental printing/logging shows a mask."""

    __slots__ = ("_value", "source")

    def __init__(self, value: str, source: str):
        self._value = value
        self.source = source

    def reveal(self) -> str:
        return self._value

    def __repr__(self) -> str:
        return f"Secret(<hidden>, source={self.source!r})"

    __str__ = __repr__


class MissingCredentialError(RuntimeError):
    pass


def load_api_key(env_var: str = "TYPESAFE_API_KEY", key_file: str | None = None) -> Secret:
    """Environment variable first, then the configured key file.

    The file may contain just the key, or a `KEY=value` line; blank lines and
    lines starting with `#` are ignored.
    """
    val = os.environ.get(env_var, "").strip()
    if val:
        return Secret(val, f"env:{env_var}")
    path = resolve_path(key_file) if key_file else None
    if path is not None and path.is_file():
        key = _parse_key_file(path)
        if key:
            return Secret(key, f"file:{path}")
        raise MissingCredentialError(f"API key file {path} is empty or unparseable.")
    raise MissingCredentialError(
        f"No TypeSafe API key found. Set the {env_var} environment variable, or set "
        f"api.key_file in the config (currently {key_file!r}; "
        f"{'not found' if path is not None else 'unset'}).")


def _parse_key_file(path: Path) -> str:
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            m = _ASSIGN_RE.match(line)
            if m:
                line = line[m.end():].strip().strip("'\"")
            return line
    return ""
