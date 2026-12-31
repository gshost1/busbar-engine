"""Bearer API key management with strict 0600 file permissions and constant-time compare."""

from __future__ import annotations

import hmac
import os
import secrets
import stat
from pathlib import Path


class KeyFileError(RuntimeError):
    """Raised when the API key file is missing, unreadable, empty, or has unsafe permissions."""


def generate_key_file(path: Path) -> None:
    """Write a random Bearer key to a new file with mode 0600. Never prints the key."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    key = "sk-blood-" + secrets.token_urlsafe(36)
    try:        # O_EXCL: a process that has an old file open must not get the new key
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise KeyFileError(f"{path} already exists; delete it first to make a new key") from exc
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, (key + "\n").encode("ascii"))
        os.fsync(fd)
    finally:
        os.close(fd)


def load_key_file(path: Path) -> str:
    """Load and validate an API key from a mode-0600 regular file."""
    path = Path(path)
    try:        # check the file that is read, not the path. NONBLOCK: a FIFO must not hang
        fd = os.open(str(path), os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
    except FileNotFoundError as exc:
        raise KeyFileError(f"API key file does not exist: {path}") from exc
    except OSError as exc:
        raise KeyFileError(f"Cannot open API key file {path}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise KeyFileError(f"API key path is not a regular file: {path}")
        mode = stat.S_IMODE(st.st_mode)
        if mode != 0o600:
            raise KeyFileError(f"API key file {path} has mode {oct(mode)}; mode 0o600 is required")
        if st.st_uid != os.geteuid():
            raise KeyFileError(f"API key file {path} belongs to another user")
        raw = os.read(fd, 4096).decode("ascii").strip()
    except (OSError, UnicodeDecodeError) as exc:
        raise KeyFileError(f"Cannot read API key file {path} as ASCII text") from exc
    finally:
        os.close(fd)

    if not raw or len(raw) < 16:
        raise KeyFileError(f"API key file {path} is empty or too short (min 16 chars)")

    return raw


def verify_bearer(authorization_header: str | None, expected_key: str) -> bool:
    """Constant-time Bearer token check."""
    if not authorization_header:
        return False
    parts = authorization_header.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return False
    token = parts[1].strip()
    if not token:
        return False
    return hmac.compare_digest(token.encode("utf-8"), expected_key.encode("utf-8"))
