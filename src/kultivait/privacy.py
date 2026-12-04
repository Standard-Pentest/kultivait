"""Design-partner privacy primitives (ADR 0025 / the #222 pin).

Everything the route-outcome record needs to stay metadata-only and
pull-only: the active policy version, the persistent per-install salt,
salted repo hashing (never a raw path or name), secret-shape refusal, and
the local redaction audit trail. No network code lives here or anywhere
downstream of it — the export is a file the operator sends themselves.
"""

import hashlib
import json
import re
import secrets
import subprocess
import tomllib
from pathlib import Path

POLICY_VERSION = "v0.5.0-dp"

OUTCOME_LABELS = ("accepted", "retried", "escalated", "wrong_route")

# Curated high-signal credential shapes (the #218 sweep's family, applied at
# retention time): provider keys, PATs, AWS ids, Slack tokens, private-key
# blocks, and assignment-shaped secrets. Matching text is refused outright —
# never stored, never exported.
SECRET_PATTERNS: tuple[re.Pattern, ...] = tuple(
    re.compile(p)
    for p in (
        r"sk-[A-Za-z0-9_-]{16,}",
        r"ghp_[A-Za-z0-9]{20,}",
        r"github_pat_[A-Za-z0-9_]{20,}",
        r"AKIA[0-9A-Z]{16}",
        r"xox[bap]-[A-Za-z0-9-]{10,}",
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
        r"(?i)\b(password|passwd|secret|api[_-]?key|auth[_-]?token|bearer)\b\s*[:=]\s*\S{8,}",
    )
)


SALT_KEY = "install_salt"


def read_install_salt(config_path: Path) -> "str | None":
    """The per-install salt as stored in the config, or None. Builds through
    0.5.0 filed it under `[distill]`, so that table is read as well as the
    top level. The config's own parser decides what a key is: text that
    merely looks like the line — inside a multi-line string, commented out
    — is not one."""
    config_path = Path(config_path)
    if not config_path.is_file():
        return None
    text = config_path.read_text()
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        # a config on its way to a regenerating `init`: keep whatever salt a
        # line still shows, rather than rotate every repo hash in the ledger
        return _scan_for_salt(text)
    for holder in (data, data.get("distill")):
        salt = holder.get(SALT_KEY) if isinstance(holder, dict) else None
        if isinstance(salt, str) and salt:
            return salt
    return None


def _scan_for_salt(text: str) -> "str | None":
    """The salt line by text alone, for a config the parser rejects."""
    for line in text.splitlines():
        if _key_name(line) == SALT_KEY:
            value = line.partition("=")[2].strip().strip("\"'")
            if value:
                return value
    return None


def _key_name(line: str) -> "str | None":
    """The bare name of the key a line holds, quoted or not; None when the
    line holds no `=` at all."""
    name, sep, _ = line.partition("=")
    return name.strip().strip("\"'") if sep else None


def ensure_install_salt(config_path: Path) -> str:
    """The persistent per-install salt, stored as `install_salt` in the
    config. Generated (and written back) on first need — rewriting the
    machine-generated config is the init path's own behavior. It outlives
    a re-run of `kultivait init`: `save_config` carries it across."""
    salt = read_install_salt(config_path)
    if salt:
        return salt
    salt = secrets.token_hex(16)
    _upsert_config_line(config_path, f'{SALT_KEY} = "{salt}"')
    return salt


def _upsert_config_line(config_path: Path, line: str) -> None:
    """Write a flat top-level `key = value` line into the config and leave
    every other value as it was. The line goes at the top, under any leading
    comments: the start of a file is the one place a key is always
    top-level. A header found by eye may be text inside a multi-line string,
    and a key written after a real one belongs to that table. The parser has
    the last word — a rewrite is kept only if it changed nothing else."""
    config_path.parent.mkdir(parents=True, exist_ok=True)
    key = _key_name(line)
    text = config_path.read_text() if config_path.is_file() else ""
    lines = text.splitlines()
    at = 0
    while at < len(lines) and (not lines[at].strip() or lines[at].lstrip().startswith("#")):
        at += 1
    # a line already holding the key goes, or the file would have two of
    # them; which line that is, only the parse of the result can say
    attempts = [lines] + [
        lines[:i] + lines[i + 1:]
        for i, existing in enumerate(lines)
        if _key_name(existing) == key
    ]
    for kept in attempts:
        out = "\n".join(kept[:at] + [line] + kept[at:]) + "\n"
        if _changes_only(text, out, key, line):
            config_path.write_text(out)
            return
    raise ValueError(
        f"cannot add `{key}` to {config_path} without changing another value; "
        "run `kultivait init` to regenerate the config"
    )


def _changes_only(before: str, after: str, key: str, line: str) -> bool:
    """True when `after` parses to what `before` parsed to, plus the one key
    the line adds. A file that did not parse cannot be checked against, and
    anything stands for it."""
    try:
        was = tomllib.loads(before)
    except tomllib.TOMLDecodeError:
        return True
    try:
        return tomllib.loads(after) == {**was, key: tomllib.loads(line)[key]}
    except tomllib.TOMLDecodeError:
        return False


def _git_root(path: Path) -> Path:
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0 and result.stdout.strip():
            return Path(result.stdout.strip())
    except Exception:
        pass
    return Path(path).resolve()


def repo_hash_for(path: "str | Path", salt: str) -> str:
    """Salted hash of the repo root (git toplevel, else the resolved cwd).
    The raw path or name never leaves this function."""
    root = _git_root(Path(path))
    return hashlib.sha256(f"{salt}:{root}".encode()).hexdigest()[:16]


def contains_secret_shape(text: "str | None") -> bool:
    if not text:
        return False
    return any(p.search(text) for p in SECRET_PATTERNS)


def record_redaction(entry: dict, redactions_path: "Path | None" = None) -> None:
    """Append a redaction event to the local audit trail — the refusal
    itself is logged even though the text never is."""
    path = Path(redactions_path) if redactions_path else Path.home() / ".kultivait" / "redactions.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(entry) + "\n")
