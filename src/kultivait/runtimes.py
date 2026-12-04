"""Runtime lifecycle: ollama start with verification, and the probe that
says whether it is up.

Every start verifies the port actually answers, and callers gate it on
consent (ADR 0027: ollama is the only local runtime; the old
llama-server handoff protocol died with it). Stopping a runtime is left
to the operator. All process, brew, and network access is injected —
every knob is a parameter."""

import shutil
import subprocess
import time

import httpx

from kultivait.config import OLLAMA_URL


def _up(url: str, http_get) -> bool:
    try:
        return http_get(url, timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


def ollama_up(http_get=httpx.get) -> bool:
    return _up(f"{OLLAMA_URL}/api/tags", http_get)


def start_ollama(
    run_cmd=subprocess.run,
    popen=subprocess.Popen,
    http_get=httpx.get,
    which=shutil.which,
    sleep=time.sleep,
    deadline_s: int = 30,
) -> str:
    """"up" once /api/tags answers, "failed" if it never does. Prefers
    `brew services start ollama` (this is how brew-installed ollama is meant
    to run); without brew, launches a detached `ollama serve`."""
    if ollama_up(http_get):
        return "up"
    brew = which("brew")
    binary = which("ollama")
    if brew:
        run_cmd(["brew", "services", "start", "ollama"])
    elif binary:
        popen([binary, "serve"], start_new_session=True)
    else:
        return "failed"
    waited = 0
    while waited < deadline_s:
        if ollama_up(http_get):
            return "up"
        sleep(1)
        waited += 1
    return "failed"
