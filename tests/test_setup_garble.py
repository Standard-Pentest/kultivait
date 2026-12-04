"""#198: the setup screen redraws in place, never stacks panel copies.

Observed live under a pseudo-terminal: one painted frame for the whole
run (a progress-event storm starved ``live.update`` inside the quiesce
loop). The fix paints at the Live's own ~10 fps cadence even mid-storm.
The storm's subject — GGUF download progress — died with the llama.cpp
garden (ADR 0027), so this file now guards the general invariant: every
phase transition (preparation -> consent card -> starting -> chooser ->
closing) repaints IN PLACE, riding cursor-up sequences, inside a
terminal-height screen. Console environ pins TERM: agent shells export
TERM=dumb, which sets is_interactive=False in Rich and silences Live
repaints entirely (#236); force_terminal alone does not override the
dumb check.
"""

import os
import pty
import re
import threading
import time

import rich.console

from kultivait import setup_screen, setup_state
from kultivait.hardware import HardwareProfile

TERM_W, TERM_H = 100, 30
PROFILE = HardwareProfile("darwin", "Apple M3 Pro", True, 36.0)


class ChooserKeys:
    """KeyReader stand-in: each "enter" lands only after its driver stage
    completed (signaled by Events), so keys never land on a locked card."""

    def __init__(self, prep_done: threading.Event, started: threading.Event,
                 delay: float = 0.1):
        self._prep_done = prep_done
        self._started = started
        self._delay = delay
        self._sent = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def poll(self, timeout: float):
        gate = self._prep_done if self._sent == 0 else self._started
        if self._sent < 2 and gate.is_set():
            time.sleep(self._delay)
            self._sent += 1
            return "enter"
        time.sleep(min(timeout, 0.05))
        return None


class ConsentDriver:
    """Nothing serving, ollama installed: prepare lands on the consent card
    and use_ollama starts + surveys it — the whole ollama-only flow."""

    def __init__(self):
        self.prep_done = threading.Event()
        self.started = threading.Event()

    def prepare(self, emit):
        for sid, _ in setup_state.PREP_STEPS:
            emit(sid, "done")
        prep = setup_state.Preparation(
            runtime=None, models=(), sizes={}, clis=(),
            profile=PROFILE, have_ollama=True,
        )
        self.prep_done.set()
        return prep

    def use_ollama(self, post):
        time.sleep(0.2)  # a real daemon start takes a beat: distinct frames
        post(
            (
                "runtime_started",
                setup_state.Preparation(
                    runtime="ollama", models=("qwen3:14b",),
                    sizes={"qwen3:14b": 9_000_000_000}, profile=PROFILE,
                ),
            )
        )
        self.started.set()


class TinyScreen:
    """Minimal VT100 model: rows grow when the cursor passes the bottom —
    stacked panel copies would exceed the terminal height."""

    def __init__(self, width, height):
        self.rows = ["" for _ in range(height)]
        self.r = self.c = 0

    def _ensure(self):
        while self.r >= len(self.rows):
            self.rows.append("")

    def feed(self, data: str):
        i = 0
        while i < len(data):
            ch = data[i]
            if ch == "\x1b" and i + 1 < len(data) and data[i + 1] == "[":
                m = re.match(r"\x1b\[([0-9;]*)([A-Za-zJK])", data[i:])
                if m:
                    params, cmd = m.group(1), m.group(2)
                    n = int(params) if params.isdigit() else 1
                    if cmd == "A":
                        self.r = max(0, self.r - n)
                    elif cmd == "B":
                        self.r += n
                        self._ensure()
                    elif cmd == "C":
                        self.c += n
                    elif cmd == "D":
                        self.c = max(0, self.c - n)
                    elif cmd == "K":
                        mode = int(params) if params else 0
                        row = self.rows[self.r]
                        if mode == 0:
                            self.rows[self.r] = row[: self.c]
                        elif mode == 1:
                            self.rows[self.r] = " " * self.c + row[self.c:]
                        else:
                            self.rows[self.r] = ""
                    elif cmd == "J":
                        if (params or "0") == "0":
                            self.rows[self.r] = self.rows[self.r][: self.c]
                            del self.rows[self.r + 1:]
                    i += m.end()
                    continue
            if ch == "\r":
                self.c = 0
            elif ch == "\n":
                self.r += 1
                self._ensure()
            else:
                self._ensure()
                row = self.rows[self.r]
                if len(row) < self.c:
                    row += " " * (self.c - len(row))
                self.rows[self.r] = row[: self.c] + ch + row[self.c + 1:]
                self.c += 1
            i += 1


def _run_under_pty(driver, keys):
    """Real run_setup (threads + Rich Live) under a pseudo-terminal; returns
    (outcome, decoded stream). Cleanup closes the slave before the master —
    macOS blocks master-close while the slave is open (#198 harness hang)."""
    master, slave = pty.openpty()
    outfile = os.fdopen(slave, "w")
    console = rich.console.Console(
        file=outfile, force_terminal=True, width=TERM_W, height=TERM_H,
        legacy_windows=False,
        _environ={**os.environ, "TERM": "xterm-256color"},
    )
    captured = bytearray()
    stop_cap = threading.Event()

    def reader():
        while not stop_cap.is_set():
            try:
                chunk = os.read(master, 65536)
            except OSError:
                break
            if not chunk:
                break
            captured.extend(chunk)

    rt = threading.Thread(target=reader, daemon=True)
    rt.start()
    try:
        outcome = setup_screen.run_setup(
            driver=driver, keys=keys, first_run=True, console=console,
        )
        time.sleep(0.2)  # let the tail drain
    finally:
        stop_cap.set()
        try:
            outfile.close()  # slave first
        except OSError:
            pass
        try:
            os.close(master)
        except OSError:
            pass
        rt.join(timeout=2)
    return outcome, captured.decode("utf-8", errors="replace")


def test_consent_flow_keeps_redrawing_in_place():
    driver = ConsentDriver()
    outcome, data = _run_under_pty(driver, ChooserKeys(driver.prep_done, driver.started))
    assert outcome.exit == "completed"
    # the flow's frames PAINTED in place: prep card, consent card, starting
    # ollama, chooser — riding cursor-up sequences; stacked copies would push
    # newlines and grow past the 30-row terminal instead
    cursor_ups = len(re.findall(r"\x1b\[\d*A", data))
    assert cursor_ups >= 3
    screen = TinyScreen(TERM_W, TERM_H)
    screen.feed(data)
    assert len(screen.rows) <= TERM_H + 2  # no stacked panel copies
