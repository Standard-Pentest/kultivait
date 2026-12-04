"""setup_screen: rich cards, the machine-composing driver, and the
interactive loop for the setup flow (ollama-only since ADR 0027 — the
garden download and llama-server handoff machinery died with llama.cpp).

Renderers are pure functions from `setup_state.SetupState` to rich
renderables (capturable without a terminal, like tui.render_survey).
RealDriver composes the existing hardware/runtimes seams — the screen is
the consent layer: ollama is started only behind the runtime card's Enter.
run_setup owns threads, keys, and the event queue.
"""

import dataclasses
import os
import queue
import shutil
import subprocess
import threading
import time

import httpx
from rich.console import Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from kultivait import runtimes, setup_state
from kultivait.setup_state import DONE, FAILED, PENDING, RUNNING, SetupOutcome  # noqa: F401 (re-export: the façade the CLI talks to)

CARD_MAX = 110  # magnitude's card ceiling — comfortable, never wall-to-wall
CARD_MIN = 50
WIDE_CARD = 100  # at this card width the chooser puts detail beside the list
STEP_GLYPH = {PENDING: "○", RUNNING: "⠋", DONE: "✓", FAILED: "!"}
STEP_STYLE = {PENDING: "dim", RUNNING: "bold green", DONE: "green", FAILED: "bold red"}


def _card_width(width: int) -> int:
    """Fixed card width: fills narrow terminals, caps at CARD_MAX on wide
    ones. expand=False panels hugged their content and rendered comically
    small on big terminals — the #1 complaint about the first cut."""
    return max(CARD_MIN, min(width - 2, CARD_MAX))


def visible_window(selected: int, n: int, max_rows: int = 4) -> "tuple[int, int]":
    """Which row indices to show in narrow mode — a 4-row window that keeps
    the selection visible (magnitude clamps the list viewport the same way)."""
    if n <= max_rows:
        return (0, n)
    start = max(0, min(selected - 1, n - max_rows))
    return (start, start + max_rows)


def render_preparation(state, width: int = 80) -> Panel:
    items = []
    for s in state.steps:
        line = f"{STEP_GLYPH[s.status]} {s.label}" + (f" · {s.detail}" if s.detail else "")
        items.append(Text(line, style=STEP_STYLE[s.status]))
    hint = Text(
        "Esc skip for now" if state.exit_kind == "skip" else "Esc close", style="dim"
    )
    return Panel(
        Group(*items, Text(), hint),
        title="Preparing your garden",
        border_style="green",
        width=_card_width(width),
        padding=(0, 2),
    )


def render_runtime(state, width: int = 80) -> Panel:
    """The consent card: nothing is serving, ollama is installed — starting
    it waits for this Enter (the runtime-consent principle)."""
    card_w = _card_width(width)
    lines = []
    win_start, win_stop = visible_window(state.selected, len(state.rows))
    for i, row in enumerate(state.rows):
        if not win_start <= i < win_stop:
            continue
        on = i == state.selected
        marker = "› " if on else "  "
        label = Text.assemble(
            (marker, "bold green" if on else "dim"),
            (row.label, "bold" if on else ""),
        )
        lines.append((label, Text(row.sub, style="dim")))
    blocks = [
        Text("OLLAMA ISN'T SERVING — START IT?", style="bold dim"),
        _rows_grid(lines),
        Text(),
    ]
    op = state.operation
    if op is not None and op.tag == "use_ollama":
        blocks.append(Text("⠋ starting ollama…", style="bold green"))
        hint = Text("Starting ollama…", style="dim")
    elif op is None and state.notice is not None:
        blocks.append(Text(state.notice.message, style="yellow"))
        hint = Text("Enter retry · Esc skip for now", style="dim")
    else:
        hint = Text("up/down choose · Enter confirms · Esc skip for now", style="dim")
    return Panel(
        Group(*blocks, hint),
        title="Start ollama?",
        border_style="green",
        width=card_w,
        padding=(0, 2),
    )


def _rows_grid(lines) -> "Table":
    """Marker+label left, meta right — aligned columns read like a list;
    free-form Text lines drifted into a ragged blob."""
    grid = Table.grid(expand=True)
    grid.add_column(ratio=2)
    grid.add_column(ratio=1, justify="right")
    for label, sub in lines:
        grid.add_row(label, sub)
    return grid


def _list_block(state, card_w: int) -> list:
    blocks = []
    win_start, win_stop = visible_window(state.selected, len(state.rows))
    idx = [i for i, r in enumerate(state.rows) if r.kind == "installed"]
    if idx:
        lines = []
        for i in idx:
            if not win_start <= i < win_stop:
                continue
            on = i == state.selected
            marker = "› " if on else "  "
            label = Text.assemble(
                (marker, "bold green" if on else "dim"),
                (state.rows[i].label, "bold" if on else ""),
            )
            lines.append((label, Text(state.rows[i].sub, style="dim")))
        blocks += [Text("ON THIS COMPUTER", style="bold dim"), _rows_grid(lines), Text()]
    return blocks


def _operation_block(state, card_w: int) -> list:
    op = state.operation
    if op is None:
        if state.notice is not None:
            return [Text(state.notice.message, style="yellow")]
        return []
    if op.tag == "use_ollama":
        return [Text("⠋ starting ollama…", style="bold green")]
    return []


def _detail_block(state) -> list:
    if not state.rows or state.operation is not None:
        return []
    row = state.rows[state.selected]
    lines = [Text(row.label, style="bold")]
    lines += [Text(d, style="dim") for d in row.detail]
    return lines


def _hint(state) -> Text:
    if state.operation is None:
        esc = "skip for now" if state.exit_kind == "skip" else "close"
        return Text(f"up/down choose · Enter to set up · Esc {esc}", style="dim")
    return Text("Starting ollama…", style="dim")


def _subtitle(state) -> str:
    profile = state.prep.profile if state.prep is not None else None
    if profile is None or not getattr(profile, "chip", ""):
        return ""
    return f"{profile.chip} · {profile.ram_gb:.0f} GB unified"


def render_chooser(state, width: int = 80) -> Panel:
    card_w = _card_width(width)
    left = _list_block(state, card_w)
    if not left:
        left = [Text("(nothing to set up on this machine)", style="dim")]
    left += _operation_block(state, card_w)
    detail = _detail_block(state)

    if card_w >= WIDE_CARD and detail:
        grid = Table.grid(expand=True, padding=(0, 3))
        grid.add_column(ratio=3)
        grid.add_column(ratio=2)
        grid.add_row(Group(*left), Group(*detail))
        body = grid
    else:
        body = Group(*left, Text(), *detail)

    subtitle = _subtitle(state)
    parts = [Text(subtitle, style="dim"), Text()] if subtitle else []
    return Panel(
        Group(*parts, body, Text(), _hint(state)),
        title="Choose your garden",
        border_style="green",
        width=card_w,
        padding=(0, 2),
    )


def render_closing(width: int = 80) -> Panel:
    return Panel(
        Text("⠋ writing config · surveying tiers"),
        title="Finishing onboarding",
        border_style="green",
        width=_card_width(width),
        padding=(0, 2),
    )


def render(state, width: int = 80):
    if state.phase == "preparation":
        return render_preparation(state, width=width)
    if state.phase == "runtime":
        return render_runtime(state, width=width)
    if state.phase == "closing":
        return render_closing(width=width)
    return render_chooser(state, width=width)


class RealDriver:
    """The machine-facing half of the screen: everything the state machine
    says "do" becomes a call into the existing hardware/runtimes seams.
    All knobs are injected, so tests never touch brew, the network, or the
    real home dir."""

    def __init__(
        self,
        scan,
        probe,
        survey,
        clis,
        which=shutil.which,
        run_cmd=subprocess.run,
        popen=subprocess.Popen,
        http_get=httpx.get,
    ):
        self._scan = scan
        self._probe = probe
        self._survey = survey
        self._clis = clis
        self._which = which
        self._run_cmd = run_cmd
        self._popen = popen
        self._http_get = http_get
        self._prep: "setup_state.Preparation | None" = None

    def prepare(self, emit) -> setup_state.Preparation:
        emit("hardware", RUNNING)
        profile = self._scan()
        detail = f"{profile.chip} · {profile.ram_gb:.0f} GB" if profile.chip else ""
        emit("hardware", DONE, detail)
        emit("runtime", RUNNING)
        runtime = self._probe()
        if runtime is not None:
            emit("runtime", DONE, runtime)
        elif self._which("ollama"):
            # installed but idle: a start is the user's call (the runtime
            # card asks), never the checklist's — no subprocess from prepare
            emit("runtime", DONE, "none running · ollama available")
        else:
            emit("runtime", DONE, "none running")
        models, sizes = [], {}
        if runtime:
            emit("survey", RUNNING)
            try:
                models, sizes = self._survey(runtime)
            except Exception:
                pass  # a dead runtime mid-survey is a finding, not a crash
            emit("survey", DONE, f"{len(models)} found")
        else:
            emit("survey", DONE, "no runtime running")
        self._prep = setup_state.Preparation(
            runtime=runtime,
            models=tuple(models),
            sizes=sizes,
            clis=tuple(self._clis()),
            profile=profile,
            have_ollama=bool(self._which("ollama")),
        )
        return self._prep

    def use_ollama(self, post) -> None:
        """The consented start behind the runtime card. Nothing was serving
        (that's why the card appeared), so there is nothing to stop first —
        start ollama, survey it, and hand the chooser a fresh prep."""
        if (
            runtimes.start_ollama(
                run_cmd=self._run_cmd, popen=self._popen,
                http_get=self._http_get, which=self._which,
            )
            != "up"
        ):
            post(("op_done", "use_ollama", False, "ollama would not start"))
            return
        models, sizes = [], {}
        try:
            models, sizes = self._survey("ollama")
        except Exception:
            pass  # the server answered /api/tags moments ago; an empty list still lands
        post(
            (
                "runtime_started",
                dataclasses.replace(
                    self._prep, runtime="ollama", models=tuple(models), sizes=sizes
                ),
            )
        )


def _spawn_thread(fn) -> None:
    threading.Thread(target=fn, daemon=True).start()


def _drain(state, events: "queue.Queue", spawned: "dict | None" = None):
    """Apply queued driver events. When an operation ends (op becomes None),
    retire its instance immediately — a retry key in the same pass must be
    able to spawn a fresh one."""
    while True:
        try:
            ev = events.get_nowait()
        except queue.Empty:
            return state
        state = setup_state.handle_event(state, ev)
        if spawned is not None and state.operation is None:
            spawned["tag"] = None


def _sync(state, driver, spawn, post, spawned: dict) -> None:
    """Launch real work for the state's current operation instance.

    Instance-based (`spawned`), not transition-diffed: robust to several
    state transitions landing between polls."""
    op = state.operation
    tag = op.tag if op is not None else None
    if tag == "use_ollama" and spawned["tag"] != "use_ollama":
        spawn(lambda: driver.use_ollama(post=post))
        spawned["tag"] = "use_ollama"
    if op is None and spawned["tag"] is not None:
        spawned["tag"] = None


def run_setup(
    *,
    driver,
    keys,
    first_run: bool,
    console=None,
    spawn=None,
    poll_s: float = 0.05,
) -> "setup_state.SetupOutcome":
    """Drive the state machine with keys + driver events until Closing.

    `spawn` defaults to a daemon thread per operation; tests pass a
    synchronous runner so event ordering is deterministic (with the
    ScriptedKeys "wait" pseudo-key standing in for human reaction time)."""
    from kultivait import tui

    console = console or tui.console
    spawn = spawn or _spawn_thread
    events: "queue.Queue" = queue.Queue()
    post = events.put
    state = setup_state.begin(first_run=first_run)
    spawned = {"tag": None}
    # ADR 0027: KULTIVAIT_RUNTIME no longer selects a runtime (there is only
    # one) — its presence now pre-answers the start-ollama consent card.
    env_answered = bool(os.environ.get("KULTIVAIT_RUNTIME"))

    def work() -> None:
        try:
            prep = driver.prepare(lambda *ev: post(("prep",) + ev))
            post(("prep_done", prep, env_answered))
        except Exception as exc:  # a broken probe is a notice, not a crash
            post(("prep_failed", str(exc)))

    spawn(work)
    # #198: frame fairness — a steady event stream used to starve live.update
    # inside the quiesce loop, freezing the panel; a frame is now due at the
    # Live's own 10 fps cadence even mid-storm
    last_paint = time.monotonic()
    with keys:
        with Live(console=console, refresh_per_second=10) as live:
            while state.phase != "closing":
                # quiesce: handle every pending event and key — and anything
                # the work they trigger produces — before painting the frame
                while True:
                    before = state
                    state = _drain(state, events, spawned)
                    key = keys.poll(
                        0 if (state is not before or not events.empty()) else poll_s
                    )
                    if key is not None:
                        state = setup_state.handle_key(state, key)
                    _sync(state, driver, spawn, post, spawned)
                    if key is None and events.empty() and state is before:
                        break
                    if state is not before and time.monotonic() - last_paint >= 0.1:
                        break  # paint in-flight progress instead of starving
                live.update(render(state, width=console.width))
                last_paint = time.monotonic()
    return setup_state.outcome_of(state)
