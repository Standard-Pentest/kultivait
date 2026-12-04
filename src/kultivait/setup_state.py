"""Pure state machine for the setup screen — a port of magnitude's
packages/client-common/src/local-models/setup-state.ts, now ollama-only
(ADR 0027): the garden/download/switch machinery died with llama.cpp.

Phases and lifecycle (no back-navigation; Esc and cancel are the only
exits, exactly like magnitude):

    Closed --begin(first_run)--> Preparation{exit_kind = skip|close}
    Preparation --esc--> Closing(outcome = skipped|closed)
    Preparation --prep_done--> Runtime{nothing serving + ollama installed
                                      + no env pre-answer}
    Preparation --prep_done--> Chooser{operation = None}   (no ask needed)
    Runtime + Enter(ollama) --> Runtime{use_ollama, locked}
    Runtime --esc--> Chooser{nothing started}
    use_ollama --runtime_started--> Chooser{fresh survey}
    use_ollama --fail--> Runtime{unlocked, notice; Enter retries}
    Chooser + Enter(installed row) --> Closing(completed)
    Chooser --esc--> Closing(skipped | closed)

Everything here is frozen data and pure functions — no I/O, so the whole
machine is table-testable. The screen (setup_screen.py) owns threads,
keys, and rendering; the driver owns the machine itself.
"""

from dataclasses import dataclass, field, replace

PENDING, RUNNING, DONE, FAILED = "pending", "running", "done", "failed"

PREP_STEPS = (
    ("hardware", "Detecting hardware"),
    ("runtime", "Checking for a local runtime"),
    ("survey", "Surveying models"),
)


@dataclass(frozen=True)
class PrepStep:
    id: str
    label: str
    status: str = PENDING
    detail: str = ""


@dataclass(frozen=True)
class ChooserRow:
    kind: str  # "installed" | "use_ollama"
    label: str
    sub: str = ""  # right-hand meta: "11.4 GB" / "loaded"
    detail: tuple = ()  # detail-panel lines


@dataclass(frozen=True)
class Operation:
    tag: str  # "use_ollama"


@dataclass(frozen=True)
class Notice:
    message: str


@dataclass(frozen=True)
class Preparation:
    """The driver's survey result, carried through state so the renderer
    and cmd_init can act on it without another probe."""

    runtime: "str | None" = None
    models: tuple = ()
    sizes: dict = field(default_factory=dict)
    clis: tuple = ()
    profile: "object | None" = None  # hardware.HardwareProfile
    have_ollama: bool = False


@dataclass(frozen=True)
class SetupState:
    phase: str = "closed"  # "closed" | "preparation" | "runtime" | "chooser" | "closing"
    exit_kind: str = "skip"  # Esc label + write semantics: "skip" | "close"
    steps: tuple = ()
    prep: "Preparation | None" = None
    rows: tuple = ()
    selected: int = 0
    operation: "Operation | None" = None
    notice: "Notice | None" = None
    outcome: "str | None" = None  # "completed" | "skipped" | "closed"


@dataclass(frozen=True)
class SetupOutcome:
    exit: str  # "completed" | "skipped" | "closed"
    runtime: "str | None" = None  # what a survey should target


def begin(first_run: bool) -> SetupState:
    steps = tuple(PrepStep(id, label) for id, label in PREP_STEPS)
    return SetupState(
        phase="preparation", exit_kind="skip" if first_run else "close", steps=steps
    )


def prep_event(state: SetupState, step_id: str, status: str, detail: str = "") -> SetupState:
    steps = tuple(
        s if s.id != step_id else replace(s, status=status, detail=detail or s.detail)
        for s in state.steps
    )
    return replace(state, steps=steps)


def prep_done(state: SetupState, prep: Preparation, env_answered: bool) -> SetupState:
    """Land after the checklist. The runtime card is the consent gate: it
    appears only when ollama is installed, nothing is serving, and the
    env pre-answer hasn't already said yes."""
    if needs_runtime_choice(prep, env_answered):
        return replace(
            state, phase="runtime", prep=prep, rows=build_runtime_rows(prep), selected=0
        )
    return replace(state, phase="chooser", prep=prep, rows=build_rows(prep), selected=0)


def analyze_model(name: str, size_bytes: int = 0) -> str:
    """One-line sizing note for a surveyed model, so every offering carries
    its own analysis (name-based param estimate, disk size as the fallback)."""
    from kultivait.config import _param_billions

    b = _param_billions(name, size_bytes)
    if b >= 13:
        tier = "reasoning-tier class"
    elif b >= 4:
        tier = "simple + reasoning-capable"
    elif b > 0:
        tier = "light — below the 4B simple floor"
    else:
        return "param count unknown from name/size"
    return f"≈{b:.1f}B params · {tier}"


def build_rows(prep: Preparation) -> tuple:
    """Chooser contents from a survey: the models the running runtime
    already serves."""
    rows = []
    if prep.runtime is not None:
        for m in prep.models:
            rows.append(
                ChooserRow(
                    kind="installed",
                    label=m,
                    sub=f"{prep.runtime} · {prep.sizes.get(m, 0) / 2**30:.1f} GB",
                    detail=(analyze_model(m, prep.sizes.get(m, 0)), f"served by {prep.runtime}"),
                )
            )
    return tuple(rows)


def needs_runtime_choice(prep: Preparation, env_answered: bool) -> bool:
    """The consent gate for the runtime card: ollama is installed, nothing
    is serving, and KULTIVAIT_RUNTIME hasn't already answered the question —
    starting ollama is the user's call, never the preparation checklist's."""
    return prep.runtime is None and prep.have_ollama and not env_answered


def build_runtime_rows(prep: Preparation) -> tuple:
    """The consent card's offering: start ollama."""
    return (
        ChooserRow(
            kind="use_ollama",
            label="ollama — start it and list its models",
            sub="brew services or `ollama serve`",
        ),
    )


def outcome_of(state: SetupState) -> SetupOutcome:
    runtime = state.prep.runtime if state.prep is not None else None
    return SetupOutcome(exit=state.outcome or "closed", runtime=runtime)


def _close(state: SetupState, outcome: str) -> SetupState:
    return replace(state, phase="closing", outcome=outcome, operation=None)


def _skip_or_close(state: SetupState) -> SetupState:
    return _close(state, "skipped" if state.exit_kind == "skip" else "closed")


def handle_key(state: SetupState, key: str) -> SetupState:
    if key == "ctrl-c":
        key = "esc"
    if state.phase == "preparation":
        return _skip_or_close(state) if key == "esc" else state
    if state.phase == "runtime":
        if state.operation is not None:
            return state  # ollama is starting: locked, not even Esc
        if key in ("up", "k"):
            return replace(state, selected=max(0, state.selected - 1))
        if key in ("down", "j"):
            return replace(state, selected=min(max(len(state.rows) - 1, 0), state.selected + 1))
        if key == "esc":  # skip the question without starting anything
            return replace(
                state, phase="chooser", rows=build_rows(state.prep),
                selected=0, notice=None,
            )

        if key == "enter" and state.rows:
            return replace(state, operation=Operation("use_ollama"), notice=None)
        return state
    if state.phase != "chooser":
        return state

    if state.operation is None:
        if key in ("up", "k"):
            return replace(state, selected=max(0, state.selected - 1))
        if key in ("down", "j"):
            return replace(state, selected=min(max(len(state.rows) - 1, 0), state.selected + 1))
        if key == "esc":
            return _skip_or_close(state)
        if key == "enter" and state.rows:
            row = state.rows[state.selected]
            if row.kind == "installed":
                return _close(state, "completed")
        return state
    return state  # "use_ollama" here is transient: locked, not even Esc


def handle_event(state: SetupState, event: tuple) -> SetupState:
    tag = event[0]
    if tag == "prep":
        return prep_event(state, *event[1:])
    if tag == "prep_done":
        return prep_done(state, event[1], event[2])
    if tag == "runtime_started":
        # the consented ollama start finished + surveyed: land in the chooser
        prep = event[1]
        return replace(
            state,
            phase="chooser",
            prep=prep,
            rows=build_rows(prep),
            selected=0,
            operation=None,
            notice=None,
        )
    if tag == "prep_failed":
        reason = event[1]
        state = prep_done(state, Preparation(), False)
        return replace(state, notice=Notice(f"preparation failed: {reason}"))
    if tag == "op_done":
        _, which, ok, reason = event
        if which == "use_ollama" and not ok:
            return replace(
                state, operation=None, notice=Notice(reason or "ollama would not start")
            )
    return state
