"""setup_screen renderers: pure rich composition, captured to plain text
(the tests/test_tui.py trick). The loop and driver are exercised later in
this file as they land. Ollama-only since ADR 0027."""

from io import StringIO

from rich.console import Console

from kultivait.setup_state import (
    DONE,
    RUNNING,
    Operation,
    Preparation,
    begin,
    build_rows,
    handle_event,
    handle_key,
    prep_event,
    prep_done,
)
from kultivait.setup_screen import (
    render,
    render_closing,
    render_chooser,
    render_preparation,
    visible_window,
)


def _plain(renderable, width=120) -> str:
    console = Console(width=width, force_terminal=False, highlight=False)
    with console.capture() as cap:
        console.print(renderable)
    return cap.get()


def _chooser(first_run=True):
    prep = Preparation(runtime="ollama", models=("qwen3:14b",), sizes={"qwen3:14b": 9_000_000_000})
    return prep_done(begin(first_run=first_run), prep, env_answered=False)


# --- pure helpers ------------------------------------------------------------


def test_visible_window_clamps_to_rows():
    assert visible_window(0, 6) == (0, 4)
    assert visible_window(5, 6) == (2, 6)
    assert visible_window(3, 3) == (0, 3)


# --- preparation card --------------------------------------------------------


def test_render_preparation_checklist_and_hints():
    state = prep_event(begin(first_run=True), "hardware", DONE, "Apple M3 · 48 GB")
    state = prep_event(state, "runtime", RUNNING)
    out = _plain(render(state))
    assert "Preparing your garden" in out
    assert "✓ Detecting hardware" in out
    assert "Apple M3 · 48 GB" in out
    assert "⠋ Checking for a local runtime" in out
    assert "○ Surveying models" in out
    assert "Esc skip for now" in out
    rerun = prep_event(begin(first_run=False), "hardware", DONE)
    assert "Esc close" in _plain(render(rerun))


# --- chooser card ------------------------------------------------------------


def test_render_chooser_installed_section_detail_and_hint():
    out = _plain(render(_chooser(), width=120))
    assert "Choose your garden" in out
    assert "ON THIS COMPUTER" in out
    assert "qwen3:14b" in out
    assert "›" in out  # selection marker
    assert "up/down choose · Enter to set up · Esc skip for now" in out


def test_render_chooser_empty_when_nothing_to_set_up():
    prep = Preparation(runtime=None, have_ollama=False)
    state = prep_done(begin(first_run=True), prep, env_answered=False)
    out = _plain(render(state))
    assert "(nothing to set up on this machine)" in out


def test_render_closing_card():
    out = _plain(render_closing())
    assert "Finishing onboarding" in out
    assert "writing config" in out


def test_render_dispatches_on_phase():
    assert "Preparing your garden" in _plain(render(begin(first_run=True)))
    closing = handle_key(_chooser(), "esc")  # Esc out of the chooser -> closing
    assert closing.phase == "closing"
    assert "Finishing onboarding" in _plain(render(closing))


# --- RealDriver over the hardware/runtimes seams ------------------------------

import threading
from io import StringIO

from rich.console import Console

import kultivait.setup_screen as setup_screen
from kultivait.hardware import HardwareProfile
from kultivait.setup_state import Preparation


PROFILE = HardwareProfile("darwin", "Apple M3", True, 48.0)


def _driver(monkeypatch, which=None, **kw):
    d = setup_screen.RealDriver(
        scan=lambda: PROFILE,
        probe=lambda: kw.get("runtime"),
        survey=lambda r: kw.get("survey", ([], {})),
        clis=lambda: kw.get("clis", []),
        which=which or (lambda c: None),
    )
    return d


def test_real_driver_prepare_emits_steps_and_survey(monkeypatch):
    driver = _driver(
        monkeypatch,
        which=lambda c: "/bin/brew" if c == "brew" else None,
        survey=(["qwen3:14b"], {"qwen3:14b": 9_000_000_000}),
        runtime="ollama",
        clis=["claude"],
    )
    events = []
    prep = driver.prepare(lambda *ev: events.append(ev))
    assert ("hardware", "done", "Apple M3 · 48 GB") in events
    assert ("runtime", "done", "ollama") in events
    assert ("survey", "done", "1 found") in events
    assert prep.runtime == "ollama"
    assert prep.models == ("qwen3:14b",)
    assert prep.clis == ("claude",)
    assert prep.have_ollama is False  # runtime is serving: no ask will be owed


# --- run_setup: the loop, end-to-end with a fake driver and scripted keys -----


class FakeDriver:
    def __init__(self, models=(), fail_use=0):
        self.models = models
        self.fail_use = fail_use
        self.calls = []

    def prepare(self, emit):
        emit("hardware", "done", "Apple M3 · 48 GB")
        emit("runtime", "done", "none running")
        return Preparation(
            runtime=None, models=self.models, have_ollama=True, profile=PROFILE
        )

    def use_ollama(self, post):
        self.calls.append(("use_ollama",))
        if self.fail_use:
            self.fail_use -= 1
            post(("op_done", "use_ollama", False, "boom"))
            return
        post(
            (
                "runtime_started",
                Preparation(
                    runtime="ollama", models=("m1",), sizes={}, profile=PROFILE
                ),
            )
        )


def _run(driver, keys, first_run=True):
    console = Console(width=120, file=StringIO(), force_terminal=False)
    from kultivait.keys import ScriptedKeys

    return setup_screen.run_setup(
        driver=driver, keys=ScriptedKeys(keys), first_run=first_run,
        console=console, spawn=lambda fn: fn(), poll_s=0,
    )


def test_run_setup_consent_then_pick_completes():
    driver = FakeDriver()
    # enter -> consented start; down x2 -> its model; enter
    outcome = _run(driver, ["enter", "down", "down", "enter"])
    assert outcome.exit == "completed"
    assert outcome.runtime == "ollama"
    assert driver.calls == [("use_ollama",)]


def test_run_setup_skip_writes_nothing_but_reports_runtime():
    class ServingDriver(FakeDriver):
        def prepare(self, emit):
            emit("hardware", "done", "Apple M3 · 48 GB")
            emit("runtime", "done", "ollama")
            return Preparation(
                runtime="ollama", models=("qwen3:14b",), sizes={}, profile=PROFILE
            )

    driver = ServingDriver()
    outcome = _run(driver, ["esc"])
    assert outcome.exit == "skipped"
    assert outcome.runtime == "ollama"
    assert driver.calls == []


def test_run_setup_re_run_esc_closes():
    # esc 1: through the consent card (nothing started) · esc 2: out of the chooser
    outcome = _run(FakeDriver(), ["esc", "esc"], first_run=False)
    assert outcome.exit == "closed"


def test_run_setup_use_failure_then_retry_completes():
    driver = FakeDriver(fail_use=1)
    # "wait" lets the use-failure event land before the retry Enter
    outcome = _run(driver, ["enter", "wait", "enter", "down", "down", "enter"])
    assert outcome.exit == "completed"
    assert outcome.runtime == "ollama"
    assert driver.calls == [("use_ollama",), ("use_ollama",)]


def test_run_setup_env_preanswer_skips_the_consent_card(monkeypatch):
    monkeypatch.setenv("KULTIVAIT_RUNTIME", "ollama")
    driver = FakeDriver()
    outcome = _run(driver, ["esc"])
    assert outcome.exit == "skipped"
    assert driver.calls == []  # the card never asked; ollama was never started


# --- the consent rule in the driver -------------------------------------------


def test_real_driver_prepare_never_starts_idle_ollama(monkeypatch):
    """The consent rule: an installed-but-idle ollama is reported as
    available, never started — starting is the runtime card's Enter."""
    order = []
    monkeypatch.setattr(
        setup_screen.runtimes, "start_ollama",
        lambda **k: order.append("start_ollama") or "up",
    )
    driver = _driver(
        monkeypatch,
        which=lambda c: "/bin/ollama" if c == "ollama" else None,
        survey=(["llama3.1:8b"], {"llama3.1:8b": 4_900_000_000}),
    )
    events = []
    prep = driver.prepare(lambda *ev: events.append(ev))
    assert order == []  # no subprocess ever ran from the checklist
    assert prep.runtime is None
    assert prep.models == ()
    assert prep.have_ollama is True  # the runtime card still gets offered
    assert ("runtime", "done", "none running · ollama available") in events
    assert ("survey", "done", "no runtime running") in events


def test_real_driver_use_ollama_starts_surveys_and_posts_runtime_started(monkeypatch):
    order = []
    r = setup_screen.runtimes
    monkeypatch.setattr(r, "ollama_up", lambda **k: False)
    monkeypatch.setattr(
        r, "start_ollama", lambda **k: order.append("start_ollama") or "up"
    )
    driver = _driver(
        monkeypatch,
        which=lambda c: "/bin/ollama" if c == "ollama" else None,
        survey=(["llama3.1:8b"], {"llama3.1:8b": 4_900_000_000}),
    )
    driver.prepare(lambda *ev: None)
    posts = []
    driver.use_ollama(post=posts.append)
    assert order == ["start_ollama"]  # nothing to stop: nothing was serving
    assert posts[0][0] == "runtime_started"
    prep = posts[0][1]
    assert prep.runtime == "ollama"
    assert prep.models == ("llama3.1:8b",)


def test_real_driver_use_ollama_failure_posts_op_done(monkeypatch):
    r = setup_screen.runtimes
    monkeypatch.setattr(r, "ollama_up", lambda **k: False)
    monkeypatch.setattr(r, "start_ollama", lambda **k: "failed")
    driver = _driver(
        monkeypatch,
        which=lambda c: "/bin/ollama" if c == "ollama" else None,
    )
    driver.prepare(lambda *ev: None)
    posts = []
    driver.use_ollama(post=posts.append)
    assert posts == [("op_done", "use_ollama", False, "ollama would not start")]


# --- card sizing --------------------------------------------------------------


def test_cards_fill_the_terminal_up_to_110():
    """The first cut hugged its content and rendered tiny on wide terminals;
    cards now take a fixed comfortable width (magnitude caps at 110 too)."""
    wide = _plain(render(_chooser(), width=120))
    assert len(wide.splitlines()[0]) == 110  # capped, not wall-to-wall
    mid = _plain(render(_chooser(), width=90))
    assert len(mid.splitlines()[0]) == 88    # fills an ordinary terminal
    prep = _plain(render(begin(first_run=True), width=120))
    assert len(prep.splitlines()[0]) == 110


def test_chooser_row_and_its_size_share_a_line():
    out = _plain(render(_chooser(), width=120))
    for line in out.splitlines():
        if "› qwen3:14b" in line:
            assert "GB" in line  # the size meta rides the same row, not wrapped under
            break
    else:
        raise AssertionError("selected row not found in render")


# --- runtime consent: the card, the renderer, the loop -------------------------


def _idle_ollama_prep():
    return Preparation(runtime=None, have_ollama=True)


def test_render_runtime_card_rows_and_hint():
    state = handle_event(begin(first_run=True), ("prep_done", _idle_ollama_prep(), False))
    out = _plain(render(state, width=120))
    assert "Start ollama?" in out
    assert "OLLAMA ISN'T SERVING — START IT?" in out
    assert "ollama" in out
    assert "up/down choose · Enter confirms · Esc skip for now" in out
    assert "›" in out  # selection marker rides the row


def test_render_runtime_starting_then_failure_notice():
    state = handle_event(begin(first_run=True), ("prep_done", _idle_ollama_prep(), False))
    state = handle_key(state, "enter")
    out = _plain(render(state, width=120))
    assert "starting ollama" in out
    state = handle_event(state, ("op_done", "use_ollama", False, "brew refused"))
    out = _plain(render(state, width=120))
    assert "brew refused" in out
    assert "Enter retry" in out


def test_use_ollama_operation_tag_round_trips():
    op = Operation("use_ollama")
    assert op.tag == "use_ollama"
    assert build_rows(Preparation(runtime="ollama", models=("m",), sizes={}))[0].kind == "installed"
