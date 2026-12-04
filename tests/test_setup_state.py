"""setup_state: the pure screen state machine ported from magnitude's
setup-state.ts, now ollama-only (ADR 0027). Two groups: preparation/rows/
outcome (part 1) and key/event handling through the consent card (part 2)."""

from kultivait.setup_state import (
    DONE,
    RUNNING,
    Operation,
    Preparation,
    begin,
    build_rows,
    handle_event,
    handle_key,
    outcome_of,
    prep_done,
    prep_event,
)


# --- part 1: preparation, rows, outcome -------------------------------------


def test_begin_first_run_vs_re_run():
    first = begin(first_run=True)
    assert first.phase == "preparation"
    assert first.exit_kind == "skip"
    assert [s.id for s in first.steps] == ["hardware", "runtime", "survey"]
    assert begin(first_run=False).exit_kind == "close"


def test_prep_event_marks_steps_and_keeps_detail():
    state = begin(first_run=True)
    state = prep_event(state, "hardware", DONE, "Apple M3 · 48 GB")
    state = prep_event(state, "runtime", RUNNING)
    hw = next(s for s in state.steps if s.id == "hardware")
    assert (hw.status, hw.detail) == (DONE, "Apple M3 · 48 GB")
    assert next(s for s in state.steps if s.id == "runtime").status == RUNNING


def test_prep_done_routes_to_chooser_with_rows_when_serving():
    prep = Preparation(runtime="ollama", models=("qwen3:14b",), sizes={"qwen3:14b": 9_000_000_000})
    rows = build_rows(prep)
    state = prep_done(begin(first_run=True), prep, env_answered=False)
    assert state.phase == "chooser"
    assert state.rows == rows
    assert rows[0].kind == "installed"
    assert rows[0].label == "qwen3:14b"
    assert "GB" in rows[0].sub


def test_build_rows_empty_when_nothing_serving():
    assert build_rows(Preparation(runtime=None, have_ollama=True)) == ()


def test_outcome_of_carries_prep_runtime():
    state = prep_done(
        begin(first_run=False),
        Preparation(runtime="ollama", models=("m",), sizes={}, clis=()),
        env_answered=False,
    )
    assert outcome_of(state).runtime == "ollama"
    bare = prep_done(begin(first_run=True), Preparation(), env_answered=False)
    assert outcome_of(bare).runtime is None


# --- part 2: keys and the consent lifecycle ----------------------------------


def _chooser(first_run=True, prep=None):
    prep = prep or Preparation(
        runtime="ollama", models=("qwen3:14b",), sizes={"qwen3:14b": 9_000_000_000}
    )
    return prep_done(begin(first_run=first_run), prep, env_answered=False)


def test_movement_clamped_and_vim_keys():
    prep = Preparation(runtime="ollama", models=("a", "b"), sizes={})
    state = prep_done(begin(first_run=True), prep, env_answered=False)
    state = handle_key(state, "down")
    assert state.selected == 1
    state = handle_key(state, "j")
    state = handle_key(state, "down")  # clamped
    assert state.selected == 1
    state = handle_key(state, "k")
    state = handle_key(state, "up")
    assert state.selected == 0
    state = handle_key(state, "up")  # clamped
    assert state.selected == 0


def test_enter_installed_row_goes_straight_to_closing():
    state = handle_key(_chooser(), "enter")
    assert state.phase == "closing"
    assert state.outcome == "completed"
    assert outcome_of(state).runtime == "ollama"


def test_esc_first_run_skips_and_re_run_closes():
    assert handle_key(_chooser(first_run=True), "esc").outcome == "skipped"
    assert handle_key(_chooser(first_run=False), "esc").outcome == "closed"


def test_ctrl_c_behaves_like_esc():
    assert handle_key(_chooser(first_run=True), "ctrl-c").outcome == "skipped"


def test_esc_during_preparation_exits():
    state = prep_event(begin(first_run=True), "hardware", DONE, "Apple M3")
    assert handle_key(state, "esc").outcome == "skipped"


def test_prep_failed_lands_in_empty_chooser_with_notice():
    state = begin(first_run=True)
    state = handle_event(state, ("prep_failed", "scan blew up"))
    assert state.phase == "chooser"
    assert state.rows == ()
    assert "scan blew up" in state.notice.message
    assert handle_key(state, "esc").outcome == "skipped"


def test_prep_done_event_builds_rows_itself():
    state = begin(first_run=True)
    prep = Preparation(runtime="ollama", models=("m",), sizes={"m": 1})
    state = handle_event(state, ("prep_done", prep, False))
    assert state.phase == "chooser"
    assert [r.kind for r in state.rows] == ["installed"]


# --- runtime consent: ollama never starts unasked ----------------------------


def _runtime_state(prep=None, env_answered=False):
    """begin -> prep_done the way run_setup posts it, landing wherever the
    machine routes: the runtime card when a start is owed."""
    prep = prep or Preparation(runtime=None, have_ollama=True)
    return handle_event(begin(first_run=True), ("prep_done", prep, env_answered))


def test_prep_done_routes_to_runtime_card_when_ollama_installed_and_idle():
    state = _runtime_state()
    assert state.phase == "runtime"
    assert [r.kind for r in state.rows] == ["use_ollama"]
    assert state.operation is None  # nothing started, nothing locked


def test_prep_done_skips_runtime_card_when_no_ask_is_owed():
    serving = Preparation(runtime="ollama", models=("m",), sizes={}, have_ollama=True)
    assert _runtime_state(prep=serving).phase == "chooser"  # already up: survey it
    no_ollama = Preparation(runtime=None, have_ollama=False)
    assert _runtime_state(prep=no_ollama).phase == "chooser"  # nothing to start
    assert _runtime_state(env_answered=True).phase == "chooser"  # forced env = pre-answered


def test_runtime_card_enter_locks_use_ollama_operation():
    state = _runtime_state()
    assert state.selected == 0
    state = handle_key(state, "enter")
    assert state.operation == Operation("use_ollama")
    assert state.phase == "runtime"
    assert handle_key(state, "esc").operation == Operation("use_ollama")  # locked
    assert handle_key(state, "esc").phase == "runtime"


def test_runtime_card_esc_skips_to_chooser_having_started_nothing():
    state = handle_key(_runtime_state(), "esc")
    assert state.phase == "chooser"
    assert state.prep.runtime is None  # nothing was started on the way through


def test_runtime_started_resurveys_in_place():
    state = handle_key(_runtime_state(), "enter")
    fresh = Preparation(runtime="ollama", models=("m1", "m2"), sizes={})
    state = handle_event(state, ("runtime_started", fresh))
    assert state.phase == "chooser"
    assert state.prep is fresh
    assert state.operation is None
    assert [r.kind for r in state.rows] == ["installed", "installed"]
    assert state.selected == 0


def test_use_ollama_failure_unlocks_card_with_notice_and_retries():
    state = handle_key(_runtime_state(), "enter")
    state = handle_event(state, ("op_done", "use_ollama", False, "brew refused"))
    assert state.phase == "runtime"
    assert state.operation is None
    assert "brew refused" in state.notice.message
    state = handle_key(state, "enter")  # ollama still selected: retry re-locks
    assert state.operation == Operation("use_ollama")
    assert state.notice is None


def test_runtime_card_movement_clamped():
    state = handle_key(_runtime_state(), "down")
    assert state.selected == 0  # single row: clamped immediately
    state = handle_key(state, "k")
    assert state.selected == 0


def test_analyze_model_labels_param_class():
    from kultivait.setup_state import analyze_model

    assert "≈8.0B" in analyze_model("llama3.1:8b")
    assert "reasoning" in analyze_model("qwen3:14b")  # 14B is reasoning class
    assert "below" in analyze_model("llama3.2:1b")    # under the 4B simple floor
