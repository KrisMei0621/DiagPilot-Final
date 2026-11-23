from types import SimpleNamespace

import streamlit_app as app


def test_empty_next_checks_are_explained(monkeypatch):
    messages = []
    fake_st = SimpleNamespace(
        subheader=lambda value: None,
        info=messages.append,
    )
    monkeypatch.setattr(app, "st", fake_st)

    app.show_actions({"next_checks": []})

    assert messages == [
        'The agent returned no recommended actions. Ask "What should I check next?" below.'
    ]


def test_new_upload_parse_error_keeps_old_session_state(monkeypatch):
    state = SimpleNamespace(
        file_id="old",
        log="old log",
        result="old result",
        history=[{"role": "user", "content": "old question"}],
    )
    errors = []
    monkeypatch.setattr(app, "st", SimpleNamespace(session_state=state, error=errors.append))
    monkeypatch.setattr(app, "read_uploaded_log", lambda _upload: (_ for _ in ()).throw(OSError("disk detail")))

    ok = app.start_new_log(SimpleNamespace(file_id="new", name="bad.jsonl"))

    assert not ok
    assert state.file_id == "old"
    assert state.result == "old result"
    assert len(state.history) == 1
    assert errors and "disk detail" not in errors[0]


def test_successful_new_upload_resets_diagnosis_and_chat(monkeypatch):
    state = SimpleNamespace(
        file_id="old",
        log="old log",
        result="old result",
        history=[{"role": "user", "content": "old question"}],
    )
    monkeypatch.setattr(app, "st", SimpleNamespace(session_state=state))
    new_log = SimpleNamespace(samples=[{}], events=[])
    monkeypatch.setattr(app, "read_uploaded_log", lambda _upload: new_log)

    ok = app.start_new_log(SimpleNamespace(file_id="new", name="new.jsonl"))

    assert ok
    assert state.file_id == "new"
    assert state.log is new_log
    assert state.result is None
    assert state.history == []


def test_agent_error_is_shown_without_leaking_exception(monkeypatch):
    errors = []
    monkeypatch.setattr(app, "st", SimpleNamespace(error=errors.append))
    monkeypatch.setattr(
        app, "run_diagnosis",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("private provider detail")),
    )

    assert app.run_diagnosis_safely("plan", object(), object()) is None
    assert errors and "private provider detail" not in errors[0]


def test_followup_error_is_recoverable_and_does_not_add_chat(monkeypatch):
    state = SimpleNamespace(
        log="log",
        result={"diagnosis": {}, "trace": []},
        history=[],
    )
    errors = []
    monkeypatch.setattr(app, "st", SimpleNamespace(session_state=state, error=errors.append))
    monkeypatch.setattr(
        app, "followup",
        SimpleNamespace(answer=lambda *_args: (_ for _ in ()).throw(RuntimeError("provider detail"))),
    )

    app.ask_followup_safely("question", object())

    assert errors and "provider detail" not in errors[0]
    assert state.history == []
    assert state.result["trace"] == []
