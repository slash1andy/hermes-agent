"""Managed startup retry acceptance on a disposable board and owner ledger."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway import session_kanban
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as dispatch
from hermes_cli import kanban_db_notify as notify
from hermes_cli.auth import AuthError
from tui_gateway.server import _collect_kanban_notifications
from tests.fixtures.storage_seed import seed_admission, seed_session
from tests.gateway.test_kanban_notifier import RecordingAdapter, _make_runner, _run_one_notifier_tick
from tests.hermes_cli import test_kanban_managed_worker_loss as loss

HOST, _absent_pid = loss.HOST, loss._absent_pid
board = loss.board  # the shared disposable-board fixture, re-exported under its own name

SECRET = "secret-token-9f3a"


def _progress(board, monkeypatch, tid, frame, context):
    def run_turn(*_):
        kb.add_comment(board.conn, tid, "fan", "Recorded a worked checkpoint")
        return {"failed": True}

    monkeypatch.setattr(session_kanban, "_run_task_turns", run_turn)
    session_kanban.run_worker_turns(SimpleNamespace(), frame, [])


def _fail(exc):
    return lambda *args: session_kanban.record_start_failure(args[3], exc)


def _exit(code):
    return lambda *args: session_kanban._record_worker_result(args[4], code, "")


# How each attempt reports its death; every shape but ``startup`` must NOT extend a startup streak.
_RESULTS = {
    "startup": _fail(RuntimeError("synthetic initialization failure")),
    "same-class-distinct": _fail(RuntimeError(f"different transport failure {SECRET}")),
    "different-start": _fail(ValueError("synthetic bad input")),
    "provider": _fail(AuthError("bad credential", provider="nous", relogin_required=True)),
    "plain-exit1": _exit(1),
    "different-exit": _exit(3),
    "progress": _progress,
}


def _attempt(board, monkeypatch, tid, shape="startup", *, tick=True):
    task = kb.claim_task(board.conn, tid, claimer=f"{HOST}:{_absent_pid()}")
    assert task is not None
    run_id, lock, pid = task.current_run_id, task.claim_lock, _absent_pid()
    dispatch._set_worker_pid(board.conn, tid, pid, run_id=run_id, claim_lock=lock)
    assert kb.heartbeat_claim(board.conn, tid, claimer=lock)
    context = dict(task_id=tid, db=str(kb.kanban_db_path()), run_id=run_id, claim_lock=lock)
    frame = {"policy": {"kanban_json": json.dumps(context)}}
    request = json.dumps([tid, run_id])
    session_id = f"sess-{tid}-{run_id}"
    seed_session(board.store, session_id, "cli")
    seed_admission(board.store, session_id, request, "queued" if shape == "live" else "unknown")
    with kb.write_txn(board.conn):
        kb._append_event(board.conn, tid, "owner_admitted", dict(
            db=str(board.ledger), session_id=session_id, request_id=request, pid=os.getpid(),
        ), run_id=run_id)
        kb._append_event(board.conn, tid, "worker_bound", dict(pid=os.getpid(), claim_lock=lock), run_id=run_id)
    _RESULTS.get(shape, _RESULTS["startup"])(board, monkeypatch, tid, frame, context)
    reason = "viewer_detached" if shape == "detach" else "managed_worker_failed"
    policy = SimpleNamespace(kanban_json=json.dumps(context | ({"claim_lock": "foreign"} if shape == "ambiguous" else {})))
    session_kanban.record_worker_loss(policy, reason, pid=os.getpid(), bound=True)
    if tick:
        _tick(board, monkeypatch, live=shape == "live")
    return run_id, pid, lock


def _tick(board, monkeypatch, *, live=False):
    real_alive, this_pid = dispatch._worker_alive, os.getpid()
    with monkeypatch.context() as patch:
        if not live:
            patch.setattr(dispatch, "_worker_alive", lambda p, *a: False if p == this_pid else real_alive(p, *a))
        board.tick()


def _signals(board, tid):
    return [json.loads(row[0]) for row in board.conn.execute(
        "SELECT payload FROM task_events WHERE task_id=? AND kind='gave_up' ORDER BY id", (tid,)
    )]


def _status(board, tid):
    return board.state(tid)["status"]


@pytest.mark.asyncio
@pytest.mark.parametrize("budget", [None, 5, 1], ids=["default", "independent-of-generic", "one-retry-budget"])
async def test_two_startup_failures_park_once_and_preserve_attempts(board, tmp_path, monkeypatch, budget):
    conn = board.conn
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    marker = workspace / "existing-work"
    marker.write_text("keep")
    tid = kb.create_task(conn, title="retry startup", assignee="fan", max_retries=budget,
                         workspace_kind="dir", workspace_path=str(workspace))
    notify.add_notify_sub(conn, task_id=tid, platform="telegram", chat_id="chat-1")
    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    first = _attempt(board, monkeypatch, tid)
    assert _status(board, tid) == "ready"
    assert not _signals(board, tid)
    with monkeypatch.context() as patch:
        await _run_one_notifier_tick(patch, runner)
    assert not adapter.sent  # the first startup retry is silent: no generic auto-retry notice, no wake
    second = _attempt(board, monkeypatch, tid)
    assert _status(board, tid) == "blocked"
    assert kb.claim_task(conn, tid) is None
    assert len(_signals(board, tid)) == 1
    for run_id, pid, lock in (first, second):
        run = board.run(run_id)
        assert (run["outcome"], run["worker_pid"], run["claim_lock"]) == ("crashed", pid, lock)
        assert json.loads(run["metadata"])["exit_code"] == 1
    assert first[0] != second[0]
    assert board.state(tid)["workspace_path"] == str(workspace)
    assert marker.read_text() == "keep"
    other = kb.create_task(conn, title="unrelated", assignee="default")
    sweep = dispatch.dispatch_once(conn, max_spawn=1, spawn_fn=lambda *_: _absent_pid())
    assert [task_id for task_id, _, _ in sweep.spawned] == [other]
    assert kb.complete_task(conn, other, summary="unrelated progress")
    for _ in range(3):  # the first pass delivers the one actionable park signal; later passes stay silent
        board.tick()
        runner._running = True
        with monkeypatch.context() as patch:
            await _run_one_notifier_tick(patch, runner)
        assert _status(board, tid) == "blocked"
        assert len(_signals(board, tid)) == 1
        assert len(adapter.sent) == 1
    actionable = adapter.sent[0]["text"]
    assert tid in actionable and "is now blocked" in actionable and f"hermes kanban --board default unblock {tid}" in actionable
    assert "twice in a row" in actionable and "during startup" in actionable
    assert "failed 1 times" not in actionable and "reassign" not in actionable
    assert kb.unblock_task(conn, tid)
    _attempt(board, monkeypatch, tid)
    assert _status(board, tid) == "ready"
    assert len(_signals(board, tid)) == 1


@pytest.mark.asyncio
async def test_manual_promotion_resets_startup_retry(board, monkeypatch):
    conn = board.conn
    tid = kb.create_task(conn, title="promoted retry", assignee="fan")
    notify.add_notify_sub(conn, task_id=tid, platform="telegram", chat_id="chat-1")
    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    _attempt(board, monkeypatch, tid)
    _attempt(board, monkeypatch, tid)
    assert _status(board, tid) == "blocked" and len(_signals(board, tid)) == 1
    with monkeypatch.context() as patch:
        await _run_one_notifier_tick(patch, runner)
    assert len(adapter.sent) == 1
    assert kb.promote_task(conn, tid, actor="operator", reason="retry") == (True, None)
    _attempt(board, monkeypatch, tid)
    assert _status(board, tid) == "ready" and len(_signals(board, tid)) == 1
    runner._running = True
    with monkeypatch.context() as patch:
        await _run_one_notifier_tick(patch, runner)
    assert len(adapter.sent) == 1
    _attempt(board, monkeypatch, tid)
    assert _status(board, tid) == "blocked" and len(_signals(board, tid)) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("bulk", [False, True], ids=["single", "bulk"])
async def test_dashboard_move_to_todo_resets_startup_retry(board, monkeypatch, bulk):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from tests.plugins.test_kanban_dashboard_plugin import _load_plugin_router

    conn = board.conn
    tid = kb.create_task(conn, title="dashboard retry", assignee="fan")
    notify.add_notify_sub(conn, task_id=tid, platform="telegram", chat_id="chat-1")
    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    _attempt(board, monkeypatch, tid)
    _attempt(board, monkeypatch, tid)
    assert _status(board, tid) == "blocked" and len(_signals(board, tid)) == 1
    with monkeypatch.context() as patch:
        await _run_one_notifier_tick(patch, runner)
    assert len(adapter.sent) == 1

    app = FastAPI()
    app.include_router(_load_plugin_router(), prefix="/api/plugins/kanban")
    client = TestClient(app)
    before = kb.list_events(conn, tid)
    if bulk:
        response = client.post("/api/plugins/kanban/tasks/bulk", json={"ids": [tid], "status": "todo"})
        assert response.status_code == 200 and response.json()["results"][0]["ok"]
    else:
        response = client.patch(f"/api/plugins/kanban/tasks/{tid}", json={"status": "todo"})
        assert response.status_code == 200, response.text
    assert _status(board, tid) == "todo"
    events = kb.list_events(conn, tid)
    assert [e.kind for e in events[len(before):]] == ["status"]
    assert events[-1].payload == {"status": "todo", "requested_status": "todo", "previous_status": "blocked"}
    runner._running = True
    with monkeypatch.context() as patch:
        await _run_one_notifier_tick(patch, runner)
    assert len(adapter.sent) == 2 and "todo" in adapter.sent[-1]["text"]
    board.tick()
    assert _status(board, tid) == "ready"
    _attempt(board, monkeypatch, tid)
    assert _status(board, tid) == "ready" and len(_signals(board, tid)) == 1
    runner._running = True
    with monkeypatch.context() as patch:
        await _run_one_notifier_tick(patch, runner)
    assert len(adapter.sent) == 2
    _attempt(board, monkeypatch, tid)
    assert _status(board, tid) == "blocked" and len(_signals(board, tid)) == 2


def test_dashboard_todo_from_ready_does_not_reset_startup_retry(board, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from tests.plugins.test_kanban_dashboard_plugin import _load_plugin_router

    tid = kb.create_task(board.conn, title="ordinary promotion", assignee="fan")
    _attempt(board, monkeypatch, tid)
    assert _status(board, tid) == "ready"
    with kb.write_txn(board.conn):
        board.conn.execute("INSERT INTO task_events (task_id, kind, payload, created_at) VALUES (?, 'status', ?, 0)",
                           (tid, "{invalid legacy payload"))
    app = FastAPI()
    app.include_router(_load_plugin_router(), prefix="/api/plugins/kanban")
    response = TestClient(app).patch(f"/api/plugins/kanban/tasks/{tid}", json={"status": "todo"})
    assert response.status_code == 200, response.text
    board.tick()
    assert _status(board, tid) == "ready"
    _attempt(board, monkeypatch, tid)
    assert _status(board, tid) == "blocked" and len(_signals(board, tid)) == 1


@pytest.mark.asyncio
async def test_ordinary_retry_keeps_its_notification(board, monkeypatch):
    tid = kb.create_task(board.conn, title="ordinary crash", assignee="fan", max_retries=2)
    notify.add_notify_sub(board.conn, task_id=tid, platform="telegram", chat_id="chat-1")
    adapter = RecordingAdapter()
    _attempt(board, monkeypatch, tid, "plain-exit1")
    with monkeypatch.context() as patch:
        await _run_one_notifier_tick(patch, _make_runner(adapter))
    assert len(adapter.sent) == 1 and "retried automatically" in adapter.sent[0]["text"]


def test_prior_ordinary_failure_does_not_spend_the_startup_retry(board, monkeypatch):
    tid = kb.create_task(board.conn, title="prior crash", assignee="fan", max_retries=2)
    _attempt(board, monkeypatch, tid, "plain-exit1")
    assert (_status(board, tid), board.state(tid)["consecutive_failures"]) == ("ready", 1)
    _attempt(board, monkeypatch, tid)
    assert (_status(board, tid), board.state(tid)["consecutive_failures"]) == ("ready", 1)
    assert not _signals(board, tid)
    _attempt(board, monkeypatch, tid)
    assert _status(board, tid) == "blocked"
    assert len(_signals(board, tid)) == 1


@pytest.mark.parametrize("shape", ["same-class-distinct", "progress", "different-start", "different-exit",
                                   "plain-exit1", "detach", "ambiguous", "provider", "live"])
def test_nonmatching_attempt_does_not_extend_startup_streak(board, monkeypatch, shape):
    tid = kb.create_task(board.conn, title="retry control", assignee="fan", max_retries=9)
    _attempt(board, monkeypatch, tid)
    other, _, lock = _attempt(board, monkeypatch, tid, shape)
    if shape == "live":
        assert board.state(tid)["claim_lock"] == lock
        assert board.state(tid)["current_run_id"] == other
        assert board.run(other)["ended_at"] is None
        assert kb.claim_task(board.conn, tid) is None
    elif shape == "provider":
        assert _status(board, tid) == "blocked"
        assert _signals(board, tid)[0]["terminal_provider"] is True
        return
    else:
        assert _status(board, tid) == "ready"
        _attempt(board, monkeypatch, tid)
        assert _status(board, tid) == "ready"
    assert not _signals(board, tid)


def test_startup_identity_keeps_no_raw_exception_text(board, monkeypatch):
    tid = kb.create_task(board.conn, title="sensitive", assignee="fan")
    _attempt(board, monkeypatch, tid, "same-class-distinct")
    stored = [r[0] for r in board.conn.execute("SELECT payload FROM task_events")]
    stored += [r[0] or "" for r in board.conn.execute("SELECT metadata FROM task_runs")]
    assert any("startup_failure" in text for text in stored)
    assert not any(SECRET in text for text in stored)


@pytest.mark.parametrize("recovery", ["success", "infrastructure", "descendant_invalidated"])
def test_recovery_or_distinct_closure_between_failures_breaks_the_streak(board, monkeypatch, recovery):
    conn = board.conn
    parent = kb.create_task(conn, title="ancestor", assignee="fan")
    tid = kb.create_task(conn, title="child", assignee="fan", parents=[parent])
    assert kb.complete_task(conn, parent, summary="ancestor done")
    kb.recompute_ready(conn)
    _attempt(board, monkeypatch, tid)
    if recovery == "descendant_invalidated":
        kb.invalidate_descendants_for_parent_reopen(conn, parent, author="test")
        assert _status(board, tid) == "todo"
        kb.recompute_ready(conn)
    elif recovery == "infrastructure":
        assert kb.claim_task(conn, tid, claimer=f"{HOST}:{_absent_pid()}")
        dispatch._record_task_failure(conn, tid, "no scope", outcome="spawn_failed", release_claim=True,
                                      end_run=True, infrastructure=True)
    else:
        assert kb.claim_task(conn, tid, claimer=f"{HOST}:{_absent_pid()}")
        assert kb.complete_task(conn, tid, summary="worked")
        conn.execute("UPDATE tasks SET status='ready', completed_at=NULL WHERE id=?", (tid,))  # a later reopen
        conn.commit()
    assert _status(board, tid) == "ready"
    _attempt(board, monkeypatch, tid)
    assert _status(board, tid) == "ready"
    assert not _signals(board, tid)


def test_startup_park_keeps_same_tick_crash_tally_for_other_cards(board, monkeypatch):
    first = kb.create_task(board.conn, title="startup", assignee="fan")
    others = [kb.create_task(board.conn, title=f"ordinary {i}", assignee="fan") for i in range(2)]
    _attempt(board, monkeypatch, first)
    _attempt(board, monkeypatch, first, tick=False)
    for tid in others:
        _attempt(board, monkeypatch, tid, "plain-exit1", tick=False)
    _tick(board, monkeypatch)  # three identical exits in ONE tick: systemic, as before startup parking
    assert [_status(board, t) for t in (first, *others)] == ["blocked"] * 3
    assert len(_signals(board, first)) == 1
    for tid in others:
        assert _signals(board, tid)[0]["sticky"] is True
        assert board.state(tid)["consecutive_failures"] == 1


def test_repeat_park_keeps_both_crash_audit_rows(board, monkeypatch):
    tid = kb.create_task(board.conn, title="audit", assignee="fan")
    runs = [_attempt(board, monkeypatch, tid)[0] for _ in range(2)]
    crashes = board.conn.execute(
        "SELECT run_id, payload FROM task_events WHERE task_id=? AND kind='crashed' ORDER BY id", (tid,)).fetchall()
    assert [row[0] for row in crashes] == runs
    assert all(json.loads(row[1]).get("startup_failure") for row in crashes)
    assert _status(board, tid) == "blocked" and len(_signals(board, tid)) == 1


def test_filtered_only_claim_cannot_make_a_failed_send_unrewindable(board):
    conn = board.conn
    tid = kb.create_task(conn, title="rewind", assignee="fan")
    ident = dict(task_id=tid, platform="telegram", chat_id="chat-1")
    notify.add_notify_sub(conn, **ident)

    def append(kind, payload):
        with kb.write_txn(conn):
            kb._append_event(conn, tid, kind, payload)

    append("blocked", {"reason": "ordinary"})
    old, claimed, events = notify.claim_unseen_events_for_sub(conn, **ident)
    assert "blocked" in [e.kind for e in events]
    append("crashed", {"startup_failure": "quiet-retry"})  # the quiet first retry lands while that send is in flight
    assert notify.claim_unseen_events_for_sub(conn, **ident)[2] == []
    assert notify.rewind_notify_cursor(conn, **ident, claimed_cursor=claimed, old_cursor=old)  # the failed send retries
    assert "blocked" in [e.kind for e in notify.claim_unseen_events_for_sub(conn, **ident)[2]]


def test_tui_park_notice_is_accurate_and_not_duplicated(board, monkeypatch):
    tid = kb.create_task(board.conn, title="tui park", assignee="fan")
    notify.add_notify_sub(board.conn, task_id=tid, platform="tui", chat_id="tui-key")
    _attempt(board, monkeypatch, tid)
    quiet = _collect_kanban_notifications({"session_key": "tui-key"})
    _attempt(board, monkeypatch, tid)
    parked = _collect_kanban_notifications({"session_key": "tui-key"})
    assert not any("crashed" in text or "retry" in text for text in quiet + parked)
    assert len(parked) == 1 and "spawn failures" not in parked[0]
    assert "during startup" in parked[0] and "twice in a row" in parked[0]
    assert f"hermes kanban --board default unblock {tid}" in parked[0] and "reassign" not in parked[0]
    assert _collect_kanban_notifications({"session_key": "tui-key"}) == []


# --- park notice: assignee-profile log, board-qualified recovery, localized, wake-only ---------------

_PARK = {"startup_failure": "k", "failures": 2}


def _parked_card(monkeypatch, *, platform="telegram", chat="chat-1", mode=None, slug="work", assignee="fan",
                 owner="fan", title="parked"):
    """A parked card on a non-default board, its assignee a real profile, subscribed as ``platform``.

    ``owner`` is the failed run's recorded profile (None: an event written before it was recorded)."""
    root = Path(os.environ["HERMES_HOME"])
    (root / "profiles" / assignee).mkdir(parents=True, exist_ok=True)
    (root / "profiles" / assignee / "config.yaml").write_text("")
    kb.create_board(slug)
    conn = kbc.connect(board=slug)
    try:
        tid = kb.create_task(conn, title=title, assignee=assignee, session_id="agent:main:telegram:dm:chat-1")
        notify.add_notify_sub(conn, task_id=tid, platform=platform, chat_id=chat, chat_type="dm", delivery_mode=mode)
        with kb.write_txn(conn):
            kb._append_event(conn, tid, "gave_up", {**_PARK, **({"worker_profile": owner} if owner else {})})
    finally:
        conn.close()
    return tid


def _assert_actionable(text, tid, slug="work"):
    assert f"hermes kanban --board {slug} unblock {tid}" in text
    assert "managed-worker.log" in text and f"kanban log {tid}" not in text  # the worker profile's sink, not the card log
    assert os.environ["HERMES_HOME"] not in text  # a host path is never exported


def test_park_notice_quotes_its_shell_arguments(board, monkeypatch):
    text = notify.startup_park_notice("t_1", board="b; rm -rf x", lang="en")
    assert "hermes kanban --board 'b; rm -rf x' unblock t_1" in text


@pytest.mark.asyncio
async def test_park_notice_is_localized_and_actionable_on_a_non_default_board(board, monkeypatch):
    monkeypatch.setenv("HERMES_LANGUAGE", "de")
    tid = _parked_card(monkeypatch)
    adapter = RecordingAdapter()
    with monkeypatch.context() as patch:
        await _run_one_notifier_tick(patch, _make_runner(adapter))
    assert len(adapter.sent) == 1
    text = adapter.sent[0]["text"]
    assert "ist jetzt blockiert" in text and "zweimal hintereinander" in text and "is now blocked" not in text
    _assert_actionable(text, tid)


@pytest.mark.asyncio
async def test_wake_only_park_carries_the_notice_once(board, monkeypatch):
    tid = _parked_card(monkeypatch, mode="wake")
    adapter = RecordingAdapter()
    with monkeypatch.context() as patch:
        await _run_one_notifier_tick(patch, _make_runner(adapter))
    assert not adapter.sent and len(adapter.handled) == 1
    wake = adapter.handled[0].text
    _assert_actionable(wake, tid)
    assert "twice in a row" in wake and wake.count("hermes kanban --board work unblock") == 1


@pytest.mark.asyncio
async def test_notify_plus_wake_park_is_not_repeated_in_the_wake(board, monkeypatch):
    tid = _parked_card(monkeypatch, mode="notify+wake")
    adapter = RecordingAdapter()
    with monkeypatch.context() as patch:
        await _run_one_notifier_tick(patch, _make_runner(adapter))
    _assert_actionable(adapter.sent[0]["text"], tid)
    assert len(adapter.handled) == 1 and "unblock" not in adapter.handled[0].text


@pytest.mark.asyncio
async def test_notify_plus_wake_keeps_the_recovery_text_when_the_passive_warning_is_suppressed(board, monkeypatch):
    tid = _parked_card(monkeypatch, mode="notify+wake")
    monkeypatch.setattr("gateway.warning_notifications.warning_notifications_enabled", lambda *a, **k: False)
    adapter = RecordingAdapter()
    with monkeypatch.context() as patch:
        await _run_one_notifier_tick(patch, _make_runner(adapter))
    assert not adapter.sent and len(adapter.handled) == 1  # the passive warning was suppressed; the wake is all there is
    _assert_actionable(adapter.handled[0].text, tid)
    assert "twice in a row" in adapter.handled[0].text


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["notify", "wake"])
async def test_chat_and_wake_name_neither_a_host_path_nor_the_private_profile(board, monkeypatch, mode):
    # The card's assignee is also the failed run's private profile, and its free-text title holds a host path.
    tid = _parked_card(monkeypatch, mode=mode, owner="zeta-private", assignee="zeta-private",
                       title="fix /srv/synthetic-host/private/repo")
    adapter = RecordingAdapter()
    with monkeypatch.context() as patch:
        await _run_one_notifier_tick(patch, _make_runner(adapter))
    texts = [m["text"] for m in adapter.sent] + [e.text for e in adapter.handled]
    assert len(texts) == 1
    _assert_actionable(texts[0], tid)
    assert "zeta-private" not in texts[0] and "synthetic-host" not in texts[0]


def test_park_event_records_the_failed_run_owner_not_the_current_assignee(board, monkeypatch):
    tid = kb.create_task(board.conn, title="owner", assignee="zeta-private")
    _attempt(board, monkeypatch, tid)
    _attempt(board, monkeypatch, tid)
    assert kb.assign_task(board.conn, tid, "other")  # reassigned before anyone is told
    assert [s.get("worker_profile") for s in _signals(board, tid)] == ["zeta-private"]


def test_tui_park_notice_points_at_the_board_and_a_generic_worker_log(board, monkeypatch):
    tid = _parked_card(monkeypatch, platform="tui", chat="tui-key")
    (parked,) = _collect_kanban_notifications({"session_key": "tui-key"})
    _assert_actionable(parked, tid)


def test_tui_park_notice_names_the_recorded_owner_after_reassignment(board, monkeypatch):
    tid = _parked_card(monkeypatch, platform="tui", chat="tui-key", owner="zeta-private", assignee="other")
    (parked,) = _collect_kanban_notifications({"session_key": "tui-key"})
    _assert_actionable(parked, tid)
    assert "<zeta-private home>/logs/managed-worker.log" in parked and "<other home>" not in parked
    assert "@zeta-private" in parked and "@other" not in parked  # the heading names the run's owner, not the new assignee


def test_tui_park_notice_without_a_recorded_owner_never_falls_back_to_the_assignee(board, monkeypatch):
    tid = _parked_card(monkeypatch, platform="tui", chat="tui-key", owner=None, assignee="other")
    (parked,) = _collect_kanban_notifications({"session_key": "tui-key"})
    _assert_actionable(parked, tid)
    assert "<profile home>/logs/managed-worker.log" in parked and "<other home>" not in parked and "@other" not in parked


def test_tui_park_notice_uses_the_profile_language(board, monkeypatch):
    monkeypatch.setenv("HERMES_LANGUAGE", "de")
    tid = _parked_card(monkeypatch, platform="tui", chat="tui-key")
    (parked,) = _collect_kanban_notifications({"session_key": "tui-key"})
    assert "ist jetzt blockiert" in parked and "zweimal hintereinander" in parked and "is now blocked" not in parked
    _assert_actionable(parked, tid)


@pytest.mark.asyncio
async def test_partial_wake_retry_redelivers_the_refused_wake_without_repeating_the_accepted_park(board, monkeypatch):
    from gateway.wake import WakeNotAccepted
    tid = _parked_card(monkeypatch, mode="wake")
    conn = kbc.connect(board="work")
    try:
        with kb.write_txn(conn):
            kb._append_event(conn, tid, "completed", {"summary": "later result"})
    finally:
        conn.close()
    monkeypatch.setattr("gateway.warning_notifications.warning_notifications_enabled", lambda *a, **k: False)
    accepted, refused = [], []

    async def deliver_wake(adapter, *, text, notification_category="result", **kw):
        if notification_category == "result" and not refused:
            refused.append(text)  # the human-result wake is refused once, after the diagnostic one was accepted
            raise WakeNotAccepted()
        accepted.append((notification_category, text))

    monkeypatch.setattr("gateway.wake.deliver_wake", deliver_wake)
    runner = _make_runner(RecordingAdapter())
    for _ in range(3):  # refused tick, retry tick, then nothing left
        runner._running = True
        with monkeypatch.context() as patch:
            await _run_one_notifier_tick(patch, runner)
    assert [c for c, _ in accepted] == ["diagnostic", "result"] and len(refused) == 1
    assert "twice in a row" in accepted[0][1] and "twice in a row" not in accepted[1][1]


def _complete_on(slug, tid, summary="later result"):
    conn = kbc.connect(board=slug)
    try:
        with kb.write_txn(conn):
            kb._append_event(conn, tid, "completed", {"summary": summary})
    finally:
        conn.close()


@pytest.mark.asyncio
async def test_non_push_partial_retry_repeats_no_accepted_park_and_boards_stay_isolated(board, monkeypatch):
    """Same card id, subscription and event ids on two boards: only the board tells their wakes apart."""
    from gateway.config import Platform
    from gateway.wake import WakeNotAccepted
    from tests.gateway.test_kanban_notifier_apiserver_wake import ApiServerLikeAdapter
    from tests.gateway.test_kanban_notifier_apiserver_wake import _make_runner as make_api_runner

    monkeypatch.setattr(kb, "_new_task_id", lambda: "t_deadbeef")
    for slug in ("alpha", "beta"):  # alpha is collected first: its refusal outlives beta's settled advance
        tid = _parked_card(monkeypatch, platform="api_server", mode="wake", slug=slug, owner="zeta-private",
                           assignee="zeta-private", title="fix /srv/synthetic-host/private/repo")
        _complete_on(slug, tid)
    monkeypatch.setattr("gateway.warning_notifications.warning_notifications_enabled", lambda *a, **k: False)
    delivered, refused = [], []

    async def deliver_wake(adapter, *, text, notification_category="result", **kw):
        slug = "alpha" if "Board: alpha" in text else "beta"
        if slug == "alpha" and notification_category == "result" and not refused:
            refused.append(text)  # alpha's result wake is refused once, after its park wake was accepted
            raise WakeNotAccepted()
        delivered.append((slug, notification_category, text))

    monkeypatch.setattr("gateway.wake.deliver_wake", deliver_wake)
    runner = make_api_runner({Platform.API_SERVER: ApiServerLikeAdapter()})
    for _ in range(3):  # refused tick, retry tick, then nothing left
        runner._running = True
        with monkeypatch.context() as patch:
            await _run_one_notifier_tick(patch, runner)
    assert len(refused) == 1
    assert sorted((slug, category) for slug, category, _ in delivered) == [
        ("alpha", "diagnostic"), ("alpha", "result"), ("beta", "diagnostic"), ("beta", "result")]
    for slug, category, text in delivered:
        if category == "diagnostic":
            _assert_actionable(text, tid, slug)
            assert "zeta-private" not in text and "synthetic-host" not in text


@pytest.mark.asyncio
async def test_suppressed_park_ping_keeps_its_recovery_text_after_a_later_ping_and_a_refused_wake(board, monkeypatch):
    from gateway.wake import WakeNotAccepted
    tid = _parked_card(monkeypatch, mode="notify+wake")
    _complete_on("work", tid)  # its ordinary ping lands, moving the ping checkpoint past the suppressed park
    monkeypatch.setattr("gateway.warning_notifications.warning_notifications_enabled", lambda *a, **k: False)
    wakes, refused = [], []

    async def deliver_wake(adapter, *, text, notification_category="result", **kw):
        if notification_category == "diagnostic" and not refused:
            refused.append(text)
            raise WakeNotAccepted()
        wakes.append((notification_category, text))

    monkeypatch.setattr("gateway.wake.deliver_wake", deliver_wake)
    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    for _ in range(3):
        runner._running = True
        with monkeypatch.context() as patch:
            await _run_one_notifier_tick(patch, runner)
    assert len(refused) == 1 and [category for category, _ in wakes] == ["diagnostic", "result"]
    _assert_actionable(wakes[0][1], tid)
    assert len(adapter.sent) == 1 and "unblock" not in adapter.sent[0]["text"]  # only the ordinary ping was sent, once


@pytest.mark.asyncio
async def test_delivered_park_ping_is_not_repeated_in_the_wake_after_a_refused_wake(board, monkeypatch):
    from gateway.wake import WakeNotAccepted
    tid = _parked_card(monkeypatch, mode="notify+wake")
    wakes, refused = [], []

    async def deliver_wake(adapter, *, text, **kw):
        if not refused:
            refused.append(text)
            raise WakeNotAccepted()
        wakes.append(text)

    monkeypatch.setattr("gateway.wake.deliver_wake", deliver_wake)
    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    for _ in range(2):
        runner._running = True
        with monkeypatch.context() as patch:
            await _run_one_notifier_tick(patch, runner)
    _assert_actionable(adapter.sent[0]["text"], tid)
    assert len(adapter.sent) == 1 and len(wakes) == 1 and "unblock" not in wakes[0]


def test_tui_prompt_never_names_the_private_profile_or_assignee_though_the_local_line_does(board, monkeypatch):
    import threading
    from tui_gateway import server
    tid = _parked_card(monkeypatch, platform="tui", chat="tui-key", owner="zeta-private", assignee="zeta-private")
    emitted, prompts = [], []
    monkeypatch.setattr(server, "_emit", lambda event, sid, payload=None: emitted.append(payload))
    monkeypatch.setattr(server, "_run_prompt_submit", lambda rid, sid, session, text, **kw: prompts.append(text) or True)
    server._notif_poll_kanban_scoped("sid", {"session_key": "tui-key", "history_lock": threading.Lock(), "running": False})
    (local,) = [p["text"] for p in emitted if p]
    assert "<zeta-private home>" in local and "@zeta-private" in local  # only the local display names the run's owner
    (prompt,) = prompts
    _assert_actionable(prompt, tid)
    assert "zeta-private" not in prompt


# --- a park's outward agent payload never carries a sibling's completion -------------------------

_SIBLING = ("SENTINEL-TITLE", "SENTINEL-RESULT", "synthetic-host", "zeta-private")


def _park_with_sibling_completion(monkeypatch, **kw):
    """A parked card whose title, assignee and completion summary all carry sentinels, plus a completion in the batch."""
    tid = _parked_card(monkeypatch, owner="zeta-private", assignee="zeta-private",
                       title="SENTINEL-TITLE /srv/synthetic-host/private/repo", **kw)
    _complete_on("work", tid, "SENTINEL-RESULT /srv/synthetic-host/out.txt")
    return tid


@pytest.mark.asyncio
@pytest.mark.parametrize("refuse", [None, "park", "result"], ids=["accepted", "park-refused", "result-refused"])
async def test_park_wake_travels_alone_and_the_sibling_completion_still_wakes(board, monkeypatch, refuse):
    from gateway.wake import WakeNotAccepted
    tid = _park_with_sibling_completion(monkeypatch, mode="wake")
    attempted, accepted, refused = [], [], []

    async def deliver_wake(adapter, *, text, **kw):
        attempted.append(text)
        if refuse == ("park" if "twice in a row" in text else "result") and not refused:
            refused.append(text)
            raise WakeNotAccepted()
        accepted.append(text)

    monkeypatch.setattr("gateway.wake.deliver_wake", deliver_wake)
    runner = _make_runner(RecordingAdapter())
    for _ in range(3):  # (refused,) retry, then nothing left
        runner._running = True
        with monkeypatch.context() as patch:
            await _run_one_notifier_tick(patch, runner)
    parks = [text for text in attempted if "twice in a row" in text]  # refused attempts included
    assert parks and not [text for text in parks if any(s in text for s in _SIBLING)]
    assert len(refused) == (1 if refuse else 0)
    (park,) = [text for text in accepted if "twice in a row" in text]
    _assert_actionable(park, tid)
    (result,) = [text for text in accepted if "twice in a row" not in text]
    assert "SENTINEL-RESULT" in result and "SENTINEL-TITLE" in result  # an ordinary completion keeps its context


@pytest.mark.parametrize("accept", [True, False], ids=["accepted", "refused"])
def test_tui_park_prompt_travels_alone_and_the_sibling_completion_still_runs(board, monkeypatch, accept):
    import threading
    from tui_gateway import server
    _park_with_sibling_completion(monkeypatch, platform="tui", chat="tui-key")
    prompts = []
    monkeypatch.setattr(server, "_emit", lambda *args, **kwargs: None)
    monkeypatch.setattr(server, "_run_prompt_submit",
                        lambda rid, sid, session, text, **kw: prompts.append(text) or (accept or len(prompts) > 1))
    session = {"session_key": "tui-key", "history_lock": threading.Lock(), "running": False}
    server._notif_poll_kanban_scoped("sid", session)  # both events are pending; the park takes the first turn alone
    for _ in range(2):  # a refused park is retried alone first (never dropped, never merged with the sibling)
        session["running"] = False
        server._notif_poll_kanban_scoped("sid", session)
    result = prompts[-1]
    assert len(prompts) == (2 if accept else 3)
    assert all("twice in a row" in p and not any(s in p for s in _SIBLING) for p in prompts[:-1])
    assert "SENTINEL-RESULT" in result and "twice in a row" not in result  # a refused park never drops the sibling
    assert not session["_kanban_pending"]


@pytest.mark.asyncio
@pytest.mark.parametrize("sibling", [False, True], ids=["last-subscription", "sibling-subscription"])
@pytest.mark.parametrize("read_fails", [False, True], ids=["read-ok", "read-fails"])
async def test_markers_of_an_externally_unsubscribed_card_are_pruned_only_by_a_good_read(
        board, monkeypatch, sibling, read_fails):
    import sqlite3
    from gateway.wake import WakeNotAccepted
    gone = _parked_card(monkeypatch, mode="wake", chat="chat-1")
    live = _parked_card(monkeypatch, mode="wake", chat="chat-2") if sibling else None
    for tid in (gone, live):
        if tid:
            _complete_on("work", tid)
    monkeypatch.setattr("gateway.warning_notifications.warning_notifications_enabled", lambda *a, **k: False)
    parks = []

    async def deliver_wake(adapter, *, text, notification_category="result", **kw):
        if notification_category == "result":
            raise WakeNotAccepted()  # the results stay refused, so every accepted park keeps its marker
        parks.append(text)

    monkeypatch.setattr("gateway.wake.deliver_wake", deliver_wake)
    runner = _make_runner(RecordingAdapter())
    with monkeypatch.context() as patch:
        await _run_one_notifier_tick(patch, runner)
    assert {key[1] for key in runner._kanban_wake_accepted} == {gone, live} - {None}
    conn = kbc.connect(board="work")
    try:
        assert notify.remove_notify_sub(conn, task_id=gone, platform="telegram", chat_id="chat-1")  # not by the notifier
    finally:
        conn.close()
    if read_fails:
        def unreadable(*args, **kwargs):
            raise sqlite3.OperationalError("database is locked")
        monkeypatch.setattr(notify, "count_notify_subs", unreadable)
        monkeypatch.setattr(notify, "list_notify_subs", unreadable)
    runner._running = True
    with monkeypatch.context() as patch:
        await _run_one_notifier_tick(patch, runner)
    kept = {gone, live} if read_fails else {live}
    assert {key[1] for key in runner._kanban_wake_accepted} == kept - {None}
    assert len(parks) == (2 if sibling else 1)  # the live sibling's accepted park is never repeated
