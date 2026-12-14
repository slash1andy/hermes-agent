"""Kanban notifier behavior on stateless (api_server) subscriptions.

Covers the wrong-session-wake / silent-loss fixes:
* a SendResult(success=False) return (the API server's send() stub) rewinds
  the cursor instead of advancing past a never-delivered event;
* api_server subscriptions wake their ``chat_id`` delivery destinations via
  the /v1/chat/completions self-post, never task ``session_id`` provenance or
  handle_message (which would derive a different session key).
"""

import asyncio

from gateway.config import Platform
from gateway.platforms.base import SendResult
from gateway.run import GatewayRunner
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_notify as kbn


class SoftFailAdapter:
    """Push-capable adapter whose send() returns SendResult(success=False)
    WITHOUT raising — previously treated as delivered (event lost)."""

    def __init__(self):
        self.attempts = 0

    async def send(self, chat_id, text, metadata=None):
        self.attempts += 1
        return SendResult(success=False, error="soft failure")


class ApiServerLikeAdapter:
    supports_async_delivery = False

    def __init__(self):
        self._host = "127.0.0.1"
        self._port = 8642
        self._api_key = "k"
        self._model_name = "hermes"
        self.handle_message_calls = []
        self.send_calls = 0

    async def send(self, chat_id, text, metadata=None):
        self.send_calls += 1
        return SendResult(
            success=False,
            error="API server uses HTTP request/response, not send()",
        )

    async def handle_message(self, event):
        self.handle_message_calls.append(event)


async def _run_one_notifier_tick(monkeypatch, runner):
    real_sleep = asyncio.sleep

    async def fake_sleep(delay):
        if delay == 5:
            return
        runner._running = False
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    await runner._kanban_notifier_watcher(interval=1)


def _make_runner(adapters):
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._running = True
    runner.adapters = adapters
    runner._kanban_sub_fail_counts = {}
    runner._kanban_dispatcher_lock_handle = object()
    return runner


def _create_completed_subscription(platform, chat_id, session_id=None):
    conn = kbc.connect()
    try:
        tid = kb.create_task(
            conn, title="notify once", assignee="worker", session_id=session_id,
        )
        kbn.add_notify_sub(conn, task_id=tid, platform=platform, chat_id=chat_id)
        kb.complete_task(conn, tid, summary="done once")
        return tid
    finally:
        conn.close()


def _unseen_terminal_events(tid, platform, chat_id):
    conn = kbc.connect()
    try:
        _, events = kbn.unseen_events_for_sub(
            conn,
            task_id=tid,
            platform=platform,
            chat_id=chat_id,
            kinds=["completed", "blocked", "gave_up", "crashed", "timed_out"],
        )
        return events
    finally:
        conn.close()


def test_apiserver_sub_wakes_subscription_destination_via_self_post(tmp_path, monkeypatch):
    """An api_server subscription wakes its chat_id destination, not the
    task's worker-session provenance or a build_session_key()-derived session."""
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "apiserver.db"))
    kb.init_db()
    tid = _create_completed_subscription(
        "api_server", "origin-session", session_id="worker-session",
    )

    posts = []

    async def fake_self_post(adapter, *, text, session_id):
        posts.append({"text": text, "session_id": session_id})

    import gateway.wake as wake_mod

    monkeypatch.setattr(wake_mod, "_self_post_chat_completion", fake_self_post)

    adapter = ApiServerLikeAdapter()
    runner = _make_runner({Platform.API_SERVER: adapter})
    asyncio.run(_run_one_notifier_tick(monkeypatch, runner))

    assert adapter.handle_message_calls == [], (
        "api_server wake must not go through handle_message (wrong-session bug)"
    )
    assert len(posts) == 1
    assert posts[0]["session_id"] == "origin-session"
    assert all(post["session_id"] != "worker-session" for post in posts)
    wake_text = posts[0]["text"]
    assert tid in wake_text
    # Graph-safe wake turn (#70752): the synthetic turn must carry the
    # worker's completion handoff and the don't-recreate guidance so a
    # woken orchestrator doesn't re-decompose existing work.
    assert "done once" in wake_text, "creator wake must carry the worker handoff"
    assert "not a request to decompose" in wake_text.lower()
    assert "do not recreate" in wake_text.lower()
    # The wake self-post IS the delivery on this path (no separate text-ping
    # fallback is attempted for stateless api_server subs) — cursor advances
    # once the wake succeeds.
    assert _unseen_terminal_events(tid, "api_server", "origin-session") == []


def test_apiserver_subscriptions_have_independent_wake_destinations(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "apiserver-multi.db"))
    kb.init_db()
    conn = kbc.connect()
    try:
        tid = kb.create_task(
            conn,
            title="notify both",
            assignee="worker",
            session_id="worker-session",
        )
        for chat_id in ("origin-a", "origin-b"):
            kbn.add_notify_sub(
                conn,
                task_id=tid,
                platform="api_server",
                chat_id=chat_id,
            )
        kb.complete_task(conn, tid, summary="done once")
    finally:
        conn.close()

    posts = []

    async def fake_self_post(adapter, *, text, session_id):
        posts.append({"text": text, "session_id": session_id})

    import gateway.wake as wake_mod

    monkeypatch.setattr(wake_mod, "_self_post_chat_completion", fake_self_post)
    runner = _make_runner({Platform.API_SERVER: ApiServerLikeAdapter()})
    asyncio.run(_run_one_notifier_tick(monkeypatch, runner))

    assert sorted(post["session_id"] for post in posts) == ["origin-a", "origin-b"]
    assert all(post["session_id"] != "worker-session" for post in posts)
    assert _unseen_terminal_events(tid, "api_server", "origin-a") == []
    assert _unseen_terminal_events(tid, "api_server", "origin-b") == []


def test_apiserver_wake_failure_rewinds_then_retries_destination(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "apiserver-retry.db"))
    kb.init_db()
    tid = _create_completed_subscription(
        "api_server", "origin-session", session_id="worker-session",
    )
    attempted_sessions = []

    async def fail_once_then_succeed(adapter, *, text, session_id):
        attempted_sessions.append(session_id)
        if len(attempted_sessions) == 1:
            raise RuntimeError("simulated wake failure")

    import gateway.wake as wake_mod

    monkeypatch.setattr(
        wake_mod,
        "_self_post_chat_completion",
        fail_once_then_succeed,
    )
    runner = _make_runner({Platform.API_SERVER: ApiServerLikeAdapter()})

    asyncio.run(_run_one_notifier_tick(monkeypatch, runner))
    assert _unseen_terminal_events(tid, "api_server", "origin-session")

    runner._running = True
    asyncio.run(_run_one_notifier_tick(monkeypatch, runner))

    assert attempted_sessions == ["origin-session", "origin-session"]
    assert "worker-session" not in attempted_sessions
    assert _unseen_terminal_events(tid, "api_server", "origin-session") == []


def test_apiserver_ordinary_sibling_failure_rewinds_without_replaying_the_accepted_park(tmp_path, monkeypatch):
    """Production ``deliver_wake`` -> in-process leaf transport (no server, no send): the park wake is accepted, its
    sibling result wake raises the ordinary ``RuntimeError``; one bounded failure rewinds, and the retry wakes only
    the sibling."""
    from gateway.kanban_watchers_notifier import MAX_SEND_FAILURES

    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "apiserver-park.db"))
    kb.init_db()
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="park then result", assignee="worker", session_id="worker-session")
        kbn.add_notify_sub(conn, task_id=tid, platform="api_server", chat_id="origin-session", delivery_mode="wake")
        with kb.write_txn(conn):
            kb._append_event(conn, tid, "gave_up", {"startup_failure": "k", "failures": 2})
        kb.complete_task(conn, tid, summary="later result")
    finally:
        conn.close()
    wakes, failed = [], []

    async def leaf(adapter, *, text, session_id, notification_category="result", profile=None):
        park = "twice in a row" in text
        wakes.append((session_id, notification_category, park))
        if not park and not failed:
            failed.append(text)
            raise RuntimeError("simulated sibling transport failure")

    import gateway.wake as wake_mod

    monkeypatch.setattr(wake_mod, "_self_post_chat_completion", leaf)
    adapter = ApiServerLikeAdapter()
    runner = _make_runner({Platform.API_SERVER: adapter})

    asyncio.run(_run_one_notifier_tick(monkeypatch, runner))
    assert wakes == [("origin-session", "diagnostic", True), ("origin-session", "result", False)]  # park, then sibling
    assert list(runner._kanban_sub_fail_counts.values()) == [1] and 1 < MAX_SEND_FAILURES  # one bounded failure
    assert len(runner._kanban_wake_accepted) == 1  # only the park is remembered as accepted
    assert [ev.kind for ev in _unseen_terminal_events(tid, "api_server", "origin-session")] == ["gave_up", "completed"]

    runner._running = True
    asyncio.run(_run_one_notifier_tick(monkeypatch, runner))
    assert wakes[2:] == [("origin-session", "result", False)]  # the park is never replayed
    assert sum(park for _, _, park in wakes) == 1 and len(failed) == 1
    assert runner._kanban_sub_fail_counts == {} and not runner._kanban_wake_accepted
    assert _unseen_terminal_events(tid, "api_server", "origin-session") == []
    assert adapter.handle_message_calls == [] and adapter.send_calls == 0


def test_apiserver_each_startup_park_wakes_alone_and_only_the_refused_one_retries(tmp_path, monkeypatch):
    """A card parks, is recovered and parks again before the notifier polls: two park events, one subscription. Through
    production ``deliver_wake`` -> in-process leaf (no server, no send) each park gets its own actionable wake and only
    its own event is remembered as accepted; when the second is refused, the retry wakes just that one."""
    from gateway.wake import WakeNotAccepted

    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "apiserver-two-parks.db"))
    kb.init_db()
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="parks twice", assignee="worker", session_id="worker-session")
        kbn.add_notify_sub(conn, task_id=tid, platform="api_server", chat_id="origin-session", delivery_mode="wake")
        for _ in range(2):
            with kb.write_txn(conn):
                kb._append_event(conn, tid, "gave_up", {"startup_failure": "k", "failures": 2})
    finally:
        conn.close()
    wakes = []

    async def leaf(adapter, *, text, session_id, notification_category="result", profile=None):
        wakes.append((session_id, notification_category, text))
        if len(wakes) == 2:
            raise WakeNotAccepted()  # the second park is refused admission once

    import gateway.wake as wake_mod

    monkeypatch.setattr(wake_mod, "_self_post_chat_completion", leaf)
    runner = _make_runner({Platform.API_SERVER: ApiServerLikeAdapter()})

    asyncio.run(_run_one_notifier_tick(monkeypatch, runner))
    assert [w[:2] for w in wakes] == [("origin-session", "diagnostic")] * 2  # one dedicated wake per park, in order
    assert all("twice in a row" in w[2] and tid in w[2] for w in wakes)
    first, _second = (ev.id for ev in _unseen_terminal_events(tid, "api_server", "origin-session"))  # rewound: both unseen
    assert {key[-1] for key in runner._kanban_wake_accepted} == {first}  # only the first park's own event
    assert runner._kanban_sub_fail_counts == {}  # a refused admission is not a failed destination

    runner._running = True
    asyncio.run(_run_one_notifier_tick(monkeypatch, runner))
    assert len(wakes) == 3  # the retry wakes only the refused park; the accepted one is never replayed
    assert not runner._kanban_wake_accepted
    assert _unseen_terminal_events(tid, "api_server", "origin-session") == []



def test_apiserver_wake_failures_are_counted_per_board(tmp_path, monkeypatch):
    """The same subscription identity on two boards keeps two failure budgets: sub-limit failures never combine, one
    board's success never clears the other's count, and the limit drops only the board that reached it. Production
    ``deliver_wake`` -> in-process leaf transport (no server, no send)."""
    from gateway.kanban_watchers_notifier import MAX_SEND_FAILURES

    monkeypatch.setattr(kb, "_new_task_id", lambda: "t_sameid01")  # matching subscription identity on both boards
    for slug in ("alpha", "beta"):
        kb.create_board(slug)
        conn = kbc.connect(board=slug)
        try:
            tid = kb.create_task(conn, title=f"{slug} task", assignee="worker", session_id="worker-session")
            kbn.add_notify_sub(conn, task_id=tid, platform="api_server", chat_id="origin-session", delivery_mode="wake")
            kb.complete_task(conn, tid, summary="done")
        finally:
            conn.close()

    failing = {"alpha", "beta"}

    async def leaf(adapter, *, text, session_id, notification_category="result", profile=None):
        if any(f"{slug} task" in text for slug in failing):
            raise RuntimeError("simulated transport failure")

    import gateway.wake as wake_mod

    monkeypatch.setattr(wake_mod, "_self_post_chat_completion", leaf)
    runner = _make_runner({Platform.API_SERVER: ApiServerLikeAdapter()})

    def subscribed(slug):
        conn = kbc.connect(board=slug)
        try:
            return len(kbn.list_notify_subs(conn, tid))
        finally:
            conn.close()

    def tick():
        runner._running = True
        asyncio.run(_run_one_notifier_tick(monkeypatch, runner))

    for _ in range(MAX_SEND_FAILURES - 1):  # together 2 * (limit - 1) failures: a shared budget would drop both
        tick()
    assert sorted(runner._kanban_sub_fail_counts.values()) == [MAX_SEND_FAILURES - 1] * 2
    assert subscribed("alpha") == subscribed("beta") == 1

    failing.discard("alpha")  # alpha now succeeds and must not clear beta's count; beta's own limit drops only beta
    tick()
    assert subscribed("alpha") == 1 and subscribed("beta") == 0
    assert runner._kanban_sub_fail_counts == {}
