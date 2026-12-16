"""Drive only the update harness's disposable installed Kanban board."""
import asyncio
import json
import os
from pathlib import Path
import sys

RESULT_STREAM = sys.stdout

def validate_launcher(root_arg, update_root_arg):
    if os.environ.get("HERMES_DELEGATED_CHILD_CONTEXT") or any(k.startswith("HERMES_KANBAN_") for k in os.environ):
        raise PermissionError("refusing delegated authority or Kanban overrides")

    root = Path(root_arg)
    update_root = Path(update_root_arg)
    home = root / "home"
    hermes_home = home / ".hermes"
    checkout = hermes_home / "hermes-agent"
    runner_temp = os.environ.get("RUNNER_TEMP")
    runner_root = runner_temp and update_root == Path(runner_temp).resolve(strict=True) / "hdu"
    if (not root.is_absolute() or not update_root.is_absolute() or root != update_root / "sb"
            or not (update_root.name.startswith("hdu-e2e") or runner_root)
            or root.resolve(strict=True) != root or update_root.resolve(strict=True) != update_root
            or home.resolve(strict=True) != home or hermes_home.resolve(strict=True) != hermes_home
            or checkout.resolve(strict=True) != checkout
            or Path(os.environ["HOME"]) != home or Path(os.environ["HERMES_HOME"]) != hermes_home
            or Path.cwd().resolve(strict=True) != checkout):
        raise RuntimeError("refusing a non-isolated install")
    return home, hermes_home


def main():
    home, hermes_home = validate_launcher(sys.argv[1], sys.argv[2])

    from hermes_cli import kanban_db as kb

    # Resolve the actual board, including persisted board selection and symlink escapes,
    # before init_db, connect, persistence, or notifier work.
    expected_db = hermes_home / "kanban.db"
    if (kb.kanban_db_path().resolve() != expected_db or kb.kanban_db_path(kb.DEFAULT_BOARD).resolve() != expected_db
            or expected_db.resolve() != expected_db
            or (home / "state.db").resolve() != home / "state.db"):
        raise RuntimeError("resolved database escapes the isolated default board")

    from pytest import MonkeyPatch
    from gateway import kanban_watchers_notifier
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_notify as notify
    from persistence_assembly import open_persistence, profile_scope
    from tests.gateway.test_kanban_notifier import RecordingAdapter, _make_runner, _run_one_notifier_tick
    from tests.hermes_cli.test_kanban_managed_worker_loss import _Board
    from tests.hermes_cli.test_kanban_startup_retry import _attempt, _signals, _status

    def notifier_tick(patch, adapter):
        with patch.context() as notifier_patch:
            # The real collector and delivery run, but only on the validated fixture board.
            notifier_patch.setattr(kanban_watchers_notifier, "_list_boards", lambda _: [{"slug": kb.DEFAULT_BOARD}])
            asyncio.run(_run_one_notifier_tick(notifier_patch, _make_runner(adapter)))

    action = sys.argv[3]
    if action not in {"seed", "inspect", "tick", "attempt"}:
        raise ValueError("unknown fixture action")
    os.environ["HERMES_KANBAN_CRASH_GRACE_SECONDS"] = "0"
    kb.init_db()
    conn = kbc.connect()
    patch = MonkeyPatch()
    try:
        with open_persistence(profile_scope(home=home), eager=True) as store:
            board = _Board(conn, home / "state.db", store)
            if action == "seed":
                tid = kb.create_task(conn, title="Recovery keyboard task", assignee="fan")
                notify.add_notify_sub(conn, task_id=tid, platform="telegram", chat_id="synthetic")
                _attempt(board, patch, tid)
                assert _status(board, tid) == "ready" and not _signals(board, tid)
                adapter = RecordingAdapter()
                notifier_tick(patch, adapter)
                assert not adapter.sent
                _attempt(board, patch, tid)
                assert _status(board, tid) == "blocked" and len(_signals(board, tid)) == 1
            else:
                tid = sys.argv[4]
                row = conn.execute("SELECT title FROM tasks WHERE id=?", (tid,)).fetchone()
                assert row and row[0] == "Recovery keyboard task"
                if action == "tick":
                    assert any(event.kind == "status" and event.payload == {
                        "status": "todo", "requested_status": "todo", "previous_status": "blocked",
                    } for event in kb.list_events(conn, tid))
                    board.tick()
                elif action == "attempt":
                    _attempt(board, patch, tid)
            adapter = RecordingAdapter()
            if action != "inspect":
                notifier_tick(patch, adapter)
            print(json.dumps({"id": tid, "status": _status(board, tid), "parks": len(_signals(board, tid)),
                              "recovered": any(event.kind == "status" and event.payload == {
                                  "status": "todo", "requested_status": "todo", "previous_status": "blocked",
                              } for event in kb.list_events(conn, tid)),
                              "notifications": [item["text"] for item in adapter.sent],
                              "runs": conn.execute("SELECT count(*) FROM task_runs WHERE task_id=?", (tid,)).fetchone()[0]}),
                  file=RESULT_STREAM)
    finally:
        patch.undo()
        conn.close()


if __name__ == "__main__":
    main()
