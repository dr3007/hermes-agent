"""Take Over on a provider's screen carries its window, and the gateway's watcher ends one nobody came back to."""

from __future__ import annotations

import json
import os
import time

import pytest

from bots.desktop import lease, screen_registry
from tests.bot_desktop_lease import reset_lease
from tests.bots.desktop.test_bot_desktop_screen_provider import FakeScreen, _register


@pytest.fixture
def homes(tmp_path, monkeypatch):
    out = []
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        out.append((tmp_path / name).resolve())
    monkeypatch.setenv("HERMES_HOME", str(out[0]))
    monkeypatch.setenv("HERMES_GATEWAY_LOCK_DIR", str(tmp_path / "locks"))
    screen_registry._reset_for_tests()  # type: ignore[attr-defined]
    reset_lease()
    yield out
    reset_lease()
    screen_registry._reset_for_tests()  # type: ignore[attr-defined]


def _call(method, **params):
    from tui_gateway import server
    return server.handle_request({"jsonrpc": "2.0", "id": 1, "method": method, "params": params})


def _gone(home, seconds):
    path = lease.lease_path(str(home))
    then = time.time() - seconds
    path.write_text(json.dumps({**json.loads(path.read_text()), "since": then}))
    os.utime(path.with_name("viewer-seen"), (then, then))
    note = path.with_name("viewer-gone")  # an earlier check already found nobody there
    note.write_text(repr(time.monotonic() - 30))
    os.utime(note, (time.time() - 30,) * 2)


def _watch(server, monkeypatch, homes):
    events = []
    monkeypatch.setattr(server, "_broadcast_global_event", lambda ev, payload=None: events.append((ev, payload)))
    monkeypatch.setattr(server, "_hermes_home", str(homes[0]))
    monkeypatch.setattr(server, "_served_profile_homes", list(homes[1:]))
    monkeypatch.setattr(server, "_last_idle_check", float("-inf"))
    return events


def test_take_over_records_the_window_and_the_viewer_but_never_tells_clients(homes):
    fake = FakeScreen(serves=(str(homes[0]),), running=True, sid="host")
    handle = _register(fake)
    try:
        viewer = _call("display.observe")["result"]["viewer_id"]
        result = _call("display.lease.acquire", viewer_id=viewer)["result"]
        assert result["lease"]["holder"] == "human" and "abandon_after" not in result["lease"]
        assert "abandon_after" not in _call("display.status")["result"]["lease"]
        assert lease.get().abandon_after == 7200.0
        assert lease.lease_path().with_name("viewer-seen").exists()
    finally:
        handle.dispose()


def test_take_over_of_core_s_own_screen_records_neither(homes, monkeypatch):
    from bots.desktop import runtime
    monkeypatch.setattr(runtime, "screen_available", lambda: True)
    viewer = _call("display.observe")["result"]["viewer_id"]
    assert _call("display.lease.acquire", viewer_id=viewer)["result"]["lease"]["holder"] == "human"
    assert lease.get().abandon_after is None
    assert not lease.lease_path().with_name("viewer-seen").exists()


def test_the_watcher_hands_back_an_abandoned_takeover_and_tells_every_profile_on_the_screen(homes, monkeypatch):
    from hermes_constants import hermes_home_key
    from tui_gateway import server
    for home in homes:
        lease.bind_screen("mac", "host", profile_key=str(home))
    lease.viewer_seen(str(homes[0]))
    lease.acquire("phone", profile_key=str(homes[0]), abandon_after=600.0)
    events = _watch(server, monkeypatch, homes)
    for home in homes:
        server._lease_epochs.pop(hermes_home_key(home), None)
    server._poll_lease_files()  # seed

    server._poll_idle_screens()
    assert lease.human_holds(str(homes[0])), "a takeover inside its window was released"

    _gone(homes[0], 700)
    monkeypatch.setattr(server, "_last_idle_check", float("-inf"))
    server._poll_idle_screens()
    server._poll_lease_files()

    told = {p["profile_key"]: p["lease"]["holder"] for ev, p in events if ev == "display.lease"}
    assert told == {hermes_home_key(home): "agent" for home in homes}


def test_one_profile_that_cannot_be_checked_does_not_keep_the_others_paused(homes, monkeypatch):
    from bots.desktop import runtime
    from hermes_constants import get_hermes_home
    from tui_gateway import server
    lease.bind_screen("mac", "mac:vm", profile_key=str(homes[1]))
    lease.viewer_seen(str(homes[1]))
    lease.acquire("phone", profile_key=str(homes[1]), abandon_after=600.0)
    _gone(homes[1], 700)
    _watch(server, monkeypatch, homes)

    def stop_if_idle(launcher=None):
        if get_hermes_home() == homes[0]:
            raise OSError(5, "Input/output error")
        return False

    monkeypatch.setattr(runtime, "stop_if_idle", stop_if_idle)
    server._poll_idle_screens()
    assert not lease.human_holds(str(homes[1]))
