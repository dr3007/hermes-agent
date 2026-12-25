"""A takeover of a plugin's screen whose viewer dropped and never came back returns to the agent.

Core's idle stop judges core's own screen only, so without this rule one lost phone connection pauses every
agent on a shared screen until a person takes over and hands back. Control is all that is released: the
screen belongs to the plugin and is never stopped here.
"""

from __future__ import annotations

import json
import os
import threading
import time

import pytest

from bots.desktop import lease, runtime, screen_registry
from tests.bots.desktop.test_bot_desktop_screen_provider import FakeScreen, _register

WINDOW = 600.0


@pytest.fixture
def profiles(tmp_path, monkeypatch):
    """Two profile homes; ``a`` is the active one. Shared leases live under the test's own folder."""
    homes = []
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        homes.append(str((tmp_path / name).resolve()))
    monkeypatch.setenv("HERMES_HOME", homes[0])
    monkeypatch.setenv("HERMES_GATEWAY_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.setattr(runtime, "published_env", dict)  # no screen of core's own: the agent drives the host
    screen_registry._reset_for_tests()  # type: ignore[attr-defined]
    yield homes
    screen_registry._reset_for_tests()  # type: ignore[attr-defined]


def _take_over(home, *, viewer="phone", window=WINDOW):
    """What ``display.lease.acquire`` does for a viewer of a provider's screen."""
    lease.viewer_seen(home)
    return lease.acquire(viewer, profile_key=home, abandon_after=window)


def _seen_file(home):
    return lease.lease_path(home).with_name("viewer-seen")


def _noted_gone(home, seconds_ago, *, awake=None):
    """An earlier check found the viewer gone ``seconds_ago``; None = no check has. The machine was awake for
    ``awake`` of those seconds (all of them unless given)."""
    note = lease.lease_path(home).with_name("viewer-gone")
    if seconds_ago is None:
        note.unlink(missing_ok=True)
        return
    note.write_text(repr(time.monotonic() - (seconds_ago if awake is None else awake)))
    os.utime(note, (time.time() - seconds_ago,) * 2)


def _age(home, seconds, *, seen=None, noted=30.0):
    """The takeover happened ``seconds`` ago, a viewer was last attached ``seen`` seconds ago, and a check
    ``noted`` seconds ago already found nobody there."""
    _noted_gone(home, noted)
    path, now = lease.lease_path(home), time.time()
    data = json.loads(path.read_text())
    data["since"] = now - seconds
    path.write_text(json.dumps(data))
    last = now - (seconds if seen is None else seen)
    os.utime(_seen_file(home), (last, last))


def _active(monkeypatch, home):
    monkeypatch.setenv("HERMES_HOME", home)


@pytest.mark.parametrize("asks", ["the profile taken over", "another profile on the screen"])
def test_an_agent_is_admitted_once_the_viewer_has_been_gone_past_the_window(profiles, monkeypatch, asks):
    a, b = profiles
    lease.bind_screen("mac", lease.HOST_SCREEN, profile_key=a)
    taken = _take_over(a)
    _age(a, WINDOW + 5)
    if asks == "another profile on the screen":
        _active(monkeypatch, b)  # no provider and no binding: only its use of the host screen pauses it

    assert runtime.agent_admission().epoch

    after = lease.get(a)
    assert (after.holder, after.viewer_id, after.epoch) == (lease.AGENT, None, taken.epoch + 1)


@pytest.mark.parametrize(("took_over", "last_seen"), [(WINDOW - 60, None), (WINDOW * 50, 90.0)],
                         ids=["gone but inside the window", "long takeover, viewer attached"])
def test_a_person_who_may_still_be_there_keeps_control(profiles, took_over, last_seen):
    a, _ = profiles
    lease.bind_screen("mac", lease.HOST_SCREEN, profile_key=a)
    _take_over(a)
    _age(a, took_over, seen=last_seen)
    with pytest.raises(lease.HumanHasControl):
        runtime.agent_admission()
    assert lease.human_holds(a)


def test_a_viewer_opened_from_another_profile_on_the_screen_counts_as_present(profiles):
    a, b = profiles
    for home in (a, b):
        lease.bind_screen("mac", "mac:vm", profile_key=home)
    _take_over(a)
    _age(a, WINDOW * 3)
    lease.viewer_seen(b)
    assert lease.release_abandoned(a, drives_host=False) is False
    assert lease.human_holds(a) and lease.human_holds(b)


@pytest.mark.parametrize("window", [None, 0, 0.0, float("nan"), "600", True])
def test_a_takeover_without_a_usable_window_is_never_released(profiles, window):
    """No window: the setting is off, or the takeover was not made through a viewer (CLI, an older process),
    so a missing viewer says nothing about the person."""
    a, _ = profiles
    lease.bind_screen("mac", "mac:vm", profile_key=a)
    _take_over(a, window=window)
    _age(a, 10 ** 7)
    assert lease.release_abandoned(a, drives_host=False) is False
    assert lease.human_holds(a)


@pytest.mark.parametrize("damage", ["corrupt lease", "no record of a viewer", "unreadable binding"])
def test_what_cannot_be_judged_stays_with_the_human(profiles, damage):
    a, _ = profiles
    lease.bind_screen("mac", "mac:vm", profile_key=a)
    _take_over(a)
    _age(a, WINDOW * 3)
    if damage == "corrupt lease":
        lease.lease_path(a).write_text("{not json")
    elif damage == "no record of a viewer":
        _seen_file(a).unlink()
    else:
        lease._binding_path(a).write_text("{not json")
    assert lease.release_abandoned(a, drives_host=False) is False
    with pytest.raises(lease.HumanHasControl):
        runtime.agent_admission()


@pytest.mark.parametrize("meanwhile", ["another viewer takes over", "the viewer comes back"])
def test_the_decision_is_taken_again_under_the_lock(profiles, monkeypatch, meanwhile):
    a, _ = profiles
    lease.bind_screen("mac", "mac:vm", profile_key=a)
    _take_over(a)
    _age(a, WINDOW * 3)
    real, raced = lease._locked, []

    def locked(path):
        if not raced:
            raced.append(path)
            if meanwhile == "the viewer comes back":
                lease.viewer_seen(a)
            else:
                _take_over(a, viewer="laptop")
        return real(path)

    monkeypatch.setattr(lease, "_locked", locked)
    assert lease.release_abandoned(a, drives_host=False) is False
    assert raced, "the lock was never taken, so nothing was re-judged"
    expected = "phone" if meanwhile == "the viewer comes back" else "laptop"
    assert lease.get(a).viewer_id == expected


@pytest.mark.parametrize("noted", [None, 2.0, WINDOW * 4, -3600.0],
                         ids=["first check", "checked just now", "note older than the viewer", "clock set back"])
def test_one_check_alone_never_releases(profiles, noted):
    """Just after the machine wakes, an attached viewer's last stamp is as old as the sleep. The first check
    only notes that nobody is there; the viewer has until a later one to be seen."""
    a, _ = profiles
    lease.bind_screen("mac", "mac:vm", profile_key=a)
    _take_over(a)
    _age(a, WINDOW * 3, noted=noted)
    with pytest.raises(lease.HumanHasControl):
        runtime.agent_admission()
    assert lease.human_holds(a)
    # The refusing check left a usable note, so a later one can release.
    note = lease.lease_path(a).with_name("viewer-gone")
    assert abs(time.time() - note.stat().st_mtime) < 60
    _noted_gone(a, 30.0)
    assert runtime.agent_admission().epoch


@pytest.mark.parametrize("awake", [2.0, -3600.0], ids=["asleep since the first check", "restarted since"])
def test_time_the_machine_was_not_running_does_not_confirm(profiles, awake):
    """First check in a brief wake, hours of sleep, then a check before an attached viewer can be seen again."""
    a, _ = profiles
    lease.bind_screen("mac", "mac:vm", profile_key=a)
    _take_over(a)
    _age(a, WINDOW * 60)
    _noted_gone(a, WINDOW * 50, awake=awake)
    assert lease.release_abandoned(a, drives_host=False) is False
    assert lease.human_holds(a)
    # A note from before a restart is replaced: its clock reading may be hours ahead of this one.
    assert float(lease.lease_path(a).with_name("viewer-gone").read_text()) <= time.monotonic()


def test_an_unreadable_note_is_written_again(profiles):
    a, _ = profiles
    lease.bind_screen("mac", "mac:vm", profile_key=a)
    _take_over(a)
    _age(a, WINDOW * 3)
    lease.lease_path(a).with_name("viewer-gone").write_text("")
    assert lease.release_abandoned(a, drives_host=False) is False
    assert float(lease.lease_path(a).with_name("viewer-gone").read_text()) <= time.monotonic()


def test_a_release_tells_the_listeners_in_this_process(profiles):
    """An open viewer's input gate closes on this call, not on the next file poll."""
    a, _ = profiles
    lease.bind_screen("mac", "mac:vm", profile_key=a)
    _take_over(a)
    _age(a, WINDOW * 3)
    told = []
    unsubscribe = lease.on_change(lambda key, record: told.append((key, record.holder)))
    try:
        assert lease.release_abandoned(a, drives_host=False) is True
    finally:
        unsubscribe()
    assert told == [(a, lease.AGENT)]


@pytest.mark.parametrize("held", [False, True], ids=["agent in control", "taken over on core's own screen"])
def test_checking_a_profile_without_a_provider_writes_nothing(profiles, tmp_path, held):
    a, _ = profiles
    if held:
        lease.acquire("phone", profile_key=a)
    before = sorted(str(p) for p in tmp_path.rglob("*"))
    assert lease.release_abandoned(a, drives_host=True) is False
    assert sorted(str(p) for p in tmp_path.rglob("*")) == before
    assert lease.human_holds(a) is held


def test_a_viewer_seen_after_the_first_check_keeps_control(profiles):
    a, _ = profiles
    lease.bind_screen("mac", "mac:vm", profile_key=a)
    _take_over(a)
    _age(a, WINDOW * 3, noted=None)
    assert lease.release_abandoned(a, drives_host=False) is False
    lease.viewer_seen(a)
    _noted_gone(a, 30.0)
    assert lease.release_abandoned(a, drives_host=False) is False
    assert lease.human_holds(a)


def test_a_viewer_cannot_be_recorded_between_the_decision_and_the_release(profiles, monkeypatch):
    a, _ = profiles
    lease.bind_screen("mac", "mac:vm", profile_key=a)
    _take_over(a)
    _age(a, WINDOW * 3)
    before = _seen_file(a).stat().st_mtime
    real, arriving, during = lease._to_agent, [], []

    def to_agent(record):
        arriving.append(threading.Thread(target=lease.viewer_seen, args=(a,)))
        arriving[0].start()
        arriving[0].join(0.5)
        during.append(_seen_file(a).stat().st_mtime)
        real(record)

    monkeypatch.setattr(lease, "_to_agent", to_agent)
    assert lease.release_abandoned(a, drives_host=False) is True
    arriving[0].join(5)
    assert during == [before], "a viewer was recorded as present and then lost control anyway"
    assert _seen_file(a).stat().st_mtime > before


def test_only_the_abandoned_screen_is_released(profiles):
    a, b = profiles
    lease.bind_screen("mac", "mac:one", profile_key=a)
    lease.bind_screen("mac", "mac:two", profile_key=b)
    for home in (a, b):
        _take_over(home)
        _age(home, WINDOW * 3)
    assert lease.release_abandoned(a, drives_host=False) is True
    assert not lease.human_holds(a) and lease.human_holds(b)


def test_a_provider_screen_private_to_the_profile_is_released_too(profiles):
    a, _ = profiles
    lease.bind_screen("mac", None, profile_key=a)
    _take_over(a)
    _age(a, WINDOW * 3)
    assert runtime.agent_admission().epoch


def test_a_lease_that_cannot_be_written_keeps_refusing(profiles, monkeypatch):
    a, _ = profiles
    lease.bind_screen("mac", "mac:vm", profile_key=a)
    _take_over(a)
    _age(a, WINDOW * 3)

    def full_disk(*_):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(lease, "_write", full_disk)
    with pytest.raises(lease.HumanHasControl):
        runtime.agent_admission()


def test_moving_a_private_takeover_to_a_shared_screen_keeps_its_window_and_starts_it_again(profiles):
    a, _ = profiles
    lease.bind_screen("mac", None, profile_key=a)
    _take_over(a)
    _age(a, WINDOW * 3)
    lease.bind_screen("mac", "mac:vm", profile_key=a)
    assert lease.release_abandoned(a, drives_host=False) is False, "nobody has judged the new screen yet"
    _age(a, WINDOW * 3)
    assert lease.release_abandoned(a, drives_host=False) is True


def test_releasing_never_stops_or_starts_the_plugins_screen(profiles):
    a, _ = profiles
    fake = FakeScreen(serves=(a,), running=True, sid="host")
    handle = _register(fake)
    try:
        assert runtime.screen_provider() is not None
        _take_over(a)
        _age(a, WINDOW * 3)
        assert runtime.agent_admission().epoch
        assert fake.running and not {c[0] for c in fake.calls} & {"start", "stop"}
    finally:
        handle.dispose()


def test_a_hand_back_forgets_the_window(profiles):
    a, _ = profiles
    lease.bind_screen("mac", "mac:vm", profile_key=a)
    _take_over(a)
    assert lease.release("phone", profile_key=a).abandon_after is None
    lease.acquire("cli", profile_key=a)  # no viewer: must not inherit the last takeover's window
    assert lease.get(a).abandon_after is None


def test_clients_never_see_the_window(profiles):
    a, _ = profiles
    lease.bind_screen("mac", "mac:vm", profile_key=a)
    assert "abandon_after" not in lease.public_view(_take_over(a))


def test_an_unbound_profile_records_no_viewer(profiles):
    """Core's own screen has its ``activity`` stamp; nothing new is written for it."""
    a, _ = profiles
    lease.viewer_seen(a)
    assert not _seen_file(a).exists()


@pytest.mark.parametrize(("minutes", "expected"), [(30, 7200.0), (0.1, 600.0), (0, None), (float("inf"), None)])
def test_the_window_follows_the_idle_setting(profiles, monkeypatch, minutes, expected):
    from hermes_cli import config

    monkeypatch.setattr(config, "load_config_readonly", lambda: {"bot_desktop": {"idle_stop_minutes": minutes}})
    assert runtime.takeover_abandoned_after() is None, "core's own screen: its idle stop judges the takeover"
    lease.bind_screen("mac", "mac:vm")
    assert runtime.takeover_abandoned_after() == expected
