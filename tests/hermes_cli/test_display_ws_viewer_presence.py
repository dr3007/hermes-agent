"""An attached viewer of a provider's screen counts as present even when the picture never changes; one that
stopped taking the picture (a frozen phone behind a proxy that keeps the socket open) does not."""

from __future__ import annotations

import asyncio
import os
import tempfile
import time

import pytest

from bots.desktop import lease
from hermes_cli.web_routers import display


class _Viewer:
    """Stays attached until ``leave`` is set; ``frozen`` never finishes taking a frame."""

    def __init__(self, *, frozen=False):
        self.leave, self.frozen, self.sending = asyncio.Event(), frozen, asyncio.Event()

    async def receive(self):
        await self.leave.wait()
        return {"type": "websocket.disconnect", "code": 1006}

    async def send_bytes(self, data):
        self.sending.set()
        if self.frozen:
            await asyncio.Event().wait()

    async def close(self, code=1000, reason=""):
        pass


@pytest.fixture
def home(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_GATEWAY_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.setattr(display, "_EVICTION_POLL_S", 0.02)
    monkeypatch.setattr(display, "_ACTIVITY_STAMP_S", 0.2)
    with tempfile.TemporaryDirectory() as short:  # AF_UNIX paths are limited to ~104 bytes on macOS
        yield os.path.realpath(short)


async def _attached(home, viewer, during, *, frame=b""):
    async def screen(reader, writer):
        if frame:
            writer.write(frame)
            await writer.drain()
        await reader.read()
        writer.close()

    os.makedirs(os.path.join(home, "bot-desktop"), exist_ok=True)
    server = await asyncio.start_unix_server(screen, path=os.path.join(home, "bot-desktop", "rfb.sock"))
    bridge = asyncio.create_task(display._bridge(viewer, {"hermes_home": home, "viewer_id": "phone"}))
    try:
        return await during()
    finally:
        viewer.leave.set()
        await asyncio.wait_for(bridge, 10)
        server.close()


def _last_seen(home) -> float:
    try:
        return lease.lease_path(home).with_name("viewer-seen").stat().st_mtime
    except FileNotFoundError:
        return 0.0


async def _seen_since(home, moment, timeout) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _last_seen(home) >= moment:
            return True
        await asyncio.sleep(0.02)
    return False


def _forget(home):
    os.utime(lease.lease_path(home).with_name("viewer-seen"), (1.0, 1.0))


@pytest.mark.parametrize("frame", [b"", b"x"], ids=["no picture yet", "one picture, then still"])
def test_a_viewer_of_a_still_picture_keeps_being_seen(home, frame):
    lease.bind_screen("mac", "mac:vm", profile_key=home)

    async def run():
        async def during():
            for _ in range(4):  # well past the interval after which a stuck viewer stops counting
                assert await _seen_since(home, 2.0, 5), "no new frame arrived, so the attached viewer was forgotten"
                _forget(home)
        await _attached(home, _Viewer(), during, frame=frame)
    asyncio.run(run())


def test_a_viewer_that_stopped_taking_the_picture_is_not_seen(home):
    lease.bind_screen("mac", "mac:vm", profile_key=home)

    async def run():
        viewer = _Viewer(frozen=True)

        async def during():
            await asyncio.wait_for(viewer.sending.wait(), 5)
            assert await _seen_since(home, 2.0, 5), "attaching was not recorded"
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                _forget(home)
                if not await _seen_since(home, 2.0, 1):  # an attached viewer is seen again within 0.2 s
                    return True
            return False
        return await _attached(home, viewer, during, frame=b"x")
    assert asyncio.run(run()), "a viewer that takes no frames still counted as present"


class _TypingViewer(_Viewer):
    """Takes no frames (a slow link), but its input keeps arriving."""

    def __init__(self):
        super().__init__(frozen=True)
        self.first = b"RFB 003.008\n" + b"\x01" + b"\x01"  # version, security type None, ClientInit

    async def receive(self):
        if self.first:
            data, self.first = self.first, b""
            return {"type": "websocket.receive", "bytes": data}
        try:
            await asyncio.wait_for(self.leave.wait(), 0.05)
        except TimeoutError:
            return {"type": "websocket.receive", "bytes": b"\x05" + b"\x00" * 5}  # PointerEvent
        return {"type": "websocket.disconnect", "code": 1006}


def test_a_viewer_who_is_typing_is_seen_even_when_frames_are_stuck(home):
    lease.bind_screen("mac", "mac:vm", profile_key=home)

    async def run():
        viewer = _TypingViewer()

        async def during():
            await asyncio.wait_for(viewer.sending.wait(), 5)
            for _ in range(4):  # well past the interval after which a silent one stops counting
                assert await _seen_since(home, 2.0, 5), "input arrived, but the viewer was forgotten"
                _forget(home)
            return True
        return await _attached(home, viewer, during, frame=b"x")
    assert asyncio.run(run())


def test_a_viewer_is_seen_at_once_after_the_machine_slept(home, monkeypatch):
    """The loop's clock stops while a Mac sleeps, the stamp's age does not: throttling on the loop's clock
    left an attached viewer looking absent for up to a minute after waking."""
    monkeypatch.setattr(display, "_ACTIVITY_STAMP_S", 60.0)
    lease.bind_screen("mac", "mac:vm", profile_key=home)
    slept = [0.0]
    real = time.time
    monkeypatch.setattr(display.time, "time", lambda: real() + slept[0])

    async def run():
        async def during():
            assert await _seen_since(home, 2.0, 5), "attaching was not recorded"
            _forget(home)
            slept[0] = 3600.0
            return await _seen_since(home, 2.0, 5)
        return await _attached(home, _Viewer(), during)
    assert asyncio.run(run())


def test_a_viewer_of_core_s_own_screen_leaves_no_presence_file(home):
    async def run():
        async def during():
            return await _seen_since(home, 2.0, 0.5)
        return await _attached(home, _Viewer(), during)
    assert asyncio.run(run()) is False
