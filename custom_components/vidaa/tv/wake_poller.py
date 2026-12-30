"""Power-state reconciler for VIDAA Smart TV.

The TV's power button toggles native art mode (wallpaper) silently: it
publishes nothing to the VIDAA MQTT broker on either the enter or the wake,
so the integration's state goes stale after a real power-button press. Deep
standby (timeout / long-press) does publish an off event, but the art-mode
toggle does not.

While the client is connected, this poller SSHes to the TV and reads three
ground-truth nodes, then reconciles the integration's power state to the
TV's true state through the normal state dispatch path:

  - /sys/class/leds/mtk-tv:breath-led/brightness  (0 = deep standby)
  - /var/local/current_source_app                  (foreground source/app id)
  - /var/local/current_source_app_old              (previous source/app id)

Inference (LED up):
  - src == old            -> awake (foreground == current source)      -> ON
  - src != old, src matches the integration's current_source_id
                          -> awake on a source the TV already reported -> ON
  - src != old, no match  -> art mode holding the underlying source    -> OFF
LED down (0) -> deep standby -> OFF.

Known limitation: entering art mode *from* a hardware source whose id equals
the held underlying source (e.g. watching HDMI3 then pressing power) leaves
src == old, so it reads ON instead of OFF. The launcher-centric cycle
(launcher <-> art mode) is handled correctly.

It also reconciles the *source*: pressing home is silent on the broker, so
current_source goes stale at the last hardware input. When the TV is awake
sitting on the launcher (src == old == the launcher id), the poller pushes a
synthetic sourceswitch event naming the launcher so the media player reports
the true foreground instead of the stale input.
"""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..client import VidaaClient

_LOGGER = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_SSH_KEY_PATH",
    "DEFAULT_WAKE_POLL_INTERVAL",
    "async_run_wake_poller",
]

DEFAULT_WAKE_POLL_INTERVAL = 5.0
DEFAULT_SSH_KEY_PATH = "/config/.ssh/tv_root_ed25519"
# The TV's internal launcher/home source id (stable for this firmware). The
# launcher is not a listed input, so it can only be recognised by this id.
LAUNCHER_SOURCE_ID = "206"
LAUNCHER_SOURCE_NAME = "Home Launcher"
_SOURCE_CMD = (
    "cat /sys/class/leds/mtk-tv:breath-led/brightness "
    "/var/local/current_source_app /var/local/current_source_app_old"
)


async def _read_tv_nodes(client: "VidaaClient", key_path: str) -> tuple[int | None, str | None, str | None]:
    """Return (led_brightness, source_app, source_app_old) read from the TV over SSH."""
    proc = await asyncio.create_subprocess_exec(
        "ssh",
        "-p",
        "8008",
        "-i",
        key_path,
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "ConnectTimeout=5",
        "-o",
        "BatchMode=yes",
        f"root@{client.ip}",
        _SOURCE_CMD,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"ssh failed rc={proc.returncode}: {stderr.decode(errors='ignore').strip()}")
    tokens = stdout.decode(errors="ignore").split()
    led: int | None = None
    source: str | None = None
    old: str | None = None
    for token in tokens:
        if led is None and token.isdigit():
            led = int(token)
        elif source is None and token:
            source = token
        elif old is None and token:
            old = token
    return led, source, old


def _norm_id(value: object) -> str:
    """Normalise a source id: 'main:1672' -> '1672'."""
    text = str(value)
    return text.split(":", 1)[1] if ":" in text else text


def _known_source(client: "VidaaClient", source: str | None) -> bool:
    """True when the integration already reports this source id as current.

    After a real source switch the TV publishes a sourceswitch event, so
    client.current_source_id matches the held source and the user is awake on
    it — not in art mode.
    """
    if not source:
        return False
    current_id = getattr(client, "current_source_id", None)
    if not current_id:
        return False
    return _norm_id(current_id) == _norm_id(source)


def _infer_true_on(client: "VidaaClient", led: int | None, source: str | None, old: str | None) -> bool | None:
    """Infer whether the TV is truly on; None when the nodes are unreadable."""
    if led == 0:
        return False  # deep standby
    if led is None and source is None:
        return None
    if source and old and source == old:
        return True  # awake: foreground == current source
    if source:
        if _known_source(client, source):
            return True  # awake on a source the integration already knows
        return False  # art mode holding the underlying source
    return None


def _prepare_key(key_path: str) -> str:
    """Return a path to a 0600 copy of the key ssh will accept.

    The HA config mount ignores chmod, so the on-disk key reads as too-open
    (0744) to ssh even though it is 0755 elsewhere. mkstemp creates the temp
    copy 0600 by definition; fall back to the original path on any error.
    """
    try:
        with open(key_path, "rb") as fh:
            data = fh.read()
        fd, tmp = tempfile.mkstemp(prefix="vidaa_tv_key_")
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        return tmp
    except Exception as err:  # noqa: BLE001
        _LOGGER.debug("key prep failed (%s); using %s", err, key_path)
        return key_path


async def async_run_wake_poller(
    client: "VidaaClient",
    interval: float = DEFAULT_WAKE_POLL_INTERVAL,
    key_path: str = DEFAULT_SSH_KEY_PATH,
) -> None:
    """Reconcile the integration's power state to the TV's true state."""
    logged_missing_binary = False
    work_key = _prepare_key(key_path)
    _LOGGER.debug("wake poller starting (interval=%.0fs, key=%s)", interval, work_key)
    try:
        while True:
            await asyncio.sleep(interval)
            try:
                connected = bool(getattr(client, "connected", False))
                is_on = bool(getattr(client, "is_on", False))
            except Exception:  # noqa: BLE001 - client may be mid-teardown
                continue
            if not connected:
                continue
            try:
                led, source, old = await _read_tv_nodes(client, work_key)
            except FileNotFoundError:
                if not logged_missing_binary:
                    _LOGGER.warning("ssh binary not found in HA container; wake poller disabled")
                    logged_missing_binary = True
                return
            except Exception as err:  # noqa: BLE001 - TV asleep / network down is normal
                _LOGGER.debug("wake poller read failed: %s", err)
                continue
            # Source reconciliation: pressing home is silent on the MQTT
            # broker, so current_source goes stale at the last hardware input.
            # When the TV is awake sitting on the launcher (src == old == the
            # launcher id), push the launcher back into the integration so the
            # media player stops showing the stale input.
            if (
                led != 0
                and source
                and old
                and source == old
                and _norm_id(source) == LAUNCHER_SOURCE_ID
                and getattr(client, "current_source", None) != LAUNCHER_SOURCE_NAME
            ):
                try:
                    client._dispatch_state_update(
                        {"statetype": "sourceswitch", "sourcename": LAUNCHER_SOURCE_NAME}
                    )
                    _LOGGER.info(
                        "wake poller: reconciling source -> %s (TV awake on launcher, src=%s)",
                        LAUNCHER_SOURCE_NAME,
                        source,
                    )
                except Exception as err:  # noqa: BLE001
                    _LOGGER.debug("wake poller source dispatch failed: %s", err)
            true_on = _infer_true_on(client, led, source, old)
            if true_on is None or true_on == is_on:
                continue
            _LOGGER.info(
                "wake poller: reconciling power %s->%s (led=%s src=%s old=%s)",
                "on" if is_on else "off",
                "on" if true_on else "off",
                led,
                source,
                old,
            )
            synth: dict[str, object] = {"statetype": "fake_sleep_1" if true_on else "fake_sleep_0"}
            if true_on:
                current_source = getattr(client, "current_source", None)
                if current_source:
                    synth["sourcename"] = current_source
            try:
                client._dispatch_state_update(synth)
                if true_on:
                    client._schedule_list_refresh("sourcelist")
            except Exception as err:  # noqa: BLE001
                _LOGGER.debug("wake poller dispatch failed: %s", err)
    finally:
        try:
            if work_key != key_path:
                os.unlink(work_key)
        except OSError:
            pass