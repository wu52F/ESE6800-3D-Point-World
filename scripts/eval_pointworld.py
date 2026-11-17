#!/usr/bin/env python3
"""Run the pinned PointWorld evaluator with a Viser 1.0.10 shutdown fix."""

from functools import wraps
from importlib.metadata import version
from pathlib import Path
import runpy
import sys
from threading import Lock


def install_viewer_shutdown_fix():
    """Make repeated stop calls safe, including both upstream atexit callbacks.

    PointWorld closes its live session explicitly and registers server.stop at
    exit. Viser also registers WebsockServer.stop. In 1.0.10, later calls try to
    schedule work on an already closed asyncio loop. Delegate the first stop
    unchanged and skip subsequent calls for that loop. Genuine stop failures
    still propagate and can be retried. No installed or upstream file is edited.
    """
    if version("viser") != "1.0.10":
        raise RuntimeError("Review the viewer shutdown adapter before changing the pinned viser==1.0.10")
    from viser.infra import WebsockServer

    original_stop = WebsockServer.stop
    if getattr(original_stop, "_pointworld_idempotent", False):
        return
    stop_lock = Lock()
    missing = object()

    @wraps(original_stop)
    def stop_once(server):
        with stop_lock:
            loop = server._background_event_loop
            if getattr(server, "_pointworld_stopped_loop", missing) is loop:
                return
            original_stop(server)
            server._pointworld_stopped_loop = loop

    stop_once._pointworld_idempotent = True
    WebsockServer.stop = stop_once


def main():
    install_viewer_shutdown_fix()
    upstream = Path(__file__).resolve().parents[1] / "PointWorld"
    # Match running PointWorld/eval.py directly: its sibling imports take priority.
    sys.path.insert(0, str(upstream))
    runpy.run_path(str(upstream / "eval.py"), run_name="__main__")


if __name__ == "__main__":
    main()
