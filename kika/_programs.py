"""Run a program that is not ours: read what it prints as it comes, and stop it with all it started."""
from __future__ import annotations

import os
import signal
import subprocess
import threading
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

__all__ = ["no_window", "run_printing"]


def no_window() -> dict:
    """What :class:`subprocess.Popen` needs on Windows so that no console opens."""
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


def _kill_tree(process: subprocess.Popen) -> None:
    """A program may start others: stopping it alone leaves them running."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True, **no_window())
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait()


def run_printing(command: Sequence[str], cwd: Path, on_line: Callable[[str], None],
                 cancelled: Optional[Callable[[], bool]] = None, env: Optional[Dict[str, str]] = None) -> Tuple[Optional[int], List[str]]:
    """Run *command* and call *on_line* with each line it prints, errors included.

    Returns its exit code, ``None`` if *cancelled* (asked a few times per second) stopped it, and the lines.
    """
    process = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                               text=True, encoding="utf-8", errors="replace", env=env,
                               **(no_window() or {"start_new_session": True}))
    finished, stopped = threading.Event(), threading.Event()

    def watch():
        while not finished.wait(0.2):
            if cancelled():
                stopped.set()
                _kill_tree(process)
                return
    watcher = threading.Thread(target=watch, daemon=True) if cancelled else None
    if watcher:
        watcher.start()
    printed: List[str] = []
    try:
        for line in process.stdout:
            line = line.rstrip()
            printed.append(line)
            on_line(line)
        process.wait()
    except BaseException:
        _kill_tree(process)
        raise
    finally:
        finished.set()
        if watcher:
            watcher.join()
        process.stdout.close()
    return None if stopped.is_set() else process.returncode, printed
