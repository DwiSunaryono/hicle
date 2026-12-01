"""Progress display on stderr: a one-line bar per stage (terminal only) and a short line when a stage ends.

The bar shows the stage, the share of work done, the steps done, the elapsed time, an estimate of the remaining time,
and what is running. It is redrawn twice a second so that the clock keeps moving during a long step. When stderr is not
a terminal (a log file, a notebook cell), only the end-of-stage lines are written."""
from __future__ import annotations

import os
import sys
import threading
import time


def _ansi_ok(stream):
    """True when the terminal shows colours; on Windows 10 and later this switches on the console's colour mode."""
    if not stream.isatty():
        return False
    if os.name != "nt":
        return True
    try:
        import ctypes
        k = ctypes.windll.kernel32; h = k.GetStdHandle(-12); mode = ctypes.c_uint32()
        return bool(k.GetConsoleMode(h, ctypes.byref(mode)) and k.SetConsoleMode(h, mode.value | 0x0004))
    except Exception:
        return False


def _fmt(t):
    return f"{int(t // 60)}:{int(t % 60):02d}"


class Stage:
    """Progress of one stage with ``n`` steps and ``work`` units of work; use as a context manager."""

    def __init__(self, stage: str, n: int, work: float, verbose: int = 1):
        self.stage, self.n, self.work, self.verbose = stage, n, max(float(work), 1e-9), verbose
        self.done, self.got, self.t0, self.what, self.note = 0, 0.0, time.time(), "starting", ""
        self.bar = bool(verbose) and sys.stderr.isatty()
        if self.bar:
            enc = (getattr(sys.stderr, "encoding", "") or "").lower().replace("-", "")
            self.full, self.empty = ("█", "░") if enc in ("utf8", "utf16", "utf16le") else ("#", "-")
            c = _ansi_ok(sys.stderr)
            self.c = (lambda code, t: f"\033[{code}m{t}\033[0m") if c else (lambda code, t: t)
            self.stop = threading.Event(); threading.Thread(target=self._tick, daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def _tick(self):
        while not self.stop.wait(0.5):
            self.draw()

    def step(self, weight: float = 1.0, what: str = ""):
        self.done += 1; self.got += weight; self.what = what or self.what; self.draw()

    def draw(self):
        if not self.bar:
            return
        import shutil
        el = time.time() - self.t0; frac = min(self.got / self.work, 1.0); w = 20; k = int(w * frac)
        rem = max(el / frac - el, 0) if frac > 0 else 0
        left = "~" + _fmt(rem) + " left" if frac > 0 else "estimating"
        pct, cnt, ela = f"{100 * frac:3.0f}%", f"{self.done}/{self.n}", f"{_fmt(el)} elapsed"
        fixed = len(self.stage) + 2 + w + 1 + len(pct) + 2 + len(cnt) + 2 + len(ela) + 2 + len(left) + 2
        room = max(shutil.get_terminal_size((100, 20)).columns - 1 - fixed, 0)   # the line never wraps
        what = self.what[:room].ljust(room)
        bar = self.c("32", self.full * k) + self.c("90", self.empty * (w - k))
        line = (f"\r{self.c('1', self.stage)}  {bar} {self.c('1', pct)}  {cnt}  {ela}  {self.c('36', left)}  {self.c('90', what)}")
        sys.stderr.write(line); sys.stderr.flush()

    def close(self):
        if self.bar:
            import shutil
            self.stop.set(); sys.stderr.write("\r" + " " * (shutil.get_terminal_size((100, 20)).columns - 1) + "\r"); sys.stderr.flush()
        if self.verbose:
            say(f"{self.stage} - done in {time.time() - self.t0:.0f} s: {self.note or f'{self.n} steps'}")


def say(msg: str):
    """One line on stderr, in green on a colour terminal."""
    c = _ansi_ok(sys.stderr)
    sys.stderr.write((f"\033[32m{msg}\033[0m" if c else msg) + "\n"); sys.stderr.flush()
