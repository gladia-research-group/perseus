"""The command line's terminal: progress bars in front, the run's own output in a log."""
from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path


class Term:
    """Progress bars on the terminal while everything else the run prints (Python, Rust, CUDA: fds 1 and 2) goes
    to the log."""

    def __init__(self, log_path: Path):
        self.tty = os.fdopen(os.dup(2), "w", buffering=1)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = open(log_path, "a", buffering=1)
        self.log_path = log_path

    def say(self, msg=""):
        print(msg, file=self.tty, flush=True)

    def bar(self, desc, total, unit="stage"):
        from tqdm import tqdm
        return tqdm(total=total, desc=desc, unit=unit, file=self.tty, dynamic_ncols=True, leave=True,
                    bar_format="{desc:<24} {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} {unit}s "
                               "[{elapsed}<{remaining}{postfix}]")

    @contextlib.contextmanager
    def quiet(self):
        sys.stdout.flush()
        sys.stderr.flush()
        s1, s2 = os.dup(1), os.dup(2)
        os.dup2(self.log.fileno(), 1)
        os.dup2(self.log.fileno(), 2)
        try:
            with contextlib.redirect_stdout(self.log), contextlib.redirect_stderr(self.log):
                yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(s1, 1)
            os.dup2(s2, 2)
            os.close(s1)
            os.close(s2)
