"""Path-isolated execution slots (proot) so two tasks can run at once on one VM.

Container paths under MAP_TOPS (e.g. /app, /filesystem) are bound to a per-slot host
folder; everything else (system Python, apt packages) is shared. Slot None = no
isolation (commands run on the real paths), the original sequential behaviour.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

MAP_TOPS = ["/app", "/filesystem", "/logs", "/tests", "/solution", "/output", "/workspace", "/data"]


class Slot:
  def __init__(self, sid: int | None, base: Path):
    self.sid = sid
    self.root = (base / f"slot{sid}") if sid is not None else None

  @property
  def isolated(self) -> bool:
    return self.root is not None

  def host(self, path: str) -> str:
    """Host path for a container path."""
    if not self.isolated:
      return path
    for top in MAP_TOPS:
      if path == top or path.startswith(top + "/"):
        return str(self.root) + path
    return path

  def reset(self) -> None:
    if self.isolated:
      shutil.rmtree(self.root, ignore_errors=True)
      for top in MAP_TOPS:
        os.makedirs(str(self.root) + top, exist_ok=True)

  def argv(self, cmd: str, cwd: str) -> list[str]:
    if not self.isolated:
      return ["bash", "-c", f"cd {_q(cwd)} 2>/dev/null; {cmd}"]
    binds = []
    for top in MAP_TOPS:
      binds += ["-b", f"{self.root}{top}:{top}"]
    return ["proot", *binds, "-w", cwd if os.path.isdir(self.host(cwd)) else "/", "bash", "-c", cmd]


def _q(s: str) -> str:
  return "'" + s.replace("'", "'\\''") + "'"
