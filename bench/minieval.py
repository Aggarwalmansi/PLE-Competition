"""Docker-free evaluator for PLE harnesses (dev experiments only).

Plays the evaluator side of the serve protocol (google-official/docs/protocol.md):
starts a harness's `serve` command, sends the task, and executes the harness's
exec / read_file / write_file / http requests directly on this machine, inside an
optional path-isolation wrapper (proot/bwrap) so absolute paths such as /app work.

This is NOT the official evaluator. Official artifacts still come from
google-official/eval/run.py (Docker). Scores from this runner are for relative
comparisons between harness variants under identical conditions.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import websockets

MAX_OUTPUT = 100_000
MAX_RW = 10_000_000


@dataclass
class TaskSpec:
  task_id: str
  instruction: str
  workdir: str = "/app"
  timeout_sec: int = 1800
  exec_timeout_sec: int = 600
  mcp_servers: list[dict] = field(default_factory=list)
  # wrap(command) -> argv; lets a caller run commands in a mount namespace.
  wrap: Any = None
  env: dict = field(default_factory=dict)


@dataclass
class TrialResult:
  task_id: str
  status: str = "unknown"          # done | error | timeout | crash | no_connect
  final_message: str = ""
  wall_sec: float = 0.0
  n_exec: int = 0
  n_read: int = 0
  n_write: int = 0
  n_http: int = 0
  n_exec_timeouts: int = 0
  n_exec_nonzero: int = 0
  input_tokens: int = 0
  output_tokens: int = 0
  cache_read_tokens: int = 0
  model_calls: int = 0
  malformed: int = 0
  logs_tail: list = field(default_factory=list)


def _trunc(b: bytes) -> tuple[str, bool]:
  s = b.decode("utf-8", errors="replace")
  raw = s.encode("utf-8")
  if len(raw) <= MAX_OUTPUT:
    return s, False
  half = MAX_OUTPUT // 2
  return (raw[:half].decode("utf-8", "ignore") + "\n...[truncated]...\n"
          + raw[-half:].decode("utf-8", "ignore")), True


class Evaluator:
  def __init__(self, spec: TaskSpec, transcript: Path | None = None):
    self.spec = spec
    self.res = TrialResult(task_id=spec.task_id)
    self.transcript = transcript.open("a") if transcript else None
    self.deadline = 0.0

  def _log(self, obj: dict) -> None:
    if self.transcript:
      self.transcript.write(json.dumps(obj)[:20000] + "\n")
      self.transcript.flush()

  def _argv(self, cmd: str) -> list[str]:
    if self.spec.wrap:
      return self.spec.wrap(cmd, self.spec.workdir)
    return ["bash", "-c", cmd]

  def _host_path(self, p: str) -> str:
    # When a wrapper maps container paths, file ops go through the wrapper too.
    return p if os.path.isabs(p) else os.path.join(self.spec.workdir, p)

  async def _exec(self, cmd: str, timeout: float) -> dict:
    self.res.n_exec += 1
    left = self.deadline - time.time() - 2
    timeout = max(1.0, min(timeout, self.spec.exec_timeout_sec, left))
    env = {**os.environ, **self.spec.env, "PLE_MINIEVAL_CHILD": "1"}
    for k in list(env):  # never leak model/judge keys into task commands
      if k.endswith("_API_KEY") or k in ("HF_TOKEN", "MODEL_PROXY_KEY"):
        env.pop(k, None)
    cwd = None if self.spec.wrap else self.spec.workdir
    proc = await asyncio.create_subprocess_exec(
        *self._argv(cmd), stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT, stdin=asyncio.subprocess.DEVNULL,
        cwd=cwd, env=env, start_new_session=True)
    try:
      out, _ = await asyncio.wait_for(proc.communicate(), timeout)
      timed_out = False
      code = proc.returncode
    except asyncio.TimeoutError:
      try:
        os.killpg(proc.pid, signal.SIGKILL)
      except ProcessLookupError:
        pass
      out = b""
      try:
        out, _ = await asyncio.wait_for(proc.communicate(), 5)
      except Exception:  # noqa: BLE001
        pass
      timed_out, code = True, 124
      self.res.n_exec_timeouts += 1
    if code not in (0, None):
      self.res.n_exec_nonzero += 1
    text, tr = _trunc(out or b"")
    return {"exit_code": code, "output": text, "truncated": tr, "timed_out": timed_out}

  async def _read(self, path: str) -> dict:
    self.res.n_read += 1
    cmd = f"base64 -w0 -- {shlex.quote(path)} 2>/dev/null && test -f {shlex.quote(path)}"
    r = await self._exec_quiet(cmd)
    if r is None:
      return {"ok": False, "error": f"cannot read {path}"}
    data = base64.b64decode(r)
    tr = len(data) > MAX_RW
    data = data[:MAX_RW]
    return {"ok": True, "content_b64": base64.b64encode(data).decode(), "size": len(data),
            "truncated": tr}

  async def _exec_quiet(self, cmd: str) -> bytes | None:
    proc = await asyncio.create_subprocess_exec(
        *self._argv(cmd), stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL, stdin=asyncio.subprocess.PIPE,
        cwd=None if self.spec.wrap else self.spec.workdir)
    out, _ = await proc.communicate()
    return out if proc.returncode == 0 else None

  async def _write(self, path: str, b64: str, append: bool) -> dict:
    self.res.n_write += 1
    data = base64.b64decode(b64 or "")
    if len(data) > MAX_RW:
      return {"ok": False, "error": "write over 10 MB"}
    q = shlex.quote(path)
    op = ">>" if append else ">"
    cmd = f"mkdir -p -- \"$(dirname -- {q})\" && cat {op} {q}"
    proc = await asyncio.create_subprocess_exec(
        *self._argv(cmd), stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
        cwd=None if self.spec.wrap else self.spec.workdir)
    _, err = await proc.communicate(data)
    if proc.returncode != 0:
      return {"ok": False, "error": err.decode(errors="replace")[:500]}
    return {"ok": True, "size": len(data)}

  async def _http(self, msg: dict) -> dict:
    self.res.n_http += 1
    url = msg.get("url") or ""
    if not any(url.startswith(s["url"].rstrip("/")) for s in self.spec.mcp_servers):
      self.res.malformed += 1
      return {"ok": False, "error": "url does not match an mcp server"}
    body = base64.b64decode(msg.get("body_b64") or "") or None
    headers = {k: v for k, v in (msg.get("headers") or {}).items()
               if k.lower() not in ("host", "content-length", "transfer-encoding", "connection")}
    timeout = min(float(msg.get("timeout_sec") or 120), 600)

    def go():
      req = urllib.request.Request(url, data=body, method=msg.get("method") or "GET",
                                   headers=headers)
      try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
          return r.status, dict(r.headers), r.read(MAX_RW + 1)
      except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read(MAX_RW + 1)

    try:
      status, hdrs, data = await asyncio.to_thread(go)
    except Exception as e:  # noqa: BLE001
      return {"ok": False, "error": f"{type(e).__name__}: {e}"[:500]}
    return {"ok": True, "status": status, "headers": hdrs,
            "body_b64": base64.b64encode(data[:MAX_RW]).decode(),
            "truncated": len(data) > MAX_RW}

  async def _handle(self, ws, msg: dict) -> None:
    t = msg.get("type")
    rid = msg.get("id")
    try:
      if t == "exec":
        r = await self._exec(msg.get("command") or "", float(msg.get("timeout_sec") or 120))
      elif t == "read_file":
        r = await self._read(msg["path"])
      elif t == "write_file":
        r = await self._write(msg["path"], msg.get("content_b64") or "", bool(msg.get("append")))
      elif t == "http":
        r = await self._http(msg)
      else:
        self.res.malformed += 1
        r = {"ok": False, "error": f"unknown type {t}"}
    except Exception as e:  # noqa: BLE001
      r = {"ok": False, "error": f"{type(e).__name__}: {e}"[:500]}
    self._log({"t": time.time(), "req": {k: (v if k != "content_b64" else f"<{len(v)}b64>")
                                         for k, v in msg.items()},
               "res": {k: (v[:2000] if isinstance(v, str) else v) for k, v in r.items()
                       if k not in ("content_b64", "body_b64")}})
    await ws.send(json.dumps({"type": "result", "id": rid, **r}))

  async def run(self, url: str) -> TrialResult:
    start = time.time()
    self.deadline = start + self.spec.timeout_sec
    task = {"type": "task", "protocol": 1, "session": os.urandom(8).hex(),
            "instruction": self.spec.instruction, "workdir": self.spec.workdir,
            "limits": {"agent_timeout_sec": self.spec.timeout_sec,
                       "exec_timeout_sec": self.spec.exec_timeout_sec,
                       "max_output_bytes": MAX_OUTPUT, "max_write_bytes": MAX_RW},
            "mcp_servers": self.spec.mcp_servers}
    sem = asyncio.Semaphore(8)
    pending: set[asyncio.Task] = set()
    try:
      async with websockets.connect(url, max_size=16 << 20, ping_interval=None,
                                    open_timeout=30) as ws:
        await ws.send(json.dumps(task))
        cancelled_at = None
        while True:
          now = time.time()
          if cancelled_at is None and now >= self.deadline:
            await ws.send(json.dumps({"type": "cancel", "reason": "timeout"}))
            cancelled_at = now
            for p in pending:
              p.cancel()
          if cancelled_at is not None and now - cancelled_at > 10:
            self.res.status = "timeout"
            break
          try:
            raw = await asyncio.wait_for(ws.recv(), timeout=5)
          except asyncio.TimeoutError:
            continue
          try:
            msg = json.loads(raw)
          except json.JSONDecodeError:
            self.res.malformed += 1
            continue
          t = msg.get("type")
          if t in ("exec", "read_file", "write_file", "http"):
            if cancelled_at is not None:
              await ws.send(json.dumps({"type": "result", "id": msg.get("id"), "ok": False,
                                        "error": "cancelled: the time is up"}))
              continue
            async def job(m=msg):
              async with sem:
                await self._handle(ws, m)
            p = asyncio.create_task(job())
            pending.add(p)
            p.add_done_callback(pending.discard)
          elif t == "usage":
            self.res.model_calls += 1
            self.res.input_tokens += int(msg.get("input_tokens") or 0)
            self.res.output_tokens += int(msg.get("output_tokens") or 0)
            self.res.cache_read_tokens += int(msg.get("cache_read_tokens") or 0)
          elif t == "log":
            self.res.logs_tail = (self.res.logs_tail + [str(msg.get("text"))[:300]])[-20:]
            self._log({"t": time.time(), "log": str(msg.get("text"))[:4000]})
          elif t == "done":
            self.res.status = "done" if cancelled_at is None else "timeout"
            self.res.final_message = str(msg.get("final_message") or "")
            break
          elif t == "error":
            self.res.status = "error"
            self.res.final_message = str(msg.get("message") or "")
            break
          else:
            self.res.malformed += 1
          if self.res.malformed > 20:
            self.res.status = "protocol_violation"
            break
    except websockets.ConnectionClosed:
      self.res.status = "crash"
    except OSError:
      self.res.status = "no_connect"
    for p in list(pending):
      p.cancel()
    self.res.wall_sec = round(time.time() - start, 1)
    self._log({"t": time.time(), "end": self.res.status})
    return self.res


def start_harness(serve_cmd: str, src: Path, port: int, model_env: dict, extra_env: dict,
                  log: Path) -> subprocess.Popen:
  env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY") and k != "HF_TOKEN"}
  env.update(extra_env)
  env.update(model_env)
  env["PORT"] = str(port)
  cmd = serve_cmd.replace("{src}", str(src)).replace("{port}", str(port))
  return subprocess.Popen(["bash", "-c", cmd], cwd=src, env=env, stdout=log.open("w"),
                          stderr=subprocess.STDOUT, start_new_session=True)


async def wait_port(port: int, sec: float = 120) -> bool:
  end = time.time() + sec
  while time.time() < end:
    try:
      _, w = await asyncio.open_connection("127.0.0.1", port)
      w.close()
      return True
    except OSError:
      await asyncio.sleep(0.5)
  return False


def stop(proc: subprocess.Popen) -> None:
  try:
    os.killpg(proc.pid, signal.SIGTERM)
    proc.wait(10)
  except Exception:  # noqa: BLE001
    try:
      os.killpg(proc.pid, signal.SIGKILL)
    except Exception:  # noqa: BLE001
      pass


if __name__ == "__main__":
  print("library module; see bench/run_job.py", file=sys.stderr)
