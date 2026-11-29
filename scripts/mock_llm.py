"""Scripted OpenAI-compatible endpoint (streaming + non-streaming) for local harness
plumbing tests. Not a model: it replays a fixed script of replies.

Script (env MOCK_SCRIPT, JSON list): each item is {"text": "..."} or
{"tool": "<name>", "args": {...}}. After the script ends it keeps answering "done".
"""

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCRIPT = json.loads(os.environ.get("MOCK_SCRIPT", "[]"))
LOCK = threading.Lock()
STATE = {"i": 0, "log": []}


AUTO_TARGET = os.environ.get("MOCK_AUTO_TARGET")


def next_item(body):
  if AUTO_TARGET:  # stateless mode: write the target once, then finish (safe for concurrent sessions)
    msgs = body.get("messages", [])
    with LOCK:
      STATE["i"] += 1
    if any(m.get("role") == "tool" for m in msgs):
      return {"text": "done (mock auto)"}
    return {"tool": "write_file", "args": {"path": AUTO_TARGET, "content": "# report\nselftest ok\n"}}
  with LOCK:
    i = STATE["i"]
    STATE["i"] += 1
    last = body.get("messages", [])[-1]
    STATE["log"].append({"call": i, "last_role": last.get("role"),
                         "last": str(last.get("content"))[:300]})
  return SCRIPT[i] if i < len(SCRIPT) else {"text": "done (mock)"}


class H(BaseHTTPRequestHandler):
  def log_message(self, *a):
    pass

  def do_GET(self):
    self.send_response(200)
    self.end_headers()
    self.wfile.write(json.dumps({"data": [{"id": "mock"}]}).encode())

  def do_POST(self):
    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
    item = next_item(body)
    if os.environ.get("MOCK_DELAY"):  # simulate a slow model (time-triggered harness logic)
      import time
      time.sleep(float(os.environ["MOCK_DELAY"]))
    if "tool" in item:
      msg = {"role": "assistant", "content": None, "tool_calls": [{
          "id": f"call_{STATE['i']}", "type": "function",
          "function": {"name": item["tool"], "arguments": json.dumps(item["args"])}}]}
      finish = "tool_calls"
    else:
      msg = {"role": "assistant", "content": item["text"]}
      finish = "stop"
    usage = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}
    if body.get("stream"):
      self.send_response(200)
      self.send_header("Content-Type", "text/event-stream")
      self.end_headers()
      delta = dict(msg)
      if "tool_calls" in delta:
        delta["tool_calls"] = [{**delta["tool_calls"][0], "index": 0}]
      chunks = [{"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]},
                {"choices": [], "usage": usage}]
      for c in chunks:
        c.update({"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "mock"})
        self.wfile.write(f"data: {json.dumps(c)}\n\n".encode())
      self.wfile.write(b"data: [DONE]\n\n")
    else:
      self.send_response(200)
      self.send_header("Content-Type", "application/json")
      self.end_headers()
      self.wfile.write(json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "mock",
                                   "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                                   "usage": usage}).encode())


def serve(port: int):
  srv = ThreadingHTTPServer(("127.0.0.1", port), H)
  threading.Thread(target=srv.serve_forever, daemon=True).start()
  return srv


if __name__ == "__main__":
  serve(int(sys.argv[1]))
  threading.Event().wait()
