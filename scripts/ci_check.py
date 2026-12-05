"""Preflight for the official eval: validates the secrets and model access WITHOUT sending any
competition data to a model. HF: token can see the dataset (file count only). AI Studio: lists
model ids and sends one tiny tool-call prompt per candidate. Prints status codes and short errors.
"""
import json, os, sys, urllib.error, urllib.request

BASE = "https://generativelanguage.googleapis.com/v1beta/openai"
KEY = os.environ.get("GEMINI_API_KEY", "")
TOOL = [{"type": "function", "function": {"name": "ping", "description": "reply",
         "parameters": {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]}}}]


def call(path, body=None):
  req = urllib.request.Request(BASE + path, data=json.dumps(body).encode() if body else None,
                               headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
  try:
    with urllib.request.urlopen(req, timeout=120) as r:
      return r.status, json.loads(r.read())
  except urllib.error.HTTPError as e:
    return e.code, e.read().decode(errors="replace")[:600]
  except Exception as e:  # noqa: BLE001
    return 0, repr(e)[:300]


def main():
  ok = True
  try:
    from huggingface_hub import HfApi
    files = HfApi(token=os.environ.get("HF_TOKEN") or None).list_repo_files(
        "google/physical-engineerings-last-exam", repo_type="dataset")
    print(f"HF dataset access: OK ({len(files)} files)")
    HfApi(token=os.environ.get("HF_TOKEN")).auth_check(
        "google/physical-engineerings-last-exam", repo_type="dataset")
    print("HF gated download permission: OK")
  except Exception as e:  # noqa: BLE001
    print(f"HF dataset access: FAIL {type(e).__name__}: {str(e)[:300]}")
    ok = False
  st, res = call("/models")
  if st == 200:
    ids = [m["id"].split("/")[-1] for m in res.get("data", [])]
    print("models:", [i for i in ids if i.startswith(("gemma", "gemini-3", "gemini-4"))
                      and not any(w in i for w in ("tts", "live", "image", "audio", "transcribe"))])
  else:
    print("model list: FAIL", st, res)
    ok = False
  for m in os.environ.get("CANDIDATES", "").split():
    st, res = call("/chat/completions", {"model": m, "max_tokens": 300, "tools": TOOL,
                   "messages": [{"role": "user", "content": "Call the ping tool with x='ok'."}]})
    if st == 200:
      msg = res["choices"][0]["message"]
      print(f"{m}: 200 tool_call={bool(msg.get('tool_calls'))} usage={res.get('usage')}")
    else:
      print(f"{m}: {st} {res}")
  return 0 if ok else 1


if __name__ == "__main__":
  sys.exit(main())
