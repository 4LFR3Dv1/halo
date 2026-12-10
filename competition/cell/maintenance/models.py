"""Exact model IDs, fixed serving routes, no implicit fallback."""
import json
import os
import shutil
import subprocess
import urllib.error
import urllib.request

ROUTES = {
    "qwen": ("qwen/qwen4-35b-a3b", "primeintellect/fast", "xhigh"),
    "deepseek": ("deepseek/deepseek-v4.1-flash-1017", "fireworks", "max"),
}


def router_key():
    if os.getenv("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"]
    cli = shutil.which("opencode.cmd") or shutil.which("opencode")
    keys = json.loads(subprocess.check_output([cli, "auth", "export", "openrouter"], stderr=subprocess.DEVNULL))
    return next(row["value"]["key"] for row in keys if row["integrationID"] == "openrouter" and row["active"])


def infer(arm, messages, key, budget, timeout):
    model, provider, effort = ROUTES[arm]
    payload = dict(model=model, messages=messages, max_tokens=budget,
                   reasoning={"effort":effort, "exclude":False},
                   provider={"only":[provider], "allow_fallbacks":False, "require_parameters":True})
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type":"application/json","Authorization":"Bearer "+key})
    with urllib.request.urlopen(req, timeout=timeout) as res:
        result=json.load(res)
    if result.get("model") != model or not result.get("choices"):
        raise ValueError(f"Missing completion or unexpected model from {arm}")
    return result
