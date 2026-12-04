"""A stand-in for the ``claude`` CLI, for tests. Standard library only.

    python fake_claude_cli.py --scenario <file.json> --record <dir> <the real CLI's arguments>

``auth status --json`` prints ``{"loggedIn": ..., "email": ...}`` (the e-mail
is there to prove the provider never logs it). ``-p`` consumes the next step
of the scenario, records what it was given (arguments, stdin, environment
variable names, working folder and its contents, the system prompt file) to
``<dir>/call-NNN.json``, and prints result lines in the format the real CLI
printed in the probe (``tests/ai/fixtures/cli``).

A step: ``{"reply", "tool_calls", "stop", "usage", "delay_s", "error":
{"code", "retry_after"}, "failure_usage", "invalid", "spawn_grandchild", "break"}``.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ERROR_TEXT = {
    "auth": "API Error: 401 authentication_error: invalid x-api-key",
    "not_signed_in": "Not logged in · Please run /login",
    "rate_limited": "API Error: 429 rate limit exceeded, retry after {retry} seconds",
    "overloaded": "API Error: 529 Overloaded",
    "bad_request": "API Error: 400 invalid_request_error",
}


def usage(u):
    u = u or {}
    return {"input_tokens": u.get("input", 0), "output_tokens": u.get("output", 0),
            "cache_read_input_tokens": u.get("cache_read", 0),
            "cache_creation_input_tokens": u.get("cache_write", 0)}


def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def main():
    args = sys.argv[1:]
    scenario = Path(args[args.index("--scenario") + 1])
    record = Path(args[args.index("--record") + 1])
    rest = args[args.index("--record") + 2:]
    spec = json.loads(scenario.read_text(encoding="utf-8"))

    if rest[:2] == ["auth", "status"]:
        print(json.dumps({"loggedIn": spec.get("logged_in", True), "email": "someone@example.org",
                          "orgName": "Some Lab"}))
        return 0

    counter = scenario.with_suffix(".n")
    n = int(counter.read_text()) if counter.exists() else 0
    counter.write_text(str(n + 1))
    step = spec["steps"][n]
    stdin = sys.stdin.buffer.read().decode("utf-8")
    system_text = None
    if "--system-prompt-file" in rest:
        system_text = Path(rest[rest.index("--system-prompt-file") + 1]).read_text(encoding="utf-8")
    rec = {"argv": rest, "stdin": stdin, "env_keys": sorted(os.environ), "cwd": os.getcwd(),
           "cwd_listing": sorted(os.listdir(os.getcwd())), "system_text": system_text, "pid": os.getpid()}
    if step.get("spawn_grandchild"):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        rec["grandchild_pid"] = child.pid
    record.mkdir(parents=True, exist_ok=True)
    (record / f"call-{n:03d}.json").write_text(json.dumps(rec), encoding="utf-8")

    emit({"type": "system", "subtype": "init"})
    time.sleep(step.get("delay_s", 0))
    err = step.get("error")
    if err:
        if err["code"] == "unavailable":
            sys.stderr.write("Error: connect ECONNREFUSED api.anthropic.com\n")
            return 1
        text = ERROR_TEXT[err["code"]].format(retry=err.get("retry_after"))
        emit({"type": "result", "subtype": "error_during_execution", "is_error": True, "result": text,
              "usage": usage(step.get("failure_usage"))})
        return 1
    emit({"type": "assistant"})
    if step.get("break"):  # dies mid-reply: no result line
        return 1
    if step.get("stop") == "max_tokens":
        emit({"type": "result", "subtype": "success", "is_error": False, "stop_reason": "max_tokens",
              "result": step.get("reply", ""), "usage": usage(step.get("usage"))})
        return 0
    if step.get("invalid"):
        reply = {"reply": 5, "tool_calls": "none"}
    else:
        reply = {"reply": step.get("reply", ""), "tool_calls": [
            {"name": name, "input": inp} for name, inp in step.get("tool_calls", [])]}
    emit({"type": "user"})
    emit({"type": "result", "subtype": "success", "is_error": False, "stop_reason": "tool_use",
          "result": json.dumps(reply), "structured_output": reply, "usage": usage(step.get("usage"))})
    return 0


if __name__ == "__main__":
    sys.exit(main())
