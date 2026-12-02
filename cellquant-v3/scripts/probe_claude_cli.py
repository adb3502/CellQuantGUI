"""Opt-in, run by hand once: what does the local ``claude`` CLI support in print mode?

    python scripts/probe_claude_cli.py --workdir "<fresh empty temp dir>" --fixtures tests/ai/fixtures/cli

It needs Claude Code signed in on this Windows account and uses that
subscription. It makes at most ``MAX_CALLS`` CLI invocations, each with a
trivial prompt of a few words and no project context:

* run from ``--workdir``, which must be an empty directory outside any
  repository, so no CLAUDE.md or project settings are found;
* with every built-in tool removed and customisations off (``FLAGS``);
* with a minimal environment (no CellQuant, Anthropic or Claude Code
  variables), so no key or token is inherited;
* never with experiment data, file paths or anything from this repository.

It reads ``claude auth status --json`` keeping only ``loggedIn`` (the account
details it prints are never stored or shown) and stops if not signed in.
Outputs are scrubbed (session ids, uuids, request ids, e-mail addresses,
paths, the user name) before being written as fixtures.
"""
from __future__ import annotations

import argparse
import base64
import getpass
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path

MAX_CALLS = 10
TIMEOUT_S = 180
# Everything that keeps the CLI from loading tools, project files, plugins,
# hooks, skills, MCP servers or saving the session.
FLAGS = ["--tools", "", "--safe-mode", "--restricted", "--strict-mcp-config", "--disable-slash-commands",
         "--no-session-persistence", "--permission-prompts", "none"]
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["reply", "tool_calls"],
          "properties": {"reply": {"type": "string"},
                         "tool_calls": {"type": "array", "maxItems": 6, "items": {
                             "type": "object", "additionalProperties": False, "required": ["name", "input"],
                             "properties": {"name": {"type": "string", "enum": ["get_current_screen"]},
                                            "input": {"type": "object"}}}}}}
SYSTEM = "You are a test responder. Follow the user's formatting request exactly."
KEEP_ENV = ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "PATH", "TEMP", "TMP", "USERPROFILE", "HOMEDRIVE",
            "HOMEPATH", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)",
            "SYSTEMDRIVE", "USERNAME", "USERDOMAIN", "COMPUTERNAME", "NUMBER_OF_PROCESSORS", "OS")

calls = 0


def minimal_env() -> dict:
    return {k: v for k, v in os.environ.items() if k.upper() in KEEP_ENV}


def run(argv: list[str], stdin: bytes, cwd: Path) -> tuple[int, str, str]:
    global calls
    if calls >= MAX_CALLS:
        raise SystemExit("call budget used up")
    calls += 1
    p = subprocess.run(argv, input=stdin, capture_output=True, cwd=cwd, env=minimal_env(), timeout=TIMEOUT_S)
    return p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")


def green_png(size: int = 16) -> bytes:
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    rows = b"".join(b"\x00" + b"\x00\xc0\x00" * size for _ in range(size))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def user_line(blocks: list[dict]) -> bytes:
    return (json.dumps({"type": "user", "message": {"role": "user", "content": blocks}}) + "\n").encode()


# ── Scrubbing ──────────────────────────────────────────────────────

_SCRUB_KEYS = {"session_id", "uuid", "cwd", "request_id", "parent_uuid", "email", "emailaddress",
               "account_uuid", "organization_uuid", "org_id", "orgid", "user_id", "userid",
               "organization", "account", "orgname", "subscriptiontype"}
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
_WINPATH = re.compile(r"[A-Za-z]:[\\/][^\s\"']*")
_POSIXHOME = re.compile(r"/(?:c/)?[Uu]sers/[^\s\"']*")


def scrub(value, user: str):
    if isinstance(value, dict):
        return {k: ("<scrubbed>" if k.lower() in _SCRUB_KEYS else scrub(v, user)) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub(v, user) for v in value]
    if isinstance(value, str):
        value = _EMAIL.sub("<scrubbed>", value)
        value = _WINPATH.sub("<path>", value)
        value = _POSIXHOME.sub("<path>", value)
        if user and len(user) > 2:
            value = re.sub(re.escape(user), "<user>", value, flags=re.IGNORECASE)
        return value
    return value


_RESULT_KEYS = ("type", "subtype", "is_error", "result", "structured_output", "stop_reason", "terminal_reason",
                "num_turns", "duration_ms", "total_cost_usd")
_USAGE_KEYS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")


def scrub_lines(text: str, user: str) -> str:
    """A fixture keeps only what the provider reads: every line's type, and the
    result line's outcome and token counts. Everything else (account and rate
    limit details, credentials' expiry, session ids, tool lists) is dropped."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            out.append(json.dumps({"type": "non_json_line"}))
            continue
        if not isinstance(obj, dict):
            continue
        if obj.get("type") == "result":
            kept = {k: obj[k] for k in _RESULT_KEYS if k in obj}
            usage = obj.get("usage") or {}
            kept["usage"] = {k: usage[k] for k in _USAGE_KEYS if k in usage}
        else:
            kept = {k: obj[k] for k in ("type", "subtype") if k in obj}
        out.append(json.dumps(scrub(kept, user), sort_keys=True))
    return "\n".join(out) + "\n"


def last_result(text: str) -> dict | None:
    result = None
    for line in text.splitlines():
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict) and obj.get("type") == "result":
            result = obj
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workdir", type=Path, required=True)
    ap.add_argument("--fixtures", type=Path, required=True)
    ap.add_argument("--claude", default=shutil.which("claude"))
    args = ap.parse_args()
    work = args.workdir.resolve()
    if any(work.iterdir()) or (work / ".git").exists():
        raise SystemExit("--workdir must be an empty directory")
    for parent in [work, *work.parents]:
        if (parent / ".git").exists():
            raise SystemExit("--workdir must not be inside a repository")
    user = getpass.getuser()
    exe = args.claude
    fixtures = args.fixtures
    fixtures.mkdir(parents=True, exist_ok=True)
    findings: dict = {"flags": FLAGS}

    rc, out, _ = run([exe, "--version"], b"", work)
    findings["version"] = out.strip().split()[0] if rc == 0 and out.strip() else None

    rc, out, _ = run([exe, "auth", "status", "--json"], b"", work)
    try:
        logged_in = bool(json.loads(out).get("loggedIn"))
    except ValueError:
        logged_in = False
    out = None  # the account details are never kept
    (fixtures / "auth_status_logged_out.json").write_text(json.dumps({"loggedIn": False}) + "\n", encoding="utf-8")
    if not logged_in:
        print(json.dumps({"loggedIn": False, "calls": calls}))
        return 2

    sys_file = work / "system.txt"
    with open(sys_file, "x", encoding="utf-8") as f:
        f.write(SYSTEM)
    schema = json.dumps(SCHEMA, separators=(",", ":"), sort_keys=True)
    stream = ["-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose"]

    # 1. stream-json in and out, --json-schema, system prompt from a file.
    ask = [{"type": "text", "text": "Reply ok, no tool calls."}]
    rc, out, err = run([exe, *stream, "--system-prompt-file", str(sys_file), "--json-schema", schema, *FLAGS],
                       user_line(ask), work)
    findings["system_prompt_file"] = {"rc": rc, "error": scrub(err.strip()[:300], user)}
    if rc != 0:
        rc, out, err = run([exe, *stream, "--system-prompt", SYSTEM, "--json-schema", schema, *FLAGS],
                           user_line(ask), work)
    res = last_result(out)
    findings["stream_json_with_schema"] = {"rc": rc, "has_result": res is not None,
                                           "structured_output": (res or {}).get("structured_output"),
                                           "result_keys": sorted(res) if res else None,
                                           "error": scrub(err.strip()[:300], user)}
    (fixtures / "result_text.jsonl").write_text(scrub_lines(out, user), encoding="utf-8")

    # 2. the same with a tool call requested, to record that shape.
    ask = [{"type": "text", "text": "Call get_current_screen with empty input; reply 'checking'."}]
    rc, out, err = run([exe, *stream, "--system-prompt", SYSTEM, "--json-schema", schema, *FLAGS],
                       user_line(ask), work)
    res = last_result(out)
    findings["tool_call_reply"] = {"rc": rc, "structured_output": (res or {}).get("structured_output")}
    (fixtures / "result_tools.jsonl").write_text(scrub_lines(out, user), encoding="utf-8")

    # 3. an image block in stream-json input.
    png = base64.b64encode(green_png()).decode()
    ask = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png}},
           {"type": "text", "text": "What colour is this square? One word in reply."}]
    rc, out, err = run([exe, *stream, "--system-prompt", SYSTEM, "--json-schema", schema, *FLAGS],
                       user_line(ask), work)
    res = last_result(out)
    findings["image_block"] = {"rc": rc, "structured_output": (res or {}).get("structured_output"),
                               "is_error": (res or {}).get("is_error"), "error": scrub(err.strip()[:300], user)}
    (fixtures / "result_image.jsonl").write_text(scrub_lines(out, user), encoding="utf-8")

    # 4. plain text in, single JSON result out.
    rc, out, err = run([exe, "-p", "--output-format", "json", "--system-prompt", SYSTEM, *FLAGS],
                       b"Reply with the word ok.", work)
    findings["output_json"] = {"rc": rc}
    (fixtures / "result_json.json").write_text(scrub_lines(out, user), encoding="utf-8")

    findings["calls"] = calls
    probe = probe_summary(findings)
    (fixtures / "probe.json").write_text(json.dumps(probe, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(scrub(findings, user), indent=1, sort_keys=True))
    return 0


def probe_summary(findings: dict) -> dict:
    """``probe.json``: what the provider may rely on. Copy it to
    ``src/cellquant/ai/providers/cli_probe.json``."""
    s = findings.get("stream_json_with_schema", {})
    return {
        "cli_version": findings.get("version"),
        "flags": findings["flags"],
        "stream_json_ok": bool(s.get("has_result")),
        "json_schema_with_stream_ok": isinstance(s.get("structured_output"), dict),
        "system_prompt_file_ok": findings.get("system_prompt_file", {}).get("rc") == 0,
        "image_blocks_ok": (findings.get("image_block", {}).get("rc") == 0
                            and not findings["image_block"].get("is_error")
                            and isinstance(findings["image_block"].get("structured_output"), dict)),
    }


if __name__ == "__main__":
    raise SystemExit(main())
