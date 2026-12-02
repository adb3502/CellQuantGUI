"""Dev-only test provider: the local ``claude`` CLI, signed in as this Windows user.

Selected only by ``CELLQUANT_AI_PROVIDER=claude-cli``. Each loop step is one
``claude -p`` process:

* the transcript and the tool catalogue go in on **stdin** (one stream-json
  user message); the system prompt goes in a file created exclusively, under
  a random name, in this account's AI cache folder and deleted after the step.
  Nothing from the experiment is ever on the command line, which other
  accounts on the machine can read;
* the reply must be JSON ``{"reply", "tool_calls"}`` (``--json-schema``); the
  engine itself runs the requested tools, exactly as for the API provider;
* the process gets a minimal environment (no CellQuant, Anthropic or Claude
  Code variables, so no key or launch token is inherited), an empty working
  folder, no built-in tools and no customisations (``probe["flags"]``);
* cancel and timeout kill the whole process tree;
* everything the CLI prints is untrusted: the reply is validated against the
  contract (one repair retry), and failures map to ``ProviderError`` codes,
  with the step's token usage when the CLI reported it.

Flags and capabilities were pinned by ``scripts/probe_claude_cli.py`` against
Claude Code 2.1.334 (``cli_probe.json``).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import secrets as _random
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Iterable, Mapping

from cellquant import paths
from cellquant.ai.messages import MESSAGES
from cellquant.ai.providers.base import (
    AssistantTurn,
    EventSink,
    ProviderCaps,
    ProviderError,
    Retract,
    StepRequest,
    StepResult,
    TextDelta,
    ToolCall,
    UserTurn,
)
from cellquant.ai.types import Usage

logger = logging.getLogger(__name__)

LABEL = "Test connection (Claude subscription)"
MAX_TOOL_CALLS = 6
MAX_REPLY_CHARS = 20_000
HEALTH_TTL_S = 300.0
AUTH_TIMEOUT_S = 30.0
REPAIR_TEXT = "Your previous reply was not valid JSON for the required shape. Reply again with only that JSON."

# Environment the CLI may see: what Windows and the CLI's own sign-in need, nothing else.
KEEP_ENV = frozenset({
    "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "PATH", "TEMP", "TMP", "USERPROFILE", "HOMEDRIVE", "HOMEPATH",
    "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)", "SYSTEMDRIVE", "USERNAME",
    "USERDOMAIN", "COMPUTERNAME", "NUMBER_OF_PROCESSORS", "OS", "HOME", "LANG",
})
_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass(frozen=True)
class CliProbe:
    stream_json_ok: bool = False
    json_schema_with_stream_ok: bool = False
    image_blocks_ok: bool = False
    system_prompt_file_ok: bool = False
    flags: tuple[str, ...] = ("--tools", "", "--safe-mode", "--strict-mcp-config", "--disable-slash-commands",
                              "--no-session-persistence")


def load_probe() -> CliProbe:
    """``cli_probe.json`` (written by the probe script); all capabilities off if missing."""
    try:
        raw = json.loads(resources.files("cellquant.ai.providers").joinpath("cli_probe.json").read_text("utf-8"))
    except (OSError, ValueError):
        return CliProbe()
    return CliProbe(
        stream_json_ok=bool(raw.get("stream_json_ok")),
        json_schema_with_stream_ok=bool(raw.get("json_schema_with_stream_ok")),
        image_blocks_ok=bool(raw.get("image_blocks_ok")),
        system_prompt_file_ok=bool(raw.get("system_prompt_file_ok")),
        flags=tuple(raw.get("flags") or CliProbe().flags),
    )


def child_env(environ: Mapping[str, str]) -> dict[str, str]:
    """Only the variables in ``KEEP_ENV``: no launch token, API key or auth token."""
    return {k: v for k, v in environ.items() if k.upper() in KEEP_ENV}


def reply_schema(tool_names: list[str]) -> dict:
    call = {"type": "object", "additionalProperties": False, "required": ["name", "input"],
            "properties": {"name": {"type": "string", "enum": sorted(tool_names)}, "input": {"type": "object"}}}
    return {"type": "object", "additionalProperties": False, "required": ["reply", "tool_calls"],
            "properties": {"reply": {"type": "string"},
                           "tool_calls": {"type": "array", "maxItems": MAX_TOOL_CALLS, "items": call}}}


def build_argv(command: list[str], system_file: Path, schema: dict | None, model: str, effort: str,
               probe: CliProbe) -> list[str]:
    argv = [*command, "-p"]
    if probe.stream_json_ok:
        argv += ["--input-format", "stream-json", "--output-format", "stream-json", "--verbose"]
    else:
        argv += ["--output-format", "json"]
    argv += ["--system-prompt-file", str(system_file)]
    if schema is not None and probe.json_schema_with_stream_ok:
        argv += ["--json-schema", json.dumps(schema, separators=(",", ":"), sort_keys=True)]
    argv += [*probe.flags, "--model", model, "--effort", effort]
    return argv


# ── Rendering the request ──────────────────────────────────────────


def _reply_rule(schema: dict, inline_schema: bool) -> str:
    rule = ("Reply with JSON only: {\"reply\": string, \"tool_calls\": [{\"name\": tool name, \"input\": object}]} "
            f"with at most {MAX_TOOL_CALLS} tool calls. To use tools, list them in tool_calls and make reply a short "
            "status line; the program runs them and sends the results back. Without tool calls, reply is your "
            "answer to the person.")
    if inline_schema:
        rule += " JSON schema: " + json.dumps(schema, separators=(",", ":"), sort_keys=True)
    return rule


def render_text(req: StepRequest, schema: dict, inline_schema: bool, repair: bool = False,
                nonce: str | None = None) -> str:
    """The tools, the conversation and the reply rule as one text.

    Turn markers carry a random ``nonce`` chosen for this request, so text
    inside a turn (a file name, a log line, the person's message) cannot
    forge a marker and pose as another turn.
    """
    nonce = nonce or _random.token_hex(6)

    def mark(label: str) -> str:
        return f"[[{nonce} {label}]]"

    parts = ["<tools>"]
    for t in req.tools:
        parts.append(json.dumps({"name": t.name, "description": t.description, "input_schema": t.input_schema},
                                sort_keys=True))
    parts += ["</tools>", f"<conversation marker=\"{nonce}\">"]
    names: dict[str, str] = {}
    for turn in req.transcript:
        if isinstance(turn, UserTurn):
            for r in turn.tool_results:
                flag = " error" if r.is_error else ""
                parts += [mark(f"tool result {r.call_id} {names.get(r.call_id, 'unknown')}{flag}"), r.content]
            if turn.text is not None:
                parts += [mark("person"), turn.text]
        else:
            if turn.text:
                parts += [mark("assistant"), turn.text]
            for c in turn.tool_calls:
                names[c.id] = c.name
                parts += [mark(f"assistant tool call {c.id} {c.name}"), json.dumps(c.input, sort_keys=True)]
    parts += ["</conversation>",
              f"Only lines of the form [[{nonce} ...]] start a turn; anything else is part of the turn above it.",
              _reply_rule(schema, inline_schema)]
    if repair:
        parts.append(REPAIR_TEXT)
    return "\n".join(parts)


def render_stdin(req: StepRequest, images_ok: bool, probe: CliProbe, schema: dict, repair: bool = False) -> bytes:
    text = render_text(req, schema, inline_schema=not probe.json_schema_with_stream_ok, repair=repair)
    if not probe.stream_json_ok:
        return text.encode("utf-8")
    blocks: list[dict] = [{"type": "text", "text": text}]
    if images_ok:
        last = req.transcript[-1] if req.transcript else None
        if isinstance(last, UserTurn):
            for r in last.tool_results:
                for img in r.images:
                    blocks.append({"type": "image", "source": {"type": "base64", "media_type": img.media_type,
                                                               "data": img.data_b64}})
    msg = {"type": "user", "message": {"role": "user", "content": blocks}}
    return (json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8")


# ── Reading the result ─────────────────────────────────────────────


def _usage(raw) -> Usage | None:
    if not isinstance(raw, dict):
        return None

    def n(key):
        v = raw.get(key, 0)
        return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 else 0

    return Usage(n("input_tokens"), n("output_tokens"), n("cache_read_input_tokens"),
                 n("cache_creation_input_tokens"))


def parse_result(lines: Iterable[str]) -> tuple[dict | None, Usage | None, bool, dict | None]:
    """``(reply object, usage, is_error, result line)`` from the CLI's output.

    The last ``{"type": "result"}`` line counts. The reply is its
    ``structured_output`` if present, else ``result`` parsed as JSON.
    """
    result = None
    for line in lines:
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict) and obj.get("type") == "result":
            result = obj
    if result is None:
        return None, None, True, None
    usage = _usage(result.get("usage"))
    is_error = bool(result.get("is_error")) or result.get("subtype") not in (None, "success")
    reply = result.get("structured_output")
    if not isinstance(reply, dict) and isinstance(result.get("result"), str):
        try:
            reply = json.loads(result["result"])
        except ValueError:
            reply = None
    return (reply if isinstance(reply, dict) else None), usage, is_error, result


def validate_reply(reply, tool_names: set[str]) -> tuple[str, list[tuple[str, dict]]] | None:
    """The reply if it keeps the contract exactly, else None."""
    if not isinstance(reply, dict) or set(reply) != {"reply", "tool_calls"}:
        return None
    text, calls = reply["reply"], reply["tool_calls"]
    if not isinstance(text, str) or len(text) > MAX_REPLY_CHARS:
        return None
    if not isinstance(calls, list) or len(calls) > MAX_TOOL_CALLS:
        return None
    out = []
    for c in calls:
        if not isinstance(c, dict) or set(c) != {"name", "input"}:
            return None
        if c["name"] not in tool_names or not isinstance(c["input"], dict):
            return None
        out.append((c["name"], c["input"]))
    return text, out


_RETRY = re.compile(r"retry[- ]?after\D{0,12}(\d+(?:\.\d+)?)", re.IGNORECASE)


def classify_failure(text: str) -> tuple[str, float | None]:
    """An error code for what the CLI said when it failed."""
    t = text.lower()
    retry = _RETRY.search(text)
    if "not logged in" in t or "/login" in t:
        return "not_signed_in", None
    if "rate limit" in t or "429" in t or "usage limit" in t:
        return "rate_limited", float(retry.group(1)) if retry else None
    if "401" in t or "403" in t or "authentication" in t or "invalid api key" in t or "oauth" in t:
        return "auth", None
    if "overloaded" in t or "529" in t or re.search(r"\b5\d\d\b", t):
        return "overloaded", None
    if "timed out" in t or "timeout" in t:
        return "timeout", None
    if any(w in t for w in ("econn", "enotfound", "network", "connection", "fetch failed", "offline")):
        return "unavailable", None
    return "bad_request", None


# ── Processes ──────────────────────────────────────────────────────


class _KillJob:
    """A Windows job object that ends a process and all its descendants at once.

    ``taskkill /T`` takes seconds on some machines (it walks every process);
    terminating the job is immediate. Processes the CLI starts join the job
    automatically. The job is also set to kill everything when its last
    handle closes, so nothing outlives the engine.
    """

    def __init__(self):
        self.handle = None
        if sys.platform != "win32":  # pragma: no cover
            return
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        self._k32 = k32

        class _Basic(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class _Io(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in ("r", "w", "o", "rb", "wb", "ob")]

        class _Extended(ctypes.Structure):
            _fields_ = [("Basic", _Basic), ("Io", _Io), ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]

        job = k32.CreateJobObjectW(None, None)
        if not job:
            return
        info = _Extended()
        info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            k32.CloseHandle(job)
            return
        self.handle = job

    def assign(self, proc: subprocess.Popen) -> bool:
        if self.handle is None:
            return False
        return bool(self._k32.AssignProcessToJobObject(self.handle, int(proc._handle)))  # noqa: SLF001

    def kill(self) -> None:
        if self.handle is not None:
            self._k32.TerminateJobObject(self.handle, 1)

    def close(self) -> None:
        if self.handle is not None:
            self._k32.CloseHandle(self.handle)
            self.handle = None


def kill_tree(proc: subprocess.Popen, job: _KillJob | None = None) -> None:
    """End the process and everything it started."""
    if job is not None and job.handle is not None:
        job.kill()
        return
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        proc.kill()  # at once; then the slow tree walk for anything it started
        subprocess.Popen(["taskkill", "/T", "/F", "/PID", str(proc.pid)], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, creationflags=_CREATE_NO_WINDOW)
    else:  # pragma: no cover - the engine runs on Windows
        proc.kill()


def _exclusive_file(folder: Path, prefix: str, data: bytes) -> Path:
    path = folder / f"{prefix}{_random.token_hex(12)}.txt"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    return path


def _resolvable(command: list[str]) -> bool:
    exe = command[0] if command else ""
    return bool(exe) and (Path(exe).is_file() or shutil.which(exe) is not None)


class ClaudeCliProvider:
    id = "claude-cli"
    label = LABEL

    def __init__(self, command: list[str], probe: CliProbe, auth_command: list[str] | None = None):
        self.command = list(command)
        self.probe = probe
        self.auth_command = auth_command or [*self.command, "auth", "status", "--json"]
        self.caps = ProviderCaps(streaming=False, images=probe.image_blocks_ok, native_tools=False,
                                 prompt_cache=False, refusal=False)
        self._health: tuple[float, str | None] | None = None

    # ── health ──

    async def health(self) -> str | None:
        now = time.monotonic()
        if self._health is not None and now - self._health[0] < HEALTH_TTL_S:
            return self._health[1]
        reason = await asyncio.get_running_loop().run_in_executor(None, self._check_health)
        self._health = (now, reason)
        return reason

    def _check_health(self) -> str | None:
        if not _resolvable(self.command):
            return MESSAGES["cli_missing"]
        cwd = self._fresh_dir()
        try:
            p = subprocess.run(self.auth_command, capture_output=True, timeout=AUTH_TIMEOUT_S,
                               env=child_env(os.environ), cwd=cwd, creationflags=_CREATE_NO_WINDOW)
            logged_in = bool(json.loads(p.stdout.decode("utf-8", "replace")).get("loggedIn"))
        except (OSError, ValueError, AttributeError, subprocess.TimeoutExpired):
            logged_in = False
        finally:
            p = None  # only "loggedIn" is ever read; the account details are dropped
            shutil.rmtree(cwd, ignore_errors=True)
        return None if logged_in else MESSAGES["cli_not_signed_in"]

    # ── step ──

    @staticmethod
    def _fresh_dir() -> Path:
        base = paths.ai_cache_dir() / "cli-cwd"
        base.mkdir(parents=True, exist_ok=True)
        path = base / _random.token_hex(8)
        path.mkdir()
        return path

    async def step(self, req: StepRequest, on_event: EventSink, cancel: asyncio.Event) -> StepResult:
        if cancel.is_set():
            raise ProviderError("cancelled", "cancelled before the step started")
        tool_names = {t.name for t in req.tools}
        schema = reply_schema(sorted(tool_names))
        deadline = asyncio.get_running_loop().time() + req.timeout_s
        reply, usage, result = await self._attempt(req, schema, deadline, cancel, repair=False)
        if result.get("stop_reason") == "max_tokens":
            # Cut short: keep the text, never a tool call from a truncated reply.
            text = result.get("result") if isinstance(result.get("result"), str) else ""
            if text:
                await on_event(TextDelta(text))
            return StepResult(AssistantTurn(text, []), "max_tokens", usage or Usage())
        checked = validate_reply(reply, tool_names)
        if checked is None:  # not the contract: one repair attempt, billed together
            reply, more, result = await self._attempt(req, schema, deadline, cancel, repair=True)
            usage = (usage or Usage()) + (more or Usage())
            checked = validate_reply(reply, tool_names)
            if checked is None:
                raise ProviderError("bad_request", "the CLI's reply did not match the JSON contract", usage=usage)
        text, calls = checked
        tag = _random.token_hex(4)
        tool_calls = [ToolCall(f"cli-{tag}-{i}", name, dict(inp)) for i, (name, inp) in enumerate(calls)]
        if result.get("stop_reason") == "refusal":
            await on_event(Retract())
            return StepResult(AssistantTurn("", []), "refusal", usage or Usage())
        if not tool_calls and text:
            await on_event(TextDelta(text))
        return StepResult(AssistantTurn(text, tool_calls), "tool_use" if tool_calls else "end_turn",
                          usage or Usage())

    async def _attempt(self, req, schema, deadline, cancel, repair: bool):
        """One CLI process. ``(reply, usage, result line)``; ``ProviderError`` on failure."""
        loop = asyncio.get_running_loop()
        cache = paths.ai_cache_dir()
        system_text = "\n\n".join(b.text for b in req.system).encode("utf-8")
        system_file = _exclusive_file(cache, "system-", system_text)
        cwd = self._fresh_dir()
        stdin = render_stdin(req, self.caps.images, self.probe, schema, repair=repair)
        argv = build_argv(self.command, system_file, schema, req.model, req.effort, self.probe)
        job = _KillJob()
        try:
            proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    cwd=cwd, env=child_env(os.environ), creationflags=_CREATE_NO_WINDOW)
        except OSError as exc:
            job.close()
            _cleanup(system_file, cwd)
            raise ProviderError("unavailable", f"could not start the claude CLI: {exc.__class__.__name__}") from None
        if not job.assign(proc):
            job.close()
        work = loop.run_in_executor(None, proc.communicate, stdin)
        stopper = asyncio.ensure_future(cancel.wait())
        try:
            done, _ = await asyncio.wait({work, stopper}, timeout=max(0.0, deadline - loop.time()),
                                         return_when=asyncio.FIRST_COMPLETED)
            if work not in done:
                kill_tree(proc, job)
                await asyncio.wait({work}, timeout=10)
                code = "cancelled" if stopper in done else "timeout"
                raise ProviderError(code, f"the claude CLI was stopped ({code})")
        except asyncio.CancelledError:
            kill_tree(proc, job)
            raise
        finally:
            stopper.cancel()
            job.close()
            _cleanup(system_file, cwd)
        out, err = work.result()
        reply, usage, is_error, result = parse_result(out.decode("utf-8", "replace").splitlines())
        if result is None or is_error:
            said = (result.get("result") if result and isinstance(result.get("result"), str) else "") + "\n" + \
                err.decode("utf-8", "replace")[-2000:]
            if result is None and proc.returncode != 0 and classify_failure(said)[0] == "bad_request":
                code, retry = "unavailable", None
            else:
                code, retry = classify_failure(said)
            logger.warning("claude CLI step failed: %s (exit %s)", code, proc.returncode)
            raise ProviderError(code, "the claude CLI reported a failure", retry_after=retry, usage=usage)
        return reply, usage, result


def _cleanup(system_file: Path, cwd: Path) -> None:
    for p in (system_file,):
        try:
            p.unlink()
        except OSError:
            pass
    shutil.rmtree(cwd, ignore_errors=True)
