"""Background task queue for long-running operations."""

import asyncio
import io
import logging
import sys
import threading
import uuid
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from cellquant.auth.current import get_current_login
from cellquant.core import gpu_lock
from cellquant.tasks.errors import describe_failure

logger = logging.getLogger(__name__)


class SessionClosed(Exception):
    """The session was closed in this engine and takes no new tasks."""


@dataclass
class TaskInfo:
    id: str
    session_id: str
    task_type: str  # segmentation, quantification, tracking, export
    status: str = "pending"  # pending, running, complete, error, cancelled
    progress: float = 0.0
    current: int = 0
    total: int = 0
    stage: str = ""
    condition: str = ""
    image_set: str = ""
    message: str = ""
    result: Optional[dict] = None
    # What the person reads when the task failed: one plain sentence (tasks.errors), never a traceback.
    error: Optional[str] = None
    # Why, for the pages: "gpu" (offer the CPU), "memory", or None.
    error_code: Optional[str] = None
    # The traceback: the engine log and the assistant's "recent errors" tool, never a screen.
    trace: Optional[str] = None
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    logs: List[str] = field(default_factory=list)
    progress_data: Optional[dict] = None  # Transient data sent with progress msgs

    @property
    def elapsed(self) -> float:
        if self.started_at is None:
            return 0.0
        end = self.completed_at or time.time()
        return end - self.started_at


class LogCapture:
    """Context manager that captures stdout/stderr and Python logging to a task.

    Cellpose and other libraries use the logging module rather than print,
    so we attach a temporary handler to the root logger to catch those too.
    """

    _LOGGER_NAMES = ["cellpose"]

    def __init__(self, task: TaskInfo, notify: Callable):
        self._task = task
        self._notify = notify
        self._old_stdout: Any = None
        self._old_stderr: Any = None
        self._log_handlers: List[tuple] = []  # (logger, handler)

    def __enter__(self):
        # Redirect stdout/stderr
        self._old_stdout = sys.stdout
        self._old_stderr = sys.stderr
        sys.stdout = _LineWriter(self._task, self._notify, self._old_stdout)
        sys.stderr = _LineWriter(self._task, self._notify, self._old_stderr)

        # Add logging handler to capture library log messages
        handler = _TaskLogHandler(self._task, self._notify)
        handler.setFormatter(logging.Formatter("%(name)s - %(message)s"))
        handler.setLevel(logging.DEBUG)
        for name in self._LOGGER_NAMES:
            logger = logging.getLogger(name)
            # Save original level so we can restore it
            self._log_handlers.append((logger, handler, logger.level))
            logger.setLevel(logging.DEBUG)
            logger.addHandler(handler)

        return self

    def __exit__(self, *exc):
        sys.stdout = self._old_stdout
        sys.stderr = self._old_stderr
        for logger, handler, original_level in self._log_handlers:
            logger.removeHandler(handler)
            logger.setLevel(original_level)
        self._log_handlers.clear()
        return False


class _LineWriter(io.TextIOBase):
    """Write-only stream that appends each line to task.logs and notifies."""

    def __init__(self, task: TaskInfo, notify: Callable, passthrough):
        self._task = task
        self._notify_fn = notify
        self._passthrough = passthrough
        self._buf = ""

    def write(self, s: str) -> int:
        if not s:
            return 0
        # Also write to original stream so terminal still shows output
        if self._passthrough:
            try:
                self._passthrough.write(s)
                self._passthrough.flush()
            except Exception:
                pass
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._task.logs.append(line)
            self._notify_fn(self._task.session_id, self._task)
        return len(s)

    def flush(self):
        # Flush any partial line
        if self._buf:
            self._task.logs.append(self._buf)
            self._buf = ""
            self._notify_fn(self._task.session_id, self._task)
        if self._passthrough:
            try:
                self._passthrough.flush()
            except Exception:
                pass

    @property
    def encoding(self):
        return getattr(self._passthrough, "encoding", "utf-8")


class _TaskLogHandler(logging.Handler):
    """Logging handler that appends formatted records to task.logs."""

    def __init__(self, task: TaskInfo, notify: Callable):
        super().__init__()
        self._task = task
        self._notify_fn = notify

    def emit(self, record: logging.LogRecord):
        try:
            msg = self.format(record)
            self._task.logs.append(msg)
            self._notify_fn(self._task.session_id, self._task)
        except Exception:
            pass


class TaskQueue:
    """In-process background task queue using ThreadPoolExecutor."""

    def __init__(self, max_workers: int = 2, lock: Optional[threading.RLock] = None):
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._tasks: Dict[str, TaskInfo] = {}
        self._ws_callbacks: Dict[str, List[Callable]] = {}  # session_id -> callbacks
        # Work not yet finished, per session: submitted tasks, and background
        # jobs such as preview pre-rendering. Counted by the workers
        # themselves, not by status: a cancelled task keeps running until its
        # own loop notices, and may still be writing. ``lock`` may be shared
        # with the SessionManager so that admitting a task and closing its
        # session cannot interleave.
        self._in_flight: Dict[str, int] = {}
        self._background: Dict[str, int] = {}
        self._background_cancel: Dict[str, threading.Event] = {}
        self._in_flight_guard = lock or threading.RLock()
        # A task cancelled while it worked stays "cancelled" when it returns.
        self._status_lock = threading.Lock()
        # Called with a session id once all its work has finished.
        self.on_session_idle: Optional[Callable[[str], None]] = None
        # Whether a session still accepts new tasks (the SessionManager's).
        self.admit: Optional[Callable[[str], bool]] = None

    def session_busy(self, session_id: str) -> bool:
        """Whether a task for this session is queued or still running."""
        with self._in_flight_guard:
            return self._in_flight.get(session_id, 0) > 0

    def session_active(self, session_id: str) -> bool:
        """Whether any task or background job for this session is unfinished."""
        with self._in_flight_guard:
            return bool(self._in_flight.get(session_id) or self._background.get(session_id))

    def wait_idle(self, session_id: str, timeout: float) -> bool:
        """Block until the session has no unfinished work; False on timeout."""
        deadline = time.monotonic() + timeout
        while self.session_active(session_id):
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.02)
        return True

    def start_background(self, session_id: str):
        """Count a background job for the session until it calls ``done()``.

        Returns ``(cancelled, done)``: an Event set by ``cancel_background``,
        which the job should check between steps, and the callback to call
        exactly once when it has finished (later calls are ignored).
        """
        with self._in_flight_guard:
            if not self._background.get(session_id):
                self._background_cancel[session_id] = threading.Event()
            self._background[session_id] = self._background.get(session_id, 0) + 1
            cancelled = self._background_cancel[session_id]
        finished = threading.Event()

        def done():
            if not finished.is_set():
                finished.set()
                self._work_done(session_id, self._background)

        return cancelled, done

    def cancel_background(self, session_id: str) -> None:
        with self._in_flight_guard:
            event = self._background_cancel.get(session_id)
        if event is not None:
            event.set()

    def _task_done(self, session_id: str) -> None:
        self._work_done(session_id, self._in_flight)

    def _work_done(self, session_id: str, counts: Dict[str, int]) -> None:
        with self._in_flight_guard:
            left = counts.get(session_id, 0) - 1
            if left > 0:
                counts[session_id] = left
            else:
                counts.pop(session_id, None)
            idle = not self._in_flight.get(session_id) and not self._background.get(session_id)
            if idle:
                self._background_cancel.pop(session_id, None)
        if idle and self.on_session_idle is not None:
            try:
                self.on_session_idle(session_id)
            except Exception:
                logging.getLogger(__name__).exception(
                    "Session idle callback failed for %s", session_id)

    def submit(
        self,
        session_id: str,
        task_type: str,
        fn: Callable,
        *args,
        gpu: bool = False,
        **kwargs,
    ) -> str:
        """Submit a background task. Returns task_id.

        ``gpu=True`` runs the task inside the machine-wide GPU slot: it waits
        (stage ``waiting_gpu``) while any engine on this machine uses the GPU.
        """
        task_id = uuid.uuid4().hex[:12]
        task = TaskInfo(id=task_id, session_id=session_id, task_type=task_type)

        def run():
            with LogCapture(task, self._notify):
                return fn(task, *args, **kwargs)

        def wrapper():
            try:
                body()
            finally:
                self._task_done(session_id)

        def body():
            if task.status == "cancelled":  # cancelled before a worker was free
                self._notify(session_id, task)
                return
            task.status = "running"
            if not gpu:
                task.started_at = time.time()
            self._notify(session_id, task)
            try:
                result = self._run_on_gpu(task, run) if gpu else run()
                task.result = result
                with self._status_lock:
                    if task.status != "cancelled":
                        task.progress = 100.0
                        task.status = "complete"
            except gpu_lock.GpuWaitCancelled:
                task.stage = ""
                task.message = "Cancelled while waiting for the GPU"
                task.status = "cancelled"
            except Exception as e:
                # The error boundary: the trace goes to the log (and `trace`), the person reads a
                # plain sentence. Attach the reason BEFORE flipping the status. A poller that sees
                # status == "error" must already be able to read why; otherwise it renders a failure
                # with a blank message.
                task.trace = traceback.format_exc()
                logger.error("Task %s (%s) failed: %s", task.id, task.task_type, task.trace)
                try:
                    task.error, task.error_code = describe_failure(e, task.task_type)
                except Exception:  # noqa: BLE001 - the boundary itself must never fail
                    task.error, task.error_code = f"The {task.task_type} stopped because of an internal error.", None
                task.message = task.error
                task.status = "error"
            finally:
                task.completed_at = time.time()
                self._notify(session_id, task)

        with self._in_flight_guard:
            # Checked and counted under one lock: a session being closed
            # either sees this task as busy or refuses it here.
            if self.admit is not None and not self.admit(session_id):
                raise SessionClosed(session_id)
            self._in_flight[session_id] = self._in_flight.get(session_id, 0) + 1
            self._tasks[task_id] = task
        try:
            self._executor.submit(wrapper)
        except BaseException:
            self._task_done(session_id)
            raise
        return task_id

    def _run_on_gpu(self, task: TaskInfo, run: Callable):
        """Run ``run()`` holding the machine-wide GPU slot.

        The task counts as running while it waits, but its clock
        (``started_at``) only starts once it has the GPU.
        """

        def on_wait(holder):
            who = holder.get("login") if holder else None
            message = f"Waiting for GPU — in use by {who}" if who else "Waiting for GPU"
            if task.stage != "waiting_gpu" or task.message != message:
                task.stage = "waiting_gpu"
                task.message = message
                self._notify(task.session_id, task)

        with gpu_lock.gpu_slot(
            get_current_login(),
            task.task_type,
            on_wait=on_wait,
            is_cancelled=lambda: task.status == "cancelled",
        ):
            task.stage = ""
            task.message = ""
            task.started_at = time.time()
            self._notify(task.session_id, task)
            try:
                return run()
            except BaseException as exc:
                # The traceback keeps the task's frames, and with them its
                # models and tensors, alive. Drop their locals so the memory
                # can be freed below, before the next job gets the GPU. The
                # traceback text stays intact for the error report.
                traceback.clear_frames(exc.__traceback__)
                raise
            finally:
                gpu_lock.release_gpu_memory()

    def get_task(self, task_id: str) -> Optional[TaskInfo]:
        return self._tasks.get(task_id)

    def list_tasks(self, session_ids: Optional[set] = None) -> List[TaskInfo]:
        """A snapshot of this engine's tasks (all, or those of ``session_ids``).

        Read-only: taken under the queue lock, with no side effects. The list is a
        copy; the TaskInfo objects are the live ones (read them, do not change them).
        """
        with self._in_flight_guard:
            tasks = list(self._tasks.values())
        if session_ids is None:
            return tasks
        return [t for t in tasks if t.session_id in session_ids]

    def recent_failures(self, session_id: str, limit: int) -> List[TaskInfo]:
        """This session's failed tasks, the newest first (read-only, for the assistant)."""
        with self._in_flight_guard:
            failed = [t for t in self._tasks.values()
                      if t.session_id == session_id and t.status == "error"]
        failed.sort(key=lambda t: t.completed_at or t.started_at or 0.0, reverse=True)
        return failed[:max(0, limit)]

    def latest_result(self, session_id: str, task_type: str) -> Optional[dict]:
        """The result of this session's newest complete task of ``task_type`` (read-only,
        for the assistant); failed, cancelled and running tasks are ignored."""
        with self._in_flight_guard:
            done = [t for t in self._tasks.values() if t.session_id == session_id and t.task_type == task_type
                    and t.status == "complete" and isinstance(t.result, dict)]
        if not done:
            return None
        newest = max(done, key=lambda t: t.completed_at or t.started_at or 0.0)
        return dict(newest.result)

    def cancel_task(self, task_id: str) -> bool:
        """Cancel a queued task, or ask a running one to stop.

        A task waiting for the GPU stops waiting at its next poll. A task
        that is already working stops when its own loop next checks.
        """
        task = self._tasks.get(task_id)
        with self._status_lock:
            if task and task.status in ("pending", "running"):
                if task.status == "pending":
                    task.completed_at = time.time()  # a running one settles when its work returns
                task.status = "cancelled"
                return True
        return False

    def update_progress(self, task: TaskInfo, **kwargs):
        """Update task progress and notify WebSocket listeners."""
        for k, v in kwargs.items():
            if hasattr(task, k):
                setattr(task, k, v)
        if task.total > 0:
            task.progress = 100.0 * task.current / task.total
        self._notify(task.session_id, task)

    def register_ws_callback(self, session_id: str, callback: Callable):
        if session_id not in self._ws_callbacks:
            self._ws_callbacks[session_id] = []
        self._ws_callbacks[session_id].append(callback)

    def unregister_ws_callback(self, session_id: str, callback: Callable):
        if session_id in self._ws_callbacks:
            self._ws_callbacks[session_id] = [
                cb for cb in self._ws_callbacks[session_id] if cb is not callback
            ]

    def _notify(self, session_id: str, task: TaskInfo):
        """Send task update to all WebSocket listeners for this session."""
        callbacks = self._ws_callbacks.get(session_id, [])
        msg = {
            "type": "progress" if task.status == "running" else "task_complete",
            "task_id": task.id,
            "task_type": task.task_type,
            "status": task.status,
            "progress": task.progress,
            "current": task.current,
            "total": task.total,
            "stage": task.stage,
            "condition": task.condition,
            "image_set": task.image_set,
            "message": task.message,
            "elapsed_seconds": task.elapsed,
            "logs": list(task.logs),
        }
        if task.progress_data:
            msg["data"] = task.progress_data
            task.progress_data = None  # Consume after sending
        if task.status == "complete" and task.result:
            msg["data"] = task.result
        if task.status == "error":
            msg["error"] = task.error
            msg["error_code"] = task.error_code

        for cb in callbacks:
            try:
                cb(msg)
            except Exception:
                pass
