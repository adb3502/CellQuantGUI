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
    error: Optional[str] = None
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

    def __init__(self, max_workers: int = 2):
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._tasks: Dict[str, TaskInfo] = {}
        self._ws_callbacks: Dict[str, List[Callable]] = {}  # session_id -> callbacks
        # Submitted tasks whose worker has not finished, per session. Counted
        # by the worker itself, not by status: a cancelled task keeps running
        # until its own loop notices, and may still be writing.
        self._in_flight: Dict[str, int] = {}
        self._in_flight_guard = threading.Lock()
        # Called with a session id once its last in-flight task has finished.
        self.on_session_idle: Optional[Callable[[str], None]] = None

    def session_busy(self, session_id: str) -> bool:
        """Whether a task for this session is queued or still running."""
        with self._in_flight_guard:
            return self._in_flight.get(session_id, 0) > 0

    def _task_done(self, session_id: str) -> None:
        with self._in_flight_guard:
            left = self._in_flight.get(session_id, 0) - 1
            if left > 0:
                self._in_flight[session_id] = left
            else:
                self._in_flight.pop(session_id, None)
        if left <= 0 and self.on_session_idle is not None:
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
        self._tasks[task_id] = task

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
                task.progress = 100.0
                task.status = "complete"
            except gpu_lock.GpuWaitCancelled:
                task.stage = ""
                task.message = "Cancelled while waiting for the GPU"
                task.status = "cancelled"
            except Exception as e:
                # Attach the reason BEFORE flipping the status. A poller that
                # sees status == "error" must already be able to read why;
                # otherwise it renders a failure with a blank message.
                task.error = traceback.format_exc()
                task.message = str(e)
                task.status = "error"
            finally:
                task.completed_at = time.time()
                self._notify(session_id, task)

        with self._in_flight_guard:
            self._in_flight[session_id] = self._in_flight.get(session_id, 0) + 1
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

    def cancel_task(self, task_id: str) -> bool:
        """Cancel a queued task, or ask a running one to stop.

        A task waiting for the GPU stops waiting at its next poll. A task
        that is already working stops when its own loop next checks.
        """
        task = self._tasks.get(task_id)
        if task and task.status in ("pending", "running"):
            task.status = "cancelled"
            task.completed_at = time.time()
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

        for cb in callbacks:
            try:
                cb(msg)
            except Exception:
                pass
