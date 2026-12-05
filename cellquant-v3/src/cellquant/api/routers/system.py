"""System status for the status bar: this engine's jobs, the GPU and who holds it."""
from __future__ import annotations

import time
from datetime import datetime, timezone

from fastapi import APIRouter

from cellquant import system_info
from cellquant.api.dependencies import get_task_queue
from cellquant.api.schemas.system import GpuInfo, SystemStatusResponse, TaskStatusItem
from cellquant.core import gpu_lock
from cellquant.tasks.queue import TaskInfo

router = APIRouter(prefix="/system", tags=["system"])

# Finished jobs stay listed this long, so a poller sees how each one ended.
FINISHED_VISIBLE_S = 300.0

_STATES = {"pending": "queued", "running": "running", "complete": "done", "error": "failed", "cancelled": "cancelled"}


def task_state(task: TaskInfo) -> str:
    """The status bar's state; waiting for the GPU follows the rule GpuWait uses (stage or message)."""
    if task.status == "running" and (task.stage == "waiting_gpu" or task.message.startswith("Waiting for GPU")):
        return "waiting_gpu"
    return _STATES.get(task.status, "running")


def _iso(epoch: float | None) -> str | None:
    if epoch is None:
        return None
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()


@router.get("/status", response_model=SystemStatusResponse)
def system_status() -> SystemStatusResponse:
    now = time.time()
    tasks = []
    for t in get_task_queue().list_tasks():
        if t.completed_at is not None and now - t.completed_at > FINISHED_VISIBLE_S:
            continue
        tasks.append(TaskStatusItem(
            task_id=t.id,
            session_id=t.session_id,
            kind=t.task_type,
            state=task_state(t),
            progress=float(t.progress) if t.progress is not None else None,
            message=t.message or None,
            started_at=_iso(t.started_at),
        ))
    holder = gpu_lock.read_holder()
    name = system_info.gpu_name()
    return SystemStatusResponse(
        gpu=GpuInfo(name=name, available=name is not None),
        gpu_holder=(holder or {}).get("login") if holder else None,
        tasks=tasks,
    )
