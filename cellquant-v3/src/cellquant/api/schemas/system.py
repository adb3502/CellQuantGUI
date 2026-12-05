"""GET /api/v1/system/status: what the status bar shows."""
from typing import List, Literal, Optional

from pydantic import BaseModel


class GpuInfo(BaseModel):
    name: Optional[str] = None
    available: bool = False


class TaskStatusItem(BaseModel):
    task_id: str
    session_id: str
    kind: str
    state: Literal["queued", "waiting_gpu", "running", "done", "failed", "cancelled"]
    progress: Optional[float] = None
    message: Optional[str] = None
    started_at: Optional[str] = None


class SystemStatusResponse(BaseModel):
    gpu: GpuInfo
    gpu_holder: Optional[str] = None
    tasks: List[TaskStatusItem]
