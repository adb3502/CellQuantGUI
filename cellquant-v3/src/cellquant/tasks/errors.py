"""What a failed task says on screen: one plain sentence, never a traceback.

The task queue calls :func:`describe_failure` at its error boundary. The
traceback goes to the engine log and to ``TaskInfo.trace`` (read by the
assistant's "recent errors" tool), not to the person.

A failure of the GPU (CUDA, its driver, its memory) gets the code ``"gpu"``:
the pages offer to run the same job on the CPU.
"""
from __future__ import annotations

import re
from pathlib import Path

KINDS = {
    "segmentation": "segmentation",
    "quantification": "quantification",
    "tracking": "tracking",
    "video": "video analysis",
    "nellie": "mitochondria analysis",
    "training": "training",
    "export": "export",
}

# Messages from torch, cuDNN, cuBLAS and the driver when the GPU cannot be used.
_GPU = re.compile(
    r"\bCUDA\b|cuDNN|CUBLAS|cublas|cudnn|NVIDIA driver|no kernel image|Torch not compiled with CUDA"
    r"|device-side assert|CUDA_ERROR|cuda runtime|nvrtc|out of memory on device|\bGPU\b",
    re.IGNORECASE,
)
_GPU_OOM = re.compile(r"out of memory", re.IGNORECASE)

# Exceptions whose text is written for people by our own code or the OS; any
# other type (KeyError, TypeError, ...) is a defect and its text means nothing
# to the person.
_PLAIN_TYPES = (ValueError, RuntimeError, TimeoutError, ConnectionError)
_MAX_LEN = 300


def _first_line(exc: BaseException) -> str:
    text = str(exc).strip()
    return text.splitlines()[0].strip() if text else ""


def _looks_plain(text: str) -> bool:
    return (0 < len(text) <= _MAX_LEN and "Traceback" not in text and 'File "' not in text
            and not text.startswith(("<", "{", "[")))


def _is_gpu_failure(exc: BaseException) -> bool:
    name = type(exc).__name__
    if name in ("OutOfMemoryError", "CudaError", "CUDARuntimeError", "CUDADriverError"):
        return True
    module = type(exc).__module__ or ""
    if module.startswith(("torch.cuda", "cupy")):
        return True
    return isinstance(exc, (RuntimeError, AssertionError, OSError)) and bool(_GPU.search(str(exc)))


def describe_failure(exc: BaseException, task_type: str) -> tuple[str, str | None]:
    """``(sentence, code)`` for a task that raised ``exc``. ``code`` is ``"gpu"`` when the GPU failed
    (the page then offers the CPU), ``"memory"`` when the computer ran out of memory, else None."""
    kind = KINDS.get(task_type, task_type or "task")
    line = _first_line(exc)
    if _is_gpu_failure(exc):
        reason = line if _looks_plain(line) else type(exc).__name__
        if _GPU_OOM.search(line):
            return (f"The GPU ran out of memory during the {kind} ({reason}). Run it on the CPU, or with "
                    f"fewer or smaller images at once.", "gpu")
        return (f"The GPU could not be used for the {kind} ({reason}). Untick “Use GPU” to run it "
                f"on the CPU.", "gpu")
    if isinstance(exc, MemoryError):
        return (f"The computer ran out of memory during the {kind}. Close other programs, or analyse fewer "
                f"images at once.", "memory")
    if isinstance(exc, ImportError):
        what = getattr(exc, "name", None) or line
        return (f"Part of the analysis software could not be loaded ({what}). Reinstalling CellQuant "
                f"should fix this.", None)
    if isinstance(exc, FileNotFoundError):
        name = Path(exc.filename).name if getattr(exc, "filename", None) else line
        return f"A file the {kind} needs was not found: {name}.", None
    if isinstance(exc, PermissionError):
        name = Path(exc.filename).name if getattr(exc, "filename", None) else "a file"
        return (f"The {kind} could not open {name}: it may be open in another program, or this account "
                f"may not be allowed to change it.", None)
    if isinstance(exc, OSError) and _looks_plain(line):
        return f"The {kind} stopped: {line}", None
    own = (type(exc).__module__ or "").startswith("cellquant")
    if (own or isinstance(exc, _PLAIN_TYPES)) and _looks_plain(line):
        return line, None
    return (f"The {kind} stopped because of an internal error ({type(exc).__name__}). The details are in "
            f"the engine log.", None)
