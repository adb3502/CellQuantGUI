"""No screen shows a Python traceback: the task queue's error boundary turns a failure into one plain
sentence (tasks.errors), logs the traceback, and marks GPU failures so the page can offer the CPU."""
import logging
import time

import pytest

from cellquant.tasks.errors import describe_failure
from cellquant.tasks.queue import TaskQueue


def _settled(queue, task_id, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        task = queue.get_task(task_id)
        if task and task.completed_at is not None:
            return task
        time.sleep(0.02)
    raise AssertionError("the task never settled")


class CudaLike(RuntimeError):
    pass


@pytest.mark.parametrize("exc, code, words", [
    (RuntimeError("CUDA error: no kernel image is available for execution on the device"), "gpu",
     ["GPU could not be used", "no kernel image", "Use GPU", "CPU"]),
    (AssertionError("Torch not compiled with CUDA enabled"), "gpu", ["GPU could not be used", "CPU"]),
    (RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"), "gpu", ["GPU ran out of memory", "CPU"]),
    (MemoryError(), "memory", ["ran out of memory"]),
    (ImportError("cannot import torch", name="torch"), None, ["could not be loaded", "torch"]),
    (FileNotFoundError(2, "No such file", r"C:\data\plate 1\A1_w1.tif"), None, ["not found", "A1_w1.tif"]),
    (PermissionError(13, "Access is denied", r"C:\data\out\results.parquet"), None, ["results.parquet", "another program"]),
    (ValueError("No image sets were found in this folder."), None, ["No image sets were found in this folder."]),
    (KeyError("marker_channel"), None, ["internal error (KeyError)", "engine log"]),
    (TypeError("unsupported operand type(s) for +: 'NoneType' and 'int'"), None, ["internal error (TypeError)"]),
    (RuntimeError("line one\nTraceback (most recent call last):\n  File \"x.py\""), None, ["line one"]),
])
def test_every_failure_is_one_plain_sentence(exc, code, words):
    text, got = describe_failure(exc, "segmentation")
    assert got == code
    for w in words:
        assert w in text, (w, text)
    assert "Traceback" not in text and 'File "' not in text and "\n" not in text


def test_the_boundary_logs_the_trace_and_shows_a_sentence(caplog):
    queue = TaskQueue(max_workers=1)

    def boom(task):
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    with caplog.at_level(logging.ERROR, logger="cellquant.tasks.queue"):
        task = _settled(queue, queue.submit("sess-gpu", "segmentation", boom))
    assert task.status == "error" and task.error_code == "gpu"
    assert task.message == task.error and "Traceback" not in task.error
    assert "Untick \u201cUse GPU\u201d to run it on the CPU" in task.error
    assert "Traceback" in task.trace and "boom" in task.trace
    assert any("Traceback" in r.getMessage() and task.id in r.getMessage() for r in caplog.records)


def test_the_websocket_message_carries_the_sentence_and_the_code():
    queue = TaskQueue(max_workers=1)
    seen = []
    queue.register_ws_callback("sess-ws", seen.append)

    def boom(task):
        raise KeyError("x")

    _settled(queue, queue.submit("sess-ws", "quantification", boom))
    final = [m for m in seen if m["type"] == "task_complete"][-1]
    assert final["status"] == "error" and final["error_code"] is None
    assert final["error"] == final["message"] and "Traceback" not in final["error"]
    assert "quantification stopped because of an internal error (KeyError)" in final["error"]
