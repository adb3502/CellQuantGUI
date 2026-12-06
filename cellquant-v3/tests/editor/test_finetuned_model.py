"""A lab's fine-tuned model is the model that segments, from the picker to CellposeEngine.

The Segmentation page sends ``model_type`` (the model's name) and
``custom_model_path`` (the path the model list gave it). The engine must be
built with that model's weights file, which the engine resolves itself from
its model library (never a path taken from the request on trust), and the run
record must say which weights ran.
"""
import hashlib
import json

import pytest

from cellquant.core.segmentation import finetune
from tests.editor.conftest import API
from tests.editor.stale_helpers import last_run, wait_task

SEG = {"model_type": "cpsam", "use_gpu": False, "diameter": 30.0, "segmentation_suffixes": ["GFP"]}


@pytest.fixture
def library(tmp_path, monkeypatch):
    """A model library with one fine-tuned model, ``senescent_v2``."""
    lib = tmp_path / "model library"
    monkeypatch.setattr(finetune, "MODEL_LIBRARY", lib)
    folder = lib / "senescent_v2"
    folder.mkdir(parents=True)
    weights = folder / "models" / "senescent_v2"
    weights.parent.mkdir()
    weights.write_bytes(b"fine-tuned weights " * 1000)
    (folder / "metadata.json").write_text(json.dumps({
        "name": "senescent_v2", "path": str(weights), "base_model": "cpsam", "n_training_images": 12,
        "created_at": 1764720000.0}),
        encoding="utf-8")
    return weights


def run(client, sid, **body):
    r = client.post(f"{API}/segmentation/run", json={"session_id": sid, **SEG, **body})
    return r


def test_a_picked_fine_tuned_model_is_the_one_the_engine_loads(tiny_project, stub_cellpose, library):
    client, sid, out = tiny_project
    r = run(client, sid, model_type="senescent_v2", custom_model_path=str(library))
    assert r.status_code == 200, r.text
    assert wait_task(r.json()["task_id"]).status == "complete"
    seg_engines = [e for e in stub_cellpose.engines if e["model_type"] != "nuclei"]
    assert seg_engines == [{"model_type": "senescent_v2", "custom_model_path": str(library)}]
    model = last_run(out, "segmentation")["model"]
    assert model["used"] == str(library) and model["substituted"] is False
    assert model["weights"] == {"name": "senescent_v2", "file": str(library),
                                "sha256": hashlib.sha256(library.read_bytes()).hexdigest()}


def test_the_model_is_found_by_name_without_a_path(tiny_project, stub_cellpose, library):
    client, sid, out = tiny_project
    r = run(client, sid, model_type="senescent_v2")
    assert r.status_code == 200, r.text
    wait_task(r.json()["task_id"])
    assert {"model_type": "senescent_v2", "custom_model_path": str(library)} in stub_cellpose.engines


def test_a_per_condition_fine_tuned_model_is_loaded_too(tiny_project, stub_cellpose, library):
    client, sid, out = tiny_project
    r = run(client, sid, condition_overrides={"c2": {"model_type": "senescent_v2"}})
    assert r.status_code == 200, r.text
    wait_task(r.json()["task_id"])
    assert {"model_type": "senescent_v2", "custom_model_path": str(library)} in stub_cellpose.engines
    assert last_run(out, "segmentation")["images"]["c2/A1"]["used"] == str(library)


@pytest.mark.parametrize("bad", ["elsewhere", "traversal", "other name"])
def test_a_path_from_the_request_is_never_trusted(tiny_project, stub_cellpose, library, tmp_path, bad):
    client, sid, out = tiny_project
    planted = tmp_path / "planted weights"
    planted.write_bytes(b"x")
    path = {"elsewhere": str(planted),
            "traversal": str(library.parent / ".." / ".." / ".." / "planted weights"),
            "other name": str(library)}[bad]
    name = "cyto3" if bad == "other name" else "senescent_v2"
    r = run(client, sid, model_type=name, custom_model_path=path)
    assert r.status_code == 400 and "model" in r.json()["detail"].lower()
    assert stub_cellpose.engines == []


def test_an_unknown_fine_tuned_name_is_refused(tiny_project, stub_cellpose, library):
    client, sid, _ = tiny_project
    r = run(client, sid, model_type="no_such_model", custom_model_path=str(library.parent / "x"))
    assert r.status_code == 400
    assert stub_cellpose.engines == []


def test_the_path_the_model_list_gives_is_accepted(tiny_project, stub_cellpose, library):
    """What the Segmentation page sends: the name and the path from GET /training/models."""
    client, sid, _ = tiny_project
    listed = client.get(f"{API}/training/models").json()["models"]
    assert [m["name"] for m in listed] == ["senescent_v2"]
    r = run(client, sid, model_type="senescent_v2", custom_model_path=listed[0]["path"])
    assert r.status_code == 200, r.text
    wait_task(r.json()["task_id"])
    assert {"model_type": "senescent_v2", "custom_model_path": str(library)} in stub_cellpose.engines


def test_weights_outside_their_model_folder_are_never_loaded(tiny_project, stub_cellpose, library, tmp_path):
    client, sid, _ = tiny_project
    planted = tmp_path / "planted weights"
    planted.write_bytes(b"x")
    meta = library.parents[1] / "metadata.json"
    meta.write_text(json.dumps({"name": "senescent_v2", "path": str(planted)}), encoding="utf-8")
    r = run(client, sid, model_type="senescent_v2")
    assert r.status_code == 400
    assert stub_cellpose.engines == []


def test_cellpose_engine_loads_the_file_it_is_given(monkeypatch, library):
    """The last step, unchanged: CellposeEngine hands Cellpose the weights file
    (with only a name, Cellpose 4 loads Cellpose-SAM for any name it does not know)."""
    from cellquant.core.segmentation import cellpose_engine as ce

    loaded = []

    class FakeModel:
        def __init__(self, gpu=False, pretrained_model="cpsam"):
            loaded.append(pretrained_model)

    monkeypatch.setattr(ce.models, "CellposeModel", FakeModel)
    ce.CellposeEngine("senescent_v2", use_gpu=False, custom_model_path=str(library)).model
    assert loaded == [str(library)]


def test_a_built_in_model_run_is_unchanged(tiny_project, stub_cellpose, library):
    client, sid, out = tiny_project
    r = run(client, sid)
    assert r.status_code == 200, r.text
    wait_task(r.json()["task_id"])
    assert [e for e in stub_cellpose.engines if e["model_type"] != "nuclei"] == \
        [{"model_type": "cpsam", "custom_model_path": None}]
    assert "weights" not in last_run(out, "segmentation")["model"]


def test_cellpose_runs_cellpose_sam_for_a_model_name_it_does_not_know(monkeypatch, caplog):
    """Why the fix mattered (verdict in the Task 10 report, lab note section 9): before 6ebb078
    the engine was built with the fine-tuned model's *name* and no file. Cellpose 4 treats a
    name it does not know as Cellpose-SAM and only logs a warning. The network and its weights
    are replaced here, so nothing is downloaded or loaded."""
    models = pytest.importorskip("cellpose.models")
    loaded = []

    class Net:
        def __init__(self, *a, **k):
            pass

        def to(self, device):
            return self

        def load_model(self, path, device=None):
            loaded.append(str(path))

    monkeypatch.setattr(models, "Transformer", Net)
    monkeypatch.setattr(models, "cache_CPSAM_model_path", lambda: None, raising=False)
    model = models.CellposeModel(gpu=False, pretrained_model="senescent_v2")
    assert len(loaded) == 1 and loaded[0].replace("\\", "/").endswith("/cpsam")
    assert str(model.pretrained_model).replace("\\", "/").endswith("/cpsam")
