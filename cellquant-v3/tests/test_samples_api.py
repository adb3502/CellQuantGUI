"""POST /api/v1/samples/copy: the bundled sample experiment is copied into a new folder."""
from pathlib import Path

import numpy as np
import pytest
import tifffile
from fastapi.testclient import TestClient

from cellquant.api.app import create_app
from cellquant.api.routers import samples
from cellquant.auth import current, database

API = "/api/v1"
TOKEN = "samples-test-launch-token-0123456789"
HEADER = "X-CellQuant-Launch"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("CELLQUANT_DATA_DIR", str(tmp_path / "data dir"))
    monkeypatch.setenv("CELLQUANT_CACHE_DIR", str(tmp_path / "local cache"))
    for var in ("CELLQUANT_DB", "JWT_SECRET", "CELLQUANT_ADMIN_USER", "CELLQUANT_ADMIN_PASS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("CELLQUANT_LAUNCH_TOKEN", TOKEN)
    database._WAL_ENABLED.clear()
    with TestClient(create_app(), headers={HEADER: TOKEN}) as c:
        r = c.post(f"{API}/auth/setup",
                   json={"username": "bob", "email": "bob@example.com", "password": "correct-horse"})
        assert r.status_code == 200, r.text
        c.headers["Authorization"] = f"Bearer {r.json()['access_token']}"
        yield c
    current.set_current_login(None)


@pytest.fixture
def fake_sample(tmp_path, monkeypatch):
    root = tmp_path / "bundled sample"
    for cond in ("DMSO", "BAY-87-2243"):
        (root / cond).mkdir(parents=True)
        for ch in ("DNA", "Actin", "Mito"):
            tifffile.imwrite(root / cond / f"u2os1_{ch}.tif", np.zeros((8, 8), np.uint16))
    (root / "README.txt").write_text("credit", encoding="utf-8")
    monkeypatch.setattr(samples, "SAMPLE_ROOT", root)
    return root


def test_copy_makes_a_new_folder_each_time(client, fake_sample, tmp_path):
    dest = tmp_path / "Saini Lab" / "my data"
    dest.mkdir(parents=True)
    r = client.post(f"{API}/samples/copy", json={"destination": str(dest)})
    assert r.status_code == 200, r.text
    body = r.json()
    assert Path(body["path"]) == dest / "CellQuant sample images"
    assert body["conditions"] == 2 and body["files"] == 6
    assert (dest / "CellQuant sample images" / "BAY-87-2243" / "u2os1_Mito.tif").is_file()

    again = client.post(f"{API}/samples/copy", json={"destination": str(dest)})
    assert again.status_code == 200
    assert Path(again.json()["path"]) == dest / "CellQuant sample images (2)"


def test_copy_refuses_a_missing_or_relative_folder(client, fake_sample, tmp_path):
    r = client.post(f"{API}/samples/copy", json={"destination": str(tmp_path / "not there")})
    assert r.status_code == 400
    assert "exists" in r.json()["detail"]
    r = client.post(f"{API}/samples/copy", json={"destination": "relative folder"})
    assert r.status_code == 400


def test_copy_needs_a_signed_in_user(client, fake_sample, tmp_path):
    del client.headers["Authorization"]
    r = client.post(f"{API}/samples/copy", json={"destination": str(tmp_path)})
    assert r.status_code == 401


def test_the_bundled_sample_is_laid_out_as_an_experiment():
    root = samples.SAMPLE_ROOT
    conditions = sorted(p.name for p in root.iterdir() if p.is_dir())
    assert conditions == ["BAY-87-2243", "DMSO"]
    for cond in conditions:
        tiffs = sorted((root / cond).glob("*.tif"))
        assert len(tiffs) == 9  # three image sets x DNA, Actin, Mito
        assert {t.name.rsplit("_", 1)[1] for t in tiffs} == {"DNA.tif", "Actin.tif", "Mito.tif"}
        for t in tiffs:
            a = tifffile.imread(t)
            # 16-bit on disk, so the Inspector reports the true bit depth; fields of about 1024 px.
            assert a.dtype == np.uint16 and a.shape == (1024, 1024), (t.name, a.dtype, a.shape)
    assert "CC0" in (root / "README.txt").read_text(encoding="utf-8")


def test_the_copied_sample_scans_as_two_conditions_of_three_channels(client, tmp_path):
    from cellquant.api.dependencies import get_session_manager

    dest = tmp_path / "Saini Lab"
    dest.mkdir()
    copied = client.post(f"{API}/samples/copy", json={"destination": str(dest)}).json()["path"]
    r = client.post(f"{API}/experiments/scan", json={"path": copied})
    try:
        assert r.status_code == 200, r.text
        body = r.json()
        assert sorted(c["name"] for c in body["conditions"]) == ["BAY-87-2243", "DMSO"]
        assert all(c["n_image_sets"] == 3 for c in body["conditions"])
        det = body["detection"]
        assert sorted(det["channel_suffixes"]) == ["Actin", "DNA", "Mito"]
        assert det["n_incomplete"] == 0
        assert det["suggested_nuclear"] == "DNA"
        assert det["suggested_cyto"] == "Actin"
        # A marker channel: the default run quantifies the channels with the marker role.
        assert det["suggested_markers"] == ["Mito"]
    finally:
        get_session_manager().release_all_locks()
