"""GET .../metadata: the Inspector's bit depth is the file's own, not the working copy's."""
import numpy as np
import pytest
import tifffile
from fastapi.testclient import TestClient

from cellquant.api.app import create_app
from cellquant.api.dependencies import get_session_manager
from cellquant.auth import current, database

API = "/api/v1"
TOKEN = "metadata-test-launch-token-0123456789"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("CELLQUANT_DATA_DIR", str(tmp_path / "data dir"))
    monkeypatch.setenv("CELLQUANT_CACHE_DIR", str(tmp_path / "local cache"))
    for var in ("CELLQUANT_DB", "JWT_SECRET", "CELLQUANT_ADMIN_USER", "CELLQUANT_ADMIN_PASS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("CELLQUANT_LAUNCH_TOKEN", TOKEN)
    database._WAL_ENABLED.clear()
    with TestClient(create_app(), headers={"X-CellQuant-Launch": TOKEN}) as c:
        r = c.post(f"{API}/auth/setup",
                   json={"username": "bob", "email": "bob@example.com", "password": "correct-horse"})
        assert r.status_code == 200, r.text
        c.headers["Authorization"] = f"Bearer {r.json()['access_token']}"
        yield c
    current.set_current_login(None)


def test_bit_depth_is_the_stored_one_for_8_16_and_32_bit_files(client, tmp_path):
    root = tmp_path / "Saini Lab" / "bits"
    (root / "ctrl").mkdir(parents=True)
    rng = np.random.default_rng(3)
    tifffile.imwrite(root / "ctrl" / "s1_DNA.tif", rng.integers(0, 255, (40, 60)).astype(np.uint8))
    tifffile.imwrite(root / "ctrl" / "s1_Actin.tif", rng.integers(0, 4000, (40, 60)).astype(np.uint16))
    tifffile.imwrite(root / "ctrl" / "s1_Mito.tif", rng.random((40, 60)).astype(np.float32))
    r = client.post(f"{API}/experiments/scan", json={"path": str(root)})
    assert r.status_code == 200, r.text
    sid = r.json()["session_id"]
    try:
        got = {}
        for ch in ("DNA", "Actin", "Mito"):
            m = client.get(f"{API}/images/{sid}/ctrl/s1/{ch}/metadata")
            assert m.status_code == 200, m.text
            got[ch] = m.json()
        assert (got["DNA"]["width"], got["DNA"]["height"]) == (60, 40)
        assert got["DNA"]["dtype"] == "uint8"  # was reported as float32 (32-bit)
        assert got["DNA"]["working_dtype"] == "float32"  # measured on a float copy
        assert got["Actin"]["dtype"] == got["Actin"]["working_dtype"] == "uint16"
        assert got["Mito"]["dtype"] == "float32"
    finally:
        get_session_manager().release_all_locks()
