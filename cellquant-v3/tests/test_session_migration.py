"""Saved channel settings from before the Nucleus / Cytoplasm measurements
existed (plan 2026-12-04, Task 5).

Earlier versions saved ``isNuclearQuant`` on the nuclear stain and
``isCytoQuant`` on brightfield by default; nothing measured them. Those were
defaults, not choices: they are reset to off once, and the saved file then
records that the reset happened, so later choices are kept."""
import json

from cellquant.sessions.channel_roles import ROLES_FILE, read_roles, write_roles

OLD = [
    {"suffix": "w1", "role": "nuclear", "name": "DAPI/Hoechst", "quantify": False, "isMitochondrial": False,
     "isNuclearQuant": True, "isCytoQuant": False, "excluded": False},
    {"suffix": "w2", "role": "marker", "name": "TOM20", "quantify": True, "isMitochondrial": True,
     "isNuclearQuant": False, "isCytoQuant": False, "excluded": False},
    {"suffix": "w3", "role": "whole_cell", "name": "Brightfield", "quantify": False, "isMitochondrial": False,
     "isNuclearQuant": False, "isCytoQuant": True, "excluded": False},
]


def _folder(tmp_path):
    folder = tmp_path / "Saini Lab" / "plate 1"
    folder.mkdir(parents=True)
    return folder


def test_saved_session_with_old_default_ticks_is_reset_once(tmp_path):
    folder = _folder(tmp_path)
    path = folder / ROLES_FILE
    path.write_text(json.dumps(OLD), encoding="utf-8")
    before = path.read_bytes()
    roles = read_roles(path)
    assert [(r["isNuclearQuant"], r["isCytoQuant"]) for r in roles] == [(False, False)] * 3
    # everything else is kept as saved
    assert [{k: v for k, v in r.items() if k not in ("isNuclearQuant", "isCytoQuant")} for r in roles] == \
        [{k: v for k, v in r.items() if k not in ("isNuclearQuant", "isCytoQuant")} for r in OLD]
    assert path.read_bytes() == before  # reading never writes (read-only projects too)
    write_roles(path, roles)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["nuc_cyto_defaults_reset"] is True and saved["roles"] == roles


def test_reset_does_not_run_again_and_keeps_later_choices(tmp_path):
    folder = _folder(tmp_path)
    path = folder / ROLES_FILE
    path.write_text(json.dumps(OLD), encoding="utf-8")
    roles = read_roles(path)
    roles[1]["isNuclearQuant"] = True    # the person's own choice, after the reset
    roles[1]["isCytoQuant"] = True
    write_roles(path, roles)
    again = read_roles(path)
    assert again[1]["isNuclearQuant"] is True and again[1]["isCytoQuant"] is True
    assert again == roles


def test_missing_or_unreadable_file_gives_none(tmp_path):
    folder = _folder(tmp_path)
    path = folder / ROLES_FILE
    assert read_roles(path) is None
    path.write_text("{not json", encoding="utf-8")
    assert read_roles(path) is None
    path.write_text(json.dumps({"something": "else"}), encoding="utf-8")
    assert read_roles(path) is None


def test_the_routes_use_the_migration(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import asyncio

    from cellquant.api.routers import experiments

    folder = _folder(tmp_path)
    (folder / ROLES_FILE).write_text(json.dumps(OLD), encoding="utf-8")
    session = SimpleNamespace(experiment_path=str(folder))
    monkeypatch.setattr(experiments, "get_session", lambda sid: session)
    loaded = asyncio.run(experiments.load_channel_roles("s"))["roles"]
    assert not any(r["isNuclearQuant"] or r["isCytoQuant"] for r in loaded)
    asyncio.run(experiments.save_channel_roles("s", {"roles": loaded}))
    assert json.loads((folder / ROLES_FILE).read_text(encoding="utf-8"))["nuc_cyto_defaults_reset"] is True
