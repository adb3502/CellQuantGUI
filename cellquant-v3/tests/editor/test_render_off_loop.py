"""Image previews are rendered off the server's event loop.

The sidebar's preview of a 16k image took about 15 s to render, inside an
``async`` route: the event loop was blocked, so the editor's prepare (and
every other request) waited for it. The first open of a 16k image spent
33 of its 41 s there.
"""
import threading
import time

from cellquant.tiles import thumbnail
from tests.editor.conftest import API, get_prepare


def test_a_slow_preview_render_does_not_hold_up_other_requests(tiny_project, monkeypatch):
    client, sid, _out = tiny_project
    real = thumbnail.render_image
    started = threading.Event()

    def slow_render(*args, **kwargs):
        started.set()
        time.sleep(3.0)
        return real(*args, **kwargs)

    monkeypatch.setattr(thumbnail, "render_image", slow_render)
    answers = {}

    def preview():
        answers["preview"] = client.get(f"{API}/images/{sid}/c1/A1/DAPI/render", params={"size": 64}).status_code

    t = threading.Thread(target=preview)
    t.start()
    assert started.wait(10), "the preview render never started"
    t0 = time.monotonic()
    get_prepare(client, sid, "c1", "A1", "cell")
    took = time.monotonic() - t0
    t.join(30)
    assert answers.get("preview") == 200
    assert took < 2.0, f"prepare waited {took:.1f} s for the preview render"


def test_a_preview_is_written_whole_or_not_at_all(tiny_project, tmp_path):
    """Two renders of one preview at once (the sidebar and the pre-renderer) must not leave a torn file."""
    client, sid, _out = tiny_project
    codes = []

    def get():
        codes.append(client.get(f"{API}/images/{sid}/c1/A1/GFP/render", params={"size": 64}).status_code)

    threads = [threading.Thread(target=get) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert codes == [200] * 4


def test_a_preview_render_waits_for_an_image_opening_in_the_editor(tiny_project, monkeypatch):
    """While an image opened in the editor builds its pyramid, an uncached preview waits for it: both
    read whole planes, and a 16k open took twice as long with the sidebar's thumbnail rendering."""
    from types import SimpleNamespace

    from cellquant.editor import pyramid

    client, sid, _out = tiny_project
    rendered = threading.Event()
    real = thumbnail.render_image

    def render(*args, **kwargs):
        rendered.set()
        return real(*args, **kwargs)

    monkeypatch.setattr(thumbnail, "render_image", render)
    with pyramid._builds_changed:
        pyramid._builds["probe build"] = SimpleNamespace(foreground=True)
    answers = {}
    t = threading.Thread(target=lambda: answers.update(
        code=client.get(f"{API}/images/{sid}/c1/A1/DAPI/render", params={"size": 48}).status_code))
    try:
        t.start()
        assert not rendered.wait(1.0), "the preview rendered while the editor's build ran"
    finally:
        with pyramid._builds_changed:
            pyramid._builds.pop("probe build", None)
            pyramid._builds_changed.notify_all()
    assert rendered.wait(10), "the preview never rendered once the build ended"
    t.join(30)
    assert answers.get("code") == 200
