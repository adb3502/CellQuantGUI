"""Fixtures of the live-app tests (the smoke and perf tests): one launched app per module, the analysed
project, and fresh launches. The harness itself is `harness.py`."""
import contextlib
import os
import subprocess

import pytest

from tests.desktop.harness import MODELS, App, Project, _create_admin, _live_skip_reason, _real_dataset, _stale, \
    copy_subset, sign_in_or_set_up, wait_for_the_slot


@contextlib.contextmanager
def _models_junction(root):
    """The dev engine looks for model weights in <data dir>\\models; a junction shares the built ones without
    copying 1.2 GB. Removed with os.rmdir, which unlinks a junction and never recurses."""
    models = root / "data" / "models"
    try:
        if (MODELS / "cpsam").exists() and not models.exists():
            models.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["cmd", "/c", "mklink", "/J", str(models), str(MODELS)], check=True, capture_output=True)
        yield
    finally:
        if models.exists():
            os.rmdir(models)


def _slot_or_skip():
    if _stale():
        pytest.skip(_stale())
    running = wait_for_the_slot()
    if running:
        pytest.skip(f"CellQuant.exe is already running (pid {running}); the app is single-instance"
                    " (CELLQUANT_WAIT_FOR_SLOT=<seconds> waits for it)")


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    _slot_or_skip()
    root = tmp_path_factory.mktemp("cq smoke")  # a path with a space, as on real machines
    launched = None
    with _models_junction(root):
        try:
            launched = App(root)  # cleans up after itself if it fails
            yield launched
        finally:
            if launched is not None:
                launched.close()


@pytest.fixture
def fresh_app(app):
    """A factory: `fresh_app(browser_args=[...])` closes the module's app (the app is single-instance) and
    launches a new instance on the same data, cache and webview profile, signed in. After the test the new
    instance is closed and the module's app is launched again (signed in) for the tests after it."""
    launched = []

    def launch(browser_args: list[str] = []) -> App:  # noqa: B006 (never mutated)
        app.close()
        for earlier in launched:
            earlier.close()
        fresh = App(app.root, browser_args)
        launched.append(fresh)
        sign_in_or_set_up(fresh.page)
        return fresh

    yield launch
    for instance in launched:
        instance.close()
    if launched:
        app.relaunch()
        sign_in_or_set_up(app.page)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    """The dataset the live tests copy from (never used in place)."""
    real = _real_dataset()
    if real is not None:
        return real
    from tests.desktop.synthetic_dataset import write_synthetic_dataset

    return write_synthetic_dataset(tmp_path_factory.mktemp("cq synthetic dataset"))


@pytest.fixture(scope="module")
def project(app, dataset):
    """Two images copied to the temp dir, scanned and analysed through the UI."""
    reason = _live_skip_reason()
    if reason:
        pytest.skip(reason)
    page = app.page
    # Run on its own (-k), nothing has signed in yet: do the first-run setup here.
    page.wait_for("document.querySelector('a[href=\"/experiment\"]')"
                  " || document.querySelector('h2.form-title')?.innerText.includes('Create the administrator account')",
                  "the app or its first-run setup", timeout=90)
    if not page.eval("!!document.querySelector('a[href=\"/experiment\"]')"):
        _create_admin(page)
    folder = app.root / "my data" / "test dataset"  # a copy, in a path with spaces
    assert copy_subset(dataset, folder) == 2
    assert page.open_project(folder) == 2

    page.eval("document.querySelector('a[href=\"/segmentation\"]').click()")
    page.wait_for("[...document.querySelectorAll('button')].some(b => b.innerText.trim().startsWith('Run analysis') && !b.disabled)",
                  "the Run analysis button")
    page.click_text("button", "Run analysis")
    page.wait_for("[...document.querySelectorAll('[role=alertdialog] button')].some(b => b.innerText.trim() === 'Run analysis')",
                  "the confirmation dialog")
    page.click_text("[role=alertdialog] button", "Run analysis")  # the dialog is portalled to the end of the body
    page.wait_for("/Quantification complete: \\d+ cells, \\d+ removed by QC, \\d+ flagged as outliers/.test(document.body.innerText)",
                  "segmentation and quantification to finish", timeout=600)
    return Project(folder)
