"""Smoke test run BY the packaged engine's own interpreter (see build-engine.ps1).

Proves, without network and without reading the user's profile, that the engine
imports, sees the GPU, and finds the bundled Cellpose-SAM weights through
CELLPOSE_LOCAL_MODELS_PATH. Prints one JSON object on success.
"""
import json
import os
import socket
import sys
from pathlib import Path


def _no_network(*_a, **_k):
    raise RuntimeError("network access attempted during engine smoke test")


def main() -> int:
    models_dir = Path(os.environ["CELLPOSE_LOCAL_MODELS_PATH"]).resolve()
    home = Path.home().resolve()
    if (home / ".cellpose").exists():
        print(f"refusing to run: {home}\\.cellpose exists; point USERPROFILE at an empty dir", file=sys.stderr)
        return 2

    # Any download attempt (Cellpose fetches missing weights) now fails loudly.
    socket.socket.connect = _no_network
    socket.create_connection = _no_network
    socket.getaddrinfo = _no_network

    import cellpose
    import torch
    import cellquant
    import cellquant.api.app  # noqa: F401  (every router must import without napari/Qt)
    from cellpose import models

    weights = Path(models.cache_CPSAM_model_path()).resolve()
    assert weights == models_dir / "cpsam", f"weights resolved to {weights}, expected {models_dir / 'cpsam'}"
    assert models.MODEL_DIR.resolve() == models_dir
    assert weights.stat().st_size > 1_000_000_000, "cpsam weights look truncated"
    assert not (home / ".cellpose").exists(), "Cellpose touched the user profile"

    # torch's DLL dependencies must come from the engine folder, not System32 or PATH.
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetModuleHandleW.restype = wintypes.HMODULE
    k32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    handle = k32.GetModuleHandleW("msvcp140.dll")
    assert handle, "msvcp140.dll is not loaded after importing torch"
    buf = ctypes.create_unicode_buffer(1024)
    k32.GetModuleFileNameW(wintypes.HMODULE(handle), buf, 1024)
    assert Path(buf.value).resolve().parent == Path(sys.prefix).resolve(), f"msvcp140.dll loaded from {buf.value}"

    cuda = bool(torch.cuda.is_available())
    if cuda:
        model = models.CellposeModel(gpu=True)  # loads the bundled weights onto the GPU
        assert model.gpu, "CellposeModel did not use the GPU"

    import nellie.run  # noqa: F401  (lazy import in the nellie wrapper)

    # The AI assistant: the SDK imports, the provider builds, and the knowledge
    # base and system prompt load from the installed package (not a source tree).
    import anthropic
    from cellquant.ai.kb import load_kb, render_kb
    from cellquant.ai.prompt import core_rules
    from cellquant.ai.providers.anthropic_api import AnthropicApiProvider
    from cellquant.ai.providers.claude_cli import load_probe

    kb = load_kb()
    assert len(kb.params) > 50 and kb.controls and render_kb(kb), "knowledge base did not load"
    assert "untrusted_data" in core_rules(), "system prompt did not load"
    assert load_probe().stream_json_ok, "cli_probe.json missing"
    AnthropicApiProvider()

    print(json.dumps({
        "python": sys.version.split()[0],
        "prefix": sys.prefix,
        "cellquant": cellquant.__version__,
        "torch": torch.__version__,
        "cellpose": cellpose.version,
        "cuda": cuda,
        "weights": str(weights),
        "anthropic": anthropic.__version__,
        "kb_version": kb.version,
    }))
    return 0 if cuda else 3


if __name__ == "__main__":
    sys.exit(main())
