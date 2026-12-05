"""Several engine processes share the ledger, the settings and the key file.

Four processes x 50 rounds of: add usage, save settings, write and read the
key. No update may be lost, no read may see a torn key, no temp file may stay.
"""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import textwrap
from pathlib import Path

from cellquant import paths
from cellquant.ai.secrets import read_api_key
from cellquant.ai.store import load_settings, units_today, usage_for_day, today

SRC = Path(__file__).resolve().parents[2] / "src"
PROCESSES, ROUNDS = 4, 50

WORKER = textwrap.dedent("""
    import asyncio, os, sys
    from cellquant.ai.config import AiSettings
    from cellquant.ai.secrets import read_api_key, write_api_key
    from cellquant.ai.store import add_usage, save_settings
    from cellquant.ai.types import Usage

    me = int(sys.argv[1])

    async def main():
        for i in range({rounds}):
            await add_usage(1, "shared", Usage(10, 5))
            await save_settings(AiSettings(daily_budget=10_000 + me * 1000 + i))
            write_api_key("sk-ant-" + str(me) * 30 + str(i).zfill(3))
            key = read_api_key()
            assert key is not None and key.value.startswith("sk-ant-") and len(key.value) == 40, key

    asyncio.run(main())
""").format(rounds=ROUNDS)


def test_four_engines_share_the_ledger(ai_env, tmp_path):
    script = tmp_path / "worker.py"
    script.write_text(WORKER, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    procs = [subprocess.Popen([sys.executable, str(script), str(n)], env=env, stderr=subprocess.PIPE, text=True)
             for n in range(1, PROCESSES + 1)]
    for p in procs:
        _, err = p.communicate(timeout=240)
        assert p.returncode == 0, err
    [row] = asyncio.run(usage_for_day(today()))
    assert (row.requests, row.units) == (PROCESSES * ROUNDS, PROCESSES * ROUNDS * 15)
    assert asyncio.run(units_today(1)) == PROCESSES * ROUNDS * 15
    assert 10_000 <= asyncio.run(load_settings()).daily_budget < 10_000 + (PROCESSES + 1) * 1000
    assert read_api_key() is not None
    assert [p.name for p in paths.data_dir().iterdir() if p.name.startswith("anthropic")] == ["anthropic.key"]
