"""The assistant's eval set (spec §12): realistic questions and set-up scenarios
with expected *properties*, graded by deterministic Python.

* ``cases/*.toml``: one ``[[case]]`` per case (format in ``runner.load_cases``);
  each case names a synthetic experiment (``fixtures.py`` writes it into a
  temp folder whose path has a space), the screen and settings on screen, the
  person's message, the expected properties, and a *reference* answer
  (``[[case.fake]]`` steps) that the offline fake provider replays.
* ``graders.py``: one function per property.
* ``runner.py``: runs cases through the engine's own loop and tools and writes
  ``report.json``; ``python -m cellquant.ai.evals run|compare``.

Offline (the default, and part of the normal test suite) every case runs
against the fake provider with its reference answer: that proves the
fixtures, tools and graders work and that every expectation can be met. A
real provider runs only when asked for explicitly (``--provider claude-cli``
with ``CELLQUANT_AI_LIVE=cli``, or ``--provider anthropic`` with
``CELLQUANT_AI_LIVE=api``).
"""
