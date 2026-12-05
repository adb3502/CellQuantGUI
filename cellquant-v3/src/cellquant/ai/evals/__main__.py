"""``python -m cellquant.ai.evals``.

    run --provider fake|claude-cli|anthropic --split train|holdout|all [--group G] --out DIR
    compare BASELINE.json REPORT.json      (exit 1 if the holdout pass count dropped)
    check                                  (exit 1 if any case names something that does not exist)

The default provider is the offline fake (each case's reference answer). A
live provider needs ``CELLQUANT_AI_LIVE=cli`` or ``=api`` as well.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from cellquant.ai.evals.runner import check_case, compare, load_cases, run_suite


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cellquant.ai.evals")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--provider", default="fake", choices=["fake", "claude-cli", "anthropic"])
    r.add_argument("--split", default="all", choices=["train", "holdout", "all"])
    r.add_argument("--group")
    r.add_argument("--out", required=True, type=Path)
    c = sub.add_parser("compare")
    c.add_argument("baseline", type=Path)
    c.add_argument("report", type=Path)
    sub.add_parser("check")
    args = ap.parse_args(argv)

    if args.cmd == "check":
        problems = [p for case in load_cases() for p in check_case(case)]
        print("\n".join(problems) or "all cases are valid")
        return 1 if problems else 0
    if args.cmd == "compare":
        ok, why = compare(json.loads(args.baseline.read_text(encoding="utf-8")),
                          json.loads(args.report.read_text(encoding="utf-8")))
        print(why)
        return 0 if ok else 1
    report = run_suite(args.provider, args.split, args.out, args.group)
    for s in ("train", "holdout"):
        print(f"{s}: {report[s]} of {report[f'{s}_total']} passed")
    for cid, e in sorted(report["cases"].items()):
        if e.get("passed") is False:
            failed = [f"{n}: {g['detail']}" for n, g in e["graders"].items() if not g["passed"]]
            print(f"FAIL {cid}: " + "; ".join(failed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
