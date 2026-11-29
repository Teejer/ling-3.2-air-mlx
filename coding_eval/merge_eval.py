"""Union several eval runs on the same suite into one best-of file.

Built for the donor's two-pass protocol: a fast pass with thinking off scores most
of the suite in minutes, and a thinking pass re-runs only what that missed. A
problem counts as solved if EITHER pass solved it — that is the donor's ceiling,
and a budget artifact (NO_CODE at finish=length) must never be recorded as an
ability result. Caveat now recorded in the data: only artifacts written after
2026-11-28 store `finish_reason` at all, so for older files the sentence above
describes a rule that cannot be applied, and a truncated NO_CODE row is silently
absorbed as an ability failure.

Keeps the winning attempt's row, so status/token counts stay attributable, and
tags every row with which files it appeared in.

A best-of union is itself a score, and this file is the one thing in the pipeline that
combines two runs without going through the scoreboard, so it checks the three fingerprints
itself (see `load` in scoreboard.py): sharpening layer, prompt set, harness. Two passes over
the same suite on different instruments do not union — the total becomes a function of which
row happened to be kept.

Usage:
  python merge_eval.py --out results/donor-merged.json A.json B.json
  python merge_eval.py --out ... --label "GLM donor (nothink+think)" A.json B.json
  python merge_eval.py --out ... --allow-mixed A.json B.json   # prints the disagreement
"""

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent


def fingerprints(d):
    """(layer, prompt set, harness) with unrecorded spelled out, for exact comparison."""
    sh = d.get("sharpening") or {}
    return (sh.get("sha256") or "none-recorded",
            sh.get("suite_sha") or "none-recorded",
            d.get("harness") or "none-recorded")


def show(fp):
    layer, suite, hx = fp
    return f"layer[{layer}] prompts[{suite}] hx[{hx}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="results JSONs, in run order")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default=None)
    ap.add_argument("--allow-mixed", action="store_true",
                    help="merge anyway, with the disagreement printed into the output")
    args = ap.parse_args()

    runs = []
    for r in args.runs:
        p = Path(r) if Path(r).is_absolute() else HERE / r
        runs.append((p.name, json.loads(p.read_text())))

    fps = {n: fingerprints(d) for n, d in runs}
    temps = {str(d.get("temperature")) for _, d in runs}
    if len(set(fps.values())) > 1 or len(temps) > 1:
        msg = ["REFUSING to union: the runs were not measured with the same instrument."]
        msg += [f"  {n:52s} {show(fps[n])}  temp {d.get('temperature')}"
                for n, d in runs]
        msg.append("Re-run both passes under one instrument, or pass --allow-mixed and "
                   "read the total as a ceiling rather than a score.")
        if not args.allow_mixed:
            print("\n".join(msg), file=sys.stderr)
            return 3
        print("\n".join(msg))

    per = {}
    order = []
    for name, d in runs:
        for row in d["results"]:
            pid = row["id"]
            prev = per.get(pid)
            if prev is None:
                order.append(pid)
                per[pid] = dict(row, runs=[name])
                continue
            per[pid]["runs"].append(name)
            # a later PASS wins; otherwise keep the row that got furthest
            if row.get("ok") and not prev.get("ok"):
                per[pid] = dict(row, runs=per[pid]["runs"])

    # Normalise every row: a transport failure is recorded by run_eval as {err, status}
    # with NO ok key, and a missing key reads as False in some consumers and raises in
    # others. One schema, always present.
    rows = []
    for pid in order:
        row = per[pid]
        row.setdefault("ok", False)
        if not row.get("detail") and row.get("err"):
            row["detail"] = str(row["err"])[:200]
        row.setdefault("status", "REQUEST_ERROR")
        rows.append(row)
    passed = sum(1 for r in rows if r.get("ok"))
    same_layer = len({fp[0] for fp in fps.values()}) == 1
    same_suite = len({fp[1] for fp in fps.values()}) == 1
    hxs = {fp[2] for fp in fps.values()}
    out = {
        "model": args.label or f"merge({len(runs)})",
        "merged_from": [n for n, _ in runs],
        "temperature": 0.0,
        "max_tokens": "|".join(str(d.get("max_tokens")) for _, d in runs),
        "extra": {k: v for _, d in runs for k, v in (d.get("extra") or {}).items()},
        "timestamp": time.strftime("%Y%m%d-%H%M%S"),
        # carried through so a merged file cannot enter the scoreboard pretending to be a
        # single-instrument run: "MIXED" is refused by the layer gate there, by construction
        "sharpening": (runs[0][1].get("sharpening") if same_layer and same_suite
                       else {"sha256": "MIXED", "suite_sha": "MIXED"}),
        "harness": hxs.pop() if len(hxs) == 1 else "MIXED",
        "passed": passed,
        "total": len(rows),
        "results": rows,
    }
    dest = Path(args.out) if Path(args.out).is_absolute() else HERE / args.out
    dest.write_text(json.dumps(out, indent=2))
    for name, d in runs:
        print(f"  {name:52s} {d.get('passed')}/{d.get('total')}")
    print(f"best-of union: {passed}/{len(rows)} -> {dest}")


if __name__ == "__main__":
    sys.exit(main())
