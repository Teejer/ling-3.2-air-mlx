"""Side-by-side scoreboard for eval runs, with a layer guard.

Every number in this project is a pass/fail over a test suite, and the suite changed once
already (tests_extra.py, 2026-11-28). Comparing a run scored under one layer against a run
scored under another is how the champion's +11 briefly became +1. So this refuses: runs are
only compared per-item when their recorded `sharpening` fingerprint matches, and older files
with no fingerprint are treated as the pre-layer suite and labelled as such.

Usage:
  python scoreboard.py results/ctl-sharp2-*.json results/r3e-sharp2-*.json
  python scoreboard.py A.json B.json --matrix          # per-item discordance
  python scoreboard.py A.json B.json --holdout         # frozen 12 only
"""

import argparse
import json
from math import comb
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).parent))
from problems import HOLDOUT_IDS  # noqa: E402


def load(path):
    d = json.loads(Path(path).read_text())
    per, reps = {}, {}
    for r in d["results"]:
        per.setdefault(r["id"], []).append(bool(r["ok"]))
        reps[r["id"]] = reps.get(r["id"], 0) + 1
    sharp = d.get("sharpening") or {}
    # Two fingerprints, because a score depends on two things the harness controls: the asserts it
    # ADDS (sha256) and the prompts and tests it ALREADY HAS (suite_sha). The second one exists
    # because `render_escaped_template` had a character missing from its prompt — an escape
    # character the tests required but the prose never named — and fixing that prompt changes what
    # one problem measures while leaving the layer hash alone. A run that did not record a field is
    # "none-recorded", and pairing unrecorded with recorded is refused rather than guessed.
    sharp = {"problems": sharp.get("problems", 0), "asserts": sharp.get("asserts", 0),
             "sha256": sharp.get("sha256", "none-recorded"),
             "suite_sha": sharp.get("suite_sha") or "none-recorded"}
    return dict(name=d.get("tag") or Path(path).stem, path=path, passed=per,
                sharp=sharp, temperature=d.get("temperature", 0.0),
                reps=max(reps.values()), n=len(per))


def label(d):
    s = d["sharp"]
    layer = ("layer UNRECORDED" if s["sha256"] == "none-recorded" else f"suite[{s['sha256']}]")
    layer += f" prompts[{s['suite_sha']}]"
    extra = f" temp {d['temperature']:g}" + (f" reps {d['reps']}" if d["reps"] > 1 else "")
    return f"{d['name']:22s} {layer:38s}{extra}"


def majority(flags):
    return sum(flags) * 2 > len(flags)


def mcnemar(a, b):
    """Two-sided exact McNemar on the discordant pairs; needs per-item booleans."""
    b10 = sum(1 for i in a if a[i] and not b.get(i))
    b01 = sum(1 for i in a if not a[i] and b.get(i))
    n = b10 + b01
    if n == 0:
        return b10, b01, 1.0
    tail = sum(comb(n, k) for k in range(0, min(b10, b01) + 1)) / 2 ** n
    return b10, b01, min(1.0, 2 * tail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--matrix", action="store_true", help="per-item discordance")
    ap.add_argument("--holdout", action="store_true", help="restrict to the frozen 12")
    args = ap.parse_args()

    runs = [load(p) for p in args.runs]
    if args.holdout:
        for d in runs:
            d["passed"] = {i: v for i, v in d["passed"].items() if i in HOLDOUT_IDS}

    print(f"{'pack':22s} {'suite layer':38s}{'':6s}score   robust-pass (all 3)")
    for d in runs:
        maj = {i: majority(v) for i, v in d["passed"].items()}
        rob = sum(1 for v in d["passed"].values() if all(v))
        print(f"{label(d)} {sum(maj.values()):3d}/{d['n']:<3d}  {rob}")

    # one composite key over BOTH fingerprints: a different layer or a different prompt set are
    # both reasons the per-item pairs do not mean the same thing
    layers = {f"{d['sharp']['sha256']}+{d['sharp']['suite_sha']}" for d in runs}
    if len(layers) > 1:
        print("\nREFUSING per-item comparison: these runs were scored under different "
              f"suites {sorted(layers)}.\nRe-baseline both arms, or read only the "
              "aggregate column — and even that is shaky.")
        return
    if any("none-recorded" in l for l in layers):
        print("\nnote: these runs did not record every fingerprint. Treat them as pre-layer "
              "(the suite has since gained sharpening asserts, so they sit slightly high "
              "against anything newer) AND as scored against whatever prompts existed then: "
              "`render_escaped_template`'s prompt was repaired on 2026-11-28, which moves one "
              "problem for both arms.")

    for x in range(len(runs)):
        for y in range(x + 1, len(runs)):
            a, b = runs[x], runs[y]
            ma = {i: majority(v) for i, v in a["passed"].items()}
            mb = {i: majority(v) for i, v in b["passed"].items()}
            st_a = {i: all(v) for i, v in a["passed"].items()}
            st_b = {i: all(v) for i, v in b["passed"].items()}
            print(f"\n{a['name']} vs {b['name']}  (per-item agreement "
                  f"{sum(1 for i in ma if ma[i] == mb.get(i))}/{len(ma)})")
            for what, A, B in (("majority of reps", ma, mb), ("all reps agree (strict)", st_a, st_b)):
                gain, loss, p = mcnemar(A, B)
                verdict = "significant" if p < 0.05 else "indistinguishable from noise"
                print(f"  {what:24s}: {a['name']} only {gain:2d}, {b['name']} only "
                      f"{loss:2d}  p = {p:.3f}  ({verdict})")
            if args.matrix:
                print("  majority flips:", ", ".join(
                    f"{i}{'+' if ma[i] else '-'}" for i in sorted(ma) if ma[i] != mb.get(i))
                    or "-")
                both = [i for i in sorted(a["passed"])
                        if 0 < sum(a["passed"][i]) < len(a["passed"][i])
                        and i in b["passed"] and 0 < sum(b["passed"][i]) < len(b["passed"][i])]
                if both:
                    print(f"  unstable in both ({len(both)}, instrument noise floor): "
                          + ", ".join(both))


if __name__ == "__main__":
    main()
