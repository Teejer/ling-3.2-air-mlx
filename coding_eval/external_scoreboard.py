#!/usr/bin/env python3
"""Paired comparison for the EXTERNAL arms (HumanEval+ / MBPP+), with the format effects split out.

`scoreboard.py` is the internal instrument: it refuses to pair runs unless the sharpening layer and
the prompt set match, and both of those fields are `null` here, so it would refuse a legitimate
external pair. The gates that matter for a third-party suite are different, so this is a separate
runner that reuses `scoreboard.mcnemar` — one implementation of the statistic, not two.

Why the split is the point: at greedy the untrained control produced **no code at all** on 16 of
163 HumanEval+ problems while the LoRA arm produced code on every one. A 7-point gap on the raw
denominator is therefore part coding and part formatting compliance, and those are different claims.
Both arms go through the same extraction and the same harness, so the gap is real; it just is not
one thing. Report both, never quietly:

    headline            every item, this is the number that matches how the model is used
    coding-only         items where BOTH arms emitted code — conditioned on output, so it answers
                        "whose program is better", not "who ships a program"

Usage:
    python external_scoreboard.py ctl.json arm.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from scoreboard import mcnemar

# Fields that must agree for two external runs to be the same experiment. `model` is deliberately
# NOT here: that is the variable. `passed`/`total` are outcomes, so they are not gates either.
_MUST_MATCH = ("suite", "external_pack", "protocol", "temperature", "max_tokens", "limits",
               "base_url", "harness")


def load(path):
    d = json.loads(Path(path).read_text())
    d["path"] = str(path)
    d["by_id"] = {e["id"]: e for e in d["results"]}
    d["pass"] = {e["id"]: bool(e["ok"]) for e in d["results"]}
    d["status"] = {e["id"]: e["status"] for e in d["results"]}
    return d


def gate(a, b):
    """Refuse a pair that is not one experiment. Silent narrowing is the failure mode."""
    bad = []
    for k in _MUST_MATCH:
        if a.get(k) != b.get(k):
            bad.append(f"{k}: {a.get(k)!r} vs {b.get(k)!r}")
    ia, ib = set(a["pass"]), set(b["pass"])
    if ia != ib:
        # Never intersect quietly: a denominator that shrinks while the report keeps its shape is
        # the id-keyed-reference bug again, one file over.
        bad.append(f"denominators differ ({len(ia)} vs {len(ib)} items): "
                   f"only in {Path(a['path']).name}: {sorted(ia - ib)[:6] or '-'}; "
                   f"only in {Path(b['path']).name}: {sorted(ib - ia)[:6] or '-'}")
    if any(k not in a or k not in b for k in ("suite", "protocol")):
        bad.append("a run is missing `suite`/`protocol`, so this is not an external_eval artifact")
    return bad


def fmt(n, d):
    return f"{n}/{d} ({100.0 * n / d:.1f}%)" if d else "0/0"


def block(title, ids, a, b, note=""):
    pa = sum(a["pass"][i] for i in ids)
    pb = sum(b["pass"][i] for i in ids)
    sub_a = {i: a["pass"][i] for i in ids}
    sub_b = {i: b["pass"][i] for i in ids}
    b10, b01, p = mcnemar(sub_a, sub_b)
    print(f"\n{title}  n={len(ids)}")
    print(f"   {Path(a['path']).name[:46]:46s} {fmt(pa, len(ids))}")
    print(f"   {Path(b['path']).name[:46]:46s} {fmt(pb, len(ids))}")
    print(f"   delta {pb - pa:+d} items      arm ahead {b10}   base ahead {b01}"
          f"   McNemar exact p = {p:.4f}")
    if note:
        print(f"   {note}")
    return dict(n=len(ids), base=pa, arm=pb, arm_ahead=b10, base_ahead=b01, p=p)


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    a, b = load(argv[1]), load(argv[2])
    bad = gate(a, b)
    if bad:
        print("REFUSING to pair these runs:")
        for x in bad:
            print("   -", x)
        return 1

    print(f"suite {a['suite']} ({a['external_pack']})  greedy temp={a['temperature']} "
          f"max_tokens={a['max_tokens']}  limits cpu={a['limits']['cpu']}s "
          f"as={a['limits']['as_bytes'] >> 20} MiB  harness[{a.get('harness') or 'none-recorded'}]")
    if not (a.get("harness") and b.get("harness")):
        # Both halves of this pair were scored by the extractor that turned a truncated completion
        # into `SYNTAX_ERROR (sol.py, line 1)`, and neither recorded `finish_reason`, so the
        # NO_CODE counts below cannot be separated into "no program" and "cut off before the
        # closing fence". Re-run under the recorded harness before quoting these numbers as final.
        print("  CAVEAT: no harness fingerprint and no per-item finish_reason — these runs are "
              "pre-2026-11-28-fix; truncation is counted as a wrong answer and is invisible.")
    print(f"  base  {a['model']}   {Path(a['path']).name}")
    print(f"  arm   {b['model']}   {Path(b['path']).name}")

    ids = sorted(set(a["pass"]))
    out = {}
    out["headline"] = block("HEADLINE — every item, as used", ids, a, b)

    # Format compliance: who even produced a program. This is a property of the model, and the LoRA
    # changed it, so it belongs in the write-up; it just must not be read as "better coding".
    na = {i for i in ids if a["status"][i] == "NO_CODE"}
    nb = {i for i in ids if b["status"][i] == "NO_CODE"}
    print(f"\noutput format: no program extracted — base {len(na)}  arm {len(nb)}")
    lost = sorted(i for i in na if i not in nb)
    if lost:
        won = [i for i in lost if b["pass"][i]]
        print(f"   base produced nothing on {len(lost)}: {', '.join(x[:22] for x in lost[:12])}"
              + (" …" if len(lost) > 12 else ""))
        print(f"   of those, the arm produced code AND passed on {len(won)}"
              f"{': ' + ', '.join(x[:22] for x in won[:12]) if won else ''}"
              "  <- these are where the gap is formatting, not coding")

    both = [i for i in ids if a["status"][i] != "NO_CODE" and b["status"][i] != "NO_CODE"]
    out["coding_only"] = block(
        "CODING-ONLY — both arms emitted a program", both, a, b,
        note="conditioned on output: this subset cannot say anything about format compliance, "
             "and it is not the headline")

    # Where the arms disagree on substance, name it: an ASSERT_FAIL on both sides is a real coding
    # difference, a NO_CODE on one side is not.
    disc = [i for i in ids if a["pass"][i] != b["pass"][i]]
    kinds = {}
    for i in disc:
        who = "arm" if b["pass"][i] else "base"
        why = (a["status"][i] if b["pass"][i] else b["status"][i])
        kinds[(who, why)] = kinds.get((who, why), 0) + 1
    print(f"\ndiscordant items by who won and what the loser did ({len(disc)} total):")
    for (who, why), n in sorted(kinds.items(), key=lambda kv: -kv[1]):
        print(f"   {who:4s} won   loser={why:14s} {n}")
    out["discordant"] = {f"{w}/{s}": n for (w, s), n in kinds.items()}

    h, c = out["headline"], out["coding_only"]
    print("\nverdict:")
    for label, r in (("headline", h), ("coding-only", c)):
        word = "not distinguishable from noise" if r["p"] > 0.05 else "distinguishable"
        print(f"   {label:12s} {r['arm'] - r['base']:+d} items, p={r['p']:.4f} -> {word}")
    print("   Contamination caveat: this model family's pretraining almost certainly covers these "
          "suites.\n   That biases BOTH absolute scores up; the paired difference is the claim, and "
          "repo-level\ntasks remain the better instrument. See external/PROVENANCE.md.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
