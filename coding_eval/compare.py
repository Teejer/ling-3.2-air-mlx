"""Summarize coding_eval/results/*.json into a comparison table."""
import json
from pathlib import Path


def rate(by_id, tiers=None):
    ids = {i: v for i, v in by_id.items() if tiers is None or i in tiers}
    if not ids:
        return None
    return sum(1 for v in ids.values() if all(v)) / len(ids)


rows = []
for p in sorted((Path(__file__).parent / "results").glob("*.json")):
    d = json.loads(p.read_text())
    by_id, tier_of = {}, {}
    for r in d["results"]:
        by_id.setdefault(r["id"], []).append(r.get("ok", False))
        tier_of[r["id"]] = r.get("tier", 1)
    t1 = {i for i, t in tier_of.items() if t == 1}
    t2 = {i for i, t in tier_of.items() if t == 2}
    # `or 0` here used to turn "the runner never recorded tokens" into "the model answered in 0
    # tokens": external_eval.py and repair_eval.py read `usage` off the choice instead of the
    # envelope until 2026-11-28, so every artifact they wrote shows tok/q 0.0 and looked like a
    # real measurement of a very short answer. None means unrecorded and prints as n/r.
    toks = [r.get("completion_tokens") for r in d["results"]]
    seen_tok = [t for t in toks if t]
    secs = [r.get("seconds") or 0 for r in d["results"]]
    fails = sorted({r["id"] for r in d["results"] if not r.get("ok")})
    rows.append((d["model"], d["temperature"], rate(by_id), rate(by_id, t1),
                 rate(by_id, t2), len(by_id),
                 sum(seen_tok) / len(seen_tok) if seen_tok else None,
                 sum(secs) / max(len(secs), 1), fails))

rows.sort(key=lambda r: -(r[2] or 0))
print(f"{'model':<52} {'temp':>4} {'all':>7} {'t1':>7} {'t2':>7} {'n':>3} {'tok/q':>6} {'s/q':>5}")
for m, t, a, s1, s2, n, tok, sec, fails in rows:
    f = lambda x: "  -  " if x is None else f"{x * 100:>5.1f}%"
    # n/r on tok/q is a claim about the RUNNER, not the model
    ts = "   n/r" if tok is None else f"{tok:>6.0f}"
    print(f"{m:<52} {t:>4} {f(a)} {f(s1)} {f(s2)} {n:>3} {ts} {sec:>5.1f}")
    if fails:
        print(f"{'':>52} fails: {', '.join(fails)}")
