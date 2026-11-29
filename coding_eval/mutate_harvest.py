"""Mutation-based data scaling: teacher mutates problems, student self-verifies answers.

Why this exists. Round 4 added ~130 teacher traces and gained nothing — the donor was
teaching problems the student already passed, and its idiom cost tokens. That points the
other way: the asset here is not more teacher SOLUTIONS, it is the EXECUTOR. So use the
teacher only for the thing that is cheap for it and expensive for us (new problem
instances), and let the student produce the answers, keeping only the ones that execute
correctly. Data stays student-generated (rights-clean, no idiom tax) and volume scales
with GPU hours rather than with a teacher's output.

  phase 1  --author    teacher rewrites each seed problem into K variants
                       (boundary / scale / compose / paraphrase / generalize)
  phase 2  --harvest   student samples each variant at temperature, every sample is
                       scored by EXECUTING the variant's tests; only passing traces are
                       written, as harvest-compatible JSONL
  phase 3  (existing)  prepare_round1_data.py -> mlx_lm.lora -> engine_eval.sh

Every variant is gated before it can generate data: its reference must pass its own
tests, and its tests must not accept proven-wrong programs (mutate_verdict). A weak test
here is worse than a weak test on the scored suite — it manufactures WRONG training data.

Variants of held-out problems are refused, and prepare_round1_data.py refuses rows whose
`meta.parent` is held out, so a reworded holdout problem cannot leak into training.

The question this answers is NOT "does the student pass the variants" — it is "does
training on variants make the ORIGINAL problem pass". Transfer is the whole bet, so
after phase 3 re-eval the original ids (engine_eval.sh PACK tag --only <ids>).

Usage:
  python mutate_harvest.py --author --ids csv_line,roman --variants 10
  python mutate_harvest.py --audit  variants/variants-*.json          # gate only
  python mutate_harvest.py --harvest variants/variants-*.json --samples 32
"""

import argparse
import json
import re
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from author_problems import BANNED, asserts, mutate_verdict, parse_array  # noqa: E402
from problems import HOLDOUT_IDS, PROBLEMS  # noqa: E402
from run_eval import SYSTEM, answer, extract_code, fence_state, run_tests  # noqa: E402

HERE = Path(__file__).parent
VARDIR = HERE / "variants"
BY_ID = {p["id"]: p for p in PROBLEMS}


def chat(base, model, user, temperature, max_tokens, timeout, system=None):
    """POST /v1/chat/completions with the same message shape run_eval uses.

    Returns `(text, usage, finish_reason)` rather than a string, because the harvest loop cannot
    tell a usable trace from a truncated one without them: `extract_code` used to turn a truncated
    reply into a program starting with ``` (a fake syntax error), and now turns it into the first
    N lines of a real one, which is the worse failure — an incomplete program that happens to pass
    the variant's asserts would be written into the training file.
    """
    msgs = ([{"role": "system", "content": system}] if system else []) + \
           [{"role": "user", "content": user}]
    body = dict(model=model, messages=msgs, temperature=temperature,
                max_tokens=max_tokens)
    req = urllib.request.Request(f"{base}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return answer(json.load(r))         # see run_eval.answer: reasoning_content, and usage
                                            # lives beside `choices`, not inside the choice

MUTATIONS = (
    "boundary   same function, the edges become the point: empty, single element, longest "
    "allowed input, and the sharpest case the stated preconditions still permit",
    "scale      same function, inputs an O(n^2) answer would time out on",
    "compose    adds one requirement on top of the original (return the indices as well, "
    "or report impossibility distinctly)",
    "paraphrase same semantics, different wording and different identifier names, tests "
    "rewritten to match",
    "generalize a parameter appears (the k-th such thing, a bounded window, a tie rule)",
)


def variant_prompt(prob, k, seen):
    kinds = "\n".join("- " + m for m in MUTATIONS)
    return (
        "You are extending a Python coding benchmark that is graded by EXECUTING asserts. "
        "Below is one existing problem. Produce "
        f"{k} VARIANTS of it: different enough that a solution written for the original "
        "would need to actually re-read the statement, similar enough that the same area "
        "of skill is exercised.\n\n"
        f"SEED {prob['id']}: {prob['title']}\n{prob['prompt']}\n\n"
        f"SEED tests (for reference, do not copy verbatim):\n{prob['tests']}\n\n"
        "Use each mutation type at least once where sensible:\n" + kinds + "\n\n"
        "Hard requirements, because a broken variant silently corrupts training data:\n"
        "1. One pure function, stdlib only, deterministic, no I/O, no printing.\n"
        "2. `tests` = 6-10 bare asserts that the reference passes. Derive every expected "
        "value by tracing the reference; never guess.\n"
        "3. `ref` = a complete correct reference solution.\n"
        "4. At least 2 test inputs must not appear in the seed tests.\n"
        "5. No triple quotes anywhere; only \" and ' inside strings.\n"
        "6. variant_id = the seed id plus a short suffix naming the mutation, e.g. "
        "csv_line__boundary_empty.\n"
        "7. Keep the seed's PRECONDITIONS (distinct elements, positive only, a length "
        "cap, sortedness). A mutation may relax one, but then `ref` must be rewritten to "
        "handle the wider domain and the gold values derived from the rewritten ref — "
        "because a test input the prompt forbids gives the old reference licence to return "
        "anything, and that becomes a wrong label. Example of exactly this: a seed that "
        "says \"distinct integers\" scored `[7, 7, 7] -> 1` from its rank-map reference.\n"
        + ("Avoid these ids already produced: " + ", ".join(sorted(seen)) + "\n" if seen else "")
        + "\nReturn ONLY a JSON array of "
          '[{"variant_id":"...","mutation":"boundary|scale|compose|paraphrase|generalize",'
          '"prompt":"Implement `f(...)` ...","tests":"\\nassert ...\\n",'
          '"ref":"def f(...):\\n    ..."}]'
    )


def to_candidate(v, prob):
    """Map a teacher variant into intake format, keyed by variant id, seeded from the seed."""
    return dict(id=v.get("variant_id") or f"{prob['id']}__unnamed",
                tier=prob.get("tier", 3), tag=prob.get("tag", "variants"),
                title=(prob.get("title", prob["id"]) + " (variant)"),
                prompt=v.get("prompt", ""), tests=v.get("tests", ""), ref=v.get("ref", ""),
                parent=prob["id"], mutation=v.get("mutation", "?"))


def gate(c, args):
    """A variant may only generate data if its executor is trustworthy."""
    if c["parent"] in HOLDOUT_IDS:
        return [f"parent {c['parent']} is held out"]
    if '"""' in c["prompt"] + c["tests"] + c["ref"]:
        return ["triple quotes"]
    if BANNED.search(c["ref"]):
        return [f"non-deterministic reference: {BANNED.findall(c['ref'])[:3]}"]
    if len(asserts(c["tests"])) < args.min_tests:
        return [f"only {len(asserts(c['tests']))} asserts"]
    seed = BY_ID[c["parent"]]
    shared = set(a.strip() for a in asserts(seed["tests"])) & \
        set(a.strip() for a in asserts(c["tests"]))
    if len(shared) > len(asserts(c["tests"])) // 2:
        return [f"{len(shared)} asserts copied verbatim from the seed"]
    reasons = []
    with tempfile.TemporaryDirectory(dir="/private/tmp/opencode") as wd:
        st, detail = run_tests(wd, c["ref"], c["tests"])
    if st != "PASS":
        return [f"ref fails its own tests: {st} {detail[:90]}"]
    v = mutate_verdict(c, args)
    if v["genuine"] > args.max_genuine:
        reasons.append(f"tests accept {v['genuine']} proven-wrong programs")
    return reasons


def author(args):
    ids = [i.strip() for i in args.ids.split(",")] if args.ids else \
        [p["id"] for p in PROBLEMS if p["id"] not in HOLDOUT_IDS]
    todo = [BY_ID[i] for i in ids if i in BY_ID]
    missing = [i for i in ids if i not in BY_ID]
    if missing:
        print(f"  skipped, not in problems.py: {missing}")
    VARDIR.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = Path(args.out or VARDIR / f"variants-{stamp}.json")
    all_c, seen = [], {c["id"] for c in args.existing_ids}
    base, model = args.base_url, args.model
    if not model:
        d = json.load(urllib.request.urlopen(f"{base}/v1/models", timeout=20))
        loaded = [m["id"] for m in d["data"] if m.get("loaded") or m.get("state") == "ready"]
        if not loaded:
            raise SystemExit(f"nothing loaded on {base}; boot the teacher (glm_boot.sh)")
        model = loaded[0]
    print(f"authoring variants of {len(todo)} problems with {model}")
    # A server that evicted the teacher while idle loads on the first request, and that load
    # can outlast the timeout of the real call. Pay it here, where a failure is a message
    # rather than a crash in the middle of a run.
    for attempt in range(3):
        try:
            chat(base, model, "Reply with the single word: ok", 0.0, 16, args.timeout)
            break
        except Exception as e:                                    # noqa: BLE001
            print(f"  teacher warm-up {attempt + 1}/3 failed: {type(e).__name__}: {e}")
            time.sleep(30)
    else:
        raise SystemExit(f"teacher {model} did not answer on {base}; run glm_boot.sh")
    for prob in todo:
        got = []
        for attempt in range(2):
            txt, _usage, finish = chat(base, model, variant_prompt(prob, args.variants, seen),
                                       args.temperature, 8000, args.timeout)
            got = [to_candidate(v, prob) for v in parse_array(txt)
                   if isinstance(v, dict) and v.get("variant_id")]
            if finish == "length":
                # A cut-off JSON array is bracket-sliced into a SHORTER list by parse_array, so a
                # truncated answer looks like "the teacher authored fewer variants" and the round
                # count quietly becomes the real story. Say which one it was.
                print(f"  {prob['id']:28s} teacher hit the 8000-token cap: {len(got)} variants "
                      f"may be truncated — raise --max-tokens if this is below --variants")
            if got:
                break
            print(f"  {prob['id']:28s} no parsable variants, retrying")
        for c in got:
            seen.add(c["id"])
        all_c.extend(got)
        print(f"  {prob['id']:28s} {len(got):2d} variants "
              f"({sorted({c['mutation'][:4] for c in got})})")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(all_c, indent=1))
    print(f"\nwrote {len(all_c)} candidate variants -> {out}")
    print(f"next: python mutate_harvest.py --audit {out}")


def audit(args):
    cands = json.loads(Path(args.audit).read_text())
    ok, bad = [], []
    print(f"gating {len(cands)} variants (>= {args.min_tests} asserts, proven-wrong "
          f"tolerance {args.max_genuine}, {args.mutants} mutants)\n")
    for c in cands:
        reasons = gate(c, args)
        print(f"  {'ok  ' if not reasons else 'REJECT'} {c['id']:44s} {c['mutation'][:10]:10s}"
              + ("" if not reasons else "   " + "; ".join(reasons)[:90]))
        (ok if not reasons else bad).append(c if not reasons else dict(c, _why=reasons))
    print(f"\nsafe to generate data from: {len(ok)}/{len(cands)}")
    if args.out and ok:
        Path(args.out).write_text(json.dumps(ok, indent=1))
        print(f"-> {args.out}")
    if bad and args.out:
        Path(args.out).with_suffix(".rejected.json").write_text(json.dumps(bad, indent=1))
        print(f"rejected -> {Path(args.out).with_suffix('.rejected.json')}")


def harvest(args):
    cands = json.loads(Path(args.harvest).read_text())
    if not args.allow_unaudited:
        cands = [c for c in cands if not gate(c, args)]
        print(f"{len(cands)} variants passed the gate")
    by_parent = {}
    for c in cands:
        by_parent.setdefault(c["parent"], []).append(c)
    d = json.load(urllib.request.urlopen(f"{args.base_url}/v1/models", timeout=20))
    loaded = [m["id"] for m in d["data"] if m.get("loaded") or m.get("state") == "ready"]
    if not loaded:
        raise SystemExit(f"nothing loaded on {args.base_url}")
    model = args.student or loaded[0]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = Path(args.out or HERE / "harvest" / f"{model.replace('/', '_')}-mut-{stamp}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"harvesting {model} on {len(cands)} variants x {args.samples} samples "
          f"-> {out}")
    kept = tried = 0
    per_parent, rates, suspect = {}, {}, []
    with out.open("w") as fh:
        for parent, variants in sorted(by_parent.items()):
            kept_here = 0
            for c in variants:
                got = passed = sampled = unusable = 0
                for s in range(args.samples):
                    try:
                        txt, usage, finish = chat(args.base_url, model, c["prompt"],
                                                  args.student_temperature, args.max_tokens,
                                                  args.timeout, system=SYSTEM)
                    except Exception as e:                       # noqa: BLE001
                        print(f"    {c['id']}: request failed {type(e).__name__}")
                        break
                    # Every sample counts in the denominator, including the ones that never
                    # produced a program. Skipping them before `sampled += 1` made a variant look
                    # usable at 4/5 and hid the reason 1 of 5 was "no code at all"; the rate is
                    # what marks a variant suspect, so it has to include every failure mode.
                    sampled += 1
                    tried += 1
                    code = extract_code(txt)
                    fence = fence_state(txt)
                    if not code or finish == "length" or fence == "open":
                        # `finish == "length"` is the engine saying it ran out of budget and
                        # `fence == "open"` is the text saying the same thing; either way the
                        # program is cut off mid-write and must not become a trace, even though
                        # the extractor can now hand back a prefix that compiles.
                        unusable += 1
                        continue
                    with tempfile.TemporaryDirectory(dir="/private/tmp/opencode") as wd:
                        st, _ = run_tests(wd, code, c["tests"])
                    if st != "PASS":
                        continue
                    # the sample still counts toward the pass rate even once the cap is hit:
                    # the rate is what tells us whether a variant is usable at all
                    passed += 1
                    if got >= args.max_per_variant:
                        continue
                    fh.write(json.dumps(dict(
                        messages=[{"role": "system", "content": SYSTEM},
                                  {"role": "user", "content": c["prompt"]},
                                  {"role": "assistant", "content": code}],
                        meta=dict(id=c["id"], parent=parent, tier=c["tier"], model=model,
                                  sample=s, temperature=args.student_temperature,
                                  verified="executor", mutation=c["mutation"]))) + "\n")
                    kept += 1
                    got += 1
                    kept_here += 1
                fh.flush()
                rate = passed / sampled if sampled else 0.0
                rates.setdefault(parent, []).append(rate)
                note = ""
                if unusable:
                    # the count that used to disappear: no extractable program, or cut off at the
                    # token cap. It is a formatting story, not a coding one, and the pass rate
                    # alone cannot tell them apart.
                    note = f"   [{unusable}/{sampled} never shipped a whole program]"
                if sampled >= 8 and passed == 0:
                    # either genuinely too hard for the student, or the gold does not follow
                    # from the prompt — both mean "a human looks before this trains anything"
                    note += "   <- suspect: nothing passed, check prompt vs reference"
                    suspect.append(c["id"])
                print(f"  {c['id']:40s} {passed}/{sampled} correct, {got} kept{note}")
            per_parent[parent] = kept_here
            rs = rates.get(parent, [])
            print(f" == {parent}: {kept_here} traces, variant pass rate "
                  f"{(sum(rs) / len(rs) if rs else 0):.0%}")
    print(f"\n{kept}/{tried} sampled answers executed correctly "
          f"({kept / max(1, tried):.0%}) -> {out}")
    print("note: the denominator includes samples that shipped no whole program (no code, or cut "
          "off at --max-tokens); those are an output-format gap, not a coding one, and this "
          "harvest keeps them out of the training file either way.")
    print("traces per parent:", json.dumps(per_parent))
    if suspect:
        print(f"suspect variants (0/{args.samples} or more passed): {suspect}")
    print("\nnext: prepare_round1_data.py OUT " + str(out)
          + "\nthen train, and eval the ORIGINAL ids — transfer is the whole point.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--author", action="store_true")
    ap.add_argument("--audit", metavar="FILE")
    ap.add_argument("--harvest", metavar="FILE")
    ap.add_argument("--ids", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--variants", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--base-url", default="http://127.0.0.1:11234")
    ap.add_argument("--model", default=None)
    ap.add_argument("--student", default=None)
    ap.add_argument("--student-temperature", type=float, default=0.8)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=1400,
                    help="student budget; keep it equal to the scored eval's 1400")
    ap.add_argument("--max-per-variant", type=int, default=4)
    ap.add_argument("--allow-unaudited", action="store_true")
    ap.add_argument("--extra", default=None)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--min-tests", type=int, default=6)
    ap.add_argument("--mutants", type=int, default=25)
    ap.add_argument("--max-genuine", type=int, default=0)
    ap.add_argument("--probes", type=int, default=30)
    ap.add_argument("--fuzz", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-known-ids", action="store_true")
    args = ap.parse_args()
    args.existing_ids = []
    for f in sorted(VARDIR.glob("*.json")) if VARDIR.exists() else []:
        try:
            args.existing_ids.extend(json.loads(f.read_text()))
        except Exception:
            pass

    if args.author:
        author(args)
    elif args.audit:
        audit(args)
    elif args.harvest:
        harvest(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
