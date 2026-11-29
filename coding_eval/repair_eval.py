"""Execute-and-repair: fix the answer at inference time instead of training on it.

Round 3 (a LoRA) moved greedy 83 -> 92. Before spending another round of GPU on weights,
measure the free lever: run the code, and if it fails, show the model what failed and ask
again. Robustness sampling says 17 problems are coin flips for the champion — exactly the
band where one more look with real feedback should convert, at zero training risk.

Protocol, and the leak it avoids. The suite has one test set per problem, so "show the model
the failure" would hand it the answer key. Fix: each problem's asserts are split ONCE, by
index, into a PUBLIC half (feedback) and a PRIVATE half (scoring). The model may see the
public half fail; a submission is correct only if ALL asserts pass, including the ones it was
never shown. The split is fixed and identical for every arm and every run, so this is
comparable to any earlier greedy run of the same suite.

Writes two result files with the same schema run_eval uses, so scoreboard.py can pair them:

  TAG-first.json    first attempt, no feedback        <- the honest pass@1
  TAG-repair.json   after up to --rounds repairs      <- what scaffolding buys

Both files carry the same first attempt, so a difference is the repair and nothing else.

Reading a null honestly. `detail` is the message the MODEL was allowed to see — the public half —
and `full_detail` is why the whole suite still failed, which the model never sees. The distinction
is the finding: a failure whose public half passes has no honest feedback to give, so it is outside
what this lever can touch at any temperature, and `feedback` records that per problem. Counting
those as failed repair attempts would report 0 of 13 where the truth is 0 of 7.

Measured 2026-11-28, champion at greedy (`results/r3e-fix-*-20261128-184235.json`): the first
attempt reproduced the plain greedy run 104/104 (91/104), and 10 repair turns across 7 fixable
failures converted NONE. One of them (`decode_nested_repeat`) went from a crash to passing every
visible assert and still failed the hidden half. Execute-and-repair is not the free win it looked
like on this suite: six of the thirteen misses are ones where the visible asserts are the easy half.


Usage:
  python repair_eval.py --base-url http://127.0.0.1:11250 --expect Ling --tag r3e-fix
  python repair_eval.py ... --rounds 3 --temperature 0.2 --public-frac 0.5
"""

import argparse
import ast
import json
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from problems import PROBLEMS  # noqa: E402
from author_problems import reference_source  # noqa: E402  (the pre-flight only)
from run_eval import (SYSTEM, answer, check_suite, extract_code, fence_state,  # noqa: E402
                      harness_identity, loaded_model, run_tests, sharpening_fingerprint, tests_of)

HERE = Path(__file__).parent
RESULTS = HERE / "results"


def post(base, payload, timeout):
    req = urllib.request.Request(f"{base}/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _segment(src, lines, node):
    """The source of one top-level statement, DECORATORS INCLUDED.

    ast.get_source_segment() reports a FunctionDef from its `def` line, because decorator_list is
    a separate field — so slicing a test block this way silently deleted `@retry(3)` and
    `@cache`. The public half then called the UNWRAPPED function and reported its raw exception as
    if it were a failing check on the model's code, and the private half of `retry_decorator`
    demanded two calls from a function that could never be retried. Slice by line range instead,
    starting at the earliest decorator.
    """
    first = node.lineno
    for d in getattr(node, "decorator_list", []) or []:
        first = min(first, d.lineno)
    last = getattr(node, "end_lineno", None) or node.lineno
    seg = "\n".join(lines[first - 1:last])
    return seg or ast.get_source_segment(src, node)


def split_tests(tests, frac):
    """(public block, private block, n_public) — deterministic, by source order.

    Split on PARSED statements, not lines: an `assert` in the middle of a multi-line
    expression, or a try/except that spans eight lines, must not be cut in half — that
    hands the model a syntax error instead of a signal, which is exactly the failure mode
    that cost us a run today.
    """
    tree = ast.parse(tests)
    lines = tests.splitlines()
    stmts = [_segment(tests, lines, node) for node in tree.body]
    stmts = [s for s in stmts if s and s.strip()]
    if not stmts:
        raise ValueError("problem has no executable statements to split")
    n = min(len(stmts), max(1, round(len(stmts) * frac)))
    pub = "\n".join(stmts[:n]) + "\n"
    priv = "\n".join(stmts[n:]) + "\n"
    compile(pub, "<pub>", "exec")
    compile(priv, "<priv>", "exec") if priv.strip() else None
    return pub, priv, n


def failing_detail(workdir, code, tests):
    """(status, message) where message is safe to show: public asserts only."""
    status, detail = run_tests(workdir, code, tests)
    if status == "PASS":
        return status, ""
    return status, detail


def repair_prompt(prompt, code, failure):
    body = code if code else "(your previous reply contained no runnable python block)"
    return (
        f"{SYSTEM}\n\nYour first implementation of the task below fails a check.\n\n"
        f"TASK\n{prompt}\n\nYOUR CODE\n```python\n{body}\n```\n\n"
        f"FAILURE ON A CHECK YOU MAY USE\n{failure[:900]}\n\n"
        "Fix the implementation. Think about which case the failing check exposes, not about "
        "how to special-case that one input. Return ONLY the complete corrected program in a "
        "single ```python block."
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:11250")
    ap.add_argument("--expect", default="Ling")
    ap.add_argument("--tag", default="repair")
    ap.add_argument("--rounds", type=int, default=2, help="repair attempts after the first")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--repair-temperature", type=float, default=None,
                    help="temperature for repair turns; defaults to --temperature. A little "
                         "heat here is the point — the same greedy token produced the bug")
    ap.add_argument("--max-tokens", type=int, default=1400)
    ap.add_argument("--public-frac", type=float, default=0.5)
    ap.add_argument("--only", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--timeout", type=int, default=300)
    args = ap.parse_args()

    check_suite(PROBLEMS)
    model = loaded_model(args.base_url, args.expect)
    if args.expect and args.expect.lower() not in model.lower():
        sys.exit(f"loaded model {model!r} does not contain {args.expect!r} — refusing")
    sharp = sharpening_fingerprint()
    print(f"model: {model}\nsuite: {len(PROBLEMS)} problems, {sharp['asserts']} sharpening "
          f"asserts [{sharp['sha256']}]\nprotocol: first attempt + up to {args.rounds} "
          f"repairs, feedback from the public half of the asserts only")

    todo = PROBLEMS
    if args.only:
        want = {i.strip() for i in args.only.split(",")}
        todo = [p for p in PROBLEMS if p["id"] in want]
    if args.limit:
        todo = todo[:args.limit]

    # Pre-flight the feedback channel itself. The public half is supposed to be a runnable
    # program that fails on a wrong answer; when it is not — a helper defined in the private
    # half, a decorator that did not survive the split (both happened) — the model is shown a
    # traceback from code it never wrote and every repair turn on that problem is noise. Better
    # to spend a minute here than a run of the suite that cannot be interpreted. The reference
    # must pass the public half on its own terms; if it does not, the split is broken.
    broken, skipped = [], []
    for p in todo:
        pub, _priv, _n = split_tests(tests_of(p), args.public_frac)
        ref_src = reference_source(p["id"])[1]
        if ref_src is None:
            # nothing to pre-flight against: a synthetic problem from the self-test, or a new id
            # whose reference has not been written. Listed, never counted as checked.
            skipped.append(p["id"])
            continue
        with tempfile.TemporaryDirectory(dir="/private/tmp/opencode") as wd:
            st, detail = run_tests(wd, ref_src, pub)
        if st != "PASS":
            broken.append(f"{p['id']}: the reference does not pass its own public half "
                          f"({st} {detail[:70]})")
    if broken:
        sys.exit("refusing to run, the repair feedback would be misleading:\n  "
                 + "\n  ".join(broken))
    if skipped:
        print(f"  pre-flight skipped {len(skipped)} (no reference): {', '.join(skipped)}")
    else:
        print(f"public halves verified green against the references ({len(todo)} problems)")

    stamp = time.strftime("%Y%m%d-%H%M%S")
    first_rows, repair_rows = [], []
    repaired_ids = []
    for p in todo:
        pub, _priv, n_pub = split_tests(tests_of(p), args.public_frac)
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": p["prompt"]}]
        t0 = time.time()
        # `answer()` reads the envelope: `usage` is a sibling of `choices`, so the old
        # `["choices"][0]` then `.get("usage")` recorded 0 for every item in this runner, and the
        # repair turn totals printed below were 0 too.
        body = post(args.base_url, dict(model=model, messages=msgs, max_tokens=args.max_tokens,
                                        temperature=args.temperature), args.timeout)
        content, usage, finish = answer(body)
        code = extract_code(content)
        fence = fence_state(content)
        with tempfile.TemporaryDirectory(dir="/private/tmp/opencode") as wd:
            st_first, full = (run_tests(wd, code, tests_of(p)) if code else ("NO_CODE", ""))
            status_pub, detail = run_tests(wd, code, pub) if code else ("NO_CODE", "")
        if st_first != "PASS" and (finish == "length" or fence == "open"):
            full = f"TRUNCATED (finish={finish}, fence={fence}); underlying: {full}"
        first = dict(id=p["id"], tier=p.get("tier", 1), ok=st_first == "PASS", status=st_first,
                     detail=detail[:300], full_detail=full[:300],
                     feedback=(st_first != "PASS" and status_pub != "PASS"),
                     completion_tokens=usage.get("completion_tokens") or 0,
                     finish_reason=finish, fence=fence,
                     seconds=round(time.time() - t0, 1), rep=0, repairs=0,
                     public_asserts=n_pub)
        first_rows.append(first)

        cur_code, cur_first = code, st_first
        cur_full = full
        turns, toks_rep = 0, 0
        # repair only when a PUBLIC check failed: if the public half passes and the private
        # half does not, there is nothing honest to tell the model. The conversation grows
        # one assistant/user pair per round, so round 2 sees the code it actually just wrote
        # and the failure that code produced — not the original attempt over again.
        while cur_first != "PASS" and turns < args.rounds and status_pub != "PASS":
            turns += 1
            msgs = msgs + [{"role": "assistant", "content": cur_code or content},
                           {"role": "user", "content": repair_prompt(p["prompt"], cur_code,
                                                                     detail)}]
            body = post(args.base_url, dict(model=model, messages=msgs,
                                            max_tokens=args.max_tokens,
                                            temperature=(args.repair_temperature
                                                         if args.repair_temperature is not None
                                                         else args.temperature)),
                        args.timeout)
            content, usage, finish = answer(body)
            toks_rep += usage.get("completion_tokens") or 0
            new = extract_code(content)
            if not new or new == cur_code:
                # `not new` is a lost repair turn and `new == cur_code` is the model refusing;
                # both end the loop, and the turn count is what distinguishes them in the log.
                break
            cur_code = new
            with tempfile.TemporaryDirectory(dir="/private/tmp/opencode") as wd:
                cur_first, cur_full = run_tests(wd, cur_code, tests_of(p))
                status_pub, detail = run_tests(wd, cur_code, pub)
        if cur_first != first["status"]:
            repaired_ids.append((p["id"], first["status"], cur_first))
        repair_rows.append(dict(id=p["id"], tier=p.get("tier", 1), ok=cur_first == "PASS",
                                status=cur_first, detail=detail[:300], full_detail=cur_full[:300],
                                feedback=first["feedback"],
                                completion_tokens=first["completion_tokens"] + toks_rep,
                                seconds=round(time.time() - t0, 1), rep=0,
                                repairs=turns, public_asserts=n_pub))
        arrow = "" if cur_first == first["status"] else f"  {first['status']} -> {cur_first}"
        print(f"  {p['id']:36s} first {first['status']:14s} after {turns} repair(s): "
              f"{cur_first}{arrow}", flush=True)

    # the number that decides whether this lever is dead is the denominator, not the numerator
    ff = {r["id"]: r for r in first_rows}
    rr = {r["id"]: r for r in repair_rows}
    failed = [i for i, r in ff.items() if not r["ok"]]
    fixable = [i for i in failed if ff[i]["feedback"]]
    turned = [i for i in failed if rr[i]["ok"]]
    print(f"\n{len(failed)} first attempts failed. {len(fixable)} of them failed a PUBLIC assert, so "
          f"feedback existed; {len(failed) - len(fixable)} passed every assert the model is allowed "
          f"to see and no repair loop can reach them at any temperature. Feedback converted "
          f"{len([i for i in turned if i in fixable])}/{len(fixable)} fixable and "
          f"{len(turned)}/{len(failed)} overall. Turns spent: "
          f"{sum(r.get('repairs', 0) for r in repair_rows)}, extra completion tokens: "
          f"{sum(r['completion_tokens'] - ff[i]['completion_tokens'] for i, r in rr.items())}")
    for name, rows in (("first", first_rows), ("repair", repair_rows)):
        out = RESULTS / f"{args.tag}-{name}-{stamp}.json"
        out.write_text(json.dumps(dict(
            model=model, base_url=args.base_url, temperature=args.temperature,
            max_tokens=args.max_tokens, passed=sum(r["ok"] for r in rows), total=len(rows),
            sharpening=sharp, protocol=f"{name}, public half {args.public_frac:g}",
            results=rows), indent=2))
        print(f"{sum(r['ok'] for r in rows)}/{len(rows)} -> {out}")
    fixed = [i for i in repaired_ids if i[2] == "PASS"]
    broke = [i for i in repaired_ids if i[2] != "PASS" and i[1] == "PASS"]
    print(f"\nrepairs fixed {len(fixed)}, broke {len(broke)}: "
          f"{[i[0] for i in fixed]} / {[i[0] for i in broke]}")
    print("compare with: python scoreboard.py results/{}-first-{}.json results/{}-repair-{}.json"
          .format(args.tag, stamp, args.tag, stamp))


if __name__ == "__main__":
    main()
