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
from run_eval import (SYSTEM, check_suite, extract_code, loaded_model,  # noqa: E402
                      run_tests, sharpening_fingerprint, tests_of)

HERE = Path(__file__).parent
RESULTS = HERE / "results"


def post(base, payload, timeout):
    req = urllib.request.Request(f"{base}/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def split_tests(tests, frac):
    """(public block, private block, n_public) — deterministic, by source order.

    Split on PARSED statements, not lines: an `assert` in the middle of a multi-line
    expression, or a try/except that spans eight lines, must not be cut in half — that
    hands the model a syntax error instead of a signal, which is exactly the failure mode
    that cost us a run today.
    """
    tree = ast.parse(tests)
    stmts = [ast.get_source_segment(tests, node) for node in tree.body]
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

    stamp = time.strftime("%Y%m%d-%H%M%S")
    first_rows, repair_rows = [], []
    repaired_ids = []
    for p in todo:
        pub, _priv, n_pub = split_tests(tests_of(p), args.public_frac)
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": p["prompt"]}]
        t0 = time.time()
        txt = post(args.base_url, dict(model=model, messages=msgs, max_tokens=args.max_tokens,
                                       temperature=args.temperature), args.timeout)["choices"][0]
        code = extract_code(txt["message"]["content"])
        with tempfile.TemporaryDirectory(dir="/private/tmp/opencode") as wd:
            st_first, _ = run_tests(wd, code, tests_of(p)) if code else ("NO_CODE", "")
            status_pub, detail = run_tests(wd, code, pub) if code else ("NO_CODE", "")
        first = dict(id=p["id"], tier=p.get("tier", 1), ok=st_first == "PASS", status=st_first,
                     detail=detail[:300], completion_tokens=txt.get("usage", {}).get("completion_tokens", 0),
                     seconds=round(time.time() - t0, 1), rep=0)
        first_rows.append(first)

        cur_code, cur_first = code, st_first
        turns = 0
        # repair only when a PUBLIC check failed: if the public half passes and the private
        # half does not, there is nothing honest to tell the model. The conversation grows
        # one assistant/user pair per round, so round 2 sees the code it actually just wrote
        # and the failure that code produced — not the original attempt over again.
        while cur_first != "PASS" and turns < args.rounds and status_pub != "PASS":
            turns += 1
            msgs = msgs + [{"role": "assistant", "content": cur_code or txt["message"]["content"]},
                           {"role": "user", "content": repair_prompt(p["prompt"], cur_code,
                                                                     detail)}]
            txt = post(args.base_url, dict(model=model, messages=msgs,
                                           max_tokens=args.max_tokens,
                                           temperature=(args.repair_temperature
                                                        if args.repair_temperature is not None
                                                        else args.temperature)),
                       args.timeout)["choices"][0]
            new = extract_code(txt["message"]["content"])
            if not new or new == cur_code:
                break
            cur_code = new
            with tempfile.TemporaryDirectory(dir="/private/tmp/opencode") as wd:
                cur_first, _ = run_tests(wd, cur_code, tests_of(p))
                status_pub, detail = run_tests(wd, cur_code, pub)
        if cur_first != first["status"]:
            repaired_ids.append((p["id"], first["status"], cur_first))
        repair_rows.append(dict(id=p["id"], tier=p.get("tier", 1), ok=cur_first == "PASS",
                                status=cur_first, detail=detail[:300],
                                completion_tokens=first["completion_tokens"],
                                seconds=round(time.time() - t0, 1), rep=0,
                                repairs=turns, public_asserts=n_pub))
        arrow = "" if cur_first == first["status"] else f"  {first['status']} -> {cur_first}"
        print(f"  {p['id']:36s} first {first['status']:14s} after {turns} repair(s): "
              f"{cur_first}{arrow}", flush=True)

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
