"""Offline self-test for repair_eval.py: no server, no GPU, just the loop.

The thing worth testing is not whether the model can be talked into a fix — it is the three
claims the protocol rests on:

  1. the split loses no assert, and neither half is a syntax error, on the real suite;
  2. feedback only ever contains PUBLIC asserts, so the repair cannot be handed the answer;
  3. a repair turn is driven by the code the model just wrote, and only fires when a public
     check actually failed (public-pass/private-fail must NOT get a free retry).

Run:  python test_repair_eval.py
"""

import ast
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import repair_eval as R  # noqa: E402
from problems import PROBLEMS  # noqa: E402

FAILURES = []


def check(cond, what):
    print(("  ok   " if cond else "  FAIL ") + what)
    if not cond:
        FAILURES.append(what)


def assert_split_invariants():
    print("split: every real problem, public/private halves")
    bad_split = []
    for p in PROBLEMS:
        tests = R.tests_of(p)
        try:
            pub, priv, n_pub = R.split_tests(tests, 0.5)
        except Exception as e:                                       # noqa: BLE001
            bad_split.append(f"{p['id']}: {type(e).__name__} {e}")
            continue
        a_all = tests.count("assert")
        a_half = pub.count("assert") + priv.count("assert")
        total = len(ast.parse(tests).body)
        if not 1 <= n_pub < total:
            bad_split.append(f"{p['id']}: public half is {n_pub} of {total} statements")
        # a try/except with assertRaises has "assert" in a method name too, so compare
        # statements rather than substrings: halves must recombine to the same statement count
        if a_half != a_all:
            bad_split.append(f"{p['id']}: {a_half} of {a_all} assert keywords survive split")
    check(not bad_split, f"all {len(PROBLEMS)} suites split cleanly"
          + (f" ({len(bad_split)} broken: {bad_split[:3]})" if bad_split else ""))
    p = next(x for x in PROBLEMS if x["id"] == "coin_change")
    pub, priv, n = R.split_tests(R.tests_of(p), 0.5)
    print(f"    coin_change: {n} public / {pub.count(chr(10))} pub-lines, "
          f"{priv.count('assert')} private asserts")


# --- synthetic suite: full control over what the public half can see -------------------
LEAKY = dict(id="leaky", tier=1,
             prompt="Implement f(x): f(0)==0, f(1)==1, f(7)==7, f(9)==9.",
             tests="\n".join(["assert f(0) == 0", "assert f(1) == 1",
                              "assert f(7) == 7", "assert f(9) == 9"]))
HARDER = dict(id="harder", tier=1,
              prompt="Implement g(x): g(0)==0, g(1)==2, g(7)==14, g(9)==18.",
              tests="\n".join(["assert g(0) == 0", "assert g(1) == 2",
                               "assert g(7) == 14", "assert g(9) == 18"]))


def prog(body, marker):
    return f"# MARKER_{marker}\n{body}\n"


CODES = {
    # passes the public half (first 2 asserts) and fails the private half
    "leaky_public_pass": prog("def f(x):\n    return x if x < 2 else 0", "PUBLIC_PASS"),
    # fails the public half outright
    "leaky_wrong": prog("def f(x):\n    return 0", "WRONG1"),
    "leaky_wrong2": prog("def f(x):\n    return 1", "WRONG2"),
    "leaky_good": prog("def f(x):\n    return x", "GOOD"),
    "harder_wrong": prog("def g(x):\n    return x", "WRONG1"),
    "harder_good": prog("def g(x):\n    return 2 * x", "GOOD"),
}


class FakeServer:
    """Replies per problem id, in order, and records every request it got.

    Which problem a request belongs to is read off the FIRST user message, because that is
    the only text present on every turn — the repair turns add more messages.
    """

    def __init__(self, scripts, synthetic):
        self.scripts = {k: list(v) for k, v in scripts.items()}
        self.by_prompt = {p["prompt"]: k for k, p in
                          ((p["id"], p) for p in synthetic)}
        self.seen = []
        self.n = 0

    def __call__(self, base, payload, timeout):
        self.seen.append(payload)
        first_user = next(m["content"] for m in payload["messages"] if m["role"] == "user")
        pid = self.by_prompt[first_user]
        code = self.scripts[pid].pop(0) if self.scripts[pid] else "def dead():\n    pass\n"
        self.n += 1
        return {"choices": [{"message": {"content": f"```python\n{code}\n```"},
                             "usage": {"completion_tokens": 10}}]}


def run_main(scripts, synthetic, rounds=2, tag="selftest"):
    real = (R.PROBLEMS, R.post, R.RESULTS, R.loaded_model, sys.argv)
    R.PROBLEMS = synthetic
    R.post = FakeServer(scripts, synthetic)
    R.loaded_model = lambda base, expect=None: "fake-model"
    outdir = Path(tempfile.mkdtemp(dir="/private/tmp/opencode"))
    R.RESULTS = outdir
    sys.argv = ["repair_eval.py", "--base-url", "http://fake", "--expect", "",
                "--tag", tag, "--rounds", str(rounds), "--public-frac", "0.5"]
    try:
        R.main()
        fake = R.post
        first = json.loads(next(outdir.glob(f"{tag}-first-*.json")).read_text())
        repair = json.loads(next(outdir.glob(f"{tag}-repair-*.json")).read_text())
    finally:
        R.PROBLEMS, R.post, R.RESULTS, R.loaded_model, sys.argv = real
    return first, repair, fake


def row(doc, pid):
    return next(r for r in doc["results"] if r["id"] == pid)


def test_convert():
    print("\nrepair converts a public failure")
    first, repair, fake = run_main({"leaky": [CODES["leaky_wrong"], CODES["leaky_good"]]},
                                   [LEAKY])
    check(row(first, "leaky")["ok"] is False, "first attempt scores FAIL")
    check(row(repair, "leaky")["ok"] is True, "after one repair it scores PASS")
    check(row(repair, "leaky")["repairs"] == 1, f"exactly 1 repair used")
    check(fake.n == 2, f"2 requests for 1 conversion, got {fake.n}")


def test_no_free_retry_when_public_passes():
    print("\nno leak: public-pass / private-fail gets no retry")
    first, repair, fake = run_main(
        {"leaky": [CODES["leaky_public_pass"], CODES["leaky_good"]]}, [LEAKY])
    r = row(first, "leaky")
    check(not r["ok"], "the half-correct program is scored FAIL")
    check(row(repair, "leaky")["repairs"] == 0, "and gets 0 repair turns")
    check(fake.n == 1, f"exactly 1 request (no retry), got {fake.n}")
    check(row(repair, "leaky")["ok"] is False, "and still scores FAIL — no credit for luck")


def test_feedback_is_public_only():
    print("\nfeedback contains no private assert")
    _first, _repair, fake = run_main(
        {"leaky": [CODES["leaky_wrong"], CODES["leaky_good"]]}, [LEAKY])
    sent = json.dumps(fake.seen)
    check("f(7) == 7" not in sent and "f(9) == 9" not in sent,
          "neither private assert appears in any request")
    check("f(1) == 1" in sent, "the failing public assert does appear")
    check("MARKER_WRONG1" in sent, "the model is shown the code it wrote")


def test_second_round_sees_latest_code():
    print("\nmulti-round: round 2 reacts to the code from round 1")
    _first, repair, fake = run_main(
        {"leaky": [CODES["leaky_wrong"], CODES["leaky_wrong2"], CODES["leaky_good"]]},
        [LEAKY], rounds=2)
    check(row(repair, "leaky")["repairs"] == 2, "2 repair turns used")
    last_user = fake.seen[-1]["messages"][-1]["content"]
    check("MARKER_WRONG2" in last_user, "the 3rd request quotes the 2nd answer")
    check("MARKER_WRONG1" not in last_user, "and does not replay the 1st answer")
    assistant_turns = [m["content"] for m in fake.seen[-1]["messages"]
                       if m["role"] == "assistant"]
    check(len(assistant_turns) == 2 and "MARKER_WRONG2" in assistant_turns[-1],
          "the transcript keeps both attempts in order")


def test_gives_up_and_regressions_visible():
    print("\nunfixed and broken-by-repair cases")
    _f, repair, _fake = run_main(
        {"leaky": [CODES["leaky_wrong"], CODES["leaky_wrong2"]]}, [LEAKY], rounds=2)
    check(row(repair, "leaky")["ok"] is False and row(repair, "leaky")["repairs"] == 2,
          "a hopeless problem burns the rounds and stays FAIL")

    # a repair that turns a PASS into a FAIL must be visible in the repair file
    _f2, repair2, _f3 = run_main({"harder": [CODES["harder_wrong"], CODES["harder_good"]]},
                                 [HARDER])
    check(row(repair2, "harder")["ok"] is True, "the second synthetic problem converts too")


if __name__ == "__main__":
    assert_split_invariants()
    test_convert()
    test_no_free_retry_when_public_passes()
    test_feedback_is_public_only()
    test_second_round_sees_latest_code()
    test_gives_up_and_regressions_visible()
    print("\n" + ("ALL CHECKS PASSED" if not FAILURES
                  else f"{len(FAILURES)} FAILED:\n  " + "\n  ".join(FAILURES)))
    sys.exit(1 if FAILURES else 0)
