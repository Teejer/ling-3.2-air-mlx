"""Regression test for the two ways this suite stopped measuring anything on 2026-11-28.

1. A prompt can lose a character on the way into `problems.py` and stay silent forever.
   `render_escaped_template` read "A backslash-like escape character '' escapes the next single
   character", because an escaping pass ate the `~` its reference and its tests use. An identical,
   correct program passes with `~` and fails with `\\`, `^` or `` ` ``, so the problem had been
   scoring a one-in-90 guess for every model ever run on it — the donor and both arms all failed
   it, and the failure looked like a capability gap. `validate_problems.py` passed, because the
   reference does pass its own tests: the defect is in what the prompt says.

2. A fingerprint that covers only the sharpening layer cannot see a problem edit, so the
   scoreboard would pair a run scored on the lottery with a run scored on the fixed problem and
   print a McNemar p-value for it.

Usage: python test_prompt_holes.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from problems import PROBLEMS  # noqa: E402
from run_eval import EMPTY_LITERAL_OK, prompt_holes, suite_identity  # noqa: E402

fails = []


def check(name, got, want):
    ok = got == want
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f"   got {got!r} want {want!r}"))
    if not ok:
        fails.append(name)


# ---------------------------------------------------------------- the published suite is clean
holes = [(p["id"], why) for p in PROBLEMS for _, why in prompt_holes(p)]
check("no published prompt quotes a character it does not name", holes, [])

# the repaired problem, specifically: it must say which character escapes
r = next(p for p in PROBLEMS if p["id"] == "render_escaped_template")
check("render_escaped_template names ~ as its escape character", "'~'" in r["prompt"], True)
check("and no longer asks for an unnamed one", "''" in r["prompt"], False)

# ------------------------------------------------------- the historical defect is still detected
# Written out rather than recovered from git, so this test fails if the DETECTOR rots, which is
# the thing that let the defect survive every validator it was walked through.
broken = {
    "id": "render_escaped_template",
    "prompt": ("Implement render(tpl, env): tpl is a string. A backslash-like escape character '' "
               "escapes the next single character literally (so '' yields one '', '{' yields '{'). "
               "Rules: if '' is the last character of tpl (nothing to escape), raise ValueError."),
    "tests": "assert render('x', {}) == 'x'",
}
found = prompt_holes(broken)
check("the broken prompt is caught", len(found) >= 3, True)
check("and caught as a lost character, not as an unattested count",
      all("lost from the prompt" in why for _, why in found[:3]), True)

# ------------------------------------------------------------------- attestation still works
benign = {"id": "lcs_string", "prompt": "If there is none, return ''.", "tests": "assert 1 == 1"}
check("an attested empty string is allowed", prompt_holes(benign), [])
# same sentence in a problem nobody attested: nothing about the prose changed, only the id
unattested = dict(benign, id="some_new_problem")
check("the same sentence elsewhere needs attesting before it may ship",
      len(prompt_holes(unattested)), 1)
over = {"id": "lcs_string", "prompt": "return '' and '' again", "tests": "assert 1 == 1"}
check("more uses than attested is a finding, not a rounding error", len(prompt_holes(over)), 1)
check("EMPTY_LITERAL_OK attests exactly the problems it names",
      sorted(EMPTY_LITERAL_OK), sorted({p["id"] for p in PROBLEMS
                                        if "''" in p["prompt"]}))

# ------------------------------------------------- the prompt fingerprint is a real dependency
before = suite_identity(PROBLEMS)
check("suite_identity is stable within a process", suite_identity(PROBLEMS), before)
moved = suite_identity(PROBLEMS[:-1] + [dict(r, prompt=r["prompt"] + " ")])
check("a one-character prompt edit moves suite_identity", moved != before, True)
moved_tests = suite_identity(PROBLEMS[:-1] + [dict(r, tests=r["tests"] + "\n")])
check("a test edit moves it too", moved_tests != before, True)

print()
if fails:
    print(f"{len(fails)} CHECK(S) FAILED — a prompt with a missing character, or a scoreboard "
          "that cannot tell two prompt sets apart")
    sys.exit(1)
print("ALL CHECKS PASSED — every prompt names what its tests require, and a prompt edit cannot "
      "hide behind the layer fingerprint")
