#!/usr/bin/env python3
"""Self-test for the declared-domain rule in author_problems.py. CPU only, no server.

On 2026-11-28 the sharpening layer removed three passes from the champion and only one of them
was the model's fault. The other two were asserts I had invented by asking a reference what it
thought about inputs its own prompt excludes — max_product_after_cut(1) against a prompt saying
2 <= n, and a ragged grid of 'y1:' cells against a prompt saying a rectangular grid of '.' and
'#'. Outside the declared domain the reference owes nothing, so its answer there is not a
specification, and an assert built from it fails correct programs.

This file pins the machinery that keeps that from happening again:

  1. domain_status answers True / False / None, and None (no entry) never becomes gold.
  2. check_domains fails when an entry rejects its own problem's shipped cases — the way the
     missing `import string` silently turned every glob_full_match probe into "out of domain".
     A bug that makes a check return False is only caught by checking the check.
  3. assert_domain_verdict re-reads the arguments out of an assert STRING, so the layer does not
     have to trust the audit's bookkeeping.
  4. mutate_verdict never counts an out-of-domain probe as evidence.
"""

import argparse
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import author_problems as A      # noqa: E402

FAILS = []


def check(name, got, want):
    ok = got == want
    print(f"  {'ok  ' if ok else 'FAIL'} {name:62s} {got!r}")
    if not ok:
        FAILS.append(f"{name}: got {got!r}, want {want!r}")


# ---------------------------------------------------------------- 1. the predicates
print("1. domain_status distinguishes in-domain, out-of-domain and undeclared")
# the two asserts that were wrong, and the one that was real
check("max_product_after_cut(1)  [prompt: 2 <= n <= 1000]",
      A.domain_status("max_product_after_cut", (1,)), False)
check("max_product_after_cut(1000)", A.domain_status("max_product_after_cut", (1000,)), True)
check("max_product_after_cut(1001)", A.domain_status("max_product_after_cut", (1001,)), False)
check("grid_wall_escape(['', 'y1:', 'x_1'], 8)  [prompt: rectangular . and #]",
      A.domain_status("grid_wall_escape", (["", "y1:", "x_1"], 8)), False)
check("grid_wall_escape(['..', '..'], 3)  [open start and finish, only . and #]",
      A.domain_status("grid_wall_escape", (["..", ".."], 3)), True)
check("grid_wall_escape(['S.', '.T'], 3)  [S/T are not in the prompt's alphabet]",
      A.domain_status("grid_wall_escape", (["S.", ".T"], 3)), False)
check("grid_wall_escape(['.#', '#.'], 0)  [both corners are '.' so it IS in-domain]",
      A.domain_status("grid_wall_escape", ([".#", "#."], 0)), True)
check("smallest_fixed_digit_sum(1, 1)  [the real capture]",
      A.domain_status("smallest_fixed_digit_sum", (1, 1)), True)
check("smallest_fixed_digit_sum(0, 5)  [prompt: 1 <= d]",
      A.domain_status("smallest_fixed_digit_sum", (0, 5)), False)
check("coin_change([8, 0, 0], 4)  [a 0 denomination is not a coin]",
      A.domain_status("coin_change", ([8, 0, 0], 4)), False)
check("coin_change([1, 2, 5], 11)", A.domain_status("coin_change", ([1, 2, 5], 11)), True)
check("glob_full_match('ab', '*?*?* *?*?*')  [pattern has a space]",
      A.domain_status("glob_full_match", ("ab", "*?*?* *?*?*")), False)
check("min_swaps_to_sorted([7, 7, 7])  [prompt: DISTINCT ints]",
      A.domain_status("min_swaps_to_sorted", ([7, 7, 7],)), None)
check("word_break(...)  [no entry: nobody declared a domain]",
      A.domain_status("word_break", (["a"], "a")), None)
check("bool is not an int  [True must not pass as 1]",
      A.domain_status("max_product_after_cut", (True,)), False)
# a probe the checker cannot evaluate is not evidence, and a broken checker must not hide
check("grid_wall_escape(None) -> False, not a crash",
      A.domain_status("grid_wall_escape", (None, 1)), False)


# ---------------------------------------------------------------- 2. check the checker
print("\n2. check_domains has teeth")
check("the real table agrees with its own problems' cases", A.check_domains() > 0, True)
saved = A.DOMAIN["edit_distance"]
try:
    A.DOMAIN["edit_distance"] = lambda a: False          # rejects everything, incl. its own cases
    try:
        A.check_domains()
        check("a broken entry raises SystemExit", "returned normally", "SystemExit")
    except SystemExit as e:
        msg = str(e)
        check("a broken entry raises SystemExit", "edit_distance" in msg, True)
        print(f"        says: {msg.splitlines()[1].strip()[:74]}")
finally:
    A.DOMAIN["edit_distance"] = saved
try:
    A.DOMAIN["not_a_problem_id"] = lambda a: True
    try:
        A.check_domains()
        check("an id that no longer exists raises", "returned normally", "SystemExit")
    except SystemExit as e:
        check("an id that no longer exists raises", "not_a_problem_id" in str(e), True)
finally:
    del A.DOMAIN["not_a_problem_id"]
# a validator that raises NameError must NOT be laundered into "out of domain"
A.DOMAIN["edit_distance"] = lambda a: undefined_helper(a)          # noqa: F821
try:
    st = A.domain_status("edit_distance", ("ab", "ab"))
    check("a NameError inside an entry propagates, not silently False",
          f"returned {st!r}", "raised NameError")
except NameError:
    print("  ok   a NameError inside an entry propagates instead of reading as 'out of domain'")
finally:
    A.DOMAIN["edit_distance"] = saved


# ---------------------------------------------------------------- 3. verdict on a string
print("\n3. the layer re-reads each assert's own arguments")
check("refuses the assert that pinned n=1",
      A.assert_domain_verdict("max_product_after_cut", "assert max_product_after_cut(1) == 1"),
      False)
check("accepts an in-domain assert",
      A.assert_domain_verdict("max_product_after_cut",
                              "assert max_product_after_cut(10) == 27"), True)
check("refuses a junk-character grid",
      A.assert_domain_verdict("grid_wall_escape",
                              "assert grid_wall_escape(['', 'y1:', 'x_1'], 8) == -1"), False)
check("a problem with no entry is never checkable -> None -> no gold",
      A.assert_domain_verdict("word_break", "assert word_break('a', ['a']) == True"), None)
check("an unreadable assert is None, and None never becomes gold",
      A.assert_domain_verdict("coin_change", "assert coin_change(x, 4) == -1"), None)
check("a multi-argument list survives the round trip",
      A.assert_domain_verdict("spiral_order",
                              "assert spiral_order([[1, 2], [3, 4]]) == [1, 2, 4, 3]"), True)
check("ragged input is refused even when the reference agrees with itself",
      A.assert_domain_verdict("spiral_order",
                              "assert spiral_order([[], [1]]) == [1]"), False)


# ---------------------------------------------------------------- 4. the audit filter
print("\n4. an out-of-domain probe cannot make a verdict")
case = dict(id="edit_distance",
            prompt="Implement `edit_distance(a, b)` returning the Levenshtein distance.",
            tests="assert edit_distance('ab', 'ab') == 0\n",
            ref="def edit_distance(a, b):\n    return abs(len(a) - len(b))\n")
args = argparse.Namespace(seed=1, probes=40, fuzz=40, mutants=6, max_genuine=0)
own_only = A.mutate_verdict(case, args)
A.DOMAIN["edit_distance"] = lambda a: a == ("ab", "ab")     # only the shipped case is legal
filtered = A.mutate_verdict(case, args)
print(f"        probes with a wide domain: {own_only['nprobes']}   "
      f"with the domain narrowed to one point: {filtered['nprobes']}")
check("narrowing the domain removes probes rather than ignoring the narrowing",
      filtered["nprobes"] < own_only["nprobes"], True)
check("the shipped case is still probed (the domain never starves a problem)",
      filtered["nprobes"] >= 1, True)
A.DOMAIN["edit_distance"] = saved

# ------------------------------------------- 4b. the name the domain is checked against
print("\n4b. a domain is verified against the asserts the problem actually ships")
check("entry_name finds the symbol a reference is written under",
      A.entry_name("min_station_refuels"), "min_refuels")
check("and falls back to the prompt when there is no reference",
      A.entry_name("word_break"), "word_break")
check("so check_domains does not report an unverifiable entry for a naming split",
      A.check_domains() >= 36, True)

# ---------------------------------------------------- 5. gold that is not unique
print("\n5. a prompt that accepts several valid answers gets no gold assert")
check("every ANY_GOLD quote is still verbatim in its prompt",
      A.check_any_gold(), len(A.ANY_GOLD))
check("a problem with one right answer is still sharpenable",
      A.gold_policy("coin_change", "assert coin_change([1], 1) == 1"), (True, None))
ok, why = A.gold_policy("lcs_string", "assert lcs('ab', 'ab') == 'ab'")
check("an ambiguous problem is refused", ok, False)
check("and the reason names the ambiguity rather than the input",
      "any valid answer" in (why or ""), True)
ok, why = A.gold_policy("coin_change", "assert coin_change([8, 0, 0], 4) == 0")
check("an out-of-domain probe keeps the domain reason", ok, False)
check("which is a different sentence from the ambiguity one",
      "outside the domain" in (why or ""), True)
saved_quote = A.ANY_GOLD["lcs_string"]
A.ANY_GOLD["lcs_string"] = "every longest subsequence is the same one"
try:
    A.check_any_gold()
    check("a quote that no longer matches the prompt stops the tool", "it kept running", "SystemExit")
except SystemExit as exc:
    check("a quote that no longer matches the prompt stops the tool",
          "not in the prompt" in str(exc), True)
A.ANY_GOLD["lcs_string"] = saved_quote
check("and the table works again once the quote is honest",
      A.check_any_gold(), len(A.ANY_GOLD))

print()
if FAILS:
    print(f"{len(FAILS)} FAILED:")
    for f in FAILS:
        print("  -", f)
    sys.exit(1)
print("ALL CHECKS PASSED  — the declared-domain rule holds; an assert cannot be invented out of "
      "an input the prompt does not cover")
