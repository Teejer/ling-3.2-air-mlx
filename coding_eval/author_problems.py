"""Author new problems with a local teacher, then AUDIT them before they count.

intake.py already refuses a candidate whose reference solution fails its own tests. That
gate is necessary but not sufficient. The more dangerous bug in LLM-authored problems is a
test suite that is SATISFIED BY WRONG CODE: it silently inflates every future score on the
holdout, which is the one number we use to decide whether training helped.

Three gates here, none of which intake has:

  mutation testing  — perturb the reference solution's AST (swap < for <=, + for -, n for
                      n+1, and for or, True for False) and re-run the candidate's own
                      asserts. A weak suite passes most mutants. We require a kill rate.
  near-duplicate    — token-set Jaccard against the existing suite, because a reworded
                      clone of a trained-on problem is leakage, not a test.
  strengthening     — for every mutant the suite failed to kill, search near-inputs of the
                      suite's own cases for one where the mutant disagrees with the
                      reference, and emit an assert that kills it. Turns "this suite is
                      soft" into a concrete patch, and the patch is verified to work.

Self-audit (2026-11-28): a random sample of 10 problems FROM OUR OWN SUITE scored a median
mutation kill rate of ~55% — 5 of 10 below 70%, one at 28%. Our yardstick is softer than
its pass rates imply. `--audit problems-all.json` re-measures it after any repair.

Usage:
  # 1. author (needs the teacher served; GLM on :11234 by default)
  python author_problems.py --author --n 10 --tier 3 --out candidates-ho.json
  # 2. audit (no GPU): intake-format JSON
  python author_problems.py --audit candidates-ho.json --out clean.json
  python author_problems.py --audit self.json --allow-known-ids      # self-audit
  python author_problems.py --strengthen self.json --out strong.json # patch weak suites
  # 3. validate + promote survivors into problems.py / references.py
  python intake.py candidates-ho.json --promote
"""

import argparse
import ast
import itertools
import json
import random
import re
import string
import subprocess
import sys
import time
import tempfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from problems import PROBLEMS  # noqa: E402
from run_eval import run_tests  # noqa: E402

BANNED = re.compile(r"\b(random|time|datetime|requests|urllib|open|input|__import__)\b")


def asserts(tests):
    return [l for l in tests.splitlines() if l.strip().startswith("assert")]


def jaccard(a, b):
    A = set(re.findall(r"[a-z]+", a.lower()))
    B = set(re.findall(r"[a-z]+", b.lower()))
    return len(A & B) / max(1, len(A | B))


# ------------------------------------------------------------------------ mutation
CMP = {ast.Lt: [ast.LtE, ast.Gt], ast.LtE: [ast.Lt, ast.GtE], ast.Gt: [ast.GtE, ast.Lt],
       ast.GtE: [ast.Gt, ast.LtE], ast.Eq: [ast.NotEq], ast.NotEq: [ast.Eq]}
BIN = {ast.Add: [ast.Sub], ast.Sub: [ast.Add], ast.Mult: [ast.Add],
       ast.FloorDiv: [ast.Mult], ast.Mod: [ast.FloorDiv]}


def mutants(src, cap, seed=0):
    """(label, source) AST perturbations of a reference solution."""
    try:
        ast.parse(src)
    except SyntaxError:
        return
    spots = []
    for i, n in enumerate(ast.walk(ast.parse(src))):
        if type(n) in CMP:
            spots += [(i, "op", o) for o in CMP[type(n)]]
        elif type(n) in BIN:
            spots += [(i, "op", o) for o in BIN[type(n)]]
        elif isinstance(n, ast.BoolOp):
            spots.append((i, "bool", ast.Or if isinstance(n.op, ast.And) else ast.And))
        elif isinstance(n, ast.Constant) and isinstance(n.value, int) \
                and not isinstance(n.value, bool):
            spots += [(i, "int", n.value + 1), (i, "int", n.value - 1)]
        elif isinstance(n, ast.Constant) and isinstance(n.value, bool):
            spots.append((i, "boolconst", not n.value))
    random.Random(seed).shuffle(spots)
    for idx, kind, repl in spots[:cap]:
        t2 = ast.parse(src)
        node = list(ast.walk(t2))[idx]
        try:
            if kind in ("op", "bool"):
                node.op = repl()
            else:
                node.value = repl
            out = ast.unparse(ast.fix_missing_locations(t2))
        except Exception:
            continue
        if out != src:
            yield f"{kind}:{getattr(repl, '__name__', repl)}", out


# -------------------------------------------------------------------- probe inputs
def func_name(c):
    """The callable a test block exercises for this problem.

    `c["_entry"]` is set by the audit when it resolved the reference through references.resolve
    (id, class, prompt name, alias — in that order), which is the authoritative answer. The
    prompt regex is the fallback for candidate problems that have no reference yet.
    """
    if c.get("_entry"):
        return c["_entry"]
    m = re.search(r"`(\w+)\s*\(", c["prompt"])
    return m.group(1) if m else c["id"]


def cases_from(tests, fname):
    """Argument tuples the problem already exercises, harvested from its own asserts."""
    out = []
    for line in asserts(tests):
        try:
            tree = ast.parse(line.strip())
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                    and node.func.id == fname and not node.keywords:
                try:
                    args = tuple(ast.literal_eval(a) for a in node.args)
                except Exception:
                    continue
                if args and args not in out:
                    out.append(args)
    return out


def perturb(value):
    """Near-inputs — the neighbourhood where an off-by-one or an unchecked edge bites."""
    if isinstance(value, bool):
        yield not value
    elif isinstance(value, int):
        yield from [value + 1, value - 1, 0, value * 2, 1 if value == 0 else -1]
    elif isinstance(value, float):
        yield from [value + 0.5, value - 0.5, 0.0]
    elif isinstance(value, str):
        yield from [value + "a", value + " " + value, value[:-1],
                    "" if len(value) < 3 else value[1:]]
    elif isinstance(value, (list, tuple)):
        t = type(value)
        if value:
            first = value[0]
            yield t([*value, first])
            yield t(value[:-1])
            yield t(list(reversed(value)))
            yield t([*value, *([first] if not isinstance(first, list) else first)])
            for alt in perturb(first):
                yield t([*value, alt])
                break
        else:
            yield t([1])


def probe_args(base, seed, cap):
    """The suite's own cases plus single-field perturbations of them, deterministic."""
    out = list(base)
    for args in base:
        for i in range(len(args)):
            for alt in itertools.islice(perturb(args[i]), 4):
                cand = list(args)
                cand[i] = alt
                out.append(tuple(cand))
    seen, uniq = set(), []
    for a in out:
        key = repr(a)                     # args often contain lists: unhashable, repr-safe
        if key not in seen:
            seen.add(key)
            uniq.append(a)
    random.Random(seed).shuffle(uniq)
    return uniq[:cap]


def gen_like(sample, rng, size):
    """A random value of the same shape as an observed argument. Observed values double
    as the element templates, so a list[int] stays a list[int]."""
    if isinstance(sample, bool):
        return rng.random() < 0.5
    if isinstance(sample, int):
        return rng.choice([rng.randint(-3, size + 2), rng.randint(0, 9),
                           -rng.randint(0, size)])
    if isinstance(sample, float):
        return round(rng.uniform(-2.0, size + 1.0), 2)
    if isinstance(sample, str):
        n = rng.randint(0, min(size + 2, 12))
        pool = "aabbcxy -_.,:01"
        return "".join(rng.choice(pool) for _ in range(n))
    if isinstance(sample, tuple):
        return tuple(gen_like(x, rng, size) for x in sample)
    if isinstance(sample, list):
        n = rng.randint(0, size + 2)
        if not sample:
            return [rng.randint(0, size + 1) for _ in range(n)]
        return [gen_like(rng.choice(sample), rng, max(1, size // 2)) for _ in range(n)]
    if isinstance(sample, dict):
        keys = list(sample) or ["a", "b"]
        return {k: gen_like(sample[k], rng, max(1, size // 2))
                for k in keys[: rng.randint(1, len(keys))]} if sample else {}
    return sample


def fuzz_cases(base, seed, n):
    """Type-directed random inputs, sizes ramped so small shapes are covered first."""
    rng = random.Random(seed)
    if not base:
        return []
    width = max(len(a) for a in base)
    tmpl = [list(a) + [0] * (width - len(a)) for a in base]
    out = []
    for i in range(n):
        args = list(rng.choice(tmpl))
        size = 1 + (i * 3) % 10
        out.append(tuple(gen_like(a, rng, size) for a in args))
    return out


def stable(v):
    """Reject outputs whose repr is not reproducible (sets) or not re-evaluable."""
    if isinstance(v, (set, frozenset)):
        return False
    if isinstance(v, (list, tuple)):
        return all(stable(x) for x in v)
    if isinstance(v, dict):
        return all(stable(k) and stable(x) for k, x in v.items())
    try:
        return repr(eval(repr(v), {})) == repr(v)
    except Exception:
        return False


RUNNER = '''
import resource, sys
resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
try:
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
except Exception:
    pass
sys.path.insert(0, ".")
import sol
from cases import CASES


def stable(v):
    if isinstance(v, (set, frozenset)):
        return False
    if isinstance(v, (list, tuple)):
        return all(stable(x) for x in v)
    if isinstance(v, dict):
        return all(stable(k) and stable(x) for k, x in v.items())
    try:
        return repr(eval(repr(v), {})) == repr(v)
    except Exception:
        return False


out = []
for a in CASES:
    try:
        v = getattr(sol, FNAME)(*a)
        out.append(["ok", repr(v) if stable(v) else "unstable"])
    except Exception as e:
        out.append(["err", type(e).__name__])
print(repr(out))
'''


def run_cases(wd, src, fname, cases):
    """Evaluate one candidate implementation over `cases`, returning a comparable list.

    Cases travel as a Python module rather than JSON: a tuple argument has to stay a
    tuple and True has to stay True, or the gold value we print in a generated assert
    was measured on a different call than the assert makes.
    """
    Path(wd, "sol.py").write_text(src)
    Path(wd, "cases.py").write_text("CASES = " + repr(list(cases)) + "\n")
    Path(wd, "runner.py").write_text(RUNNER.replace("FNAME", repr(fname)))
    try:
        # -B: mutant sources are frequently the same length as their neighbour and are
        # written within the same second, which is exactly when python's timestamp-based
        # .pyc invalidation serves the PREVIOUS file. Without -B a mutation test silently
        # re-runs the same candidate and reports mutants as surviving.
        p = subprocess.run([sys.executable, "-B", "runner.py"], cwd=wd, capture_output=True,
                           text=True, timeout=180)
    except subprocess.TimeoutExpired:
        return [["timeout"]]
    line = (p.stdout or "").strip().splitlines()
    if not line:
        return [["crash", (p.stderr or "")[-160:]]]
    try:
        got = ast.literal_eval(line[-1])
        return got if isinstance(got, list) and len(got) == len(cases) else [["mismatch"]]
    except (SyntaxError, ValueError):
        return [["unparsable", line[-1][:120]]]


# --------------------------------------------------------- declared input domains
# A probe only PROVES something when the prompt covers it. Outside the declared domain the
# reference is free to return anything at all — `min_swaps_to_sorted` promises distinct
# integers and answers [7, 7, 7] with 1, `max_product_after_cut` says 2 <= n and its n = 1
# value is an accident of the rank map. Deriving gold from such a probe writes an assert that
# fails correct programs, which is worse than a soft suite. So each entry below is
# transcribed from the problem's own prompt text, and:
#
#   * a probe that violates its entry is dropped — it cannot make a verdict;
#   * a problem with no entry has an UNDECLARED domain: divergences there are reported but
#     never sharpened, because nobody has written down what the function owes.
#
# These are also deliberately tighter than the prose where prose is silent (a probe cap of a
# few hundred cells). Tighter never produces an unfair assert; looser does.
def _isint(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _ilist(xs, lo=None, hi=None, maxlen=400, distinct=False):
    return (isinstance(xs, list) and len(xs) <= maxlen
            and all(_isint(v) and (lo is None or v >= lo) and (hi is None or v <= hi)
                    for v in xs)
            and (not distinct or len(set(xs)) == len(xs)))


def _strgrid(rows, chars, max_side=60, nonempty=True):
    """A rectangular grid of single-character cells, '' and [[]] handled per `nonempty`."""
    if not isinstance(rows, list) or not all(isinstance(r, str) for r in rows):
        return False
    if nonempty and (not rows or any(not r for r in rows)):
        return False
    if any(len(r) != len(rows[0]) for r in rows):
        return False
    if max(len(rows), rows and len(rows[0]) or 0) > max_side:
        return False
    return all(set(r) <= set(chars) for r in rows)


def _intgrid(m, values=None, max_side=30):
    if not isinstance(m, list) or not all(isinstance(r, list) for r in m):
        return False
    if any(len(r) != len(m[0]) for r in m):
        return False
    if max(len(m), len(m[0]) if m else 0) > max_side:
        return False
    return all(_isint(v) and (values is None or v in values) for r in m for v in r)


def _pairs(xs, maxn=1000, dur_positive=False):
    return (isinstance(xs, list) and len(xs) <= maxn
            and all(isinstance(t, tuple) and len(t) == 2 and all(_isint(v) for v in t)
                    and (not dur_positive or t[0] > 0) for t in xs))


DOMAIN = {
    # prompt: "the next lexicographic permutation of the list (duplicates allowed)"
    "next_perm": lambda a: len(a) == 1 and _ilist(a[0], maxlen=20),
    # prompt: two strings, single-character edits
    "edit_distance": lambda a: (len(a) == 2 and all(isinstance(x, str) and len(x) <= 200
                                                    and x.isascii() for x in a)),
    # prompt: "coins unlimited supply", amount to make. Values are denominations: a 0 or
    # negative coin is not covered by the prose, so it is out (that is what killed the
    # coin_change([8, 0, 0], 4) assert — its gold was the reference's opinion, not the spec's)
    "coin_change": lambda a: (len(a) == 2 and _ilist(a[0], lo=1, hi=10000, maxlen=20)
                              and _isint(a[1]) and 0 <= a[1] <= 10000),
    # prompt: "the digit string s", 4 parts, each 0-255, no leading zeros
    "restore_ips": lambda a: (len(a) == 1 and isinstance(a[0], str) and len(a[0]) <= 20
                              and all(c in "0123456789" for c in a[0])),
    # prompt: "the (possibly non-square) matrix m"
    "spiral_order": lambda a: len(a) == 1 and _intgrid(a[0]),
    # prompt: integers, empty input allowed, negative limit allowed (answer 0)
    "longest_bounded_window": lambda a: (len(a) == 2 and _ilist(a[0], maxlen=200)
                                         and _isint(a[1])),
    # prompt: pairs of integers, "Raise ValueError if either denominator is zero" — a raise is
    # not assertable with ==, so a zero denominator may not be used as a probe
    "fraction_add": lambda a: (len(a) == 2 and all(isinstance(t, tuple) and len(t) == 2
                                                   and all(_isint(v) for v in t) and t[1] != 0
                                                   for t in a)),
    # prompt: "for an integer n with 2 <= n <= 1000"
    "max_product_after_cut": lambda a: len(a) == 1 and _isint(a[0]) and 2 <= a[0] <= 1000,
    # prompt: "nonempty rectangular grid of strings containing only '.' and '#', nonnegative
    # k", and "both [start and finish] are guaranteed open"
    "grid_wall_escape": lambda a: (len(a) == 2 and _strgrid(a[0], ".#") and _isint(a[1])
                                   and a[1] >= 0 and a[0][0][0] == "."
                                   and a[0][-1][-1] == "."),
    # prompt: "rectangular list of rows of 0/1 ints", [] and [[]] are 0 islands
    "count_islands": lambda a: len(a) == 1 and _intgrid(a[0], values=(0, 1)),
    # prompt: "Text contains only lowercase ASCII letters", pattern adds ? and *, "Inputs are
    # guaranteed valid", both at most 1000
    "glob_full_match": lambda a: (len(a) == 2
                                  and isinstance(a[0], str) and len(a[0]) <= 1000
                                  and set(a[0]) <= set(string.ascii_lowercase)
                                  and isinstance(a[1], str) and len(a[1]) <= 1000
                                  and set(a[1]) <= set(string.ascii_lowercase + "?*")),
    # prompt: "nonempty list of integers ... at most 1000 elements"; empty -> None is pinned
    "max_product_slice": lambda a: len(a) == 1 and _ilist(a[0], maxlen=1000),
    # prompt: "|numerator|, |denominator| <= 1000", ZeroDivisionError excluded as above
    "repeating_decimal": lambda a: (len(a) == 2 and all(_isint(v) and abs(v) <= 1000 for v in a)
                                    and a[1] != 0),
    # prompt: "words is a list of nonempty lowercase ASCII strings, width is an integer, at
    # most 1000 words and 1000 total letters"; ValueError when width <= 0 or a word is longer
    "min_ragged_wrap": lambda a: (len(a) == 2 and isinstance(a[0], list) and len(a[0]) <= 1000
                                  and all(isinstance(w, str) and w
                                          and set(w) <= set(string.ascii_lowercase)
                                          for w in a[0])
                                  and sum(len(w) + 1 for w in a[0]) <= 1200
                                  and _isint(a[1]) and a[1] > 0
                                  and all(len(w) <= a[1] for w in a[0])),
    # prompt: "nonempty rectangular grid ... exactly one S and one T", cells . # a-c A-C,
    # "at most 1000 cells"
    "grid_keys_shortest_path": lambda a: (len(a) == 1 and _strgrid(a[0], ".#STabcABC", 40)
                                          and sum(r.count("S") for r in a[0]) == 1
                                          and sum(r.count("T") for r in a[0]) == 1
                                          and len(a[0]) * len(a[0][0]) <= 1000),
    # prompt: "0 <= rows, cols <= 8"
    "count_grid_independent_sets": lambda a: (len(a) == 2
                                              and all(_isint(v) and 0 <= v <= 8 for v in a)),
    # prompt: "0 <= stones <= 1000 and moves is a nonempty list of distinct positive integers"
    "first_winning_subtraction_move": lambda a: (len(a) == 2 and _isint(a[0])
                                                 and 0 <= a[0] <= 1000
                                                 and _ilist(a[1], lo=1, maxlen=50, distinct=True)),
    # prompt: "at most 1000 jobs ... (duration, deadline) pair with positive integer duration
    # and an integer deadline"; empty list -> 0 is pinned
    "minimum_max_lateness": lambda a: len(a) == 1 and _pairs(a[0], dur_positive=True),
    # prompt: "the smallest nonnegative integer whose decimal representation has exactly d
    # digits and whose digits sum to s, or -1 if no such integer exists. Here 1 <= d <= 1000
    # and s >= 0". s above 9d is in-domain (the answer is -1); the cap below is a probe budget,
    # not a claim about the problem, and tighter caps never produce an unfair assert.
    "smallest_fixed_digit_sum": lambda a: (len(a) == 2 and _isint(a[0]) and 1 <= a[0] <= 1000
                                           and _isint(a[1]) and 0 <= a[1] <= 9000),
}


def domain_status(pid, argvals):
    """True / False / None: inside the declared domain, outside it, or nobody declared one.

    A probe shaped nothing like the function's inputs (an empty grid indexed at [0][0]) is
    simply not in the domain, so shape errors mean False. A NameError or SyntaxError inside the
    validator is a bug in THIS file, and swallowing that turned every probe for a problem into
    "undeclared" — which reads as evidence and is nothing of the sort — so it is re-raised.
    """
    check = DOMAIN.get(pid)
    if check is None:
        return None
    try:
        return bool(check(tuple(argvals)))
    except (TypeError, IndexError, KeyError, AttributeError, ValueError):
        return False
    # anything else (NameError, ZeroDivisionError-free...) is a broken entry: let it crash


def entry_name(pid):
    """The symbol references.py implements `pid` with, or the prompt's name if there is none.

    ids and symbol names differ more often than you would think (`roman` -> roman_to_int,
    `histogram` -> largest_rectangle, `egyptian_greedy` -> egyptian), and a lookup by id alone
    silently skipped 18 problems in the audit.
    """
    prob = next((p for p in PROBLEMS if p["id"] == pid), None)
    if prob is None:
        return pid
    import references as R
    name, _ = R.resolve(pid, prob.get("prompt", ""))
    return name or func_name(prob)


def ref_header():
    """The import lines of references.py, for a source block assembled from single definitions."""
    import references as R
    return "\n".join(l for l in R._SNAPSHOT.splitlines() if re.match(r"(import |from )", l))


def reference_source(pid):
    """The exact source block the audit executes for `pid`, or None if nothing resolves.

    One assembly path, so the audit, the emitter and the pre-flight cannot drift into testing
    three different things.
    """
    import references as R
    name, obj = R.resolve(pid, next((p["prompt"] for p in PROBLEMS if p["id"] == pid), ""))
    if obj is None:
        return None, None
    return name, ref_header() + "\n\n" + R.source_of(name) + "\n" + R.extra_source(pid)


def check_references():
    """Pre-flight: every problem's own asserts must pass against the reference the audit runs.

    validate_problems.py execs references.py as a single namespace, so it cannot see the lookup
    the audit performs. A problem whose reference sits under a name the resolver misses is
    silently unaudited — that gap hid five held-out problems — and a reference assembled without a
    second symbol it calls fails its own tests for a reason that is not a defect. Both look like
    properties of the suite and are properties of this file, so they are checked here, by name,
    before anything is measured.
    """
    import tempfile

    import references as R
    from problems import HOLDOUT_IDS
    from run_eval import run_tests, tests_of

    R.check_aliases()
    broken, shapes, missing = [], [], []
    with tempfile.TemporaryDirectory(dir="/private/tmp/opencode") as wd:
        for prob in PROBLEMS:
            name, src = reference_source(prob["id"])
            if src is None:
                missing.append(prob["id"])
                continue
            if isinstance(R.resolve(prob["id"], prob["prompt"])[1], type):
                shapes.append(prob["id"])
            st, detail = run_tests(wd, src, tests_of(prob))
            if st != "PASS":
                broken.append(f"{prob['id']} ({name}): {st} {detail[:80]}")
    if missing or broken:
        raise SystemExit("references cannot answer for their own problems, refusing to audit:\n  "
                         + "\n  ".join([f"{m}: no reference under any name" for m in missing] + broken)
                         + "\n  (add the symbol, an entry in references.ALIASES, or fix the reference)")
    print(f"references: {len(PROBLEMS) - len(shapes)} function-shaped, {len(shapes)} class-shaped "
          f"({', '.join(shapes)}) — every problem's own asserts pass against the assembled source")
    print("  the audit exercises f(*args), so class-shaped problems get no mutants: "
          f"{', '.join(i for i in shapes if i in HOLDOUT_IDS) or 'none of them held out'}")
    return len(PROBLEMS)


def check_domains():
    """Every DOMAIN entry must accept its own problem's existing cases.

    If a domain check rejects a case the suite already ships, the check misreads the prompt (or
    the shipped case violates the stated spec — either way, the audit for that problem is
    built on sand). Run before any audit or emit; silent-zero was the failure mode.
    """
    bad = []
    for pid in sorted(DOMAIN):
        prob = next((p for p in PROBLEMS if p["id"] == pid), None)
        if prob is None:
            bad.append(f"{pid}: no such problem (renamed id in DOMAIN?)")
            continue
        fname = func_name(prob)
        own = cases_from(prob["tests"], fname)
        if not own:
            bad.append(f"{pid}: no literal cases to check the domain against")
            continue
        for a in own:
            st = domain_status(pid, a)
            if st is not True:
                bad.append(f"{pid}: rejects its own case {repr(a)[:60]} (status {st})")
    if bad:
        raise SystemExit("DOMAIN is wrong, refusing to audit:\n  " + "\n  ".join(bad))
    return len(DOMAIN)


# ------------------------------------------------------------------ mutant verdicts
def mutate_verdict(c, args, tests=None):
    """Classify each perturbation of the reference as KILLED / GENUINE / EQUIVALENT.

    A naive "mutation kill rate" is not a measurement of test quality, because a large
    share of AST mutants change behaviour the SPEC never pins down — tie-break order in a
    max() key, the direction a scan runs, a sentinel that never surfaces. A suite forced
    to kill those would be over-specified and would then reject correct alternative
    solutions, which is worse for a coding benchmark than softness. So a mutant only
    counts against the suite when the probe search PROVES it disagrees with the reference
    on some input; a mutant that agrees everywhere is equivalent-as-far-as-we-can-tell.

      killed    the suite already rejects it
      genuine   the suite ACCEPTS it and it provably computes something else   <-- weak
      equiv     no divergence found among the probes (not held against the suite)
    """
    tests = c["tests"] if tests is None else tests
    fname, pid = func_name(c), c["id"]
    base = cases_from(tests, fname)
    tiered = ([(a, "own") for a in base]
              + [(a, "perturbed") for a in probe_args(base, args.seed, args.probes)[len(base):]]
              + [(a, "fuzz") for a in fuzz_cases(base, args.seed, args.fuzz)])
    # an out-of-domain probe is not evidence: the reference owes nothing there. An UNDECLARED
    # probe is kept, so the audit still reports what it found, but nothing derived from it may
    # become an assert (see DOMAIN).
    probes, tiers, declared, seen = [], [], [], set()
    for a, tier in tiered:
        key = repr(a)
        if key in seen:
            continue
        if domain_status(pid, a) is False:
            continue
        seen.add(key)
        probes.append(a)
        tiers.append(tier)
        declared.append(domain_status(pid, a) is True)
    killed = genuine = undeclared = equiv = silent = 0
    proposals = []
    with tempfile.TemporaryDirectory(dir="/private/tmp/opencode") as wd:
        gold = run_cases(wd, c["ref"], fname, probes) if probes else []
        good = [(i, p, g) for i, (p, g) in enumerate(zip(probes, gold))
                if g[0] == "ok" and g[1] != "unstable"]
        for label, msrc in mutants(c["ref"], args.mutants, args.seed):
            if run_tests(wd, msrc, tests)[0] != "PASS":
                killed += 1
                continue
            res = run_cases(wd, msrc, fname, probes) if probes else []
            hit, silent_only = None, False
            for i, argvals, gold in good:
                if i >= len(res) or res[i] == gold:
                    continue
                if gold[0] == "ok" and res[i][0] == "ok" and ordering_only(gold[1], res[i][1]):
                    silent_only = True          # same multiset, different order: spec-silent
                    continue
                hit = (i, argvals, gold)
                break
            if hit is None:
                equiv += 1
                if silent_only:
                    silent += 1
            else:
                genuine += 1
                if not declared[hit[0]]:
                    undeclared += 1
                # the evidence, not just the tally: probe, the reference's answer, the mutant's
                # answer, and the mutant source, so a reader can re-run the claim years later
                proposals.append(dict(label=label, tier=tiers[hit[0]], declared=declared[hit[0]],
                                      args=hit[1], gold=hit[2][1], mutant=msrc))
    return dict(killed=killed, genuine=genuine, genuine_undeclared=undeclared, equiv=equiv,
                silent=silent, nprobes=len(probes), ncases=len(base), proposals=proposals)


def assert_for(fname, proposal):
    """A proposed extra assert for one proven-divergent mutant, or None if unreadable.

    A bool is pinned with `is`, not `==`: the prompts that return a bool say so, and
    `f(x) == True` lets a function that returns 1, or a match object, or a nonempty string pass
    a test whose whole point is that the answer is a boolean. The problems' own asserts use `is`.
    """
    argvals, gold_repr = proposal["args"], proposal["gold"]
    rhs = f"is {gold_repr}" if gold_repr.strip() in ("True", "False") else f"== {gold_repr}"
    stmt = f"assert {fname}({', '.join(repr(x) for x in argvals)}) {rhs}"
    if len(stmt) > 150:
        return None
    try:
        ast.parse(stmt)
        ast.literal_eval(gold_repr)      # the RHS must be a literal, never a repr() blob
        return stmt
    except (SyntaxError, ValueError):
        return None


def ordering_only(gold_repr, res_repr):
    """True when the two answers hold the same elements and differ only in ORDER.

    Such a divergence is usually the spec being silent about tie-breaking, not a bug. A
    test that locks it in would reject correct alternative solutions, which is worse for a
    coding benchmark than leaving the mutant alive, so these proposals are dropped.
    """
    try:
        g = ast.literal_eval(gold_repr)
    except (SyntaxError, ValueError):
        return False
    if not isinstance(g, (list, set)):
        return False
    try:
        r = ast.literal_eval(res_repr)
    except (SyntaxError, ValueError):
        return False
    if not isinstance(r, (list, set)) or len(r) != len(g):
        return False
    key = lambda xs: sorted(map(repr, xs))          # noqa: E731
    return key(list(g)) == key(list(r))


def strengthen(c, args):
    """Patch a soft suite: one assert per proven-divergent mutant, verified to kill it.

    Out-of-domain proposals are already gone (mutate_verdict drops them). What remains may
    still come from a problem whose domain nobody wrote down in DOMAIN — that is allowed here,
    because this path ends in a human reading a diff, but the count is returned so the caller
    can say out loud how much of the new gold rests on the reference's opinion alone.
    """
    before = mutate_verdict(c, args)
    fname = func_name(c)
    added = []
    for prop in before["proposals"]:
        stmt = assert_for(fname, prop)
        if stmt and stmt not in added:
            added.append(stmt)
    if not added:
        return c["tests"], [], before
    new_tests = c["tests"].rstrip() + "\n" + "\n".join(added) + "\n"
    return new_tests, added, mutate_verdict(c, args, tests=new_tests)


def undeclared_note(pid, proposals):
    """How much of this problem's new gold has no declared domain behind it."""
    if pid in DOMAIN or not proposals:
        return ""
    return f"  [domain undeclared: {len(proposals)} asserts rest on the reference alone]"


# ------------------------------------------------------------------------- scoring
def audit_one(c, pool, args):
    """(reasons, stats). No reasons = fit to become a scored test."""
    missing = [f for f in ("id", "tag", "title", "prompt", "tests", "ref") if f not in c]
    if missing:
        return [f"SKIP missing {missing[0]}"], {}
    if c["id"] in {p["id"] for p in pool} and not args.allow_known_ids:
        return ["SKIP duplicate id"], {}
    if '"""' in c["tests"] + c["prompt"] + c["ref"]:
        return ["SKIP triple quotes (breaks problems.py)"], {}
    reasons, stats = [], {}
    n_assert = len(asserts(c["tests"]))
    stats["asserts"] = n_assert
    if n_assert < args.min_tests:
        reasons.append(f"only {n_assert} asserts < {args.min_tests}")
    if BANNED.search(c["ref"]):
        reasons.append(f"non-deterministic import/call: {BANNED.findall(c['ref'])[:3]}")
    sims = sorted(((jaccard(c["prompt"], p["prompt"]), p["id"]) for p in pool
                   if p["id"] != c["id"]), reverse=True)
    stats["nearest"] = f"{sims[0][1]}:{sims[0][0]:.2f}" if sims else "-"
    if sims and sims[0][0] > args.max_sim:
        reasons.append(f"near-duplicate of {sims[0][1]} (jaccard {sims[0][0]:.2f})")
    with tempfile.TemporaryDirectory(dir="/private/tmp/opencode") as wd:
        st, detail = run_tests(wd, c["ref"], c["tests"])
    if st != "PASS":
        return [f"ref fails its own tests: {st} {detail[:80]}"], stats
    v = mutate_verdict(c, args)
    tot = v["killed"] + v["genuine"] + v["equiv"]
    stats.update(killed=v["killed"], genuine=v["genuine"], equiv=v["equiv"],
                 silent=v["silent"], nprobes=v["nprobes"], ncases=v["ncases"],
                 genuine_undeclared=v["genuine_undeclared"],
                 kill=v["killed"] / tot if tot else 0.0)
    stats["_proposals"] = v["proposals"]      # raw objects; never JSON-serialised
    if v["genuine"] > args.max_genuine:
        reasons.append(f"WEAK TESTS: {v['genuine']} proven-divergent wrong programs pass it "
                       f"(killed {v['killed']}, equivalent {v['equiv']})")
    return reasons, stats


def suite_audit(args):
    """Sharpness report for problems.py itself, for every problem that has a reference."""
    import references as R
    pool, rows, proposals, evidence = PROBLEMS, [], {}, {}
    todo = []
    classes, missing = [], []
    for p in pool:
        name, obj = R.resolve(p["id"], p["prompt"])
        if obj is None:
            missing.append(p["id"])
        elif isinstance(obj, type):
            classes.append(p["id"])      # a class needs `add(); median()`, not f(*args)
        else:
            todo.append((p, name, obj))
    print(f"suite audit: {len(todo)}/{len(pool)} problems have a function reference "
          f"({len(classes)} class-shaped: {', '.join(classes) or '-'}; "
          f"{len(missing)} with no reference: {', '.join(missing) or '-'})\n")
    for p, ref_name, obj in todo:
        c = dict(p, ref=reference_source(p["id"])[1], _entry=ref_name)
        reasons, st = audit_one(c, pool, args)
        seen_s, decl_s, ev = [], [], []
        for x in st.get("_proposals", []):
            s = assert_for(func_name(c), x)
            if not s or s in seen_s:
                continue
            seen_s.append(s)
            if x["declared"]:
                decl_s.append(s)
            ev.append(dict(assert_stmt=s, tier=x["tier"], declared=x["declared"],
                           args=repr(x["args"]), gold=x["gold"], mutant=x["mutant"]))
        proposals[p["id"]] = decl_s          # only in-domain, declared gold may be sharpened
        evidence[p["id"]] = ev
        rows.append((p["id"], st, bool(reasons)))
        if "killed" not in st:
            print(f"  DEAD {p['id']:36s} reference does not satisfy its own tests: "
                  f"{'; '.join(reasons)[:60]}")
            continue
        flag = "WEAK" if any(r.startswith("WEAK") for r in reasons) else (
            "note" if reasons else "ok  ")
        print(f"  {flag} {p['id']:36s} asserts={st['asserts']:>2} killed={st['killed']:>2} "
              f"genuine={st['genuine']:>2}({st['genuine'] - st['genuine_undeclared']} in-domain) "
              f"equiv={st['equiv']:>2} order-only={st['silent']:>2} "
              f"probes={st['nprobes']:>3} -> {len(proposals[p['id']])} sharpenable")
    sharp = [r for r in rows if "killed" in r[1]]
    dead = [r[0] for r in rows if "killed" not in r[1]]
    weak = [r for r in sharp if r[1]["genuine"] > args.max_genuine]
    proven = [r for r in sharp if r[1]["genuine"] - r[1]["genuine_undeclared"] > args.max_genuine]
    print(f"\n{len(weak)}/{len(sharp)} audited problems ACCEPT proven-wrong programs")
    print(f"{sum(r[1]['genuine'] for r in sharp)} proven-divergent wrong programs "
          f"pass the suite as a whole")
    print(f"  of those, {sum(r[1]['genuine'] - r[1]['genuine_undeclared'] for r in sharp)} "
          f"diverge on inputs the prompt actually declares, over {len(proven)} problems;")
    print(f"  the rest diverge only where no domain is written down in DOMAIN, so the "
          f"reference's answer there is not a spec — they stay unsharpened")
    if dead:
        print(f"{len(dead)} references do not satisfy their own tests: {dead}")
    out = Path(args.out or "suite-sharpness.json")
    out.write_text(json.dumps(dict(
        args=dict(mutants=args.mutants, probes=args.probes, fuzz=args.fuzz,
                  max_genuine=args.max_genuine, seed=args.seed),
        audited=[r[0] for r in sharp], weak=[r[0] for r in weak], dead_references=dead,
        proven_weak=[r[0] for r in proven],
        # NOTE `weak` counts every divergence, including on inputs with no declared domain,
        # because that is what the authoring gate has always used: a freshly authored problem
        # has no DOMAIN entry, so narrowing `weak` to declared-only would make the gate pass
        # every new problem on day one. `proven_weak` is the defensible statement about the
        # frozen suite; `weak` stays the conservative flag for review.
        per_problem={i: dict(asserts=s["asserts"], killed=s["killed"], genuine=s["genuine"],
                             genuine_in_domain=s["genuine"] - s["genuine_undeclared"],
                             equiv=s["equiv"], silent=s["silent"]) for i, s, _ in sharp},
        proposed_asserts=proposals, evidence=evidence), indent=1))
    print(f"report -> {out}")
    print("proposed asserts are DERIVED FROM THE REFERENCE: before adding one, check the "
          "prompt really pins that output down — tie-breaks and undefined edges must not be "
          "locked in or the suite starts failing correct alternative solutions.")
    if args.emit_extra:
        emit_extra(proposals, args, prior=load_prior(args.merge_from), evidence=evidence)


def from_report(args):
    """Re-emit the layer from a stored audit report, without re-running the mutation search.

    The audit is ~4 minutes of subprocess churn; deciding what the instrument enforces happens
    more often than that, and a rule change (a new DOMAIN entry, say) should be applicable
    against the evidence we already have. `proposed_asserts` was frozen under the DOMAIN table of
    the day, so proposals are also re-derived from `evidence` — the stored mutant, probe and gold
    — which lets a domain written down later revive an audit that was silent about it, and lets
    every emitted assert be checked against the program it claims to kill.
    """
    rep = json.loads(Path(args.from_report).read_text())
    proposals = {k: list(v) for k, v in (rep.get("proposed_asserts") or {}).items()}
    if not proposals and not rep.get("evidence"):
        raise SystemExit(f"{args.from_report} has no proposed_asserts or evidence")
    by = {p["id"]: p for p in PROBLEMS}
    revived = 0
    for pid, rows in (rep.get("evidence") or {}).items():
        prob = by.get(pid)
        if prob is None:
            continue
        for e in rows:
            try:
                argvals = ast.literal_eval(e["args"])
            except (ValueError, SyntaxError):
                continue
            stmt = assert_for(func_name(prob), dict(args=argvals, gold=e["gold"]))
            if stmt and stmt not in proposals.setdefault(pid, []):
                proposals[pid].append(stmt)
                revived += 1
    check_domains()
    print(f"{revived} asserts re-derived from stored evidence (including domains added later)")
    emit_extra(proposals, args, prior=load_prior(args.merge_from), evidence=rep.get("evidence"))


def assert_domain_verdict(pid, stmt):
    """Re-check an assert string against DOMAIN by parsing its argument tuple back out.

    The layer is the last line of defence before a probe becomes law for every future run, so it
    does not trust the audit's bookkeeping: whatever produced the statement, its arguments have
    to sit inside the domain the prompt declares. False = outside it; None = we cannot tell
    (no DOMAIN entry, or the call is not a literal we can read), and "cannot tell" never
    becomes gold.
    """
    prob = next((p for p in PROBLEMS if p["id"] == pid), None)
    if prob is None or pid not in DOMAIN:
        return None
    calls = cases_from(stmt, func_name(prob))
    if not calls:
        return None
    return all(domain_status(pid, a) is True for a in calls)


def emit_extra(proposals, args, prior=None, evidence=None):
    """Write the sharpening asserts into a tests_extra.py for run_eval to layer on.

    An assert is refused on three grounds. A held-out problem is never sharpened: that set is
    the frozen instrument deciding whether training helped, and moving it mid-experiment would
    make every previous number incomparable. A probe outside DOMAIN is refused even if the
    reference agrees with itself — outside the declared domain the reference's answer is not a
    spec, and two of the 2026-11-28 asserts were dropped for exactly that reason
    (`max_product_after_cut(1)`, `grid_wall_escape(['', 'y1:', 'x_1'], 8)`). And a problem with
    no DOMAIN entry at all gets no new gold: if nobody has written down what the function owes,
    nothing beyond its own shipped tests may be pinned. Finally an assert is only written if the
    reference passes the ENLARGED suite, so a proposal can never break a real problem.

    `prior` carries the existing layer forward: an assert is not required to still be needed by
    a mutant to be worth keeping, only to be in-domain and true of the reference. Without this
    the layer would drift every time the probe search happened to miss a mutant.
    """
    from problems import HOLDOUT_IDS
    by = {p["id"]: p for p in PROBLEMS}
    extra, kept, refused = {}, 0, []
    carry = {}
    # union, not just the report's keys: a problem the mutation search happened to find nothing
    # new for still needs its existing asserts re-validated, or the layer shrinks every time the
    # probe search misses a mutant, and every shrink is a silent softening of the instrument.
    for pid in sorted(set(proposals) | set(prior or {})):
        stmts = proposals.get(pid, [])
        if pid in HOLDOUT_IDS:
            if stmts or (prior or {}).get(pid):
                refused.append((pid, "held out — the frozen set is not sharpened"))
            continue
        if pid not in by or R.resolve(pid, by[pid]["prompt"])[1] is None:
            if stmts or (prior or {}).get(pid):
                refused.append((pid, "no reference to check gold against"))
            continue
        if pid not in DOMAIN:
            n = len(stmts) + len((prior or {}).get(pid, []))
            if n:
                refused.append((pid, f"{n} asserts refused: no DOMAIN entry, so no probe here "
                                     f"has a stated input contract"))
            continue
        prob = by[pid]
        have = {a.strip() for a in asserts(prob["tests"])}
        ref_name, src = reference_source(pid)
        # an evidence row claims two things: this program is wrong, and this assert separates it.
        # An assert that no longer separates is not evidence-backed, whatever else it pins, so
        # the claim is re-checked here rather than trusted from the report.
        must_kill = {}
        for e in (evidence or {}).get(pid, []):
            try:
                av = ast.literal_eval(e["args"])
            except (ValueError, SyntaxError):
                continue
            stmt = assert_for(func_name(prob), dict(args=av, gold=e["gold"]))
            if stmt:
                must_kill[stmt.strip()] = e["mutant"]
        want = list(stmts) + list((prior or {}).get(pid, []))
        good, seen = [], set()
        for s in want:
            s = s.strip()
            if not s or s in have or s in seen:
                continue
            seen.add(s)
            verdict = assert_domain_verdict(pid, s)
            if verdict is False:
                refused.append((pid, f"{s[:44]} -> probe is outside the declared domain"))
                continue
            if verdict is None:
                refused.append((pid, f"{s[:44]} -> arguments not checkable against DOMAIN"))
                continue
            enlarged = prob["tests"].rstrip() + "\n" + "\n".join(good) + "\n" + s + "\n"
            with tempfile.TemporaryDirectory(dir="/private/tmp/opencode") as wd:
                st, _ = run_tests(wd, src, enlarged)
            if st == "PASS":
                victim = must_kill.get(s)
                if victim is not None:
                    with tempfile.TemporaryDirectory(dir="/private/tmp/opencode") as wd:
                        mst, _ = run_tests(wd, victim, enlarged)
                    if mst == "PASS":
                        refused.append((pid, f"{s[:44]} -> keeps PASSing the mutant it "
                                             f"claims to kill"))
                        continue
                good.append(s)
                kept += 1
                if s not in [x.strip() for x in stmts]:
                    carry[pid] = carry.get(pid, 0) + 1
            else:
                refused.append((pid, f"{s[:44]} -> {st}"))
        if good:
            extra[pid] = "\n".join(good) + "\n"
    body = (
        '"""Extra asserts that close holes the sharpness audit found '
        f'({time.strftime("%Y-%m-%d")}).\n\n'
        "Each one came from `author_problems.py --suite-audit`: an AST mutant of the "
        "reference\nthat the original suite ACCEPTED and that provably computes a different "
        "answer on the\nprobe input. So every assert here kills a wrong program that used to "
        "score PASS.\nOrdering-only divergences — tie-breaks the prompt never pins down — were "
        "dropped on\npurpose, because a test that locks in an unspecified tie-break fails "
        "correct\nalternative solutions, which is a worse benchmark than a soft one.\n\n"
        "Every probe here is inside the input domain its prompt declares (the DOMAIN table in\n"
        "author_problems.py). That rule is what removed `max_product_after_cut(1) == 1` (the\n"
        "prompt says 2 <= n) and `grid_wall_escape(['', 'y1:', 'x_1'], 8) == -1` (the prompt\n"
        "says a rectangular grid of '.' and '#'): outside the domain the reference is free to\n"
        "answer anything, so its output there is not a specification and pinning it would fail\n"
        "correct programs. A problem with no DOMAIN entry gets no new gold for the same reason.\n\n"
        "Held-out problems are deliberately absent: that set stays frozen so round-to-round\n"
        "comparisons mean something. Regenerate with\n"
        "  python author_problems.py --suite-audit --out reports/suite-sharpness.json\n"
        "  python author_problems.py --from-report reports/suite-sharpness.json \\\n"
        "      --emit-extra tests_extra.py        # carries the surviving layer forward\n"
        "Scores produced before this layer are in results/*-104.json and are not comparable\n"
        "per problem. run_eval refuses to score at all if any block here fails to compile.\n"
        "\"\"\"\n\nEXTRA = {\n")
    for k in sorted(extra):
        body += f"    {k!r}: (\n"
        # json.dumps per line: escapes quotes/backslashes AND keeps the trailing newline,
        # so the literals concatenate into one assert per line instead of one giant line.
        body += "".join(f"        {json.dumps(x + chr(10))}\n" for x in extra[k].splitlines())
        body += "    ),\n"
    body += "}\n"
    dest = Path(args.emit_extra)
    dest.write_text(body)
    ast.parse(body)
    ns = {}
    exec(compile(body, str(dest), "exec"), ns)          # the file must be loadable, and
    for k, v in ns["EXTRA"].items():                    # must really be one assert per line
        assert v.count("\n") == len(v.strip().splitlines()), f"{k}: lines concatenated"
        joined = by[k]["tests"].rstrip() + "\n" + v     # and must survive being appended
        compile(joined, f"<tests {k}>", "exec")
    print(f"\n{dest.name}: {len(extra)} problems, {kept} asserts "
          f"({sum(carry.values())} carried from the previous layer); refused {len(refused)}")
    for pid, why in refused:
        print(f"    {pid:32s} {why[:78]}")


def load_prior(path):
    """The existing layer, so regeneration keeps what is still defensible.

    An assert does not have to still be needed by a mutant to be worth keeping — it has to be
    in-domain and true of the reference. Re-deriving from scratch every time would let the layer
    shrink whenever the probe search happened to miss a mutant, and every shrink is a silent
    softening of the instrument.
    """
    p = Path(path)
    if not p.is_absolute():
        p = Path(__file__).parent / p
    if not p.exists():
        print(f"  (no previous layer at {p}: writing from the audit alone)")
        return {}
    ns = {}
    exec(compile(p.read_text(), str(p), "exec"), ns)
    return {k: v.strip().splitlines() for k, v in ns["EXTRA"].items()}


# -------------------------------------------------------------------------- author
def teacher_prompt(n, tier, avoid, purpose):
    return (
        "You are writing NEW problems for a hard, permanently held-out Python coding "
        "benchmark. Every problem is graded by executing its asserts, so a wrong expected "
        "value is a broken problem, not a near miss.\n\n"
        f"Write {n} problems of tier {tier} difficulty (tier 3 = needs a real algorithm: "
        "DP on a non-obvious state, monotone stack, graph traversal with bookkeeping, "
        "number theory with a trick). Rules:\n"
        "1. One pure function, stdlib only, deterministic, no printing, no I/O.\n"
        "2. `tests` = 6-10 bare `assert` statements on the reference behaviour, INCLUDING "
        "empty/edge inputs and at least one input that catches an off-by-one.\n"
        "3. `ref` = a complete correct reference solution. Compute every expected value by "
        "hand-tracing that ref; never guess.\n"
        "4. No triple quotes anywhere. Use only \" and ' inside strings.\n"
        "5. Novel: not a rewording of anything in the avoid list, and not a famous kata "
        "(no two-sum, no FizzBuzz, no mergesort).\n"
        + ("These problems become the held-out set that decides whether future training "
           "rounds helped, so a test satisfied by wrong code is sabotage.\n"
           if purpose == "holdout" else "")
        + "\nAvoid (already in the suite): " + ", ".join(sorted(avoid))
        + "\n\nReturn ONLY a JSON array, no prose, each element:\n"
          '[{"id":"snake_case","tier":' + str(tier) + ',"tag":"dp|graphs|strings|math|'
          'intervals|sorting|parsing|simulation","title":"...","prompt":"Implement '
          '`f(...)` ...","tests":"\\nassert ...\\n","ref":"def f(...):\\n    ..."}]'
    )


def call(base, model, prompt, temperature, extra, timeout, max_tokens=8000):
    body = dict(model=model, messages=[{"role": "user", "content": prompt}],
                temperature=temperature, max_tokens=max_tokens)
    body.update(extra or {})
    req = urllib.request.Request(f"{base}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)["choices"][0]["message"]["content"]


def parse_array(text):
    i, j = text.find("["), text.rfind("]")
    if i < 0 or j <= i:
        return []
    frag = text[i:j + 1]
    try:
        return json.loads(frag)
    except json.JSONDecodeError:
        from repair_json import repair
        try:
            got = repair(frag)
            return got if isinstance(got, list) else []
        except Exception:
            return []


# ---------------------------------------------------------------------------- main
def closure_check(args):
    """Re-run every PROVEN-wrong mutant from an audit report against the suite as it stands.

    "The suite accepts 37 wrong programs" and "the sharpening layer closes them" are the same
    measurement taken twice, so the second one has to be reproducible from stored evidence
    instead of from what I remember the terminal saying. Each row in `evidence` is a mutant that
    was accepted by the old suite and shown to compute a different answer on an in-domain
    input; anything still PASS here is a hole the layer did not close.
    """
    from run_eval import tests_of
    rep = json.loads(Path(args.closure).read_text())
    ev = rep.get("evidence")
    if not ev:
        raise SystemExit(f"{args.closure} has no `evidence` — re-run --suite-audit with a "
                         f"version of this file that stores mutant sources")
    by = {p["id"]: p for p in PROBLEMS}
    from problems import HOLDOUT_IDS
    tot = still_open = held = 0
    open_by = {}
    with tempfile.TemporaryDirectory(dir="/private/tmp/opencode") as wd:
        for pid, rows in ev.items():
            prob = by.get(pid)
            if prob is None:
                continue
            for e in rows:
                tot += 1
                st, _ = run_tests(wd, e["mutant"], tests_of(prob))
                if st == "PASS":
                    if pid in HOLDOUT_IDS:
                        held += 1           # knowingly soft: the frozen set is not sharpened
                    else:
                        still_open += 1
                        open_by.setdefault(pid, []).append(e["assert_stmt"])
    print(f"{tot} proven-wrong programs stored in {args.closure}")
    print(f"{held} of them live on HELD-OUT problems, which are deliberately not sharpened")
    tot -= held
    print(f"{still_open} still accepted by the suite as it stands -> "
          f"{tot - still_open} closed ({(tot - still_open) / max(1, tot):.0%} of the "
          f"sharpenable set)")
    if open_by:
        print("not closed:")
        for pid, ss in sorted(open_by.items()):
            print(f"  {pid}: {len(ss)}  e.g. {ss[0][:90]}")
    return still_open


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--author", action="store_true")
    ap.add_argument("--audit", metavar="FILE")
    ap.add_argument("--strengthen", metavar="FILE")
    ap.add_argument("--suite-audit", action="store_true",
                    help="measure the sharpness of problems.py itself")
    ap.add_argument("--closure", metavar="REPORT.json",
                    help="re-run the proven-wrong mutants stored in a suite-audit report "
                         "against the suite as it stands, and count what is still accepted")
    ap.add_argument("--check-domains", action="store_true",
                    help="verify every DOMAIN entry accepts its own problem's shipped cases")
    ap.add_argument("--check-refs", action="store_true",
                    help="verify every problem's own asserts pass against the reference this tool "
                         "assembles for it (the name lookup that hid 18 problems), then exit")
    ap.add_argument("--from-report", metavar="REPORT.json",
                    help="emit the layer from a stored suite-audit report, no mutation search")
    ap.add_argument("--merge-from", default="tests_extra.py",
                    help="the layer to carry forward (--from-report / --emit-extra)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--emit-extra", metavar="FILE",
                    help="write the accepted sharpening asserts here (tests_extra.py)")
    ap.add_argument("--n", type=int, default=8, help="problems per teacher request")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--tier", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--base-url", default="http://127.0.0.1:11234")
    ap.add_argument("--model", default=None)
    ap.add_argument("--extra", default=None, help='JSON, e.g. {"enable_thinking": false}')
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--max-tokens", type=int, default=12000,
                    help="teacher budget: a full problem is prompt + 6-10 asserts + a "
                         "reference, so 10 problems in one reply overflows 8k and the "
                         "truncated tail silently becomes fewer candidates")
    ap.add_argument("--min-tests", type=int, default=6)
    ap.add_argument("--mutants", type=int, default=40)
    ap.add_argument("--max-genuine", type=int, default=0,
                    help="how many proven-wrong programs a suite may still accept")
    ap.add_argument("--max-sim", type=float, default=0.55)
    ap.add_argument("--probes", type=int, default=40, help="perturbations of own cases")
    ap.add_argument("--fuzz", type=int, default=60, help="type-directed random inputs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--purpose", default="holdout", choices=["holdout", "train"])
    ap.add_argument("--allow-known-ids", action="store_true",
                    help="audit problems already in the suite (self-audit mode)")
    args = ap.parse_args()

    avoid = {p["id"] for p in PROBLEMS} | {
        m.group(1) for p in PROBLEMS if (m := re.search(r"`(\w+)\(", p["prompt"]))}

    if args.author:
        base_url, model = args.base_url, args.model
        if not model:
            d = json.load(urllib.request.urlopen(f"{base_url}/v1/models", timeout=20))
            loaded = [m["id"] for m in d["data"] if m.get("loaded") or m.get("state") == "ready"]
            if not loaded:
                raise SystemExit(f"nothing loaded on {base_url}; boot the teacher first")
            model = loaded[0]
        print(f"author: {model} @ {base_url}  tier {args.tier}  purpose {args.purpose}")
        cands, seen = [], set(avoid)
        for rnd in range(args.rounds):
            txt = call(base_url, model, teacher_prompt(args.n, args.tier, seen, args.purpose),
                       args.temperature, json.loads(args.extra) if args.extra else None,
                       args.timeout, args.max_tokens)
            got = [c for c in parse_array(txt) if isinstance(c, dict) and c.get("id")]
            print(f"  round {rnd + 1}: {len(got)} candidates")
            for c in got:
                seen.add(c["id"])
                cands.append(c)
        dest = Path(args.out or "candidates-authored.json")
        dest.write_text(json.dumps(cands, indent=1))
        print(f"wrote {len(cands)} -> {dest}\nnext: python author_problems.py --audit {dest}")
        return

    if args.closure:
        closure_check(args)
        return

    if args.from_report:
        from_report(args)
        return

    if args.check_domains:
        print(f"{check_domains()} DOMAIN entries agree with their own problems' shipped cases")
        return

    if args.check_refs:
        check_references()
        return

    if args.suite_audit:
        args.allow_known_ids = True          # auditing the suite against itself
        check_domains()                      # a validator that rejects its own suite is a bug
        check_references()                   # and every reference answers under the name used here
        suite_audit(args)
        return

    if args.audit or args.strengthen:
        src = Path(args.audit or args.strengthen)
        cands = json.loads(src.read_text())
        mode = "strengthen" if args.strengthen else "audit"
        print(f"{mode} {len(cands)} problems  (>= {args.min_tests} asserts, "
              f"tolerates {args.max_genuine} proven-wrong survivors, "
              f"jaccard <= {args.max_sim}, {args.mutants} mutants, "
              f"{args.probes}+{args.fuzz} probes)\n")
        ok, bad, undeclared_sharpened = [], [], []
        for c in cands:
            reasons, st = audit_one(c, PROBLEMS, args)
            added = []
            if mode == "strengthen" and any(r.startswith("WEAK") for r in reasons):
                new_tests, added, after = strengthen(c, args)
                if not added:
                    reasons = [f"no input found where a surviving mutant diverges from the "
                               f"reference ({args.probes}+{args.fuzz} probes) — the survivors "
                               f"are equivalent or the spec is silent there"]
                else:
                    reasons2, st2 = audit_one(dict(c, tests=new_tests), PROBLEMS, args)
                    if not any(r.startswith("WEAK") for r in reasons2):
                        # patch is kept only if the added asserts actually kill the wrong
                        # programs AND the reference still passes the enlarged suite
                        c = dict(c, tests=new_tests)
                        reasons, st = [], st2
                    else:
                        reasons = [f"still weak after +{len(added)} asserts "
                                   f"({st2.get('genuine')} survivors left)"]
            flag = "OK  " if not reasons else "REJECT"
            print(f"  {flag} {c.get('id', '?'):36s} asserts={st.get('asserts', '-'):>2} "
                  f"killed={st.get('killed', '-'):>2} genuine={st.get('genuine', '-'):>2} "
                  f"equiv={st.get('equiv', '-'):>2}"
                  + (f"  +{len(added)} asserts" if added else "")
                  + (undeclared_note(c.get("id", ""), added) if added else ""))
            if added and c.get("id") not in DOMAIN:
                undeclared_sharpened.append(c.get("id"))
            for r in reasons:
                print(f"        - {r}")
            (ok if not reasons else bad).append((c, reasons) if reasons else c)
        print(f"\nsurvivors {len(ok)}/{len(cands)}")
        if undeclared_sharpened:
            print(f"{len(undeclared_sharpened)} of them had asserts added whose input domain is not "
                  f"in DOMAIN: {undeclared_sharpened}\n"
                  f"  read each prompt and add a predicate there before promoting: an assert "
                  f"whose input the prompt does not cover is a coin flip wearing a gold label.")
        if args.out and ok:
            dest = Path(args.out)
            dest.write_text(json.dumps(ok, indent=1))
            print(f"clean set -> {dest}  (then: python intake.py {dest} --promote)")
        if bad:
            rj = src.with_suffix(".rejected.json")
            rj.write_text(json.dumps([dict(c, _why=r) for c, r in bad], indent=1))
            print(f"rejected (with reasons) -> {rj}")
        return

    ap.print_help()


if __name__ == "__main__":
    main()