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
from run_eval import answer, run_tests  # noqa: E402
# Module level, on purpose. Every user below (`R.resolve`, `R.source_of`) used to carry its own
# `import references as R`, and when the alias refactor rewrote `emit_extra`'s lookup it missed that
# the function had none: `--from-report`, the path that REGENERATES the sharpening layer, died with
# `NameError: name 'R' is not defined` — three generations after it last ran. A code path that
# nothing runs cannot be protected by a check that only parses, so the import is unconditional and
# test_author_domains.py runs the emitter end to end.
import references as R  # noqa: E402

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


def mutant_spots(src):
    """Every single-point perturbation of a reference: the whole space `mutants` draws from.

    Split out from the drawing so an audit can say HOW MUCH of the space it looked at. With the
    statement-deletion operator, the suite has 3890 spots across 104 references (max 105), so
    `cap=0` runs all of them in about 25 minutes and a "no wrong program survives" verdict is exact.
    The split matters for comparison too: `spots[:cap]` cuts AFTER a shuffle, so adding an operator
    changes which mutants are even tried — `next_perm` appeared to lose its one accepted-wrong
    program between two audits for no reason but the sample. An unreported sampled denominator is
    the id-keyed reference lookup mistake one level down: the denominator shrinks and the report
    keeps its confident shape.
    """
    try:
        ast.parse(src)
    except SyntaxError:
        return []
    spots = []
    # A reference is EXECUTED as header imports plus the definition, and that header comes from
    # references.py rather than from the problem. Deleting `import re` perturbs the harness's
    # assembly, not the code a candidate is asked to write, so import statements are not part of
    # the mutation space. They were also manufacturing holes: a mutant that dies in the case runner
    # used to be read as "disagrees with the reference at probe 0", and probe 0 is one of the
    # problem's OWN shipped cases — so the audit proposed an assert the problem already ships and
    # tallied a suite hole that does not exist (grid_wall_escape, 2026-11-28).
    tree = ast.parse(src)
    _scaffold = {id(n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))}
    for i, n in enumerate(ast.walk(tree)):
        if id(n) in _scaffold:
            continue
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
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) <= 3:
            spots += [(i, "str", n.value + "x"),
                      (i, "str", n.value.replace(" ", "_") or "_")]
        # statement deletion, the generic operator: a reference written in dict comprehensions and
        # string joins has no comparison, no arithmetic and no number in it, so the operator swaps
        # above find nothing at all and the problem is reported as sharp when it was never tested
        # (that is how anagrams, deduplicate_stable, normalize_identifier and retry_decorator got
        # through three audits). Dropping one statement out of a real body is the mutation that
        # reaches them: forget the dedupe line, forget the sort, forget the recursive call.
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.If, ast.For, ast.While,
                          ast.Try, ast.With)):
            for field in ("body", "orelse"):
                body = getattr(n, field, None)
                if isinstance(body, list) and len(body) >= 2:
                    spots += [(i, "delstmt", (field, j)) for j in range(len(body))]
    return spots


def mutants(src, cap, seed=0):
    """(label, source) AST perturbations of a reference solution, at most `cap` (`0` = all)."""
    spots = list(mutant_spots(src))
    if cap:
        random.Random(seed).shuffle(spots)
    for idx, kind, repl in (spots[:cap] if cap else spots):
        t2 = ast.parse(src)
        node = list(ast.walk(t2))[idx]
        try:
            if kind in ("op", "bool"):
                node.op = repl()
            elif kind == "delstmt":
                field, j = repl
                del getattr(node, field)[j]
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
    (id, class, prompt name, alias — in that order), which is the authoritative answer. Ask the
    same resolver directly when that flag is absent: `--from-report` loads plain PROBLEMS, so
    relying on the regex left it answering `min_station_refuels` where references.py defines
    `min_refuels`, the emitted assert raised `NameError`, and the emitter refused its own hole —
    four problems were uncloseable because the layer generator called the function by the wrong
    name. Falling back to `c["id"]` is what makes that class of bug invisible: the id is always
    defined, so the failure looks like a refusal to sharpen rather than a lookup that missed.
    """
    if c.get("_entry"):
        return c["_entry"]
    name, obj = R.resolve(c["id"], c.get("prompt", ""))
    if obj is not None:
        return name
    m = re.search(r"`(\w+)\s*\(", c["prompt"])
    return m.group(1) if m else c["id"]


def _guarded_nodes(tree):
    """ids of every node inside a `try:` body or `finally:` body.

    Those calls assert nothing about a return value: the problem's promise there is that it RAISES
    (`Raise ValueError when capacity < 0`), which is why they are excluded from harvested cases and
    from DOMAIN checks — a domain predicate that excludes the raise inputs is correct, not blind.
    """
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Try):
            for body in (n.body, n.finalbody or []):
                for sub in body:
                    out.update(id(k) for k in ast.walk(sub))
    return out


def cases_from(tests, fname):
    """Argument tuples the problem already exercises, harvested from its own test block.

    Every top-level statement is scanned, not just the lines that start with `assert`. A
    checker-shaped problem calls its verifier directly — `check(bipartition(4, e1), 4, e1)` — with
    no assert on that line, and a graph written once as `e1 = [[0, 1], [1, 2]]` and passed by name
    is invisible to a literal-only reader. Both were missed: `eulerian_trail` harvested three
    cases, ALL of them impossible-graph cases, so the audit probed only the half of a trail problem
    where the answer is pinned to [] and never touched the half that has to find a trail. Names are
    resolved from module-level literal assignments, in source order, so a rebound name is not
    reused. If the block does not parse as a whole (a teacher candidate cut off mid-truncation),
    fall back to the line-by-line scan.
    """
    out = []
    try:
        tree = ast.parse(tests)
    except SyntaxError:
        tree = None
    if tree is not None:
        env = {}                                  # name -> literal, for `e1 = [[0, 1], ...]`
        for stmt in tree.body:                    # in order, so a rebound name is not reused
            if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)):
                try:
                    env[stmt.targets[0].id] = ast.literal_eval(stmt.value)
                except Exception:
                    env.pop(stmt.targets[0].id, None)
            guarded = _guarded_nodes(stmt)
            for node in ast.walk(stmt):
                if id(node) in guarded:
                    continue  # inside a try: the contract is "this raises", not an output
                if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                        and node.func.id == fname and not node.keywords):
                    continue
                vals = []
                for arg in node.args:
                    if isinstance(arg, ast.Name) and arg.id in env:
                        vals.append(env[arg.id])
                        continue
                    try:
                        vals.append(ast.literal_eval(arg))
                    except Exception:
                        vals = None
                        break
                if vals and tuple(vals) not in out:
                    out.append(tuple(vals))
        return out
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


NO_EVIDENCE = ("timeout", "crash", "mismatch", "unparsable")


def run_cases(wd, src, fname, cases):
    """Evaluate one candidate implementation over `cases`, returning a comparable list.

    When the runner dies the result is a ONE-element list whose status is in `NO_EVIDENCE`, and
    `len(result) != len(cases)` is the caller's signal that nothing was measured. Callers must
    honour it: this runner has TIGHTER rlimits than the eval harness (5 s CPU and 1 GiB here,
    against the eval's 8 s and 2 GiB), so a candidate can die here and pass the real suite — and a
    death used to be read as a per-case answer for case 0, which is always one of the problem's own
    cases. That turned "we failed to measure" into "the suite has a hole", complete with a proposed
    assert the problem already ships.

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


def _edge_list(xs, maxn=400, homogeneous=False):
    """A list of [u, v] pairs, the shape every graph prompt in the suite uses.

    `homogeneous` asks that both endpoints of an edge be the same kind (ints or strings), which is
    what `eulerian_trail` describes ("nodes are hashable, e.g. ints or strings"); a graph mixing 1
    and "1" is a different graph in Python and no prompt says what it means.
    """
    if not isinstance(xs, list) or len(xs) > maxn:
        return False
    for e in xs:
        if not (isinstance(e, (list, tuple)) and len(e) == 2):
            return False
        if homogeneous:
            if not (all(_isint(v) for v in e) or all(isinstance(v, str) for v in e)):
                return False
        elif not all(_isint(v) or isinstance(v, str) for v in e):
            return False
    return True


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

    # ---- added 2026-11-28 evening, after --suite-audit reached 101 problems and printed the 15
    # whose holes the rule could not close. Same discipline: every clause below is transcribed
    # from the prompt (quoted), and the caps are a probe budget rather than a claim about the
    # problem — a tighter domain can only refuse probes, never invent an assert.
    # Four of these are in ANY_GOLD and will still get no gold: a domain tells you the probe is
    # fair to ask, not that the answer is unique.
    # prompt: "brackets inside single- or double-quoted string literals do not count ... a
    # backslash escapes the next char; an unterminated literal swallows the rest of the input"
    "balanced_code": lambda a: (len(a) == 1 and isinstance(a[0], str) and len(a[0]) <= 200),
    # prompt: "nodes 0..n-1 and edges given as a list of [u, v] pairs ... may be disconnected,
    # may contain duplicate edges, and may contain self-loops ... n == 0 returns []"
    "bipartition_coloring": lambda a: (
        len(a) == 2 and _isint(a[0]) and 0 <= a[0] <= 30 and isinstance(a[1], list)
        and len(a[1]) <= 60
        and all(isinstance(e, (list, tuple)) and len(e) == 2
                and all(_isint(v) and 0 <= v < a[0] for v in e) for e in a[1])),
    # prompt: "Inputs are integers", "Raise ZeroDivisionError when d is zero" — a raise is not
    # assertable with ==, so d == 0 is excluded (HELD OUT, so this only makes the report honest)
    "canonical_fraction": lambda a: (len(a) == 2 and all(_isint(v) and abs(v) <= 1000 for v in a)
                                     and a[1] != 0),
    # prompt: "how many integers in [1, n] are coprime to m ... count_coprime(0, m) == 0; m == 1
    # means every integer in [1, n] counts". "n <= 1012 in principle, but keep inputs small", so
    # the cap is the prompt's own instruction; m <= 0 is nowhere covered and stays out.
    "count_coprime_inclusion_exclusion": lambda a: (
        len(a) == 2 and _isint(a[0]) and 0 <= a[0] <= 10 ** 6
        and _isint(a[1]) and 1 <= a[1] <= 10 ** 6),
    # prompt: "a longest common subsequence of strings a and b"
    "lcs_string": lambda a: (len(a) == 2 and all(isinstance(x, str) and len(x) <= 60
                                                 and x.isascii() for x in a)),
    # prompt: "heights is a rectangular grid of non-negative integers, at least 1x1", "A 1x1 grid
    # has effort 0"
    "min_path_effort_grid": lambda a: (
        len(a) == 1 and _intgrid(a[0], max_side=12) and bool(a[0])
        and all(r for r in a[0]) and all(v >= 0 for r in a[0] for v in r)),
    # prompt: "start_fuel liters ... stations is a list of [position, capacity] pairs ... If
    # start_fuel >= target, return 0 even with no stations ... positions are strictly positive"
    "min_station_refuels": lambda a: (
        len(a) == 3 and _isint(a[0]) and a[0] >= 0 and _isint(a[1]) and 0 <= a[1] <= 10 ** 6
        and isinstance(a[2], list) and len(a[2]) <= 50
        and all(isinstance(st, (list, tuple)) and len(st) == 2
                and all(_isint(v) for v in st) and st[0] >= 1 and st[1] >= 0 for st in a[2])),
    # prompt: "either end of the list nums (non-empty list of non-negative integers)"
    "predict_the_winner": lambda a: (len(a) == 1 and _ilist(a[0], lo=0, hi=10 ** 6, maxlen=20)
                                     and bool(a[0])),
    # prompt: "A backslash as the very last character of s raises ValueError" — excluded, same
    # reason as a zero denominator (HELD OUT: report honesty only, never sharpened)
    "parse_kv_escaped": lambda a: (len(a) == 1 and isinstance(a[0], str) and len(a[0]) <= 200
                                   and not a[0].endswith("\\")),
    # prompt: "the LENGTH of the shortest substring of s containing every character of t with at
    # least its multiplicity, or -1 if none exists"
    "min_window": lambda a: (len(a) == 2 and all(isinstance(x, str) and len(x) <= 200
                                                 and x.isascii() for x in a)),
    # prompt: "the area of the largest axis-aligned rectangle inside the histogram of bar heights
    # (widths 1). Return 0 for an empty list" — a bar below 0 is not a height anyone promised
    "histogram": lambda a: len(a) == 1 and _ilist(a[0], lo=0, hi=10 ** 6, maxlen=200),
    # prompt: "a list of [start, end] pairs ... returns a new list of non-overlapping [start, end]
    # pairs covering the same points, sorted by start. Touching intervals (end == next start)
    # merge" — a reversed pair covers no points, so start <= end
    "merge_intervals": lambda a: (
        len(a) == 1 and isinstance(a[0], list) and len(a[0]) <= 60
        and all(isinstance(iv, (list, tuple)) and len(iv) == 2
                and all(_isint(v) and abs(v) <= 10 ** 6 for v in iv)
                and iv[0] <= iv[1] for iv in a[0])),
    # prompt: "the k most frequent words, ordered by frequency descending then alphabetically
    # ascending for ties". k past the number of distinct words, and a negative k, are not covered
    # by the prose, so both stay out; so does a word with anything but letters in it.
    "top_k_words": lambda a: (
        len(a) == 2 and isinstance(a[0], list) and len(a[0]) <= 200
        and all(isinstance(w, str) and w and set(w) <= set(string.ascii_lowercase)
                for w in a[0])
        and _isint(a[1]) and 0 <= a[1] <= max(len(a[0]), 1)),
    # prompt: "the indices (i, j), i < j, of the two elements whose sum is closest to target; on
    # equal closeness return the pair found first in index order" — the tie-break IS pinned, so
    # this gold is unique; fewer than two elements has no pair and is not covered
    "closest_sum_pair": lambda a: (len(a) == 2 and _ilist(a[0], maxlen=200) and len(a[0]) >= 2
                                   and _isint(a[1]) and abs(a[1]) <= 10 ** 7),
    # prompt: "the length of the longest run of consecutive integers present in nums (duplicates
    # ignored), 0 for an empty list"
    "longest_consec": lambda a: len(a) == 1 and _ilist(a[0], maxlen=200),
    # prompt: "the index of target in a sorted-then-rotated array of distinct integers, or -1" —
    # at most one descent is exactly what rotated-and-sorted means
    "rotated_search": lambda a: (
        len(a) == 2 and _ilist(a[0], maxlen=200, distinct=True) and _isint(a[1])
        and sum(1 for i in range(len(a[0]) - 1) if a[0][i] > a[0][i + 1]) <= 1),
    # prompt: "any longest contiguous palindromic substring of s (length >= 1 for non-empty s;
    # return "" for "")" — ANY, so this entry only bounds the probe, never the answer
    "palindrome_sub": lambda a: (len(a) == 1 and isinstance(a[0], str) and len(a[0]) <= 100
                                 and a[0].isascii()),
    # prompt: "a directed multigraph given as a list of [u, v] edges (nodes are hashable, e.g.
    # ints or strings; self-loops and parallel edges are allowed)" — one graph, one kind of node
    "eulerian_trail": lambda a: len(a) == 1 and _edge_list(a[0], maxn=40, homogeneous=True),
    # prompt: "Inputs are guaranteed valid: 0<=n<=1000, at most 1000 edges, and every endpoint is
    # in range" — the one prompt that writes its own bounds down, so they are copied verbatim
    "directed_euler_walk": lambda a: (len(a) == 2 and _isint(a[0]) and 0 <= a[0] <= 1000
                                      and _edge_list(a[1], maxn=1000)
                                      and all(0 <= v < a[0] for e in a[1] for v in e)),
    # prompt: "item i has weight weights[i] and value values[i] (non-negative ints) ... Raise
    # ValueError if len(weights) != len(values), capacity < 0, or any weight or value is negative"
    # — the raise cases are out, a raise cannot be pinned with ==
    "knapsack_reconstruct": lambda a: (len(a) == 3 and _ilist(a[0], lo=0, maxlen=40)
                                       and _ilist(a[1], lo=0, maxlen=40)
                                       and len(a[0]) == len(a[1])
                                       and _isint(a[2]) and a[2] >= 0),
    # prompt: "prereqs is a list of [course, prerequisite] pairs; return ANY valid study order as
    # a list of all n courses, or [] if impossible" — a pair naming course n is not a course
    "course_order": lambda a: (len(a) == 2 and _isint(a[0]) and 0 <= a[0] <= 60
                               and _edge_list(a[1], maxn=200)
                               and all(0 <= v < a[0] for e in a[1] for v in e)),
    # prompt: "group_anagrams(words) returning groups (lists) of anagrams" — words and nothing
    # else; nothing in the prose excludes non-ascii, so there is no ascii clause here
    "anagrams": lambda a: (len(a) == 1 and isinstance(a[0], list) and len(a[0]) <= 200
                           and all(isinstance(w, str) and len(w) <= 30 for w in a[0])),
}


# ------------------------------------------------------------------ gold that is not unique
# The domain rule asks "is this input one the prompt covers?". It cannot ask the other question,
# which is "is this OUTPUT the only correct one?". For these problems the prose says explicitly
# that several answers are valid, so the reference's answer on a probe is one legal output among
# many and pinning it as law would fail a correct program that picked differently. That is a
# different mistake from being soft, and it is the more expensive one, because it teaches the
# student to reproduce one arbitrary traversal.
#
# Each value is quoted from the prompt, and check_any_gold() refuses to run if the quote is not
# there: a set like this is an excuse to skip sharpening unless it is tied to the text that
# earned it. (min_join_cost, glob_full_match, min_swaps_to_sorted and friends also contain "any",
# but about INPUTS or about which two lengths you happen to pick — their ANSWER is unique, so they
# are not here.)
ANY_GOLD = {
    "palindrome_sub": "returning any longest contiguous palindromic substring of s",
    "anagrams": "groups may be in any order, as may words within a group",
    "course_order": "return ANY valid study order as a list of all n courses",
    "lcs_string": "If several longest common subsequences exist, ANY one is accepted",
    "bipartition_coloring": "any valid coloring is accepted",
    "knapsack_reconstruct": "If several selections achieve best, any one is accepted",
    "eulerian_trail": "If several trails exist, any one is accepted",
    "directed_euler_walk": "Return any list of vertices describing one continuous walk",
}


def check_any_gold():
    """Every ANY_GOLD quote must still be in its prompt, and every such problem must exist."""
    bad = []
    for pid, quote in sorted(ANY_GOLD.items()):
        prob = next((p for p in PROBLEMS if p["id"] == pid), None)
        if prob is None:
            bad.append(f"{pid}: no such problem")
            continue
        if " ".join(quote.split()) not in " ".join(prob["prompt"].split()):
            bad.append(f"{pid}: {quote!r} is not in the prompt any more — re-read it before "
                       f"refusing to sharpen this problem")
    if bad:
        raise SystemExit("ANY_GOLD is stale, refusing to audit:\n  " + "\n  ".join(bad))
    return len(ANY_GOLD)


def gold_policy(pid, stmt, shape=None):
    """(may_sharpen, why_not) for a candidate assert. `shape` is "gold" or "verifier".

    Two independent reasons a probe cannot become law: the input is outside the prompt's declared
    domain, or the prompt does not single this answer out. The first is the reference being
    unconstrained, the second is the reference being one of many — the same conclusion, for
    different reasons, and both reported rather than swallowed. The second one has an escape
    hatch: a VERIFYING assert ("what you returned IS a valid 2-colouring of this graph") is not
    an arbitrary answer, so ANY_GOLD does not apply to it.
    """
    if pid in ANY_GOLD and shape not in ("pin", "verifier"):
        return False, (f"the prompt accepts any valid answer ({ANY_GOLD[pid]!r}), so this gold "
                       f"is one legal output among several — it needs a verifier assert, or an "
                       f"output the prompt pins (the no-solution answer)")
    if pid not in DOMAIN:
        return False, "no DOMAIN entry, so nothing pinned here has a stated input contract"
    verdict = assert_domain_verdict(pid, stmt)
    if verdict is False:
        return False, "its arguments are outside the domain the prompt declares"
    if verdict is None:
        # a DIFFERENT problem with a different remedy, and conflating them sends the reader to
        # write a DOMAIN entry that already exists: this branch also fires when the statement
        # contains no readable call to the tested function, which is a bug in the re-checker
        return False, ("no readable call to the tested function in it, so the declared domain "
                       "could not be checked (fix the re-checker, do not write a new DOMAIN entry)")
    return True, None


# ------------------------------------------------------------------ verifier-shaped asserts
# "Any valid X is accepted" does not mean the problem is unspecifiable, it means EQUALITY against
# one reference is the wrong test. Six of the eight ANY_GOLD problems already know this: their own
# shipped tests define a checker (`check(col, n, edges)`, `valid_euler_walk(walk, n, edges)`) and
# call it on the answer instead of comparing to a canned one. So the table below does not invent
# checkers, it names the ones the prompts' tests already have and reuses them on new probes — the
# same discipline as DOMAIN, where the contract is transcribed from the problem rather than
# invented from the reference.
#
#   helper     the FunctionDef in THIS problem's tests that decides legality. check_checkers()
#              parses the tests and stops if the name is gone.
#   own_src    a checker we ship ourselves, for the one problem whose tests have none.
#   canonical  legality is decided by putting both answers in one canonical form (anagrams), so
#              no helper function is involved and none is claimed.
#   pin        (quote from the prompt, predicate on the reference's output): the prompt pins this
#              output uniquely even though other outputs of the same problem are not unique — the
#              "no solution" answer. "If it is not bipartite return None" is a promise; which
#              colouring you return is not. So the impossible half of an ambiguous problem is
#              sharpenable with ordinary equality, and only that half.
#   stmt       renders one probe as an assert: `call` is the candidate call as source, `a` the
#              argument tuple, `g` the reference's output as source.

def _lit(src):
    try:
        return ast.literal_eval(src)
    except (ValueError, SyntaxError):
        return None


_LX_PAL_OK = (
    "def _lx_pal_ok(r, s, n):\n"
    "    return isinstance(r, str) and len(r) == n and r in s and r == r[::-1]\n"
)


def _v_lcs(call, a, g):
    """The LENGTH of a longest common subsequence is unique; the subsequence is not."""
    r = _lit(g)
    if not isinstance(r, str):
        return None
    return (f"assert ((_lx := {call}) is not None and len(_lx) == {len(r)} "
            f"and is_sub(_lx, {a[0]!r}) and is_sub(_lx, {a[1]!r}))")


def _v_palindrome(call, a, g):
    r = _lit(g)
    if not isinstance(r, str):
        return None
    return f"assert _lx_pal_ok({call}, {a[0]!r}, {len(r)})"


def _v_anagrams(call, a, g):
    """Two correct groupings have the same canonical form, so canonicalise instead of pinning.

    Sorting the words inside each group and the groups against each other leaves exactly one
    spelling of the partition, which is what "groups may be in any order" promises is well
    defined. This is not equality with the reference's arbitrary choice; it is equality of the
    equivalence classes.
    """
    r = _lit(g)
    if not isinstance(r, list):
        return None
    try:
        canon = sorted(sorted(w) for w in r)
    except TypeError:
        return None
    return f"assert sorted(sorted(w) for w in {call}) == {canon!r}"


def _v_knapsack(call, a, g):
    """The OPTIMUM is unique even though the witness is not, so `best` is fair to pin."""
    r = _lit(g)
    if not (isinstance(r, tuple) and len(r) == 2):
        return None
    return f"check({call}, {a[0]!r}, {a[1]!r}, {a[2]!r}, {r[0]!r})"


CHECKERS = {
    "bipartition_coloring": dict(
        helper="check",                                        # check(col, n, edges)
        pin=("If it is not bipartite (including any self-loop) return None.",
             lambda g: g.strip() == "None"),
        stmt=lambda call, a, g: f"check({call}, {a[0]!r}, {a[1]!r})",
    ),
    "course_order": dict(
        helper="check",                                        # check(order, n, pairs)
        pin=("or [] if impossible", lambda g: g.strip() == "[]"),
        stmt=lambda call, a, g: f"check({call}, {a[0]!r}, {a[1]!r})",
    ),
    "eulerian_trail": dict(
        helper="check",                                        # check(path, edges)
        pin=("Return [] if no such trail exists", lambda g: g.strip() == "[]"),
        stmt=lambda call, a, g: f"check({call}, {a[0]!r})",
    ),
    "directed_euler_walk": dict(
        helper="valid_euler_walk",                             # returns a bool
        pin=("or None if impossible", lambda g: g.strip() == "None"),
        stmt=lambda call, a, g: f"assert valid_euler_walk({call}, {a[0]!r}, {a[1]!r})",
    ),
    "knapsack_reconstruct": dict(helper="check", pin=None, stmt=_v_knapsack),
    "lcs_string": dict(
        helper="is_sub",
        pin=("If there is none, return ''.", lambda g: g.strip() in ("''", '""')),
        stmt=_v_lcs,
    ),
    "anagrams": dict(canonical=True,
                     pin=("groups may be in any order, as may words within a group",
                          lambda g: False), stmt=_v_anagrams),
    "palindrome_sub": dict(own_src=_LX_PAL_OK,
                           pin=('return "" for ""', lambda g: g.strip() in ("''", '""')),
                           stmt=_v_palindrome),
}


def helper_src(tests, name):
    """The source of one FunctionDef from a tests block, or None."""
    try:
        tree = ast.parse(tests)
    except SyntaxError:
        return None
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name == name:
            seg = ast.get_source_segment(tests, n)
            if seg:
                return seg
    return None


def checker_prelude(pid, tests):
    """Whatever has to be defined before a verifier assert for `pid` can run.

    Including the tests' own import lines: `eulerian_trail`'s checker is two lines that use
    `Counter`, and slicing the FunctionDef out without `from collections import Counter` produced
    `RUNTIME_ERROR NameError` against a reference that passes its own suite. The import is already
    in `prob["tests"]`, which the harness execs before the layer runs, so this adds nothing the
    scored run was not already importing — it just stops a sliced-out checker from being blind.
    """
    ent = CHECKERS.get(pid)
    if not ent:
        return ""
    parts = [l for l in tests.splitlines() if re.match(r"(import |from )", l)]
    if ent.get("own_src"):
        parts.append(ent["own_src"])
    if ent.get("helper"):
        src = helper_src(tests, ent["helper"])
        if src is None:
            raise SystemExit(f"{pid}: CHECKERS names helper {ent['helper']!r} but its tests do "
                             f"not define it — the checker moved and the table did not")
        parts.append(src)
    return ("\n".join(p.rstrip() for p in parts) + "\n") if parts else ""


def layer_prelude(pid, prob):
    """The prelude an emitted layer needs: only a checker the problem does not ship itself.

    A helper that is already in `prob["tests"]` is in scope when run_eval execs the layer, because
    `tests_of` appends to that same block, so re-emitting it would only add a second definition of
    it to every scored run.
    """
    ent = CHECKERS.get(pid)
    if not ent or not ent.get("own_src"):
        return ""
    return ent["own_src"]


def verify_kind(pid, gold):
    """"pin" when the prompt makes THIS output the only one, "verifier" when legality is checked.

    The distinction decides whether an assert may enter the layer for a problem whose prose accepts
    several answers: "if it is not bipartite return None" is a promise, so `is None` is fair, while
    `== [0, 1, 0]` on the same problem would be an arbitrary colouring wearing a gold label.
    """
    ent = CHECKERS.get(pid)
    if ent is None or gold is None:
        return None
    pin = ent.get("pin")
    return "pin" if (pin and pin[1](gold)) else "verifier"


def verify_stmt(pid, fname, argvals, gold):
    """One probe as a verifying assert, or None when this probe has no verifier form.

    Either the prompt pins the output (the no-solution answer) and equality is fair, or the
    problem's own checker decides legality. Both are statements ANY correct program passes, which
    is the whole difference from gold.
    """
    ent = CHECKERS.get(pid)
    if ent is None or gold is None:
        return None
    call = f"{fname}({', '.join(repr(x) for x in argvals)})"
    pin = ent.get("pin")
    if pin and pin[1](gold):
        rhs = "is None" if gold.strip() == "None" else f"== {gold.strip()}"
        stmt = f"assert {call} {rhs}"
    else:
        stmt = ent["stmt"](call, argvals, gold)
    if not stmt or len(stmt) > 220:
        return None
    try:
        ast.parse(stmt)
    except SyntaxError:
        return None
    return stmt


def verify_run(pid, tests, fname, argvals, gold, src):
    """(satisfies, statement): does the code in `src` answer this probe legally?

    True  -> a LEGAL alternative answer, so a suite that accepts it is not soft here
    False -> it violates what the prompt's own checker demands: a real hole
    None  -> no verifier form for this probe, fall back to diverging-from-the-reference
    """
    stmt = verify_stmt(pid, fname, argvals, gold)
    if stmt is None:
        return None, None
    with tempfile.TemporaryDirectory(dir="/private/tmp/opencode") as wd:
        st, _ = run_tests(wd, src, checker_prelude(pid, tests) + stmt + "\n")
    return st == "PASS", stmt


def verdict_shape(pid, gold):
    """"gold" | "pin" | "verifier" — how a statement about this output may be written."""
    kind = verify_kind(pid, gold)
    return "gold" if kind is None else ("gold" if kind == "pin" else "verifier")


def check_checkers(verbose=True):
    """Every CHECKERS entry must be honest about the problem it claims to verify.

    The helper has to exist in that problem's tests, the pin quote has to still be in its prompt,
    and the prompt has to still be one of the ANY_GOLD ones — otherwise the table is a way to
    launder an unfair assert into a "verifier".
    """
    bad = []
    for pid, ent in sorted(CHECKERS.items()):
        prob = next((p for p in PROBLEMS if p["id"] == pid), None)
        if prob is None:
            bad.append(f"{pid}: no such problem")
            continue
        if pid not in ANY_GOLD:
            bad.append(f"{pid}: has a verifier but its prompt does not say several answers are "
                       f"valid — verifier asserts are for ambiguous outputs only")
            continue
        if ent.get("helper") and helper_src(prob["tests"], ent["helper"]) is None:
            bad.append(f"{pid}: tests no longer define {ent['helper']!r}")
        if not (ent.get("helper") or ent.get("own_src") or ent.get("canonical")):
            bad.append(f"{pid}: no helper, no own_src and no canonical form, so nothing here "
                       f"verifies an answer")
        if ent.get("pin"):
            quote = " ".join(ent["pin"][0].split())
            if quote not in " ".join(prob["prompt"].split()):
                bad.append(f"{pid}: pin {ent['pin'][0]!r} is not in the prompt")
    if bad:
        raise SystemExit("CHECKERS is stale, refusing to audit:\n  " + "\n  ".join(bad))
    if verbose:
        print(f"{len(CHECKERS)} problems verify an answer instead of pinning one "
              f"({', '.join(sorted(CHECKERS))})")
    return len(CHECKERS)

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
                continue
            if prob["id"] in CHECKERS:
                # the reference has to satisfy its own problem's notion of a legal answer, on every
                # case that problem ships, in the exact form this file would emit. If it does not,
                # the reference and the prompt disagree and no assert from either is trustworthy.
                for a in cases_from(prob["tests"], name):
                    g = run_cases(wd, src, name, [a])[0]
                    if g[0] in NO_EVIDENCE:
                        # a failed measurement, not a passing one: this loop exists to prove the
                        # reference satisfies the problem's own checker, and "the runner died" proves
                        # nothing. Skipping it is how a pre-flight turns into a formality.
                        broken.append(f"{prob['id']}: verifier pre-flight could not run "
                                      f"{repr(a)[:40]}: {g[0]}")
                        continue
                    if g[0] != "ok":
                        continue
                    vs = verify_stmt(prob["id"], name, a, g[1])
                    if vs is None:
                        broken.append(f"{prob['id']}: no verifier form for {repr(a)[:40]}")
                        continue
                    vst, vdet = run_tests(wd, src,
                                          checker_prelude(prob["id"], prob["tests"]) + vs + "\n")
                    if vst != "PASS":
                        broken.append(f"{prob['id']} violates its own verifier {vs[:50]}: {vdet[:70]}")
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
        # the name the tests actually call, which is the reference's name when there is one:
        # `min_station_refuels` ships asserts about min_refuels(...), and looking for
        # min_station_refuels( found none, which reads as "this entry is unverifiable" and is
        # instead the id/symbol split again.
        fname = entry_name(pid)
        own = cases_from(prob["tests"], fname)
        if not own:
            bad.append(f"{pid}: no literal cases to check the domain against (looked for "
                       f"{fname}())")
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
    killed = genuine = undeclared = equiv = silent = alt = tried = unverifiable = 0
    spots = len(mutant_spots(c["ref"]))
    proposals = []
    with tempfile.TemporaryDirectory(dir="/private/tmp/opencode") as wd:
        gold = run_cases(wd, c["ref"], fname, probes) if probes else []
        if probes and (len(gold) != len(probes) or any(g[0] in NO_EVIDENCE for g in gold)):
            # The REFERENCE itself could not be walked case by case, so there is no gold to compare
            # anything against. This must stop the problem rather than continue: `zip(probes, gold)`
            # would yield nothing, every mutant would be tallied "equiv" (no divergence found), and
            # the problem would be reported SHARP on zero evidence. A missing denominator may never
            # arrive dressed as a pass — that is the same failure as the id-keyed reference lookup,
            # which quietly removed 18 problems from the audit while the report kept its shape.
            return dict(untestable=f"reference case-run gave no per-case answers: {gold[:1]}",
                        mutant_spots=spots, nprobes=len(probes), ncases=len(base),
                        proposals=[])
        good = [(i, p, g) for i, (p, g) in enumerate(zip(probes, gold))
                if g[0] == "ok" and g[1] != "unstable"]
        for label, msrc in mutants(c["ref"], args.mutants, args.seed):
            tried += 1
            if run_tests(wd, msrc, tests)[0] != "PASS":
                killed += 1
                continue
            res = run_cases(wd, msrc, fname, probes) if probes else []
            if probes and (len(res) != len(probes) or any(r[0] in NO_EVIDENCE for r in res)):
                # Ran it, learned nothing: the case runner died (usually the 5 s CPU limit or the
                # 1 GiB address-space cap, sometimes a mutant that recurses for ever). The mutant
                # DID pass the suite's own asserts, so it is not a kill; and we have no input where
                # it demonstrably answers differently, so it is not a hole either. Neither tally may
                # claim it, and the count is reported rather than dropped.
                unverifiable += 1
                continue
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
                continue
            # The suite ACCEPTED this mutant and it computes something else — but on a problem
            # whose prose says "any valid answer is accepted", "something else" is only a defect
            # if it is not a valid answer. Ask the problem's own checker instead of the reference.
            satisfies, vstmt = verify_run(pid, tests, fname, hit[1], hit[2][1], msrc)
            if satisfies:
                alt += 1
                continue
            genuine += 1
            if not declared[hit[0]]:
                undeclared += 1
            # the evidence, not just the tally: probe, the reference's answer, the mutant's
            # answer, and the mutant source, so a reader can re-run the claim years later
            proposals.append(dict(label=label, tier=tiers[hit[0]], declared=declared[hit[0]],
                                  args=hit[1], gold=hit[2][1], mutant=msrc, stmt=vstmt,
                                  shape=verdict_shape(pid, hit[2][1])))
    return dict(killed=killed, genuine=genuine, genuine_undeclared=undeclared, equiv=equiv,
                silent=silent, alt=alt, mutants=tried, mutant_spots=spots,
                exhaustive=(tried >= spots), nprobes=len(probes), ncases=len(base),
                proposals=proposals, unverifiable=unverifiable)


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
    if v.get("untestable"):
        # Third state, deliberately not "sharp": the reference could not be evaluated case by case,
        # so no mutant was ever compared to anything. Counting it as sharp is how a suite gets to
        # report a clean bill of health on a problem nobody measured.
        return [f"UNTESTABLE REFERENCE: {v['untestable']}"], dict(
            stats, untestable=v["untestable"], untestable_note=v["untestable"])
    tot = v["killed"] + v["genuine"] + v["equiv"]
    stats.update(killed=v["killed"], genuine=v["genuine"], equiv=v["equiv"],
                 silent=v["silent"], alt=v["alt"], mutants=v["mutants"],
                 mutant_spots=v["mutant_spots"], exhaustive=v["exhaustive"],
                 nprobes=v["nprobes"], ncases=v["ncases"],
                 genuine_undeclared=v["genuine_undeclared"],
                 unverifiable=v["unverifiable"],
                 kill=v["killed"] / tot if tot else 0.0)
    stats["_proposals"] = v["proposals"]      # raw objects; never JSON-serialised
    if v["genuine"] > args.max_genuine:
        reasons.append(f"WEAK TESTS: {v['genuine']} proven-wrong programs pass it "
                       f"(killed {v['killed']}, legal alternatives {v['alt']}, "
                       f"equivalent {v['equiv']})")
    return reasons, stats


def suite_audit(args):
    """Sharpness report for problems.py itself, for every problem that has a reference."""
    import references as R
    pool, rows, proposals, evidence = PROBLEMS, [], {}, {}
    todo = []
    classes, missing = [], []
    wanted = {i.strip() for i in args.only.split(",")} if args.only else None
    for p in pool:
        if wanted and p["id"] not in wanted:
            continue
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
            # the audit already rendered the statement that separates this mutant, and on a
            # verifier-shaped problem that statement is a legality check, not an equality: asking
            # assert_for() to rebuild it here would silently turn `check(f(x), n, e)` into
            # `assert f(x) == [[0, 1]]`, i.e. launder an unfair assert out of a fair one.
            s = x.get("stmt") or assert_for(func_name(c), x)
            if not s or s in seen_s:
                continue
            seen_s.append(s)
            if x["declared"]:
                decl_s.append(s)
            ev.append(dict(assert_stmt=s, tier=x["tier"], declared=x["declared"],
                           shape=x.get("shape", "gold"),
                           args=repr(x["args"]), gold=x["gold"], mutant=x["mutant"]))
        if p["id"] in ANY_GOLD and p["id"] not in CHECKERS:
            decl_s = []                      # the answer is not unique and nothing checks it
        proposals[p["id"]] = decl_s          # only in-domain, declared gold may be sharpened
        evidence[p["id"]] = ev
        rows.append((p["id"], st, bool(reasons)))
        if "killed" in st and st["mutant_spots"] == 0:
            print(f"  UNTESTED {p['id']:36s} the reference has no mutation target: no operator, "
                  f"no number, nothing to delete — nothing was measured here")
        if "killed" not in st:
            if st.get("untestable"):
                print(f"  UNTESTABLE {p['id']:36s} no mutant was measured: {st['untestable'][:64]}")
            else:
                print(f"  DEAD {p['id']:36s} reference does not satisfy its own tests: "
                      f"{'; '.join(reasons)[:60]}")
            continue
        flag = "WEAK" if any(r.startswith("WEAK") for r in reasons) else (
            "note" if reasons else "ok  ")
        print(f"  {flag} {p['id']:36s} asserts={st['asserts']:>2} killed={st['killed']:>2} "
              f"genuine={st['genuine']:>2}({st['genuine'] - st['genuine_undeclared']} in-domain) "
              f"equiv={st['equiv']:>2} order-only={st['silent']:>2} "
              + ("" if st["exhaustive"]
                 else f"[SAMPLED {st['mutants']}/{st['mutant_spots']} mutants] ")
              + (f"legal-alternatives={st['alt']:>2} " if p["id"] in CHECKERS else "")
              + (f"unverifiable={st['unverifiable']:>2} " if st.get("unverifiable") else "")
              + f"probes={st['nprobes']:>3} -> "
              + ("no gold assert exists: the prompt accepts any valid answer"
                 if p["id"] in ANY_GOLD and p["id"] not in CHECKERS
                 else f"{len(proposals[p['id']])} sharpenable"))
    sharp = [r for r in rows if "killed" in r[1]]
    # Two ways to have no verdict, and they must not share a bucket: a reference that fails its own
    # tests (DEAD: the problem is broken), and a reference that could not be walked case by case
    # (UNTESTABLE: the instrument failed). Lumping the second into `dead` hides it under a message
    # about the problem, and letting it fall through into `sharp` reports it as measured.
    dead = [r[0] for r in rows if "killed" not in r[1] and not r[1].get("untestable")]
    untestable = [r[0] for r in rows if r[1].get("untestable")]
    untested = [r[0] for r in sharp if r[1]["mutant_spots"] == 0]
    tested = [r for r in sharp if r[1]["mutant_spots"] > 0]
    sampled = [r[0] for r in tested if not r[1]["exhaustive"]]
    if sampled:
        print(f"\n{len(sampled)}/{len(tested)} problems were MUTATED BY SAMPLE, not exhaustively: a "
              f"clean line there means no SAMPLED mutant was accepted, which is a weaker claim than "
              f"no mutant was. Raise --mutants (0 = all) before believing one: "
              f"{', '.join(sampled)}")
    weak = [r for r in sharp if r[1]["genuine"] > args.max_genuine]
    proven = [r for r in sharp if r[1]["genuine"] - r[1]["genuine_undeclared"] > args.max_genuine]
    if untested:
        print(f"\n{len(untested)} audited problems generated NO mutant and are therefore NOT "
              f"measured, not sharp: {', '.join(untested)}")
    print(f"\n{len(weak)}/{len(tested)} TESTED problems ACCEPT proven-wrong programs")
    print(f"{sum(r[1]['genuine'] for r in sharp)} proven-divergent wrong programs "
          f"pass the suite as a whole")
    print(f"  of those, {sum(r[1]['genuine'] - r[1]['genuine_undeclared'] for r in sharp)} "
          f"diverge on inputs the prompt actually declares, over {len(proven)} problems;")
    print(f"  the rest diverge only where no domain is written down in DOMAIN, so the "
          f"reference's answer there is not a spec — they stay unsharpened")
    alt_tot = sum(r[1]["alt"] for r in sharp)
    if alt_tot:
        print(f"{alt_tot} further divergences were reclassified as LEGAL ALTERNATIVE answers, over "
              f"{len([r for r in sharp if r[1]['alt']])} problems with a verifier "
              f"({', '.join(sorted(r[0] for r in sharp if r[1]['alt']))}):")
        print("  the prompt accepts several outputs there, so a program that differs from the "
              "reference and still satisfies the problem's own checker is not a hole")
    if dead:
        print(f"{len(dead)} references do not satisfy their own tests: {dead}")
    unverified_total = sum(r[1].get("unverifiable", 0) for r in sharp)
    if unverified_total:
        print(f"{unverified_total} mutants were run and produced NO EVIDENCE (the case runner died: "
              f"5 s CPU or 1 GiB). They are counted neither as killed nor as holes; before this was "
              f"tallied, a runner death was read as a divergence at the first probe, which is one of "
              f"the problem's own cases — that is how fake holes were authored: "
              f"{', '.join(sorted(r[0] for r in sharp if r[1].get('unverifiable')))})")
    if untestable:
        print(f"\n{len(untestable)} problems could NOT be audited at all (the reference itself gave "
              f"no per-case answers) and are reported as NEITHER sharp nor weak: "
              f"{', '.join(untestable)}")
    out = Path(args.out or "suite-sharpness.json")
    out.write_text(json.dumps(dict(
        args=dict(mutants=args.mutants, probes=args.probes, fuzz=args.fuzz,
                  max_genuine=args.max_genuine, seed=args.seed),
        audited=[r[0] for r in sharp], weak=[r[0] for r in weak], dead_references=dead,
        # "audited" is not the same as "measured": a reference with no mutation target contributes
        # no evidence, and treating it as a pass is how four problems sat untested for three audits
        untested_no_mutants=untested, tested=[r[0] for r in tested],
        # not sharp, not weak: the reference gave no per-case answers, so no mutant was compared
        untestable_references=untestable,
        # mutants that ran and told us nothing (the case runner died). Never in a numerator, never
        # in a denominator that claims a verdict
        unverifiable_mutants=unverified_total,
        # whether every mutant of every reference was run. When this is false the report is a sample
        # and the word for it is "sample", printed as well as stored
        exhaustive=all(s["exhaustive"] for _r, s, _c in sharp),
        mutants_total=sum(s["mutant_spots"] for _r, s, _c in sharp),
        mutants_run=sum(s["mutants"] for _r, s, _c in sharp),
        proven_weak=[r[0] for r in proven],
        # NOTE `weak` counts every divergence, including on inputs with no declared domain,
        # because that is what the authoring gate has always used: a freshly authored problem
        # has no DOMAIN entry, so narrowing `weak` to declared-only would make the gate pass
        # every new problem on day one. `proven_weak` is the defensible statement about the
        # frozen suite; `weak` stays the conservative flag for review.
        per_problem={i: dict(asserts=s["asserts"], killed=s["killed"], genuine=s["genuine"],
                             genuine_in_domain=s["genuine"] - s["genuine_undeclared"],
                             equiv=s["equiv"], silent=s["silent"], alt=s["alt"],
                             mutants=s["mutants"], mutant_spots=s["mutant_spots"],
                             exhaustive=s["exhaustive"], verifier=i in CHECKERS,
                             unverifiable=s.get("unverifiable", 0))
                             for i, s, _ in sharp},
        # divergences that the problem's own checker accepted: correct alternative answers the
        # equality-based audit used to count as holes. Reported, never counted as weakness.
        legal_alternatives={i: s["alt"] for i, s, _ in sharp if s["alt"]},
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
        if pid in ANY_GOLD and pid not in CHECKERS:
            n = len(stmts) + len((prior or {}).get(pid, []))
            if n:
                refused.append((pid, f"{n} asserts refused: the prompt says {ANY_GOLD[pid]!r}, so "
                                     f"this gold is one legal answer among several"))
            continue
        if pid not in DOMAIN:
            n = len(stmts) + len((prior or {}).get(pid, []))
            if n:
                refused.append((pid, f"{n} asserts refused: no DOMAIN entry, so no probe here "
                                     f"has a stated input contract"))
            continue
        prob = by[pid]
        # every line the problem already ships, not only its `assert` lines: a verifier-shaped
        # problem ships `check(bipartition(4, e1), 4, e1)` with no assert in front of it, and a
        # proposal that repeats one of those is a no-op wearing a "closed a hole" label.
        # compared by SYNTAX, not by text. The shipped test line and the generated one can mean
        # exactly the same claim and differ as strings — `assert f("('\\'')") is True` written in a
        # non-raw triple-quoted block keeps one fewer backslash in its VALUE than the `repr()` of the
        # same input does, and `s in have` then waved a duplicate through as a new hole closed. Two
        # asserts with equal AST are the same predicate whatever their quoting.
        have = set()
        for ln in prob["tests"].splitlines():
            ln = ln.strip()
            if not ln:
                continue
            have.add(ln)
            try:
                have.add(ast.dump(ast.parse(ln)))
            except SyntaxError:
                pass
        ref_name, src = reference_source(pid)
        prelude = layer_prelude(pid, prob)      # a checker the problem does not ship itself
        shape_of = {e.get("assert_stmt", "").strip(): e.get("shape", "gold")
                    for e in (evidence or {}).get(pid, [])}
        # an evidence row claims two things: this program is wrong, and this assert separates it.
        # An assert that no longer separates is not evidence-backed, whatever else it pins, so
        # the claim is re-checked here rather than trusted from the report.
        must_kill = {}
        for e in (evidence or {}).get(pid, []):
            try:
                av = ast.literal_eval(e["args"])
            except (ValueError, SyntaxError):
                continue
            stmt = e.get("assert_stmt") or assert_for(func_name(prob),
                                                      dict(args=av, gold=e["gold"]))
            if stmt:
                must_kill[stmt.strip()] = e["mutant"]
        want = list(stmts) + list((prior or {}).get(pid, []))
        good, seen = [], set()
        for s in want:
            s = s.strip()
            if not s or s in have or s in seen:
                continue
            try:                    # the same claim, spelled differently, is still a duplicate
                if ast.dump(ast.parse(s)) in have:
                    refused.append((pid, f"{s[:44]} -> already shipped by the problem itself "
                                         f"(equal syntax, different quoting)"))
                    continue
            except SyntaxError:
                pass
            seen.add(s)
            ok, why = gold_policy(pid, s, shape_of.get(s, "gold"))
            if not ok:
                refused.append((pid, f"{s[:44]} -> {why}"))
                continue
            enlarged = (prob["tests"].rstrip() + "\n" + prelude + "\n".join(good) + "\n" + s
                        + "\n")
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
            extra[pid] = prelude + "\n".join(good) + "\n"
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
        # `answer()`, not `["choices"][0]["message"]["content"]`: an engine that answers through
        # `reasoning_content` leaves `content` blank, and this function's callers read a blank as
        # "the teacher produced nothing" (parse_array -> []) rather than "we did not look".
        return answer(json.load(r))[0]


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
    ap.add_argument("--mutants", type=int, default=0,
                    help="mutants to run per reference; 0 (default) runs EVERY spot, so a clean "
                         "verdict is exact rather than sampled. Name a number only to iterate "
                         "quickly, and expect the report to say SAMPLED.")
    ap.add_argument("--max-genuine", type=int, default=0,
                    help="how many proven-wrong programs a suite may still accept")
    ap.add_argument("--max-sim", type=float, default=0.55)
    ap.add_argument("--probes", type=int, default=40, help="perturbations of own cases")
    ap.add_argument("--fuzz", type=int, default=60, help="type-directed random inputs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--purpose", default="holdout", choices=["holdout", "train"])
    ap.add_argument("--only", default=None, metavar="id,id",
                    help="restrict --suite-audit to these ids (for iterating on one class of "
                         "problem); the full audit is the only number that is a measurement")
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
        print(f"{check_any_gold()} problems are quoted as accepting any valid answer, so no gold "
              f"assert may be written for them")
        check_checkers()
        return

    if args.check_refs:
        check_references()
        return

    if args.suite_audit:
        args.allow_known_ids = True          # auditing the suite against itself
        check_domains()                      # a validator that rejects its own suite is a bug
        check_any_gold()                     # and a prompt that accepts any answer gets no gold
        check_checkers()                     # ...except where its own tests say how to check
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