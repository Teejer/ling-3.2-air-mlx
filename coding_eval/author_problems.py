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
    fname = func_name(c)
    base = cases_from(tests, fname)
    probes = probe_args(base, args.seed, args.probes) + fuzz_cases(base, args.seed, args.fuzz)
    killed = genuine = equiv = silent = 0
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
                proposals.append((label, hit[1], hit[2][1]))   # hit[2] == ["ok", repr]
    return dict(killed=killed, genuine=genuine, equiv=equiv, silent=silent,
                nprobes=len(probes), ncases=len(base), proposals=proposals)


def assert_for(fname, proposal):
    """A proposed extra assert for one proven-divergent mutant, or None if unreadable."""
    _label, argvals, gold_repr = proposal
    stmt = f"assert {fname}({', '.join(repr(x) for x in argvals)}) == {gold_repr}"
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
    """Patch a soft suite: one assert per proven-divergent mutant, verified to kill it."""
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
                 kill=v["killed"] / tot if tot else 0.0)
    stats["_proposals"] = v["proposals"]      # raw objects; never JSON-serialised
    if v["genuine"] > args.max_genuine:
        reasons.append(f"WEAK TESTS: {v['genuine']} proven-divergent wrong programs pass it "
                       f"(killed {v['killed']}, equivalent {v['equiv']})")
    return reasons, stats


def suite_audit(args):
    """Sharpness report for problems.py itself, for every problem that has a reference."""
    import inspect

    import references as R
    pool, rows, proposals = PROBLEMS, [], {}
    imports = "\n".join(l for l in Path(__file__).with_name("references.py").read_text()
                          .splitlines() if re.match(r"(import |from )", l))
    todo = [p for p in pool if callable(getattr(R, p["id"], None))]
    print(f"suite audit: {len(todo)}/{len(pool)} problems have a reference in references.py\n")
    for p in todo:
        c = dict(p, ref=imports + "\n\n" + inspect.getsource(getattr(R, p["id"])))
        reasons, st = audit_one(c, pool, args)
        seen_s = []
        for x in st.get("_proposals", []):
            s = assert_for(func_name(c), x)
            if s and s not in seen_s:
                seen_s.append(s)
        proposals[p["id"]] = seen_s
        rows.append((p["id"], st, bool(reasons)))
        if "killed" not in st:
            print(f"  DEAD {p['id']:36s} reference does not satisfy its own tests: "
                  f"{'; '.join(reasons)[:60]}")
            continue
        flag = "WEAK" if any(r.startswith("WEAK") for r in reasons) else (
            "note" if reasons else "ok  ")
        print(f"  {flag} {p['id']:36s} asserts={st['asserts']:>2} killed={st['killed']:>2} "
              f"genuine={st['genuine']:>2} equiv={st['equiv']:>2} order-only={st['silent']:>2} "
              f"probes={st['nprobes']:>3} -> {len(proposals[p['id']])} proposed")
    sharp = [r for r in rows if "killed" in r[1]]
    dead = [r[0] for r in rows if "killed" not in r[1]]
    weak = [r for r in sharp if r[1]["genuine"] > args.max_genuine]
    print(f"\n{len(weak)}/{len(sharp)} audited problems ACCEPT proven-wrong programs")
    print(f"{sum(r[1]['genuine'] for r in sharp)} proven-divergent wrong programs "
          f"pass the suite as a whole")
    if dead:
        print(f"{len(dead)} references do not satisfy their own tests: {dead}")
    out = Path(args.out or "suite-sharpness.json")
    out.write_text(json.dumps(dict(
        args=dict(mutants=args.mutants, probes=args.probes, fuzz=args.fuzz,
                  max_genuine=args.max_genuine, seed=args.seed),
        audited=[r[0] for r in sharp], weak=[r[0] for r in weak], dead_references=dead,
        per_problem={i: dict(asserts=s["asserts"], killed=s["killed"], genuine=s["genuine"],
                             equiv=s["equiv"], silent=s["silent"]) for i, s, _ in sharp},
        proposed_asserts=proposals), indent=1))
    print(f"report -> {out}")
    print("proposed asserts are DERIVED FROM THE REFERENCE: before adding one, check the "
          "prompt really pins that output down — tie-breaks and undefined edges must not be "
          "locked in or the suite starts failing correct alternative solutions.")
    if args.emit_extra:
        emit_extra(proposals, args)


def emit_extra(proposals, args):
    """Write the sharpening asserts into a tests_extra.py for run_eval to layer on.

    Two asserts are refused on principle. A held-out problem is never sharpened: that set is
    the frozen instrument deciding whether training helped, and moving it mid-experiment
    would make every previous number incomparable. And a proposed assert is only written if
    the reference passes the ENLARGED suite, so a proposal can never break a real problem.
    """
    import inspect

    import references as R
    from problems import HOLDOUT_IDS
    by = {p["id"]: p for p in PROBLEMS}
    imports = "\n".join(l for l in Path(__file__).with_name("references.py").read_text()
                        .splitlines() if re.match(r"(import |from )", l))
    extra, kept, refused = {}, 0, []
    for pid, stmts in proposals.items():
        if pid in HOLDOUT_IDS:
            refused.append((pid, "held out — the frozen set is not sharpened"))
            continue
        if pid not in by or not callable(getattr(R, pid, None)):
            refused.append((pid, "no reference"))
            continue
        prob = by[pid]
        have = {a.strip() for a in asserts(prob["tests"])}
        src = imports + "\n\n" + inspect.getsource(getattr(R, pid))
        good = []
        for s in stmts:
            if s.strip() in have:
                continue
            enlarged = prob["tests"].rstrip() + "\n" + "\n".join(good) + "\n" + s + "\n"
            with tempfile.TemporaryDirectory(dir="/private/tmp/opencode") as wd:
                st, _ = run_tests(wd, src, enlarged)
            if st == "PASS":
                good.append(s)
                kept += 1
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
        "Held-out problems are deliberately absent: that set stays frozen so round-to-round\n"
        "comparisons mean something. Regenerate with\n"
        "  python author_problems.py --suite-audit --emit-extra tests_extra.py\n"
        "Scores produced before this layer are in results/*-104.json and are not comparable\n"
        "per problem.\n\"\"\"\n\nEXTRA = {\n")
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
    print(f"\n{dest.name}: {len(extra)} problems, {kept} asserts; refused {len(refused)}")
    for pid, why in refused:
        print(f"    {pid:32s} {why[:70]}")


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
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--author", action="store_true")
    ap.add_argument("--audit", metavar="FILE")
    ap.add_argument("--strengthen", metavar="FILE")
    ap.add_argument("--suite-audit", action="store_true",
                    help="measure the sharpness of problems.py itself")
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

    if args.suite_audit:
        args.allow_known_ids = True          # auditing the suite against itself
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
        ok, bad = [], []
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
                  + (f"  +{len(added)} asserts" if added else ""))
            for r in reasons:
                print(f"        - {r}")
            (ok if not reasons else bad).append((c, reasons) if reasons else c)
        print(f"\nsurvivors {len(ok)}/{len(cands)}")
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