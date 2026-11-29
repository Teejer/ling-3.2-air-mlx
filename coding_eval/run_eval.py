"""Coding eval runner against an OpenAI-compatible server (mlx-serve).

Serves each problem, extracts the python block, executes the asserts in a
resource-limited subprocess, and writes a results JSON tagged with the loaded
model id. Run one model per invocation (switch the server between runs).

Usage:
  python run_eval.py [--base-url http://127.0.0.1:11234] [--expect qwen]
                     [--max-tokens 800] [--temperature 0.0] [--only id,id]
                     [--limit N] [--reps 1]
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from problems import HOLDOUT_IDS, PROBLEMS  # noqa: E402

SYSTEM = (
    "You are an expert Python programmer. Implement exactly what is asked, "
    "std-lib only, no tests, no example calls. Finish with a single "
    "```python block containing the complete implementation and nothing after it."
)

CODE_RE = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", re.S)
# the same fence with no closing pair, i.e. where a truncated completion stops
FENCE_OPEN_RE = re.compile(r"```(?:python|py)?[ \t]*\r?\n", re.I)


def post(url, payload, timeout=600):
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def loaded_model(base, expect=None):
    """Pick the model to drive. mlx-serve can hold several models resident, so
    prefer an id matching --expect when given, else the loaded one."""
    with urllib.request.urlopen(base + "/v1/models", timeout=10) as r:
        data = json.loads(r.read().decode())["data"]
    ready = [m for m in data if m.get("loaded")] or data
    if expect:
        hit = [m for m in ready if expect.lower() in m["id"].lower()]
        if hit:
            return hit[0]["id"]
    return ready[0]["id"]


def answer(resp):
    """(code-bearing text, usage, finish_reason) from a chat-completion envelope.

    One implementation, because the two that were written separately are both wrong in the same
    way: `external_eval.py` and `repair_eval.py` indexed `resp["choices"][0]` first and then asked
    the CHOICE for `usage`, which is a sibling of `choices` on the envelope. Every artifact they
    produced records `completion_tokens: 0`, including the whole external comparison where the
    question was precisely whether 48 unanswered items were empty or merely unextracted. A field
    that is always zero is not a missing measurement, it is a silent one.

    The reasoning fallback is here too: some engines put the program in `reasoning_content` and
    leave `content` blank, which the other runners reported as NO_CODE — a verdict on the model,
    from a failure to look.

    Both fields ARE available on every engine used here — checked against the wire, not assumed:
    a request to :11252 returned `finish_reason: "length"` with `usage.completion_tokens` equal to
    `max_tokens`, and the pre-fix internal artifacts carry real token counts (104/104, max exactly
    1400) while the pre-fix EXTERNAL ones carry 0 on every row, which is this function's bug and
    not the server's. A `None` finish_reason still means "the engine did not say", never "the model
    stopped normally"; older artifacts and any other server are the reason the callers also keep
    `fence_state`, which reads truncation off the text itself.
    """
    ch = (resp.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    content = msg.get("content") or ""
    if not content.strip():
        content = msg.get("reasoning_content") or msg.get("reasoning") or ""
    return content, (resp.get("usage") or {}), ch.get("finish_reason")


def fence_state(text):
    """`"empty"` | `"open"` | `"closed"` | `"bare"` — engine-independent truncation evidence.

    The SYSTEM prompt asks for a single closed ```python block. A reply that OPENS a fence and
    never closes it is a completion that ran out of budget in the middle of the program, and that
    is visible in the text itself, so it does not depend on `finish_reason` — which the Zig engine
    does not return. A truncated reply used to be scored `SYNTAX_ERROR invalid syntax
    (sol.py, line 1)` because the extractor handed back raw text whose first line was the fence:
    27 of the untrained control's 104 internal items hit the 1400-token cap and 6 of them were
    these fake syntax errors, while the LoRA arm hits the cap on 0 of 104.
    """
    if not text.strip():
        return "empty"
    n = text.count("```")
    if n == 0:
        return "bare"
    return "closed" if n % 2 == 0 else "open"


def extract_code(text):
    blocks = CODE_RE.findall(text)
    if not blocks:
        # An open fence with no closing pair: the model was cut off at max_tokens before it wrote
        # the ```. Returning the raw text (the old behaviour) executed a file whose first line was
        # "```python", so every truncation came back as SYNTAX_ERROR at line 1 and was reported as
        # "the model wrote invalid Python". Take the body and let it fail on its merits; `fence_state`
        # and `finish_reason` are what say why. This can only ever be fairer to a truncated reply,
        # so it must be recorded as a harness change and both arms re-baselined under it.
        opened = FENCE_OPEN_RE.search(text)
        if opened:
            return text[opened.end():]
        return text if "def " in text or "class " in text else ""
    if len(blocks) > 1:
        # models that split imports/funcs across blocks: concatenate in order
        return "\n".join(blocks)
    code = blocks[-1]
    lines = code.splitlines()
    while lines and lines[0].strip().lower() in ("python", "py"):
        lines = lines[1:]
    return "\n".join(lines)


# Sharpening layer. author_problems.py --suite-audit finds wrong programs that still pass
# a problem's asserts; the extra asserts live here rather than in problems.py because
# intake.py --promote appends to PROBLEMS at EOF and the sharpening must stay one
# reviewable, revertible file. Held-out ids are excluded at generation time.
try:
    from tests_extra import EXTRA
except ImportError:
    EXTRA = {}


def _code_only(fn):
    """`fn`'s source with comments and docstrings removed, as an AST dump.

    Comments must not change a fingerprint, or the gate gets bypassed the first time someone fixes
    a typo; behaviour must, or the gate is decorative. The AST gives exactly that split.
    """
    import ast
    import inspect
    import textwrap

    # dedent first: `inspect.getsource` on a nested function returns it at its own indentation,
    # which `ast.parse` rejects — and the `except` below would then return "unknown", i.e. the
    # gate would quietly stop gating. Same failure shape as everything else here.
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = getattr(node, "body", [])
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(getattr(body[0], "value", None), ast.Constant)
                    and isinstance(body[0].value.value, str)):
                node.body = body[1:] or [ast.Pass()]
    return ast.dump(tree)


def harness_identity():
    """Fingerprint of the code that turns a completion into a verdict.

    A score is a function of five things: the prompts, the tests, the sharpening layer, the sampling
    settings, and THE HARNESS — the extractor and the executor. Artifacts recorded the layer, learned
    to record the prompts today, and never recorded the harness. That mattered the moment
    `extract_code` changed: a fix that can only ever help a truncated reply would otherwise be paired
    with baselines scored by the version that penalised truncation, and the scoreboard would print a
    p-value for the difference. `answer` is in the hash too, because it decides whether an answer
    living in `reasoning_content` counts.
    """
    import hashlib

    try:
        blob = "\n".join([SYSTEM] + [_code_only(f) for f in (answer, fence_state,
                                                             extract_code, run_tests)])
    except (OSError, TypeError, SyntaxError):
        return "unknown"          # frozen or unreadable: never guess a fingerprint
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def sharpening_fingerprint():
    """What the suite actually enforced, so a result file can never be ambiguous about it.

    Scores before the sharpening layer are not comparable per problem, so every run records
    which layer it was scored under.
    """
    import hashlib

    blob = "".join(f"{k}\n{v}" for k, v in sorted(EXTRA.items())).encode()
    return dict(problems=len(EXTRA),
                asserts=sum(len(x.strip().splitlines()) for x in EXTRA.values()),
                sha256=hashlib.sha256(blob).hexdigest()[:12],
                suite_sha=suite_identity(PROBLEMS))


def tests_of(prob):
    """The tests a solution is actually scored against."""
    extra = EXTRA.get(prob["id"], "")
    return prob["tests"] if not extra else prob["tests"].rstrip() + "\n" + extra


# An empty `\'\'` in prose is either the empty string or a lost character, and the two look
# identical. `render_escaped_template` was the second kind: its prompt said "A backslash-like
# escape character \'\' escapes the next single character", because an escaping pass ate the `~`
# the reference and the tests use. The problem then required guessing one ASCII character out of
# ~90 — an identical, correct program passes with `~` and fails with `\`, `^`, or `` ` `` — so it
# had been scoring luck, not coding, for every model ever run on it (the donor and both arms all
# failed it). The three benign uses are attested below; anything else stops the run.
EMPTY_LITERAL_OK = {
    "lcs_string": 1,               # "If there is none, return ''" — the empty string
    "parse_kv_escaped": 2,         # "maps its key to ''", "has key ''" — the empty string
    "expand_counted_pattern": 1,   # "empty input returns ''" — the empty string
}
# words that only make sense next to a CHARACTER, which is how a lost one announces itself
_CHAR_AGENT = re.compile(r"\b(escape|escaping|yields|delimiter|separator|quote[d]?|"
                         r"last character|first character|preceding character)\b", re.I)


def prompt_holes(prob, window=48):
    """Where a prompt quotes an empty character literal: (offset, why) for each.

    Split out of `check_suite` so `author_problems.py` can run the same rule over problems it has
    not published yet, instead of letting a new prompt with a swallowed character reach the suite.
    """
    text = prob["prompt"]
    out = []
    for m in re.finditer(r"(?<!')''(?!')", text):
        around = text[max(0, m.start() - window):m.end() + window]
        if _CHAR_AGENT.search(around):
            out.append((m.start(), "quotes an EMPTY character literal where a character is named "
                                   "as an agent, so the character was lost from the prompt"))
    allowed = EMPTY_LITERAL_OK.get(prob["id"], 0)
    extra = len(re.findall(r"(?<!')''(?!')", text)) - len(out)
    if extra > allowed:
        out.append((0, f"uses {extra} empty character literals and only {allowed} are attested as "
                       f"meaning the empty string in EMPTY_LITERAL_OK"))
    return out


def suite_identity(problems):
    """A hash of what the suite ASKS, so a prompt or test edit cannot hide behind a score.

    The sharpening layer hash covers only the asserts the harness adds. `render_escaped_template`
    changed its PROMPT on 2026-11-28 — a fix that made one problem answerable — and nothing in the
    result files would have shown it, so `scoreboard.py` would have paired a run scored on the fair
    problem with a run scored on the lottery and printed a McNemar p-value for it. Results written
    before this field exists report it as unrecorded, and the scoreboard refuses to pair
    unrecorded with recorded: refusing old data is the honest failure mode.
    """
    import hashlib

    blob = "".join(f"{p['id']}\0{p['prompt']}\0{p['tests']}\n" for p in problems).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def check_suite(problems):
    """Refuse to score on an instrument that cannot measure what it claims.

    A malformed tests_extra.py once turned every appended assert into one physical line
    (`== -1assert ...`), and 7 good solutions were recorded as SyntaxError because the
    harness execs the tests. A prompt that lost a character makes one problem a coin flip
    forever. Both are the instrument's bug and must fail loudly, before the GPU work, not
    silently as model failures.
    """
    bad = []
    for p in problems:
        try:
            compile(tests_of(p), f"<tests {p['id']}>", "exec")
        except SyntaxError as e:
            bad.append(f"{p['id']}: {e.msg} at line {e.lineno}")
        for off, why in prompt_holes(p):
            bad.append(f"{p['id']}: prompt {why}: ...{p['prompt'][max(0, off - 40):off + 12]}...")
    if bad:
        sys.exit("suite is broken, refusing to score:\n  " + "\n  ".join(bad))


def run_tests(workdir, code, tests, cpu=8, as_bytes=2 << 30):
    """Execute `code` against `tests` in a subprocess; (status, detail).

    `cpu`/`as_bytes` are the rlimits. They default to what the internal suite has always used, and
    `external_eval.py` raises them because HumanEval+ and MBPP+ check blocks import numpy and
    enumerate thousands of adversarial inputs — measured, not assumed, by `external_eval --check`,
    which fails loudly if the ceiling is what makes a reference answer fail. A limit that quietly
    turns a correct program into RUNTIME_ERROR is reporting the sandbox; both arms must share one.
    """
    sol = Path(workdir, "sol.py")
    sol.write_text(code)
    harness = f"""
import resource, sys, traceback
resource.setrlimit(resource.RLIMIT_CPU, ({cpu}, {cpu}))
try:
    resource.setrlimit(resource.RLIMIT_AS, ({as_bytes}, {as_bytes}))
except ValueError:
    pass
try:
    import sol
except SyntaxError as e:
    print("SYNTAX_ERROR", e); sys.exit(2)
except Exception as e:
    print("IMPORT_ERROR", type(e).__name__, e); sys.exit(2)
ns = dict(vars(sol))
try:
    exec({tests!r}, ns)
    print("ALL_OK")
except AssertionError:
    tb = traceback.format_exc().strip().splitlines()[-3:]
    print("ASSERT_FAIL"); print("\\n".join(tb)); sys.exit(1)
except Exception as e:
    print("RUNTIME_ERROR", type(e).__name__, e); sys.exit(1)
"""
    Path(workdir, "harness.py").write_text(harness)
    try:
        # -B: never reuse a cached sol.pyc. PEP 552 timestamp invalidation stores the
        # source mtime in whole SECONDS plus the size, so two candidate solutions of the
        # same length written in the same second make python import the PREVIOUS one.
        p = subprocess.run(
            [sys.executable, "-B", "harness.py"], cwd=workdir,
            capture_output=True, text=True, timeout=max(25, cpu + 15),
        )
    except subprocess.TimeoutExpired:
        return "TIMEOUT", "timeout"
    out = (p.stdout + p.stderr).strip()
    first = out.splitlines()[0] if out else "NO_OUTPUT"
    return ("PASS" if p.returncode == 0 else first), out[:400]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:11234")
    ap.add_argument("--expect", default=None,
                    help="substring the loaded model id must contain (safety against mislabeling)")
    ap.add_argument("--model-name", default=None,
                    help="override the model field sent in requests (mlx_lm.server "
                         "registers the --model path, while /v1/models reports the "
                         "upstream id — echoing the id back yields 404s)")
    ap.add_argument("--extra", default=None,
                    help="JSON object merged into every request payload — mlx-serve "
                         "knobs such as {\"reasoning_budget\": 4096} or "
                         "{\"thinking\": {\"type\": \"disabled\"}}")
    ap.add_argument("--max-tokens", type=int, default=1400)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--only", default=None)
    ap.add_argument("--tier", type=int, default=0, choices=[0, 1, 2],
                    help="1 or 2 to run one tier; 0 (default) runs all")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--harvest", action="store_true",
                    help="LoRA Phase-0 mode: sample each train-pool problem "
                         "--samples times, keep execution-PASSING solutions as "
                         "chat-template JSONL (held-out split excluded)")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--max-per-problem", type=int, default=6,
                    help="cap distinct passing traces per problem (overfit guard)")
    ap.add_argument("--keep-holdout", action="store_true",
                    help="harvest held-out problems too (NOT recommended)")
    args = ap.parse_args()
    extra = json.loads(args.extra) if args.extra else {}
    if args.harvest and args.temperature == 0.0:
        args.temperature = 0.8  # sampling needs heat; greedy harvest = 1 unique trace
        print("harvest: defaulting temperature to 0.8")

    model = loaded_model(args.base_url, args.expect)
    if args.expect and args.expect.lower() not in model.lower():
        sys.exit(f"loaded model {model!r} does not contain {args.expect!r} — refusing")
    slug = re.sub(r"[^a-zA-Z0-9.+-]", "_", model)
    check_suite(PROBLEMS)
    sharp = sharpening_fingerprint()
    print(f"model: {model}" + (f"  extra: {extra}" if extra else ""))
    print(f"suite: {len(PROBLEMS)} problems, {sharp['asserts']} sharpening asserts over "
          f"{sharp['problems']} problems [{sharp['sha256']}] prompts[{sharp['suite_sha']}]")

    probs = PROBLEMS
    if args.tier:
        probs = [p for p in probs if p.get("tier", 1) == args.tier]
    if args.only:
        want = set(args.only.split(","))
        probs = [p for p in probs if p["id"] in want]
    if args.limit:
        probs = probs[: args.limit]

    if args.harvest:
        if not args.keep_holdout:
            probs = [p for p in probs if p["id"] not in HOLDOUT_IDS]
        hdir = Path(__file__).parent / "harvest"
        hdir.mkdir(exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        hpath = hdir / f"{slug}-{stamp}.jsonl"
        tally, total = {}, 0
        consec_err = 0
        with hpath.open("a") as fh:
            for prob in probs:
                seen_codes, kept = set(), 0
                for s in range(args.samples):
                    if kept >= args.max_per_problem:
                        break
                    try:
                        resp = post(args.base_url, {
                            "model": args.model_name or model,
                            "messages": [
                                {"role": "system", "content": SYSTEM},
                                {"role": "user", "content": prob["prompt"]},
                            ],
                            "temperature": args.temperature,
                            "max_tokens": args.max_tokens,
                            "stream": False,
                            **extra,
                        })
                    except Exception as e:
                        consec_err += 1
                        print(f"{prob['id']:<18} sample{s} REQUEST_ERROR {e}")
                        if consec_err >= 3:
                            print("SERVER_LOST — aborting harvest")
                            sys.exit(2)
                        continue
                    consec_err = 0
                    content, _usage, _finish = answer(resp)
                    code = extract_code(content)
                    if not code or fence_state(content) == "open":
                        # A truncated completion is not a trace: the program stops mid-write, and
                        # while an incomplete program almost never passes the asserts, "almost" is
                        # not a rule for training data. The harvest path is the one place a harness
                        # change can silently corrupt the NEXT round.
                        continue
                    with tempfile.TemporaryDirectory(dir="/private/tmp/opencode") as wd:
                        status, _ = run_tests(wd, code, tests_of(prob))
                    norm = re.sub(r"\s+", " ", code).strip()
                    if status != "PASS" or norm in seen_codes:
                        continue
                    seen_codes.add(norm)
                    kept += 1
                    total += 1
                    tally[prob["id"]] = kept
                    fh.write(json.dumps({
                        "messages": [
                            {"role": "system", "content": SYSTEM},
                            {"role": "user", "content": prob["prompt"]},
                            {"role": "assistant",
                             "content": "```python\n" + code + "\n```"},
                        ],
                        "meta": {"id": prob["id"], "tier": prob.get("tier", 1),
                                 "model": model, "sample": s,
                                 "temperature": args.temperature},
                    }, ensure_ascii=False) + "\n")
                    fh.flush()
                print(f"{prob['id']:<18} kept {kept}/{args.samples}")
        print(f"\nharvested {total} verified traces over {len(tally)} problems -> {hpath}")
        return

    results, passed = [], 0
    consec_err = 0
    for prob in probs:
        for rep in range(args.reps):
            t0 = time.time()
            try:
                resp = post(args.base_url, {
                    "model": args.model_name or model,
                    "messages": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": prob["prompt"]},
                    ],
                    "temperature": args.temperature,
                    "max_tokens": args.max_tokens,
                    "stream": False,
                    **extra,
                })
            except Exception as e:
                consec_err += 1
                results.append(dict(id=prob["id"], rep=rep, status="REQUEST_ERROR",
                                    err=str(e)[:200]))
                print(f"{prob['id']:<18} REQUEST_ERROR {e}")
                if consec_err >= 3:
                    print("SERVER_LOST: 3 consecutive request failures — aborting run")
                    sys.exit(2)
                continue
            consec_err = 0
            content, usage, finish = answer(resp)
            fence = fence_state(content)
            code = extract_code(content)
            secs = time.time() - t0
            with tempfile.TemporaryDirectory(dir="/private/tmp/opencode") as wd:
                status, detail = run_tests(wd, code, tests_of(prob)) if code else ("NO_CODE", "")
            if status != "PASS" and (finish == "length" or fence == "open"):
                # The program was cut off mid-write. Renaming the verdict does not change any
                # score — `ok` is False either way — but it stops the run from claiming the model
                # wrote invalid code when the budget ran out, which is what 6 of the control's
                # "SYNTAX_ERROR line 1" items were. `finish` is None on the Zig engine, so the
                # fence is what carries this on :11250.
                status = "TRUNCATED"
            ok = status == "PASS"
            passed += ok
            results.append(dict(
                id=prob["id"], rep=rep, tier=prob.get("tier", 1), status=status, ok=ok,
                completion_tokens=usage.get("completion_tokens"),
                # None means the ENGINE did not report it, which is not the same as "stopped
                # normally": mlx-serve answers, the Zig build may not. Never treat it as False.
                finish_reason=finish, fence=fence,
                seconds=round(secs, 1),
                detail="" if ok else (detail + "\n--code-head--\n" + code[:400])[:900],
            ))
            mark = "PASS" if ok else f"FAIL({status})"
            tok = usage.get("completion_tokens") or 0
            print(f"{prob['id']:<18} {mark:<18} {tok:>4} tok  {secs:5.1f}s")

    outdir = Path(__file__).parent / "results"
    outdir.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = outdir / f"{slug}-{stamp}.json"
    path.write_text(json.dumps(dict(
        model=model, base_url=args.base_url, temperature=args.temperature,
        max_tokens=args.max_tokens, extra=extra, passed=passed, total=len(results),
        sharpening=sharp, harness=harness_identity(),
        results=results,
    ), indent=2))
    print(f"\n{passed}/{len(results)} passed -> {path}")


if __name__ == "__main__":
    main()
