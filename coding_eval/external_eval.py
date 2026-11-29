"""Run a third-party, execution-verified suite through OUR harness, for the transfer question.

Everything else in this directory measures Ling against problems we wrote. That is a liability as
much as an asset: the 2026-11-28 sharpness audit says 35 of 101 of our own problems accept a program
proven wrong by its own reference, and three of the twelve FROZEN held-out problems are among them.
So "the LoRA gained 6 problems on our suite" cannot by itself answer "did it get better at coding".
HumanEval+ (164) and MBPP+ (378) are execution-verified, written by other people, and carry
adversarial test sets far larger than any problem here.

What is deliberately identical to the internal runs, so a comparison means something: the same
`SYSTEM` prompt, greedy decoding, the same ```python block extraction, the same subprocess harness
(`run_eval.run_tests`) with the same failure taxonomy, and the same serving path for both arms. What
is deliberately NOT inherited: our sharpening layer, our DOMAIN table, our references. Nothing from
these packs is ever trained on — they are an instrument, and `problems.py` has no entry for them, so
`run_eval --harvest` cannot reach them by construction.

Contamination caveat, stated rather than buried: HumanEval and MBPP are old and popular, so both arms
have almost certainly seen them in pretraining. That biases the ABSOLUTE score upward for everyone
and does not bias the PAIRED difference, which is the only number this script is for.

Usage:
  python external_eval.py --check --pack mbpp_plus         # honesty pre-flight, no server
  python external_eval.py --base-url http://127.0.0.1:11250 --expect Ling --tag ctl-mbpp
  python external_eval.py --pack both ...                  # both packs, one file each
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
from run_eval import (SYSTEM, answer, extract_code, fence_state,  # noqa: E402
                      harness_identity, loaded_model, run_tests, sharpening_fingerprint)

HERE = Path(__file__).parent
EXTERNAL = HERE / "external"
RESULTS = HERE / "results"

# The evalplus test blocks import numpy at the top of every problem's check code, and their
# adversarial input sets are bigger than anything our own suite uses. Our harness caps a problem at
# 8 CPU seconds and 2 GiB of address space, which is right for our problems and was MEASURED (not
# guessed) to be too tight here: see check_pack(), which reports the reference's own failures and
# refuses to run if any remain. Raising the ceiling is allowed as long as both arms get the same
# one — an instrument that quietly fails on memory is reporting the sandbox, not the model.
LIMITS = dict(cpu=20, as_bytes=(4 << 30))

PACKS = {
    "humaneval_plus": "humaneval_plus.jsonl",
    "mbpp_plus": "mbpp_plus.jsonl",
}

# MBPP gives the task in one sentence and the tests call a function by a name the sentence never
# mentions, so the required signature is part of the task, and two or three of the ORIGINAL example
# asserts are shown. That is the canonical MBPP prompt (the dataset's own docstring examples) and it
# is what every published MBPP number is measured with; the adversarial half of the tests is never
# shown to either arm.
N_EXAMPLES = 3


def _first_def(src):
    m = re.search(r"^def\s+(\w+)\s*\(", src or "", re.M)
    return m.group(1) if m else None


def load_pack(name):
    """Normalized problems: id, prompt (chat content), entry, tests, ref."""
    path = EXTERNAL / PACKS[name]
    if not path.exists():
        raise SystemExit(f"{path} missing — see external/PROVENANCE.md for the URL and checksum")
    out = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        # NOTE both packs are assembled differently, and getting this wrong is not an error, it is
        # a wrong score. HumanEval stores the answer as an INDENTED BODY to be appended to the
        # signature in `prompt`, so the reference program is prompt + canonical_solution; feeding
        # canonical_solution alone gives "unexpected indent (sol.py, line 2)" on 128 of 164
        # problems. MBPP+ has no check() wrapper at all: its block calls the function BY NAME in a
        # loop over adversarial inputs, and its own original asserts (test_list) live outside the
        # block, so they are appended here — MBPP+ is original tests plus adversarial tests.
        if name == "humaneval_plus":
            entry = r["entry_point"]
            prompt = ("Implement the following Python function exactly as specified by its "
                      f"signature and docstring.\n\n```python\n{r['prompt']}\n```\n"
                      f"Return the complete definition of `{entry}` (plus any helpers it needs) "
                      "in one python block.")
            tests, ref = r["test"], r["prompt"] + r["canonical_solution"]
            pid = r["task_id"].replace("/", "-")
        else:
            ref = r["code"]
            # the name the tests actually call. For most problems that is the function in `code`;
            # for a handful it is not, and guessing from `code` alone would produce a NameError that
            # reads like a model failure. check_pack() is what proves the choice.
            names = [m.group(1) for m in re.finditer(r"^def\s+(\w+)\s*\(", ref, re.M)]
            entry = next((n for n in names if re.search(r"\b" + n + r"\(", r["test"])),
                         _first_def(ref))
            sig = re.search(r"^def\s+\w+\s*\(.*", ref, re.M).group(0)
            examples = list(r.get("test_list") or [])[:N_EXAMPLES]
            imports = "\n".join(r.get("test_imports") or [])
            prompt = (f"{r['prompt'].strip()}\n\nName the function exactly as shown so the "
                      f"tests can call it:\n\n```python\n{sig}\n```\n"
                      + ("Your function should satisfy:\n" + "\n".join(examples) if examples else "")
                      + ("\n\n(Imports your code may rely on: " + imports + ")" if imports else ""))
            # test_list is inside the plus `test` block too; prepending the dataset's own import
            # lines is how evalplus builds it, and without them the block NameErrors.
            tests = ("\n".join(r.get("test_imports") or []) + "\n" + r["test"]).strip()
            pid = f"mbpp-{r['task_id']}"
        finish = ""
        if name == "humaneval_plus":
            if "def check(candidate)" not in tests:
                raise SystemExit(f"{pid}: no `def check(candidate)`; the pack format changed and "
                                 f"this adapter is written against evalplus's")
            finish = f"\ncheck({entry})\n"
        else:
            tests = tests + "\n" + "\n".join(list(r.get("test_list") or []))
            if entry and not re.search(r"\b" + re.escape(entry) + r"\s*\(", tests):
                raise SystemExit(f"{pid}: nothing in its test block calls {entry!r}, so a score "
                                 f"here would be a NameError wearing a verdict")
        out.append(dict(id=pid, tier=2, prompt=prompt, entry=entry,
                        tests=tests.rstrip() + "\n" + finish, ref=ref))
    if not out:
        raise SystemExit(f"{path} parsed to zero problems")
    return out


def _refcheck_path(name):
    """Where the cached verdict about a pack's own answers lives."""
    return EXTERNAL / f".refcheck-{name}.json"


def _refcheck_key(path, name):
    """Identity of a pre-flight: same bytes, same sandbox, same interpreter, same adapter.

    The pre-flight is 542 subprocess runs with numpy, five minutes of CPU during which the GPU sits
    idle, and it answers a question that does not change between arms. The key is what would change
    the answer: the pack bytes, the rlimits, the Python running the tests, and the checksum of this
    adapter (a different assembly is a different claim). Anything else reusing the verdict is a
    cache hit, printed as one so nobody reads a cached line as fresh evidence.
    """
    import hashlib
    import platform
    return dict(pack_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                cpu=LIMITS["cpu"], as_bytes=LIMITS["as_bytes"],
                python=platform.python_version(), adapter_sha256=hashlib.sha256(
                    Path(__file__).read_bytes()).hexdigest(), examples=N_EXAMPLES, name=name)


def check_pack(name, use_cache=True):
    """Every reference answer must pass its own tests, in this harness, under these limits.

    The external analogue of `author_problems --check-refs`, and the reason to run it before a
    server exists. It answers three questions that would otherwise be answered by a wrong score:
    does the adapter assemble the check block correctly; is the sandbox (CPU seconds, address space,
    the modules available) big enough for tests that import numpy and enumerate thousands of inputs;
    and are there problems whose own canonical solution disagrees with its tests — which happen, and
    which must be removed from the denominator rather than counted as model failures.
    """
    path = EXTERNAL / PACKS[name]
    key = _refcheck_key(path, name)
    cp = _refcheck_path(name)
    if use_cache and cp.exists():
        try:
            hit = json.loads(cp.read_text())
        except json.JSONDecodeError:
            hit = None
        if hit and hit.get("key") == key:
            probs = load_pack(name)
            print(f"{name}: {len(probs) - len(hit['bad'])}/{len(probs)} canonical solutions pass "
                  f"(cached pre-flight, {hit['key']['pack_sha256'][:12]} cpu={hit['key']['cpu']}s "
                  f"as={hit['key']['as_bytes'] >> 30}GiB, run {hit['when']})")
            for b in hit["bad"]:
                print("    unscoreable  ", b[:110])
            return probs, hit["bad"]
    probs = load_pack(name)
    bad, slow = [], []
    with tempfile.TemporaryDirectory(dir="/private/tmp/opencode") as wd:
        for p in probs:
            t0 = time.time()
            st, detail = run_tests(wd, p["ref"], p["tests"], **LIMITS)
            el = time.time() - t0
            if el > 5:
                slow.append(f"{p['id']} {el:.1f}s")
            if st != "PASS":
                bad.append(f"{p['id']} ({p['entry']}): {st} {detail[:90]}")
    print(f"{name}: {len(probs) - len(bad)}/{len(probs)} canonical solutions pass their own "
          f"tests under cpu={LIMITS['cpu']}s as={LIMITS['as_bytes'] >> 30}GiB")
    for b in bad:
        print("   ", b)
    if slow:
        print(f"    slow: {', '.join(slow[:8])}")
    cp.write_text(json.dumps(dict(key=key, when=time.strftime("%Y-%m-%d %H:%M:%S"),
                                  bad=bad, slow=slow), indent=2))
    return probs, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default="both", choices=[*PACKS, "both"])
    ap.add_argument("--base-url", default="http://127.0.0.1:11250")
    ap.add_argument("--expect", default="Ling")
    ap.add_argument("--tag", default="ext")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=1400)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--no-ref-cache", action="store_true",
                    help="re-run the reference pre-flight even if the pack bytes and sandbox are "
                         "the ones already verified")
    ap.add_argument("--check", action="store_true",
                    help="pre-flight the packs against their own reference answers and exit")
    args = ap.parse_args()

    names = list(PACKS) if args.pack == "both" else [args.pack]
    if args.check:
        total_bad = 0
        for n in names:
            _probs, bad = check_pack(n, use_cache=not args.no_ref_cache)
            total_bad += len(bad)
        if total_bad:
            sys.exit(f"\n{total_bad} problems whose REFERENCE answer fails its own tests: drop "
                     f"them from the pack (and say so) rather than letting them become model "
                     f"failures.")
        print("every reference passes: the adapter and the sandbox are honest for these packs")
        return

    sharp = sharpening_fingerprint()   # recorded as the layer this run was made alongside
    model = loaded_model(args.base_url, args.expect)
    if args.expect and args.expect.lower() not in model.lower():
        sys.exit(f"loaded model {model!r} does not contain {args.expect!r} — refusing")

    for name in names:
        probs, bad = check_pack(name, use_cache=not args.no_ref_cache)
        if bad:
            # never silently score a problem the instrument itself cannot answer
            drop = {b.split()[0] for b in bad}
            probs = [p for p in probs if p["id"] not in drop]
            print(f"  dropping {len(drop)} unscoreable problems from {name}")
        if args.only:
            want = {i.strip() for i in args.only.split(",")}
            probs = [p for p in probs if p["id"] in want]
        if args.limit:
            probs = probs[:args.limit]

        stamp = time.strftime("%Y%m%d-%H%M%S")
        rows = []
        for p in probs:
            t0 = time.time()
            req = urllib.request.Request(f"{args.base_url}/v1/chat/completions",
                                         data=json.dumps(dict(
                                             model=model,
                                             messages=[{"role": "system", "content": SYSTEM},
                                                       {"role": "user", "content": p["prompt"]}],
                                             max_tokens=args.max_tokens,
                                             temperature=args.temperature)).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=args.timeout) as r:
                body = json.load(r)
            # `answer()` reads the ENVELOPE. The old code did `["choices"][0]` first and then asked
            # the choice for `usage`, which lives beside `choices`, so every external artifact
            # recorded completion_tokens 0 — including the run whose question was whether 48
            # unanswered items were empty or merely unextracted.
            content, usage, finish = answer(body)
            fence = fence_state(content)
            code = extract_code(content)
            with tempfile.TemporaryDirectory(dir="/private/tmp/opencode") as wd:
                st, detail = run_tests(wd, code, p["tests"], **LIMITS) if code \
                    else ("NO_CODE", "")
            if st != "PASS" and (finish == "length" or fence == "open"):
                st = "TRUNCATED"      # out of budget, not out of competence: still a fail, but the
                                       # honest name for it (see run_eval for why this is a label,
                                       # not a score change)
            rows.append(dict(id=p["id"], tier=2, ok=st == "PASS", status=st, detail=detail[:300],
                             completion_tokens=usage.get("completion_tokens"),
                             finish_reason=finish, fence=fence,
                             seconds=round(time.time() - t0, 1)))
            print(f"  {p['id']:28s} {st}"
                  + (f"  {detail[:70]}" if st != "PASS" else ""), flush=True)
        out = RESULTS / f"{args.tag}-{name}-{stamp}.json"
        out.write_text(json.dumps(dict(
            model=model, base_url=args.base_url, temperature=args.temperature,
            max_tokens=args.max_tokens, passed=sum(r["ok"] for r in rows), total=len(rows),
            # NOT our suite: no sharpening layer, no DOMAIN, no references.py. Recorded so a
            # comparison across the boundary is refused rather than merely wrong.
            suite=name, external_pack=PACKS[name], sharpening=None,
            # our suite's layer does not apply here, but the EXTRACTOR and EXECUTOR do, and they
            # changed on 2026-11-28 (a truncated completion used to be scored as a syntax error in
            # the model's own code). Without this, a fixed-harness arm could be paired with a
            # pre-fix baseline and the difference would be the harness.
            harness=harness_identity(),
            limits=LIMITS, protocol="greedy, one sample, same SYSTEM prompt and harness as the "
                                    "internal suite", results=rows), indent=2))
        print(f"{sum(r['ok'] for r in rows)}/{len(rows)} -> {out}")


if __name__ == "__main__":
    main()
