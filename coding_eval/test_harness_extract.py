"""Regression tests for the scoring path itself: envelope, fence, extractor, fingerprint.

Three bugs, one shape. Each was a field that came out wrong and still looked like a
measurement:

1. `usage` is a SIBLING of `choices` on a chat-completion response. `external_eval.py` and
   `repair_eval.py` indexed `["choices"][0]` and then asked the choice for it, so every artifact
   they wrote recorded `completion_tokens: 0` — including the run whose whole question was whether
   the base model had failed to answer 48 items or only failed to be parsed. The test feeds a
   wire-shaped envelope so the mock cannot agree with a wrong assumption again.
2. A completion truncated at `max_tokens` opens a ```python fence and never closes it. The old
   extractor returned the raw text, so the file we executed began with the characters ```python
   and the item was reported as `SYNTAX_ERROR invalid syntax (sol.py, line 1)` — a verdict that
   the model writes invalid Python, from the harness being unable to read a cut-off reply.
3. An answer that arrives in `reasoning_content` with `content` blank was NO_CODE.

And the guard those fixes made necessary: `harness_identity`, so a run scored by the fixed
extractor cannot be paired per-item with a run scored by the old one.

Usage: python test_harness_extract.py
"""
import json
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from run_eval import (answer, extract_code, fence_state,  # noqa: E402
                      harness_identity, _code_only)

FAILURES = []


def check(cond, what):
    print(("  ok   " if cond else "  FAIL ") + what)
    if not cond:
        FAILURES.append(what)


def envelope(content, finish="stop", usage=None, reasoning=None):
    """A response shaped the way mlx-serve sends it (verified against :11252 on 2026-11-28)."""
    msg = {"role": "assistant", "content": content}
    if reasoning is not None:
        msg["reasoning_content"] = reasoning
    d = {"id": "chatcmpl-x", "choices": [{"index": 0, "message": msg,
                                          "logprobs": None, "finish_reason": finish}]}
    if usage is not None:
        d["usage"] = usage
    return d


def test_answer_reads_the_envelope():
    print("\nanswer(): where the fields actually live")
    txt, usage, finish = answer(envelope("hi", usage={"completion_tokens": 7, "total_tokens": 9}))
    check(txt == "hi", "content is taken from choices[0].message")
    check(usage.get("completion_tokens") == 7,
          "usage is read off the ENVELOPE (the old code asked the choice and got 0)")
    check(finish == "stop", "finish_reason is read off the choice")

    _t, u2, _f = answer({"choices": [{"message": {"content": "x"},
                                      "usage": {"completion_tokens": 99}}]})
    check(not u2, "usage planted INSIDE the choice is not believed")

    txt3, _u, _f = answer(envelope("   ", reasoning="```python\ndef f():\n    return 1\n```"))
    check("def f()" in txt3,
          "a blank content falls back to reasoning_content (this was scored NO_CODE)")

    txt4, u4, f4 = answer({})
    check((txt4, u4, f4) == ("", {}, None), "an empty response degrades, it does not raise")
    txt5, _u5, _f5 = answer({"choices": [{"message": {}}]})
    check(txt5 == "", "a choice with no message keys does not raise")


def test_fence_state():
    print("\nfence_state(): truncation read off the text, not the engine")
    check(fence_state("") == "empty", "no text is empty")
    check(fence_state("   \n ") == "empty", "whitespace is empty")
    check(fence_state("```python\ndef f():\n    pass\n```") == "closed",
          "a complete block is closed")
    check(fence_state("Here you go:\n```python\ndef f():\n    pass\n") == "open",
          "an unclosed block is open — the model ran out of budget mid-program")
    check(fence_state("def f():\n    return 1") == "bare",
          "no fence at all is bare (a real answer, badly formatted)")
    check(fence_state("```python\ndef f():\n    return 1\n```\nmore prose\n```") == "open",
          "a stray trailing fence counts as open, because the fence characters are counted")


def test_extract_open_fence():
    print("\nextract_code(): a truncated reply stops being a fake syntax error")
    cut = "Sure, here it is:\n```python\nimport math\n\ndef f(x):\n    return math.sqrt"
    code = extract_code(cut)
    check(not code.lstrip().startswith("```"),
          "the returned program does not begin with the fence (it used to, hence SYNTAX_ERROR line 1)")
    check(code.startswith("import math"), "the body after the opening fence is what runs")
    try:
        compile(code, "sol.py", "exec")
        compiled = True
    except SyntaxError:
        compiled = False
    check(compiled,
          "the extracted prefix compiles, so the verdict that follows is about the program")

    # the closed-fence behaviour must not move: this is what every past score was made of
    check(extract_code("```python\ndef f():\n    return 1\n```").strip() == "def f():\n    return 1",
          "a closed fence extracts exactly its body, as before")
    check(extract_code("```py\ndef f():\n    return 2\n```").strip() == "def f():\n    return 2",
          "the `py` language tag works too")
    check(extract_code("```python\npython\ndef f():\n    return 3\n```").strip()
          == "def f():\n    return 3",
          "a redundant 'python' first line is dropped, as before")
    check(extract_code("```python\ndef a():\n    pass\n```\nthen\n```python\ndef b():\n    pass\n```")
          .strip() == "def a():\n    pass\n\ndef b():\n    pass",
          "two blocks are concatenated in order (blank line between, as before)")
    check(extract_code("I cannot help with that.") == "",
          "prose with no code still yields nothing (NO_CODE is correct here)")
    check(extract_code("def f():\n    return 1") == "def f():\n    return 1",
          "a bare def is still taken as the program")


def test_harness_identity():
    print("\nharness_identity(): the third fingerprint")
    hx = harness_identity()
    check(len(hx) == 12 and all(c in "0123456789abcdef" for c in hx),
          f"it is a 12-hex digest ({hx})")
    check(hx == harness_identity(), "and stable across calls")

    def _wrap_a():
        def probe():
            """a docstring about probe"""
            # and a comment
            return 1
        return probe

    def _wrap_b():
        def probe():
            return 1
        return probe

    def _wrap_c():
        def probe():
            return 2
        return probe

    # both are named `probe` on purpose: the AST dump includes the name, and a fingerprint that
    # changed because someone reworded a docstring would trip the gate on every comment fix
    check(_code_only(_wrap_a()) == _code_only(_wrap_b()),
          "docstrings and comments do not change a fingerprint (typo fixes must not trip the gate)")

    check(_code_only(_wrap_a()) != _code_only(_wrap_c()), "behaviour does change it")


def test_merge_refuses_mixed_instruments():
    print("\nmerge_eval.py: a best-of union across instruments is refused")
    def doc(tag, harness, layer="a2b9c4267029", suite="d7fac3d40a32"):
        return dict(model=tag, temperature=0.0, max_tokens=1400, passed=1, total=2,
                    sharpening=dict(sha256=layer, suite_sha=suite), harness=harness,
                    results=[dict(id="p1", ok=True, status="PASS"),
                             dict(id="p2", ok=False, status="ASSERT_FAIL")])

    d = Path(tempfile.mkdtemp(dir="/private/tmp/opencode"))
    (d / "a.json").write_text(json.dumps(doc("a", "111111111111")))
    (d / "b_same.json").write_text(json.dumps(doc("b", "111111111111")))
    (d / "b_layer.json").write_text(json.dumps(doc("b", "111111111111", layer="999999999999")))
    (d / "b_hx.json").write_text(json.dumps(doc("b", "222222222222")))
    script = Path(__file__).parent / "merge_eval.py"
    py = sys.executable

    def run(*files, extra=()):
        p = subprocess.run([py, str(script), *files, "--out", str(d / "merged.json"), *extra],
                           capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr

    rc, out = run(str(d / "a.json"), str(d / "b_same.json"))
    check(rc == 0, "matching instruments merge")
    merged = json.loads((d / "merged.json").read_text())
    check(merged["harness"] == "111111111111",
          "and the merged file carries the fingerprint instead of inventing one")

    for bad, why in ((str(d / "b_layer.json"), "a different sharpening layer"),
                     (str(d / "b_hx.json"), "a different harness")):
        rc, out = run(str(d / "a.json"), bad)
        check(rc == 3, f"refuses to union across {why} (exit {rc}: {out.splitlines()[:1]})")
        rc2, _ = run(str(d / "a.json"), bad, extra=("--allow-mixed",))
        merged2 = json.loads((d / "merged.json").read_text())
        check(rc2 == 0 and (merged2["harness"] == "MIXED"
                            or merged2["sharpening"]["sha256"] == "MIXED"),
              f"--allow-mixed still writes it, labelled MIXED, for the {why} case")


if __name__ == "__main__":
    test_answer_reads_the_envelope()
    test_fence_state()
    test_extract_open_fence()
    test_harness_identity()
    test_merge_refuses_mixed_instruments()
    print("\n" + ("ALL CHECKS PASSED" if not FAILURES
                  else f"{len(FAILURES)} FAILED:\n  " + "\n  ".join(FAILURES)))
    sys.exit(1 if FAILURES else 0)
