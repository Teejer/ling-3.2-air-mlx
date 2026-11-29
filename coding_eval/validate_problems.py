"""Self-test the problem set: run each tier-2 problem's asserts against the
reference solution in references.py. A problem whose asserts reject a correct
solution is a harness bug (this bit us in the first eval runs), so this must
pass before any eval run is trusted.

Usage: python validate_problems.py
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from problems import PROBLEMS  # noqa: E402
from run_eval import prompt_holes, run_tests, tests_of  # noqa: E402

REF_SRC = (Path(__file__).parent / "references.py").read_text()

fail = 0
for prob in PROBLEMS:
    if prob.get("tier", 1) < 2 and not prob.get("intaked"):
        continue
    with tempfile.TemporaryDirectory(dir="/private/tmp/opencode") as wd:
        status, detail = run_tests(wd, REF_SRC, tests_of(prob))
    ok = status == "PASS"
    fail += not ok
    print(f"{prob['id']:<18} {'OK' if ok else 'BROKEN: ' + status} {'' if ok else detail[:300]}")

targets = [p for p in PROBLEMS if p.get("tier", 1) >= 2 or p.get("intaked")]
print(f"\n{len(targets) - fail}/{len(targets)} tier-2+/intaked problems verified")

# The prompts, every one — not the tier-2 subset. A reference passing its own tests says nothing
# about what the prompt SAYS, and `render_escaped_template` was broken in exactly that invisible
# way: it read "A backslash-like escape character '' escapes the next single character", because an
# escaping pass had eaten the `~` its reference and tests use. A correct program then passed only
# if the model guessed which one of ~90 ASCII characters was meant, so the problem had been
# scoring luck for every model ever run on it. Attested empty-string uses are in EMPTY_LITERAL_OK.
holes = 0
for prob in PROBLEMS:
    for off, why in prompt_holes(prob):
        holes += 1
        print(f"PROSE  {prob['id']:<24} {why}")
        print(f"       ...{prob['prompt'][max(0, off - 46):off + 16]}...")
if holes:
    print(f"\n{holes} prompt defect(s): a character the tests require is missing from the text "
          "the model reads")
sys.exit(1 if (fail or holes) else 0)
