# Third-party eval packs — provenance and rules

These are the only problems in this repo that nobody here wrote. They exist to answer a question our
own suite structurally cannot: **does the LoRA help at coding, or only at our katas?** The 2026-11-28
sharpness audit (`../reports/suite-sharpness-v5.json`) says 35 of 101 of our own problems accept a
program proven wrong by its own reference, and three of the twelve frozen held-out problems are among
them — so an internal gain is not by itself evidence of capability.

## What is here

| file | problems | sha256 | source |
|---|---|---|---|
| `humaneval_plus.jsonl` | 164 | `908377f1daf28dcb36846db73a5662b2e05a9907407c2696c89ad9d3b0b04492` | <https://huggingface.co/datasets/evalplus/humanevalplus> `test.jsonl` (Apache-2.0) |
| `mbpp_plus.parquet` | 378 | `dc20030b3788fccf617444edcb34138ef13d7e4fafd17bfcb8c1279dbb12399b` | <https://huggingface.co/datasets/evalplus/mbppplus> `data/test-00000-of-00001-d5781c9c51e02795.parquet` (Apache-2.0) |
| `mbpp_plus.jsonl` | 378 | derived | the parquet re-exported line-per-problem by `pyarrow`, so the runner needs one loader |

Fetched 2026-11-28 with `curl -sfL` from the `resolve/main` URLs above; the checksums are of the
bytes as downloaded. The packs are **not** in git (16 MB of third-party data); `.refcheck-*.json`
is, because "which problems did we refuse to score, and why" is evidence, not cache.

## The rules

1. **Never trained on.** These are an instrument. `problems.py` has no entry for them, so
   `run_eval.py --harvest` cannot reach them by construction, and no `batches/` file references them.
   If a future round wants them as data, that is a different licence question and a different file.
2. **Scored by our harness, not by theirs.** `../external_eval.py` reuses `run_eval.SYSTEM`,
   greedy decoding, the same ```python extraction and the same `run_tests` subprocess, so an internal
   and an external row differ in the problems and nothing else. The only deliberate difference is the
   rlimits (`cpu=20s as=4GiB` vs the internal `8s/2GiB`), which were raised because their check blocks
   import numpy and enumerate thousands of adversarial inputs — measured by `--check`, which fails
   loudly if the sandbox is what kills a *correct* answer (`HumanEval-139` takes 9.0 s, `mbpp-599`
   11.6 s on their own reference solutions).
3. **A problem whose own answer fails its own tests is dropped, and named.** Verified 2026-11-28
   against the canonical solutions in the packs: `HumanEval/32 find_zero` (`TypeError: Value after *
   must be an iterable, not float`) and `mbpp-590 polar_rect` (`ASSERT_FAIL`) — 163/164 and 377/378.
   Those two are removed from the denominator for both arms rather than counted as model failures.
4. **Contamination is stated, not buried.** HumanEval and MBPP are old and popular, so both arms have
   almost certainly seen them in pretraining. That inflates the absolute score for everyone. The
   paired difference (same problems, same prompt, same harness, greedy) is the number this is for.

## Two adapter traps, recorded because neither was an error — each was a wrong score

- HumanEval's `canonical_solution` is an **indented body** to be appended to the signature in
  `prompt`. Feeding it alone gives `SYNTAX_ERROR unexpected indent (sol.py, line 2)` on 128 of 164
  problems. The assembled reference program is `prompt + canonical_solution`.
- MBPP+ has **no `def check(candidate)`**: its block calls the function by name over adversarial
  inputs, and its original asserts (`test_list`) live outside the block. The honest test program is
  `test_imports + test + test_list`, and the entry point must be the name the block actually calls,
  which for a few problems is not the first `def` in `code`.

Both are enforced by `external_eval.py --check`, which runs before any request is sent.
