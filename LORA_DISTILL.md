# LoRA distillation plan — making Ling-3.2-air code like (or better than) its betters

Status: plan (2026-11-27). Baseline that motivated it: mixed-4-8bit pack hits
16/16 tier-1, Qwen3.8-Flash-Next hits 16/16 tier-1, base 4-bit hits 13/16 —
tier-1 is saturated, so `coding_eval` gained 14 tier-2 problems
(`validate_problems.py` proves the asserts against reference solutions).

## What the 2026 literature says (this is load-bearing, not decoration)

1. **Imitating frontier API teachers can *hurt*.** [compete-then-collaborate]
   (arXiv 2607.08255, github.com/shawnkim678/compete-then-collaborate) ranked
   Claude, Codex, Grok, Gemini as teachers with an execution judge, then SFT'd
   an already-competent coder on their *verified* solutions: MBPP pass@1 went
   **76.7% → 72.7%** (7B) and 82.0% → 80.0% (32B). The same problems used as a
   **GRPO/RLVR reward environment** instead improved the student (5.9% → 8.8%
   on held-out competition). They release the task bank, verifier, and LoRA.
2. **The verifier is the curriculum.** (arXiv 2607.09709) Rejection-sampling
   *self*-distillation gated by a strict deterministic verifier compounds
   across rounds (clean-launch 8.8% → 42.2% in 3 rounds, fresh LoRA from base
   each round). Verifier **precision** is what matters: admitting 25% false
   positives costs −1.58pp; *missing* 75% of good candidates costs −0.03pp.
   Our assert-harness is exactly this kind of verifier.
3. **Small verified sets work.** s1K (github.com/simplescaling/s1): 1,000
   curated traces. MapCoder-Lite (EACL'26 findings): teacher trajectories beat
   self-generated ones for *algorithmic diversity*, and only end-to-end
   execution-passing trajectories should be kept.
4. **Fully open distillation data exists.** OpenThoughts (github.com/open-thoughts/open-thoughts):
   1.2M reasoning rows incl. 250k code, fully open, trained OpenThinker3-7B
   past R1-distill. distilabel (argilla-io/distilabel) is the standard
   pipeline framework (generation + feedback + rejection sampling) if we want
   one, though this kit already implements ~80% of the loop.

## Pipeline for this box (M3 Ultra, 512 GB, mlx-serve + mlx-lm)

**Phase 0 — self-distillation, zero teacher, zero ToS questions.**
Ling-mixed serves on :11250; for each problem sample k=8 at temp 0.8; the
harness gates every candidate; passing (prompt, solution) pairs become JSONL.
Anchor pool from open data (OpenThoughts3 code subset, s1K). LoRA SFT via
mlx-lm, fresh adapter per round, re-eval tiers 1+2 between rounds. This is the
literature's best-evidenced move for an already-competent student, and every
byte of data is ours.

**Phase 1 — open local teacher.** Qwen3.8-Flash-Next generates the same
problems ×variants (rename functions, permute constants, mutate tests, dedupe
by hash): it is at parity on tier-1, so it won't teach raw capability, but it
teaches *token economy* (230 vs 818 tok/q) and edge-case discipline. Measure
the other locals first (GLM-5.3-Flash, laya, MiniMax-H3 are already on the
NVMe): whichever beats Qwen on the 30-problem eval becomes the Phase-1
generator. Generation-based KD does not care about tokenizer mismatch — we
train on text.

**Phase 2 — Claude / ChatGPT (the "work accounts" question).**
Technically: yes, trivially — their outputs are just text; no logits needed.
Two real constraints and the way around them:
- **Terms**: both labs' consumer terms prohibit using outputs to train
  competing models; a *work* account adds corporate data governance on top.
  If the account is API/enterprise with training-permissive terms, run Phase 1
  with Claude as the generator and keep only execution-passing traces.
- **Evidence**: even ToS-cleared, *imitation* of frontier style is the
  degrading direction for a competent student (finding 1 above).
- **The ToS-clean *and* evidence-aligned use**: frontier models as **curriculum
  authors, not output donors** — ask Claude/ChatGPT for new problems + hidden
  tests (like compete-then-collaborate's task bank, which deliberately
  redistributes no teacher outputs), validate their tests are executable and
  unambiguous through `validate_problems.py`, then train the student on
  **Ling's own execution-passing solutions** to those harder problems. That is
  Phase 0 with an infinitely creative problem generator.

**Phase 3 — RLVR (parked).** The task bank + asserts is already a GRPO reward
environment. mlx-lm has no GRPO for this MoE; compete-then-collaborate's
TRL+PEFT path (their repo ships GB10/bleeding-edge patches) is the reference
implementation on CUDA. Only worth it if Phase 0–2 plateau.

## Which teacher is "even more capable"? (ranked for this student)

1. **Ling-3.2 flagship (inclusionAI, same family/tokenizer)** — the only
   teacher enabling *logit-level* KD (KL over shared vocab) and native chat
   style; "air" almost certainly descends from it, so the ceiling is what
   distillation is for. Won't fit in 512 GB for fast serving, but mlx-serve's
   in-tree expert-streamer (`kit.streamed`) can run it slowly for overnight
   trace generation. Availability to check: HF inclusionAI.
2. **Claude / ChatGPT (frontier)** — strongest coders available; use as
   curriculum authors (+ verifiers) per Phase 2; direct output distillation
   only under permissive account terms.
3. **Qwen3.8-Flash-Next** — parity, not more capable; the right teacher for
   efficiency/consistency, wrong one for a capability jump.
4. **GLM-5.3-Flash — MEASURED, it is the donor (2026-11-28).** Not "unranked"
   anymore: `Jundot/GLM-5.3-Flash-oQ4e-mtp` scores **100/104** on the suite
   (92/104 greedy with thinking off in 10.5 min, +7 of the misses with thinking,
   +1 at a 24k budget) against r3's 61/66 and the Qwen control's 47/49. It is the
   local teacher of record; details and the two-pass protocol are in
   `coding_eval/DONORS.md`. **GLM-5.4 does not exist** (0 hits on HF; newest from
   zai-org is GLM-5.3-Flash, 2026-10-15). The bigger non-Flash `zai-org/GLM-5.3`
   (78 layers, `glm_moe_dsa`, 756 GB BF16) has no MLX build — only AMD/Intel MXFP4
   at ~400 GB for other stacks — so a ~4-bit version would not fit resident next to
   the student either. The 4 problems the donor cannot solve are worth API cents,
   not another 200 GB. **laya stays excluded** (user: it cannot chat at all — pure
   decision model, so it can neither author nor solve nor donate traces). Note the
   HF cache spells MiniMax as MiniMax-M3-oQ3, not H3.

**Curriculum-author standings (first-pass validated rate, batches 1-1):**
Claude 9/10 then 10/10 with corrections — most reliable author.
Kimi K3 (via ChatHub) **8/10** — best *design* rate of any teacher (its
math/tier-3 TASK variant delivered tsp_exact_bitmask, matrix_chain, etc.),
but ChatHub flattens every `ref` (repaired by the DFS ladder, so score
post-repair) and its 2 misses were genuine assert errors, hand-fixed per
the established curation rule.
ChatGPT 4/10 → 6/10 — good designs, chronically sloppy expected values.
For trace *donors* (Phase 1), note Kimi K3's license is permissive below
the MaaS/attribution gates (verified 2026-11-27), unlike ChatGPT/Claude
consumer terms.

**Day-2 batches (2026-11-28, suite 66 → 95).** Kimi K3 **10/10** clean on the
math/tier-3 variant — one ChatHub glyph drop (`≡`) restored, no teacher error.
ChatGPT 9/10 plus `expand_counted_pattern` recovered by `repair_element.py`,
so 10/10 *after* repair; its `ref`s arrived correctly indented this time, the
only damage was half-escaped backslashes. Claude 8/10 clean, 1 recovered
(`decode_nested_repeat`, ref hand-restored from prompt semantics, passes all
its asserts), 1 dropped (`full_justify`) — 5 of its asserts contradict its own
prompt ("every line exactly width chars" but expects a 10-char line at width
16), and rewriting that many expected values is authoring, so forward-only
policy dropped it rather than spending a correction message. Net +29.

Honest ceiling: LoRA transfers style, consistency and edge-case discipline —
not pretraining knowledge. Expect tier-2 movement and token-economy gains,
not a frontier leap. The 12 coding-specialist expert layers identified by
`expert_profile_coding.json` are the natural LoRA target layers, which makes
the quant story and the training story point at the same tensors.

## Round-1 results (2026-11-27 night)

Data: 247 executor-verified self-harvest traces (mixed pack, temp 0.8, 42
problems, cap 6/problem), 12-problem held-out split excluded at harvest.
Train: rank 8 (config rank silently ignored), last-16 layers, attention +
shared experts + SwitchGLU per-expert, 250 iters = 1 epoch, ~12 min.
Eval: mlx_lm.server + adapter, full suite (66 problems at the time).

Scoreboard: r1 59/66; vs engine baseline on the shared 49-problem subset
45/49 = 45/49, but GAINED `eval_expr` + `shortest_cycle_length` (both
held-out) and LOST `case_convert` + `egyptian_greedy`. Held-out 8/12 ->
9/12. Adapter probe: load_adapters takes train-seq loss 1.4220 -> 0.0617
— adapter fully ACTIVE; the memorization is verbatim and transfer is
~nil, which is the expected small-n outcome. A py-server control run
(no adapter) is pending to split adapter effect from serving drift.

Round-2 levers, ranked: (1) more traces — round-2 harvest armed for the
12 new problems, and k-sampling more problems; (2) target the 12 promoted
coding layers via train_round2.py (snapshot-restore selective LoRA —
written, needs supervised smoke); (3) fewer iters or lower scale to trade
memorization for generalization; (4) rank 16 actually applied.

## Round-2 results (2026-11-28 ~05:15): NEGATIVE — targeting backfired

r2 (12 promoted layers, rank 16/scale 32, per-expert adapters, 307 traces):
**44/66, held-out 3/12** — 16 regressions vs r1, 5 held-out losses. Same
stack: control 54, r1 59, r2 44. Interpretation: adapter capacity
(3.3 GB trainable incl. per-expert LoRA on EARLY layers) wildly exceeded
the data (307 traces); the model memorized answer shapes and lost
general skills (roman, rle, rotate_matrix, histogram...). Round-1's
smaller footprint (last-16, rank 8, scale 20) was already at the
capacity/data edge; going deeper+heavier crossed it.

Round-3 result (same night): r1's recipe on 307 traces = **61/66,
held-out 10/12, tier-2 33/33** — new champion, +7 over control, +2 over
r1, and it gained a ZERO-TRACE problem (`weighted_interval_schedule`),
i.e. real transfer, not memorization. Verdict: scale data, not capacity.
Remaining fails are mechanism-blocked: 2 ceiling problems +
`render_escaped_template` (zero-trace) → Phase-1 teacher traces;
`csv_line`/`roman` flaky.

## Round-4 (started 2026-11-28 ~11:50): the donor's data, same capacity

Data is the only variable: **438 verified traces** (the 307 self-harvested that made
r3 the champion + **131 GLM-5.3-Flash donor traces** covering the 38 problems the bank
had never touched — every one of the 38 contributed at least one, 417 train / 21
valid, 90 problems). Capacity is byte-identical to r3 — last 16 layers, `self_attn` +
`shared_experts`, rank 8, scale 20, lr 5e-5, batch 1, seed 0, 660.5M trainable
(0.531%) — with iters scaled to the data (250 × 438/307 ≈ 350, still ~0.85 of one
epoch, the same fraction r3 saw). `coding_eval/lora_round4.yaml`.

The donor traces were harvested at temp 0.8 with `{"enable_thinking": false}` so they
look like what the student produces at inference (the student has no thinking phase),
and every trace was kept only because its extracted code passed that problem's tests
on this machine.

**Result: NEGATIVE.** Champion stays r3.

Scoreboard, all four rows measured on the **identical 104-id coverage** (greedy, same
system prompt, executed tests, `mlx_lm.server` + adapter — the 38-problem holes in the
older runs are now filled: `results/Ling-3.2-air-MLX-mixed-4-8bit-r3-104.json` is the
union of r3's two runs, `CONTROL-untrained-104` is the untrained pack):

| model | 104 suite | trainable 92 | held-out 12 |
|---|---|---|---|
| control — untrained pack | 81 | 73 | 8 |
| **r3 — 307 self-harvested traces** | **92** | **82** | **10** |
| r4 — r3's bank + 131 GLM donor traces | 88 | 79 | 9 |
| GLM-5.3-Flash donor (the teacher) | 100 | 89 | — |

**The current reading**, measured since that table on the *engine* serving path (`fuse_engine.sh`
+ `engine_eval.sh`) under the sharpened suite, both arms in one session on one machine:

| arm | suite layer | score | paired against control |
|---|---|---|---|
| control — untrained pack | `a2b9c4267029` (12 problems / 27 asserts) | **85/104** | — |
| **r3e** — the r3 champion adapter | `a2b9c4267029` | **91/104** | 4 lost / 10 gained, McNemar **p = 0.180** |
| r3e, temperature 0.3 × 3 reps | pre-sharpening layer | 82 robust-passing | control 72, and 0 items go control-robust → r3e-dead |
| r3e + execute-and-repair (greedy, 2 rounds) | `a2b9c4267029` | **91/104** — 10 repair turns, 0 conversions | scaffolding buys nothing here: 6 of 13 misses had no honest feedback to give (item 15) |

Both numbers moved relative to the table above because **both** the serving path and the test layer
changed: the engine path is stricter per item (the two paths agree on 96 of 104), and 27 sharpening
asserts have been added since. The gap is the same finding — +6 items on the same 104 ids — and the
p value is the honest part: **104 items cannot resolve ±6 when 14 items disagree at all**. That is
why growing the holdout, not another training round, is the next experiment.

So distillation is worth **+11 over the untrained pack** (81 → 92, and +2 on problems it
never saw), and r4 gave 4 of that back. r4 lost on *both* kinds of material: −2 on the
66 ids r3 was trained on (`egyptian_greedy`, `stable_frequency_sort`,
`weighted_interval_schedule` out; `csv_line` in) and −2 on the 38 new ones (4 gained, 6
lost) **despite** 131 traces aimed at exactly those problems. Deterministic re-runs at
temp 0 confirmed the 9 consistent failures are capability, not sampling.

The reason is visible in the baseline: the r3 champion already solved **31 of the 38**
problems the donor traces were harvested for. Gradient steps spent imitating a teacher on
material the student already pass buy nothing and cost distribution — plus a style tax,
mean completion 184 → 222 tokens as the student picks up GLM's idiom.

**The headroom, now that a control exists** (`donor_value.py` with full-coverage refs).
Of the 92 trainable problems, r3 fails 10, and they split three ways:

| bucket | n | ids | what to do |
|---|---|---|---|
| **A additive** — r3 fails, untrained fails, donor passes | 4 | `csv_line`, `decode_nested_repeat`, `expand_counted_pattern`, `shortest_threshold_slice` | harvest donor traces for these **only** |
| **B training regression** — r3 fails but the *untrained pack* passes | 5 | `directed_euler_walk`, `grid_keys_shortest_path`, `min_assignment_cost`, `roman`, `solve_linear_congruence` | anti-drift replay, see below |
| **C ceiling** — no local model solves it | 1 | `render_escaped_template` | the entire remaining paid ask (~$0.22) |

Bucket B is the uncomfortable finding: **r1–r3's +9 was paid for partly by breaking 5
problems the base model could already do.** That is the same failure as r2 and r4, just
milder — collateral from LoRA drift on problems the training set didn't cover. It also
suggests the cheapest fix in the project: for B, harvest the *untrained* pack's own
passing samples (temp 0.8, executor-verified) and add them as replay anchors. Those are
the student's own outputs, so no rights question, and the target is "stop drifting", not
"learn a new style".

**Round-5 design** (one variable at a time, after r3e): r3's bank of 307 + ~4 donors per
A problem + ~6 self-replay per B problem (≈350 traces, not 438), iters back to 250,
capacity frozen at the r1/r3 footprint. If that recovers B without losing the 82, drift
replay is real and becomes a standing part of the pipeline.

**Gotcha that cost 15 minutes:** `mlx_lm.lora` (and plain `mlx_lm.load`) died twice at
`mx.eval(model.parameters())` with `[METAL] Command buffer execution failed: Caused GPU
Timeout Error (kIOGPUCommandBufferCallbackErrorTimeout)` — after this box had served
186 GB of GLM. Not memory (119 GB free, 0 swap), not another GPU client (unloading Tess
did not help), not the disk (900 MB/s), not a broken pack: it is the **cold mmap
page-in path** — the GPU touching memory-mapped shard pages that are no longer in the
unified cache blows the command-buffer watchdog. Fix is one line and takes 10 s when
the cache is warm:

    cat Ling-3.2-air-MLX-mixed-4-8bit/*.safetensors > /dev/null

Warm the pack before any training run that follows a big serve/evict cycle; r1–r3 never
hit this because they ran right after an eval that had just read the same files.

## Measurement integrity (2026-11-28 afternoon) — read before believing any score

1. **The serving path decides borderline problems.** The fused engine pack (r3e) and the
   same adapter through `mlx_lm.server` both score 92/104 but agree on only **96/104
   problems** — 8 flips: `csv_line`, `weighted_interval_schedule`, `solve_linear_congruence`,
   `min_assignment_cost`, `count_domino_tilings`, `repeating_decimal`,
   `grid_keys_shortest_path`, `minimum_max_lateness`. Both are greedy and each path is
   internally deterministic, so the divergence is kernel/quant numerics picking a different
   token at a branch point — and on a borderline problem a different early token is a
   different program. Consequences: never compare two rounds across serving paths per item;
   a borderline item's pass/fail is closer to a coin flip than to a capability statement;
   aggregate scores are far more stable than their members. It also softens the "5 training
   regressions" bucket — 3 of those 5 flip to PASS on the engine path, so they are
   knife-edge rather than lost.
2. **Token budget is not a factor for the student** (tested, negative): r3e at
   `max_tokens` 4096 gives 92/104 with **zero** per-problem flips; mean completion 200
   tokens, nothing anywhere near 1400. So the 92-vs-100 gap to the donor is capability, not
   truncation. The asymmetry is real in the other direction: the teacher thinks for
   thousands of tokens before writing code; the student has no thinking phase at all.

   **CORRECTED the same evening — this tested one arm and concluded about both.** The control at
   the same 1400 cap hits it on **27 of 104** problems (mean 872 completion tokens), so the budget
   is a large factor for exactly the arm the LoRA is compared against, and item 21 shows the
   internal and external "gains" living there. What survives the correction: the *student* is
   nowhere near the cap, and the donor gap involves thinking length. What does not: "token budget
   is not a factor", which was read off the LoRA and applied to the comparison.
3. **Engine path is 2.1× faster** (2.6 vs 5.3 s/problem; a full 104-suite run in ~4.5 min),
   so future evals go through `./engine_eval.sh PACK TAG [run_eval args]`.
4. **Greedy is deterministic, so a single sample cannot separate "solid" from "lucky".**
   At temp 0.3 with 3 samples per problem: r3e is **82 robust PASS / 17 borderline / 5 robust
   FAIL**, the untrained pack **72 / 23 / 9**. Eleven of r3e's 92 greedy passes were coin
   flips — 12% of the headline.
   Two paired tests, and they answer different questions (`scoreboard.py` prints both):

   | question                                             | result                    |
   |------------------------------------------------------|---------------------------|
   | does the LoRA make solutions **reliable**? (all 3 reps) | 16 vs 6, McNemar p = 0.052 |
   | does it change **which** problems are solved? (majority) | 8 vs 6, McNemar p = 0.79 |

   At greedy the arms are 92 vs 83; at majority-of-3 sampling they are 90 vs 88, because
   sampling lifts the untrained pack far more than it lifts the LoRA. Read together: what
   training demonstrably bought is **reliability** — problems that used to pass 2 times in 3
   now pass 3 — while its effect on the solved-set under sampling is not separable from
   noise. (An earlier draft of this section called the 16-vs-6 number "majority-of-3". It
   was not: the code compared 3-of-3 while saying majority. Same data, different claim, and
   the label decided whether the result looked significant — which is why the test name is
   now printed by the tool instead of by me.)
   The 5 problems that fail under sampling as well as greedy
   (`render_escaped_template`, `decode_nested_repeat`, `shortest_threshold_slice`,
   `directed_euler_walk`, `expand_counted_pattern`) are the only real capability targets.
   Cross-tabulating the two arms (rows r3e, columns control) says more than either score:

   |                | ctl robust | ctl borderline | ctl dead |
   |----------------|-----------:|---------------:|---------:|
   | **r3e robust** |         66 |             15 |        1 |
   | **r3e border** |          6 |              6 |        5 |
   | **r3e dead**   |          0 |              2 |        3 |

   The bottom-left cell is the one that matters for the "training caused regressions"
   worry: **nothing the base model solved solidly became a hard failure after training.**
   The 6 problems control solves 3-for-3 that r3e no longer solves reliably are
   made *borderline* by the LoRA, not dead — a different, much cheaper, problem.
   (`count_domino_tilings`, `csv_line`, `egyptian_greedy`, `glob_full_match`,
   `grid_keys_shortest_path`, `smallest_fixed_digit_sum`): that is the instrument's noise
   floor, and per-item differences there are evidence of nothing. On the 12 holdout
   problems r3e is 9 robust / 3 borderline against control's 8 robust / 2 / 2 dead.
5. **The suite itself accepts wrong programs.** `author_problems.py --suite-audit` mutates
   each reference's AST (30 mutants/problem) and re-runs the problem's own asserts, then
   classifies every survivor as *equivalent* or *genuine* — genuine meaning the mutant was
   shown on a probe input to compute a different answer **and the suite still passed it**.
   Of the 101 problems the audit can now reach, **26 accept at least one proven-wrong program;
   49 such programs pass the suite as a whole** — but only **23, over 11 problems, diverge on
   inputs their own prompt declares**, and only those may become asserts (item 8). It has read
   **70 problems / 12 weak / 21 programs**, and before that **20 problems / 37 programs**: item 8
   explains why 8 of those problems were not defects, item 10 why 31 more were never looked at.
   So a PASS on those items is not evidence of
   correctness. Kill rate alone is the wrong metric (most survivors differ only where the
   spec is silent), which is why the classification, not the percentage, is the gate.
6. **Sharpening is now layered on** (`coding_eval/tests_extra.py`, applied by
   `run_eval.tests_of`): **27 asserts over 12 problems**, each one derived from a mutant that
   provably diverged, closing **21 of 21** holes on declared inputs outside the held-out set. Three
   rules keep it honest. Ordering-only divergences are *dropped* — a tie-break the prompt
   never specifies must not be locked in, or the benchmark starts failing correct
   alternative solutions, which is worse than being soft. Asserts must sit inside the input domain the prompt declares (item 8). And
   **held-out problems are refused**: the frozen instrument does not move mid-experiment, so `word_break`,
   `eval_expr`, `canonical_fraction`, `lis_reconstruct`, `combo_sum_once`,
   `kth_largest_stream`, `shortest_cycle_length` stay as they are even though the audit
   found holes in them. Scores are therefore **not comparable across the layer**; every
   result JSON now records a fingerprint of the layer it was scored under.
7. **A broken instrument reports as a model failure.** A `tests_extra.py` bug glued each
   appended assert onto one physical line, so the harness's `exec` saw
   `== -1assert coin_change(...)` and returned *SyntaxError* — 7 of r3e's 92 passes flipped
   and the champion's +11 over control collapsed to +1. Nothing looked wrong except the
   model. `run_eval.check_suite` now compiles every effective test block and refuses to run
   if any one fails; the guard reproduces that exact error. The lesson generalises: any
   `RUNTIME_ERROR`/`SyntaxError` cluster concentrated on the problems you just touched is
   the harness until proven otherwise.

 8. **An assert may only pin gold inside the domain the prompt declares — and two of my own
    asserts broke that rule.** The first generation of the layer (30 asserts) cost r3e three
    sharp passes, and only one of the three was the model's fault:

    | item | what the assert pinned | verdict |
    |---|---|---|
    | `max_product_after_cut` | `(1) == 1` | **my bug** — the prompt says `2 <= n`, so the reference's n=1 answer is an accident, not a requirement |
    | `grid_wall_escape` | `(['', 'y1:', 'x_1'], 8) == -1` | **my bug** — the prompt says a rectangular grid of `.` and `#` |
    | `smallest_fixed_digit_sum` | `(1, 1) == 1` and `(3, 27) == 108` | **real** — both inputs are in-domain and r3e fails them |

   A probe that violates the prompt's own input contract is not evidence about a *program*:
   outside the declared domain the reference is free to return anything, so its output there
   cannot be an oracle. Inventing requirements is the same error as accepting wrong programs,
   pointed in the other direction. So `author_problems.py` now carries a `DOMAIN` table — 19
   predicates transcribed line by line from the prompt text — where a probe violating its entry
   is dropped rather than adjudicated, and a problem with no entry gets **no new gold at all**,
   because nobody has written down what the function owes. `check_domains()` fails loudly if any
   entry rejects its own problem's shipped cases; it caught a missing `import string` whose
   `except Exception` had already turned every `glob_full_match` and `min_ragged_wrap` probe into
   "out of domain". Caught before it produced a report this time, which is what running the
   self-check first is for.
 9. **Closure is re-checked from stored evidence, not from a terminal.** The audit now stores the
   mutant source, the diverging probe, the gold and which probe tier found it, and
   `--closure REPORT` re-runs those proven-wrong programs against the suite as it stands:
   **21 of 21 declared holes closed**, and **17 still open, every one of them a problem with no
   `DOMAIN` entry** — so what the instrument cannot do is printed next to what it did, instead of
   being a quiet gap. `--from-report`
   re-emits the layer from that evidence without re-running the four-minute search, re-checks
   each assert's own arguments against `DOMAIN`, carries the previous layer forward over the
   union of report and prior, and refuses any assert that does not actually kill the mutant it
   claims to. Correcting the probe rule also corrected the headline about the *instrument*:
   sharpness is **12/70 problems and 21 wrong programs**, not 20/70 and 37, because 8 problems
   were only "weak" on inputs no prompt claims to cover. The layer was regenerated to 12
   problems / 25 asserts, then to **12 problems / 27** once the two held-out-free holes that
   `--closure` still flagged were closed. Both arms were re-baselined on each layer, and the
   re-baseline is itself the result worth keeping: `ctl-sharp3`/`r3e-sharp3` (25 asserts) and
   `ctl-sharp4`/`r3e-sharp4` (27 asserts) give the **same 85 vs 91, the same 4/10 discordance, the
   same p = 0.180, item for item**. Two asserts that both arms already pass change nothing, which
   is what you want a sharpening layer to be — an instrument that bites wrong programs, not scores.
   The older sharp pair and the robustness tables were measured under the 30-assert generation and
   stand as the instrument's history, not as the current reading.

 10. **A reference looked up by problem id hid a third of the suite, silently.** Three places did
     `getattr(references, problem_id)`, but a reference is named after the symbol its *prompt*
     asks for, and those differ far more often than I had assumed: `roman` → `roman_to_int`,
     `histogram` → `largest_rectangle`, `longest_consec` → `longest_consecutive`,
     `min_window` → `min_window_len`, `egyptian_greedy` → `egyptian`, `lcs_string` → `lcs`,
     `tsp_exact_bitmask` → `tsp_length`, `matrix_chain_multiplication` → `matrix_chain`. Nothing
     failed. The skip happened while the audit built its own work list, so the skipped problems
     left the **denominator** and the report said "70/104 have a reference" while 88 did. The cost
     is the part worth reading twice: **five of the twelve held-out problems** — `histogram`,
     `min_window`, `egyptian_greedy`, `parse_kv_escaped`, `running_median`, the frozen instrument
     that decides whether training helped — had working references and had **never once been
     sharpness-tested**. `validate_problems.py` could not see it because it execs the whole file
     into one namespace, where the naming does not matter; the audit was the only consumer with a
     name-keyed lookup, and it was also the only one whose silence looked like coverage.
     `references.resolve(pid, prompt)` is now the single lookup (alias, id, the class the prompt
     names, the function the prompt names, and only symbols this module defines) and
     `check_aliases()` exits if an alias goes stale, so the table cannot rot into the next silent
     skip. It still says what it cannot do: `lru`, `min_stack` and `running_median` are
     **class-shaped** — a median estimator is a sequence of method calls, not `f(*args)` — so the
     probe model here cannot exercise them, and one of those three is inside the frozen set.
     The same softness was in the emitter: it wrote `assert f(x) == True`, which a function
     returning `1` survives. Prompts that return a bool say so, so bools are pinned with `is`.
 11. **Two pieces of plumbing that produce confident nonsense, and a freeze.**
     - `inspect.getsource` re-reads the file from disk and slices at line numbers recorded at
       import, so appending to `references.py` **while an audit runs** shifts every definition
       after the append point. One run reported "38 references do not satisfy their own tests":
       38 defects that were one concurrent edit. `references.source_of()` now slices out of a
       snapshot taken at import. Anything that reads mutable state twice must read it once.
     - The 15 references written for problems that genuinely had none (`top_k_words`,
       `is_balanced`, `rle_encode`/`rle_decode`, `flatten`, `closest_pair`, `roman_to_int`, `LRU`,
       `parse_csv`, `search_rotated`, `rotate`, `longest_palindrome`, `retry`, `group_anagrams`,
       `MinStack`, `snake_to_camel`/`camel_to_snake`) pass every assert their problem ships, and
       that is all they claim. They exist so the audit can reach those problems at all; a
       divergence found against them is evidence about the **prompt**, which is why the `DOMAIN`
       predicates are transcribed from prompt text and never from `references.py`.
     - **Sharpening is batched, not streamed.** A layer change invalidates both arms per item, so
       every regeneration costs two re-baselines. From here: collect `DOMAIN` entries and new
       problems, cut **one** suite version per round, re-baseline once. The fingerprints so far, in
       order: the 30-assert generation, `cc0c478129d0` (25 asserts), `a2b9c4267029` (27).
     - A layer is only half of what a score means, so runs now record **two** hashes: the layer
       (`sha256`) and `suite_sha`, the prompts and tests themselves — currently
       `prompts[d7fac3d40a32]`, which moved on 2026-11-28 because `render_escaped_template`'s prompt
       was repaired (item 19). A prompt edit invalidates both arms' baselines exactly as a layer
       change does, and it used to be invisible: the scoreboard compared only the layer. Anything
       written before this field exists reports `prompts[none-recorded]` and refuses to pair with
       anything newer.
 12. **The domain rule asked about inputs and had nothing to say about answers that are not
     unique.** Widening `DOMAIN` from 19 predicates to 36 (each clause transcribed from a prompt
     and quoted in the table, `--check-domains` verifying all 36 against their own problems'
     shipped asserts) made the next gap visible: for eight problems the prose says out loud that
     several outputs are valid — `bipartition_coloring` "any valid coloring is accepted",
     `lcs_string` and `eulerian_trail` and `knapsack_reconstruct` "ANY one is accepted",
     `course_order` "return ANY valid study order", `anagrams` "groups may be in any order",
     `palindrome_sub` "returning **any** longest contiguous palindromic substring",
     `directed_euler_walk` "Return any list of vertices". An assert pinning the reference's pick
     there fails a correct program that chose differently, which is the same arbitrariness as the
     ordering-only mutants the audit already drops — except the ordering check cannot see it,
     because `bipartition(2, [])` answering `[1, 1]` instead of `[0, 0]` is not a permutation of
     anything. So `ANY_GOLD` is a second veto in `gold_policy()`, applied in the audit and again
     in the emitter, and every entry quotes its prompt with `check_any_gold()` refusing to run when
     the quote is gone: a veto list is an excuse to skip sharpening unless it is nailed to the text
     that earned it. `min_join_cost`, `glob_full_match` and `min_swaps_to_sorted` also say "any" —
     about inputs, or about which two lengths you happen to pick — and their answers are unique, so
     they are not in the list. **The right sharpening for those eight is a verifier, not gold**, so
     assert that the returned coloring *is* a valid 2-colouring, that the returned trail *does*
     traverse every edge once — built next, and see 13.
 13. **Six of those eight problems already knew how to test themselves, and the instrument was not
     looking.** Their shipped `tests` define a checker and call it: `check(col, n, edges)` in
     `bipartition_coloring`, `check(order, n, prereqs)` in `course_order`,
     `check(path, edges)` built on `Counter(zip(path, path[1:]))` in `eulerian_trail`,
     `valid_euler_walk(walk, n, edges)` in `directed_euler_walk`, `is_sub(s, t)` in `lcs_string`,
     `check(res, w, v, cap, best)` in `knapsack_reconstruct`. `CHECKERS` in `author_problems.py`
     names the helpers that exist rather than inventing new ones — the same discipline as `DOMAIN`,
     where the contract is transcribed from the problem and never authored from the reference — and
     `check_checkers()` stops if a helper or a prompt quote has moved, because an unverified
     "verifier" table is a laundering route for exactly the unfair assert item 12 exists to block.
     Three findings came out of wiring it:

     - **The audit was probing only the easy half of a checker-shaped problem.** `cases_from()`
       harvested probes from lines beginning with `assert`, but a checker call has no `assert` in
       front of it (`check(bipartition(4, e1), 4, e1)`) and a graph written once as
       `e1 = [[0, 1], [1, 2]]` is invisible to a literal-only reader. `eulerian_trail` yielded
       three probes and **all three were impossible-graph cases** — the half where the prompt pins
       the answer to `[]` — so its sharpness had never been tested on the half that has to find a
       trail. Now the whole block is walked, module-level literal assignments resolve in source
       order, and calls inside `try:` are excluded because their contract is "this raises", not an
       output: 570 shipped cases, up from 526. The same split had already hit `check_domains()`
       seven times in one sitting; a name-keyed or line-keyed reader keeps losing the same half.
     - **Four problems had never been measured at all.** `anagrams`, `deduplicate_stable`,
       `normalize_identifier` and `retry_decorator` generate **zero mutants** under operator-swap
       mutation: a body of dict comprehensions and string joins contains no comparison, no
       arithmetic and no number, so there is nothing to perturb, and they had been reported as
       sharp through three audits. A statement-deletion operator ("forget the dedupe line, forget
       the sort") now reaches them, and `--suite-audit` prints `untested_no_mutants` separately
       from `tested` — the lesson generalises to *any* metric whose denominator is computed rather
       than counted, and "audited" is not the same word as "measured".
     - **Half of an ambiguous problem is still pinnable.** The prompts pin their *no-solution*
       answer uniquely — "If it is not bipartite (including any self-loop) return None", "Return []
       if no such trail exists", "If there is none, return ''" — so `is None` / `== []` is fair on
       that half and `== [0, 1, 0]` is not. `verify_kind()` makes that split explicit, and
       `anagrams` opts out of equality altogether in favour of comparing canonical forms
       (`sorted(sorted(w) for w in groups)`), which is the one thing "any order" makes well defined.
       The optimum of `knapsack_reconstruct` is unique even though the witness is not, so `best`
       is fair to pin through the problem's own `check(...)`.
     - **A sliced-out checker is blind.** `--check-refs` now demands that each reference satisfy its
       own problem's notion of a legal answer on every case that problem ships, in the exact form
       the emitter would write. It caught a bug on its first run: slicing `eulerian_trail`'s
       checker out of its tests without `from collections import Counter` gave `RUNTIME_ERROR
       NameError` against a reference that passes its own suite — the signature of a verification
       that fails for a reason unrelated to the answer. The prelude now carries the tests' own
       imports.

     The reclassification this produces — divergences that the problem's own checker accepts are
     **correct alternative answers**, not holes — is reported as `alt` per problem and never counted
     as suite weakness. Measured over the exhaustive audit (`reports/suite-sharpness-v5.json`):
     **10 divergences over 4 problems were legal alternatives** — `eulerian_trail` 4, `lcs_string` 3,
     `palindrome_sub` 2, `bipartition_coloring` 1. They had been counted as holes. The same audit
     still finds 4 genuine in-domain holes in `lcs_string`, so `alt` is a per-problem verdict reached
     by running the problem's own checker, not a category excuse that makes weakness disappear.

 14. **The zero-training lever had a broken feedback channel, found before it ran.** The repair
     experiment (`repair_eval.py`: run the answer, show the model what failed, ask again) splits each
     problem's asserts once into a public half for feedback and a private half for scoring. It sliced
     statements with `ast.get_source_segment()`, which reports a `FunctionDef` from its `def` line
     because `decorator_list` is a separate field — so **every decorator in a test block vanished
     from both halves**. `retry_decorator`'s public half called the unwrapped `flaky()` and reported
     `RUNTIME_ERROR ValueError nope` to the model as though *its* code had failed a check, while the
     private half demanded two calls from a function that could no longer be retried. Both halves
     compile, so the old self-test saw nothing: a check that only parses cannot find a bug that only
     runs. The rule now enforced at startup — before a single request is sent — is that **the
     reference must pass the public half of every problem on its own terms** (2.3 s for all 104),
     with un-pre-flightable problems listed rather than counted as checked.

 15. **Execute-and-repair converted nothing, and the denominator is the finding.** Run on the
     champion at greedy, 2 rounds (`results/r3e-fix-*-20261128-184235.json`). Its `-first` file
     reproduced the plain greedy run **104/104** — a clean cross-check that the Zig engine path and
     this runner agree with `run_eval` — and then 10 repair turns across the 13 misses converted
     **zero** of them. The breakdown matters more than the null:

     Each miss is classified by what the harness actually returned, not by how it feels (`detail ==
     "ALL_OK"` means the visible half passed, so the loop never ran):

     | | n | problems | what it means |
     |---|---|---|---|
     | failed a PUBLIC assert, so honest feedback existed | **6** | `lis_reconstruct` (2 turns), `parse_kv_escaped` (2), `count_domino_tilings` (2), `shortest_threshold_slice` (1), `repeating_decimal` (1), `directed_euler_walk` (1) | the lever had a real chance here and took none of it |
     | passed every assert the model was allowed to see | **7** | `roman`, `weighted_interval_schedule`, `render_escaped_template`, `expand_counted_pattern`, `smallest_fixed_digit_sum`, `minimum_max_lateness` (0 turns each), `decode_nested_repeat` (1) | unreachable by feedback at any temperature: the by-index split put the discriminating assert in the private half |

     `decode_nested_repeat` sits in that second group and shows what "got feedback" buys at temp 0 —
     one turn took it from `RUNTIME_ERROR ValueError Unmatched ]` to passing every *visible* assert
     while still failing the hidden one. Reporting 0 of 13 would have implied a tested, dead lever;
     the honest statement is **0 of 6 tested, 7 unreachable**.

     Item 19 costs this table one more point: `render_escaped_template`'s miss was never measured on a
     fair problem, and it is not really "unreachable by feedback" — it was unreachable by the prompt,
     since the character the tests needed appeared nowhere in the prose. Dropping it, the run tested
     **6 of 12** fixable-looking misses and converted none. `repair_eval.py` now records `full_detail`
     (why the private half failed — the model never sees it), a per-problem `feedback` flag, and the
     repair turns' completion tokens, and prints that split, because "0 conversions" and "0 of 6
     fixable" are different experiments wearing the same number. The remaining inference-time lever is
     **best-of-n ranked by the executor**, which does not need anything shown to the model.

 16. **Mutation has to be exhaustive, and the suite is softer than the sampled report said.**
     `mutants()` drew `spots[:cap]` **after** a shuffle, so the mutant set a problem was judged on
     depended on what the operator list happened to contain: adding statement deletion re-drew every
     sample. Three problems appeared to get *sharper* between audits with nothing but the sample
     changing — `next_perm` has 43 spots against a cap of 40, so one spot simply was not tried. With
     `--mutants 0` (now the default: every spot, 3,838 across 101 references, ~20 min) those three
     came back exactly to their v4 numbers and **13 problems got softer, none harder**:

     | sharpness claim | v4 (capped at 40) | v5 (all 3,838 mutants) |
     |---|---|---|
     | problems accepting a program proven wrong by its own reference | 26 of 101 | **35 of 101** |
     | …on inputs the prompt actually declares | 23 divergences / 11 problems | **46 / 22 problems** |
     | problems never mutated at all ("audited" with no evidence) | 4 | **0** |

     A sampled denominator that shrinks while the report keeps its confident shape is the same
     failure as the id-keyed reference lookup, one level down. `--mutants` named now prints
     `[SAMPLED k/m mutants]` per problem and names the sampled problems in the summary; the JSON
     stores `exhaustive`, `mutants_total`, `mutants_run`.

 17. **A held-out PASS is weaker evidence than a suite PASS.** Exhaustive mutation put
     `histogram` (1), `canonical_fraction` (1) and `parse_kv_escaped` (2) on the list of problems that
     accept a program proven wrong by their own reference on prompt-declared inputs — **3 of the 12
     frozen held-out problems**. They stay soft on purpose: held-out ids are never sharpened, which
     is what keeps the instrument from moving mid-experiment. The consequence is asymmetric and every
     "held-out 10/12" above inherits it: the sharpening layer is allowed to close holes on the
     92-problem half and forbidden from closing them on the 12-problem half that decides whether
     training helped. It also changes how the grown holdout must be chosen — selection should prefer
     problems whose sharpness is *proven*, because the holdout's only job is to measure honestly.

 18. **An outside suite needs an adapter, and the adapter can be the bug.** HumanEval+ stores its
     answer as an **indented body** to be appended to the signature in `prompt`; feeding
     `canonical_solution` alone gave `SYNTAX_ERROR unexpected indent (sol.py, line 2)` on 128 of 164
     problems — a score of ~0 that is entirely the harness. MBPP+ has no `def check(candidate)` at
     all: its block calls the function by name over adversarial inputs, and its original asserts live
     *outside* the block, so the honest program is block + `test_list`. Both were caught by
     `external_eval.py --check`, which demands every reference answer pass its own tests **in our
     sandbox** before a model is contacted, and the two problems whose reference genuinely disagrees
     with its own tests are dropped from the denominator and named — not counted as model failures:
     `HumanEval/32 find_zero`, `mbpp-590 polar_rect`. The rlimits were measured the same way
     (`cpu=20s as=4GiB`; the internal 8 s ceiling kills `HumanEval-139` at 9.5 s and `mbpp-599` at
     11.6 s on their own correct answers), and the pre-flight verdict is cached keyed by pack bytes +
     rlimits + interpreter + adapter checksum, so the second arm does not spend 5 GPU-idle minutes
     re-running it.

 19. **One problem in the instrument asked for a character it never named.** For its whole life,
     `render_escaped_template`'s prompt has read:

     > A backslash-like escape character `''` escapes the next single character literally (so `''`
     > yields one `''`, `'{'` yields `'{'`).

     An escaping pass during authoring ate the character, four times over. The reference and the
     shipped tests use `~`, and exactly one test depends on it — `render("abc~", {})` must raise
     `ValueError`. Measured directly: one and the same correct program, differing only in which
     character it treats as the escape, gives

     | escape character | verdict |
     |---|---|
     | `~` | **PASS** |
     | `\` (the natural reading of "backslash-like") | ASSERT_FAIL at `assert r == "err"` |
     | `^` | ASSERT_FAIL |
     | `` ` `` | ASSERT_FAIL |

     So the problem has been scoring a one-in-ninety guess since it was written. That is why the
     donor failed it three times, why both arms failed it, why the untrained control came back
     `IMPORT_ERROR` on it — and why nobody noticed: `validate_problems.py`, `--check-refs`,
     `--check-domains` and the mutation audit all check **code against tests**, and the code passes
     the tests. Nothing in the stack read the prose for whether it said enough to write the code.
     `''` is also exactly what the legitimate uses look like — three other problems say "empty input
     returns `''`" and mean the empty string — so the fix had to distinguish the two.

     Four locks, because "read the prompt" is not a check:

     - `run_eval.prompt_holes()` flags an empty character literal sitting next to a word that only
       makes sense beside a *character* (`escape`, `yields`, `last character`, `separator`, …), and
       flags any unattested surplus. `EMPTY_LITERAL_OK` attests the three legitimate uses with their
       reason, so a new prompt cannot ship one until a human says which kind it is.
     - `check_suite` refuses to score on such a prompt — the run stops before the GPU is touched,
       instead of recording 103 guesses and one lottery.
     - `validate_problems.py` runs it over **all 104** prompts (it used to check tier-2+ only), and
       `author_problems.audit_one` refuses a candidate that carries one.
     - `test_prompt_holes.py` spells the historical sentence out in the test body, so the test fails
       if the *detector* rots, which is the failure mode that let the defect walk through every
       validator it was walked through.

     The repair is prompt-only — tests and reference untouched, so nothing about scoring moved:
     the prompt now says the escape character is `~` and states `~~` → `~` and `~{` → `{`, which is
     what the reference does. A solution written from the fixed prompt passes.

     The second half of the fix is that **a prompt edit was invisible to the fingerprints.** The
     layer hash covers only the asserts the harness *adds*, so this change would have let
     `scoreboard.py` pair a run scored on the fair problem with a run scored on the lottery and
     print a McNemar p-value for it. Runs now also record `suite_sha`, a hash of every prompt and
     test block (`prompts[d7fac3d40a32]` for the repaired 104), the scoreboard refuses when either
     hash differs and treats *unrecorded* as its own value, and `engine_eval.sh` — which had no gate
     at all, only a line printed into a log nobody opens — now reads the artifact it just produced
     and parks a mismatch in `results-rejected/`. Consequence, stated plainly: the 85-vs-91 pair is
     now `prompts[none-recorded]`, will not pair with anything new, and both arms need re-baselining
     before any internal number is compared again. One point of that difference was being decided by
     a coin flip.

 20. **The sharpness audit read a crashed case-run as a hole in the suite — and a dead reference run
     as a PASS.** `run_cases` walks the reference or a mutant over every probe in one subprocess
     under a 5 s CPU and 1 GiB rlimit, tighter than the eval harness's 8 s / 2 GiB. When that process
     dies it returns a *one-element* list, and `mutate_verdict` scanned it as per-case data: `res[0]`
     is a crash, `gold[0]` is an answer, so it reported "this mutant disagrees with the reference at
     probe 0" — and probe 0 is always one of the problem's own shipped cases. Two errors, in
     opposite directions, from one missing length check:

     | what happened | what it was reported as |
     |---|---|
     | the case runner died on a mutant | `genuine`: the suite ACCEPTS a proven-wrong program, `genuine_in_domain` too, plus a proposed assert **restating a test the problem already ships** |
     | the case runner died on the **reference** | `zip(probes, gold)` yields nothing → every mutant `equiv` → the problem reported **SHARP on zero evidence** |

     The emitter's new AST-based duplicate check is what exposed it: `grid_wall_escape`'s proposed
     assert came back "already shipped by the problem itself", and chasing that led to a mutant whose
     only divergence was a runner death. Both directions are fixed by naming the outcome
     (`NO_EVIDENCE`) and honouring it: such a mutant is `unverifiable` — neither killed nor a hole,
     counted and printed — and a reference that cannot be walked case by case is a third state,
     `untestable`, reported as neither sharp nor weak (`dead` no longer swallows it). The verifier
     pre-flight in `--check-refs` likewise refuses instead of `continue`ing past a failed
     measurement. `grid_wall_escape` goes from `genuine 3` to `genuine 2, unverifiable 1`, and its
     proposals no longer contain a restatement.

     Consequence: **every `genuine` count in `suite-sharpness-v5.json` is contaminated** by however
     many runner deaths each problem had, which is exactly what a v6 exhaustive audit has to measure.
     The layer cut must come from v6, not v5 — otherwise the sharpening asserts are being authored
     against holes that were never holes.

 21. **The gain so far is mostly the model shipping a program inside the token budget, and the
     harness was counting truncation as a syntax error.** Two things met in the same place.

     The measurement: on both external packs, conditioning on "both arms emitted a program" removes
     the effect and points the other way.

     | suite (greedy, same SYSTEM, same extractor, executed tests) | headline | both emitted code |
     |---|---|---|
     | HumanEval+ (163 usable) | ctl **139** vs r3e **146**, +7, p = 0.210 | 139/147 (94.6%) vs 136/147 (92.5%), **−3**, p = 0.581 |
     | MBPP+ (377 usable) | ctl **289** vs r3e **298**, +9, p = 0.200 | 289/345 (83.8%) vs 287/345 (83.2%), **−2**, p = 0.851 |
     | internal 104 (`ctl-sharp4` vs `r3e-sharp4`) | 85 vs 91, +6, **p = 0.180** | — |

     The base model produced **no extractable program on 16 of 163 and 32 of 377**; the LoRA on
     **0**. Of the items the base shipped nothing on, the LoRA shipped code *that passed* on 10 and
     11 respectively — so part of the external gap is output format, and the rest is inside noise:
     nothing here is significant in either direction at n ≈ 150–380 with these discordant counts.
     The internal headline pair was never significant either (10 vs 4 discordant, p = 0.18), so the
     honest summary of every "the LoRA gained N points" line above this one is that the greedy
     single-sample effect is not separable from noise; the reliability result in item 4 (16 vs 6,
     p = 0.052) is the only near-significant thing this project has measured.

     Why the base ships nothing extractable: it rambles into the cap. `ctl-sharp4` averaged 872
     completion tokens with **27/104 at the 1400 cap**; r3e averaged 200 with **0 at cap**. And 6
     of the control's failures were `SYNTAX_ERROR invalid syntax (sol.py, line 1)` on code whose
     first line was literally the characters ```python. Mechanism: `CODE_RE` requires a closing
     fence, so a completion cut off mid-program matched nothing and `extract_code` fell through to
     returning the **raw reply**, fence and prose included. Every truncation was therefore recorded
     as "the model wrote invalid Python". `ctl-eng-t3` shows the same shape at scale: 82 at-cap,
     24 SYNTAX, 22 NO_CODE of 312.

     Five fixes, each of which changes what a score means, hence all fingerprinted:

     - `extract_code` now recognises an **open** fence and returns the body after it. A truncated
      program is scored on its merits instead of on the fence characters — which can only ever be
      fairer to the arm that truncates, so this is a harness change and not a fix that may be
      applied silently underneath existing baselines.
     - `fence_state()` returns `empty`/`open`/`closed`/`bare` from the text itself, and a failed item
      whose fence is open (or whose `finish_reason == "length"`) is relabelled **TRUNCATED**. No
      score moves — `ok` is False either way — but the run stops claiming the model wrote invalid
      code when the budget ran out.
     - `harness_identity()` is the **third** instrument fingerprint (`sha256` = added asserts,
      `suite_sha` = prompts, `hx` = harness), hashed from the ASTs of
      `answer`/`fence_state`/`extract_code`/`run_tests` with docstrings stripped, so a comment fix
      does not trip it and a behaviour fix does. `scoreboard.py` refuses across any of the three;
      `merge_eval.py`, the one place two runs get unioned without passing the scoreboard, checks
      them itself (exit 3; `--allow-mixed` stamps the output `MIXED`); `external_scoreboard.py`
      gates on `harness` as well and prints a caveat for pairs that predate the fix. Current value:
      **`hx 18741004fd78`**, and `test_harness_extract.py` (24 checks) pins the extractor's
      behaviour, the envelope reading, the docstring-exclusion property and the merge refusal.
     - `run_eval.answer()` is now the only place a completion envelope is read, and the readers
      (`external_eval`, `repair_eval`, `mutate_harvest`, `author_problems`, `fix_indent`,
      `kimi_batch_request`) go through it. `external_eval.py` and `repair_eval.py` had indexed
      `["choices"][0]` and then asked the **choice** for `usage`, which is a sibling of `choices`:
      every artifact they wrote recorded `completion_tokens: 0`, so item 15's sentence about
      repair-turn tokens was measuring a constant. Checked against the wire rather than assumed — a
      live request returned `finish_reason: "length"` with `completion_tokens` equal to
      `max_tokens`, and `usage` beside `choices` — so `finish_reason` is usable here; the fence
      check stays because old artifacts and any other server are reasons to read truncation off the
      text too.
     - training data can no longer be poisoned by the same bug: `run_eval`'s harvest and
      `mutate_harvest`'s harvest skip a sample whose fence is open or whose finish is `length`, and
      `mutate_harvest` now counts those in the denominator (they were dropped before `sampled += 1`,
      which inflated a variant's pass rate and hid why a sample was unusable). `compare.py` prints
      `tok/q` as `n/r` when the runner never recorded tokens, instead of 0.

     The literature has this failure mode, and one project shipped it: LiveCodeBench's 2025 bug fix
     (blog.collinear.ai/p/lcb-bug-fixes) documents `--stop "###"` truncating Qwen3 before its code
     so "the whole code block is discarded and the response is marked wrong", worth ~50% of score,
     fixed in PRs #117/#118. `evalplus.sanitize` exists precisely because regex-on-backticks is not
     extraction (tree-sitter longest syntactically-valid span, `syncheck` to print what failed), and
     evalplus writes `.raw.jsonl` beside the sanitized answer so the extraction step is auditable —
     ours is now, through `fence` + `finish_reason`. For length-versus-capability: length-controlled
     AlpacaEval (COLM 2024, arXiv:2404.04475) and Chatbot Arena's length-controlled Elo exist
     because verbosity alone reorders leaderboards; *s1*'s "budget forcing" (arXiv:2501.19393) and
     its critique *It's Not That Simple* (arXiv:2507.14419) show apparent test-time scaling that is
     really a max-length effect; the overthinking/verbosity line (arXiv:2503.16419, 2412.21187,
     2407.19825) measures conciseness at maintained accuracy. Tooling defaults for reference:
     bigcode `max_length_generation` 512 (1024 for MBPP), lm-eval `humaneval.yaml`
     `max_gen_toks: 1024` **plus** an `until` stop list. **Not found:** any of the four main
     harnesses stating in prose that a length-truncated completion is scored as a failure — the
     mitigation is implicit in stop sequences, which our harness does not use (we ask for a closed
     fence and then check it). Our 1400 cap exceeds all four defaults and the LoRA never approaches
     it, so this is not a story about a cap that is too small: it is a story about one arm needing a
     large cap and the other not, and that being read as a capability difference.

     Owed before any number above this line is quoted again: the decisive control — **both arms at
     `max_tokens` 4096**, repaired prompts, `hx 18741004fd78` — because if the control closes the
     gap when it is not being cut off, the internal gain is budget and format, and that is what goes
     in the hub card; and the four external arms re-run under the fixed harness, since every
     external number on disk predates it and counts truncation as a wrong answer.

## Round 3 is published, privately



<https://huggingface.co/teejer/ling-3.2-air-coding-lora-r3> — private until we choose to
flip it: `python coding_eval/publish_adapter.py --round 3 --visibility public --confirm`.
It carries `adapters.safetensors` (hub LFS oid verified byte-identical to local sha256
`e4e752eb…030fae`), `adapter_config.json`, the card, and `eval/` with all four evidence
runs. The card is **generated from the result JSONs** and refuses to publish when an
evidence file is missing, so the numbers on the hub cannot drift from the runs behind them.
This also closes a real risk: `adapters/` is gitignored, so until now the champion existed
on exactly one NVMe.

## Immediate next steps

1. **Grow the holdout from 12 to ~40 before the next round**, authored permissively (GLM or
   Kimi, not consumer chat) through `author_problems.py --author` and past the audit gate.
   A 12-problem holdout cannot resolve the ±3-point effects we are making: McNemar on
   r3-vs-r4's 5 gains / 9 losses discordance is p ≈ 0.8. The exhaustive audit also accepts a
   program proven wrong by its own reference on **7 of the 12**, and on inputs the prompt
   actually declares on **3 of them** (`histogram`, `canonical_fraction`, `parse_kv_escaped`) —
   all deliberately left soft, because moving the frozen set mid-experiment destroys every
   comparison up to now. So the fix is new, *audited* problems, not repairs to the old ones, and
   the round after the holdout grows re-baselines both arms on it. **Selection rule, added
   because of item 17: prefer problems whose sharpness is proven** — no accepted wrong program on
   declared inputs — since the holdout's only job is to measure honestly and a soft held-out PASS
   is worth less than a sharp suite PASS. `./round5_mutate.sh holdout` stages candidates; they are
   reviewed by a human and never auto-promoted.
2. **Round 5 = the mutation experiment** (`./round5_mutate.sh author|harvest|train`), the
   only credible path past the teacher: the donor mutates each seed (boundary / scale /
   compose / paraphrase / generalize), the **student** answers 32 samples per variant, and
   only answers the executor accepts become data. Round 4 is why the roles are inverted — it
   added ~130 teacher solutions and bought nothing (p ≈ 0.8), because the donor was
   re-teaching what the student already passed. Seeds are the 5 robust fails plus the 2
   knife-edge ids, with 4 robust passes riding along as anti-drift replay (round 3 lost 6
   problems at temp 0.3). The one question is whether training on variants makes the
   **original** problem pass; the gate between authoring and harvesting is manual on purpose,
   because a weak variant manufactures wrong labels silently.
3. **Inference-time scaffolding: best-of-n ranked by the executor.** The other half of this idea
   is done and measured, and it did not work — execute-and-repair converted **0 of 7** fixable
   misses on the champion (item 15), and 6 more were unreachable at any temperature because the
   model already passed every assert it is allowed to see. So the lever that remains is sampling,
   not feedback: n samples per problem at temperature > 0, and let the suite's own tests pick. That
   is pass@n, a different and honest number from pass@1, and the 17 borderline problems from the
   robustness run are exactly where it should show up. Report it as best-of-n with n stated — never
   mixed into the greedy scoreboard.
4. **External transfer check — MEASURED, and the answer is "format, not coding"**
   (`coding_eval/external_eval.py`, packs and rules in `coding_eval/external/PROVENANCE.md`).
   HumanEval+ (163 usable) and MBPP+ (377 usable), execution-verified and written by other people,
   both arms greedy through the same engine path, same `SYSTEM` prompt, same extraction, same
   subprocess harness; `HumanEval/32 find_zero` and `mbpp-590 polar_rect` dropped from both
   denominators by pre-flight. Headline: +7 (p = 0.21) and +9 (p = 0.20). Conditioned on both arms
   emitting a program: **−3 (p = 0.58)** and **−2 (p = 0.85)**, with the base shipping no
   extractable program on 16 and 32 items and the LoRA on none. Item 21 has the mechanism —
   truncation at the 1400 cap, plus an extractor that scored an unclosed fence as a syntax error in
   the model's own code. Two things follow, and both are work rather than prose. (a) Both arms must
   be re-baselined under `hx 18741004fd78`, internally and at the same `max_tokens` 4096, which is
   the experiment that says how much of every internal gain was budget. (b) All four external arms
   have to be re-run under the fixed harness before the hub card or any quote-grade sentence uses
   them; `external_scoreboard.py` prints that caveat over the artifacts on disk by design.
   Repo-level tasks remain the better instrument, and this is not that.
5. **Re-publish the adapter card with the suite fingerprint.** The hub card says 92/104, which
   was true under the pre-sharpening tests and will not reproduce: the layer has been regenerated
   twice since (`cc0c478129d0`, then `a2b9c4267029`). The result JSONs carry `sharpening`, so the
   card should quote the fingerprint and the score measured **under it** — a number without its
   suite is not reproducible, which is the whole finding of this section.
6. **Write the remaining input domains, and make authoring produce them.** Half done: `DOMAIN`
   went 19 → **41 predicates** (each clause quoted from its prompt, every one checked by
   `--check-domains` against the problem's own shipped asserts) and the reference lookup now reaches
   **101 of 104** (it reported 70), so
   `--suite-audit` covers nearly the whole suite and `--check-refs` proves the assembly before it
   runs. Still open: **65 audited problems have no written input contract**, so a hole in one of
   them can be flagged but never closed; and `lru`, `min_stack`, `running_median` are class-shaped,
   which the probe model (`f(*args)`) cannot exercise at all — one of them is inside the frozen
   twelve, so the sharpness of `running_median` is *unknown*, not good. Closing that means letting a
   probe be a method sequence (`add(1); add(2); median()`) instead of a call. Concretely next: have
   `--author` ship a `domain` predicate with each candidate, so a round-5 problem arrives
   sharpenable rather than generating a review flag nobody can adjudicate afterwards.
7. **Sharpen the eight `ANY_GOLD` problems with verifiers, not gold — machinery built, layer cut
   pending.** `CHECKERS` in `author_problems.py` now names each problem's *own* checker helper
   (`check(res, w, v, cap, best)`, `valid_euler_walk(walk, n, edges)`, `Counter(zip(path, path[1:]))`)
   sliced from its shipped tests by `ast` — never invented — and `--check-refs` demands every
   reference satisfy its own notion of legality on every case it ships. A divergent mutant that
   satisfies the checker is an `alt`, a legal alternative, and no longer a hole. For `bipartition_coloring`,
   `lcs_string`, `eulerian_trail`, `directed_euler_walk`, `knapsack_reconstruct`, `course_order`,
   `anagrams`, `palindrome_sub` the prose accepts several answers, so equality against one reference
   is structurally unfair (item 12) — and on those items a PASS today means "matched *an* answer",
   not "was right". Each needs a ~10-line checker (`valid_coloring(c, n, edges)`,
   `is_trail(result, edges)`, `len(result) == len(lcs_of(a, b))`); the audit's mutants then have to
   **fail the checker** rather than differ from a reference, and `run_eval` runs the checker in place
   of the assert. That converts eight soft items into real ones without inventing a canonical
   answer, and it is the last structural change the instrument needs before round 5.
8. **Standing queue**: best-of-n ranked by the executor; retire the `-r1` adapter; re-run the
   Qwen control on the engine path so the teacher/student rows are comparable; and the transfer
   to archpro that is still owed (`scp` to that host drops the connection even though `ssh`
   works, so `MORNING_REPORT.md`'s `scp coding_eval/*.md archpro:~/` has not landed).
