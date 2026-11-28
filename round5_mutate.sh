#!/usr/bin/env bash
# Round 5 as an experiment about transfer, not a hunch about more data.
#
# Round 4 bought ~130 teacher solutions and gained nothing (McNemar p=0.8): the donor was
# teaching problems the student already passed. So invert who does the work — the teacher
# authors VARIANTS (cheap for it, expensive for us), the STUDENT answers them, and we keep
# only answers the executor accepts. Then the only question that matters:
#
#     does training on variants make the ORIGINAL problem pass?
#
# Phases are separate commands on purpose: the gate between "teacher spoke" and "student
# generates training data" is the one that stops a weak variant from manufacturing wrong
# labels. This script runs author -> gate and STOPS, so the gated set is reviewable before
# student GPU hours go into it.
#
#   ./round5_mutate.sh author     # teacher variants + gate (waits for the GPU to be free)
#   ./round5_mutate.sh harvest    # student samples, keeps executor-passing traces
#   ./round5_mutate.sh train      # prepare -> mlx_lm.lora -> fuse -> eval ORIGINAL ids
#   ./round5_mutate.sh holdout    # teacher authors NEW held-out problems, gated, unpromoted
#   ./round5_mutate.sh donor-sharp  # re-score the donor on the sharpened problems only
set -uo pipefail

cd "$(dirname "$0")"
PY=.venv/bin/python
TEACHER=http://127.0.0.1:11234
STUDENT=http://127.0.0.1:11250
VAR=variants/round5.json
GATED=variants/round5-gated.json
LOG=/private/tmp/opencode/round5.log

# Seeds. The 5 problems that fail under sampling as well as greedy are the only real
# capability targets; the knife-edge pair is included because it flips with the serving
# path, and four robust passes ride along as anti-drift replay — a round that only trains
# on hard problems tends to lose the easy ones, and we have already lost 6 that way.
FAILS="render_escaped_template,decode_nested_repeat,shortest_threshold_slice,directed_euler_walk,expand_counted_pattern"
KNIFE="roman,solve_linear_congruence"
REPLAY="normalize_identifier,min_swaps_to_sorted,balanced_code,interval_overlap_count"
SEEDS="$FAILS,$KNIFE,$REPLAY"
TARGETS="$FAILS,$KNIFE"

wait_free() {           # never contend with an eval: it would move the number we measure
  while pgrep -f "run_eval.py" >/dev/null; do sleep 30; done
}

case "${1:-author}" in
author)
  wait_free
  echo "== phase 1: teacher authors variants ($(date)) ==" | tee -a "$LOG"
  curl -s -m 5 "$TEACHER/v1/models" >/dev/null || { echo "teacher server down"; exit 1; }
  # mlx-serve discovers models at startup and loads on request; the first call pays the load
  "$PY" coding_eval/mutate_harvest.py --author --ids "$SEEDS" --variants 10 \
      --base-url "$TEACHER" --out "$VAR" 2>&1 | tee -a "$LOG"
  [ -s "$VAR" ] || { echo "STOP: teacher produced no variant file ($VAR)"; exit 1; }
  echo "== phase 2: gate (a variant that passes wrong code manufactures wrong labels) ==" | tee -a "$LOG"
  "$PY" coding_eval/mutate_harvest.py --audit "$VAR" --out "$GATED" 2>&1 | tee -a "$LOG"
  echo "== STOPPED here on purpose. Review $GATED, then: ./round5_mutate.sh harvest ==" | tee -a "$LOG"
  ;;

holdout)
  # The 12-problem holdout cannot resolve a ±3-point round, and the audit found holes in 7
  # of the 12 that we refuse to repair (the frozen set must not move). So: more problems,
  # authored permissively, past the same gate, and NEVER promoted until a human reads them.
  wait_free
  echo "== holdout growth: teacher authors, gate filters ($(date)) ==" | tee -a "$LOG"
  "$PY" coding_eval/author_problems.py --author --n 12 --tier 3 --rounds 3 \
      --purpose holdout --max-tokens 16000 --base-url "$TEACHER" \
      --out candidates-holdout-raw.json 2>&1 | tee -a "$LOG"
  [ -s candidates-holdout-raw.json ] || { echo "STOP: nothing authored"; exit 1; }
  "$PY" coding_eval/author_problems.py --audit candidates-holdout-raw.json \
      --min-tests 6 --max-genuine 0 --out candidates-holdout-clean.json 2>&1 | tee -a "$LOG"
  echo "== reviewed survivors only: python coding_eval/intake.py candidates-holdout-clean.json --promote" | tee -a "$LOG"
  ;;

donor-sharp)
  # The donor's 100/104 was scored under the soft suite too. Whatever gap remains to it is
  # the ceiling on what this student can be taught, so it has to be measured against the same
  # asserts the student now faces — otherwise "the donor is N ahead" mixes a capability gap
  # with holes the audit already closed. Only the sharpened problems need re-running: the
  # other 85 are unchanged by construction.
  wait_free
  IDS=$("$PY" -c "import sys; sys.path.insert(0,'coding_eval')
from tests_extra import EXTRA; print(','.join(sorted(EXTRA)))")
  echo "== donor re-scored on $(echo "$IDS" | tr ',' '\n' | wc -l | tr -d ' ') sharpened problems ($(date)) ==" | tee -a "$LOG"
  "$PY" coding_eval/run_eval.py --base-url "$TEACHER" --expect GLM --only "$IDS" \
      --max-tokens 40960 2>&1 | tail -25 | tee -a "$LOG"
  ;;

harvest)
  wait_free
  echo "== phase 3: student samples, executor keeps only correct traces ($(date)) ==" | tee -a "$LOG"
  "$PY" coding_eval/mutate_harvest.py --harvest "$GATED" --base-url "$STUDENT" \
      --samples 32 --max-per-variant 4 2>&1 | tee -a "$LOG"
  ;;

train)
  echo "== phase 4: train (capacity frozen: rank 8, scale 20, lr 5e-5, 250 iters) ==" | tee -a "$LOG"
  NEW=$(ls -t coding_eval/harvest/*-mut-*.jsonl | head -1)
  echo "   traces: $NEW" | tee -a "$LOG"
  "$PY" coding_eval/prepare_round1_data.py adapters/round5-data "$NEW" \
      coding_eval/harvest/Ling-3.2-air-MLX-mixed-4-8bit-20261128-001545.jsonl 2>&1 | tee -a "$LOG"
  "$PY" -m mlx_lm.lora --model Ling-3.2-air-MLX-mixed-4-8bit --train --adapter-path adapters/round5 \
      --data adapters/round5-data --iters 250 --batch-size 1 --num-layers 16 \
      --learning-rate 5e-5 --rank 8 --lora-scale 20 --steps-per-eval 100 --val-batches 30 \
      2>&1 | tee -a "$LOG"
  echo "== fuse + eval the ORIGINAL ids: transfer is the whole point ==" | tee -a "$LOG"
  ./fuse_engine.sh adapters/round5 Ling-3.2-air-MLX-mixed-4-8bit-r5 2>&1 | tee -a "$LOG"
  ./engine_eval.sh Ling-3.2-air-MLX-mixed-4-8bit-r5 r5 --only "$TARGETS" 2>&1 | tee -a "$LOG"
  ./engine_eval.sh Ling-3.2-air-MLX-mixed-4-8bit-r5 r5-full 2>&1 | tee -a "$LOG"
  ;;
esac
