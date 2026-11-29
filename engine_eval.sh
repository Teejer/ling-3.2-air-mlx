#!/bin/bash
# Eval a pack through the FAST Zig engine, with the run parameters passed through.
# fuse_engine.sh does fuse+serve+eval; this is the serve+eval half for a pack that
# already exists (a fused LoRA, or the untouched base pack as a control).
#
# Usage: ./engine_eval.sh PACK_DIR TAG [run_eval.py args...]
#   ./engine_eval.sh Ling-3.2-air-MLX-mixed-4-8bit-r3e r3e
#   ./engine_eval.sh Ling-3.2-air-MLX-mixed-4-8bit-r3e r3e-b4k --max-tokens 4096
#   RUNNER=coding_eval/repair_eval.py ./engine_eval.sh ... r3e-fix --tag r3e-fix
#       anything that speaks run_eval's --base-url/--expect CLI can be served here; the
#       retagging step is skipped for a runner that already names its own outputs, because
#       moving "the newest result file" would grab one of two and orphan the other.
#   ./engine_eval.sh Ling-3.2-air-MLX-mixed-4-8bit ctl-eng --temperature 0.3 --reps 3
#
# Results are retagged TAG-<stamp>.json so provenance survives (the server reports one
# shared model name for whatever is loaded).
set -uo pipefail
DEV_BIN=/Users/teejer/Documents/ai/inference/mlx-serve/zig-out/bin/mlx-serve
PORT=${PORT:-11250}
MDIR=/Volumes/NVME/models
cd /Volumes/NVME/ling-3.2-air
PACK=${1:?usage: engine_eval.sh PACK_DIR TAG [run_eval args]}
TAG=${2:?usage: engine_eval.sh PACK_DIR TAG [run_eval args]}
shift 2

pkill -f "serve --port $PORT" 2>/dev/null
pkill -f "mlx_lm.server.*$PORT" 2>/dev/null
sleep 3

# A cold mmap pack makes MLX/Zig die with a METAL GPU timeout on first touch.
cat "$PACK"/*.safetensors > /dev/null
ln -sfn "/Volumes/NVME/ling-3.2-air/$PACK" "$MDIR/$(basename "$PACK")"

LOG=coding_eval/eval-$TAG-server.log
nohup "$DEV_BIN" --model "$MDIR/$(basename "$PACK")" --serve --port $PORT --host 0.0.0.0 \
  --log-level info --model-dir "$MDIR" --timeout 1200 --metrics \
  --no-w8a8 --max-concurrent 4 --kv-quant 8 \
  --prefix-cache-entries 16 --prefix-cache-mem 32GB --os-reserve-gib 0 \
  >"$LOG" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null' EXIT
for _ in $(seq 1 900); do
  curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"loaded":true' && break
  sleep 2
done
curl -sf "http://127.0.0.1:$PORT/v1/models" | grep -q '"loaded":true' \
  || { echo "LOAD_FAIL"; tail -25 "$LOG"; exit 1; }

# What the instrument must look like for a number to be comparable with the ones already on the
# board. Two hashes, because the harness controls two things a score depends on: the sharpening
# asserts it ADDS, and the prompts and tests it ALREADY HAS. The second one exists because on
# 2026-11-28 `render_escaped_template`'s prompt lost its escape character (it read "escape
# character ''", while the reference and the tests use `~`), which made that problem a
# guess-one-ASCII-character lottery that every model failed — and the layer hash did not move, so
# nothing in the results said the problem had changed under them. A 15-minute GPU run on the wrong
# prompts is worse than no run: it looks like data.
#
# Set EXPECT_FINGERPRINT= / EXPECT_SUITE_SHA= to skip a check when you are deliberately cutting a
# new suite; the gate prints what it saw either way, and a rejected run is parked in
# results-rejected/ rather than left where the scoreboard would find it.
EXPECT_FINGERPRINT="${EXPECT_FINGERPRINT-a2b9c4267029}"
EXPECT_SUITE_SHA="${EXPECT_SUITE_SHA-d7fac3d40a32}"

RUNNER=${RUNNER:-coding_eval/run_eval.py}
BEFORE=$(ls coding_eval/results/*.json 2>/dev/null | sort)
".venv/bin/python" "$RUNNER" --base-url "http://127.0.0.1:$PORT" \
  --expect Ling "$@" > "coding_eval/eval-$TAG.log" 2>&1 \
  || { echo "EVAL_FAIL"; tail -10 "coding_eval/eval-$TAG.log"; exit 1; }

if [ "$RUNNER" = "coding_eval/run_eval.py" ]; then
  LAST=$(ls -t coding_eval/results/*.json | head -1)
  mv "$LAST" "coding_eval/results/$TAG-$(basename "$LAST" | grep -o '[0-9]\{8\}-[0-9]\{6\}').json"
  LAST="coding_eval/results/$TAG-$(basename "$LAST" | grep -o '[0-9]\{8\}-[0-9]\{6\}').json"
  # the gate reads the ARTIFACT, not the log: the log nobody opens cannot stop a bad number
  if ! .venv/bin/python - "$LAST" "$EXPECT_FINGERPRINT" "$EXPECT_SUITE_SHA" <<'PYCHECK'
import json, sys
path, want_layer, want_suite = sys.argv[1], sys.argv[2], sys.argv[3]
d = json.load(open(path))
sh = d.get("sharpening") or {}
got_layer, got_suite = sh.get("sha256") or "none", sh.get("suite_sha") or "none"
print(f"scored under layer[{got_layer}] prompts[{got_suite}]")
bad = []
if want_layer and got_layer != want_layer:
    bad.append(f"sharpening layer {got_layer}, expected {want_layer}")
if want_suite and got_suite != want_suite:
    bad.append(f"prompt set {got_suite}, expected {want_suite} (a problem's prompt or tests moved)")
if bad:
    print("SUITE GATE: " + "; ".join(bad), file=sys.stderr)
    sys.exit(1)
PYCHECK
  then
    mkdir -p coding_eval/results-rejected
    mv "$LAST" coding_eval/results-rejected/
    echo "SUITE GATE: $LAST parked in results-rejected/ — re-baseline both arms on one suite," >&2
    echo "           or pass EXPECT_FINGERPRINT= / EXPECT_SUITE_SHA= if this is a deliberate cut." >&2
    exit 6
  fi
  echo "ENGINE_EVAL_OK: $(tail -1 "coding_eval/eval-$TAG.log") -> $TAG"
else
  NEW=$(comm -13 <(echo "$BEFORE") <(ls coding_eval/results/*.json | sort))
  echo "ENGINE_EVAL_OK: runner=$RUNNER produced: $(echo "$NEW" | tr '\n' ' ')"
fi
