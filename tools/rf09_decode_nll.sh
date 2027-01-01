#!/usr/bin/env bash
# RF-09 decode-path quality run: speed A/B first, then controls and arms.
#
# This script is the later run. It loads the 34 GB Qwen4 model, so it needs the
# GPU to itself: every model call runs under flock (VEIN_GPU_LOCK, default
# /tmp/vein-gpu.lock) with a timeout. It never changes a default and never marks
# RF-09 accepted: it measures.
#
#   HOST=/path/to/blood-host tools/rf09_decode_nll.sh OUT_DIR SHARD1 SHARD2 TOKENS DFLASH N K [STRIDE]
#
# Order, and why:
#   1. Speed A/B, interleaved off/on/on/off, for dflash-gen and decode-gen.
#      RF-09 exists for decode speed; if neither shows a gain the run stops here
#      (exit 3) and the quality arms are never paid for.
#   2. Quality arms, written to OUT_DIR/<name> by "blood-host decode-nll":
#        base      no switches
#        base2     no switches, run again            (identical-run control)
#        plumb     VEIN_Q4_DENSE=1 VEIN_Q4_GROUPS=0  (switch on, nothing converted)
#        q4mask3   VEIN_Q4_DENSE=1                   (RF-09 default subset, mask 3)
#        q4all     VEIN_Q4_DENSE=1 VEIN_Q4_GROUPS=63 (known bad, all groups Q4_K)
#      Any arm that fails aborts the run before a single comparison is made.
#   3. Paired comparisons. The identical-run control must match byte for byte and
#      the plumbing control must match the baseline, or the run aborts: either
#      one moving means the harness, not the quantization, changed the numbers.
#
# Near-lossless arm: no switch in this build is near-lossless. VEIN_Q4_* is
# 4/6-bit weight quantization, VEIN_GDN_F16 moves the recurrent state to f16, and
# the 12-bit K/V rounding that established the KL noise floor in
# docs/roofline.md is not wired to a runtime switch. The floor this run can
# defend is the identical-run control plus the plumbing control.
#
# MAX_NLL_DELTA (default 0.01) is a CHOSEN TOLERANCE, not a measured floor:
# docs/roofline.md records +0.026 NLL for a 4-bit K/V grid, so a loose ceiling
# such as 0.05 would pass clear degradation. Override it deliberately.
#
# Env: HOST (required), GPU_TIMEOUT (s per model call, 1800), VEIN_GPU_LOCK,
# BLOCK (positions per block, 32; K must be at least 2 * BLOCK), DEPTH (7),
# MAX_NLL_DELTA (0.01), SPEED_ABORT (1: stop when no speed gain is measured),
# SPEED_K (tokens per speed run, default min(K, 512); decode-gen replays a graph,
# which needs N + SPEED_K <= 2048).
#
# Output: OUT_DIR/run.log (everything), OUT_DIR/pairs.txt (the verdicts),
# OUT_DIR/speed-<label>.log (one per speed run).
#
# Exit: 0 controls held and q4mask3 passed, 1 an arm, speed run or control failed,
# 2 usage, 3 no speed gain (ended early), 4 q4mask3 failed the gate, 5 the
# known-bad arm passed it, so the verdict is not trustworthy.
set -uo pipefail

GPU_TIMEOUT=${GPU_TIMEOUT:-1800}
LOCK=${VEIN_GPU_LOCK:-/tmp/vein-gpu.lock}
BLOCK=${BLOCK:-32}
DEPTH=${DEPTH:-7}
MAX_NLL_DELTA=${MAX_NLL_DELTA:-0.01}
SPEED_ABORT=${SPEED_ABORT:-1}

if [ "$#" -lt 7 ]; then
  sed -n '2,47p' "$0" >&2
  exit 2
fi
HOST=${HOST:?set HOST to the blood-host binary gufo_host/build.sh prints}
OUT=$1; SHARD1=$2; SHARD2=$3; TOKENS=$4; DFLASH=$5; N=$6; K=$7
STRIDE=${8:-16}
SPEED_K=${SPEED_K:-$((K < 512 ? K : 512))}
mkdir -p "$OUT"
LOG="$OUT/run.log"
PAIRS="$OUT/pairs.txt"
: >"$PAIRS"

say() { printf '%s\n' "$*" | tee -a "$LOG"; }

die() {
  say "STOP: $*"
  exit 1
}

if [ "$K" -lt "$((2 * BLOCK))" ]; then
  say "K=$K leaves fewer than two blocks of $BLOCK, so there is no standard"
  say "error to bound; rerun with a larger K or BLOCK <= $((K / 2))."
  exit 2
fi

if [ "$((N + SPEED_K))" -gt 2048 ]; then
  say "N=$N + SPEED_K=$SPEED_K exceeds the 2048-token decode-gen graph limit;"
  say "lower N or SPEED_K."
  exit 2
fi

# One model call under the shared GPU lock: gpu_run [ENV=VAL ...] -- COMMAND...
# "env" cannot run a shell function, so the command itself is built here.
gpu_run() {
  local envs=()
  while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do envs+=("$1"); shift; done
  [ "$#" -gt 0 ] && shift
  env ${envs[@]+"${envs[@]}"} flock -x "$LOCK" timeout "$GPU_TIMEOUT" "$@"
}

arm() { # arm NAME [ENV=VAL ...]
  local name=$1; shift
  say "== decode-nll $name ${*:-<no switches>}"
  if ! gpu_run "$@" -- "$HOST" decode-nll "$SHARD1" "$SHARD2" "$TOKENS" \
      "$N" "$K" "$STRIDE" "$OUT/$name" 2>&1 | tee -a "$LOG"; then
    die "arm '$name' failed; no comparison below would be valid."
  fi
  [ -f "$OUT/$name.nll.txt" ] || die "arm '$name' wrote no nll file."
}

speed() { # speed LABEL [ENV=VAL ...] -- COMMAND...
  local label=$1; shift
  local envs=()
  while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do envs+=("$1"); shift; done
  [ "$#" -gt 0 ] && shift
  local log="$OUT/speed-$label.log"
  : >"$log"
  say "== speed $label ${envs[*]:-<no switches>}"
  if ! gpu_run ${envs[@]+"${envs[@]}"} -- "$@" 2>&1 | tee -a "$LOG" "$log"; then
    die "speed run '$label' failed; the A/B is unusable."
  fi
}

speed_ms() { # speed_ms FILE SED-EXPR
  sed -nE "$2" "$1" | tail -1
}

avg() { awk '{ s += $1; n += 1 } END { if (n > 0) printf "%.4f", s / n }'; }

measured=0
gained=0

speed_ab() { # speed_ab NAME OFF1 ON1 ON2 OFF2 EXPR
  local name=$1 off1=$2 on1=$3 on2=$4 off2=$5 expr=$6
  local off on verdict rc
  off=$( { speed_ms "$OUT/speed-$off1.log" "$expr"; \
            speed_ms "$OUT/speed-$off2.log" "$expr"; } | avg )
  on=$( { speed_ms "$OUT/speed-$on1.log" "$expr"; \
           speed_ms "$OUT/speed-$on2.log" "$expr"; } | avg )
  if [ -z "$off" ] || [ -z "$on" ]; then
    say "speed $name: could not read ms from the logs; see $OUT/speed-$name-*.log"
    return 2
  fi
  verdict=$(awk -v o="$off" -v n="$on" -v k="$name" 'BEGIN {
    printf "%s: off %s ms, on %s ms (%+.1f%%)", k, o, n, (n / o - 1) * 100 }')
  if awk -v o="$off" -v n="$on" 'BEGIN { exit !(n < o) }'; then
    say "speed $verdict: switch is faster"
    rc=0
  else
    say "speed $verdict: NO gain"
    rc=1
  fi
  measured=$((measured + 1))
  if [ "$rc" -eq 0 ]; then gained=$((gained + 1)); fi
  return "$rc"
}

pair() { # pair LABEL REF CAND
  local label=$1 ref=$2 cand=$3
  local body rc
  body=$(python3 "$(dirname "$0")/decode_nll.py" pair \
            --ref "$ref" --cand "$cand" --block "$BLOCK" \
            --max-nll-delta "$MAX_NLL_DELTA" 2>&1)
  rc=$?
  {
    printf '### %s\n' "$label"
    printf '%s\n' "$body"
    printf 'exit %s\n\n' "$rc"
  } >>"$PAIRS"
  say "-- pair $label (tolerance $MAX_NLL_DELTA, exit $rc)"
  printf '%s\n' "$body"
  PAIR_RC=$rc
  if [ "$rc" -gt 1 ]; then
    die "pair '$label' could not be evaluated (exit $rc), so nothing above it holds."
  fi
}

say "rf09 decode-nll run: N=$N K=$K stride=$STRIDE host=$HOST block=$BLOCK"
say "shards: $SHARD1 $SHARD2  tokens: $TOKENS  dflash: $DFLASH"
say "lock: $LOCK  nll tolerance: $MAX_NLL_DELTA (chosen, not a measured floor)"

# 1. Speed A/B first, interleaved off/on/on/off, so a switch with no speed left
#    in it ends the experiment before any quality arm runs.
speed dflash-off-1 -- "$HOST" dflash-gen "$SHARD1" "$SHARD2" "$DFLASH" "$TOKENS" "$N" "$SPEED_K" "$DEPTH"
speed dflash-on-1 VEIN_Q4_DENSE=1 -- "$HOST" dflash-gen "$SHARD1" "$SHARD2" "$DFLASH" "$TOKENS" "$N" "$SPEED_K" "$DEPTH"
speed dflash-on-2 VEIN_Q4_DENSE=1 -- "$HOST" dflash-gen "$SHARD1" "$SHARD2" "$DFLASH" "$TOKENS" "$N" "$SPEED_K" "$DEPTH"
speed dflash-off-2 -- "$HOST" dflash-gen "$SHARD1" "$SHARD2" "$DFLASH" "$TOKENS" "$N" "$SPEED_K" "$DEPTH"
speed_ab dflash dflash-off-1 dflash-on-1 dflash-on-2 dflash-off-2 \
  '/^dflash: /s/.*mean ([0-9]+(\.[0-9]+)?) ms.*/\1/p'

speed decode-gen-off-1 -- "$HOST" decode-gen "$SHARD1" "$SHARD2" "$TOKENS" "$N" "$SPEED_K" 1 1
speed decode-gen-on-1 VEIN_Q4_DENSE=1 -- "$HOST" decode-gen "$SHARD1" "$SHARD2" "$TOKENS" "$N" "$SPEED_K" 1 1
speed decode-gen-on-2 VEIN_Q4_DENSE=1 -- "$HOST" decode-gen "$SHARD1" "$SHARD2" "$TOKENS" "$N" "$SPEED_K" 1 1
speed decode-gen-off-2 -- "$HOST" decode-gen "$SHARD1" "$SHARD2" "$TOKENS" "$N" "$SPEED_K" 1 1
# "[^;]*" keeps the match on the step median, not the prep median later in
# the same line (a greedy ".*" picks the last "median").
speed_ab decode-gen decode-gen-off-1 decode-gen-on-1 decode-gen-on-2 decode-gen-off-2 \
  '/^decode step /s/^[^;]*median ([0-9]+(\.[0-9]+)?) ms = .*/\1/p'

if [ "$measured" -gt 0 ] && [ "$gained" -eq 0 ]; then
  say "STOP: no speed gain with the switch on in $measured A/B comparison(s)."
  say "      RF-09 exists for decode speed; with none, the quality arms are moot."
  if [ "$SPEED_ABORT" = "1" ]; then
    exit 3
  fi
  say "      SPEED_ABORT=0: running the quality arms anyway."
fi

# 2. Quality arms. Any failure aborts before the comparisons.
arm base
arm base2
arm plumb VEIN_Q4_DENSE=1 VEIN_Q4_GROUPS=0
arm q4mask3 VEIN_Q4_DENSE=1
arm q4all VEIN_Q4_DENSE=1 VEIN_Q4_GROUPS=63

# 3. Comparisons. The controls are checked first and abort the run.
pair identical-run "$OUT/base" "$OUT/base2"
if ! cmp -s "$OUT/base.nll.txt" "$OUT/base2.nll.txt"; then
  say "STOP: base and base2 differ, so this host is not deterministic and the"
  say "      paired bounds mean nothing. Fix determinism before reading them."
  exit 1
fi

pair plumbing-control "$OUT/base" "$OUT/plumb"
if ! cmp -s "$OUT/base.nll.txt" "$OUT/plumb.nll.txt"; then
  say "STOP: VEIN_Q4_DENSE=1 with no group converted changed the logits, so the"
  say "      switch's plumbing is not numerically inert."
  exit 1
fi

pair rf09-q4mask3 "$OUT/base" "$OUT/q4mask3"
RF09_RC=$PAIR_RC

pair known-bad-q4all "$OUT/base" "$OUT/q4all"
if [ "$PAIR_RC" -eq 0 ]; then
  say "WARNING: the known-bad arm (q4all) PASSED the gate, so this gate was not"
  say "         shown to be sensitive at N=$N K=$K block=$BLOCK. Read its numbers"
  say "         in $PAIRS before trusting rf09-q4mask3's verdict."
else
  say "known-bad arm failed the gate as required: the gate is sensitive here."
fi

say "done: arms in $OUT, verdicts in $PAIRS"
say "rf09-q4mask3's NLL upper bound against the chosen tolerance, and its top-1"
say "agreement, are the numbers that decide RF-09."
if [ "$PAIR_RC" -eq 0 ]; then exit 5; fi
if [ "$RF09_RC" -ne 0 ]; then exit 4; fi
