#!/usr/bin/env bash
# Smoke tests for built root (vein) and host (blood-host) CLIs.
# Usage: VEIN_BIN=/path/vein BLOOD_HOST_BIN=/path/blood-host tools/cli_smoke_test.sh
set -euo pipefail
: "${VEIN_BIN:?set VEIN_BIN to the built root CLI}"
: "${BLOOD_HOST_BIN:?set BLOOD_HOST_BIN to the built host CLI}"
tmp=$(mktemp -d -t vein-cli-smoke.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
out="$tmp/stdout"
err="$tmp/stderr"

check_no_trace() {
  local label=$1
  if grep -Eq 'panicked|stack backtrace|Traceback|blood failure|thread .* panicked' "$out" "$err"; then
    echo "FAIL $label: leaked runtime trace" >&2
    cat "$out" "$err" >&2
    exit 1
  fi
}

expect_ok() {
  local label=$1 needle=$2; shift 2
  local rc=0
  if ! "$@" >"$out" 2>"$err"; then rc=$?; fi
  if [ "$rc" -ne 0 ]; then
    echo "FAIL $label: expected exit 0, got $rc" >&2; cat "$out" "$err" >&2; exit 1
  fi
  if [ -s "$err" ]; then
    echo "FAIL $label: unexpected stderr" >&2; cat "$err" >&2; exit 1
  fi
  grep -Fq -- "$needle" "$out" || { echo "FAIL $label: stdout missing '$needle'" >&2; cat "$out" >&2; exit 1; }
  check_no_trace "$label"
}

expect_err() {
  local label=$1 prefix=$2 needle=$3; shift 3
  local rc=0
  if "$@" >"$out" 2>"$err"; then rc=0; else rc=$?; fi
  if [ "$rc" -eq 0 ]; then
    echo "FAIL $label: expected non-zero exit" >&2; cat "$out" "$err" >&2; exit 1
  fi
  if [ -s "$out" ]; then
    echo "FAIL $label: unexpected stdout" >&2; cat "$out" >&2; exit 1
  fi
  if ! head -1 "$err" | grep -Fq -- "$prefix"; then
    echo "FAIL $label: stderr lacks prefix '$prefix'" >&2; cat "$err" >&2; exit 1
  fi
  grep -Fq -- "$needle" "$err" || { echo "FAIL $label: stderr missing '$needle'" >&2; cat "$err" >&2; exit 1; }
  check_no_trace "$label"
}

expect_ok "vein --help" "usage: vein" "$VEIN_BIN" --help
expect_ok "vein -h" "usage: vein" "$VEIN_BIN" -h
expect_ok "vein --version" "vein 0.1.0" "$VEIN_BIN" --version
expect_ok "vein -V" "vein 0.1.0" "$VEIN_BIN" -V
expect_ok "blood-host --help" "usage: blood-host" "$BLOOD_HOST_BIN" --help
expect_ok "blood-host -h" "usage: blood-host" "$BLOOD_HOST_BIN" -h
expect_ok "blood-host --version" "blood-host 0.1.0" "$BLOOD_HOST_BIN" --version
expect_ok "blood-host -V" "blood-host 0.1.0" "$BLOOD_HOST_BIN" -V

expect_ok "vein no args" "usage: vein" "$VEIN_BIN"
expect_err "vein unknown command" "vein:" "usage: vein" "$VEIN_BIN" frobnicate
expect_err "blood-host no args" "blood-host:" "usage: blood-host" "$BLOOD_HOST_BIN"
expect_err "blood-host unknown command" "blood-host:" "usage: blood-host" "$BLOOD_HOST_BIN" frobnicate
expect_err "vein bad u64" "vein:" "invalid u64 argument at position 2" "$VEIN_BIN" blood-saxpy /nonexistent/kernel.spv not-a-number
expect_err "vein overflow u64" "vein:" "u64 argument out of range at position 2" "$VEIN_BIN" blood-saxpy /nonexistent/kernel.spv 18446744073709551616
expect_err "blood-host bad u16" "blood-host:" "invalid u16 argument at position 3" \
  "$BLOOD_HOST_BIN" serve /nonexistent/shard1.gguf /nonexistent/shard2.gguf not-a-port
expect_err "blood-host overflow u16" "blood-host:" "u16 argument out of range at position 3" \
  "$BLOOD_HOST_BIN" serve /nonexistent/shard1.gguf /nonexistent/shard2.gguf 65536
expect_err "vein qwen chat missing model" "vein:" "model file is missing" \
  "$VEIN_BIN" qwen chat /nonexistent/model.gguf /nonexistent/tok.gguf 4
expect_err "vein qwen serve missing model" "vein:" "model file is missing" \
  "$VEIN_BIN" qwen serve /nonexistent/model.gguf 8080
expect_err "vein gemma4 chat missing model" "vein:" "model file is missing" \
  "$VEIN_BIN" gemma4 chat /nonexistent/model.gguf /nonexistent/tok.gguf 4
expect_err "vein gemma4 serve missing model" "vein:" "model file is missing" \
  "$VEIN_BIN" gemma4 serve /nonexistent/model.gguf 8080
expect_err "vein model path is directory" "vein:" "not a regular file" \
  "$VEIN_BIN" qwen serve "$tmp" 8080
expect_err "vein missing ledger path" "vein:" "I/O error" "$VEIN_BIN" /nonexistent/vein-exp-dir
expect_err "blood-host missing shard" "blood-host:" "missing model shard" \
  "$BLOOD_HOST_BIN" serve /nonexistent/shard1.gguf /nonexistent/shard2.gguf
expect_err "blood-host shard is directory" "blood-host:" "not a regular file" \
  "$BLOOD_HOST_BIN" serve "$tmp" "$tmp"
echo "cli-smoke: ok"
