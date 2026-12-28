#!/usr/bin/env bash
# GPU-free check and VM tests for the host package. Uses the workspace shared
# modules directly, the same layout the build sees.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/.." && pwd)
export PATH="$HOME/.blood/bin:$PATH"
cd "$root"
blood check gufo_host/host
blood test gufo_host/host --engine vm
