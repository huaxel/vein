#!/usr/bin/env bash
# GPU-free check and VM tests for the host package (gufo_host/host/*.blood
# plus the shared root modules it imports). Uses a temp copy so the checked-in
# tree stays clean and the host package cannot depend on other root files.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/.." && pwd)
# shellcheck source=host_sources.sh
source "$here/host_sources.sh"
export PATH="$HOME/.blood/bin:$PATH"
tmp=$(mktemp -d -t vein-hostcheck.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
cp "$here"/host/*.blood "${HOST_ROOT_SOURCES[@]/#/$root/}" "$tmp/"
cp "$here/host/package.lock" "$tmp/"
(
    cd "$tmp"
    blood check
    blood test --engine vm
)
