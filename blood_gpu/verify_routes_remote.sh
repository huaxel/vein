#!/usr/bin/env bash
# Run verify_routes.sh on a remote gfx1151 host without disturbing anything there.
#   HOST needs a Blood toolchain ($HOME/.blood/bin), Nix, and the Gufo checkout at
#   $HOME/projects/oss-repos/gufo. This copies the tree to a fresh temp directory,
#   builds both sides there, runs the lane, and removes the copy, so the host's
#   own checkouts are never written to.
# env: ROUNDS (default 24); KEEP=1 leaves the remote copy in place for inspection.
# usage: blood_gpu/verify_routes_remote.sh HOST
set -euo pipefail
if [ "$#" -ne 1 ]; then
  echo "usage: blood_gpu/verify_routes_remote.sh HOST" >&2; exit 2
fi
host=$1
root=$(cd "$(dirname "$0")/.." && pwd)
dir=$(ssh "$host" 'mktemp -d -t vein-routes-remote.XXXXXX')
cleanup() {
  if [ "${KEEP:-}" = "1" ]; then echo "kept $host:$dir"; return; fi
  ssh -o ConnectTimeout=15 "$host" "rm -rf '$dir'" >/dev/null 2>&1 ||
    echo "warning: could not remove $dir on $host" >&2
}
trap cleanup EXIT
rsync -a --exclude=.git --exclude=.blood "$root/" "$host:$dir/tree/"
set +e
# gufo_host/build.sh looks for the Gufo checkout beside the tree, so point it
# at the host's own copy; the tree here is a temp copy with no sibling.
ssh "$host" "cd '$dir/tree' && export PATH=\"\$HOME/.blood/bin:\$PATH\" GUFO=\"\${GUFO:-\$HOME/projects/oss-repos/gufo}\" ROUNDS=\${ROUNDS:-24} &&
  blood_gpu/build_pure.sh '$dir/kernels' >'$dir/kernels.log' 2>&1 &&
  BLOOD_CC=\"\$(nix build --no-link --print-out-paths 'nixpkgs#llvmPackages_22.clang^out')/bin/clang\" gufo_host/build.sh '$dir/host' >'$dir/host.log' 2>&1 &&
  blood_gpu/verify_routes.sh '$dir/kernels' '$dir/host'"
rc=$?
set -e
if [ "$rc" -ne 0 ]; then
  echo "--- remote kernels log:" >&2; ssh "$host" "tail -20 '$dir/kernels.log'" >&2 || true
  echo "--- remote host log:" >&2; ssh "$host" "tail -20 '$dir/host.log'" >&2 || true
  exit "$rc"
fi
