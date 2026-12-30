#!/usr/bin/env bash
# Set up or verify the GPU-capable Blood toolchain used by vein.
#   blood_gpu/toolchain.sh setup [OUT_DIR]
#   blood_gpu/toolchain.sh check [BLOOD]
# Env: BLOOD_GPU_TAG (default v0.0.28-gpu.1), BLOOD_GPU_URL,
#      BLOOD_GPU_SRC (checkout cache), BLOOD_BOOTSTRAP (default blood),
#      BLOOD_GPU_TOOLCHAIN (default ~/.blood/toolchains/<tag>),
#      BLOOD_GPU_NO_LINK=1 (do not update ~/.blood/bin symlinks).
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/.." && pwd)
tag=${BLOOD_GPU_TAG:-v0.0.28-gpu.1}
url=${BLOOD_GPU_URL:-https://github.com/huaxel/blood.git}
src=${BLOOD_GPU_SRC:-$HOME/.cache/blood-gpu/$tag}
toolchain=${BLOOD_GPU_TOOLCHAIN:-$HOME/.blood/toolchains/$tag}

check_compiler() {
  local compiler=$1
  if [[ ! -x "$compiler" ]] && ! command -v "$compiler" >/dev/null 2>&1; then
    echo "error: Blood compiler is not executable: $compiler" >&2
    return 1
  fi
  local version help
  version=$("$compiler" --version 2>&1) || {
    echo "error: cannot run Blood compiler: $compiler" >&2
    return 1
  }
  help=$("$compiler" build --help 2>&1) || {
    echo "error: cannot read Blood build help: $compiler" >&2
    return 1
  }
  if [[ "$help" != *"--gpu-arch"* ]]; then
    echo "error: $compiler lacks --gpu-arch (need the GPU fork, e.g. $tag)" >&2
    return 1
  fi
  ( cd "$root/blood_gpu/check_spills" && "$compiler" check >/dev/null ) || {
    echo "error: $compiler cannot check std.gpu/check_spills" >&2
    return 1
  }
  echo "ok: $compiler"
  echo "    $version"
}

cmd=${1:-}
case "$cmd" in
  setup)
    out=${2:-$toolchain}
    bootstrap=${BLOOD_BOOTSTRAP:-blood}
    if ! command -v "$bootstrap" >/dev/null 2>&1; then
      echo "error: bootstrap Blood compiler not found on PATH (set BLOOD_BOOTSTRAP)" >&2
      exit 1
    fi
    "$bootstrap" --version >/dev/null 2>&1 || {
      echo "error: cannot run bootstrap Blood compiler: $bootstrap" >&2
      exit 1
    }
    if [[ ! -d "$src/.git" ]]; then
      mkdir -p "$(dirname "$src")"
      git clone --depth 1 --branch "$tag" "$url" "$src" >/dev/null
    else
      git -C "$src" fetch --depth 1 origin "refs/tags/$tag:refs/tags/$tag" >/dev/null 2>&1 || true
      git -C "$src" checkout --detach "$tag" >/dev/null
    fi
    stage=$(mktemp -d -t blood-gpu-toolchain.XXXXXX)
    trap 'rm -rf "$stage"' EXIT
    mkdir -p "$stage/bin"
    ( cd "$src" && "$bootstrap" build --release blood.drive.main -o "$stage/bin/blood" ) >/dev/null
    ( cd "$src" && "$stage/bin/blood" build --std-store "$stage/bin/std-store" ) >/dev/null
    mkdir -p "$(dirname "$out")"
    rm -rf "$out"
    mv "$stage" "$out"
    trap - EXIT
    cat > "$out/env.sh" <<EOF
export PATH="$out/bin:\$PATH"
export BLOOD_PURE="$out/bin/blood"
EOF
    if [[ "${BLOOD_GPU_NO_LINK:-0}" != "1" ]]; then
      mkdir -p "$HOME/.blood/bin"
      ln -sfn "$out/bin/blood" "$HOME/.blood/bin/blood"
      ln -sfn "$out/bin/blood" "$HOME/.blood/bin/blood-pr"
    fi
    echo "installed $tag toolchain at $out"
    check_compiler "$out/bin/blood"
    ;;
  check)
    compiler=${2:-${BLOOD_PURE:-}}
    if [[ -z "$compiler" ]]; then
      if command -v blood-pr >/dev/null 2>&1; then compiler=$(command -v blood-pr)
      elif [[ -x "$HOME/.blood/bin/blood-pr" ]]; then compiler="$HOME/.blood/bin/blood-pr"
      elif command -v blood >/dev/null 2>&1; then compiler=$(command -v blood)
      elif [[ -x "$HOME/.blood/bin/blood" ]]; then compiler="$HOME/.blood/bin/blood"
      else echo "error: no Blood compiler found (set BLOOD_PURE)" >&2; exit 1
      fi
    fi
    check_compiler "$compiler"
    ;;
  *)
    echo "usage: blood_gpu/toolchain.sh setup [OUT_DIR] | check [BLOOD]" >&2
    exit 2
    ;;
esac
