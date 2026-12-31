#!/usr/bin/env bash
# Builds every plugin of this repo with CMake + Ninja (GCC or Clang) and collects the libraries in one folder.
#
#   ./build_linux.sh [build dir]          default: build/linux-x64 next to this script; libraries in <build dir>/bin
#
# Environment (all optional):
#   CMAKE / NINJA         cmake / ninja binaries (default: from the PATH; pip install cmake ninja works without root)
#   SLANG_DIR             Slang release folder (bin/slangc): the GPU kernels are compiled from Slang at
#                         build time (nothing of Slang is needed at run time). Default: slangc from the PATH, else CMake
#                         downloads the pinned release (cmake/MvtoolsSlang.cmake; -DMVTOOLS_SLANG_DOWNLOAD=OFF disables)
#   BUILD_TYPE            Release (default), RelWithDebInfo, Debug
#   CMAKE_EXTRA           further CMake arguments, e.g. "-DMVTOOLS_VAPOURSYNTH=OFF"
#   FRESH=1               wipe the build folder first (see below)
#
# The build folder is reused: only changed sources rebuild. It holds build_stamp.txt (source tree, CMake arguments,
# versions of the C / C++ compilers, slangc, CMake, Ninja), written after a successful build. When the stamp is
# missing or differs, the folder's contents are wiped and the build starts fresh; one output line says which:
# "build folder: incremental" or "build folder: fresh (<reason>)". FRESH=1 wipes anyway (after a toolchain update in
# place that keeps every version string, or a folder that keeps failing). A build folder that is /, holds the source
# tree, contains .git, or is not empty without being a build folder is never wiped (the script stops).
set -euo pipefail

SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD="${1:-$SRC/build/linux-x64}"
mkdir -p "$BUILD"
BUILD="$(cd "$BUILD" && pwd)"
CMAKE="${CMAKE:-cmake}"
NINJA="${NINJA:-$(command -v ninja || true)}"
BUILD_TYPE="${BUILD_TYPE:-Release}"

args=(-S "$SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE="$BUILD_TYPE" -DMVTOOLS_DIST_DIR="$BUILD/bin")
if [ -n "$NINJA" ]; then
  args+=(-G Ninja -DCMAKE_MAKE_PROGRAM="$NINJA")
fi

# shellcheck disable=SC2206
[ -n "${CMAKE_EXTRA:-}" ] && args+=(${CMAKE_EXTRA})

# Build folder: incremental or fresh. The folder is reused only when its stamp says it was built successfully from the
# same source tree, with the same arguments and the same tools. CMake and Ninja do not follow every such change (another
# compiler or slangc, a cache variable that a later configure keeps): a missing or differing stamp wipes
# the folder's contents first. The stamp is written after a successful build only, so an interrupted or failed first
# build is retried fresh; a failed incremental build keeps its stamp (Ninja resumes it).
tool() {  # "<path> | <version output on one line>", or none
  local exe
  exe="$(command -v "$1" 2>/dev/null || true)"
  [ -z "$exe" ] && { echo none; return; }
  shift
  echo "$exe | $("$exe" "$@" 2>&1 | awk 'NF { sub(/[ \t\r]+$/, ""); printf "%s%s", (n++ ? " | " : ""), $0 }' || true)"
}
slangc=""
[ -n "${SLANG_DIR:-}" ] && [ -x "$SLANG_DIR/bin/slangc" ] && slangc="$SLANG_DIR/bin/slangc"
[ -z "$slangc" ] && slangc="$(command -v slangc || true)"
stamp="src=$SRC
builddir=$BUILD
cmakeargs=${args[*]}
cc=$(tool "${CC:-cc}" --version | cut -d'|' -f1-2)
cxx=$(tool "${CXX:-c++}" --version | cut -d'|' -f1-2)
cmake=$(tool "$CMAKE" --version | cut -d'|' -f1-2)
ninja=$([ -n "$NINJA" ] && tool "$NINJA" --version || echo none)
slangc=$([ -n "$slangc" ] && tool "$slangc" -version || echo 'none: the pinned release is downloaded into the build folder')"
stamp_file="$BUILD/build_stamp.txt"
reason=""
changed=""
diff_text=""
if [ "${FRESH:-0}" = 1 ]; then
  reason="FRESH=1"
elif [ -z "$(ls -A "$BUILD")" ]; then
  reason="new folder"
elif [ ! -s "$stamp_file" ]; then
  reason="no build stamp (folder of an older build script, or an interrupted / failed first build): one-time full build"
else
  while IFS= read -r line; do
    key="${line%%=*}"
    old="$(awk -v k="$key=" 'index($0, k) == 1 { print substr($0, length(k) + 1); exit }' "$stamp_file")"
    if [ "$old" != "${line#*=}" ]; then
      changed="$changed${changed:+, }$key"
      diff_text="$diff_text  $key
    was: $old
    now: ${line#*=}
"
    fi
  done <<< "$stamp"
  if [ -n "$changed" ]; then reason="changed: $changed"; fi
fi
if [ -n "$reason" ]; then
  echo "build folder: fresh ($reason)"
  printf '%s' "$diff_text"
  if [ -n "$(ls -A "$BUILD")" ]; then
    refuse() { echo "build_linux.sh: refusing to wipe the build folder $BUILD: $1" >&2; exit 1; }
    [ "$BUILD" = / ] && refuse "it is /"
    case "$SRC/" in "$BUILD"/*) refuse "it holds the source tree" ;; esac
    [ -e "$BUILD/.git" ] && refuse "it contains .git"
    [ -e "$stamp_file" ] || [ -e "$BUILD/CMakeCache.txt" ] ||
      refuse "not empty and not a build folder (no build_stamp.txt, no CMakeCache.txt)"
    find "$BUILD" -mindepth 1 -maxdepth 1 -exec rm -rf {} +
  fi
else
  echo "build folder: incremental"
fi

echo "$CMAKE ${args[*]}"
"$CMAKE" "${args[@]}"
start=$(date +%s)
"$CMAKE" --build "$BUILD"
if [ -n "$reason" ]; then
  { echo "# build_linux.sh: the build this folder was last built with successfully; a differing one wipes it"
    echo "$stamp"; } > "$stamp_file"
fi
echo "Built in $(( $(date +%s) - start )) s. Libraries in $BUILD/bin:"
ls -l "$BUILD/bin"
