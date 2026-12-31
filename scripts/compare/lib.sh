# shellcheck shell=bash
# Helpers of scripts/compare-with-cpp.sh, which sources this file and sets ROOT,
# TINYMIND_DIR, TMP and PYTHON. Every group of comparisons counts for itself in
# `status` (1 once something differs) and `identical`.
status=0
identical=0
EXAMPLES="${CARGO_TARGET_DIR:-$ROOT/target}/release/examples"
LUTS="$TINYMIND_DIR/cpp/lookupTables.cpp"

# One passed comparison: report it and count it (the docs quote the count).
same() { # label
  echo "IDENTICAL  $1"
  identical=$((identical + 1))
}

# One failed comparison, with the file that says why, if there is one.
differs() { # label [file]
  echo "DIFFERENT  $1"
  [ $# -lt 2 ] || cat "$2"
  status=1
}

# Files that must be the same, byte for byte. Of two regular files that differ,
# the first differing lines are shown.
compare() { # label file file [file]
  if cmp -s "$2" "$3" && { [ $# -lt 4 ] || cmp -s "$2" "$4"; }; then
    same "$1"
  else
    differs "$1"
    if [ -f "$2" ] && [ -f "$3" ]; then
      diff -a "$2" "$3" | cut -c1-200 | head -20 || true
    fi
  fi
}

# The same, without counting it: a second look at files that `compare` counts.
require() { # label file file
  cmp -s "$2" "$3" || differs "$1"
}

# What the C++ prints must be what the Rust tests read. The golden is the path
# below tests/golden; KEEP_CPP_OUTPUT copies the file to the same path.
golden() { # label file golden
  mkdir -p "$TMP/golden/$(dirname "$3")"
  cp "$2" "$TMP/golden/$3"
  compare "$1" "$2" "$ROOT/tests/golden/$3"
}

# Tests that must pass.
rust_test() { # cargo test arguments
  cargo test -q --manifest-path "$ROOT/Cargo.toml" "$@"
}
passes() { # label command...
  local label=$1 log
  shift
  log="$(mktemp -p "$TMP")"
  if "$@" > "$log" 2>&1; then same "$label"; else differs "$label" "$log"; fi
}

# A program that must succeed; its output goes to a file.
tool() { # label output command...
  local label=$1 out=$2
  shift 2
  mkdir -p "$(dirname "$out")"
  if "$@" > "$out" 2>&1; then same "$label"; else differs "$label" "$out"; fi
}

# Python that is tinymind's, unchanged. Each function prints that part of a
# file; an empty part means that the function no longer finds it.
verbatim() { # label function file function file
  local theirs ours
  theirs="$("$2" "$3")"
  ours="$("$4" "$5")"
  if [ -n "$theirs" ] && [ "$theirs" = "$ours" ]; then same "$1"; else differs "$1"; fi
}

# Compile a C++ program against tinymind's headers, every warning an error.
# -DENABLE_x and -DUSE_x stand for -DTINYMIND_ENABLE_x=1 and -DTINYMIND_USE_x=1.
cxx() { # output argument...
  local out=$1 arg args=()
  shift
  for arg in "$@"; do
    case "$arg" in
      -DENABLE_* | -DUSE_*) args+=("-DTINYMIND_${arg#-D}=1") ;;
      *) args+=("$arg") ;;
    esac
  done
  g++ -Wall -Wextra -Werror -Wpedantic -o "$out" "${args[@]}" \
    -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include"
}

# A sweep: scripts/cpp/PROGRAM.cpp prints what the C++ computes over many cases,
# and must print tests/golden/GOLDEN/stdout.txt; the Rust test TEST computes the
# same cases and compares them with that file.
sweep() { # golden program test compiler-arguments...
  local name=$1 program=$2 test=$3
  shift 3
  mkdir -p "$TMP/sweep/$name"
  cxx "$TMP/sweep/$name/$program" "$ROOT/scripts/cpp/$program.cpp" "$@"
  "$TMP/sweep/$name/$program" > "$TMP/sweep/$name/stdout.txt"
  golden "$name stdout.txt (C++ vs tests/golden/$name)" "$TMP/sweep/$name/stdout.txt" "$name/stdout.txt"
  passes "$name Rust vs tests/golden/$name" rust_test --all-features --test "$test"
}
