#!/usr/bin/env bash
# Regenerates the expected values in tests/data with llama2.c. The results are
# committed, so this is only needed when the test cases change.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
llama2c=350e04fe35433e6d2941dce5a1f53308f87058eb
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

curl -fsSL -o "$work/run.c" "https://raw.githubusercontent.com/karpathy/llama2.c/$llama2c/run.c"
cc -O2 -w -I"$work" -o "$work/dump" "$root/tools/reference/dump_reference.c" -lm
"$work/dump" "$root/models/stories15M.bin" "$root/models/tokenizer.bin" "$root/tests/data"
