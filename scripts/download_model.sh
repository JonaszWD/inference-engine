#!/usr/bin/env bash
# Downloads the stories15M weights and the tokenizer (61 MB) into models/.
set -euo pipefail

llama2c=350e04fe35433e6d2941dce5a1f53308f87058eb
tinyllamas=0bd21da7698eaf29a0d7de3992de8a46ef624add
dir="$(cd "$(dirname "$0")/.." && pwd)/models"
mkdir -p "$dir"

sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }

fetch() { # name url sha256
  if [[ -f "$dir/$1" && "$(sha256 "$dir/$1")" == "$3" ]]; then echo "$1: already there"; return; fi
  echo "$1: downloading"
  curl -fL --retry 3 -o "$dir/$1.part" "$2"
  if [[ "$(sha256 "$dir/$1.part")" != "$3" ]]; then echo "$1: wrong checksum" >&2; exit 1; fi
  mv "$dir/$1.part" "$dir/$1"
}

fetch stories15M.bin "https://huggingface.co/karpathy/tinyllamas/resolve/$tinyllamas/stories15M.bin" \
  cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a
fetch tokenizer.bin "https://raw.githubusercontent.com/karpathy/llama2.c/$llama2c/tokenizer.bin" \
  50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361
