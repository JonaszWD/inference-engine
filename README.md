# tinyinfer

tinyinfer is a transformer inference engine written from scratch in C++20, with no dependencies beyond the standard
library. It loads the weights of [stories15M](https://huggingface.co/karpathy/tinyllamas), a small Llama 2 style model,
and generates text with its own tokenizer, attention, KV cache and sampling. SIMD, multithreading and 8-bit
quantization raise its speed from 115 to about 3,000 tokens per second on an Apple M1 Pro, and its output is checked
token for token against [llama2.c](https://github.com/karpathy/llama2.c).

![The program generating a story](docs/demo.gif)

- **Checked against a reference.** Token IDs, the keys and values of every layer, the logits and the greedy output
  match [llama2.c](https://github.com/karpathy/llama2.c).
- **Fast.** From 115 tokens/s with plain loops to about 3,000 tokens/s on an Apple M1 Pro, using SIMD (NEON and AVX2),
  a thread pool and 8-bit weights.
- **Small.** 8-bit quantization shrinks the model from 60.8 MB to 17.1 MB; perplexity goes from 7.260 to 7.273.
- **A library.** Use it with `find_package` or `add_subdirectory`; the command-line program is built on the same API.

## Build and run

You need CMake 3.21, a C++20 compiler (GCC, Clang or Apple Clang) and `curl`.

```bash
./scripts/download_model.sh                 # 61 MB, into models/
cmake -B build
cmake --build build --parallel
./build/tinyinfer generate models/stories15M.bin --prompt "Once upon a time"
```

Make the 8-bit model and use it:

```bash
./build/tinyinfer quantize models/stories15M.bin models/stories15M-q8.bin
./build/tinyinfer generate models/stories15M-q8.bin --temperature 0.8 --top-p 0.9 --seed 7
```

`./build/tinyinfer --help` lists the other commands and options.

## Use as a library

```cmake
find_package(tinyinfer REQUIRED)   # after cmake --install build, or use add_subdirectory
target_link_libraries(my_app PRIVATE tinyinfer::tinyinfer)
```

```cpp
#include <iostream>
#include <tinyinfer/tinyinfer.hpp>

int main() {
    const auto model = tinyinfer::Model::load("models/stories15M.bin");
    const auto tokenizer = tinyinfer::Tokenizer::load("models/tokenizer.bin", model.config().vocab_size);
    tinyinfer::Session session(model, {.threads = 4});
    tinyinfer::Sampler sampler({.temperature = 0.8F, .top_p = 0.9F, .seed = 42});
    tinyinfer::generate(session, tokenizer, sampler, "Once upon a time", 200,
                        [](std::string_view piece) { std::cout << piece << std::flush; });
}
```

A `Model` is immutable and can be shared by several `Session`s. A `Session` holds the KV cache of one sequence.

## The model

```mermaid
flowchart TD
    T["token IDs"] --> E["embedding<br/>32,000 x 288"]
    E --> N1
    subgraph block ["repeated 6 times"]
        N1["RMSNorm"] --> A["causal self-attention<br/>6 heads, rotary positions"]
        C[("KV cache")] <--> A
        A --> P1(("+"))
        P1 --> N2["RMSNorm"] --> F["SwiGLU feed-forward<br/>width 768"]
        F --> P2(("+"))
    end
    E -. residual .-> P1
    P1 -. residual .-> P2
    P2 --> N3["RMSNorm"] --> O["output logits<br/>same matrix as the embedding"] --> S["sampler"]
    S -- next token --> T
```

[docs/design.md](docs/design.md) explains the KV cache, the matrix multiply, the thread pool and the 8-bit format.

## Benchmarks

Apple M1 Pro (6 performance and 2 efficiency cores), Apple clang 17, `-O3 -mcpu=native`. 64 prompt tokens, then 128
tokens decoded greedily. Each row adds one change to the row above.

| Step | Threads | Tokens/s | Compared with plain `-O3` | Time to first token |
|---|---:|---:|---:|---:|
| Plain loops, `-O0` | 1 | 19 | 0.2x | 1344 ms |
| Plain loops, `-O3` | 1 | 115 | 1.0x | 240 ms |
| + four rows at a time | 1 | 249 | 2.2x | 88 ms |
| + SIMD | 1 | 644 | 5.6x | 18 ms |
| + 6 threads | 6 | 1108 | 9.6x | 5.0 ms |
| + 8-bit weights | 6 | 3604 | 31x | 3.5 ms |

The last row varied between 2,900 and 3,600 tokens/s from one run of the script to the next; the others were within
about 10%. [docs/benchmarks.md](docs/benchmarks.md) has the full results: thread scaling, quality, KV cache and a
profile. `scripts/benchmark.py` measures everything again on your machine.

## What did not work

- **Using all 8 cores.** Eight threads are slower than one on the 8-bit model. Every matrix multiply waits for its
  last thread, and that one is on an efficiency core. Handing out small chunks of rows did not make up for it.
- **More threads for float weights.** Going from 1 to 6 threads gives only 1.7x. The attention matrices are so small
  that starting and joining the threads eats up the gain. Their multiplies take almost as long on 6 threads as on 1.
- **Beating the compiler while decoding.** Plain loops with `-ffast-math` reach 710 tokens/s on one thread, slightly
  more than the hand-written NEON code. Both spend the same time in the matrix multiplies, which wait for memory. The
  hand-written version is ahead where weights are reused, in prompt processing: 18 ms against 32 ms.

There is no GPU version. The plan listed CUDA as optional, and there was no NVIDIA GPU to test on.

## Tests

```bash
ctest --test-dir build --output-on-failure
```

The unit tests use a tiny random model. The `reference` test compares with values recorded from llama2.c and is
skipped until the model has been downloaded. `scripts/make_reference.sh` records them again.

For the sanitizers, configure with `-DTINYINFER_SANITIZE=address,undefined` or `-DTINYINFER_SANITIZE=thread`.

| CMake option | Default | |
|---|---|---|
| `TINYINFER_NATIVE` | `ON` | Optimise for this CPU. Needed for AVX2 on x86; turn it off for portable binaries. |
| `TINYINFER_BUILD_TESTS`, `TINYINFER_BUILD_APPS` | `ON` | Off by default when used with `add_subdirectory`. |
| `TINYINFER_SANITIZE` | empty | Sanitizers to enable. |
| `TINYINFER_WERROR` | `OFF` | Treat warnings as errors. |

## Credits

The model and tokenizer files are by Andrej Karpathy. llama2.c served as the description of the file formats and as
the reference for the tests; `tools/reference` compiles it to record the expected values, and nothing of it is part of
the engine. Licensed under the [MIT license](LICENSE).

---

This project, including the code and this README, was built with [Claude](https://claude.com/claude-code).
