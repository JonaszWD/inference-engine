# Design

Numbers are for stories15M on an Apple M1 Pro; see [benchmarks.md](benchmarks.md).

| File | Contents |
|---|---|
| `src/model.cpp` | File formats, weight storage, quantization of a whole model |
| `src/tokenizer.cpp` | Byte-pair encoding |
| `src/session.cpp` | Forward pass and KV cache |
| `src/kernels.cpp` | Matrix multiply and other loops: scalar, NEON, AVX2 |
| `src/thread_pool.cpp` | Fork-join thread pool |
| `src/sampler.cpp`, `src/generate.cpp` | Sampling, generation loop, perplexity |

## Attention and the KV cache

For each token, attention computes a query, a key and a value vector. The query is compared with the keys of this and
all earlier tokens, softmax turns the results into weights, and the output is the weighted sum of the values. Later
tokens are never looked at, so the key and value of a token stay the same once computed.

The KV cache uses this. Keys and values are written to a buffer, and generating the next token processes only that one
token. Without the cache, every step would process the whole sequence again: 25 instead of 644 tokens/s.

The price is memory: 2 x layers x context x width floats, here 3.5 MB. It grows with the context length, and so does
the time per token, because each new query is compared with all cached keys.

## Reading the prompt

Prompt tokens are known in advance, so up to 32 are processed together. Each block of four rows of a weight matrix is
multiplied with all 32 vectors while it is in the L1 cache. The matrix then comes from memory once per batch instead of
once per token. The output logits are computed only for the last prompt token. Batching halves the time to first token
although the arithmetic is the same.

## Where the time goes

Most of it goes into matrix multiplies: 88% on one thread. The largest is the output projection, 288 x 32,000: about 60% of the
multiplications and 44% of the time on one thread.

One token reads every matrix once and performs a single multiply-add per weight. Decoding on one thread is
therefore limited by memory more than by arithmetic. Two measurements point to this: batching the prompt halves its time
without saving any arithmetic, and two differently vectorized multiplies take the same time while decoding.

## Matrix multiply

`Backend::naive` is the textbook loop. `-O3` does not vectorize it, because floating-point addition is not associative and
the compiler must keep the order. Each addition waits for the one before.

`Backend::blocked` handles four rows at a time. The four sums are independent, so the CPU can overlap them.

`Backend::simd` keeps four rows and adds several vector sums per row, 16 in total with NEON. That is enough
independent work to cover the latency of the multiply-add instruction.

The instruction set is chosen at compile time. AArch64 always has NEON. x86 needs `-march=native` or `-mavx2 -mfma`;
otherwise the blocked version is used.

## 8-bit weights

Each row is split into groups of 32 weights. A group stores one float scale, its largest absolute value divided by 127,
and 32 integers from -127 to 127. Small groups keep one large weight from costing precision elsewhere. The cost is 9 bits
per weight including the scale. Norm weights stay in float.

Before a multiply, the input vector is quantized the same way. The dot product of a group is then exact integer
arithmetic, and only its sum is converted to float and scaled. ARM's `sdot` does 16 of these multiply-adds per
instruction. AVX2 uses `maddubs`, whose 16-bit intermediates cannot overflow because -128 is never used.

This is faster than float for two reasons: 3.6 times fewer bytes come from memory, and each instruction handles four
times as many values.

## Thread pool

A generated token runs 43 matrix multiplies, many of them only a few microseconds long. Waking a sleeping thread takes
about that long, so workers spin for a short time after each task and sleep only when nothing follows.

Rows are handed out in chunks through an atomic counter. A caller returns once every worker has reported back, which
guarantees that no late worker sees the fields of the next task change. This join is also what limits scaling.

## File formats

Float models use the llama2.c format: seven 32-bit integers, then all weights as floats.

`tinyinfer quantize` writes its own format, little-endian: the characters `TIQ8`, a version number, the group size, a
flag for tied embeddings, the same seven integers, all norm weights, all scales, and all 8-bit matrices. The loader
checks the file size against the header before allocating memory.

## Limits

- One sequence per session, and no sliding window: generation stops when the context is full.
- The tokenizer follows llama2.c, which differs from SentencePiece in rare cases.
- Models are read into memory completely, not mapped.
