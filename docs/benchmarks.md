# Benchmarks

Written by `scripts/benchmark.py` on 2026-12-28.

- Machine: Apple M1 Pro (6 performance + 2 efficiency cores), macOS 15.6.1
- Compiler: Apple clang version 17.0.0 (clang-1700.0.13.5)
- Flags: `-O3 -DNDEBUG -mcpu=native` unless stated otherwise; SIMD: neon+dotprod
- Work: stories15M, 64 prompt tokens, then 128 tokens decoded greedily one at a time with the KV cache
- Values are medians of repeated runs (1 run for `-O0` and for no KV cache, 3 to 31 for the others)

## One change at a time

| Step | Threads | Tokens/s | Gain over previous | Gain over plain `-O3` | Time to first token |
|---|---:|---:|---:|---:|---:|
| Plain loops, `-O0` | 1 | 19 |  | 0.2x | 1344.0 ms |
| Plain loops, `-O3` | 1 | 115 | 6.0x | 1.0x | 240.4 ms |
| + four rows at a time | 1 | 249 | 2.2x | 2.2x | 87.9 ms |
| + SIMD | 1 | 644 | 2.6x | 5.6x | 18.1 ms |
| + 6 threads | 6 | 1108 | 1.7x | 9.6x | 5.0 ms |
| + 8-bit weights | 6 | 3604 | 3.3x | 31.3x | 3.5 ms |

For comparison, plain loops with `-O3 -ffast-math` reach 710 tokens/s on one thread, because the compiler may then reorder the additions and vectorize the loop itself.

## Threads

| Threads | float32 tokens/s | int8 tokens/s |
|---:|---:|---:|
| 1 | 644 | 1607 |
| 2 | 966 | 2297 |
| 4 | 1133 | 2978 |
| 6 | 1108 | 3604 |
| 8 | 689 | 1498 |

## 8-bit weights

| | float32 | int8 |
|---|---:|---:|
| File size | 60.8 MB | 17.1 MB |
| Tokens/s, 1 thread | 644 | 1607 |
| Tokens/s, 6 threads | 1108 | 3604 |
| Perplexity | 7.260 | 7.273 |

Perplexity (lower is better) is measured on the 1148 tokens of `tests/data/heldout_stories.txt`, eight short stories written for this project, so they are not in the training data. That is enough to compare the two formats, not to rate the model.

## KV cache and prompt batching (float32, 1 thread)

| | With | Without |
|---|---:|---:|
| KV cache: tokens/s | 644 | 25 |
| Prompt read in batches of 32: time to first token | 18.1 ms | 37.6 ms |

The KV cache takes 3.5 MB for the full context.

## Where the time goes

Share of the forward pass, prompt and decoding together:

| | float32, 1 thread | float32, 6 threads | int8, 6 threads |
|---|---:|---:|---:|
| Output logits (288 x 32,000 matrix) | 44% | 40% | 21% |
| Feed-forward | 31% | 30% | 34% |
| Attention: q, k, v and output matrices | 13% | 19% | 25% |
| Attention: scores, softmax, weighted sum | 12% | 10% | 17% |
| Norms, embedding, residuals | 0% | 1% | 3% |
