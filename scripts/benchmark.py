#!/usr/bin/env python3
"""Builds the engine with different settings, measures each step and writes
docs/benchmarks.md. Run it on an otherwise idle machine. Takes about a minute.
"""
import concurrent.futures
import json
import os
import platform
import re
import subprocess
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models/stories15M.bin"
QUANTIZED = ROOT / "models/stories15M-q8.bin"
THREADS = 6 if platform.machine() == "arm64" else max(1, (os.cpu_count() or 2) // 2)

BUILDS = {
    "O0": ["-DCMAKE_BUILD_TYPE=None", "-DCMAKE_CXX_FLAGS=-O0", "-DTINYINFER_NATIVE=OFF"],
    "O3": ["-DCMAKE_BUILD_TYPE=Release"],
    "fast-math": ["-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_FLAGS=-ffast-math"],
}


def output(*command):
    return subprocess.run([str(c) for c in command], check=True, capture_output=True, text=True).stdout


def build(name):
    directory = ROOT / "build-bench" / name
    output("cmake", "-S", ROOT, "-B", directory, "-DTINYINFER_BUILD_TESTS=OFF", *BUILDS[name])
    output("cmake", "--build", directory, "--parallel", "3")


def bench(build_name, model, *options, repeat=11):
    program = ROOT / "build-bench" / build_name / "tinyinfer_bench"
    return json.loads(output(program, model, "--repeat", repeat, *options))


def machine():
    if platform.system() == "Darwin":
        cpu = output("sysctl", "-n", "machdep.cpu.brand_string").strip()
        try:
            fast = output("sysctl", "-n", "hw.perflevel0.physicalcpu").strip()
            slow = output("sysctl", "-n", "hw.perflevel1.physicalcpu").strip()
            cpu += f" ({fast} performance + {slow} efficiency cores)"
        except subprocess.CalledProcessError:
            pass
        system = f"macOS {platform.mac_ver()[0]}"
    else:
        cpu = re.search(r"model name\s*:\s*(.*)", Path("/proc/cpuinfo").read_text())
        cpu = f"{cpu.group(1) if cpu else platform.machine()} ({os.cpu_count()} threads)"
        system = f"{platform.system()} {platform.release()}"
    compiler = output("c++", "--version").splitlines()[0]
    return cpu, system, compiler


def main():
    with concurrent.futures.ThreadPoolExecutor() as pool:
        list(pool.map(build, BUILDS))
    cli = ROOT / "build-bench/O3/tinyinfer"
    output(cli, "quantize", MODEL, QUANTIZED)

    # Timed runs, strictly one after another. Each configuration is measured
    # once and reused in every table. Shorter runs are repeated more often.
    threads = ("--threads", THREADS)
    cores = os.cpu_count() or 1
    scaling = {
        t: (bench("O3", MODEL, "--threads", t, repeat=15), bench("O3", QUANTIZED, "--threads", t, repeat=31))
        for t in sorted({1, 2, 4, THREADS, cores})
        if t <= cores
    }
    steps = [
        ("Plain loops, `-O0`", bench("O0", MODEL, "--backend", "naive", repeat=1)),
        ("Plain loops, `-O3`", bench("O3", MODEL, "--backend", "naive", repeat=3)),
        ("+ four rows at a time", bench("O3", MODEL, "--backend", "blocked", repeat=5)),
        ("+ SIMD", scaling[1][0]),
        (f"+ {THREADS} threads", scaling[THREADS][0]),
        ("+ 8-bit weights", scaling[THREADS][1]),
    ]
    fast_math = bench("fast-math", MODEL, "--backend", "naive", repeat=3)
    quantized_single = scaling[1][1]
    no_cache = bench("O3", MODEL, "--no-kv-cache", repeat=1)
    one_by_one = bench("O3", MODEL, "--max-batch", 1)
    profiles = [
        ("float32, 1 thread", bench("O3", MODEL, "--profile")),
        (f"float32, {THREADS} threads", bench("O3", MODEL, "--profile", *threads)),
        (f"int8, {THREADS} threads", bench("O3", QUANTIZED, "--profile", *threads)),
    ]
    heldout = ROOT / "tests/data/heldout_stories.txt"
    quality = [re.search(r"perplexity (\S+), .*\((\d+) tokens", output(cli, "perplexity", m, heldout))
               for m in (MODEL, QUANTIZED)]

    cpu, system, compiler = machine()
    single = steps[3][1]
    o3 = steps[1][1]["tokens_per_s"]
    lines = [
        "# Benchmarks",
        "",
        f"Written by `scripts/benchmark.py` on {date.today()}.",
        "",
        f"- Machine: {cpu}, {system}",
        f"- Compiler: {compiler}",
        f"- Flags: `-O3 -DNDEBUG -m{'cpu' if platform.machine() in ('arm64', 'aarch64') else 'arch'}=native`"
        f" unless stated otherwise; SIMD: {single['simd']}",
        f"- Work: stories15M, {single['prompt_tokens']} prompt tokens, then {single['gen_tokens']} "
        "tokens decoded greedily one at a time with the KV cache",
        "- Values are medians of repeated runs (1 run for `-O0` and for no KV cache, 3 to 31 for the others)",
        "",
        "## One change at a time",
        "",
        "| Step | Threads | Tokens/s | Gain over previous | Gain over plain `-O3` | Time to first token |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    previous = None
    for name, r in steps:
        speed = r["tokens_per_s"]
        gain = f"{speed / previous:.1f}x" if previous else ""
        lines.append(f"| {name} | {r['threads']} | {speed:.0f} | {gain} | {speed / o3:.1f}x "
                     f"| {r['first_token_ms']:.1f} ms |")
        previous = speed
    lines += [
        "",
        f"For comparison, plain loops with `-O3 -ffast-math` reach {fast_math['tokens_per_s']:.0f} tokens/s on one "
        "thread, because the compiler may then reorder the additions and vectorize the loop itself.",
        "",
        "## Threads",
        "",
        "| Threads | float32 tokens/s | int8 tokens/s |",
        "|---:|---:|---:|",
        *(f"| {t} | {a['tokens_per_s']:.0f} | {b['tokens_per_s']:.0f} |" for t, (a, b) in scaling.items()),
        "",
        "## 8-bit weights",
        "",
        "| | float32 | int8 |",
        "|---|---:|---:|",
        f"| File size | {MODEL.stat().st_size / 1e6:.1f} MB | {QUANTIZED.stat().st_size / 1e6:.1f} MB |",
        f"| Tokens/s, 1 thread | {single['tokens_per_s']:.0f} | {quantized_single['tokens_per_s']:.0f} |",
        f"| Tokens/s, {THREADS} threads | {steps[4][1]['tokens_per_s']:.0f} | {steps[5][1]['tokens_per_s']:.0f} |",
        f"| Perplexity | {float(quality[0][1]):.3f} | {float(quality[1][1]):.3f} |",
        "",
        f"Perplexity (lower is better) is measured on the {quality[0][2]} tokens of "
        "`tests/data/heldout_stories.txt`, eight short stories written for this project, so they are not in "
        "the training data. That is enough to compare the two formats, not to rate the model.",
        "",
        "## KV cache and prompt batching (float32, 1 thread)",
        "",
        "| | With | Without |",
        "|---|---:|---:|",
        f"| KV cache: tokens/s | {single['tokens_per_s']:.0f} | {no_cache['tokens_per_s']:.0f} |",
        f"| Prompt read in batches of 32: time to first token | {single['first_token_ms']:.1f} ms "
        f"| {one_by_one['first_token_ms']:.1f} ms |",
        "",
        f"The KV cache takes {single['kv_cache_mb']:.1f} MB for the full context.",
        "",
        "## Where the time goes",
        "",
        "Share of the forward pass, prompt and decoding together:",
        "",
        "| | " + " | ".join(name for name, _ in profiles) + " |",
        "|---|" + "---:|" * len(profiles),
    ]
    labels = {
        "output_logits": "Output logits (288 x 32,000 matrix)",
        "feed_forward": "Feed-forward",
        "attention_projections": "Attention: q, k, v and output matrices",
        "attention": "Attention: scores, softmax, weighted sum",
        "other": "Norms, embedding, residuals",
    }
    for key, label in labels.items():
        shares = [r["profile_ms"][key] / sum(r["profile_ms"].values()) for _, r in profiles]
        lines.append(f"| {label} | " + " | ".join(f"{100 * s:.0f}%" for s in shares) + " |")
    (ROOT / "docs/benchmarks.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
