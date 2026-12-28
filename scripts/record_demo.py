#!/usr/bin/env python3
"""Records the program generating text and renders docs/demo.gif.

The text and its timing come from a real run; playback is slowed down, because
the real thing is over in a fraction of a second. Needs Pillow.
"""
import subprocess
import textwrap
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SLOWDOWN = 20
WIDTH, FRAME_MS, SIZE = 84, 60, 15
PROMPT = "Once upon a time, a little robot"
FONTS = ["/System/Library/Fonts/Menlo.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"]


def record():
    command = ["build/tinyinfer", "generate", "models/stories15M-q8.bin", "--prompt", PROMPT, "--seed", "7"]
    start = time.perf_counter()
    process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    chunks = []
    while chunk := process.stdout.read(4096):
        chunks.append((time.perf_counter() - start, chunk))
    stats = process.stderr.read().decode()
    if process.wait() != 0:
        raise SystemExit(stats)
    first = chunks[0][0]  # leave out loading the model
    return command, [(t - first, c) for t, c in chunks], stats.strip()


def main():
    command, chunks, stats = record()
    shown = [f'"{a}"' if " " in a else a for a in command]
    header = textwrap.wrap("$ " + " ".join(shown), WIDTH, subsequent_indent="    ")
    font = ImageFont.truetype(next(f for f in FONTS if Path(f).exists()), SIZE)
    char_width, line_height = font.getlength("m"), SIZE + 6

    def lines(until, final):
        text = b"".join(c for t, c in chunks if t <= until).decode(errors="ignore")
        body = [w for line in text.splitlines() for w in textwrap.wrap(line, WIDTH) or [""]]
        return header + [""] + body + (["", *textwrap.wrap(stats, WIDTH)] if final else [])

    end = chunks[-1][0]
    size = (int(char_width * WIDTH) + 32, line_height * (len(lines(end, True)) + 2) + 24)
    note = f"playback slowed down {SLOWDOWN}x"

    def frame(until, final):
        image = Image.new("P", size, 0)
        image.putpalette([24, 26, 31, 220, 223, 228, 130, 137, 151, 126, 200, 140])
        draw = ImageDraw.Draw(image)
        draw.fontmode = "1"
        for i, line in enumerate(lines(until, final)):
            color = 3 if i < len(header) else 2 if line.startswith("[") else 1
            draw.text((16, 12 + i * line_height), line, fill=color, font=font)
        draw.text((16, size[1] - line_height - 8), note, fill=2, font=font)
        return image

    count = int(end * SLOWDOWN * 1000 / FRAME_MS) + 1
    frames = [frame(i * FRAME_MS / 1000 / SLOWDOWN, False) for i in range(count)] + [frame(end, True)]
    frames[0].save(ROOT / "docs/demo.gif", save_all=True, append_images=frames[1:],
                   duration=[FRAME_MS] * count + [5000], loop=0, optimize=False)
    print(b"".join(c for _, c in chunks).decode(), stats, sep="\n")


if __name__ == "__main__":
    main()
