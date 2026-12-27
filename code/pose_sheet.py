"""Build a vision contact sheet from the measured RGB-D samples, not from labels."""

from pathlib import Path
import argparse
from replay import frame, register, detect, ROOT
from PIL import Image, ImageDraw, ImageFont
from functools import lru_cache
import numpy as np


@lru_cache(None)
def font(size, bold):
    return ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans"
        + ("-Bold" if bold else "")
        + ".ttf",
        size,
    )


def sheet(folder, out):
    ink = "#F5F8FD"
    gray = "#BED2E0"
    mint = "#61E4C8"
    gold = "#FFCB6E"
    image = Image.new("RGB", (1640, 876), "#081824")
    draw = ImageDraw.Draw(image)

    def text(x, y, label, size, color=ink, bold=False):
        draw.text((x, y), label, font=font(size, bold), fill=color, anchor="lt")

    text(30, 24, "22    /    DOOSAN M1013     +     RGB-D", 18, mint, True)
    text(28, 56, "Tik va yotgan butilkalarni aniqlash", 36, ink, True)
    text(1170, 36, "◎  Ushlash markazi", 20, mint, True)
    text(1170, 67, "○  Qopqoq     →  Yo‘nalish", 20, gold, True)
    cal = register(*frame(folder, "board"))
    for i in range(10):
        x, y = 30 + 318 * (i % 5), 120 + 361 * (i // 5)
        rgb, depth = frame(folder, f"pick_{i + 1:02}")
        hit = detect(cal, rgb, depth)
        if not hit:
            raise ValueError(f"Missing pose at {i + 1}")
        axis = np.array(hit["uv"])
        u, v = np.rint(axis[1]).astype(int)
        # Fixed pixel scale, centred on measured grasp. Preserve the raw image axes.
        x0, y0 = u - 216, v - 190
        patch = (
            Image.fromarray(rgb)
            .crop((x0, y0, x0 + 432, y0 + 380))
            .resize((300, 264), Image.Resampling.LANCZOS)
        )
        image.paste(patch, (x, y))
        a, c, b = (axis - [x0, y0]) * [300 / 432, 264 / 380] + [x, y]
        if hit["pose"] == "upright":
            cap_radius = np.linalg.norm(b - a) / 2
            draw.ellipse(
                [tuple(c - cap_radius), tuple(c + cap_radius)], outline=gold, width=3
            )
        else:
            norm = (b - a) / np.linalg.norm(b - a)
            cross = np.array([-norm[1], norm[0]])
            draw.line([tuple(a), tuple(b)], fill=gold, width=3)
            draw.polygon(
                [
                    tuple(b),
                    tuple(b - 14 * norm + 7 * cross),
                    tuple(b - 14 * norm - 7 * cross),
                ],
                fill=gold,
            )
        for r, col, size in [(11, "#08212B", 6), (10, mint, 3)]:
            draw.ellipse([tuple(c - r), tuple(c + r)], outline=col, width=size)
        draw.rectangle((x, y + 264, x + 299, y + 341), fill="#142C3D")
        text(
            x + 12,
            y + 278,
            f"{i + 1:02}    /    " + ("A" if i % 2 == 0 else "B") + str(5 - i // 2),
            21,
            ink,
            True,
        )
        text(
            x + 195,
            y + 278,
            "TIK" if hit["pose"] == "upright" else f"{hit['yaw_deg']:.1f}°",
            21,
            gold,
            True,
        )
        xx, yy = hit["xy_mm"]
        text(x + 12, y + 311, f"X {xx:.1f}     Y {yy:+.1f} mm", 17, gray)
    text(
        30,
        849,
        "ISAAC SIM 4.5     /     Kamera kadri: 800 × 600 px     /     X va Y robot bazasiga nisbatan     /     Har bir siklning beshinchi kadridan",
        16,
        gray,
    )
    image.save(out, quality=95, subsampling=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("wrist_poses.jpg"))
    a = p.parse_args()
    sheet(ROOT / "results" / f"seed_{a.seed}", a.out)
