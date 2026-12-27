"""Align two actual grasps by their measured CONTACT timestamps and encode a short clip."""

from pathlib import Path
import json
import argparse
import subprocess
from functools import lru_cache

import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(None)
def font(size, bold):
    suffix = "-Bold" if bold else ""
    return ImageFont.truetype(
        f"/usr/share/fonts/truetype/dejavu/DejaVuSans{suffix}.ttf", size
    )


def render(seed):
    base = ROOT / "results" / f"seed_{seed}"
    events = json.loads((base / "events.json").read_text())
    metrics = json.loads((base / "metrics.json").read_text())
    t0 = next(row["t"] for row in events if row["event"] == "CALIBRATED")
    source = ROOT / "videos" / f"Sort10_seed{seed}.mp4"
    destination = ROOT / "videos" / f"Grasps_seed{seed}.mp4"
    if not source.is_file():
        raise ValueError("Record this seed first")
    cameras = []
    for pose in ("fallen", "upright"):
        row = next(row for row in metrics["cycles"] if row["pose"] == pose)
        slot = row["slot"]
        clock = {v["event"]: v["t"] for v in events if v["slot"] == slot}
        video = cv2.VideoCapture(str(source))
        if (
            not video.isOpened()
            or video.get(5) != 20
            or (int(video.get(3)), int(video.get(4))) != (1440, 864)
        ):
            raise ValueError("Expected a 1440 x 864, 20 fps run")
        # The first encoded frame is 24 physics ticks after calibration.
        start = round((clock["CONTACT"] - t0) * 10) - 1 - 50
        video.set(cv2.CAP_PROP_POS_FRAMES, start)
        cameras.append((video, row, clock))
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1600x900",
            "-r",
            "20",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "5",
            "-crf",
            "17",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(destination),
        ],
        stdin=subprocess.PIPE,
    )
    pale = "#EDF5F7"
    muted = "#AEC3CF"
    try:
        for i in range(150):
            image = Image.new("RGB", (1600, 900), "#081723")
            draw = ImageDraw.Draw(image)

            def text(x, y, s, n, col=pale, b=True, right=False):
                draw.text(
                    (x, y), s, fill=col, font=font(n, b), anchor="rt" if right else "lt"
                )

            text(28, 24, "22    /    DOOSAN M1013       +       RGB-D", 20, "#61E4C8")
            text(
                1572,
                24,
                "ISAAC SIM 4.5      /      RTX A6000      /      2×",
                20,
                muted,
                True,
                True,
            )
            draw.line((28, 67, 1572, 67), fill="#314452", width=2)
            for j, (video, row, clock) in enumerate(cameras):
                ok, frame = video.read()
                if not ok:
                    raise ValueError("Truncated video")
                x = 28 + j * 784
                color = "#FFC56D" if not j else "#61E4C8"
                ts = clock["CONTACT"] + (i - 50) / 10
                text(x, 93, ["Yotgan butilka", "Tik butilka"][j], 35)
                text(
                    x + 760,
                    102,
                    ["Tepadan ushlash", "Yonidan ushlash"][j],
                    24,
                    color,
                    True,
                    True,
                )
                live = cv2.cvtColor(frame[89:809, 20:980], cv2.COLOR_BGR2RGB)
                image.paste(
                    Image.fromarray(live).resize((760, 570), Image.Resampling.LANCZOS),
                    (x, 151),
                )
                draw.rectangle((x, 721, x + 759, 823), fill="#12293A")
                label = "Konveyerni to‘xtatish"
                for name, stage in [
                    ("ZERO_SETTLED", "Holatni aniqlash"),
                    ("MEASURED", "Ushlash nuqtasiga kelish"),
                    ("CONTACT", "Ikki jag‘ bilan ushlash"),
                    ("LIFT", "Tik holda olib o‘tish" if j else "Ko‘tarish va tiklash"),
                    ("UPRIGHT", "Joyiga tushirish"),
                    ("LOWER", "Jag‘larni ochish"),
                    ("OPEN", "Orqaga chekinish"),
                ]:
                    if ts >= clock[name] - 1e-6:
                        label = stage
                text(x + 20, 740, label, 24, color)
                text(
                    x + 20,
                    783,
                    f"X {row['pose_mm'][0]:.1f}     Y {row['pose_mm'][1]:+.1f}     Z {row['grasp_z_mm']:.0f} mm",
                    20,
                    muted,
                    False,
                )
                text(x + 739, 782, f"Sikl {row['slot']:02}", 20, pale, True, True)
            text(
                28,
                849,
                "Bitta partiyadagi ikki sikl jag‘lar yopilgan payt bo‘yicha moslashtirildi.",
                19,
                muted,
                False,
            )
            text(1572, 848, f"{(i - 50) / 10:+.1f} s", 20, pale, True, True)
            if i == 49:
                image.save(
                    ROOT / "documentation/images/grasp_comparison.jpg", quality=94
                )
            proc.stdin.write(image.tobytes())
    finally:
        for video, _, _ in cameras:
            video.release()
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Encoder failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    render(parser.parse_args().seed)
