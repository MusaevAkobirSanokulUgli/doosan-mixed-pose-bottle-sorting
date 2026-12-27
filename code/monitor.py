"""Synchronous render capture, encoded at 2x simulation time. No synthetic robot poses."""

from geometry import ROOT, SLOTS
from PIL import Image, ImageDraw, ImageFont
from functools import lru_cache
import numpy as np
import subprocess, cv2


@lru_cache(None)
def font(n, b=False):
    return ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans" + ("-Bold" if b else "") + ".ttf",
        n,
    )


BG = "#091621"
PANEL = "#102537"
INK = "#F1F6FC"
MINT = "#5DE0C0"
MUTED = "#A4BBCD"
GOLD = "#FFC975"


class Monitor:
    def __init__(self, s):
        self.s = s
        self.frame = 0
        self.last = None
        self.keys = set()
        self.filename = ROOT / "videos" / f"Sort10_seed{s.out.name.split('_')[-1]}.mp4"
        self.proc = subprocess.Popen(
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
                "1440x864",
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
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self.filename),
            ],
            stdin=subprocess.PIPE,
        )
        s.o.point(s.o.detail, [0.78, -0.365, 0.895], [0.78, -0.32, 0.105])

    def __call__(self, w):
        self.frame += 1
        if self.frame % 24:
            return
        s = self.s
        o = s.o
        phase = s.phase
        i = w.index
        n = len(s.results)
        mode = "wide"
        if phase in ["Grip", "Proof lift"]:
            mode = "grip"
        if phase in ["Release", "Verified", "Tray complete"]:
            mode = "shelf"
        if phase in ["Reorient", "Transfer"]:
            mode = "carry"
        if phase == "Infeed":
            mode = "feed"
        if mode != self.last:
            if mode == "feed":
                # Reveal the physical queue while the belt advances.
                o.point(o.view, [0.12, -0.66, 0.64], [1.30, 0.055, 0.06])
            if mode == "wide":
                o.overview()
            if mode == "grip":
                x, y = np.array(s.hit["xy_mm"]) * 0.001
                o.point(o.view, [x + 0.26, y - 0.34, 0.245], [x, y, 0.093])
            if mode == "shelf":
                o.point(o.view, [1.17, -1.13, 0.72], [0.784, -0.312, 0.107])
            if mode == "carry":
                o.point(o.view, [1.63, -1.12, 0.82], [0.72, -0.12, 0.317])
            self.last = mode
            o.render(8)
        o.render(2)
        main = o.main()
        img = Image.new("RGB", (1440, 864), BG)
        dr = ImageDraw.Draw(img)

        def label(x, y, t, size=18, col=INK, bold=False, right=False):
            dr.text(
                (x, y),
                str(t),
                font=font(size, bold),
                fill=col,
                anchor="rt" if right else "lt",
            )

        label(
            23,
            16,
            "22     /     ROBOT VISION                                     DOOSAN  M1013     +     PARALLEL GRIPPER",
            15,
            MINT,
            True,
        )
        label(22, 40, "Mixed bottle sorting", 32, INK, True)
        up = sum(entry["pose"] == "upright" for entry in s.results)
        label(490, 48, f"{up} upright    /    {n - up} fallen", 18, MINT, True)
        label(978, 43, f"{w.step / 240:06.1f} s    /    2×", 20, MUTED, False, True)
        label(1000, 19, "TRAY  OCCUPANCY", 15, MUTED, True)
        label(1418, 17, f"{n:02} / 10", 28, MINT, True, True)
        for j in range(10):
            x = 1000 + 42 * j
            dr.rounded_rectangle(
                (x, 53, x + 37, 66), 3, MINT if j < n else GOLD if j == i else PANEL
            )
        img.paste(Image.fromarray(main), (20, 89))
        dr.rectangle((1000, 89, 1419, 808), fill=PANEL)
        if phase in [
            "Reorient",
            "Transfer",
            "Lower",
            "Release",
            "Retract",
            "Verified",
            "Tray complete",
        ]:
            raw = np.ascontiguousarray(o.detail.get_rgba()[:, :, :3])
            title = "TRAY CAMERA"
        elif phase in ["Approach", "Grip", "Proof lift", "Lift"]:
            raw = s.frozen.copy()
            title = "WRIST  /  LAST MEASUREMENT"
            u, v, tip = np.rint(s.hit["uv"]).astype(int)
            if s.hit["pose"] == "upright":
                cv2.circle(
                    raw,
                    tuple(v),
                    int(np.linalg.norm(u - tip) / 2),
                    (255, 221, 67),
                    4,
                    cv2.LINE_AA,
                )
            else:
                cv2.arrowedLine(
                    raw,
                    tuple(u),
                    tuple(tip),
                    (255, 221, 67),
                    4,
                    cv2.LINE_AA,
                    tipLength=0.10,
                )
            cv2.circle(raw, tuple(v), 15, (0, 25, 34), 5, cv2.LINE_AA)
            cv2.circle(raw, tuple(v), 14, (70, 255, 180), 3, cv2.LINE_AA)
        else:
            raw = np.ascontiguousarray(o.cam.get_rgba()[:, :, :3])
            title = "WRIST  /  RGB-D"
        img.paste(
            Image.fromarray(raw).resize((420, 315), Image.Resampling.LANCZOS),
            (1000, 89),
        )
        dr.rectangle((1000, 404, 1419, 440), fill="#1B3B4D")
        label(1016, 415, title, 14, MINT, True)
        label(1018, 466, f"{i + 1:02}   /   " + phase, 25, INK, True)
        hit = s.hit
        measured = hit and phase != "Braking"
        xy = hit["xy_mm"] if measured else None
        rows = [
            (
                "Conveyor",
                f"{1000 * s.speed:.0f} mm/s" if s.speed > 0.0001 else "Stopped",
            ),
            ("Body X / Y", f"{xy[0]:.1f} / {xy[1]:.1f} mm" if xy else "Scanning"),
            (
                "Input pose",
                (
                    "Upright"
                    if hit["pose"] == "upright"
                    else f"Fallen   {hit['yaw_deg']:.1f}°"
                )
                if measured
                else "—",
            ),
            (
                "Grasp",
                (
                    "Side   /   Z 94 mm"
                    if hit["pose"] == "upright"
                    else "Top   /   Z 32 mm"
                )
                if measured
                else "—",
            ),
            ("Jaw contact", ["Open", "Left", "Right", "Both"][w.touch]),
            ("Destination", f"{'A' if i % 2 == 0 else 'B'}{5 - i // 2}"),
            ("Calibration RMS", f"{s.cal.audit['rms_3d_mm']:.2f} mm"),
        ]
        for k, (key, value) in enumerate(rows):
            y = 519 + k * 40
            dr.line((1018, y - 12, 1399, y - 12), fill="#264153")
            label(1018, y, key, 17, MUTED)
            label(1399, y, value, 18, MINT if value == "Both" else INK, True, True)
        label(23, 829, "ISAAC SIM 4.5      /      PHYSX   240 Hz", 15, MUTED, True)
        label(
            1418,
            829,
            "ChArUco     /     RGB-D CYLINDER FIT     /     TWO-JAW CONTACT",
            15,
            MUTED,
            True,
            True,
        )
        if (
            i in [0, 1, 4, 9]
            and phase
            in [
                "Grip",
                "Infeed",
                "Transfer",
                "Measure",
                "Release",
                "Reorient",
                "Approach",
                "Tray complete",
                "Calibration",
            ]
            and (i, phase) not in self.keys
        ):
            img.save(
                ROOT
                / "documentation/images"
                / f"{i + 1:02}_{phase.replace(' ', '_')}.jpg",
                quality=94,
            )
            self.keys.add((i, phase))
        self.proc.stdin.write(img.tobytes())

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait():
            raise RuntimeError("Video encoding failed")
