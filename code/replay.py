"""Laptop replay and consistency audit. No Isaac or hardware access."""

from vision import register, detect, ROOT, np
import json, argparse


def frame(folder, name):
    with np.load(folder / (name + ".npz"), allow_pickle=False) as a:
        return [a[key] for key in ("rgb", "d", "K") if key in a]


def replay(folder):
    data = json.loads((folder / "metrics.json").read_text())
    events = json.loads((folder / "events.json").read_text())
    with np.load(folder / "contacts.npz") as a:
        history = a["touch"]
        hz = int(a["hz"])
    cal = register(*frame(folder, "board"))
    rows = []
    if not (len(data["final"]) == len(data["cycles"]) == data["filled"] == 10):
        raise ValueError("Incomplete ten-bottle run")
    layout = next(r["feed"] for r in events if r["event"] == "INFEED_LAYOUT")
    if len(layout) != 10 or sum(r["pose"] == "upright" for r in data["cycles"]) != 5:
        raise ValueError("Expected five upright and five fallen inputs")
    for i, record in enumerate(data["cycles"], 1):
        subset = [r for r in events if r["slot"] == i]
        names = [r["event"] for r in subset]
        order = [
            "ARM_CLEAR",
            "STOP_REQ",
            "ZERO_SETTLED",
            "FIVE_FRAMES",
            "MEASURED",
            "CONTACT",
            "LIFT",
            "UPRIGHT",
            "LOWER",
            "OPEN",
            "PLACED",
        ]
        if [n for n in names if n in order] != order or "FAULT" in names:
            raise ValueError(f"Event sequence at {i}")
        e = {r["event"]: r for r in subset}
        if e["ZERO_SETTLED"]["t"] - e["ZERO_SETTLED"]["zero_s"] < 0.2999:
            raise ValueError("Belt not settled")
        fresh = e["FIVE_FRAMES"]["frames"]
        if (
            len(fresh) != 5
            or np.max(np.ptp([a["xy_mm"] for a in fresh], axis=0)) >= 1.5
        ):
            raise ValueError("Unstable sample")
        detection = detect(cal, *frame(folder, f"pick_{i:02}"))
        if detection is None:
            raise ValueError(f"No RGB-D pose for slot {i}")
        deviation = np.linalg.norm(np.array(record["pose_mm"]) - detection["xy_mm"])
        # The independent scene layout is used only during post-run checks.
        pose = "upright" if layout[i - 1]["xyz_m"][2] > 0.07 else "fallen"
        if not all(
            s["pose"] == pose
            for s in [*fresh, detection, record, e["STOP_REQ"]["pose"], e["MEASURED"]]
        ):
            raise ValueError(f"Pose changed or was misclassified at {i}")
        upright = pose == "upright"
        z = 94 if upright else 32
        if upright:
            if any(s["yaw_deg"] is not None for s in [*fresh, detection, record]):
                raise ValueError("Unobservable axial yaw")
            angle = None
        else:
            angle = abs((record["yaw_deg"] - detection["yaw_deg"] + 180) % 360 - 180)
            if np.ptp(np.unwrap(np.deg2rad([s["yaw_deg"] for s in fresh]))) >= 0.02:
                raise ValueError("Unstable cap direction")
        if (
            record["grasp_z_mm"] != z
            or abs(e["CONTACT"]["tcp_mm"][2] - z) > 2
            or abs(e["CONTACT"]["axis"][2] - int(upright)) > 0.015
            or e["CONTACT"]["bilateral"] < 44
            or e["LIFT"]["bilateral"] < 44
            or e["UPRIGHT"]["axis"][2] < 0.985
            or record["stop_count"] != 1
        ):
            raise ValueError(f"Grasp audit failed at {i}")
        start, end = [round(e[key]["t"] * hz) for key in ("LIFT", "LOWER")]
        ratio = float((history[start:end] == 3).mean())
        if not (
            deviation < 1.5
            and (angle is None or angle < 1.2)
            and end <= len(history)
            and ratio > 0.95
            and e["LIFT"]["xyz"][2] > z + 22
            and e["OPEN"]["bilateral"] == 0
            and record["slot"] == i
        ):
            raise ValueError(f"Pose/contact check failed for {i}")
        final = data["final"][i - 1]
        if not (
            final["slot"] == i
            and final["upright"] > 0.995
            and final["xy_error_mm"] < 12
            and abs(final["xyz_mm"][2] - 94) < 2
        ):
            raise ValueError(f"Placement check failed for {i}")
        rows.append(
            dict(
                slot=i,
                vision_xy_delta_mm=round(float(deviation), 4),
                pose=pose,
                grasp_z_mm=z,
                yaw_delta_deg=None if angle is None else round(angle, 4),
                bilateral_ratio=round(ratio, 5),
                slot_error_mm=round(final["xy_error_mm"], 3),
            )
        )
    return dict(mode="offline", seed=data["seed"], verified=len(rows), rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    print(json.dumps(replay(ROOT / "results" / f"seed_{a.seed}"), indent=2))
