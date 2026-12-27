"""OpenUSD structural and endpoint validation. Run with standalone usd-core + numpy."""

from pathlib import Path
import json
import numpy as np
from pxr import Usd, UsdUtils, UsdPhysics, UsdGeom


def check(root, final, folder="isaac_sim"):
    path = root / folder / ("completed.usdc" if final else "scene.usdc")
    stage = Usd.Stage.Open(str(path))
    layers, assets, missing = UsdUtils.ComputeAllDependencies(str(path))
    if (
        missing
        or UsdGeom.GetStageMetersPerUnit(stage) != 1
        or UsdGeom.GetStageUpAxis(stage) != "Z"
    ):
        raise ValueError("Check scene units and assets")
    prims = list(stage.Traverse())
    hinges = [p.GetName() for p in prims if p.IsA(UsdPhysics.RevoluteJoint)]
    jaws = [p.GetName() for p in prims if p.IsA(UsdPhysics.PrismaticJoint)]
    cams = [str(p.GetPath()) for p in prims if p.IsA(UsdGeom.Camera)]
    if len(hinges) != 6 or sorted(jaws) != ["Jaw_L", "Jaw_R"] or len(cams) != 3:
        raise ValueError("Incorrect robot/sensor assembly")
    for p in prims:
        if p.IsA(UsdPhysics.Joint) and any(
            "Bottle_" in str(rel.GetTargets()) for rel in p.GetRelationships()
        ):
            raise ValueError("Unwanted payload joint")

    def pose(path):
        return np.asarray(
            UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()
            )
        ).T

    flange = "/World/Doosan/flange_link"
    wrist = np.linalg.inv(pose(flange)) @ pose(flange + "/RGBD/Imager")
    if not np.allclose(wrist[:3, 3], [0, 0.099, 0.054], atol=0.0001):
        raise ValueError("Wrist pose")
    entries = []
    for i in range(10):
        base = f"/World/Bottle_{i:02}"
        b = stage.GetPrimAtPath(base)
        shell = stage.GetPrimAtPath(base + "/ContactShell")
        if not (
            b.HasAPI(UsdPhysics.RigidBodyAPI)
            and shell.HasAPI(UsdPhysics.CollisionAPI)
            and not b.GetAttribute("physics:kinematicEnabled").Get()
        ):
            raise ValueError("Non-dynamic bottle")
        t = pose(base)
        pos = t[:3, 3] * 1000
        # Derive assigned slot from the centre lines of its four painted borders.
        center = (
            np.mean(
                [
                    pose(f"/World/Station/Cell_{i:02}_{k}_{j}")[:2, 3]
                    for k in (0, 2)
                    for j in (0, 1)
                ],
                axis=0,
            )
            * 1000
        )
        if final:
            if not (
                np.linalg.norm(pos[:2] - center) < 12
                and abs(pos[2] - 94) < 2
                and t[2, 2] > 0.995
            ):
                raise ValueError(f"Slot {i + 1} is not occupied upright")
        elif not (
            0.43 < t[0, 3] < 5.0
            and -0.125 < t[1, 3] < 0.185
            and (
                (abs(t[2, 2]) < 0.05 and abs(pos[2] - 32) < 2)
                or (t[2, 2] > 0.995 and abs(pos[2] - 94) < 2)
            )
        ):
            raise ValueError(f"Invalid infeed pose {i + 1}")
        entries.append(
            dict(
                bottle=i + 1,
                xyz_mm=pos.round(2).tolist(),
                upright=round(float(t[2, 2]), 6),
                slot_xy_mm=center.round(2).tolist(),
            )
        )
    if not final:
        seed = 73 if folder.endswith("73") else 42
        records = json.loads(
            (root / "results" / f"seed_{seed}" / "metrics.json").read_text()
        )["cycles"]
        labels = ["upright" if row["upright"] > 0.995 else "fallen" for row in entries]
        if labels.count("upright") != 5 or [r["pose"] for r in records] != labels:
            raise ValueError("Mixed infeed does not match camera measurements")
    return dict(
        file=path.name,
        prims=len(prims),
        dependencies=[Path(str(a)).name for a in assets],
        missing=list(missing),
        arm=hinges,
        jaws=jaws,
        cameras=cams,
        flange_camera_mm=(wrist[:3, 3] * 1000).round(2).tolist(),
        bottles=entries,
    )


if __name__ == "__main__":
    directory = Path(__file__).resolve().parents[1]
    print(
        json.dumps(
            {
                folder: [check(directory, k, folder) for k in [False, True]]
                for folder in ("isaac_sim", "isaac_sim/seed_73")
            },
            indent=2,
        )
    )
