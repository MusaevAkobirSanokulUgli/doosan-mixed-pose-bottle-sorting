# Mixed-Pose Bottle Sorting with a Doosan M1013

Bottles arrive on a conveyor either standing or lying down, at random positions and angles. A Doosan M1013 recognizes each pose, chooses a matching grasp, turns fallen bottles upright and fills a 2 × 5 tray.

[![Demo](media/demo.gif)](https://cdn.jsdelivr.net/gh/MusaevAkobirSanokulUgli/doosan-mixed-pose-bottle-sorting@main/videos/Sort10_seed42.mp4)

**[Watch the full video](https://cdn.jsdelivr.net/gh/MusaevAkobirSanokulUgli/doosan-mixed-pose-bottle-sorting@main/videos/Sort10_seed42.mp4)** · [Side-by-side view of the two grasp strategies](https://cdn.jsdelivr.net/gh/MusaevAkobirSanokulUgli/doosan-mixed-pose-bottle-sorting@main/videos/Grasps_seed42.mp4)

![Isaac Sim](https://img.shields.io/badge/Isaac_Sim-4.5-76B900) ![Python](https://img.shields.io/badge/Python-3-3776AB) ![Validation](https://img.shields.io/badge/validation-simulation-555)

## The problem

A single taught grasp cannot handle both poses. The robot has to decide from the image how to approach each bottle, and which way a fallen one points.

## How it works

```mermaid
flowchart LR
    S0["Wrist RGB-D"] --> S1
    S1["Standing or fallen"] --> S2
    S2["Position and axis estimate"] --> S3
    S3["Side or top grasp"] --> S4
    S4["Proof lift and reorient"] --> S5
    S5["Upright placement"]
```

## Engineering highlights

- **Two perception routes.** Standing bottles are located from the cap. Fallen ones use a learned color model, a cylinder fit on depth, and the cap to resolve direction.
- **Pose-dependent grasping.** Side approach for standing bottles; top grasp across the axis, then reorientation, for fallen ones.
- **Consistency gate.** Five fresh frames must agree with the detection that stopped the belt, or the robot does not move.
- **Physical proof.** Both jaws must touch and a 32 mm test lift must succeed before transfer.

## Results

| Batch | Standing / fallen | Placed upright | Max vision error | Max placement error | Simulated time |
|---|---:|---:|---:|---:|---:|
| Seed 42 | 5 / 5 | 10 / 10 | 1.37 mm | 1.55 mm | 192.2 s |
| Seed 73 | 5 / 5 | 10 / 10 | 1.34 mm | 0.97 mm | 192.0 s |

| Metric | Result |
|---|---|
| Bottles placed upright | 20 / 20 over 2 batches |
| Offline tests | 30 / 30 |

All figures come from the logs in the `results` folder.

## Scope and limitations

Two simulated batches of identical, spaced bottles. Tilted, overlapping or transparent bottles and other sizes were not tested. The gripper is a virtual design. The color model is reused from an earlier project.

## Running it

**Offline checks (any laptop, no GPU or Isaac Sim)**

```bash
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-offline.txt usd-core==26.11
python code/replay.py --seed 42
python code/replay.py --seed 73
python code/test_sorter.py
python code/check_scene.py
```

**Full simulation** needs Ubuntu 22.04, an NVIDIA RTX GPU, Isaac Sim 4.5 standalone and FFmpeg. NumPy, SciPy, OpenCV (with `aruco`) and Pillow must be available in the Isaac Python environment. Developed on an RTX A6000.

```bash
export ISAAC_SIM_ROOT=/path/to/isaac-sim-standalone-4.5.0-linux-x86_64
bash RUN_DEMO.sh --seed 42 --record
bash RUN_DEMO.sh --randomize --record   # new random batch
```

## Repository guide

| Path | Contents |
|---|---|
| `code/vision.py` | Pose classification and localization |
| `code/demo.py, code/plc.py` | Cycle control and conveyor logic |
| `code/geometry.py, code/cell.py` | Kinematics, motion, contacts |
| `code/test_sorter.py` | Offline test suite |
| `isaac_sim/` | Start and end USD scenes for both batches |
| `results/` | Frames, events and per-bottle metrics |

## Third-party components

Robot geometry comes from the official [Doosan Robotics repository](https://github.com/DoosanRobotics/doosan-robot2) under BSD-3-Clause (`isaac_sim/DOOSAN_LICENSE.txt`).

## Author

**Akobir Musaev**, Physical AI and robotics developer. [More projects on GitHub](https://github.com/MusaevAkobirSanokulUgli)
