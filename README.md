<div align="center">

# PR2 Algorithmic Manipulation

**From a point cloud to a physically executed pick, reorientation, and placement.**

RGB-D perception · Friction-cone optimization · Bi-RRT · MPC · Kalman estimation

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![MuJoCo](https://img.shields.io/badge/MuJoCo-4.0.1-00897B)
![License](https://img.shields.io/badge/License-Apache--2.0-blue)

![PR2 manipulation demo](docs/media/manipulation.gif)

*An actual simulation run, with a live object zoom and measured jaw forces.
Playback is 1.6× simulation time; controller and physics timing are unchanged.*

</div>

Robotics algorithms become more interesting when they have to work together.
This project connects perception, grasp reasoning, motion planning, estimation,
and feedback control in one MuJoCo manipulation system. A PR2 observes a lying
object, chooses a load-supporting grasp, pauses before contact, picks it up,
changes its position and orientation, and releases it upright at a visible target.
The object moves through physical contact throughout execution.

The motivation is to integrate ideas studied in the University of Michigan's
[EECS 465 / ROB 422: Introduction to Algorithmic Robotics](https://berenson.robotics.umich.edu/courses/fall2025iar/index.html).
The course covers planning, optimization, uncertainty, state estimation and
point-cloud processing. Here, those ideas share a task, a robot and a feedback
loop. This is an independent educational project, with no claimed university
affiliation or endorsement. Course lecture files and assignment solutions are
not included.

## The stack

```mermaid
flowchart LR
    A[RGB-D images] --> B[Point cloud + normals]
    B --> C[Friction-cone LP]
    C --> D[Grasp and stage endpoints]
    D --> E[IK → joint-space Bi-RRT]
    E --> F[Collision-checked timed trajectory]
    F --> G[MPC → arm torques]
    G --> H[MuJoCo contact dynamics]
    H --> A
    H --> I[Measured jaw forces → gripper PI]
    I --> H
    B --> J[Visual pose + hand encoders]
    J --> K[Hand-relative Kalman filter]
    K --> L[Slip monitor + endpoint correction]
    L --> D
```

| Topic | Role in the system |
|---|---|
| Point-cloud processing | Reconstruct visible surfaces, estimate normals and register object pose online. |
| Convex optimization | Screen sampled grasps for quasi-static force and moment balance with friction-cone LPs. |
| Motion planning | Solve endpoint IK, then use bidirectional RRT for **every arm movement**, including placement and visual corrections. |
| Predictive control | Track timed joint trajectories with a constrained inverse-dynamics MPC, solved using OSQP. |
| State estimation | Filter hand-relative object pose, reject isolated visual outliers and monitor persistent innovation changes. |
| Contact control | Maintain bilateral jaw contact using measured normal-force feedback. |

The execution sequence is **observe → approach → pregrasp pause → grasp → lift
→ relocate/reorient → place → release/retreat**. IK supplies joint-space goal
configurations; Bi-RRT supplies the paths between them. MPC tracks position and
velocity references along those paths. Gripper force control runs separately.

[Read the equations and pseudocode →](docs/METHODS.md)

[IEEE report (PDF)](report/main.pdf) · [Overleaf source ZIP](report/overleaf.zip)

The report covers the current stack, seven figures, mathematical formulations,
full-process pseudocode and measured validation, including contact-force overshoot.

## Run it

Tested on Linux with Python 3.11, MuJoCo 4.0.1 and an EGL-capable OpenGL driver.
From the downloaded or cloned repository:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tested.txt

# Random object; visible viewer; deliberately slow playback.
MUJOCO_GL=egl python -m mujoco_demo.demo --speed 0.6
```

`requirements-tested.txt` records the direct versions used for validation.
`requirements.txt` allows a wider dependency range, which has not been tested
exhaustively. An optional `python -m pip install -e .` installs the
`pr2-manipulate` command. On Linux without EGL, an available OSMesa backend can
be selected with `MUJOCO_GL=osmesa`; its system libraries must be installed.

```bash
# Reproduce the object featured in the GIF.
MUJOCO_GL=egl python -m mujoco_demo.demo --seed 4179554139

# Choose a family and a different placement target.
MUJOCO_GL=egl python -m mujoco_demo.demo --object cuboid --seed 5 \
  --target-xy 0.36 0.32 --target-yaw 90

# Headless run, with complete telemetry and physical acceptance checks.
MUJOCO_GL=egl python -m mujoco_demo.demo --no-gui --seed 4179554139 \
  --report outputs/run.json

# Inspect the point-cloud grasp analysis independently.
MUJOCO_GL=egl python -m mujoco_demo.point_cloud --grasp-analysis
```

Supported families are `cuboid`, `tapered_box`, `hexagonal_prism`,
`elliptic_prism`, and the original `cylinder` baseline. The default selects a
procedurally generated family. Reproduce the **same command and seed**: choosing
`--object` explicitly changes the random sampling sequence. Some random cases
can fail; the program reports failure rather than forcing a successful placement.

Default output goes to `outputs/`. Close the viewer to exit after placement.
Use `--speed 0.4` for slower playback. The physics timestep stays at 1 ms.
`--stop-on-slip` opts into stopping at a persistent suspected-slip alert;
default behavior logs the alert and continues existing endpoint correction.

## What has been measured

| Experiment | Observed result |
|---|---|
| Four family trials, seed 5 | 4/4 physical placements passed; XY error 0.5–9.6 mm, orientation error 0.05–1.30°. |
| Previously failing seed `4179554139` | 1.8 mm final XY error and 0.62° symmetry-aware orientation error. |
| Isolated seven-joint sinusoid benchmark | 0.0172 mrad position RMSE; MPC update/solve median 0.70 ms, p95 0.74 ms. |
| Synthetic noisy pose trace | Per-component position RMSE reduced from 1.005 to 0.340 mm before slip. |

These are small reproducible simulation experiments, not a large-scale success
rate or a hardware real-time guarantee. Perception, grasp search and planning
are slower than the isolated MPC solve. The synthetic detector uses a 20 Hz
camera model; its timing does not describe the integrated online camera rate.
See [validation details, assumptions and regeneration commands](docs/VALIDATION.md).

<details>
<summary>Tracking and slip-estimation plots</summary>

![MPC tracking benchmark](docs/media/mpc_tracking.png)
![Synthetic Kalman and slip detector validation](docs/media/slip_detection.png)

</details>

## Record a demo or run the checks

```bash
# Make the annotated MP4 and optimized README GIF from a new physical run.
MUJOCO_GL=egl python -m scripts.render_demo

# Full suite, including physical manipulation and rendering tests.
MUJOCO_GL=egl python -m unittest discover -s tests -v

# Compare all four generated families.
MUJOCO_GL=egl python -m mujoco_demo.evaluate_objects --seeds 5 --out outputs/evaluation
```

The rendering script writes measured metrics beside the video. It uses the
FFmpeg binary provided by `imageio-ffmpeg`; a separate FFmpeg installation is
not required. CI runs headlessly on Ubuntu.

## Scope and assumptions

This is a fixed-base, left-arm simulation of small convex objects, with known
mass and friction. RGB-D uses simulator segmentation and multiple virtual
views. The grasp score uses sampled candidates, approximate cloud geometry,
a uniform-density COM proxy and quasi-static load support; it is not a global
optimality or arbitrary force-closure guarantee. No external object library is
required.

Robot/table and carried-object collisions are checked. Robot self-collision is
disabled because the vendored proxies overlap around adjacent mechanisms.
MPC enforces joint, velocity, acceleration and torque bounds; collision checks
belong to the nominal planner and execution guards. The Kalman noise model is
heuristic. A slip alert indicates persistent relative-pose inconsistency;
visual bias can mimic it, and uniform-cylinder axial spin is unobservable.
Objects are physically carried without execution-time welds or pose resets.

## Repository map

```text
mujoco_demo/       Simulation, perception, grasping, planning and control
  assets/         Adapted scene and vendored PR2 model with its license
scripts/          Benchmarks, demo recording and clean-release packaging
tests/            Unit, rendering and physical execution regressions
docs/             Methodology, measured results and presentation media
report/           Compiled IEEE report, LaTeX/Overleaf source and figure scripts
```

Generated runs, local environments, credentials and historical development
artifacts are excluded from the public package. The original report and experiments
remain in the local ignored archive; the current IEEE report is in `report/`.

## Credits and license

Code is distributed under [Apache-2.0](LICENSE). The PR2 model is adapted from
[Vikash Kumar's PR2 MuJoCo models](https://github.com/vikashplus/pr2), retaining
its license and copyright notices. See [NOTICE](NOTICE) for attribution and
modification details. Procedural object geometry is generated by this project.
