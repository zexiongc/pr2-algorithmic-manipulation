# Validation and reproducibility

## Release verification

The full headless suite passed **60 tests in 170 seconds** on the release-preparation
machine. It includes real rendering, initial collision checks, force-load scaling,
Bi-RRT path checks, MPC feasibility/tracking, stale-camera guards, symmetry-aware
pose estimation, synthetic slip cases and physical end-to-end manipulation.
CI is provided; hosted GitHub Actions execution has not yet been verified.

```bash
MUJOCO_GL=egl python -m unittest discover -s tests -v
```

Tests use the actual dynamics and renderer where relevant. Passing them does not
establish safety on physical hardware or across arbitrary object geometries.

## Measured system trials

The retained [system results](results/system_validation.json) describe four
separate family trials with seed 5 and a reproduction of the formerly failing
random seed `4179554139`. Those measurements were recorded before release-only
cleanup and presentation changes. Historical full traces are preserved locally
in the ignored archive; compact summaries are included in the public repository.

| Family, explicit `--object`, seed 5 | XY error | Orientation error | Simulation duration |
|---|---:|---:|---:|
| Cuboid | 6.04 mm | 0.051° | 62.5 s |
| Tapered box | 9.57 mm | 0.250° | 62.4 s |
| Hexagonal prism | 0.50 mm | 0.236° | 69.2 s |
| Elliptic prism | 8.55 mm | 1.302° | 64.9 s |

Four successes in four trials is a small regression set, not a statistical success
rate. Acceptance requires XY error <20 mm, symmetry-aware orientation error <8°,
height error <5 mm and final linear speed <0.01 m/s, all measured after settling.
Symmetry means equivalent orientations are accepted; uniform-cylinder yaw is
not an observable task orientation.

Reproduce the commands, including whether `--object` was specified:

```bash
MUJOCO_GL=egl python -m mujoco_demo.evaluate_objects --seeds 5 --out outputs/evaluation
MUJOCO_GL=egl python -m mujoco_demo.demo --no-gui --seed 4179554139 \
  --report outputs/reported_seed.json
```

The asynchronous camera worker depends on scheduling and available CPU/GPU
resources. A seed fixes object sampling but does not guarantee bit-identical
camera delivery or closed-loop trajectories. Record software versions, hardware
and scheduling conditions for comparisons.

## Computation and tracking

The [isolated MPC benchmark](results/mpc_tracking.json) applies seven simultaneous
sinusoidal references for 4 seconds with noiseless joint feedback. Excluding the
first 0.5 seconds, aggregate joint RMSE was **1.72e-5 rad**, with 40.8 N·m peak
motor torque. The measured QP update-and-solve time was median **0.701 ms**, p95
**0.743 ms**, maximum **2.262 ms**, over 400 solves.

These are local wall-clock measurements from an isolated simulation benchmark,
not hardware real-time guarantees. Concurrent perception increases timing and
outliers. The four complete trials took roughly 69–75 wall seconds each;
perception median processing times were 419–625 ms and p95 1.54–2.27 s, mixing
more expensive search frames and cheaper held/released updates. That workload
runs asynchronously. Neither initial grasp search nor motion planning is
claimed to run at the 100 Hz MPC rate.

```bash
MUJOCO_GL=egl python -m scripts.benchmark_tracking
```

![Tracking benchmark](media/mpc_tracking.png)

## Estimation and suspected slip

The [synthetic trace](results/slip_synthetic.json) uses 20 Hz pose measurements,
1 mm per-axis position noise, 0.5° rotation-vector noise, a single isolated
outlier and a persistent 15 mm / 15° relative-pose jump. The per-component
position RMSE before slip, excluding startup and the deliberate outlier, fell
from **1.005 mm to 0.340 mm**. The isolated outlier did not trigger an event.
Persistent change was confirmed after 50 ms in capture time; including the
modeled 200 ms delivery delay, availability latency was 250 ms.

This synthetic timing does **not** represent the integrated camera, which
submits snapshots every 0.5 simulated seconds and may drop queued snapshots.
The covariance is heuristic, not a calibrated false-alarm model.

In the previously failing random seed, the estimated change was 15.9 mm / 12.8°;
a nearest-sample ground-truth audit found 16.3 mm / 13.7°. Ground truth was used
only for evaluation. Existing visual endpoint correction brought final error
to 1.8 mm / 0.62°. This is one inspected event, not a detector precision/recall
study. A new recording's own measurements are in `results/showcase.json`.

```bash
python -m scripts.benchmark_slip
```

![Synthetic slip trace](media/slip_detection.png)

## Recording provenance

`python -m scripts.render_demo` records a new physical run with seed
`4179554139`, using the default random-family selection. The MP4 is encoded
from the actual simulation frames, then converted to a palette-optimized GIF.
Stage captions, jaw force values, elapsed simulation time and a magnified
object crop are presentation overlays. Playback speed changes video timing;
it does not change the 1 ms physics step, 100 Hz MPC update or trajectory timing.
The video has not been synthesized or stitched from different successful runs.
