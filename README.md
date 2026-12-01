# Camera-based AEB with YOLO, validated in CARLA

Autonomous Emergency Braking (AEB) driven by a single front camera:
a pretrained **YOLO** detector finds cars and pedestrians, a **monocular range
estimator** turns boxes into distances, a **Kalman tracker** estimates closing
speed and target deceleration, and a **TTC-based state machine** decides between
forward-collision warning, partial braking and full braking.

The function is validated **scenario by scenario** against Euro NCAP-style test
cases (car-to-car rear, braking lead vehicle, crossing pedestrians, false-positive
checks): in closed loop in **CARLA** with real YOLO inference, and in a
GPU-free kinematic simulation that runs 3,000 randomised test runs in about 30 seconds and
gates every commit in CI.

![Example runs](docs/img/timeseries.png)

## Results (kinematic validation, 20 randomised runs per scenario)

| Scenario family | Test speeds | Baseline result |
|---|---|---|
| CCRs: stationary car ahead | 20–80 km/h | avoided in 96 % of runs; at 80 km/h some runs mitigated (mean impact 4 km/h) |
| CCRm: slower car ahead (20 km/h) | 40–80 km/h | 100 % avoided |
| CCRb: lead car brakes at 2 / 6 m/s² | 50 km/h, 12 / 40 m gap | 100 % avoided |
| CPNA / CPFA: crossing pedestrian (near / far side) | 20–60 km/h | 100 % avoided |
| False-positive checks: car in adjacent lane, pedestrian on the kerb | 30–80 km/h | 0 false activations in 80 runs |

Full report with per-scenario tables, ablations and perception accuracy:
**[docs/validation_report.md](docs/validation_report.md)**

### What the validation changed in the design

The test suite was used to drive the design, not just to sign it off. These
findings came out of failed runs:

1. **Monocular range noise creates phantom closing speeds.** At 60 m a 1.5 px box
   error is several metres of range. A simple alpha-beta filter turned that into
   phantom range rates of 50–200 m/s and false braking in the adjacent-lane test. Fix: a
   Kalman filter whose measurement noise is *propagated from camera geometry* per
   detection, ego acceleration as a known input, and a rule that a track may only
   trigger braking once its closing speed is known within 15 %.
2. **Releasing the brake on TTC makes the car creep into the obstacle.** TTC grows
   as the car slows, so the brake released early and the car rolled on at walking
   pace. Fix: once braking, the brake stays on until relative motion has stopped.
3. **A constant-velocity model misses a braking lead car (CCRb 12 m / 6 m/s²: 10/10 failed).**
   Fix: the range filter also estimates target acceleration; an *enhanced TTC* and
   required deceleration account for the lead braking until it stops → 20/20 avoided.
4. **Nose-dive under braking biases the ground-plane range.** At 9 m/s² the car pitches
   ~1.3° nose-down; the flat-road model then overestimated a 15 m gap by 2–5 m, right
   when it matters. Fix: pitch compensation from measured deceleration
   (ablation: CCRs avoided 93 % → 96 %, CCRb failures 1 → 0).
5. **Fusing two range methods beats either alone.** Ground-plane is precise up close,
   known-object-height is more robust far away. Inverse-variance fusion: CCRb
   failures drop from 14 (known height only) to 0.

## How it works

```mermaid
flowchart LR
    A[RGB camera<br/>CARLA / webcam] --> B[YOLOv8n<br/>COCO pretrained]
    B --> C[Monocular range<br/>ground plane + known height<br/>inverse-variance fusion]
    C --> D[Kalman tracker<br/>range, closing speed,<br/>target accel, lateral]
    D --> E[AEB state machine<br/>TTC + required decel]
    E -->|brake 0 / 0.4 / 1.0| F[Vehicle]
    F -->|speed, decel| C
    F -->|speed, decel| D
```

| Stage | Key idea | Code |
|---|---|---|
| Detection | Ultralytics YOLO, filtered to person / bicycle / car / motorcycle / bus / truck | `aeb/perception.py` |
| Range | Pinhole model from FOV. Ground plane: bottom edge of the box on a flat road. Known height: `d = f·H/h`. Each comes with a propagated σ; fused by inverse variance; pitch-compensated | `aeb/perception.py` |
| Tracking | Per object: 3-state range KF (range, rate, target accel, ego accel as input) + 2-state lateral KF; Mahalanobis gating; 3 consecutive hits to confirm | `aeb/tracker.py` |
| Decision | OFF → FCW (TTC < 2.6 s) → partial 40 % (TTC < 1.6 s) → full (TTC < 0.9 s **or** required decel > 7.2 m/s²). In-path corridor + crossing prediction for pedestrians. Brake latched until relative motion stops | `aeb/controller.py` |
| Scenarios | Shared definitions for sim and CARLA | `aeb/scenarios.py` |

All thresholds live in [`config/aeb.yaml`](config/aeb.yaml).

## Quick start

### 1. Validation without a GPU (any laptop, also WSL)

```bash
git clone https://github.com/SVish1/carla-yolo-aeb.git
cd carla-yolo-aeb
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-ci.txt

pytest -q                       # 62 unit + closed-loop scenario tests
python scripts/validate.py      # 30 scenarios x 20 seeds x 5 variants -> docs/validation_report.md
```

The kinematic sim replaces only the image + YOLO step with a synthetic camera
(true object projected through the same pinhole model, then box noise, missed
detections, ghost detections, latency, object-height spread and braking pitch).
Range estimation, tracking and the AEB logic are the exact code that runs in CARLA.

### 2. YOLO on a webcam or dashcam video

```bash
pip install -r requirements.txt
python scripts/webcam_demo.py --fov 70 --height 1.0 --demo-aeb      # walk towards the camera
python scripts/webcam_demo.py --source dashcam.mp4 --ego-speed 13.9 --fov 100 --height 1.3
```

### 3. Closed loop in CARLA

CARLA needs an NVIDIA GPU (≥ 6 GB VRAM). Without one, run the server on a cloud
GPU instance and the client locally or on the same machine.

```bash
# terminal 1: CARLA server (0.9.15 / 0.9.16)
./CarlaUE4.sh -quality-level=Low -RenderOffScreen

# terminal 2
pip install -r requirements.txt
pip install carla==0.9.16            # must match the server version
python -m carla_runner.run_carla --list
python -m carla_runner.run_carla --scenario CCRs_50 --record
python -m carla_runner.run_carla --suite --weather ClearNoon WetCloudyNoon HardRainNoon ClearNight
```

Per run, the runner writes `results/carla/<scenario>_<weather>_frames.csv` with ground
truth vs. estimated gap, lateral offset, closing speed and TTC, an optional MP4 with
the overlay, and one row in `results/carla/summary.csv` using the same pass/fail
rules as the sim. Weather presets turn the CARLA runs into a perception robustness
test (rain, night) that the synthetic camera cannot cover.

## Scenarios

| ID | Description | Pass criterion |
|---|---|---|
| `CCRs_<v>` | Car-to-Car Rear stationary, ego at v km/h | avoided, or impact speed ≤ 50 % |
| `CCRm_<v>` | Car-to-Car Rear moving, target at 20 km/h | same |
| `CCRb_<a>_<gap>` | Both at 50 km/h, lead brakes at a m/s² | same |
| `CPNA_<v>` | Adult pedestrian from the near side at 5 km/h, 50 % impact point | same |
| `CPFA_<v>` | Adult pedestrian from the far side at 8 km/h, 50 % impact point | same |
| `FP_adjacent_car_<v>` | Stopped car in the next lane, 3.5 m offset | no braking |
| `FP_parallel_ped_<v>` | Pedestrian walking along the kerb, 2.6 m offset | no braking |

Scenario parameters follow the Euro NCAP AEB protocols in spirit; this is a
portfolio project, not a certified test.

## Repository layout

```
aeb/                 core package (perception, tracker, controller, scenarios, kinematic sim)
carla_runner/        CARLA closed-loop runner
scripts/validate.py  scenario matrix, ablations, plots, report, CI acceptance gate
scripts/webcam_demo.py
config/aeb.yaml      all parameters
tests/               unit tests + closed-loop scenario regression tests
docs/                generated validation report and plots
.github/workflows/   CI: tests + validation on every push
```

## Limitations and next steps

- Straight, flat road and one target per scenario. Curved roads need a path
  prediction from yaw rate instead of a straight corridor.
- The synthetic camera models detector *statistics*, not its real failure modes;
  CARLA runs with real YOLO under different weather close that gap.
- Next: evaluate YOLO range accuracy against CARLA ground truth per weather preset,
  fine-tune the detector on CARLA images, add a radar/camera fusion variant,
  and drive scenarios through OpenSCENARIO / ScenarioRunner.

## License

MIT
