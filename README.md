# Camera-based emergency braking with YOLO

I built this project to understand how a camera-only Autonomous Emergency Braking (AEB)
function works from start to end, and how you test one properly. A single front camera
feeds a pretrained YOLO detector. I turn the detected boxes into distances with a
monocular range estimate, track each object with a Kalman filter, and a TTC-based state
machine decides between a forward-collision warning (FCW), partial braking and full braking.

To test it, I wrote Euro NCAP-style scenarios (car-to-car rear, a lead car that brakes,
crossing pedestrians, and false-positive checks) and run them in a small kinematic
simulation that needs no GPU. It runs 3,000 randomised test runs in about 30 seconds,
and CI runs it on every push. I also tried the perception chain on real camera data, my
laptop webcam and dashcam videos ([results below](#testing-on-real-camera-data)). A
closed-loop runner for CARLA is in the repo, but I haven't been able to run the CARLA
suite yet ([why](#carla-status)).

![Example runs](docs/img/timeseries.png)

## Results from the kinematic validation (20 randomised runs per scenario)

| Scenario family | Test speeds | Result |
|---|---|---|
| CCRs: stationary car ahead | 20-80 km/h | avoided in 96 % of runs; at 80 km/h some runs only mitigated (mean impact 4 km/h) |
| CCRm: slower car ahead (20 km/h) | 40-80 km/h | 100 % avoided |
| CCRb: lead car brakes at 2 / 6 m/s² | 50 km/h, 12 / 40 m gap | 100 % avoided |
| CPNA / CPFA: crossing pedestrian (near / far side) | 20-60 km/h | 100 % avoided |
| False-positive checks: car in the next lane, pedestrian on the kerb | 30-80 km/h | 0 false activations in 80 runs |

The full report with per-scenario tables, ablations and perception accuracy is in
[docs/validation_report.md](docs/validation_report.md).

## What I learned from the failed runs

My first versions failed a lot of these tests, and most of the design came out of
fixing them:

1. **Noisy monocular range created closing speeds that didn't exist.** At 60 m, an error
   of 1.5 pixels in the box is already several metres of range. My first alpha-beta
   filter turned that into range rates of 50-200 m/s and braked for a car in the next
   lane. I replaced it with a Kalman filter whose measurement noise comes from the camera
   geometry for each detection, added the ego acceleration as a known input, and only let
   a track trigger braking once its closing speed is known within 15 %.
2. **Releasing the brake based on TTC made the car creep into the obstacle.** TTC grows as
   the car slows down, so the brake released too early and the car rolled on at walking
   pace. Now the brake stays on until the relative motion has stopped.
3. **A constant-velocity model missed a lead car that brakes hard** (CCRb 12 m / 6 m/s²:
   10 of 10 runs failed). I added target acceleration to the range filter and use an
   enhanced TTC and the required deceleration. After that, 20 of 20 runs were avoided.
4. **The car's nose dips under braking, and that skews the ground-plane range.** At 9 m/s²
   the car pitches about 1.3° forward, and the flat-road model then overestimated a 15 m
   gap by 2-5 m, exactly when it matters. Compensating the pitch from the measured
   deceleration raised CCRs from 93 % to 96 % avoided and brought CCRb failures from 1 to 0.
5. **Two range methods together work better than either one.** The ground-plane method is
   precise up close, and the known-object-height method is more robust far away. Fusing
   them by inverse variance brought CCRb failures from 14 (known height only) to 0.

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

| Stage | What I did | Code |
|---|---|---|
| Detection | Ultralytics YOLO, filtered to person, bicycle, car, motorcycle, bus and truck | `aeb/perception.py` |
| Range | Pinhole model from the FOV. Ground plane: bottom edge of the box on a flat road. Known height: `d = f·H/h`. Each method gives a σ; I fuse them by inverse variance and compensate the pitch | `aeb/perception.py` |
| Tracking | Per object a range Kalman filter (range, rate, target acceleration, ego acceleration as input) and a lateral Kalman filter; Mahalanobis gating; 3 hits in a row to confirm a track | `aeb/tracker.py` |
| Decision | OFF → FCW (TTC < 2.6 s) → partial 40 % (TTC < 1.6 s) → full (TTC < 0.9 s or required deceleration > 7.2 m/s²). In-path corridor and crossing prediction for pedestrians. The brake stays on until relative motion stops | `aeb/controller.py` |
| Scenarios | One set of scenario definitions for the simulation and for CARLA | `aeb/scenarios.py` |

All thresholds are in [`config/aeb.yaml`](config/aeb.yaml).

## Testing on real camera data

I ran the whole chain (YOLO, range, tracker, AEB logic) on real images with
`scripts/webcam_demo.py`, on my Windows laptop, CPU only.

| Test | Settings | What I saw |
|---|---|---|
| Webcam, walking towards the camera | `--fov 70 --height 1.0 --demo-aeb` | I was detected reliably at about 14 FPS. TTC showed up as I came closer and the state went from OFF to FCW and then partial braking |
| Webcam, standing very close (only upper body in view) | same | The range was far off: 1.7 m for well under 1 m. The box was cut off at the image border, so neither range method works there |
| Webcam, full body in view | same | It showed 2.1 m, which looked plausible. I didn't measure the real distance |
| Dashcam video, city traffic at a red light | `--fov 100 --height 1.3` | People, cars, trucks, motorcycles and bicycles were detected. I first ran it with the wrong `--ego-speed` (50 km/h while the car was standing), and it braked for every crossing pedestrian |
| Wide-angle dashcam video | `--fov 100 --height 1.25 --ego-speed 10` | YOLO detected the car's own A-pillar as a person filling the frame |

![YOLO on a dashcam video](docs/img/dashcam_demo.gif)

This is the red-light run from the table. The boxes show what YOLO detects in each frame.
The red bar at the top is the false full braking: I ran it with `--ego-speed 13.9` while the
car in the video was standing at the light, so every pedestrian crossing in front of it
looked like a collision course.

Source video: a free dashcam clip from [Pexels](https://www.pexels.com/license/).

## Running it yourself

### 1. Validation without a GPU (any laptop, also WSL)

```bash
git clone https://github.com/SVish1/carla-yolo-aeb.git
cd carla-yolo-aeb
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-ci.txt

pytest -q                       # 62 unit and closed-loop scenario tests
python scripts/validate.py      # 30 scenarios x 20 seeds x 5 variants -> docs/validation_report.md
```

The simulation only replaces the image and YOLO step with a synthetic camera: it projects
the true object through the same pinhole model and adds box noise, missed and ghost
detections, latency, spread in object height and pitch under braking. Range estimation,
tracking and the AEB logic are the same code that runs in CARLA.

> I have ROS 2 sourced in my `.bashrc`, and pytest first failed with
> `ModuleNotFoundError: No module named 'lark'`, because it loads ROS's `launch_testing`
> plugin. This project doesn't need ROS, so I run `unset PYTHONPATH` first (I added that
> line to `.venv/bin/activate`).

### 2. YOLO on a webcam or a dashcam video

```bash
pip install -r requirements.txt
python scripts/webcam_demo.py --fov 70 --height 1.0 --demo-aeb      # walk towards the camera
python scripts/webcam_demo.py --source dashcam.mp4 --ego-speed 13.9 --fov 100 --height 1.3
```

Things I ran into:

- My Ubuntu (WSL / VirtualBox) couldn't see the laptop webcam (`/dev/video*` was empty),
  so I ran the demo on Windows in a conda env with Python 3.10.
- `--ego-speed` has to match the video. If the car in the video is standing still, use 0.
- `--fov` and `--height` have to match the camera, otherwise every distance is scaled wrong.

### 3. Closed loop in CARLA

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

For each run, the runner writes `results/carla/<scenario>_<weather>_frames.csv` with ground
truth vs. estimated gap, lateral offset, closing speed and TTC, an optional MP4 with the
overlay, and one row in `results/carla/summary.csv` with the same pass/fail rules as the
simulation. The weather presets make it a robustness test for perception (rain, night),
which the synthetic camera can't cover.

#### CARLA status

I haven't run the CARLA suite yet. CARLA needs an NVIDIA GPU with at least 6 GB of VRAM and
about 16 GB of RAM, which my laptop doesn't have, so I'm planning to run it on a cloud GPU
instance. Until `results/carla/summary.csv` is in the repo, all numbers here come from the
kinematic validation and the real-camera tests.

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

I based the scenario parameters on the Euro NCAP AEB protocols, but this is a portfolio
project and not a certified test.

## Repository layout

```
aeb/                 core package (perception, tracker, controller, scenarios, kinematic sim)
carla_runner/        CARLA closed-loop runner
scripts/validate.py  scenario matrix, ablations, plots, report, CI acceptance gate
scripts/webcam_demo.py
config/aeb.yaml      all parameters
tests/               unit tests and closed-loop scenario regression tests
docs/                generated validation report and plots
.github/workflows/   CI: tests and validation on every push
```

## Limitations and what I want to do next

- The road is straight and flat, with one target per scenario. For curved roads I'd need a
  path prediction from the yaw rate instead of a straight corridor.
- The synthetic camera copies the statistics of a detector, not its real failure modes.
  The CARLA runs with real YOLO in different weather are meant to close that gap.
- Monocular range only works when the whole object is in the image. I want to mark boxes
  that touch the image border as unreliable and keep them out of braking decisions.
- In wide-angle dashcam videos, parts of the own car (A-pillar, bonnet, dashboard) get
  detected as objects. A fixed mask for that image region should remove them.
- Next steps: run the CARLA suite on a GPU instance and commit `results/carla`, check
  YOLO's range accuracy against CARLA ground truth per weather preset, fine-tune the
  detector on CARLA images, try a radar and camera fusion variant, and drive the scenarios
  through OpenSCENARIO / ScenarioRunner.

## License

MIT
