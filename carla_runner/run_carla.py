"""Closed-loop AEB test in CARLA: RGB camera -> YOLO -> tracker -> AEB -> vehicle brake.

Usage (CARLA server already running, e.g. ./CarlaUE4.sh -quality-level=Low):

    python -m carla_runner.run_carla --list
    python -m carla_runner.run_carla --scenario CCRs_50 --record
    python -m carla_runner.run_carla --suite --weather ClearNoon WetCloudyNoon ClearNight

Each run writes a per-frame CSV (ground truth vs. estimate) and appends one row to
results/carla/summary.csv, using the same pass/fail rules as the kinematic sim.
"""
from __future__ import annotations

import argparse
import csv
import math
import queue
import sys
from pathlib import Path

import numpy as np

try:
    import carla
except ImportError:  # pragma: no cover
    sys.exit("The CARLA Python API is not installed. Install the wheel that matches your "
             "server version, e.g. `pip install carla==0.9.16`, or add "
             "<CARLA_ROOT>/PythonAPI/carla/dist/*.whl.")

from aeb.config import load_config
from aeb.controller import AEBState
from aeb.pipeline import AEBPipeline, draw_overlay
from aeb.scenarios import Scenario, by_name, default_suite
from aeb.sim import classify

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "carla"

TARGET_BLUEPRINTS = {
    "car": "vehicle.audi.a2",
    "truck": "vehicle.carlamotors.carlacola",
    "person": "walker.pedestrian.0001",
    "bicycle": "vehicle.diamondback.century",
}


# --------------------------------------------------------------------------- helpers
def find_straight_road(cmap, length: float, max_heading_change_deg: float = 2.0):
    """Return a driving-lane waypoint followed by at least ``length`` m of straight road."""
    step = 2.0
    for sp in cmap.get_spawn_points():
        wp = cmap.get_waypoint(sp.location, lane_type=carla.LaneType.Driving)
        yaw0 = wp.transform.rotation.yaw
        ok, cur, dist = True, wp, 0.0
        while dist < length:
            nxt = cur.next(step)
            if not nxt or cur.is_junction:
                ok = False
                break
            cur = nxt[0]
            dyaw = (cur.transform.rotation.yaw - yaw0 + 180.0) % 360.0 - 180.0
            if abs(dyaw) > max_heading_change_deg or abs(cur.transform.location.z - wp.transform.location.z) > 1.0:
                ok = False
                break
            dist += step
        if ok:
            return wp
    raise RuntimeError(f"No straight road of {length:.0f} m found in this map; try Town04 or Town06.")


def to_bgr(image) -> np.ndarray:
    arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)
    return np.ascontiguousarray(arr[:, :, :3])


def speed_of(actor) -> float:
    v = actor.get_velocity()
    return math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)


def ego_frame(ego_tf, loc):
    """World location -> (forward, right) coordinates in the ego frame."""
    d = loc - ego_tf.location
    f, r = ego_tf.get_forward_vector(), ego_tf.get_right_vector()
    return d.x * f.x + d.y * f.y + d.z * f.z, d.x * r.x + d.y * r.y + d.z * r.z


# --------------------------------------------------------------------------- runner
class CarlaAEBRun:
    def __init__(self, client, cfg, sc: Scenario, weather: str, record: bool, show: bool):
        self.client, self.cfg, self.sc = client, cfg, sc
        self.weather, self.record, self.show = weather, record, show
        self.world = client.get_world()
        self.actors = []
        self.images: "queue.Queue" = queue.Queue()
        self.collision = None

    # ----------------------------------------------------------------- setup
    def _setup_world(self):
        self.orig_settings = self.world.get_settings()
        s = self.world.get_settings()
        s.synchronous_mode = True
        s.fixed_delta_seconds = self.cfg.sim.dt
        self.world.apply_settings(s)
        self.world.set_weather(getattr(carla.WeatherParameters, self.weather))

    def _spawn(self):
        bp_lib = self.world.get_blueprint_library()
        cmap = self.world.get_map()
        sc, cam = self.sc, self.cfg.camera

        start = find_straight_road(cmap, sc.gap0 + 120.0)
        ego_tf = start.transform
        ego_tf.location.z += 0.3
        ego_bp = bp_lib.find("vehicle.tesla.model3")
        ego_bp.set_attribute("role_name", "hero")
        self.ego = self.world.spawn_actor(ego_bp, ego_tf)
        self.actors.append(self.ego)

        # Camera, mounted like the config says; bumper offset taken from the real car.
        bb = self.ego.bounding_box
        self.ego_front = bb.location.x + bb.extent.x
        self.cfg.camera.bumper_offset = self.ego_front - cam.mount_x
        cam_bp = bp_lib.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(cam.width))
        cam_bp.set_attribute("image_size_y", str(cam.height))
        cam_bp.set_attribute("fov", str(cam.fov_deg))
        cam_tf = carla.Transform(carla.Location(x=cam.mount_x, z=cam.mount_height),
                                 carla.Rotation(pitch=-cam.pitch_deg))
        self.camera = self.world.spawn_actor(cam_bp, cam_tf, attach_to=self.ego)
        self.camera.listen(self.images.put)
        self.actors.append(self.camera)

        col_bp = bp_lib.find("sensor.other.collision")
        self.col_sensor = self.world.spawn_actor(col_bp, carla.Transform(), attach_to=self.ego)
        self.col_sensor.listen(self._on_collision)
        self.actors.append(self.col_sensor)

        # Target: rear face at gap0 in front of the ego bumper, shifted laterally.
        tgt_bp = bp_lib.find(TARGET_BLUEPRINTS[sc.target])
        if tgt_bp.has_attribute("is_invincible"):
            tgt_bp.set_attribute("is_invincible", "false")
        half_len = sc.dims[0] / 2.0
        ahead = start.next(self.ego_front + sc.gap0 + half_len)[0].transform
        loc = ahead.location + ahead.get_right_vector() * sc.lateral0
        loc.z += 0.5
        tgt_tf = carla.Transform(loc, ahead.rotation)
        self.target = self.world.try_spawn_actor(tgt_bp, tgt_tf)
        if self.target is None:
            raise RuntimeError("Could not spawn the target (spawn point occupied?)")
        self.actors.append(self.target)
        self.is_walker = sc.target == "person"
        self.target_half_len = half_len
        self.ego_fwd = ego_tf.get_forward_vector()
        self.ego_right = ego_tf.get_right_vector()

    def _on_collision(self, event):
        if self.collision is None:
            self.collision = {"other": event.other_actor.type_id, "frame": event.frame}

    def _apply_target_motion(self, t: float, tgt_speed: float):
        sc = self.sc
        if self.is_walker:
            v = self.ego_fwd * sc.target_speed + self.ego_right * sc.lateral_speed
            spd = math.sqrt(v.x ** 2 + v.y ** 2)
            if spd > 1e-3:
                self.target.apply_control(carla.WalkerControl(
                    direction=carla.Vector3D(v.x / spd, v.y / spd, 0.0), speed=spd))
        elif tgt_speed > 0.0:
            self.target.enable_constant_velocity(carla.Vector3D(tgt_speed, 0.0, 0.0))
        else:
            self.target.disable_constant_velocity()
            self.target.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))

    # ------------------------------------------------------------------- run
    def run(self, detector=None) -> dict:
        cfg, sc, dt = self.cfg, self.sc, self.cfg.sim.dt
        self._setup_world()
        writer = None
        try:
            self._spawn()
            pipeline = AEBPipeline(cfg, detector=detector)
            for _ in range(10):          # let actors settle on the ground
                self.world.tick()
                self.images.get(timeout=5.0)

            self.ego.enable_constant_velocity(carla.Vector3D(sc.ego_speed, 0.0, 0.0))
            cruise = True
            tgt_speed = sc.target_speed
            self._apply_target_motion(0.0, tgt_speed)
            self.world.tick()           # constant velocity takes effect on the next tick
            self.images.get(timeout=5.0)

            OUT_DIR.mkdir(parents=True, exist_ok=True)
            tag = f"{sc.name}_{self.weather}"
            if self.record:
                import cv2
                writer = cv2.VideoWriter(str(OUT_DIR / f"{tag}.mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"), 1.0 / dt,
                                         (cfg.camera.width, cfg.camera.height))
            frames = []
            max_state, first_brake, ttc_first_brake, min_gap = 0, None, None, math.inf
            v_rel_impact = v_ego_impact = 0.0
            t, stopped_since = 0.0, None
            v_rel0 = sc.ego_speed - sc.target_speed

            while t < cfg.sim.max_time:
                if sc.target_decel > 0 and t >= sc.target_brake_time and tgt_speed > 0:
                    tgt_speed = max(0.0, tgt_speed - sc.target_decel * dt)
                    self._apply_target_motion(t, tgt_speed)

                self.world.tick()
                image = self.images.get(timeout=5.0)
                bgr = to_bgr(image)
                ego_v = speed_of(self.ego)
                res = pipeline.step(bgr, ego_v, dt)
                out = res.aeb

                # Actuation: AEB overrides the cruise "driver" as soon as it brakes.
                if out.brake > 0.0:
                    if cruise:
                        self.ego.disable_constant_velocity()
                        cruise = False
                    self.ego.apply_control(carla.VehicleControl(throttle=0.0, brake=out.brake))
                elif not cruise:
                    self.ego.apply_control(carla.VehicleControl(throttle=0.0, brake=0.0))

                # Ground truth in the ego frame.
                ego_tf = self.ego.get_transform()
                fwd, lat = ego_frame(ego_tf, self.target.get_location())
                gap_true = fwd - self.ego_front - self.target_half_len
                v_tgt = speed_of(self.target)
                closing_true = ego_v - v_tgt
                ttc_true = gap_true / closing_true if closing_true > 0.1 else math.inf
                tm = min(res.tracks, key=lambda tr: abs(tr.range_m - cfg.camera.bumper_offset - gap_true),
                         default=None)
                if out.state >= AEBState.PARTIAL and first_brake is None:
                    first_brake, ttc_first_brake = t, ttc_true
                max_state = max(max_state, int(out.state))
                min_gap = min(min_gap, gap_true)
                frames.append({
                    "t": round(t, 3), "ego_speed": ego_v, "target_speed": v_tgt,
                    "gap_true": gap_true, "lateral_true": lat,
                    "gap_est": (tm.range_m - cfg.camera.bumper_offset) if tm else "",
                    "lateral_est": tm.lateral_m if tm else "",
                    "closing_est": tm.closing_speed if tm else "",
                    "n_det": len(res.detections), "ttc_true": ttc_true, "ttc_est": out.ttc,
                    "state": out.state.name, "brake": out.brake,
                })
                if writer is not None or self.show:
                    draw_overlay(bgr, res, ego_v)
                    if writer is not None:
                        writer.write(bgr)
                    if self.show:
                        import cv2
                        cv2.imshow("AEB", bgr)
                        cv2.waitKey(1)

                t += dt
                if self.collision is not None:
                    v_rel_impact, v_ego_impact = max(closing_true, 0.0), ego_v
                    break
                if gap_true < -sc.dims[0]:
                    break
                if ego_v < 0.05 and not cruise:
                    stopped_since = t if stopped_since is None else stopped_since
                    if t - stopped_since > cfg.aeb.standstill_hold + 0.2:
                        break
                if self.is_walker and abs(lat) > 8.0 and abs(lat) > abs(sc.lateral0):
                    break

            collided = self.collision is not None
            with open(OUT_DIR / f"{tag}_frames.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(frames[0].keys()))
                w.writeheader()
                w.writerows(frames)
            v_end = v_ego_impact if collided else speed_of(self.ego)
            return {
                "scenario": sc.name, "family": sc.family, "weather": self.weather,
                "ego_speed0_kmh": round(sc.ego_speed * 3.6, 1), "collided": collided,
                "impact_speed_rel_kmh": round(v_rel_impact * 3.6, 1),
                "speed_reduction_kmh": round((sc.ego_speed - v_end) * 3.6, 1),
                "min_gap": round(min_gap, 2), "first_brake_time": first_brake,
                "ttc_at_first_brake": ttc_first_brake, "max_state": AEBState(max_state).name,
                "outcome": classify(sc.expect_brake, collided, v_rel0, v_rel_impact, max_state),
            }
        finally:
            if writer is not None:
                writer.release()
            self.cleanup()

    def cleanup(self):
        for a in (getattr(self, "camera", None), getattr(self, "col_sensor", None)):
            if a is not None and a.is_alive:
                a.stop()
        self.client.apply_batch([carla.command.DestroyActor(a) for a in self.actors if a.is_alive])
        self.actors.clear()
        self.world.apply_settings(self.orig_settings)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--town", default="Town04", help="map with long straight roads (Town04, Town06)")
    ap.add_argument("--config", default=None, help="path to aeb.yaml")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--scenario", default="CCRs_50")
    g.add_argument("--suite", action="store_true", help="run every scenario of the default suite")
    g.add_argument("--list", action="store_true")
    ap.add_argument("--weather", nargs="+", default=["ClearNoon"],
                    help="carla.WeatherParameters presets, e.g. ClearNoon WetCloudyNoon HardRainNoon ClearNight")
    ap.add_argument("--record", action="store_true", help="write an MP4 with the AEB overlay")
    ap.add_argument("--show", action="store_true", help="show a live OpenCV window")
    args = ap.parse_args(argv)

    if args.list:
        for s in default_suite():
            print(f"{s.name:24s} {s.description}")
        return

    client = carla.Client(args.host, args.port)
    client.set_timeout(20.0)
    if not client.get_world().get_map().name.endswith(args.town):
        client.load_world(args.town)

    scenarios = default_suite() if args.suite else [by_name(args.scenario)]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = OUT_DIR / "summary.csv"
    detector = None
    for weather in args.weather:
        for sc in scenarios:
            cfg = load_config(args.config)
            if detector is None:
                from aeb.perception import YoloDetector
                detector = YoloDetector(cfg.perception)  # load the model once
            print(f"[run] {sc.name} | {weather}")
            row = CarlaAEBRun(client, cfg, sc, weather, args.record, args.show).run(detector)
            print("      -> " + ", ".join(f"{k}={v}" for k, v in row.items()
                                         if k in ("outcome", "impact_speed_rel_kmh", "min_gap")))
            new = not summary.exists()
            with open(summary, "a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(row.keys()))
                if new:
                    w.writeheader()
                w.writerow(row)


if __name__ == "__main__":
    main()
