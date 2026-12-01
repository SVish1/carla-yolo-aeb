"""Run the perception + AEB pipeline on a webcam or video file (no CARLA needed).

Good for checking the YOLO + range-estimation chain on real images:

    python scripts/webcam_demo.py                       # default webcam
    python scripts/webcam_demo.py --source dashcam.mp4 --ego-speed 13.9 --fov 100 --height 1.3

A webcam on a desk does not move, so by default the ego speed is 0 and the
AEB stays inactive (only boxes and ranges are shown). With ``--demo-aeb`` the
minimum-speed gate is switched off, so someone walking towards the camera
produces a closing speed, a TTC and FCW / brake states on the overlay.

Measure your camera's horizontal FOV and mounting height and pass them in,
otherwise the distances will be off.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aeb.config import load_config  # noqa: E402
from aeb.pipeline import AEBPipeline, draw_overlay  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="camera index or video path")
    ap.add_argument("--fov", type=float, default=70.0, help="horizontal field of view (deg)")
    ap.add_argument("--height", type=float, default=1.0, help="camera height above the floor (m)")
    ap.add_argument("--pitch", type=float, default=0.0, help="camera pitch, + = looking down (deg)")
    ap.add_argument("--ego-speed", type=float, default=0.0, help="assumed ego speed (m/s)")
    ap.add_argument("--demo-aeb", action="store_true", help="allow AEB states at zero ego speed")
    ap.add_argument("--device", default=None, help='YOLO device, e.g. "cpu" or "0"')
    ap.add_argument("--save", default=None, help="write the annotated video to this path")
    args = ap.parse_args()

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    ok, frame = cap.read()
    if not ok:
        sys.exit(f"Could not read from {args.source!r}")

    cfg = load_config()
    cfg.camera.width, cfg.camera.height = frame.shape[1], frame.shape[0]
    cfg.camera.fov_deg, cfg.camera.mount_height, cfg.camera.pitch_deg = args.fov, args.height, args.pitch
    cfg.camera.bumper_offset = 0.0
    if args.device:
        cfg.perception.device = args.device
    if args.demo_aeb:
        cfg.aeb.min_speed = 0.0
    pipe = AEBPipeline(cfg)

    writer = None
    if args.save:
        fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                 (frame.shape[1], frame.shape[0]))
    t_last = time.time()
    while ok:
        now = time.time()
        dt, t_last = max(now - t_last, 1e-3), now
        res = pipe.step(frame, args.ego_speed, dt)
        draw_overlay(frame, res, args.ego_speed)
        cv2.putText(frame, f"{1.0 / dt:.0f} FPS", (frame.shape[1] - 90, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        if writer is not None:
            writer.write(frame)
        cv2.imshow("YOLO AEB demo (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        ok, frame = cap.read()
    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
