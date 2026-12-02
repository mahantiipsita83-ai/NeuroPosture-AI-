#!/usr/bin/env python3
"""
AI-Powered Biomechanical Guard - Live squat posture monitor (camera module)

Phone camera (or webcam / video file) -> PC -> MediaPipe Pose Landmarker
  -> trunk lean ("spine angle") and knee angle on the live video
  -> SAFE / MODERATE / DANGER / EXTREME colour coding
     (green = correct, yellow = partially correct, red = incorrect / risky)
  -> rep counter, per-rep summary, optional CSV logging for the project dataset

Examples
  python squat_monitor.py --source http://192.168.1.5:8080/video     # Android "IP Webcam" app
  python squat_monitor.py --source http://192.168.1.5:4747/video     # DroidCam app
  python squat_monitor.py --source 0                                 # PC webcam
  python squat_monitor.py --source squat.mp4                         # recorded video
  python squat_monitor.py --image squat.jpg                          # single photo -> annotated PNG

Keys (live window)
  q / Esc  quit
  r        start / stop CSV recording
  s        save a snapshot PNG
  c        reset the rep counter

IMPORTANT
  * The camera sees the body from outside. "Spine angle" here is TRUNK LEAN: the angle of
    the hip->shoulder line from vertical. It is not a measurement of spinal (lumbar) flexion.
    The two IMUs on the upper and lower back are the part of the project that estimates
    relative trunk bending.
  * Zone thresholds are demonstration values, configurable below or on the command line.
    They are NOT validated clinical or injury limits.
"""

import argparse
import csv
import os
import sys
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# --------------------------------------------------------------------------------------
# Configuration (demonstration thresholds - change to suit your protocol)
# --------------------------------------------------------------------------------------

# Trunk lean from vertical, degrees. Upper limit of each zone; above the last -> EXTREME.
DEFAULT_SPINE_LIMITS = (30.0, 40.0, 50.0)      # SAFE <=30 < MODERATE <=40 < DANGER <=50 < EXTREME

# Knee interior angle (hip-knee-ankle), degrees, 180 = straight leg.
# Lower limit of each zone; below the last -> EXTREME.
DEFAULT_KNEE_LIMITS = (90.0, 75.0, 60.0)       # SAFE >=90 > MODERATE >=75 > DANGER >=60 > EXTREME

ZONES = ("SAFE", "MODERATE", "DANGER", "EXTREME")
SEVERITY = {z: i for i, z in enumerate(ZONES)}
ZONE_COLOURS = {                                # OpenCV uses BGR
    "SAFE": (0, 200, 0),                        # green
    "MODERATE": (0, 215, 255),                  # yellow
    "DANGER": (0, 0, 255),                      # red
    "EXTREME": (0, 0, 170),                     # dark red (+ flashing border)
}
GREY = (160, 160, 160)
WHITE = (255, 255, 255)

VIS_MIN = 0.5            # minimum landmark visibility for shoulder, hip, knee, ankle
SMOOTH_ALPHA = 0.35      # exponential smoothing of angles (0..1, higher = less smoothing)
REP_DOWN_KNEE = 100.0    # knee angle below this -> "down" phase of a rep
REP_UP_KNEE = 160.0      # knee angle above this -> rep completed

# MediaPipe pose landmark indices
SIDES = {
    "LEFT":  {"shoulder": 11, "hip": 23, "knee": 25, "ankle": 27},
    "RIGHT": {"shoulder": 12, "hip": 24, "knee": 26, "ankle": 28},
}

MODEL_URLS = {
    kind: [
        f"https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        f"pose_landmarker_{kind}/float16/latest/pose_landmarker_{kind}.task",
        f"https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        f"pose_landmarker_{kind}/float16/1/pose_landmarker_{kind}.task",
    ]
    for kind in ("lite", "full", "heavy")
}

# --------------------------------------------------------------------------------------
# Geometry and classification
# --------------------------------------------------------------------------------------

def angle_3pt(a, b, c):
    """Interior angle at b (degrees) formed by points a-b-c (pixel coordinates)."""
    ba = a - b
    bc = c - b
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom < 1e-6:
        return float("nan")
    cosang = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosang)))


def lean_from_vertical(top, bottom):
    """Angle (degrees) of the bottom->top line from straight up. 0 = vertical."""
    dx = top[0] - bottom[0]
    dy = bottom[1] - top[1]          # image y grows downwards; positive = top is above
    return float(np.degrees(np.arctan2(abs(dx), dy)))


def zone_upper(value, limits):
    """Zones where LARGER values are worse (trunk lean)."""
    for zone, limit in zip(ZONES, limits):
        if value <= limit:
            return zone
    return "EXTREME"


def zone_lower(value, limits):
    """Zones where SMALLER values are worse (knee interior angle)."""
    for zone, limit in zip(ZONES, limits):
        if value >= limit:
            return zone
    return "EXTREME"


def worst(*zones):
    return max(zones, key=lambda z: SEVERITY[z])


def analyse_landmarks(landmarks, w, h):
    """Pick the better-visible body side and compute angles. Returns a dict."""
    vis = {}
    for side, idx in SIDES.items():
        values = []
        for i in idx.values():
            v = landmarks[i].visibility
            values.append(1.0 if v is None else float(v))
        vis[side] = min(values)
    side = max(vis, key=vis.get)
    if vis[side] < VIS_MIN:
        return {"ok": False, "side": side, "vis": vis[side]}

    pts = {name: np.array([landmarks[i].x * w, landmarks[i].y * h], dtype=float)
           for name, i in SIDES[side].items()}
    return {
        "ok": True,
        "side": side,
        "vis": vis[side],
        "pts": pts,
        "knee": angle_3pt(pts["hip"], pts["knee"], pts["ankle"]),
        "hip": angle_3pt(pts["shoulder"], pts["hip"], pts["knee"]),
        "lean": lean_from_vertical(pts["shoulder"], pts["hip"]),
        "shin": lean_from_vertical(pts["knee"], pts["ankle"]),
    }


class Smoother:
    """Exponential moving average per named value; resets when tracking is lost."""

    def __init__(self, alpha):
        self.alpha = alpha
        self.state = {}

    def reset(self):
        self.state = {}

    def __call__(self, name, value):
        if np.isnan(value):
            return value
        prev = self.state.get(name)
        new = value if prev is None else prev + self.alpha * (value - prev)
        self.state[name] = new
        return new


class RepCounter:
    """Counts squat reps from the knee angle and keeps per-rep extremes."""

    def __init__(self, down=REP_DOWN_KNEE, up=REP_UP_KNEE):
        self.down = down
        self.up = up
        self.reset()

    def reset(self):
        self.phase = "UP"
        self.count = 0
        self.current = None
        self.last = None

    def update(self, knee, lean, zone):
        if self.phase == "UP":
            if knee < self.down:
                self.phase = "DOWN"
                self.current = {"min_knee": knee, "max_lean": lean, "worst": zone}
            return None
        # DOWN phase: track extremes
        c = self.current
        c["min_knee"] = min(c["min_knee"], knee)
        c["max_lean"] = max(c["max_lean"], lean)
        c["worst"] = worst(c["worst"], zone)
        if knee > self.up:
            self.phase = "UP"
            self.count += 1
            self.last = dict(c, rep=self.count)
            self.current = None
            return self.last
        return None

# --------------------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------------------

def put_label(img, text, org, colour=WHITE, scale=0.6, thickness=2, bg=(0, 0, 0)):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(text, font, scale, thickness)
    x, y = int(org[0]), int(org[1])
    x = max(0, min(x, img.shape[1] - tw - 6))
    y = max(th + 6, min(y, img.shape[0] - 4))
    cv2.rectangle(img, (x - 3, y - th - 5), (x + tw + 3, y + base + 1), bg, -1)
    cv2.putText(img, text, (x, y), font, scale, colour, thickness, cv2.LINE_AA)


def dashed_line(img, p1, p2, colour, thickness=1, dash=10):
    p1 = np.array(p1, dtype=float)
    p2 = np.array(p2, dtype=float)
    length = np.linalg.norm(p2 - p1)
    if length < 1:
        return
    n = int(length // dash)
    for i in range(0, n, 2):
        a = p1 + (p2 - p1) * (i / n)
        b = p1 + (p2 - p1) * (min(i + 1, n) / n)
        cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), colour, thickness, cv2.LINE_AA)


def draw_overlay(img, a, spine_zone, knee_zone, overall, reps, recording, fps,
                 spine_limits, knee_limits):
    h, w = img.shape[:2]
    scale = max(0.5, min(1.0, w / 1280.0)) + 0.1
    thick = max(3, int(w / 250))

    if a is not None and a.get("ok"):
        p = {k: tuple(v.astype(int)) for k, v in a["pts"].items()}
        spine_col = ZONE_COLOURS[spine_zone]
        knee_col = ZONE_COLOURS[knee_zone]

        # Vertical reference through the hip (white dashed), same length as the trunk
        trunk_len = np.linalg.norm(a["pts"]["shoulder"] - a["pts"]["hip"])
        top_ref = (p["hip"][0], int(p["hip"][1] - trunk_len))
        dashed_line(img, p["hip"], top_ref, WHITE, max(1, thick // 2))

        # Body segments coloured by zone
        cv2.line(img, p["hip"], p["shoulder"], spine_col, thick + 2, cv2.LINE_AA)
        cv2.line(img, p["hip"], p["knee"], knee_col, thick, cv2.LINE_AA)
        cv2.line(img, p["knee"], p["ankle"], knee_col, thick, cv2.LINE_AA)
        for name in ("shoulder", "hip", "knee", "ankle"):
            cv2.circle(img, p[name], thick + 3, WHITE, -1, cv2.LINE_AA)
            cv2.circle(img, p[name], thick + 3, (40, 40, 40), 2, cv2.LINE_AA)

        # Angle labels next to the joints
        put_label(img, f"Spine lean {a['lean']:.0f} deg", (p["hip"][0] + 15, p["hip"][1] - 25),
                  spine_col, scale * 0.8)
        put_label(img, f"Hip {a['hip']:.0f} deg", (p["hip"][0] + 15, p["hip"][1] + 10),
                  WHITE, scale * 0.65, 1)
        put_label(img, f"Knee {a['knee']:.0f} deg", (p["knee"][0] + 15, p["knee"][1]),
                  knee_col, scale * 0.8)
        put_label(img, f"Shin {a['shin']:.0f} deg", (p["ankle"][0] + 15, p["ankle"][1] - 10),
                  WHITE, scale * 0.65, 1)

    # Status banner
    banner_col = ZONE_COLOURS[overall] if overall else GREY
    banner_h = int(110 * scale)
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), banner_col, -1)
    cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)

    if a is not None and a.get("ok"):
        line1 = f"SPINE (trunk lean): {a['lean']:.0f} deg  {spine_zone}"
        line2 = f"KNEE: {a['knee']:.0f} deg  {knee_zone}     OVERALL: {overall}"
    elif a is not None:
        line1 = "Body not fully visible - turn side-on, whole body in frame"
        line2 = f"(best side {a['side']}, visibility {a['vis']:.2f})"
    else:
        line1 = "No person detected"
        line2 = "Stand side-on to the camera, 2-3 m away, full body in frame"
    put_label(img, line1, (10, int(32 * scale)), WHITE, scale * 0.85)
    put_label(img, line2, (10, int(64 * scale)), WHITE, scale * 0.7)

    rep_text = f"Reps: {reps.count}  phase: {reps.phase}"
    if reps.last:
        r = reps.last
        rep_text += (f"  | last rep: depth {r['min_knee']:.0f} deg, "
                     f"max lean {r['max_lean']:.0f} deg, {r['worst']}")
    put_label(img, rep_text, (10, int(96 * scale)), WHITE, scale * 0.6, 1)

    # Legend and status (bottom)
    s1, s2, s3 = spine_limits
    k1, k2, k3 = knee_limits
    legend = (f"Spine lean: SAFE<={s1:.0f}  MOD<={s2:.0f}  DANGER<={s3:.0f}  EXTREME>{s3:.0f}   |   "
              f"Knee: SAFE>={k1:.0f}  MOD>={k2:.0f}  DANGER>={k3:.0f}  EXTREME<{k3:.0f}   (demo thresholds)")
    put_label(img, legend, (10, h - 12), WHITE, scale * 0.45, 1)
    status = f"{fps:4.1f} fps"
    if a is not None and a.get("ok"):
        status += f"  side: {a['side']}"
    if recording:
        status += "  [REC]"
    put_label(img, status, (w - 260, h - 40), (0, 0, 255) if recording else WHITE, scale * 0.55, 1)

    # Flashing border for EXTREME
    if overall == "EXTREME" and int(time.time() * 4) % 2 == 0:
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), (0, 0, 255), max(8, thick * 2))
    return img

# --------------------------------------------------------------------------------------
# Model, camera and helpers
# --------------------------------------------------------------------------------------

def ensure_model(kind):
    path = Path(__file__).resolve().with_name(f"pose_landmarker_{kind}.task")
    if path.exists():
        return path
    print(f"Downloading MediaPipe pose model ({kind}) ...")
    last_err = None
    for url in MODEL_URLS[kind]:
        try:
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.rename(path)
            print(f"Saved model to {path}")
            return path
        except Exception as e:      # try the next URL
            last_err = e
    sys.exit(f"Could not download the model ({last_err}).\n"
             f"Download it manually from:\n  {MODEL_URLS[kind][0]}\n"
             f"and save it as:\n  {path}")


def build_landmarker(model_path, running_mode):
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=running_mode,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.PoseLandmarker.create_from_options(options)


ROTATIONS = {
    0: None,
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def prepare_frame(frame, rotate, max_width):
    if ROTATIONS.get(rotate) is not None:
        frame = cv2.rotate(frame, ROTATIONS[rotate])
    h, w = frame.shape[:2]
    if max_width and w > max_width:
        frame = cv2.resize(frame, (max_width, int(h * max_width / w)), interpolation=cv2.INTER_AREA)
    return frame


class LiveGrabber:
    """Reads a camera/stream in a background thread and always returns the newest frame,
    so processing never falls behind the live video. Reconnects if the stream drops."""

    def __init__(self, source):
        self.source = source
        self.cap = self._open()
        self.lock = threading.Lock()
        self.frame = None
        self.frame_id = 0
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _open(self):
        cap = cv2.VideoCapture(self.source)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        return cap

    def _run(self):
        fails = 0
        while self.running:
            ok, frame = self.cap.read() if self.cap.isOpened() else (False, None)
            if not ok:
                fails += 1
                if fails > 30:
                    print("Stream lost - reconnecting ...")
                    self.cap.release()
                    time.sleep(1.0)
                    self.cap = self._open()
                    fails = 0
                time.sleep(0.03)
                continue
            fails = 0
            with self.lock:
                self.frame = frame
                self.frame_id += 1

    def read(self):
        with self.lock:
            if self.frame is None:
                return 0, None
            return self.frame_id, self.frame.copy()

    def release(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()


CSV_HEADER = ["time_s", "frame", "side", "knee_deg", "hip_deg", "trunk_lean_deg", "shin_deg",
              "spine_zone", "knee_zone", "overall_zone", "rep_count", "rep_phase"]


def evaluate(a, spine_limits, knee_limits):
    spine_zone = zone_upper(a["lean"], spine_limits)
    knee_zone = zone_lower(a["knee"], knee_limits)
    return spine_zone, knee_zone, worst(spine_zone, knee_zone)

# --------------------------------------------------------------------------------------
# Modes
# --------------------------------------------------------------------------------------

def run_image(args, spine_limits, knee_limits):
    model = ensure_model(args.model)
    img = cv2.imread(args.image)
    if img is None:
        sys.exit(f"Cannot read image {args.image}")
    img = prepare_frame(img, args.rotate, args.max_width)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    with build_landmarker(model, vision.RunningMode.IMAGE) as lm:
        result = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    a = None
    spine_zone = knee_zone = overall = None
    if result.pose_landmarks:
        a = analyse_landmarks(result.pose_landmarks[0], img.shape[1], img.shape[0])
        if a["ok"]:
            spine_zone, knee_zone, overall = evaluate(a, spine_limits, knee_limits)
            print(f"side={a['side']} knee={a['knee']:.1f} hip={a['hip']:.1f} "
                  f"trunk_lean={a['lean']:.1f} shin={a['shin']:.1f} -> "
                  f"spine {spine_zone}, knee {knee_zone}, overall {overall}")
        else:
            print(f"Pose found but key joints not visible enough (visibility {a['vis']:.2f})")
    else:
        print("No person detected")
    out = draw_overlay(img, a, spine_zone, knee_zone, overall, RepCounter(), False, 0.0,
                       spine_limits, knee_limits)
    out_path = Path(args.image).with_name(Path(args.image).stem + "_annotated.png")
    cv2.imwrite(str(out_path), out)
    print(f"Annotated image saved: {out_path}")


def run_video(args, spine_limits, knee_limits):
    model = ensure_model(args.model)
    source = int(args.source) if args.source.isdigit() else args.source
    is_file = isinstance(source, str) and os.path.isfile(source)

    if is_file:
        cap = cv2.VideoCapture(source)
        file_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        grabber = None
    else:
        grabber = LiveGrabber(source)
        cap = None
        print(f"Connecting to {source} ...")

    smoother = Smoother(SMOOTH_ALPHA)
    reps = RepCounter()
    csv_file = None
    csv_writer = None
    frame_no = 0
    last_id = -1
    t_start = time.monotonic()
    fps = 0.0
    t_prev = time.monotonic()
    last_ts_ms = -1

    window = "Biomechanical Guard - squat monitor (q quit, r record, s snapshot, c reset reps)"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    with build_landmarker(model, vision.RunningMode.VIDEO) as lm:
        try:
            while True:
                # ---- get a frame ----
                if is_file:
                    ok, frame = cap.read()
                    if not ok:
                        print("End of video.")
                        break
                    ts_ms = int(frame_no * 1000.0 / file_fps)
                else:
                    fid, frame = grabber.read()
                    if frame is None or fid == last_id:
                        if cv2.waitKey(5) & 0xFF in (ord("q"), 27):
                            break
                        continue
                    last_id = fid
                    ts_ms = int((time.monotonic() - t_start) * 1000)
                if ts_ms <= last_ts_ms:             # MediaPipe needs increasing timestamps
                    ts_ms = last_ts_ms + 1
                last_ts_ms = ts_ms
                frame_no += 1

                frame = prepare_frame(frame, args.rotate, args.max_width)
                h, w = frame.shape[:2]

                # ---- pose ----
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)

                a = None
                spine_zone = knee_zone = overall = None
                if result.pose_landmarks:
                    a = analyse_landmarks(result.pose_landmarks[0], w, h)
                    if a["ok"]:
                        for key in ("knee", "hip", "lean", "shin"):
                            a[key] = smoother(key, a[key])
                        spine_zone, knee_zone, overall = evaluate(a, spine_limits, knee_limits)
                        done = reps.update(a["knee"], a["lean"], overall)
                        if done:
                            print(f"Rep {done['rep']}: depth (min knee) {done['min_knee']:.0f} deg, "
                                  f"max trunk lean {done['max_lean']:.0f} deg, worst zone {done['worst']}")
                        if csv_writer:
                            csv_writer.writerow([f"{ts_ms / 1000:.3f}", frame_no, a["side"],
                                                 f"{a['knee']:.1f}", f"{a['hip']:.1f}",
                                                 f"{a['lean']:.1f}", f"{a['shin']:.1f}",
                                                 spine_zone, knee_zone, overall,
                                                 reps.count, reps.phase])
                    else:
                        smoother.reset()
                else:
                    smoother.reset()

                # ---- fps ----
                now = time.monotonic()
                dt = now - t_prev
                t_prev = now
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt

                out = draw_overlay(frame, a, spine_zone, knee_zone, overall, reps,
                                   csv_writer is not None, fps, spine_limits, knee_limits)
                cv2.imshow(window, out)

                # ---- keys ----
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("r"):
                    if csv_writer is None:
                        name = f"squat_session_{datetime.now():%Y%m%d_%H%M%S}.csv"
                        csv_file = open(name, "w", newline="")
                        csv_writer = csv.writer(csv_file)
                        csv_writer.writerow(CSV_HEADER)
                        print(f"Recording to {name}")
                    else:
                        csv_file.close()
                        csv_file = None
                        csv_writer = None
                        print("Recording stopped")
                elif key == ord("s"):
                    name = f"snapshot_{datetime.now():%Y%m%d_%H%M%S}.png"
                    cv2.imwrite(name, out)
                    print(f"Snapshot saved: {name}")
                elif key == ord("c"):
                    reps.reset()
                    print("Rep counter reset")
        finally:
            if csv_file:
                csv_file.close()
            if grabber:
                grabber.release()
            if cap:
                cap.release()
            cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description="Live squat posture monitor (Biomechanical Guard)")
    p.add_argument("--source", default="0",
                   help="camera index (0, 1, ...), stream URL (http://PHONE_IP:8080/video) or video file")
    p.add_argument("--image", help="analyse a single image and save an annotated copy")
    p.add_argument("--model", choices=("lite", "full", "heavy"), default="full",
                   help="pose model: lite = fastest, heavy = most accurate (default full)")
    p.add_argument("--rotate", type=int, choices=(0, 90, 180, 270), default=0,
                   help="rotate input clockwise (use 90/270 for a phone held upright)")
    p.add_argument("--max-width", type=int, default=960,
                   help="downscale frames wider than this for speed (0 = never)")
    p.add_argument("--spine", type=float, nargs=3, metavar=("SAFE", "MOD", "DANGER"),
                   default=DEFAULT_SPINE_LIMITS, help="trunk-lean zone limits in degrees")
    p.add_argument("--knee", type=float, nargs=3, metavar=("SAFE", "MOD", "DANGER"),
                   default=DEFAULT_KNEE_LIMITS, help="knee-angle zone limits in degrees")
    args = p.parse_args()

    spine_limits = tuple(sorted(args.spine))
    knee_limits = tuple(sorted(args.knee, reverse=True))

    if args.image:
        run_image(args, spine_limits, knee_limits)
    else:
        run_video(args, spine_limits, knee_limits)


if __name__ == "__main__":
    main()
