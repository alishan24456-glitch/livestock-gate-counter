#!/usr/bin/env python3
"""
Livestock gate counter -- animals passing a farm gate or
chute line, counted in and out, from one fixed camera.

What it does:
    * Detection -- YOLOv8n via OpenCV DNN (yolov8n.onnx
      shipped in this package, no torch/ultralytics at
      run time), every 3rd frame. COCO animal classes
      used: cow, sheep, horse. (COCO has no goat class;
      goats usually read as sheep or cow -- the label is
      the model's best guess, not a species certificate.)
      Confidence threshold --conf (default 0.25).
      Cross-class duplicates on the same animal are
      removed, highest confidence wins.
    * Gate line -- a configurable vertical counting line
      in the 1280x720 working frame (default x = 640,
      the frame centre; redraw GATE_X for your gate).
      A tracked animal crossing left-to-right counts IN,
      right-to-left counts OUT, with a hysteresis band
      so an animal standing on the line is not counted
      repeatedly. Per-direction and per-class totals.
    * GATE BLOCKED flag when one animal dwells inside
      the gate band (line +/- --gate-band px) for
      --blocked-seconds (default 8 s, demo scale).
    * Live board in the bottom strip (IN / OUT totals,
      animals now, per-class counts), a timestamped
      event log and an end-of-run summary next to the
      output video.

Honest limits -- read before trusting a number:
    * This counts VISIBLE animals crossing one image
      line. Tightly packed animals merge into one box
      and are under-counted; an animal hidden behind
      others, too far away, or missed by the detector
      is not counted. Counts are track segments, not
      distinct animals: a lost track can split one
      animal into two, and a re-acquired animal can
      cross the line twice on paper.
    * The demo footage is an aerial view of calves in a
      meadow -- there is no physical gate or chute in
      the clip, so the line is a virtual gate line, and
      the slow aerial camera drift can move animals
      across it on paper even when they barely walk.
      A fixed camera over a real gate/chute, where
      animals pass one or two abreast, is what this is
      designed for. GATE BLOCKED behaviour is verified
      in simulation as well as on the real clip.
    * Direction is image direction (left/right), not
      compass or pen identity: set IN to whichever side
      is your pen when you place the camera.

Modes (one pipeline for all of them):
    Real mode   --source <video file | webcam index | pick>
    Simulation  --simulate (rendered chute: animals walk
                through the gate both ways and one stands
                in the gate band past the blocked
                threshold -- fed through the SAME
                tracking/counting logic via a colour-blob
                detection source on the rendered pixels;
                it never reads ground truth. Internal
                logic check only, never a demo.)

Usage (Windows CMD):
    pip install -r requirements.txt
    python livestock_gate_counter.py --source pick
    python livestock_gate_counter.py
    python livestock_gate_counter.py --source 0
    python livestock_gate_counter.py --source gate.mp4 --loop --out demo.mp4
    python livestock_gate_counter.py --simulate --duration 31 --out sim.mp4

Notes:
    - Running with no arguments (or --source pick) opens a
      file-picker dialog to choose a video. Press Q to quit.

Author: Abdul Hanan
"""

import argparse
import math
import os
import sys

import cv2
import numpy as np

WORK_W, WORK_H = 1280, 720
FPS = 30.0
VIDEO_W, VIDEO_H = 960, 540
STRIP_H = 180
CANVAS_W, CANVAS_H = VIDEO_W, VIDEO_H + STRIP_H
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "yolov8n.onnx")
CLASSES = {17: "horse", 18: "sheep", 19: "cow"}
GATE_X = 640          # virtual gate line, 1280x720 frame
TRACK_COLOURS = [(255, 0, 255), (0, 255, 255), (0, 255, 0),
                 (255, 128, 0), (128, 0, 255), (0, 128, 255),
                 (255, 255, 0), (255, 0, 128)]


def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


class YoloAnimals:
    """YOLOv8n cow/sheep/horse detection through OpenCV
    DNN. Returns [(box, conf, label), ...]."""

    def __init__(self, model=MODEL, conf=0.25):
        self.net = cv2.dnn.readNetFromONNX(model)
        self.conf = conf

    def detect(self, frame):
        blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (640, 640),
                                     (0, 0, 0), swapRB=True)
        self.net.setInput(blob)
        out = self.net.forward()[0]          # 84 x 8400
        dets = []
        for cls, label in CLASSES.items():
            scores = out[4 + cls]
            idx = np.where(scores > self.conf)[0]
            boxes, confs = [], []
            for j in idx:
                cx = out[0, j] / 640 * WORK_W
                cy = out[1, j] / 640 * WORK_H
                w = out[2, j] / 640 * WORK_W
                h = out[3, j] / 640 * WORK_H
                boxes.append([cx - w / 2, cy - h / 2, w, h])
                confs.append(float(scores[j]))
            if boxes:
                keep = cv2.dnn.NMSBoxes(boxes, confs,
                                        self.conf, 0.45)
                for k in np.array(keep).flatten():
                    dets.append((tuple(boxes[k]), confs[k], label))
        dets.sort(key=lambda d: -d[1])
        kept = []
        for d in dets:
            if all(_iou(d[0], k[0]) < 0.5 for k in kept):
                kept.append(d)
        return kept


# simulation colour-blob source: magenta animals, judged
# from rendered pixels only, never from ground truth
def blob_detections(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (140, 120, 80), (160, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    dets = []
    for c in cnts:
        if cv2.contourArea(c) > 500:
            x, y, w, h = cv2.boundingRect(c)
            dets.append(((float(x), float(y), float(w),
                          float(h)), 1.0, "cow"))
    return dets


class Track:
    _next = 1

    def __init__(self, box, label, t):
        self.id = Track._next
        Track._next += 1
        self.box = box
        self.label = label
        self.centre = self._centre(box)
        self.vel = (0.0, 0.0)
        self.first = self.last = t
        self.missed = 0
        self.side = 0          # -1 left, +1 right of gate
        self.gate_since = None
        self.blocked_fired = False

    @staticmethod
    def _centre(box):
        x, y, w, h = box
        return (x + w / 2, y + h / 2)

    def update(self, box, label, t, dt):
        c = self._centre(box)
        if dt > 0:
            vx = (c[0] - self.centre[0]) / dt
            vy = (c[1] - self.centre[1]) / dt
            self.vel = (0.7 * self.vel[0] + 0.3 * vx,
                        0.7 * self.vel[1] + 0.3 * vy)
        self.box, self.label = box, label
        self.centre, self.last, self.missed = c, t, 0


class GateCounter:
    """Tracking + gate-line crossing counts + blocked
    dwell flag."""

    def __init__(self, gate_x=GATE_X, gate_band=80.0,
                 hysteresis=30.0, blocked_seconds=8.0):
        self.gate_x = gate_x
        self.gate_band = gate_band
        self.hysteresis = hysteresis
        self.blocked_seconds = blocked_seconds
        self.tracks = []
        self.events = []
        self.rounds = 0
        self.detections = 0
        self.tracks_total = 0
        self.peak_animals = 0
        self.animals_now = 0
        self.count_in = 0
        self.count_out = 0
        self.by_class = {label: 0 for label in CLASSES.values()}
        self.in_by_class = {label: 0 for label in CLASSES.values()}
        self.out_by_class = {label: 0
                             for label in CLASSES.values()}
        self.blocked_flags = 0
        self.blocked_now = False
        self.longest_gate_dwell = 0.0
        self._last_t = None

    def reset_inflight(self, t):
        """Video loop wrap: tracks discarded, totals kept."""
        self.events.append(
            (t, "tracks reset at loop wrap (IN/OUT totals "
                "kept)"))
        self.tracks = []
        self.blocked_now = False

    def update(self, dets, t):
        self.rounds += 1
        dt = 0.0 if self._last_t is None else t - self._last_t
        self._last_t = t
        self.detections += len(dets)
        for _box, _conf, label in dets:
            self.by_class[label] = self.by_class.get(label, 0) + 1
        pairs = []
        for tr in self.tracks:
            gap = min(t - tr.last, 1.0)
            px = tr.centre[0] + tr.vel[0] * gap
            py = tr.centre[1] + tr.vel[1] * gap
            for det in dets:
                c = Track._centre(det[0])
                d = math.hypot(c[0] - px, c[1] - py)
                if d < 220.0:
                    pairs.append((d, tr, det))
        pairs.sort(key=lambda p: p[0])
        matched_tracks, matched_dets = set(), set()
        for d, tr, det in pairs:
            if id(tr) in matched_tracks or id(det) in matched_dets:
                continue
            matched_tracks.add(id(tr))
            matched_dets.add(id(det))
            tr.update(det[0], det[2], t, dt)
        for tr in self.tracks:
            if id(tr) not in matched_tracks:
                tr.missed += 1
        for det in dets:
            if id(det) not in matched_dets:
                tr = Track(det[0], det[2], t)
                self.tracks.append(tr)
                self.tracks_total += 1
        self.tracks = [tr for tr in self.tracks
                       if tr.missed <= 15]

        self.animals_now = 0
        self.blocked_now = False
        for tr in self.tracks:
            if tr.missed:
                continue
            self.animals_now += 1
            x = tr.centre[0]
            # crossing with hysteresis
            if x < self.gate_x - self.hysteresis:
                new_side = -1
            elif x > self.gate_x + self.hysteresis:
                new_side = 1
            else:
                new_side = tr.side
            if tr.side and new_side and new_side != tr.side:
                if new_side > 0:
                    self.count_in += 1
                    self.in_by_class[tr.label] += 1
                    self.events.append(
                        (t, f"IN: track {tr.id} ({tr.label}) "
                            f"crossed gate left-to-right "
                            f"(IN total {self.count_in})"))
                else:
                    self.count_out += 1
                    self.out_by_class[tr.label] += 1
                    self.events.append(
                        (t, f"OUT: track {tr.id} ({tr.label}) "
                            f"crossed gate right-to-left "
                            f"(OUT total {self.count_out})"))
            if new_side:
                tr.side = new_side
            # gate-band dwell
            if abs(x - self.gate_x) <= self.gate_band:
                if tr.gate_since is None:
                    tr.gate_since = t
                    tr.blocked_fired = False
                dwell = t - tr.gate_since
                self.longest_gate_dwell = max(
                    self.longest_gate_dwell, dwell)
                if dwell >= self.blocked_seconds:
                    self.blocked_now = True
                    if not tr.blocked_fired:
                        tr.blocked_fired = True
                        self.blocked_flags += 1
                        self.events.append(
                            (t, f"GATE BLOCKED: track {tr.id} "
                                f"({tr.label}) in gate band "
                                f"for {dwell:.1f} s"))
            else:
                tr.gate_since = None
                tr.blocked_fired = False
        self.peak_animals = max(self.peak_animals,
                                self.animals_now)


def _animal(img, x, y):
    cv2.ellipse(img, (int(x), int(y)), (62, 34), 0, 0, 360,
                (255, 0, 255), -1)
    cv2.circle(img, (int(x + 66), int(y - 14)), 17,
               (255, 0, 255), -1)
    for dx in (-42, -18, 24, 46):
        cv2.rectangle(img, (int(x + dx), int(y + 24)),
                      (int(x + dx + 10), int(y + 74)),
                      (255, 0, 255), -1)


def render_sim(t):
    """Rendered chute; judged from pixels only. Two
    animals walk IN (left-to-right), one walks OUT, one
    stands in the gate band past the blocked threshold."""
    img = np.full((WORK_H, WORK_W, 3), (120, 170, 90), np.uint8)
    cv2.rectangle(img, (0, 470), (WORK_W, WORK_H),
                  (105, 150, 80), -1)
    for y in (210, 330, 450):                    # fence rails
        cv2.line(img, (0, y), (WORK_W, y), (90, 70, 50), 6)
    for x in range(40, WORK_W, 160):
        cv2.rectangle(img, (x, 180), (x + 12, 500),
                      (90, 70, 50), -1)
    # IN animal 1: crosses ~6 s
    x = -80 + 120 * t
    if x < 1380:
        _animal(img, x, 270)
    # IN animal 2: starts 8 s, crosses ~17 s
    if t >= 8.0:
        x = -80 + 95 * (t - 8.0)
        if x < 1380:
            _animal(img, x, 390)
    # OUT animal: starts right at 4 s, crosses ~13 s
    if t >= 4.0:
        x = 1360 - 90 * (t - 4.0)
        if x > -100:
            _animal(img, x, 520)
    # blocker: stands in the gate band from 2 s to 18 s,
    # then walks off right (a further IN crossing)
    if 2.0 <= t < 18.0:
        _animal(img, GATE_X, 620)
    elif t >= 18.0:
        x = GATE_X + 110 * (t - 18.0)
        if x < 1380:
            _animal(img, x, 620)
    cv2.putText(img, "SIMULATION - internal logic check only",
                (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (30, 30, 30), 2)
    return img


def draw_canvas(frame, mon, t):
    canvas = np.full((CANVAS_H, CANVAS_W, 3), (28, 28, 28), np.uint8)
    small = cv2.resize(frame, (VIDEO_W, VIDEO_H))
    sx, sy = VIDEO_W / WORK_W, VIDEO_H / WORK_H
    gx = int(mon.gate_x * sx)
    band = int(mon.gate_band * sx)
    overlay = small.copy()
    cv2.rectangle(overlay, (gx - band, 0), (gx + band, VIDEO_H),
                  (0, 200, 255), -1)
    small = cv2.addWeighted(overlay, 0.10, small, 0.90, 0)
    cv2.line(small, (gx, 0), (gx, VIDEO_H), (0, 200, 255), 3)
    cv2.putText(small, "GATE LINE  IN ->", (gx + 8, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
    cv2.putText(small, "<- OUT", (max(4, gx - 92), 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
    for tr in mon.tracks:
        if tr.missed > 3:
            continue
        x, y, w, h = tr.box
        col = TRACK_COLOURS[(tr.id - 1) % len(TRACK_COLOURS)]
        q1 = (int(x * sx), int(y * sy))
        q2 = (int((x + w) * sx), int((y + h) * sy))
        cv2.rectangle(small, q1, q2, col, 2)
        label = f"#{tr.id} {tr.label}"
        ly = max(24, q1[1])
        cv2.rectangle(small, (q1[0], ly - 24),
                      (q1[0] + 14 + len(label) * 11, ly),
                      (20, 20, 20), -1)
        cv2.putText(small, label, (q1[0] + 6, ly - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    canvas[:VIDEO_H, :VIDEO_W] = small

    by = VIDEO_H
    if mon.blocked_now:
        status, head_col = "GATE BLOCKED", (40, 40, 180)
    else:
        status = (f"IN {mon.count_in}   OUT {mon.count_out}   "
                  f"NET {mon.count_in - mon.count_out:+d}")
        head_col = (70, 110, 60)
    cv2.rectangle(canvas, (0, by), (CANVAS_W, by + 52),
                  head_col, -1)
    cv2.putText(canvas, status, (18, by + 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2)
    cv2.putText(canvas, f"t = {t:5.1f} s", (CANVAS_W - 150, by + 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    rows = [
        f"animals now {mon.animals_now}  peak "
        f"{mon.peak_animals}  track segments "
        f"{mon.tracks_total}",
        "detections by class: " + "  ".join(
            f"{k} {v}" for k, v in mon.by_class.items()),
        "IN by class: " + "  ".join(
            f"{k} {v}" for k, v in mon.in_by_class.items())
        + "   OUT by class: " + "  ".join(
            f"{k} {v}" for k, v in mon.out_by_class.items()),
        f"gate-blocked flags {mon.blocked_flags}  longest "
        f"gate dwell {mon.longest_gate_dwell:.1f}s",
    ]
    for i, row in enumerate(rows):
        cv2.putText(canvas, row, (18, by + 84 + i * 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                    (220, 220, 220), 2)
    return canvas


def pick_file():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk(); root.withdraw()
    path = filedialog.askopenfilename(
        title="Choose a video",
        filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"),
                   ("All", "*.*")])
    root.destroy()
    return path or None


def main():
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[1])
    ap.add_argument("--source", default=None,
                    help="video path, webcam index, or 'pick'")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--out", default="output.mp4")
    ap.add_argument("--gate-x", type=float, default=GATE_X)
    ap.add_argument("--gate-band", type=float, default=80.0)
    ap.add_argument("--blocked-seconds", type=float, default=8.0)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--no-display", action="store_true")
    args = ap.parse_args()

    mon = GateCounter(gate_x=args.gate_x,
                      gate_band=args.gate_band,
                      blocked_seconds=args.blocked_seconds)
    cap = None
    detector = None
    if not args.simulate:
        src = args.source
        if src is None or src == "pick":
            src = pick_file()
            if not src:
                print("No file chosen."); return 1
        cap = cv2.VideoCapture(int(src) if str(src).isdigit()
                               else src)
        if not cap.isOpened():
            print(f"Cannot open source: {src}"); return 1
        detector = YoloAnimals(conf=args.conf)

    writer = cv2.VideoWriter(args.out,
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             FPS, (CANVAS_W, CANVAS_H))
    total_frames = int(args.duration * FPS)
    loops = 0
    i = -1
    for i in range(total_frames):
        t = i / FPS
        if args.simulate:
            frame = render_sim(t)
        else:
            ok, frame = cap.read()
            if not ok:
                if args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    loops += 1
                    mon.events.append(
                        (t, f"video loop {loops} (source "
                            f"restarted; tracks reset)"))
                    mon.reset_inflight(t)
                    ok, frame = cap.read()
                if not ok:
                    break
            frame = cv2.resize(frame, (WORK_W, WORK_H))
        if i % 3 == 0:
            dets = blob_detections(frame) if args.simulate \
                else detector.detect(frame)
            mon.update(dets, t)
        canvas = draw_canvas(frame, mon, t)
        writer.write(canvas)
        if not args.no_display:
            cv2.imshow("Livestock Gate Counter", canvas)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
    writer.release()
    if cap:
        cap.release()
    if not args.no_display:
        cv2.destroyAllWindows()

    base = os.path.splitext(args.out)[0]
    with open(base + "_events.log", "w") as f:
        for t, msg in mon.events:
            f.write(f"[{t:7.2f}s] {msg}\n")
    lines = [f"frames written: {i + 1}",
             f"detection rounds: {mon.rounds}",
             f"video loops: {loops}",
             f"animal detections: {mon.detections}",
             f"track segments: {mon.tracks_total}",
             f"peak animals: {mon.peak_animals}",
             f"animals at end: {mon.animals_now}",
             f"IN crossings: {mon.count_in}",
             f"OUT crossings: {mon.count_out}",
             f"net: {mon.count_in - mon.count_out:+d}",
             f"gate-blocked flags: {mon.blocked_flags}",
             f"longest gate dwell (s): "
             f"{mon.longest_gate_dwell:.1f}"]
    for label in CLASSES.values():
        lines.append(
            f"class {label}: detections "
            f"{mon.by_class[label]}, IN "
            f"{mon.in_by_class[label]}, OUT "
            f"{mon.out_by_class[label]}")
    summary = "\n".join(lines) + "\n"
    with open(base + "_summary.txt", "w") as f:
        f.write(summary)
    print(summary)
    print(f"events: {len(mon.events)} -> {base}_events.log")
    return 0


if __name__ == "__main__":
    sys.exit(main())
