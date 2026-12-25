# Livestock Gate Counter

Animals passing a farm gate or chute line, counted in and out, from one
fixed camera. Built by Abdul Hanan.

## What it does

- **Detection:** YOLOv8n via OpenCV DNN (`yolov8n.onnx` shipped in this
  package, no torch/ultralytics at run time), every 3rd frame. COCO
  animal classes: cow, sheep, horse. Cross-class duplicates on the same
  animal are removed, highest confidence wins.
- **Gate line:** a configurable vertical counting line in the 1280×720
  working frame (default x = 640). A tracked animal crossing
  left-to-right counts **IN**, right-to-left counts **OUT**, with a
  hysteresis band so an animal standing on the line is not counted
  repeatedly. Per-direction and per-class totals.
- **GATE BLOCKED** flag when one animal dwells inside the gate band
  (line ± `--gate-band` px) for `--blocked-seconds` (default 8 s).
- Live board (IN / OUT / NET, animals now, per-class counts),
  timestamped event log, end-of-run summary.

## Honest limits

- Visible animals crossing one image line only. Tightly packed animals
  merge into one box and are under-counted; hidden, distant or missed
  animals are not counted. Counts are track segments, not distinct
  animals — a lost track can split one animal into two.
- COCO has no goat class; goats usually read as sheep or cow. The label
  is the model's best guess, not a species certificate (in the demo,
  calves read as sheep/cow and the two counted crossings as "horse").
- Direction is image direction: set IN to whichever side is your pen
  when you place the camera. A fixed camera over a real gate/chute,
  where animals pass one or two abreast, is what this is designed for.

## Demo (real footage, honest note)

Real-mode run on fresh free-licence Mixkit footage "Calves feeding in a
meadow with grass" (Mixkit 41404, aerial view, 17.5 s looped to 30 s):
900 frames, 300 detection rounds, 1,711 animal detections (cow 950,
sheep 698, horse 63 — calves read mostly as cow/sheep), 31 track
segments, peak 9 animals in view. **IN 2, OUT 0** — the same calf
crossing the virtual line once per loop — and **2 GATE BLOCKED** flags
(longest gate dwell 14.4 s). Plainly: there is no physical gate or
chute in this clip, the line is virtual, and the slow aerial camera
drift can move animals across it on paper even when they barely walk.
No OUT crossing happens in this footage.

Simulation (`--simulate`, rendered chute, same pipeline, judged from
rendered pixels only — internal logic check, never the demo): 900
frames, IN 3, OUT 1, 1 GATE BLOCKED (16.6 s dwell) — both directions
and the blocked flag verified end to end.

## Run it (Windows CMD)

```
pip install -r requirements.txt
python livestock_gate_counter.py --source pick
python livestock_gate_counter.py
python livestock_gate_counter.py --source 0
python livestock_gate_counter.py --source gate.mp4 --loop --out demo.mp4
python livestock_gate_counter.py --simulate --duration 31 --out sim.mp4
```

No arguments (or `--source pick`) opens a file picker. Press Q to quit.
Outputs: the video plus `<name>_events.log` and `<name>_summary.txt`.
