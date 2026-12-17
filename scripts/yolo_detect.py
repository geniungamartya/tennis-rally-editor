"""Run YOLO (person + sports ball) on 4K frames around every candidate rally.

Usage: python yolo_detect.py SRC [--every 2] [--pad 5]
Appends to work/yolo.jsonl: {"t": seconds, "p": [[x,y,w,h,conf],...], "b": [[x,y,w,h,conf],...]}
(pixel coords in the source frame). Already-processed times are skipped, so it can resume.
"""
import argparse, json, os, subprocess
import numpy as np
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("--every", type=int, default=2)
ap.add_argument("--pad", type=float, default=5.0)
ap.add_argument("--rallies", default="work/rallies.json")
ap.add_argument("--tile-only", action="store_true", help="only run the zoomed far-court pass")
ap.add_argument("--out", default="work/yolo.jsonl")
ap.add_argument("--no-tile", action="store_true", help="skip the zoomed far-court pass (faster)")
args = ap.parse_args()

_pr = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                              "stream=width,height,r_frame_rate", "-of", "csv=p=0", args.src]).decode().strip().split(",")
W, H = int(_pr[0]), int(_pr[1]); _a, _b = map(int, _pr[2].split("/")); FPS = _a / _b
out_path = args.out
_tf = [float(v) for v in os.environ.get("TILE", "0,0.352,0.6,0.648").split(",")]  # far court, fractions of the frame
TX0, TY0, TX1, TY1 = int(_tf[0] * W), int(_tf[1] * H), int(_tf[2] * W), int(_tf[3] * H)
IMGSZ_FULL = int(round(W * 2 / 3 / 32) * 32) if W >= 3000 else 2560  # 4K: 2560; 1080p: upscale 1.33x for the small ball
IMGSZ_TILE = int(round((TX1 - TX0) * 1.5 / 32) * 32) if W >= 3000 else int(round((TX1 - TX0) * 2 / 32) * 32)
done = set()
if os.path.exists(out_path):
    for line in open(out_path):
        done.add(round(json.loads(line)["t"], 2))

wins = []
for r in json.load(open(args.rallies)):
    s, e = max(0, r["start"] - args.pad), r["end"] + args.pad
    if wins and s <= wins[-1][1]:
        wins[-1][1] = max(wins[-1][1], e)
    else:
        wins.append([s, e])
total = sum(e - s for s, e in wins)
print(f"{len(wins)} windows, {total/60:.1f} min of video", flush=True)

model = YOLO("yolo11m.pt")
out = open(out_path, "a")
fsz = W * H * 3
processed = 0.0
for s, e in wins:
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-hwaccel", "videotoolbox", "-ss", f"{s:.3f}", "-i", args.src,
                             "-t", f"{e-s:.3f}", "-map", "0:v:0", "-vf", f"select='not(mod(n\\,{args.every}))'",
                             "-fps_mode", "passthrough", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"],
                            stdout=subprocess.PIPE, bufsize=fsz * 2)
    k = 0
    batch, times = [], []
    while True:
        b = proc.stdout.read(fsz)
        if len(b) < fsz:
            break
        t = round(s + k * args.every / FPS, 2); k += 1
        if t in done:
            continue
        batch.append(np.frombuffer(b, np.uint8).reshape(H, W, 3)); times.append(t)
        if len(batch) == 1:
            full = [None] * len(batch) if args.tile_only else model.predict(
                batch, imgsz=IMGSZ_FULL, conf=0.03, classes=[0, 32], device="mps", verbose=False)
            tiles = [None] * len(batch) if args.no_tile else model.predict(
                [im[TY0:TY1, TX0:TX1] for im in batch], imgsz=IMGSZ_TILE, conf=0.03, classes=[32], device="mps", verbose=False)
            for t_, r, tr in zip(times, full, tiles):
                rec = {"t": t_, "p": [], "b": []}
                if r is not None:
                    xywh, conf, cls = r.boxes.xywh.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()
                    rec["p"] = [[*map(lambda v: round(float(v), 1), xywh[i]), round(float(conf[i]), 3)]
                                for i in range(len(cls)) if cls[i] == 0 and conf[i] >= 0.2]
                    rec["b"] = [[*map(lambda v: round(float(v), 1), xywh[i]), round(float(conf[i]), 3)]
                                for i in range(len(cls)) if cls[i] == 32]
                xywh, conf = (tr.boxes.xywh.cpu().numpy(), tr.boxes.conf.cpu().numpy()) if tr is not None else ([], [])
                for i in range(len(conf)):
                    x, y = float(xywh[i][0]) + TX0, float(xywh[i][1]) + TY0
                    if all(abs(x - b[0]) > 15 or abs(y - b[1]) > 15 for b in rec["b"]):
                        rec["b"].append([round(x, 1), round(y, 1), round(float(xywh[i][2]), 1), round(float(xywh[i][3]), 1), round(float(conf[i]), 3)])
                if args.tile_only:
                    rec["tile_only"] = True
                out.write(json.dumps(rec) + "\n")
            out.flush()
            batch, times = [], []
    proc.wait()
    processed += e - s
    print(f"done {processed/60:.1f}/{total/60:.1f} min of video", flush=True)
print("finished")
