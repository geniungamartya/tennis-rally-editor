"""Fast YOLO pass (person + ball) on the 1080p review video, for finding rallies.
python yolo_light.py review/match.mp4 --fps 6 --t0 0 --t1 232 --out work/yl.jsonl   (coords in 1920x1080)"""
import argparse, json, os, subprocess, time
import numpy as np
from ultralytics import YOLO
ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("--fps", type=float, default=6)
ap.add_argument("--t0", type=float, default=0); ap.add_argument("--t1", type=float, default=1e9)
ap.add_argument("--out", default="work/yl.jsonl"); args = ap.parse_args()
W, H = 1920, 1080
done = set()
if os.path.exists(args.out):
    done = {round(json.loads(l)["t"], 2) for l in open(args.out)}
dur = min(args.t1, float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", args.src]))) - args.t0
cmd = ["ffmpeg", "-v", "error", "-ss", str(args.t0), "-i", args.src, "-t", f"{dur:.3f}", "-vf", f"fps={args.fps}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
pipe = subprocess.Popen(cmd, stdout=subprocess.PIPE)
model = YOLO("yolo11m.pt"); out = open(args.out, "a"); k = 0; t_start = time.time()
while True:
    buf = pipe.stdout.read(W * H * 3)
    if len(buf) < W * H * 3: break
    t = round(args.t0 + k / args.fps, 2); k += 1
    if t in done: continue
    im = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
    r = model.predict(im, imgsz=1920, conf=0.04, classes=[0, 32], device="mps", verbose=False)[0]
    p, b = [], []
    for (x, y, w, h), c, cl in zip(r.boxes.xywh.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
        (b if cl == 32 else p).append([round(x), round(y), round(w), round(h), round(c, 2)])
    out.write(json.dumps({"t": t, "p": [q for q in p if q[4] >= 0.2], "b": b}) + "\n")
    if k % 120 == 0:
        out.flush(); print(f"{t:.0f}s done, {k/(time.time()-t_start)*60:.0f} frames/min", flush=True)
print("finished", flush=True)
