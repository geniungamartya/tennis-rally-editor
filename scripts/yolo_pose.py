"""YOLO pose on a horizontal band of the 4K video (where the far player stands), for swing/serve detection.
python yolo_pose.py SRC --fps 12 --t0 0 --t1 232 --y0 640 --y1 1408 --out work/pose.jsonl
Each line: {"t", "p": [[x, y, w, h, conf, [[kx, ky, kc] * 17]], ...]} in source frame coordinates (any resolution)."""
import argparse, json, os, subprocess, time
import numpy as np
from ultralytics import YOLO
ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("--fps", type=float, default=12)
ap.add_argument("--t0", type=float, default=0); ap.add_argument("--t1", type=float, default=1e9)
ap.add_argument("--y0", type=int, default=640); ap.add_argument("--y1", type=int, default=1408)
ap.add_argument("--out", default="work/pose.jsonl"); ap.add_argument("--imgsz", type=int, default=2560); args = ap.parse_args()
W = int(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width", "-of", "csv=p=0", args.src]))
BH = args.y1 - args.y0
done = set()
if os.path.exists(args.out):
    done = {round(json.loads(l)["t"], 2) for l in open(args.out)}
dur = min(args.t1, float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", args.src]))) - args.t0
cmd = ["ffmpeg", "-v", "error", "-ss", str(args.t0), "-i", args.src, "-t", f"{dur:.3f}",
       "-vf", f"fps={args.fps},crop={W}:{BH}:0:{args.y0}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
pipe = subprocess.Popen(cmd, stdout=subprocess.PIPE)
model = YOLO("yolo11m-pose.pt"); out = open(args.out, "a"); k = 0; t_start = time.time()
while True:
    buf = pipe.stdout.read(W * BH * 3)
    if len(buf) < W * BH * 3: break
    t = round(args.t0 + k / args.fps, 2); k += 1
    if t in done: continue
    im = np.frombuffer(buf, np.uint8).reshape(BH, W, 3)
    r = model.predict(im, imgsz=args.imgsz, conf=0.25, device="mps", verbose=False)[0]
    ps = []
    if r.keypoints is not None:
        for (x, y, w, h), c, kp in zip(r.boxes.xywh.tolist(), r.boxes.conf.tolist(), r.keypoints.data.tolist()):
            ps.append([round(x), round(y) + args.y0, round(w), round(h), round(c, 2),
                       [[round(a), round(b) + args.y0, round(s, 2)] for a, b, s in kp]])
    out.write(json.dumps({"t": t, "p": ps}) + "\n")
    if k % 240 == 0:
        out.flush(); print(f"{t:.0f}s done, {k/(time.time()-t_start)*60:.0f} frames/min", flush=True)
print("finished", flush=True)
