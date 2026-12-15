"""Link ball candidates into flight paths, then build:
  - work/ball_track.json : ball x,y per frame (NaN when unknown) + camera x for the vertical crop
  - work/rallies2.json   : rallies cut from the serve that is played to ~1 s after the ball dies

Needs work/ball_cands.json (detect_ball.py), work/hits.json (detect_hits.py --k 4.5),
work/track.json (player-motion centroid fallback).
"""
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d

C = json.load(open("work/ball_cands.json"))
fps, W, H, frames = C["fps"], C["w"], C["h"], C["frames"]
N = len(frames)


def ignored(x, y):  # neighbouring court, far left behind the net
    return x < 0.2 * W and 0.40 * H < y < 0.56 * H


# ---- 1. greedy tracklet linking with constant-velocity prediction ----
active, done = [], []
for f, cands in enumerate(frames):
    cands = [c for c in cands if not ignored(c[0], c[1])]
    for t in [t for t in active if f - t["f"][-1] > 3]:
        active.remove(t); done.append(t)
    pairs = []
    for ci, (x, y, a) in enumerate(cands):
        for ti, t in enumerate(active):
            dt = f - t["f"][-1]
            px, py = t["x"][-1] + t["vx"] * dt, t["y"][-1] + t["vy"] * dt
            d = np.hypot(x - px, y - py)
            gate = 160 if len(t["f"]) == 1 else 35 + 25 * dt
            step = np.hypot(x - t["x"][-1], y - t["y"][-1])
            if d < gate and step > 2.5 * dt:
                pairs.append((d, ci, ti))
    used_c, used_t = set(), set()
    for d, ci, ti in sorted(pairs):
        if ci in used_c or ti in used_t:
            continue
        t, (x, y, a) = active[ti], cands[ci]
        dt = f - t["f"][-1]
        nvx, nvy = (x - t["x"][-1]) / dt, (y - t["y"][-1]) / dt
        t["vx"], t["vy"] = (nvx, nvy) if len(t["f"]) == 1 else (0.5 * t["vx"] + 0.5 * nvx, 0.5 * t["vy"] + 0.5 * nvy)
        t["f"].append(f); t["x"].append(x); t["y"].append(y)
        used_c.add(ci); used_t.add(ti)
    for ci, (x, y, a) in enumerate(cands):
        if ci not in used_c:
            active.append({"f": [f], "x": [x], "y": [y], "vx": 0.0, "vy": 0.0})
done += active

good = []
for t in done:
    if len(t["f"]) < 5:
        continue
    xs, ys = np.array(t["x"]), np.array(t["y"])
    path = np.hypot(np.diff(xs), np.diff(ys)).sum()
    span = np.hypot(xs.max() - xs.min(), ys.max() - ys.min())
    if path > 120 and span > 80:
        good.append(t)

# ---- 2. per-frame ball position (prefer the longest flight when they overlap) ----
bx, by = np.full(N, np.nan), np.full(N, np.nan)
owner = np.zeros(N)
for t in good:
    for f, x, y in zip(t["f"], t["x"], t["y"]):
        if len(t["f"]) > owner[f]:
            bx[f], by[f], owner[f] = x / W, y / H, len(t["f"])
seen = ~np.isnan(bx)
print(f"{len(good)} ball flights, ball seen in {seen.mean()*100:.1f}% of frames")

# ---- 3. rallies: audio hits confirmed by a ball flight nearby ----
hits = json.load(open("work/hits.json"))["hits"]
win = int(0.35 * fps)
conf = [h for h in hits if seen[max(0, int(h * fps) - win): int(h * fps) + win].any()]
shots = []
for h in conf:  # bounces/echoes: a ball can't cross the court in < 0.9 s
    if not shots or h - shots[-1] >= 0.9:
        shots.append(h)
groups, cur = [], []
for h in shots:
    if cur and h - cur[-1] > 3.5:
        groups.append(cur); cur = []
    cur.append(h)
if cur:
    groups.append(cur)

# A serve that nobody returns, followed by another serve within 15 s = fault: drop it.
rallies = []
for i, g in enumerate(groups):
    nxt = groups[i + 1][0] if i + 1 < len(groups) else 1e9
    if len(g) == 1 and nxt - g[0] < 15:
        continue
    # End: where the ball flight after the last shot dies (lands/net/out), max 3 s after it.
    lf = int(g[-1] * fps)
    end_f = lf
    for f in range(lf, min(N, lf + int(3 * fps))):
        if seen[f]:
            end_f = f
        elif f - end_f > int(0.4 * fps):
            break
    end = max(end_f / fps, g[-1] + 0.6)
    rallies.append({"start": g[0], "end": end, "hits": len(g), "times": g})
json.dump(rallies, open("work/rallies2.json", "w"), indent=1)


def mmss(t):
    return f"{int(t//60):02d}:{t%60:04.1f}"


print(f"{len(conf)} confirmed hits -> {len(rallies)} rallies")
for i, r in enumerate(rallies, 1):
    print(f"{i:3d}  {mmss(r['start'])} - {mmss(r['end'])}  {r['end']-r['start']:5.1f}s  {r['hits']:2d} shots")

# ---- 4. camera x: follow the ball; fill short gaps; fall back to players ----
cam = bx.copy()
idx = np.arange(N)
gap_ok = np.zeros(N, bool)
s_idx = idx[seen]
for a, b in zip(s_idx[:-1], s_idx[1:]):
    if 1 < b - a <= int(1.0 * fps):
        gap_ok[a + 1:b] = True
cam[gap_ok] = np.interp(idx[gap_ok], s_idx, bx[seen])
P = json.load(open("work/track.json"))
pl = np.interp(idx / fps, np.arange(len(P["centroid"])) / P["fps"], P["centroid"])
known = ~np.isnan(cam)
# blend toward players where the ball is unknown, smoothly
weight = gaussian_filter1d(known.astype(float), sigma=0.3 * fps)
cam = np.where(known, cam, pl)
cam = weight * gaussian_filter1d(cam, 0.12 * fps) + (1 - weight) * gaussian_filter1d(pl, 0.6 * fps)
cam = gaussian_filter1d(cam, 0.15 * fps)
json.dump({"fps": fps, "x": cam.tolist(), "ball_x": np.nan_to_num(bx, nan=-1).tolist(),
           "ball_y": np.nan_to_num(by, nan=-1).tolist()}, open("work/ball_track.json", "w"))
