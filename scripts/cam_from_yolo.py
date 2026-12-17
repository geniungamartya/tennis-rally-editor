"""Build the vertical camera path from YOLO detections (work/yolo.jsonl).

Camera follows the ball. Static false 'balls' are dropped by linking detections into
moving flights. Where the ball is unknown for > 1 s, the camera eases to the on-court
players nearest to where the ball was last seen.
Writes work/cam_ai.json {fps, x[]} (x = crop centre, 0..1 of width) at the video frame rate.
"""
import json, os
import numpy as np
from scipy.ndimage import gaussian_filter1d

# video size/rate: work/meta.json {w, h, fps, dur} if present (written at setup), else the original 4K/24 fps matches
META = json.load(open("work/meta.json")) if os.path.exists("work/meta.json") else {}
W, H = META.get("w", 3840), META.get("h", 2160)
FPS = META.get("fps", 24000 / 1001)
K = W / 3840  # pixel thresholds below were tuned on 4K
if "dur" in META:
    DUR = META["dur"]
else:
    DUR = len(json.load(open("work/track.json"))["x"]) / json.load(open("work/track.json"))["fps"]
CROP = float(os.environ.get("CROP_W", H * 4 / 5)) / W  # crop width (4:5 of the full height by default)
FEET_MIN = float(os.environ.get("FEET_MIN", 0.45))  # players count if their feet are below this fraction of the height

import os
recs = sorted((json.loads(l) for l in open("work/yolo.jsonl")), key=lambda r: r["t"])
# fold in the zoomed far-court pass (separate run, slightly different timestamps)
if os.path.exists("work/yolo_tile.jsonl"):
    rt = np.array([r["t"] for r in recs])
    for l in open("work/yolo_tile.jsonl"):
        q = json.loads(l)
        i = int(np.searchsorted(rt, q["t"]))
        best = min([j for j in (i - 1, i) if 0 <= j < len(rt)], key=lambda j: abs(rt[j] - q["t"]), default=None)
        if best is not None and abs(rt[best] - q["t"]) < 0.045:
            r = recs[best]
            r["b"] += [b for b in q["b"] if all(abs(b[0] - c[0]) > 15 * K or abs(b[1] - c[1]) > 15 * K for c in r["b"])]
ts = np.array([r["t"] for r in recs])


def off_court(x, y):  # neighbouring court on the far left, above our court
    return (x < 0.2 * W and y < 0.56 * H) or y < 0.35 * H and False


# ---- link ball detections into moving flights ----
active, done = [], []
for i, r in enumerate(recs):
    t = r["t"]
    cands = r["b"]  # static spare balls are removed by the flight filter below
    for tr in [tr for tr in active if t - tr["t"][-1] > 0.35]:
        active.remove(tr); done.append(tr)
    pairs = []
    for ci, b in enumerate(cands):
        for ti, tr in enumerate(active):
            dt = t - tr["t"][-1]
            px, py = tr["x"][-1] + tr["vx"] * dt, tr["y"][-1] + tr["vy"] * dt
            d = np.hypot(b[0] - px, b[1] - py)
            gate = K * (2600 * dt + 60) if len(tr["t"]) == 1 else K * (250 * dt + 80) + 0.5 * np.hypot(tr["vx"], tr["vy"]) * dt
            if d < gate:
                pairs.append((d - 200 * K * b[4], ci, ti))
    uc, ut = set(), set()
    for _, ci, ti in sorted(pairs):
        if ci in uc or ti in ut:
            continue
        tr, b = active[ti], cands[ci]
        dt = t - tr["t"][-1]
        vx, vy = (b[0] - tr["x"][-1]) / dt, (b[1] - tr["y"][-1]) / dt
        tr["vx"], tr["vy"] = (vx, vy) if len(tr["t"]) == 1 else (0.4 * tr["vx"] + 0.6 * vx, 0.4 * tr["vy"] + 0.6 * vy)
        tr["t"].append(t); tr["x"].append(b[0]); tr["y"].append(b[1]); tr["c"].append(b[4])
        uc.add(ci); ut.add(ti)
    for ci, b in enumerate(cands):
        if ci not in uc:
            active.append({"t": [t], "x": [b[0]], "y": [b[1]], "c": [b[4]], "vx": 0.0, "vy": 0.0})
done += active

flights = []
for tr in done:
    xs, ys = np.array(tr["x"]), np.array(tr["y"])
    span = np.hypot(xs.max() - xs.min(), ys.max() - ys.min())
    if (len(xs) >= 3 and span > 120 * K) or (len(xs) == 2 and span > 150 * K and max(tr["c"]) > 0.3):
        flights.append(tr)

# ball x per YOLO sample (prefer the flight with highest total confidence)
bx = np.full(len(recs), np.nan); score = np.zeros(len(recs))
tindex = {t: i for i, t in enumerate(ts)}
for tr in flights:
    span = np.ptp(tr["x"]) + np.ptp(tr["y"])
    s = sum(tr["c"]) * (1 + span / (400 * K))  # long fast flights beat jittery short ones (rackets, heads)
    for t, x in zip(tr["t"], tr["x"]):
        i = tindex[t]
        if s > score[i]:
            bx[i], score[i] = x / W, s
seen = ~np.isnan(bx)
print(f"{len(flights)} ball flights; ball found in {seen.mean()*100:.0f}% of analysed frames")


# players on our court per sample (feet below the fence line)
def players(r):
    out = []
    for x, y, w, h, c in r["p"]:
        fy = y + h / 2
        if fy > FEET_MIN * H and h > float(os.environ.get("MIN_H", 0.06)) * H and not off_court(x, fy):
            out.append(x / W)
    return out


# ---- camera target per YOLO sample ----
cam = np.full(len(recs), np.nan)
last_ball, last_t = 0.5, -99
for i, r in enumerate(recs):
    t = r["t"]
    if seen[i]:
        last_ball, last_t = bx[i], t
        cam[i] = bx[i]
        continue
    # short gap: interpolate later; long gap: players nearest the last ball position
    ps = players(r)
    nxt = next((j for j in range(i + 1, min(len(recs), i + 40)) if seen[j]), None)
    if nxt is not None and ts[nxt] - last_t <= 2.5:
        continue  # short gap: interpolated below between the two known ball positions
    if t - last_t > 1.0 and ps:
        near = sorted(ps, key=lambda p: abs(p - last_ball))
        cam[i] = np.mean(near[:2]) if len(near) > 1 and abs(near[0] - near[1]) < CROP * 0.8 else near[0]
# fill remaining gaps (≤1 s ball gaps) by interpolation within each continuous window
ok = ~np.isnan(cam)
cam_i = np.interp(ts, ts[ok], cam[ok])

# ---- resample to video frame rate; outside analysed windows use the old player-motion track ----
N = int(DUR * FPS) + 1
tf = np.arange(N) / FPS
if os.path.exists("work/track.json"):
    P = json.load(open("work/track.json"))
    pl = np.array(P.get("centroid", P["x"]))
    fallback = np.interp(tf, np.arange(len(pl)) / P["fps"], pl)
else:  # no motion track: hold the nearest AI camera position
    fallback = np.interp(tf, ts[~np.isnan(cam)], cam[~np.isnan(cam)])
x = fallback.copy()
covered = np.zeros(N, bool)
# windows = runs of YOLO samples with spacing < 0.2 s
br = np.where(np.diff(ts) > 0.2)[0]
starts, ends = np.r_[0, br + 1], np.r_[br, len(ts) - 1]
for a, b in zip(starts, ends):
    m = (tf >= ts[a]) & (tf <= ts[b])
    x[m] = np.interp(tf[m], ts[a:b + 1], cam_i[a:b + 1]); covered |= m

# smooth: ease pans but keep the ball inside the frame
sm = gaussian_filter1d(x, 0.22 * FPS)
lim = CROP / 2 - 0.035  # ball stays at least ~130 px (4K) inside the crop edge
sm = np.clip(sm, x - lim, x + lim)
sm = gaussian_filter1d(sm, 0.06 * FPS)
json.dump({"fps": FPS, "x": sm.tolist()}, open("work/cam_ai.json", "w"))
print(f"camera path written; {covered.mean()*100:.0f}% of the video covered by AI detections")
