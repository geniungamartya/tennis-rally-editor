"""Virtual camera that follows the ball's path, using hit times from the audio.

At each hit the camera aims at the player who hits; between hits it pans toward the
player who will hit next, like the ball crossing the court. Outside rallies it falls
back to the motion centroid from track_action.py.

Needs: work/proxy.mp4, work/rallies.json, work/track.json (from track_action.py).
Overwrites work/track.json "x" (keeps the old one as "centroid").
"""
import json
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

cap = cv2.VideoCapture("work/proxy.mp4")
fps = cap.get(cv2.CAP_PROP_FPS)
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
mask = np.zeros((H, W), np.uint8)
pts = np.array([[0.20 * W, 0.44 * H], [0.98 * W, 0.47 * H], [W, 0.62 * H], [W, H], [0, H], [0, 0.56 * H]], np.int32)
cv2.fillPoly(mask, [pts], 255)

bg = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=25, detectShadows=False)
k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 11))  # join a player's limbs into one blob
blobs = []  # per frame: list of (x_center 0..1, area, motion)
prev = None
while True:
    ok, f = cap.read()
    if not ok:
        break
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    fg = bg.apply(f)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k3)
    fg = cv2.bitwise_and(fg, mask)
    fgc = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k_close)
    diff = cv2.absdiff(g, prev) if prev is not None else np.zeros_like(g)
    prev = g
    n, lab, st, cen = cv2.connectedComponentsWithStats(fgc)
    fr = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 25 or h < 8:
            continue
        mot = float(diff[lab == i].astype(np.float32).sum()) / a
        fr.append((float(cen[i][0]) / W, float(a), mot))
    blobs.append(fr)

N = len(blobs)
track = json.load(open("work/track.json"))
centroid = np.array(track.get("centroid", track["x"]))
x = centroid.copy()
rallies = json.load(open("work/rallies.json"))


def players_near(t):
    """Two biggest blobs around time t (players); returns list of (x, area, motion)."""
    i0, i1 = max(0, int((t - 0.25) * fps)), min(N - 1, int((t + 0.25) * fps))
    cand = [b for i in range(i0, i1 + 1) for b in blobs[i]]
    cand.sort(key=lambda b: -b[1])
    out = []
    for b in cand:  # pick distinct people (at least 6% of width apart)
        if all(abs(b[0] - o[0]) > 0.06 for o in out):
            out.append(b)
        if len(out) == 2:
            break
    return out


for r in rallies:
    keys = []  # (time, x of hitter)
    last = None
    shots = []  # a ball can't cross the court in < 0.9 s: extra "hits" are bounces/echoes
    for t in r["times"]:
        if not shots or t - shots[-1] >= 0.9:
            shots.append(t)
    for j, t in enumerate(shots):
        ps = players_near(t)
        if not ps:
            continue
        if last is None:
            hit = max(ps, key=lambda b: b[2])  # first shot (serve): the one swinging hardest
        elif len(ps) == 2:
            hit = max(ps, key=lambda b: abs(b[0] - last))  # shots alternate sides
        else:
            hit = ps[0]
        last = hit[0]
        keys.append((t, hit[0]))
    if not keys:
        continue
    # Before the first hit: hold on the server. After the last: drift toward where the ball went.
    kt = np.array([max(0, r["start"] - 2.0)] + [k[0] for k in keys] + [r["end"] + 2.0])
    kx = np.array([keys[0][1]] + [k[1] for k in keys] + [keys[-1][1]])
    i0, i1 = int(kt[0] * fps), min(N, int(kt[-1] * fps) + 1)
    ts = np.arange(i0, i1) / fps
    x[i0:i1] = np.interp(ts, kt, kx)

# Light smoothing so pans ease in/out, then limit pan speed (max ~35% of width per second).
x = gaussian_filter1d(x, sigma=fps * 0.35)
vmax = 0.35 / fps
for i in range(1, N):
    x[i] = x[i - 1] + np.clip(x[i] - x[i - 1], -vmax, vmax)
track.update({"centroid": centroid.tolist(), "x": x.tolist()})
json.dump(track, open("work/track.json", "w"))
print(f"ball-path track over {len(rallies)} rallies, {N} frames")
