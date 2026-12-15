"""Find where the action is (players + ball movement) along the x-axis, over the whole video.

Runs on the low-res proxy (work/proxy.mp4, 8 fps). Writes work/track.json with
one horizontal centre (0..1 of frame width) per proxy frame, smoothed for a calm virtual camera.
Also writes work/motion_heat.jpg to check the mask.
"""
import json
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

cap = cv2.VideoCapture("work/proxy.mp4")
fps = cap.get(cv2.CAP_PROP_FPS)
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Only look at the playing area: below the fence line, and skip the far-left
# strip where the neighbouring court is visible.
mask = np.zeros((H, W), np.uint8)
pts = np.array([[0.20 * W, 0.44 * H], [0.98 * W, 0.47 * H], [W, 0.62 * H], [W, H], [0, H], [0, 0.56 * H]], np.int32)
cv2.fillPoly(mask, [pts], 255)

bg = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=25, detectShadows=False)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
xs, ws, heat, first = [], [], np.zeros((H, W), np.float32), None
xx = np.arange(W, dtype=np.float32)
while True:
    ok, f = cap.read()
    if not ok:
        break
    if first is None:
        first = f.copy()
    fg = bg.apply(f)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
    fg = cv2.bitwise_and(fg, mask)
    heat += fg / 255.0
    col = fg.sum(axis=0).astype(np.float32)
    w = col.sum()
    xs.append(float((col * xx).sum() / w) / W if w > 0 else np.nan)
    ws.append(float(w))

xs = np.array(xs); ws = np.array(ws)
# Fill gaps (no motion) by holding the last known position.
valid = ~np.isnan(xs) & (ws > np.percentile(ws, 20))
idx = np.where(valid, np.arange(len(xs)), 0)
np.maximum.accumulate(idx, out=idx)
filled = xs[idx]
filled[np.isnan(filled)] = 0.5
smooth = gaussian_filter1d(filled, sigma=fps * 0.8)  # ~0.8 s camera lag: calm, not jerky
json.dump({"fps": fps, "x": smooth.tolist(), "raw": filled.tolist()}, open("work/track.json", "w"))

h = heat / heat.max()
vis = (first * 0.5 + np.dstack([np.zeros_like(h), np.zeros_like(h), h * 255]) * 1.0).clip(0, 255).astype(np.uint8)
cv2.polylines(vis, [pts], True, (255, 255, 0), 1)
cv2.imwrite("work/motion_heat.jpg", cv2.resize(vis, (W * 2, H * 2)))
print(f"{len(xs)} frames at {fps:.2f} fps; x range {smooth.min():.2f}-{smooth.max():.2f}")
