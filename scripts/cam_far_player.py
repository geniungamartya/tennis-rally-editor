"""Camera path that follows the far player (pose data), for the corner view where the near player is off-screen.
Writes work/cam_far.json {fps, x[]} (crop centre, 0..1 of width)."""
import json, numpy as np
from scipy.ndimage import gaussian_filter1d
from pose_events import pose_series
W, FPS = 3840, 24000 / 1001
S = pose_series(); t, x = S["t"], S["x"]
ok = ~np.isnan(x)
dur = len(json.load(open("work/track.json"))["x"]) / json.load(open("work/track.json"))["fps"]
tf = np.arange(int(dur * FPS) + 1) / FPS
xf = np.interp(tf, t[ok], x[ok]) / W  # hold/interpolate through short gaps
sm = gaussian_filter1d(xf, 0.45 * FPS)  # calm pan, still keeps up with a sprint
json.dump({"fps": FPS, "x": sm.tolist()}, open("work/cam_far.json", "w"))
print(f"far player seen in {ok.mean()*100:.0f}% of pose frames")
