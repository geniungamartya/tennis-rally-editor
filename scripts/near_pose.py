"""Near-player signals from work/pose.jsonl, for a camera behind the baseline (near player large in frame).
near_series() -> dict of arrays at the pose frame rate: t, x, y (feet), h, wr_up, wrist_speed, body_speed.
wr_up = highest wrist above the shoulders in torso lengths (serve toss/hit > ~0.8)."""
import json, numpy as np


def near_series(path="work/pose.jsonl", frame_h=1080, min_h=0.12):
    recs = sorted((json.loads(l) for l in open(path)), key=lambda r: r["t"])
    t = np.array([r["t"] for r in recs]); n = len(t)
    out = {k: np.full(n, np.nan) for k in ["x", "y", "h", "wr_up", "wx", "wy"]}
    prev = None
    for i, r in enumerate(recs):
        # the near player: tall box with feet low in the frame; keep the one closest to the last position
        c = [p for p in r["p"] if p[3] > min_h * frame_h and p[1] + p[3] / 2 > 0.5 * frame_h]
        if not c: continue
        p = min(c, key=lambda p: abs(p[0] - prev) - 2 * p[3]) if prev is not None else max(c, key=lambda p: p[3])
        prev = p[0]
        kp = np.array(p[5]); ok = kp[:, 2] > 0.3
        def pt(*ids):
            v = [kp[j, :2] for j in ids if ok[j]]
            return np.mean(v, 0) if v else None
        sh, hip = pt(5, 6), pt(11, 12)
        out["x"][i], out["y"][i], out["h"][i] = p[0], p[1] + p[3] / 2, p[3]
        if sh is None or hip is None: continue
        torso = np.linalg.norm(sh - hip) + 1e-6
        wr = [kp[j, :2] for j in (9, 10) if ok[j]]
        if wr:
            out["wr_up"][i] = max((sh[1] - w[1]) / torso for w in wr)
            far = max(wr, key=lambda w: np.linalg.norm(w - hip))
            out["wx"][i], out["wy"][i] = (far - hip) / torso
    out["t"] = t
    dt = np.diff(t, prepend=t[0] - 0.125)
    out["wrist_speed"] = np.hypot(np.diff(out["wx"], prepend=np.nan), np.diff(out["wy"], prepend=np.nan)) / dt
    out["body_speed"] = np.abs(np.diff(out["x"], prepend=np.nan)) / dt / np.nanmedian(out["h"])
    return out
