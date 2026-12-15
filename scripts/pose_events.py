"""Far-player events from work/pose.jsonl: swings, serve (arm above head), bending (picking up a ball).
pose_series() -> dict of arrays at the pose frame rate."""
import json, numpy as np


def pose_series(path="work/pose.jsonl", max_h=450):
    recs = sorted((json.loads(l) for l in open(path)), key=lambda r: r["t"])
    t = np.array([r["t"] for r in recs])
    n = len(t)
    out = {k: np.full(n, np.nan) for k in ["x", "y", "h", "wr_up", "wrist_rel_x", "wrist_rel_y", "bend", "conf"]}
    prev = None
    for i, r in enumerate(recs):
        cands = [p for p in r["p"] if p[3] < max_h]  # the far player is small; skip anyone close to the camera
        if not cands: continue
        if prev is not None:
            cands.sort(key=lambda p: abs(p[0] - prev) - 300 * p[4])
        else:
            cands.sort(key=lambda p: -p[4])
        p = cands[0]; prev = p[0]
        kp = np.array(p[5])
        ok = kp[:, 2] > 0.3
        def pt(*ids):
            v = [kp[j, :2] for j in ids if ok[j]]
            return np.mean(v, 0) if v else None
        sh, hip, nose = pt(5, 6), pt(11, 12), pt(0, 1, 2)
        if sh is None or hip is None: continue
        torso = np.linalg.norm(sh - hip) + 1e-6
        out["x"][i], out["y"][i], out["h"][i], out["conf"][i] = p[0], p[1], p[3], p[4]
        wr = [kp[j, :2] for j in (9, 10) if ok[j]]
        if wr:
            # highest wrist above the shoulders, in torso lengths (serve toss/hit > ~0.8)
            out["wr_up"][i] = max((sh[1] - w[1]) / torso for w in wr)
            far = max(wr, key=lambda w: np.linalg.norm(w - hip))
            out["wrist_rel_x"][i], out["wrist_rel_y"][i] = (far - hip) / torso
        # bending over: head drops toward hip height
        if nose is not None:
            out["bend"][i] = (hip[1] - nose[1]) / p[3]
    out["t"] = t
    dt = np.diff(t, prepend=t[0] - 1 / 12)
    wx, wy = out["wrist_rel_x"], out["wrist_rel_y"]
    out["wrist_speed"] = np.hypot(np.diff(wx, prepend=np.nan), np.diff(wy, prepend=np.nan)) / dt  # torso lengths / s
    out["body_speed"] = np.abs(np.diff(out["x"], prepend=np.nan)) / dt / np.nanmedian(out["h"])  # heights / s
    return out
