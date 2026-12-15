"""Link light-pass ball detections (1080p, work/yl.jsonl) into moving flights.
Returns per-sample 'ball in flight' flag + flights list. Import or run for a summary."""
import json, numpy as np


def flights(path="work/yl.jsonl", s=0.5):  # s = coordinate scale vs 4K gates
    recs = sorted((json.loads(l) for l in open(path)), key=lambda r: r["t"])
    active, done = [], []
    for r in recs:
        t = r["t"]
        for tr in [tr for tr in active if t - tr["t"][-1] > 0.4]:
            active.remove(tr); done.append(tr)
        pairs = []
        for ci, b in enumerate(r["b"]):
            for ti, tr in enumerate(active):
                dt = t - tr["t"][-1]
                px, py = tr["x"][-1] + tr["vx"] * dt, tr["y"][-1] + tr["vy"] * dt
                d = np.hypot(b[0] - px, b[1] - py)
                gate = s * (2600 * dt + 60) if len(tr["t"]) == 1 else s * (250 * dt + 80) + 0.5 * np.hypot(tr["vx"], tr["vy"]) * dt
                if d < gate: pairs.append((d - 100 * b[4], ci, ti))
        uc, ut = set(), set()
        for _, ci, ti in sorted(pairs):
            if ci in uc or ti in ut: continue
            tr, b = active[ti], r["b"][ci]; dt = t - tr["t"][-1]
            vx, vy = (b[0] - tr["x"][-1]) / dt, (b[1] - tr["y"][-1]) / dt
            tr["vx"], tr["vy"] = (vx, vy) if len(tr["t"]) == 1 else (0.4 * tr["vx"] + 0.6 * vx, 0.4 * tr["vy"] + 0.6 * vy)
            tr["t"].append(t); tr["x"].append(b[0]); tr["y"].append(b[1]); tr["c"].append(b[4]); uc.add(ci); ut.add(ti)
        for ci, b in enumerate(r["b"]):
            if ci not in uc: active.append({"t": [t], "x": [b[0]], "y": [b[1]], "c": [b[4]], "vx": 0.0, "vy": 0.0})
    done += active
    F = []
    for tr in done:
        xs, ys = np.array(tr["x"]), np.array(tr["y"])
        span = np.hypot(np.ptp(xs), np.ptp(ys))
        if len(xs) >= 3 and span > 120 * s * 2 * 0.5 and max(tr["c"]) > 0.1:
            F.append(tr)
    return recs, F
