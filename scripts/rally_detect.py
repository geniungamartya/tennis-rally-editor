"""Rally detector that combines sound (hits), far-player pose (swings, arm-up serves, movement) and ball flights.
Trains on your marked rallies before --upto and finds rallies after it.

python rally_detect.py --eval            # cross-check on your marked part
python rally_detect.py --apply           # write work/rallies_auto.json + review/guess.json
"""
import argparse, json, numpy as np
from scipy.signal import find_peaks
from pose_events import pose_series
from ball_flights import flights

ap = argparse.ArgumentParser()
ap.add_argument("--truth", default="work/marks_now.json"); ap.add_argument("--upto", type=float, default=232)
ap.add_argument("--eval", action="store_true"); ap.add_argument("--apply", action="store_true")
ap.add_argument("--enter", type=float, default=0.6); ap.add_argument("--exit", type=float, default=0.35)
ap.add_argument("--serve-lead", type=float, default=1.9); ap.add_argument("--end-bias", type=float, default=1.5)
ap.add_argument("--max-pause", type=float, default=2.3); ap.add_argument("--big-swing", type=float, default=6); ap.add_argument("--post", type=float, default=1.0)
args = ap.parse_args()

STEP = 0.25
H = np.array(json.load(open("work/hits.json"))["hits"])
hf = np.load("work/hit_feats.npz"); hx, hn = hf["X"], list(hf["names"])
crisp = hx[:, hn.index("snr8000-16000")]
S = pose_series(); pt = S["t"]
ws = np.nan_to_num(S["wrist_speed"])
sw = pt[find_peaks(ws, height=6, distance=6)[0]]
sw_big = pt[find_peaks(ws, height=args.big_swing, distance=6)[0]]  # clear strokes only
arm = pt[find_peaks(np.nan_to_num(S["wr_up"], nan=-2), height=0.7, distance=12)[0]]
_, F = flights()
fl = [(f["t"][0], f["t"][-1]) for f in F]
T0, T1 = 0.0, min(pt.max(), max(r["t"] for r in _))
grid = np.arange(T0, T1, STEP)


def count(ev, t, a, b):
    return np.sum((ev >= t + a) & (ev <= t + b))


PX = S["x"]; CX = np.nanmedian(PX)


def pres(t, a, b):  # share of frames where the far player is seen in [t+a, t+b]
    m = (pt >= t + a) & (pt <= t + b)
    return float(np.mean(~np.isnan(PX[m]))) if m.any() else 0.0


def side(t, a, b):  # how far the far player is from their usual spot (in frame widths); 0.6 if unseen
    m = (pt >= t + a) & (pt <= t + b)
    v = PX[m]; v = v[~np.isnan(v)]
    return float(np.abs(np.median(v) - CX) / 3840) if len(v) else 0.6


def feats(t):
    near = (H >= t - 1.5) & (H <= t + 1.5)
    ps = (pt >= t - 1.5) & (pt <= t + 1.5)
    bs = np.nanmean(S["body_speed"][ps]) if ps.any() else 0
    pw = np.nanmax(ws[ps]) if ps.any() else 0
    fy = np.nanmedian(S["y"][ps]) if ps.any() else np.nan
    ev = np.sort(np.r_[H[(H >= t - 3) & (H <= t + 3)], sw[(sw >= t - 3) & (sw <= t + 3)]])
    reg = np.std(np.diff(ev)) if len(ev) > 3 else 3.0
    gapmax = np.max(np.diff(np.r_[t - 3, ev, t + 3]))
    return [count(H, t, -1.5, 1.5), count(H, t, -3, 3), np.sum(np.clip(crisp[near], 0, 12)) / 12,
            count(sw, t, -1.5, 1.5), count(sw, t, -3, 3), np.log1p(pw), np.nan_to_num(bs),
            count(arm, t, -0.5, 3.0), count(arm, t, -12, 0),
            sum(1 for a, b in fl if a - 1 <= t <= b + 1), sum(1 for a, b in fl if a - 3 <= t <= b + 3),
            reg, gapmax, np.nan_to_num(fy, nan=1000) / 1000,
            pres(t, -1, 1), pres(t, 0, 3), pres(t, -3, 0), side(t, -1, 1), side(t, 0, 2.5)]


X = np.array([feats(t) for t in grid])
U = [r for r in json.load(open(args.truth)) if r["start"] < args.upto]
y = np.array([any(r["start"] <= t <= r["end"] for r in U) for t in grid]).astype(float)
L = (grid < args.upto - 2) & (grid > 17)  # skip the camera set-up at the start


def fit(Xt, yt, lam=3.0, it=4000):
    mu, sd = Xt.mean(0), Xt.std(0) + 1e-9
    Z = np.c_[(Xt - mu) / sd, np.ones(len(Xt))]; w = np.zeros(Z.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-Z @ w)); w -= 0.3 * (Z.T @ (p - yt) / len(yt) + lam * np.r_[w[:-1], 0] / len(yt))
    return lambda Xn: 1 / (1 + np.exp(-np.c_[(Xn - mu) / sd, np.ones(len(Xn))] @ w))


def segments(times, p):
    sm = np.convolve(p, np.ones(5) / 5, mode="same")
    out, on, s = [], False, 0
    for t, v in zip(times, sm):
        if not on and v >= args.enter: on, s = True, t
        elif on and v < args.exit: on = False; out.append([s, t])
    if on: out.append([s, times[-1]])
    merged = []
    for a, b in out:
        if merged and a - merged[-1][1] < 1.5: merged[-1][1] = b
        else: merged.append([a, b])
    # split at a new serve, and stop where the far player walks out of view
    split = []
    for a, b in merged:
        cuts = [x - args.serve_lead for x in arm if a + 4 < x - args.serve_lead < b - 2]
        for c in cuts:
            split.append([a, c - 0.5]); a = c
        tt = np.arange(a + 3, b, STEP)
        gone = [x for x in tt if pres(x, 0, 2) < 0.35 or side(x, 0, 2) > 0.3]
        e = min(b, gone[0] + args.end_bias) if gone else b
        # a pause with no stroke (hit or swing) longer than any pause inside a rally also ends it
        ev = np.sort(np.r_[H[(H >= a) & (H <= e)], sw_big[(sw_big >= a) & (sw_big <= e)]])
        gaps = np.where(np.diff(ev) > args.max_pause)[0]
        gaps = [g for g in gaps if ev[g] > a + 3]
        if gaps: e = min(e, ev[gaps[0]] + args.end_bias)
        split.append([a, e])
    merged = split
    res = []
    for a, b in merged:
        if b - a < 3: continue
        # start: far-player serve (arm up) near the start -> lead time before it; else first hit/swing
        sv = arm[(arm >= a - 6) & (arm <= a + 3)]
        if len(sv): st = sv[0] - args.serve_lead
        else:
            ev = np.sort(np.r_[H[(H >= a - 2) & (H <= a + 1.5)], sw[(sw >= a - 2) & (sw <= a + 1.5)]])
            st = (ev[0] if len(ev) else a) - 0.5
        # end: last stroke before the player leaves / the probability drops (that drop lags the real end)
        be = b - args.end_bias
        ev = np.sort(np.r_[H[(H >= be - 3) & (H <= be + 0.5)], sw[(sw >= be - 3) & (sw <= be + 0.5)]])
        en = max(st + 3, (ev[-1] if len(ev) else be) + args.post)
        res.append({"start": round(max(0, st), 2), "end": round(en, 2)})
    res.sort(key=lambda r: r["start"])
    out = []
    for r in res:  # pieces of one split rally can overlap after snapping: join them
        if out and r["start"] < out[-1]["end"]:
            out[-1]["end"] = max(out[-1]["end"], r["end"])
        else:
            out.append(r)
    return out


if args.eval:
    p = np.zeros(len(grid))
    blocks = np.floor(grid / 40)
    for bk in np.unique(blocks[L]):
        tr = L & (blocks != bk); te = L & (blocks == bk)
        f = fit(X[tr], y[tr]); p[te] = f(X[te])
    P = segments(grid[L], p[L])
    tot = 0
    for r in U:
        if r["start"] < 17: continue
        best = max(P, key=lambda q: min(q["end"], r["end"]) - max(q["start"], r["start"]), default=None)
        ov = min(best["end"], r["end"]) - max(best["start"], r["start"]) if best else 0
        if ov > 0:
            ds, de = best["start"] - r["start"], best["end"] - r["end"]; tot += abs(ds) + abs(de)
            print(f"  yours {r['start']:7.2f}-{r['end']:7.2f}   found {best['start']:7.2f}-{best['end']:7.2f}   start {ds:+5.1f}s  end {de:+5.1f}s")
        else: print(f"  yours {r['start']:7.2f}-{r['end']:7.2f}   MISSED")
    extra = [q for q in P if all(min(q["end"], r["end"]) - max(q["start"], r["start"]) <= 0 for r in U)]
    print(f"  extra (not a rally): {[(q['start'], q['end']) for q in extra]}   mean boundary error {tot/ (2*len(U)):.1f}s")
if args.apply:
    f = fit(X[L], y[L]); p = f(X)
    after = grid >= args.upto - 1
    P = [q for q in segments(grid[after], p[after]) if q["start"] >= args.upto - 1]
    keep = [{"start": r["start"], "end": r["end"]} for r in U]
    json.dump(keep + P, open("work/rallies_auto.json", "w"))
    json.dump([{"s": r["start"], "e": r["end"]} for r in keep + P], open("review/guess.json", "w"))
    print(f"your {len(keep)} rallies + {len(P)} found after {args.upto:.0f}s ({sum(q['end']-q['start'] for q in P)/60:.1f} min)")
