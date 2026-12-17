"""Rally guesses for a camera behind the baseline: sound hits + the near player's serve (pose).

The near player's hits are loud; the far player's are often too faint to detect. So:
- a near serve = arm above head (pose) with a hit within ~0.8 s -> always starts a new rally
- hits are grouped with a longer gap (far-player shots in between can be silent)
- far-player serve rallies start earlier before the first heard hit (the return)
Start/end offsets come from how you marked earlier matches (start ~1 s before the first hit, end ~1.5 s after the last).

python rally_near.py [--gap 4.5]   -> work/rallies_auto.json + review/guess.json
"""
import argparse, json, numpy as np
from scipy.signal import find_peaks
from near_pose import near_series

ap = argparse.ArgumentParser()
ap.add_argument("--gap", type=float, default=4.5)
ap.add_argument("--near-lead", type=float, default=1.0, help="start this long before a near serve hit")
ap.add_argument("--far-lead", type=float, default=2.0, help="start this long before the first hit when the far player served")
ap.add_argument("--post", type=float, default=1.8)
args = ap.parse_args()

H = np.array(json.load(open("work/hits.json"))["hits"])
meta = json.load(open("work/meta.json"))
S = near_series(frame_h=meta["h"]); t = S["t"]
pk, _ = find_peaks(np.nan_to_num(S["wr_up"], nan=-3), height=0.8, distance=8)
serves = []
for a in t[pk]:
    h = H[(H >= a - 0.3) & (H <= a + 0.8)]
    if len(h): serves.append(float(h[0]))
serves = np.array(sorted(set(serves)))

groups, cur = [], []
for h in H:
    new_serve = len(serves) and np.any(np.isclose(serves, h)) and cur and h - cur[-1] > 2.5
    if cur and (h - cur[-1] > args.gap or new_serve):
        groups.append(cur); cur = []
    cur.append(float(h))
if cur: groups.append(cur)

out = []
for g in groups:
    has_serve = np.any(np.isclose(serves, g[0]))
    if len(g) < 3 and not (has_serve and len(g) >= 2): continue
    st = g[0] - (args.near_lead if has_serve else args.far_lead)
    en = g[-1] + args.post
    if out and st < out[-1]["end"]:
        if has_serve:  # a serve always starts a new rally: cut the previous one just before it
            out[-1]["end"] = round(max(out[-1]["start"] + 1, st - 0.2), 2)
        else:
            out[-1]["end"] = round(max(out[-1]["end"], en), 2); continue
    out.append({"start": round(max(0, st), 2), "end": round(min(meta["dur"], en), 2), "hits": len(g), "near_serve": bool(has_serve)})

json.dump(out, open("work/rallies_auto.json", "w"), indent=1)
json.dump([{"s": r["start"], "e": r["end"]} for r in out], open("review/guess.json", "w"))
tot = sum(r["end"] - r["start"] for r in out)
print(f"{len(serves)} near serves, {len(out)} rallies ({sum(r['near_serve'] for r in out)} served by the near player), {tot/60:.1f} min")
