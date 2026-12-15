"""Learn 'rally hit' vs 'other sound' from the rallies you already marked, then find rallies in the rest.

python rally_model.py --truth work/marks_now.json --upto 232 [--eval]
Writes review/guess.json: your marks before --upto, model guesses after it.
"""
import argparse, json, numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--truth", default="work/marks_now.json")
ap.add_argument("--upto", type=float, default=232)
ap.add_argument("--gap", type=float, default=3.0)
ap.add_argument("--thr", type=float, default=0.5)
ap.add_argument("--pre", type=float, default=0.4)
ap.add_argument("--post", type=float, default=1.0)
ap.add_argument("--eval", action="store_true")
args = ap.parse_args()

d = np.load("work/hit_feats.npz"); t, X, names = d["t"], d["X"], list(d["names"])
use = ["snr_db", "decay_db", "peak_db", "snr2000-4000", "snr4000-8000", "snr8000-16000", "dt_prev", "dt_next"]
F = X[:, [names.index(u) for u in use]]
F = np.c_[F, np.log(F[:, -2]), np.log(F[:, -1]), np.minimum(F[:, -2], F[:, -1])]
U = [r for r in json.load(open(args.truth)) if r["start"] < args.upto]
lab = np.full(len(t), -1)
grp = np.full(len(t), -1)
for k in np.where(t < args.upto - 1)[0]:
    inside = [i for i, r in enumerate(U) if r["start"] - 0.3 <= t[k] <= r["end"]]
    lab[k] = int(bool(inside)); grp[k] = inside[0] if inside else 100 + int(t[k] // 20)


def fit(Xt, y, lam=1.0, it=3000):
    mu, sd = Xt.mean(0), Xt.std(0) + 1e-9
    Z = np.c_[(Xt - mu) / sd, np.ones(len(Xt))]
    w = np.zeros(Z.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-Z @ w))
        g = Z.T @ (p - y) / len(y) + lam * np.r_[w[:-1], 0] / len(y)
        w -= 0.5 * g
    return lambda Xn: 1 / (1 + np.exp(-np.c_[(Xn - mu) / sd, np.ones(len(Xn))] @ w)), w


def segment(times, prob):
    keep = times[prob >= args.thr]
    out, cur = [], []
    for h in keep:
        if cur and h - cur[-1] > args.gap:
            out.append(cur); cur = []
        cur.append(h)
    if cur: out.append(cur)
    return [{"start": round(max(0, c[0] - args.pre), 2), "end": round(c[-1] + args.post, 2), "n": len(c)} for c in out if len(c) >= 3]


L = lab >= 0
if args.eval:  # leave-one-group-out: every hit is scored by a model that never saw its rally/gap
    prob = np.zeros(len(t))
    for g in np.unique(grp[L]):
        tr = L & (grp != g)
        f, _ = fit(F[tr], lab[tr])
        prob[grp == g] = f(F[grp == g])
    acc = ((prob[L] >= args.thr) == lab[L]).mean()
    print(f"hit accuracy {acc*100:.0f}%  (rally hits kept {((prob>=args.thr)&(lab==1)).sum()}/{(lab==1).sum()}, other sounds dropped {((prob<args.thr)&(lab==0)).sum()}/{(lab==0).sum()})")
    P = segment(t[L], prob[L])
    for r in U:
        best = max(P, key=lambda p: min(p["end"], r["end"]) - max(p["start"], r["start"]), default=None)
        ov = min(best["end"], r["end"]) - max(best["start"], r["start"]) if best else 0
        print(f"  yours {r['start']:7.2f}-{r['end']:7.2f}   guess " + (f"{best['start']:7.2f}-{best['end']:7.2f}  start {best['start']-r['start']:+5.1f}s end {best['end']-r['end']:+5.1f}s" if ov > 0 else "MISSED"))
    extra = [p for p in P if all(min(p["end"], r["end"]) - max(p["start"], r["start"]) <= 0 for r in U)]
    print(f"  extra guesses that aren't rallies: {len(extra)} {[(p['start'], p['end']) for p in extra]}")
else:
    f, w = fit(F[L], lab[L])
    prob = f(F)
    P = [p for p in segment(t[t >= args.upto - 1], prob[t >= args.upto - 1]) if p["start"] >= args.upto - 1]
    allr = [{"s": r["start"], "e": r["end"]} for r in U] + [{"s": p["start"], "e": p["end"]} for p in P]
    json.dump(allr, open("review/guess.json", "w"))
    print(f"kept your {len(U)} rallies before {args.upto:.0f}s, guessed {len(P)} after ({sum(p['end']-p['start'] for p in P)/60:.1f} min)")
