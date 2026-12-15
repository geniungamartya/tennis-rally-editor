"""Detect tennis ball-hit sounds and group them into rallies.

Usage: python detect_hits.py work/audio.wav [--gap 4.0] [--k 6.0]
Writes work/hits.json and work/rallies.json.
"""
import argparse, json
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt, find_peaks
from scipy.ndimage import median_filter

ap = argparse.ArgumentParser()
ap.add_argument("wav")
ap.add_argument("--gap", type=float, default=4.0, help="seconds without a hit that ends a rally")
ap.add_argument("--k", type=float, default=6.0, help="threshold in robust std units above local median")
ap.add_argument("--min-hits", type=int, default=2)
args = ap.parse_args()

sr, x = wavfile.read(args.wav)
x = x.astype(np.float32) / 32768.0

# Ball impacts are short, broadband "pops"; emphasise 1-6 kHz.
sos = butter(4, [1000, 6000], btype="band", fs=sr, output="sos")
y = sosfiltfilt(sos, x)

hop = int(sr * 0.005)  # 5 ms frames
n = len(y) // hop
env = np.sqrt(np.mean(y[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
db = 20 * np.log10(env)

# Onset strength = rise above the local background (1.5 s median).
bg = median_filter(db, size=int(1.5 / 0.005))
onset = db - bg
mad = np.median(np.abs(onset - np.median(onset))) * 1.4826
thr = args.k * mad
peaks, props = find_peaks(onset, height=thr, distance=int(0.35 / 0.005))
# Require a sharp attack: rise of >= 8 dB within 20 ms.
keep = []
for p in peaks:
    lo = max(0, p - 4)
    if db[p] - db[lo:p + 1].min() >= 8:
        keep.append(p)
hits = np.array(keep) * hop / sr  # exact frame length (110 samples is not exactly 5 ms)
strength = onset[keep]

rallies, cur = [], []
for t in hits:
    if cur and t - cur[-1] > args.gap:
        rallies.append(cur); cur = []
    cur.append(float(t))
if cur:
    rallies.append(cur)
rallies = [r for r in rallies if len(r) >= args.min_hits]

json.dump({"hits": hits.tolist(), "strength": strength.tolist()}, open("work/hits.json", "w"))
json.dump([{"start": r[0], "end": r[-1], "hits": len(r), "times": r} for r in rallies],
          open("work/rallies.json", "w"), indent=1)

def mmss(t):
    return f"{int(t//60):02d}:{t%60:04.1f}"
print(f"{len(hits)} hits, {len(rallies)} rallies (thr {thr:.1f} dB, mad {mad:.2f})")
for i, r in enumerate(rallies, 1):
    print(f"{i:3d}  {mmss(r[0])} - {mmss(r[-1])}  {r[-1]-r[0]:5.1f}s  {len(r):2d} hits")
