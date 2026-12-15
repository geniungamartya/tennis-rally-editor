"""Sound features for every detected hit (work/hits.json), from work/audio48.wav (stereo).
Writes work/hit_feats.npz: t, X (features), names."""
import json, numpy as np
from scipy.io import wavfile
sr, a = wavfile.read("work/audio48.wav"); a = a.astype(np.float32) / 32768
if a.ndim == 1: a = np.stack([a, a], 1)
PAD = sr  # 1 s of silence each side so edge hits work
a = np.pad(a, ((PAD, PAD), (0, 0))); m = a.mean(1)
hits = np.array(json.load(open("work/hits.json"))["hits"])
bands = [(100, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 16000)]
win = int(0.064 * sr); f = np.fft.rfftfreq(win, 1 / sr); hann = np.hanning(win)
from scipy.signal import butter
BP = {(lo, hi): butter(4, [lo, min(hi, sr / 2 - 1)], btype="band", fs=sr, output="sos") for lo, hi in bands[1:]}
rows = []
for t in hits:
    i = int(t * sr) + PAD
    # refine onset: max abs in +-15 ms
    j0, j1 = max(0, i - int(.015 * sr)), i + int(.015 * sr)
    p = j0 + int(np.argmax(np.abs(m[j0:j1])))
    seg = m[p - int(.004 * sr): p - int(.004 * sr) + win]
    if len(seg) < win: seg = np.pad(seg, (0, win - len(seg)))
    S = np.abs(np.fft.rfft(seg * hann)) ** 2 + 1e-12
    tot = S.sum()
    be = [10 * np.log10(S[(f >= lo) & (f < hi)].sum() / tot) for lo, hi in bands]
    cen = (S * f).sum() / tot
    pre = m[p - int(.3 * sr): p - int(.02 * sr)]
    e = lambda x: 10 * np.log10(np.mean(x ** 2) + 1e-12)
    peak = e(m[p - int(.003 * sr): p + int(.005 * sr)])
    early, late = e(m[p: p + int(.015 * sr)]), e(m[p + int(.02 * sr): p + int(.08 * sr)])
    L, R = a[p - int(.003 * sr): p + int(.01 * sr)].T
    lr = e(L) - e(R)
    # per-band level of the hit over the background just before it (the 'pock' vs a dull thud)
    from scipy.signal import sosfilt, butter
    bsnr = []
    for lo, hi in bands[1:]:
        sos = BP[(lo, hi)]
        y = sosfilt(sos, m[p - int(.35 * sr): p + int(.04 * sr)])
        bsnr.append(e(y[-int(.042 * sr):-int(.01 * sr)]) - e(y[: int(.3 * sr)]))
    rows.append([peak, peak - e(pre), early - late, cen / 1000, lr, *be, *bsnr])
names = ["peak_db", "snr_db", "decay_db", "centroid_khz", "lr_db"] + [f"b{lo}-{hi}" for lo, hi in bands] + [f"snr{lo}-{hi}" for lo, hi in bands[1:]]
X = np.array(rows)
# timing context
dprev = np.r_[9, np.diff(hits)]; dnext = np.r_[np.diff(hits), 9]
X = np.c_[X, np.minimum(dprev, 9), np.minimum(dnext, 9)]
names += ["dt_prev", "dt_next"]
np.savez("work/hit_feats.npz", t=hits, X=X, names=names)
print(len(hits), "hits,", X.shape[1], "features")
