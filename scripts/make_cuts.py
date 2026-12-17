"""Cut rally segments out of the source video and join them.

Usage: python make_cuts.py SRC rallies.json OUT.mp4 --pre 1.5 --post 2.0 [--min-dur 1.2] [--only 3,7,12] [--order longest]
Writes segments.json next to OUT describing what was kept.
"""
import argparse, json, os, subprocess, tempfile

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("rallies"); ap.add_argument("out")
ap.add_argument("--pre", type=float, default=1.5)
ap.add_argument("--post", type=float, default=2.0)
ap.add_argument("--min-dur", type=float, default=1.2)
ap.add_argument("--only", default="", help="comma list of rally numbers (after filtering) to keep")
ap.add_argument("--bitrate", default="30M")
ap.add_argument("--order", choices=["time", "longest"], default="time", help="longest: longest rally first")
args = ap.parse_args()

dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                     "-of", "csv=p=0", args.src]))
rallies = [r for r in json.load(open(args.rallies)) if r["end"] - r["start"] >= args.min_dur]
for i, r in enumerate(rallies, 1):
    r["n"] = i
if args.only:
    want = {int(x) for x in args.only.split(",")}
    rallies = [r for r in rallies if r["n"] in want]

segs = []
for r in rallies:
    s, e = max(0, r["start"] - args.pre), min(dur, r["end"] + args.post)
    if segs and s <= segs[-1]["e"]:
        segs[-1]["e"] = e; segs[-1]["n"].append(r["n"])
    else:
        segs.append({"s": s, "e": e, "n": [r["n"]]})
if args.order == "longest":  # play order: longest segment first (stable for equal lengths)
    segs.sort(key=lambda g: g["e"] - g["s"], reverse=True)

tmp = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(args.out)))
lst = os.path.join(tmp, "list.txt")
with open(lst, "w") as f:
    for i, g in enumerate(segs):
        p = os.path.join(tmp, f"seg{i:03d}.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{g['s']:.3f}", "-i", args.src,
                        "-t", f"{g['e']-g['s']:.3f}", "-map", "0:v:0", "-map", "0:a:0",
                        "-c:v", "hevc_videotoolbox", "-b:v", args.bitrate, "-tag:v", "hvc1",
                        "-c:a", "aac", "-b:a", "192k", p], check=True)
        f.write(f"file '{p}'\n")
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst,
                "-c", "copy", "-movflags", "+faststart", args.out], check=True)
for fn in os.listdir(tmp):
    os.remove(os.path.join(tmp, fn))
os.rmdir(tmp)
json.dump(segs, open(os.path.splitext(args.out)[0] + "_segments.json", "w"), indent=1)
total = sum(g["e"] - g["s"] for g in segs)
print(f"{len(segs)} segments, {total/60:.1f} min of {dur/60:.1f} min -> {args.out}")
