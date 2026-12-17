"""Make a vertical (9:16, 1080x1920) video of chosen rallies.

style "track": crop a 9:16 window out of the 4K frame that glides with the action (work/track.json).
style "fit":   whole wide frame in the middle, blurred zoomed copy filling top and bottom.

Usage: python make_vertical.py SRC OUT.mp4 --style track --top 8 [--pre 1.5 --post 1.5] [--only 3,7]
Rally numbers are the same as in make_cuts.py (after dropping blips shorter than --min-dur).
"""
import argparse, json, os, subprocess, tempfile
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("out")
ap.add_argument("--style", choices=["track", "fit"], default="track")
ap.add_argument("--top", type=int, default=8, help="keep the N longest rallies (shown in match order)")
ap.add_argument("--only", default="")
ap.add_argument("--pre", type=float, default=1.5)
ap.add_argument("--post", type=float, default=1.5)
ap.add_argument("--min-dur", type=float, default=1.2)
ap.add_argument("--rallies", default="work/rallies.json")
ap.add_argument("--track", default="work/track.json")
ap.add_argument("--aspect", default="4:5", help="output shape, e.g. 4:5 or 9:16")
ap.add_argument("--crop-h", type=int, default=0, help="zoom: crop height in source pixels (default full height)")
ap.add_argument("--crop-y", type=int, default=0, help="zoom: top of the crop in source pixels")
args = ap.parse_args()

SW, SH = map(int, subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
    "stream=width,height", "-of", "csv=p=0", args.src]).decode().strip().split(",")[:2])
AW, AH = map(int, args.aspect.split(":"))
CH = args.crop_h or SH; CY = args.crop_y if args.crop_h else 0
CW = int(round(CH * AW / AH / 2) * 2)  # crop window width (4:5 at full height: 1728 px in 4K, 864 px in 1080p)
OH = int(round(1080 * AH / AW / 2) * 2)  # output height (1350 for 4:5)

rallies = [r for r in json.load(open(args.rallies)) if r["end"] - r["start"] >= args.min_dur]
for i, r in enumerate(rallies, 1):
    r["n"] = i
if args.only:
    want = {int(x) for x in args.only.split(",")}
    pick = [r for r in rallies if r["n"] in want]
else:
    pick = sorted(sorted(rallies, key=lambda r: r["end"] - r["start"], reverse=True)[: args.top], key=lambda r: r["start"])

track = json.load(open(args.track))
tfps, tx = track["fps"], np.array(track["x"])

tmp = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(args.out)))
lst = open(os.path.join(tmp, "list.txt"), "w")
for k, r in enumerate(pick):
    s, e = max(0, r["start"] - args.pre), r["end"] + args.post
    seg = os.path.join(tmp, f"v{k:03d}.mp4")
    if args.style == "track":
        cmds = os.path.join(tmp, f"c{k:03d}.txt")
        with open(cmds, "w") as f:
            for i in range(int(s * tfps), int(e * tfps) + 2):
                cx = tx[min(i, len(tx) - 1)] * SW
                x = int(np.clip(cx - CW / 2, 0, SW - CW)) // 2 * 2
                f.write(f"{max(0, i / tfps - s):.3f} crop@c x {x};\n")
        x0 = int(np.clip(tx[int(s * tfps)] * SW - CW / 2, 0, SW - CW)) // 2 * 2
        vf = f"sendcmd=f='{cmds}',crop@c=w={CW}:h={CH}:x={x0}:y={CY},scale=1080:{OH}:flags=lanczos,setsar=1"
    else:
        vf = (f"[0:v:0]split[a][b];[a]scale=-2:{OH},crop=1080:{OH},gblur=sigma=40,eq=brightness=-0.08[bg];"
              "[b]scale=1080:-2:flags=lanczos[fg];[bg][fg]overlay=0:(H-h)/2,setsar=1[v]")
    vmap = ["-filter_complex", vf, "-map", "[v]"] if args.style == "fit" else ["-map", "0:v:0", "-vf", vf]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{s:.3f}", "-i", args.src, "-t", f"{e-s:.3f}",
                    *vmap, "-map", "0:a:0",
                    "-c:v", "hevc_videotoolbox", "-b:v", "12M", "-tag:v", "hvc1",
                    "-c:a", "aac", "-b:a", "192k", seg], check=True)
    lst.write(f"file '{seg}'\n")
    print(f"rally {r['n']}: {s:.1f}-{e:.1f}s")
lst.close()
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst.name,
                "-c", "copy", "-movflags", "+faststart", args.out], check=True)
for fn in os.listdir(tmp):
    os.remove(os.path.join(tmp, fn))
os.rmdir(tmp)
print("->", args.out)
