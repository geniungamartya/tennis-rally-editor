"""Detect tennis-ball candidates in every frame (1920x1080, full frame rate).

A candidate = small yellow-green blob that differs from BOTH the previous and next frame
(so it is moving, not static). Writes work/ball_cands.json: {fps, w, h, frames: [[x,y,area],...]}.
Usage: python detect_ball.py SRC
"""
import json, subprocess, sys
import cv2
import numpy as np

src = sys.argv[1]
W, H = 1920, 1080
fps = 24000 / 1001
proc = subprocess.Popen(["ffmpeg", "-v", "error", "-hwaccel", "videotoolbox", "-i", src, "-map", "0:v:0",
                         "-vf", f"scale={W}:{H}", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"],
                        stdout=subprocess.PIPE, bufsize=W * H * 3 * 4)
fsz = W * H * 3


def read():
    b = proc.stdout.read(fsz)
    return None if len(b) < fsz else np.frombuffer(b, np.uint8).reshape(H, W, 3)


prev, cur = read(), read()
pg, cg = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY), cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY)
frames = [[]]
k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
while True:
    nxt = read()
    if nxt is None:
        frames.append([])
        break
    ng = cv2.cvtColor(nxt, cv2.COLOR_BGR2GRAY)
    d1 = cv2.threshold(cv2.absdiff(cg, pg), 15, 255, cv2.THRESH_BINARY)[1]
    d2 = cv2.threshold(cv2.absdiff(cg, ng), 15, 255, cv2.THRESH_BINARY)[1]
    hsv = cv2.cvtColor(cur, cv2.COLOR_BGR2HSV)
    col = cv2.inRange(hsv, (22, 55, 100), (52, 255, 255))
    m = cv2.bitwise_and(cv2.bitwise_and(d1, d2), col)
    m = cv2.dilate(m, k)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    fr = []
    for i in range(1, n):
        a = int(st[i, 4]); w, h = st[i, 2], st[i, 3]
        if 4 <= a <= 400 and max(w, h) <= 4 * max(1, min(w, h)) + 4:
            fr.append([round(float(cen[i][0]), 1), round(float(cen[i][1]), 1), a])
    frames.append(fr)
    pg, cg, cur = cg, ng, nxt
    if len(frames) % 2400 == 0:
        print(f"{len(frames)/fps/60:.1f} min", flush=True)
json.dump({"fps": fps, "w": W, "h": H, "frames": frames}, open("work/ball_cands.json", "w"))
print("frames", len(frames), "candidates", sum(len(f) for f in frames))
