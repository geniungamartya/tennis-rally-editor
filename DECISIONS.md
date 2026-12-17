# Decision log

Each entry gives the decision, the options considered, why this one was chosen, and what happened afterwards.

---

### D1. Run everything locally on the Mac
- **Options:** cloud video APIs or hosted AI, versus local tools.
- **Chosen:** local: ffmpeg, Python, and YOLO on Apple Silicon (MPS).
- **Why:** 4K match files are several GB each, so uploading is slow. Local runs are free and private. The M2's GPU and hardware video encoder are fast enough.

### D2. Find rallies from sound first
- **Options:** visual motion, ball detection on every frame, or audio.
- **Chosen:** audio hit detection (1–6 kHz band, onset above a running median, MAD threshold, sharp-attack check).
- **Why:** a racket hit is a distinctive pop. Audio is processed in seconds, while vision on 15 minutes of 4K takes much longer.
- **Outcome:** good enough for side-on views once a human checks it (D4). Not enough for a corner view on a noisy court (D9).

### D3. First vertical camera followed player motion → replaced
- **First try:** the centroid of moving pixels on a low-res copy, smoothed.
- **Problem:** the crop followed whichever player was moving, not the ball.
- **Replaced by:** YOLO ball detection (D5).

### D4. Add a human review step
- **Options:** keep tuning the automatic cuts, or let the user fix them quickly.
- **Chosen:** both. Automatic guesses go into a local web page where each rally's start and end can be adjusted while watching.
- **Why:** points end in ways sound can't see (a ball into the net, a let, a second serve), and a few minutes of review gives exact cuts. The reviewed marks also became **training data** for D10.
- **Detail:** marks live in the browser's localStorage, one key per match, so several matches can be reviewed side by side on different ports.

### D5. YOLO11m with flight linking for the ball
- **Options:** colour-blob detection (a yellow-green moving blob was tried first in `detect_ball.py`), a dedicated tennis-ball model, or general YOLO with the `sports ball` class.
- **Chosen:** YOLO11m on full 4K frames, only inside rallies (±5 s), every 2nd frame.
- **Why:** colour blobs gave many false hits (clothes, signs, leaves). YOLO with flight linking worked out of the box. Limiting it to rally windows saves most of the cost.
- **False balls:** spare balls on the ground, heads and rackets. Solved by linking detections into flights with a velocity gate and keeping only flights that actually move (≥3 points, span > ~120 px).

### D6. Fixing the lost-ball moments (1:15, 2:13 in match 1)
- **Cause 1:** the gate for the 2nd point of a new flight was too tight for a fast serve, so the flight never started.
  - **Fix:** a wide first gate (2600 px/s × dt + 60), then a speed-dependent one.
- **Cause 2:** short jittery "flights" (rackets) beat the real ball.
  - **Fix:** rank flights by total confidence × (1 + span / 400).
- **Cause 3:** smoothing lagged fast shots, so the ball left the crop.
  - **Fix:** clamp the smoothed path so the ball stays ≥ ~130 px inside the crop edge.
- **Also:** removed an "off-court" filter that was dropping real balls flying high over the neighbouring court area.

### D7. 4:5 instead of 9:16
- **User request.** 4:5 shows more of the court width and fits Instagram feed posts. All crop sizes are derived from `--aspect`.

### D8. Batch workflow for several matches
- **Chosen:** find rally candidates for all matches → the user reviews them all → then run the slow 4K AI tracking.
- **Why:** the user's time is the scarce part. Reviewing in one sitting is easiest, and the slow GPU work can run unattended afterwards.
- **Speed:** three GPU jobs in parallel slowed each other down. The user chose the faster setting, without the zoomed far-court pass (`--no-tile`).

### D9. Diagnosing the corner-view match (IMG_8454)
- **Findings:**
  - Hits only ~4 dB above background.
  - Many non-rally pops: bounces before a serve, balls fed back, the neighbouring court.
  - Rally hits come every ~1.05 s, but non-rally sounds come every ~2.2 s and sound slightly duller. They overlap too much to separate on sound alone.
  - An audio-only learned model (`rally_model.py`) got 74% of hits right but still missed boundaries by 2–7 s.
- **Bug found:** the hop was taken as exactly 5 ms when it is 110 samples (4.989 ms), so all times drifted 0.23% late, up to ~1.8 s by the end. Fixed with `hop / sr`. This also explains some "late start" cuts in the first match.

### D10. Combined detector: sound + pose + ball flights, learned from your marks
- **User question:** can YOLO detect serves, returns and swings, and a long gap between swings when the point is over?
- **Tested:**
  - **Serve:** arm above head (wrist above shoulders by more than ~0.7 torso lengths). It appeared at the start of **every** rally the far player served, and **never** between points. The user's marked starts are ~1.9 s before it (bounce and toss), so that lead time is used.
  - **Swings** (wrist-speed peaks): not useful alone, because players also swing between points.
  - **Leaving the frame:** after a point the far player walks off to collect balls within ~3 s. This is a strong end-of-rally cue.
  - **Long pause between strokes** (> 2.3 s with no hit or clear swing): also ends a rally.
  - **Ball flights:** 29 of 36 fell inside marked rallies. The others were balls being rolled or fed back.
- **Model:** logistic regression on a 0.25 s grid, written in numpy (no extra dependencies). Then:
  - hysteresis (enter 0.6 / exit 0.35)
  - split at a new serve
  - end at the first of: player leaves, long pause
  - snap the start to the serve.
- **Validation:** 40-second block cross-validation on the marked part, so it never tests on the same seconds it trained on.
- **Result:** 8/8 rallies, 0 false, mean boundary error 2.1 s (was > 4 s).
- **Spot checks:** two stretches with ball flights outside the detected rallies (270–280 s, 455–467 s) were ball pickup and walking, not missed points.

### D11. Pose only on a band of the 4K frame
- **Why:** the far player is small. Running pose on the full frame at normal size misses keypoints, and running it on the full frame at high resolution is slow.
- **Chosen:** the horizontal band where the far player stands (y 640–1408) at `imgsz 2560`, 12 fps. Keypoints are mapped back to 4K coordinates.
- **Choosing the far player:** box height < 450 px, then nearest to the previous x position.

### D12. Corner view: follow the far player, not the ball
- **Problem:** following the ball panned to empty court near the camera, where the near player is out of view.
- **Chosen:** the crop follows the far player's x position (from pose, smoothed over 0.45 s), zoomed into the far half (`--crop-h 1200 --crop-y 500`).

### D13. Output naming
- `YYYY-MM-DD_HHMM_tennis_{1_no_dead_time,2_rallies_only,3_highlights_4x5}.mp4`, using the recording time from the video's metadata. Several matches on the same morning sort in playing order.
- The very first match was named before this rule (`YYYY-MM-DD_tennis_*`) and was **left as is**, at the user's choice.

### D14. Encoding
- **Horizontal videos:** each rally is re-encoded with HEVC through VideoToolbox (hardware) at 30 Mb/s, and the pieces are then joined without re-encoding. Cutting without re-encoding was avoided because it can only cut at keyframes, which would make cuts land a second or more off.
- **Vertical videos:** HEVC VideoToolbox 12 Mb/s, tagged `hvc1` so they play in Photos and QuickTime.

### D15. Behind-the-baseline view: near-player serve + sound, no learned model
- **Situation:**
  - A new angle with no hand-marked rallies to learn from.
  - The far player is too small for the pose model at 1080p.
  - The near player's serve is unmistakable: arm up, followed within half a second by a loud hit.
- **Chosen:** simple rules (`rally_near.py`), tuned using offsets measured from earlier reviews: you start a rally ~1 s before the first hit and end it ~1.5 s after the last.
- **Outcome:** the guesses were a starting point. The review kept 59 of 82, so the rules guess too many rallies on this angle. The reviewed marks can now train `rally_detect.py`-style models for this view.

### D16. Resolution-independent scripts
- **Why:** the 1080p, 30 fps recordings broke the 4K/24 fps assumptions.
- **Change:** scripts now read the size and frame rate with ffprobe, or from `work/meta.json`. Pixel thresholds tuned on 4K are scaled by width / 3840.

### D17. Rallies-only video ordered longest first
- **User request.** `make_cuts.py --order longest` sorts the segments by length. The no-dead-time video stays in match order.
