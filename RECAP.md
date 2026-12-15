# Recap

What was built and how it went, over four real matches recorded on 11 December 2026.

## The goal

The input is an iPhone recording of a tennis match (4K, 24 fps, on a tripod, about 15 minutes, a court that is sometimes quiet and sometimes busy). The aim is three videos per match:

1. **No dead time**: the whole match minus the breaks
2. **Rallies only**: just the points
3. **Vertical highlights**: the best rallies cropped to a phone-friendly frame that follows the ball, similar to what tennis-tracking apps do

It all runs on a MacBook Air M2 (16 GB) with no cloud services.

## Timeline

### Match 1 (IMG_8441): the first version
- **Rallies:** found from the sound of racket hits, then grouped by time.
- **Vertical crop, first try:** followed the "centre of motion" (players moving) on a low-resolution copy.
- **Feedback:** the crop wasn't following the ball, and cuts started late, ended early or included the second serve.
- **Fix, part 1:** a browser **review page** to check and adjust each rally by hand. Those marks are the ground truth for the cuts.
- **Fix, part 2:** **YOLO11** ball and player detection at full 4K resolution inside each rally, with ball detections linked into flights. The camera now follows the ball.
- **Feedback:** the ball was lost at 1:15 and 2:13, and 4:5 was wanted instead of 9:16.
- **Fix:** looser matching for the first two points of a flight, flights ranked by length × confidence, and a clamp so the ball can't drift out of the crop. Switched to 4:5.
- **Result:** ✅ approved.

### Matches 2–4 (IMG_8440, IMG_8439, IMG_8454): batch run
- Found rally candidates for all three first, so they could be reviewed together. The heavy AI tracking ran only afterwards.
- IMG_8440 and IMG_8439 were reviewed, then rendered.
- **IMG_8454 was filmed from a different (corner) angle,** and audio-based detection was poor. Only the first 3:52 was reviewed by hand.

### IMG_8454: a better rally detector
- **Analysis:**
  - Hits are only ~4 dB above background, and points blur together.
  - A **timing bug** made all hit times drift late by 0.23% (up to ~1.8 s).
  - Only the far player is visible.
- **New signals:**
  - **YOLO pose** on the far player: serve = arm above head; swings = wrist speed; leaving the frame = collecting balls.
  - **Ball flights** from a fast 1080p detection pass.
- **Combined learned detector:** trained on the hand-marked 3:52 and applied to the rest.
- **Camera:** follows the far player in a zoomed crop, because following the ball panned to empty court near the camera.

## Results

| Match | Recorded | Rallies | No dead time | Rallies only | Highlights |
|---|---|---|---|---|---|
| IMG_8439 | 06:25 | 46 (reviewed) | 11.5 min | 8.4 min | 8 longest rallies, ball-tracked |
| IMG_8440 | 06:47 | 25 (reviewed) | 5.8 min | 4.1 min | 8 longest rallies, ball-tracked |
| IMG_8441 | 07:00 | reviewed | ✓ | ✓ | 8 longest rallies, ball-tracked |
| IMG_8454 | 07:24 | 33 (8 reviewed + 25 auto) | 8.0 min | 6.0 min | 8 longest rallies, follows the far player |

How well the rally detection worked on the corner-view match (IMG_8454), checked against the hand-marked part:

| | Audio only | Combined (sound + pose + ball) |
|---|---|---|
| Rallies found | merged/split, start/end off by 2–7 s | **8 of 8**, 0 false |
| Mean start/end error | > 4 s | **2.1 s** |
| Serve-started rallies | — | start within ~0.1 s |
| Worst cases | — | one end 8 s late, one end 6 s early |

## Speed (M2, 16 GB)

- **Audio hit detection:** seconds.
- **Light 1080p YOLO pass (rally finding):** about real time.
- **Full 4K YOLO inside rallies:** the slow part. Skipping the zoomed far-court pass (`--no-tile`) roughly halves the time, at the cost of a few more lost-ball moments on the far side.
- **Running several GPU jobs at once** slowed each of them down, so they run one after another.
- **Rendering** with the hardware encoder takes a few minutes per video.

## Ideas for later

- Detect the **near player** with a second camera, or from a higher mount, so both ends of the rally are visible.
- Recognise **stroke types** (serve, forehand, backhand, volley) from pose, for stats and smarter highlights.
- Pick highlights by **rally quality** (shots, distance run) instead of length.
- One command that runs the whole pipeline for a match.
