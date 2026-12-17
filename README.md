# Tennis Rally Editor

Turns a phone recording of a tennis match (iPhone, 4K, 24 fps, on a tripod) into three videos:

1. **No dead time**: the match without the long breaks between games
2. **Rallies only**: every point, nothing in between
3. **Highlights (4:5 vertical)**: the longest rallies, cropped to a moving window that follows the ball (or the far player)

Everything runs locally on a Mac with Apple Silicon. Ball, player and pose detection use YOLO11 on the GPU (PyTorch MPS), and video encoding uses the hardware encoder (VideoToolbox).

See also:
- [RECAP.md](RECAP.md): what was built and the results on four real matches
- [DECISIONS.md](DECISIONS.md): decision log, including what was tried, what failed and why

---

## Setup

```bash
brew install ffmpeg
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

The YOLO weights (`yolo11m.pt`, `yolo11m-pose.pt`) download automatically the first time ultralytics runs.

All scripts read and write a `work/` folder in the directory they run from, so use **one folder per match**. Put the scripts in that folder, or link them in.

## Pipeline

```
 video.MOV
   │
   ├─ audio ─────► detect_hits.py ──► hits + candidate rallies
   │                                     │
   │               (corner/hard angles)  ▼
   ├─ 1080p ─────► yolo_light.py ───► ball_flights.py ─┐
   ├─ 4K band ───► yolo_pose.py ────► pose_events.py ──┼─► rally_detect.py ─► rallies
   │               hit_features.py ────────────────────┘          │
   │                                                              ▼
   │                                         review/ (you check/fix in a browser)
   │                                                              │
   │                                                              ▼
   ├────────────────────────────────────────► make_cuts.py ─► 1_no_dead_time / 2_rallies_only
   │
   └─ 4K ────────► yolo_detect.py ──► cam_from_yolo.py  ─┐
                   (or pose) ────────► cam_far_player.py ─┴─► make_vertical.py ─► 3_highlights_4x5
```

| Script | Purpose |
|---|---|
| `detect_hits.py` | Racket-hit sounds → hit times → candidate rallies |
| `review/serve.py`, `review/index.html` | Local review page: play the match, adjust rally start/end, save |
| `yolo_light.py` | Fast person + ball detection on a 1080p copy (6 fps) for rally finding |
| `yolo_pose.py` | Pose (17 keypoints) on the band of the 4K frame where the far player stands |
| `ball_flights.py` | Links ball detections into moving flights |
| `pose_events.py` | Turns keypoints into far-player signals: serve, swing, movement, presence |
| `hit_features.py` | Sound features per hit (loudness, crispness, timing) |
| `rally_detect.py` | Combined rally detector, trained on the rallies you've already marked (corner view) |
| `near_pose.py` | Near-player signals (serve, swing) when the camera is behind the baseline |
| `rally_near.py` | Rally guesses for the behind-baseline view: sound hits + near-player serves |
| `make_cuts.py` | Cuts and joins rallies with ffmpeg |
| `yolo_detect.py` | Full-resolution ball + player detection inside the rallies (with optional zoomed far-court pass) |
| `cam_from_yolo.py` | Camera path that follows the ball |
| `cam_far_player.py` | Camera path that follows the far player (corner view) |
| `make_vertical.py` | Renders the 4:5 (or 9:16) vertical highlights |

Earlier experiments, kept for reference: `detect_ball.py` (colour-blob ball finder), `track_ball.py`, `track_ball_path.py`, `track_action.py`, `track_action_corner.py` (motion-centroid camera), `rally_model.py` (audio-only learned model).

### Typical run

```bash
# 1. audio + rally candidates
ffmpeg -i IMG_1234.MOV -vn -ac 1 -ar 22050 work/audio.wav
python detect_hits.py work/audio.wav --k 4.5 --gap 4

# 2. review in the browser (http://localhost:8765)
#    put the candidates in review/guess.json ([{"s": start, "e": end}, ...]) and the video in review/match.mp4
#    (a 1080p copy keeps it smooth); your edits are kept in the browser's localStorage,
#    so export them from the browser console to work/rallies_reviewed.json when you're done
python review/serve.py 8765

# 3. the two horizontal videos
python make_cuts.py IMG_1234.MOV work/rallies_reviewed.json out/1_no_dead_time.mp4 --pre 3 --post 4
python make_cuts.py IMG_1234.MOV work/rallies_reviewed.json out/2_rallies_only.mp4 --pre 1.5 --post 2

# 4. vertical highlights that follow the ball
python yolo_detect.py IMG_1234.MOV --rallies work/rallies_reviewed.json --no-tile
python cam_from_yolo.py
python make_vertical.py IMG_1234.MOV out/3_highlights_4x5.mp4 --rallies work/rallies_reviewed.json \
    --track work/cam_ai.json --style track --aspect 4:5 --top 8
```

For a corner camera angle, replace step 1 with the combined detector (see below), and use `cam_far_player.py` for the camera (`--track work/cam_far.json --crop-h 1200 --crop-y 500`).

---

## Code map: how to read the code

Every script is a **standalone step**. Scripts don't call each other; they pass data through files in `work/` (and `review/`). Only three small helper modules are imported by other scripts. To follow the code, read the diagrams below in order: the data flow first, then the imports, then the suggested reading order.

### 1. Data flow: which script reads and writes which file

Boxes are scripts, rounded boxes are data files. Arrows show "is read by" / "writes".

```mermaid
flowchart LR
    SRC[/"match video<br/>IMG_xxxx.MOV"/]

    subgraph AUDIO["① Sound"]
        DH["detect_hits.py"]
        HF["hit_features.py"]
    end
    subgraph VISION["② AI detection (YOLO11)"]
        YL["yolo_light.py<br/><i>1080p, people + ball</i>"]
        YP["yolo_pose.py<br/><i>17 body keypoints</i>"]
        YD["yolo_detect.py<br/><i>full-res ball + people, in rallies</i>"]
    end
    subgraph RALLY["③ Rally detection"]
        RD["rally_detect.py<br/><i>corner view, learns from your marks</i>"]
        RN["rally_near.py<br/><i>behind-baseline view</i>"]
    end
    subgraph REVIEW["④ You review"]
        RV["review/index.html<br/>+ serve.py"]
    end
    subgraph CAMERA["⑤ Vertical camera path"]
        CY["cam_from_yolo.py<br/><i>follow the ball</i>"]
        CF["cam_far_player.py<br/><i>follow far player</i>"]
    end
    subgraph RENDER["⑥ Render"]
        MC["make_cuts.py"]
        MV["make_vertical.py"]
    end

    SRC -->|ffmpeg audio| WAV(["work/audio.wav"])
    WAV --> DH --> HITS(["work/hits.json"]) & RAL(["work/rallies.json"])
    HITS --> HF --> FEATS(["work/hit_feats.npz"])

    SRC --> YL --> YLJ(["work/yl.jsonl"])
    SRC --> YP --> POSE(["work/pose.jsonl"])
    SRC --> YD --> YOLO(["work/yolo.jsonl"])

    HITS & FEATS & YLJ & POSE --> RD
    HITS & POSE --> RN
    RAL --> GUESS
    RD & RN --> GUESS(["review/guess.json"])
    GUESS --> RV --> MARKS(["work/rallies_reviewed.json"])
    MARKS -.->|limits the slow pass| YD

    YOLO --> CY --> CAM(["work/cam_ai.json"])
    POSE --> CF --> CAMF(["work/cam_far.json"])

    MARKS --> MC --> OUT1[/"1_no_dead_time.mp4<br/>2_rallies_only.mp4"/]
    MARKS & CAM & CAMF --> MV --> OUT2[/"3_highlights_4x5.mp4"/]
```

### 2. Imports: the only code shared between scripts

```mermaid
flowchart LR
    PE["pose_events.py<br/><code>pose_series()</code><br/><i>far player: serve, swing, presence</i>"]
    NP["near_pose.py<br/><code>near_series()</code><br/><i>near player: serve, swing</i>"]
    BF["ball_flights.py<br/><code>flights()</code><br/><i>link ball detections into flights</i>"]

    PE --> RD["rally_detect.py"]
    BF --> RD
    PE --> CF["cam_far_player.py"]
    NP --> RN["rally_near.py"]
```

`cam_from_yolo.py` has its own copy of the flight-linking logic. It runs on full-resolution detections and also builds the camera path, so its thresholds differ from `ball_flights.py`.

### 3. Which scripts run for which camera angle

```mermaid
flowchart TD
    Q{"Where is the camera?"}
    Q -->|"side-on / high"| A["detect_hits.py → review → make_cuts.py<br/>yolo_detect.py → cam_from_yolo.py → make_vertical.py"]
    Q -->|"corner, only far player visible"| B["detect_hits.py + yolo_light.py + yolo_pose.py + hit_features.py<br/>→ rally_detect.py (learns from your first marks) → review<br/>cam_far_player.py → make_vertical.py --crop-h/--crop-y"]
    Q -->|"behind the baseline"| C["detect_hits.py + yolo_pose.py → rally_near.py → review<br/>yolo_detect.py → cam_from_yolo.py → make_vertical.py"]
```

### 4. Suggested reading order

| # | File | Why read it here |
|---|---|---|
| 1 | `detect_hits.py` | The simplest complete idea: sound → hits → rallies (~60 lines) |
| 2 | `make_cuts.py` | How rallies become a video with ffmpeg; `--order longest` sorts the rallies-only cut |
| 3 | `review/index.html` | The page you mark rallies in; `guess.json` in, browser `localStorage` out |
| 4 | `yolo_detect.py` | The pattern every AI script uses: ffmpeg pipes raw frames → YOLO on the GPU → one JSON line per frame |
| 5 | `cam_from_yolo.py` | Ball flights + the camera path (the most involved logic) |
| 6 | `make_vertical.py` | Camera path → moving crop with ffmpeg `sendcmd` |
| 7 | `pose_events.py` / `near_pose.py` | Turning 17 keypoints into "serve", "swing", "left the frame" |
| 8 | `rally_near.py` | Simple rules combining hits and serves |
| 9 | `rally_detect.py` | The learned detector: features → logistic regression → rules |

**Conventions used everywhere:**
- Run each script **from the match folder**. Paths like `work/...` are relative to it.
- Times are **seconds from the start of the video**.
- Pixel coordinates are in the **source video's frame**. `work/meta.json` (`w`, `h`, `fps`, `dur`) tells the camera script the size; without it, it assumes 4K at 24 fps.
- Camera paths store `x` as a **fraction of the frame width** (0–1), one value per video frame.

---

## Core logic: rally detection

A rally is the stretch from just before the serve to just after the last shot. There are two detectors: a simple audio one that works for a side-on camera, and a combined one for harder angles.

### 1. Audio hit detection (`detect_hits.py`)

A racket hitting a ball is a short, broadband "pop".

1. **Band-pass filter 1–6 kHz.** This keeps the pop and removes voices, wind and traffic rumble.
2. **Loudness envelope** in ~5 ms frames, in dB.
3. **Onset strength** = loudness minus the local background (a 1.5 s running median). This handles quiet and busy moments in the same recording.
4. **Adaptive threshold:** peaks more than *k* × MAD (a robust measure of spread) above the background, at least 0.35 s apart. Use *k* = 4.5 for quiet courts and 6 for louder ones.
5. **Sharp attack check:** the sound must rise at least 8 dB within 20 ms. That drops footsteps, voices and claps.
6. **Group into rallies:** consecutive hits less than 4 s apart belong to one rally, and a rally needs at least 2 hits.

Timing note: the frame hop is a whole number of samples (110 at 22.05 kHz = 4.989 ms, not 5 ms). Hit times must use `hop / sample_rate`. With the 5 ms approximation, times drift late by 0.23%, which is almost 2 s by the end of a 15-minute match.

**Where it fails:** on a corner view of a busy court, hits are only about 4 dB above the background. Bounces before a serve, balls fed back between points and neighbouring courts all pass the test, so separate points merge into long blocks.

### 2. Combined detector (`rally_detect.py`)

This uses three independent signals on a 0.25 s time grid. A small logistic-regression model learns how to weigh them from the rallies you've already marked.

**Signals around each moment *t*:**

| Group | Features |
|---|---|
| Sound | number of hits in ±1.5 s and ±3 s; crispness (8–16 kHz signal-to-noise) of nearby hits |
| Strokes (pose) | wrist-speed peaks (swings) in ±1.5 s and ±3 s; maximum wrist speed; body speed |
| Serve (pose) | "arm above head" events just after *t* and in the 12 s before |
| Ball | number of ball flights overlapping *t* (±1 s, ±3 s) |
| Rhythm | how regular the hits and swings are (std of gaps); the longest gap |
| Player | far player's height in frame; share of frames where they are visible (before, at and after *t*); distance from their usual spot |

**From probability to rallies:**

1. Smooth the probability and use **hysteresis**: a rally starts when it rises above 0.6 and ends when it drops below 0.35. Pieces less than 1.5 s apart are joined.
2. **Split at a new serve:** an arm-up event inside a segment starts a new rally.
3. **Find the end**, whichever comes first:
   - the far player **leaves the frame** or walks far from their spot (collecting balls), or
   - a **pause with no stroke** (hit or clear swing) longer than 2.3 s, which is longer than any pause inside a real rally.
4. **Snap the start to the serve:** if the far player's arm goes up near the start, the rally starts 1.9 s before it (the bounce-and-toss routine). Otherwise it starts 0.5 s before the first hit or swing.
5. **Snap the end** to 1 s after the last stroke.
6. Drop anything shorter than 3 s, and merge overlaps.

**Training and checking:** `--eval` uses 40-second block cross-validation over your marked section, so it never tests on the same few seconds it trained on. `--apply` trains on everything you've marked and writes guesses for the rest into the review page.

On a corner-view match it found all 8 hand-marked rallies, with no false ones and a mean boundary error of 2.1 s.

---

## Core logic: ball, player and pose detection

### Detection passes (YOLO11, COCO classes `person` and `sports ball`)

| Pass | Script | Input | Why |
|---|---|---|---|
| Light | `yolo_light.py` | 1080p copy, 6 fps, `imgsz 1920` | Cheap enough to scan the whole match for rally finding |
| Full | `yolo_detect.py` | 4K frames, every 2nd frame, only inside rallies ±5 s | The ball is ~10–20 px in 4K and needs full resolution for camera tracking |
| Zoomed tile (optional) | `yolo_detect.py` (without `--no-tile`) | Far half of the court cropped and upscaled 2× | The far-side ball is tiny; this finds more of it but doubles the time |
| Pose | `yolo_pose.py` | Horizontal band of the 4K frame (y 640–1408), 12 fps, `imgsz 2560` | Higher detail on the far player at a fraction of the full-frame cost |

Frames are decoded by ffmpeg with VideoToolbox hardware decoding and piped as raw pixels straight into the model. Results are appended as JSON lines, so a run can be stopped and resumed.

### Ball flights: removing false balls (`ball_flights.py`, `cam_from_yolo.py`)

YOLO also flags spare balls on the ground, heads and rackets as "sports ball". A real ball in play **moves fast in a consistent direction**, so detections are linked over time into flights:

- Each open flight predicts where the ball should be next (constant velocity).
- A new detection joins the flight if it falls inside a **gate**. For the second point the gate is wide (2600 px/s × dt + 60), because the speed is unknown. After that it is tighter and scales with the measured speed (250 px/s × dt + 80 + 0.5 × speed × dt).
- Velocity is smoothed (0.4 old + 0.6 new). Matching is greedy, closest first, with a bonus for confidence.
- A flight ends after 0.35–0.4 s without a match.
- A flight is kept only if it has at least 3 points and spans more than about 120 px. Stationary balls and jittery false hits don't pass.
- When several flights compete, **score = total confidence × (1 + span / 400)**, so long, fast flights win over short noisy ones.

### Camera that follows the ball (`cam_from_yolo.py`)

- **Ball seen:** aim at the ball.
- **Gap of 2.5 s or less** between two sightings: interpolate (the ball is crossing the court).
- **Longer gap:** aim at the on-court player(s) nearest where the ball was last seen. Two players are framed together if they fit in the crop.
- **Outside analysed windows:** fall back to a player-motion track.
- **Smoothing:** a Gaussian blur over 0.22 s for calm pans, then the path is **clamped** so the ball always stays about 130 px inside the crop edge, then a light final smooth. Without the clamp the smoothing lags fast shots and the ball leaves the frame.

### Pose signals for the far player (`pose_events.py`)

- **Choosing the far player:** only people with a box height under 450 px (in 4K) count, because anyone near the camera is bigger. Between frames, the person nearest the previous x position is kept.
- From the 17 keypoints, using **torso length** (shoulders to hips) as the unit so it doesn't depend on distance:
  - **`wr_up`:** how far the highest wrist is above the shoulders. Above ~0.7–0.8 = **serve** (toss and hit), which is the most reliable start-of-rally cue.
  - **`wrist_speed`:** speed of the wrist relative to the hip. Peaks = **swings**. Peaks above 6 torso lengths/s = clear strokes.
  - **`body_speed`:** sideways speed in body heights per second.
  - **`bend`:** head dropping toward hip height (picking up balls).
  - **presence / x position:** if the player is missing or far from their usual spot, they're collecting balls, so the rally is over.

What didn't work: swings alone. Players also swing between points (practice swings, tapping balls back), so swings help only together with the other signals.

### Camera that follows the far player (`cam_far_player.py`)

For a corner camera the near player is behind the phone, so following the ball pans to empty court. Instead, the crop follows the far player's x position. Gaps are interpolated and the path is smoothed over 0.45 s, which is calm but still keeps up with a sprint. `make_vertical.py --crop-h 1200 --crop-y 500` zooms into the far half of the court.

### Rendering (`make_vertical.py`)

The camera path is turned into an ffmpeg `sendcmd` script that moves a `crop` filter each frame. The crop is then scaled to 1080×1350 (4:5) or 1080×1920 (9:16) and encoded with HEVC VideoToolbox.
