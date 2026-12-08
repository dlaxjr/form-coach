# Form Coach – lifting form analysis from video

Form Coach analysis tool, installed at `/home/box/form-coach`. Give it a phone clip of a lift; it returns an
annotated overlay video, a 2-page PDF report, machine-readable metrics and a plain-English summary.
Coaching feedback only - **not medical advice**.

## Install

```bash
git clone https://github.com/dlaxjr/form-coach /home/box/form-coach && bash /home/box/form-coach/setup.sh
```

setup.sh uses its own directory, so any clone location works; `/home/box/form-coach` is the default the skill expects.

## Install / repair

```bash
bash /home/box/form-coach/setup.sh           # checks + repairs anything missing (venv, model, ffmpeg)
bash /home/box/form-coach/setup.sh --force   # rebuild the venv from scratch
```

What it sets up:

| Piece | Where |
|---|---|
| Python venv (mediapipe 1.3.0, opencv-python-headless, numpy, scipy, matplotlib, reportlab) | `/home/box/form-coach/venv` |
| MediaPipe Pose Landmarker **Heavy** model (float16, ~30 MB) | `/home/box/form-coach/models/pose_landmarker_heavy.task` |
| System tools: ffmpeg (H.264 encode + audio), poppler-utils | apt |

## Usage

```bash
/home/box/form-coach/venv/bin/python /home/box/form-coach/formcheck.py <video> --out <dir> \
    [--lift auto|press|push_press|squat|deadlift|bench|curl|row] \
    [--height-cm 180] [--plate-diameter-cm 45] [--no-plate] [--no-variant] [--skip-reps 3] [--no-video]
```

* `--lift auto` (default) guesses the lift from the motion. Press vs push press is decided from the knee
  dip (knee < ~160 deg before the drive = push press) unless `--no-variant`.
* `--height-cm` improves cm and m/s numbers when there is no 45 cm plate in view.
* `--skip-reps 3` drops a detected "rep" (e.g. standing up between sets without the bar).
* `--no-video` skips the overlay render (faster re-scoring). Pose results are cached in `<dir>/pose_cache.npz`,
  so re-running with different options takes seconds.

Speed: about 15 frames/s for pose on this box (a 15 s, 30 fps clip takes ~30 s for pose + ~10 s render).
Any format ffmpeg/OpenCV reads works (mp4, mov, webm). Long videos: trim to the set first.

## Outputs (in `--out`)

| File | Contents |
|---|---|
| `overlay.mp4` | H.264 video: skeleton coloured by quality (teal good / amber minor / magenta fault, grey = low confidence), joint angles, low-back outline, strobing orange bar-path dots, white "ghost" of your best rep time-aligned to the current rep, HUD with live bar speed and angles, score stamp after each rep, chart-recorder strip at the bottom (bar height + bar speed, rep stamps). Audio kept. |
| `report.pdf` | ~2 pages: set summary, rep table (score, travel, peak/mean speed, speed loss, tempo, key angles), charts, best-rep frame, rep-by-rep check matrix, strengths, faults, top 3 cues, confidence notes. |
| `metrics.json` | Everything: calibration, camera view, per-rep phases/frames, metrics, each check's value, confidence, points lost. |
| `summary.md` | Plain-English summary to paste into chat. |
| `frames/*.png` | Grabs from the overlay: `repN_top.png` / `repN_bottom.png`, `repN_drive.png`, `middle.png`, `chart.png`. |

## How it works

1. **Pose**: MediaPipe Pose Landmarker Heavy, VIDEO mode, 33 landmarks + segmentation mask every frame.
2. **Smoothing**: low-visibility points interpolated, Savitzky-Golay smoothing, outlier (Hampel) filter.
3. **Camera**: near side (left/right), facing direction, and view (side / oblique / front) from shoulder width vs trunk length.
4. **Calibration** (stated in every report): standard 45 cm plate if a consistent plate circle is found near the bar ->
   your `--height-cm` vs the body outline (whole body visible) or via segment proportions -> body-segment
   proportions of an assumed 175 cm adult (approximate, flagged).
5. **Bar**: plate centre if tracked; otherwise hands (wrist/knuckle midpoint) - and where the hand landmarks are
   unsure (e.g. dumbbell at the chin), an OpenCV CSRT tracker follows the bar/dumbbell from the last confident
   frame; implausible jumps (> 4 m/s) are dropped. Squat uses the shoulder (bar on back).
6. **Reps**: found automatically from the lift's signal (bar height, hip height, elbow flexion), with phases
   (concentric, top/bottom hold, eccentric) at 10 % / 92 % of each rep's own range.
7. **Metrics per rep**: knee, hip, elbow, shoulder angles, torso lean, arm / forearm vs vertical, bar travel (cm),
   horizontal drift, bar vs midfoot, peak & mean concentric speed (m/s), velocity loss vs rep 1, tempo,
   low-back shape from the **back outline only** (segmentation mask, lumbar window 15-50 % up the trunk, fixed
   length so raising the arms does not slide it) compared with the standing position before the rep.
8. **Midfoot**: heel+toe landmarks; if the feet are cut off, estimated from the ankle (flagged); else from the knee (low confidence).
9. **Scoring**: each lift's checks live in `lifts.py` (data only). A check has a `good` range (no cost), an `ok`
   range (linear partial cost) and max `points`. Score = 100 - points lost. Checks with confidence < 0.5 are
   **not scored** and listed as such; 0.5-0.75 are scored but marked approximate (*). If < 60 % of the check
   points could be measured (e.g. front view) the score is marked partial (`*`).

## Lifts supported

| `--lift` | Checks |
|---|---|
| `press` (strict) | knees straight, forearm vertical in rack, elbow lockout, arm vertical at top, bar over midfoot, lean-back, low-back arch, bar drift, lowering time, velocity loss |
| `push_press` | dip depth (knee 115-155), torso vertical in the dip + all press checks except "knees straight" |
| `squat` | depth (thigh vs parallel), torso lean at bottom, bar over midfoot, heels down, low-back rounding, hip lockout, lowering time, velocity loss |
| `deadlift` | bar over midfoot at start, bar drift, hips vs shoulders rising, hip lockout, lean-back at lockout, low-back rounding, lowering, velocity loss |
| `bench` | range of motion (elbow), lockout, forearm vertical at bottom, lowering time, velocity loss |
| `curl` | top squeeze, full extension, torso swing, elbows pinned, lowering time |
| `row` | hinge angle, torso still, bar travel vs arm length, low-back rounding, lowering time |

**Adding a lift**: add an entry to `LIFTS` in `lifts.py` (signal, phase order, bar point, checks). New metric =
one small function in `formcheck.py` registered in `METRICS`.

## Filming tips (tell the lifter)

* **Side view**, camera square to the lifter (90 deg), not at an angle. Front views only give reps, tempo and speed.
* **Whole body + bar in frame** the entire set, feet included (feet cut off = midfoot is estimated).
* Camera at **hip height**, steady (tripod / lean it on something), 2-4 m away, landscape or portrait both fine.
* **30 fps or more**; good light; avoid baggy clothes that hide the back; plain background helps.
* Start recording before the first rep and stop after the last; trim walking around between sets.
* A standard 45 cm plate visible side-on gives the best cm / m/s calibration; otherwise pass `--height-cm`.

## Limitations

* Single camera, 2D: angles are projected onto the image plane, so oblique views distort them (flagged).
* cm and m/s are only as good as the calibration (±10-15 % without a plate or height).
* Wrists/hands holding a bar or dumbbell are often mis-tracked by pose models; the visual tracker helps but can drift.
* Low-back reading comes from the body outline: clothing, hair, and deep hip flexion (glutes entering the window)
  make it noisy; it is down-weighted or left unscored in those cases.
* Standing up/walking with the hands moving but without the bar can be counted as a rep (use `--skip-reps`).
* Thresholds are general coaching norms, not individual prescriptions. **Not medical advice**; pain or injury -> see a professional.

## Tested

Tested with sample lift clips (push press, deadlift, squat).
