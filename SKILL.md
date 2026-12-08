---
name: form-coach-video-analysis
description: Use when the user sends or links a video of a lift (press, push press, squat, deadlift, bench, curl, row) and wants form feedback, rep scores, bar speed, or an annotated overlay/PDF.
---

# Form Coach: analyze a lifting video

Tool lives on the box at `/home/box/form-coach` (see README.md there).

1. **Make sure it is installed**: `bash /home/box/form-coach/setup.sh` (fast no-op when healthy; repairs venv/model/ffmpeg).
2. **Get the video onto the box** (an attachment is usually under `/workspace/uploads/`; a link: download with
   `curl -L` or `yt-dlp -S "res,ext:mp4:m4a" --merge-output-format mp4`). Work in `/workspace/form-coach-runs/<date>-<name>/`.
3. **Run**:
   ```bash
   /home/box/form-coach/venv/bin/python /home/box/form-coach/formcheck.py IN.mp4 --out OUTDIR [--lift auto] [--height-cm N]
   ```
   * Use `--lift` when the user names the lift; otherwise `auto` and say what was detected.
   * If the user's height is known, pass `--height-cm` (better cm and m/s).
   * Re-scoring with different options is quick (pose is cached in OUTDIR); add `--no-video` to skip the render.
   * If a "rep" is clearly not a rep (walking between sets), rerun with `--skip-reps N`.
4. **Reply** with: the lift + variant, rep count, score per rep, peak bar speed per rep and velocity loss, the
   top 2-3 faults and cues (from `summary.md` / `metrics.json`), and the confidence notes (calibration method,
   camera angle, midfoot estimated, partial scores `*`). Attach `overlay.mp4`, `report.pdf`, and one frame from `frames/`
   (`repN_top.png` or `repN_bottom.png` of the best rep). Never present a partial (`*`) score as perfect form.
5. **If the result is weak** (front/oblique view, feet cut off, pose lost), say so plainly and give the filming tips:
   side view square to the lifter, whole body + bar in frame, camera at hip height and steady, 30+ fps, good light.
6. Always note: coaching feedback from a 2D video estimate, not medical advice. Pain or injury -> see a professional.
