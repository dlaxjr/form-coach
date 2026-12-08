"""
Data-driven lift definitions for formcheck.py.

Each lift says how reps are found and which checks score a rep.
To add a lift: copy an entry, pick a rep signal and phase order, and list checks
that use metric names implemented in formcheck.METRICS.

Check fields
  id       unique key
  label    short label shown in tables / overlay
  metric   name of a metric function in formcheck.METRICS
  unit     display unit
  good     (lo, hi) range that costs nothing  (None = unbounded)
  ok       (lo, hi) wider range; deduction grows linearly from the edge of
           `good` to the edge of `ok`; outside `ok` the full `points` are lost
  points   max deduction for this check
  segments body segments to colour on the overlay (torso, upper_arm, forearm,
           thigh, shank, foot, back)
  phase    when the overlay colours it: start, dip, concentric, top, bottom,
           eccentric, all
  good_txt / bad_txt  strength / fault wording ({v} = value)
  cue      coaching cue used when this check loses points
  info     True = reported but never deducted
"""

COMMON_VELOCITY = [
    dict(id="velocity_loss", label="Velocity loss vs rep 1", metric="velocity_loss_pct", unit="%",
         good=(None, 20), ok=(None, 35), points=0, info=True, segments=[], phase="all",
         good_txt="Bar speed held up across the set (loss {v:.0f}%).",
         bad_txt="Bar speed fell {v:.0f}% vs rep 1 (fatigue).",
         cue="Speed is dropping: stop the set 1-2 reps earlier or lighten the load."),
]

ECC = lambda lo, hi, wlo, whi, pts: dict(
    id="eccentric_time", label="Lowering time", metric="eccentric_time", unit="s",
    good=(lo, hi), ok=(wlo, whi), points=pts, segments=[], phase="eccentric",
    good_txt="Controlled lowering ({v:.1f} s).",
    bad_txt="Lowering took {v:.1f} s (aim {lo}-{hi} s).".replace("{lo}", str(lo)).replace("{hi}", str(hi)),
    cue=f"Control the way down: about {lo}-{hi} s.")

LUMBAR_ARCH = lambda pts: dict(
    id="lumbar_arch", label="Low-back arch vs start", metric="lumbar_arch_increase_mm", unit="mm",
    good=(None, 5), ok=(None, 12), points=pts, segments=["back", "torso"], phase="top",
    good_txt="Low back held its starting shape (max +{v:.0f} mm arch).",
    bad_txt="Low back arched {v:.0f} mm more than at the start.",
    cue="Ribs down, squeeze glutes: keep the low back where it started.")

LUMBAR_ROUND = lambda pts: dict(
    id="lumbar_round", label="Low-back rounding vs start", metric="lumbar_rounding_mm", unit="mm",
    good=(None, 6), ok=(None, 12), points=pts, segments=["back", "torso"], phase="bottom",
    good_txt="Low back stayed neutral (max {v:.0f} mm rounding).",
    bad_txt="Low back rounded {v:.0f} mm vs the start position.",
    cue="Brace before each rep and keep the low back locked in.")

PRESS_CHECKS = [
    dict(id="forearm_rack", label="Forearm vertical in the rack", metric="forearm_from_vertical_start", unit="deg",
         good=(None, 12), ok=(None, 22), points=4, segments=["forearm"], phase="start",
         good_txt="Forearms stacked under the bar in the rack ({v:.0f} deg).",
         bad_txt="Forearm {v:.0f} deg off vertical in the rack.",
         cue="Stack wrists over elbows in the rack."),
    dict(id="elbow_lockout", label="Elbow lockout", metric="elbow_max_top", unit="deg",
         good=(172, None), ok=(160, None), points=8, segments=["upper_arm", "forearm"], phase="top",
         good_txt="Full lockout overhead ({v:.0f} deg).",
         bad_txt="Elbows reached {v:.0f} deg, short of lockout (~175).",
         cue="Finish the rep: punch up until the elbows are straight."),
    dict(id="arm_vertical", label="Arm vertical at the top", metric="arm_from_vertical_top", unit="deg",
         good=(None, 8), ok=(None, 16), points=6, segments=["upper_arm", "forearm"], phase="top",
         good_txt="Arm vertical at the finish ({v:.0f} deg off).",
         bad_txt="Arm {v:.0f} deg off vertical at the top.",
         cue="Finish with the bar over the shoulder, ears through the window."),
    dict(id="bar_midfoot_top", label="Bar over midfoot at top", metric="bar_midfoot_top_cm", unit="cm",
         good=(None, 5), ok=(None, 11), points=8, segments=["forearm"], phase="top",
         good_txt="Bar finished over midfoot ({v:.0f} cm off).",
         bad_txt="Bar finished {v:.0f} cm off midfoot.",
         cue="Press back into the line over midfoot."),
    dict(id="lean_back_top", label="Lean-back at the top", metric="lean_back_top", unit="deg",
         good=(None, 7), ok=(None, 14), points=6, segments=["torso"], phase="top",
         good_txt="Stood tall at the top ({v:.0f} deg lean-back).",
         bad_txt="Leaned back {v:.0f} deg at the top.",
         cue="Stand tall at the top; glutes tight, no lean-back."),
    LUMBAR_ARCH(10),
    dict(id="bar_drift", label="Bar drift on the way up", metric="bar_drift_concentric_cm", unit="cm",
         good=(None, 8), ok=(None, 15), points=5, segments=["forearm"], phase="concentric",
         good_txt="Tight, vertical bar path ({v:.0f} cm drift).",
         bad_txt="Bar drifted {v:.0f} cm sideways on the way up.",
         cue="Keep the bar close to the face: straight line up."),
    ECC(1.5, 3.0, 0.8, 4.5, 5),
]

STRICT_ONLY = [
    dict(id="leg_drive", label="Knees straight (strict)", metric="dip_knee_min", unit="deg",
         good=(165, None), ok=(155, None), points=8, segments=["thigh", "shank"], phase="dip",
         good_txt="Strict: knees stayed straight ({v:.0f} deg).",
         bad_txt="Knees bent to {v:.0f} deg: leg drive in a strict press.",
         cue="Lock the knees for strict presses, or call it a push press."),
]

PUSH_PRESS_ONLY = [
    dict(id="dip_depth", label="Dip depth (knee)", metric="dip_knee_min", unit="deg",
         good=(115, 155), ok=(100, 165), points=6, segments=["thigh", "shank"], phase="dip",
         good_txt="Good short dip (knee {v:.0f} deg).",
         bad_txt="Dip knee angle {v:.0f} deg (aim ~120-150).",
         cue="Short, sharp dip: about a quarter squat, then drive."),
    dict(id="dip_torso", label="Torso vertical in the dip", metric="dip_torso_tip", unit="deg",
         good=(None, 3), ok=(None, 9), points=6, segments=["torso"], phase="dip",
         good_txt="Torso stayed vertical in the dip ({v:.0f} deg tip).",
         bad_txt="Torso tipped forward {v:.0f} deg in the dip.",
         cue="Dip straight down, keep the torso upright."),
]

LIFTS = {
    "press": dict(
        name="Strict press", signal="bar_up", order="concentric_first", bar="hand",
        family="press", checks=STRICT_ONLY + PRESS_CHECKS + COMMON_VELOCITY),
    "push_press": dict(
        name="Push press", signal="bar_up", order="concentric_first", bar="hand",
        family="press", checks=PUSH_PRESS_ONLY + PRESS_CHECKS + COMMON_VELOCITY),
    "squat": dict(
        name="Back squat", signal="hip_down", order="eccentric_first", bar="shoulder",
        family="squat", checks=[
            dict(id="depth", label="Depth (thigh vs parallel)", metric="thigh_angle_bottom", unit="deg",
                 good=(None, 0), ok=(None, 12), points=12, segments=["thigh"], phase="bottom",
                 good_txt="Hit depth: thigh {v:.0f} deg vs parallel (negative = below).",
                 bad_txt="Thigh stopped {v:.0f} deg above parallel.",
                 cue="Sit a little deeper: hip crease to knee height."),
            dict(id="torso_bottom", label="Torso lean at bottom", metric="torso_lean_bottom", unit="deg",
                 good=(None, 45), ok=(None, 58), points=8, segments=["torso"], phase="bottom",
                 good_txt="Chest stayed up ({v:.0f} deg lean).",
                 bad_txt="Torso pitched {v:.0f} deg forward at the bottom.",
                 cue="Chest up, push the knees out to stay more upright."),
            dict(id="bar_midfoot", label="Bar over midfoot", metric="bar_midfoot_max_cm", unit="cm",
                 good=(None, 5), ok=(None, 10), points=8, segments=["torso"], phase="all",
                 good_txt="Bar stayed over midfoot (max {v:.0f} cm off).",
                 bad_txt="Bar wandered {v:.0f} cm off midfoot.",
                 cue="Keep the bar over midfoot; weight in the whole foot."),
            dict(id="heel_rise", label="Heels down", metric="heel_rise_cm", unit="cm",
                 good=(None, 1.5), ok=(None, 3.5), points=6, segments=["foot"], phase="bottom",
                 good_txt="Heels stayed planted.", bad_txt="Heels lifted {v:.1f} cm.",
                 cue="Drive through the heels; work ankle mobility."),
            LUMBAR_ROUND(10),
            dict(id="hip_lockout", label="Hips locked at top", metric="hip_max_rep", unit="deg",
                 good=(168, None), ok=(155, None), points=4, segments=["torso", "thigh"], phase="top",
                 good_txt="Finished tall ({v:.0f} deg hip).", bad_txt="Hips only reached {v:.0f} deg at the top.",
                 cue="Stand all the way up between reps."),
            ECC(1.0, 3.0, 0.6, 4.5, 4),
        ] + COMMON_VELOCITY),
    "deadlift": dict(
        name="Deadlift", signal="bar_up", order="concentric_first", bar="hand",
        family="deadlift", checks=[
            dict(id="bar_start", label="Bar over midfoot at start", metric="bar_midfoot_start_cm", unit="cm",
                 good=(None, 5), ok=(None, 10), points=8, segments=["shank"], phase="start",
                 good_txt="Bar started over midfoot ({v:.0f} cm).", bad_txt="Bar started {v:.0f} cm from midfoot.",
                 cue="Set up with the bar over midfoot, shins close."),
            dict(id="bar_drift", label="Bar drift on the pull", metric="bar_drift_concentric_cm", unit="cm",
                 good=(None, 5), ok=(None, 10), points=8, segments=["forearm"], phase="concentric",
                 good_txt="Bar stayed close ({v:.0f} cm drift).", bad_txt="Bar swung {v:.0f} cm away from the legs.",
                 cue="Drag the bar up the legs; lats tight."),
            dict(id="hips_shoot", label="Hips vs shoulders off the floor", metric="hips_shoot_ratio", unit="x",
                 good=(None, 1.3), ok=(None, 1.9), points=8, segments=["torso", "thigh"], phase="concentric",
                 good_txt="Hips and shoulders rose together ({v:.2f}x).", bad_txt="Hips rose {v:.1f}x faster than shoulders.",
                 cue="Push the floor away; hips and chest rise together."),
            dict(id="hip_lockout", label="Hip lockout", metric="hip_max_rep", unit="deg",
                 good=(170, None), ok=(158, None), points=6, segments=["torso", "thigh"], phase="top",
                 good_txt="Full hip lockout ({v:.0f} deg).", bad_txt="Hips reached {v:.0f} deg, not locked out.",
                 cue="Finish with glutes: hips through to stand tall."),
            dict(id="lean_back_top", label="Lean-back at lockout", metric="lean_back_top", unit="deg",
                 good=(None, 8), ok=(None, 15), points=5, segments=["torso"], phase="top",
                 good_txt="No hyperextension at lockout ({v:.0f} deg).", bad_txt="Leaned back {v:.0f} deg at lockout.",
                 cue="Stand tall at the top, do not lean back."),
            LUMBAR_ROUND(12),
            ECC(0.6, 3.0, 0.3, 5.0, 3),
        ] + COMMON_VELOCITY),
    "bench": dict(
        name="Bench press", signal="bar_down", order="eccentric_first", bar="hand",
        family="bench", checks=[
            dict(id="elbow_bottom", label="Range of motion (elbow)", metric="elbow_min_rep", unit="deg",
                 good=(None, 95), ok=(None, 115), points=8, segments=["upper_arm", "forearm"], phase="bottom",
                 good_txt="Full range: elbows to {v:.0f} deg.", bad_txt="Elbows only bent to {v:.0f} deg (bar high off chest).",
                 cue="Touch the chest every rep."),
            dict(id="elbow_lockout", label="Elbow lockout", metric="elbow_max_rep", unit="deg",
                 good=(168, None), ok=(155, None), points=6, segments=["upper_arm", "forearm"], phase="top",
                 good_txt="Locked out ({v:.0f} deg).", bad_txt="Lockout {v:.0f} deg.",
                 cue="Press to full lockout each rep."),
            dict(id="forearm_bottom", label="Forearm vertical at the bottom", metric="forearm_from_vertical_bottom", unit="deg",
                 good=(None, 12), ok=(None, 22), points=5, segments=["forearm"], phase="bottom",
                 good_txt="Forearms stacked at the bottom ({v:.0f} deg).", bad_txt="Forearm {v:.0f} deg off vertical at the bottom.",
                 cue="Touch lower/higher so wrists stack over elbows."),
            ECC(1.0, 3.0, 0.5, 4.5, 5),
        ] + COMMON_VELOCITY),
    "curl": dict(
        name="Biceps curl", signal="elbow_flex", order="concentric_first", bar="hand",
        family="curl", checks=[
            dict(id="top_squeeze", label="Full curl at top", metric="elbow_min_rep", unit="deg",
                 good=(None, 60), ok=(None, 80), points=8, segments=["upper_arm", "forearm"], phase="top",
                 good_txt="Full contraction ({v:.0f} deg).", bad_txt="Top of the curl only reached {v:.0f} deg.",
                 cue="Curl all the way up and squeeze."),
            dict(id="bottom_ext", label="Full extension at bottom", metric="elbow_max_rep", unit="deg",
                 good=(150, None), ok=(135, None), points=8, segments=["upper_arm", "forearm"], phase="start",
                 good_txt="Full extension ({v:.0f} deg).", bad_txt="Arms only extended to {v:.0f} deg.",
                 cue="Lower all the way to straight arms."),
            dict(id="torso_swing", label="Torso swing", metric="torso_swing", unit="deg",
                 good=(None, 5), ok=(None, 12), points=10, segments=["torso"], phase="all",
                 good_txt="No body swing ({v:.0f} deg).", bad_txt="Torso swung {v:.0f} deg to move the weight.",
                 cue="Pin the torso; lighten the weight if you need to swing."),
            dict(id="elbow_drift", label="Elbows pinned", metric="upper_arm_drift", unit="deg",
                 good=(None, 15), ok=(None, 28), points=8, segments=["upper_arm"], phase="all",
                 good_txt="Elbows stayed pinned ({v:.0f} deg drift).", bad_txt="Upper arm swung {v:.0f} deg forward.",
                 cue="Keep elbows by your sides."),
            ECC(1.5, 3.5, 0.8, 5.0, 6),
        ] + COMMON_VELOCITY),
    "row": dict(
        name="Barbell row", signal="bar_up", order="concentric_first", bar="hand",
        family="row", checks=[
            dict(id="torso_angle", label="Hinge angle", metric="torso_lean_mean", unit="deg",
                 good=(40, 80), ok=(25, 88), points=6, segments=["torso"], phase="all",
                 good_txt="Solid hinge ({v:.0f} deg from vertical).", bad_txt="Torso at {v:.0f} deg from vertical.",
                 cue="Hinge further over: chest toward the floor."),
            dict(id="torso_swing", label="Torso stays still", metric="torso_swing", unit="deg",
                 good=(None, 8), ok=(None, 16), points=10, segments=["torso"], phase="all",
                 good_txt="Torso stayed still ({v:.0f} deg).", bad_txt="Torso bounced {v:.0f} deg.",
                 cue="Freeze the torso; pull with the back, not the hips."),
            dict(id="rom", label="Bar travel vs arm length", metric="rom_ratio", unit="x",
                 good=(0.45, None), ok=(0.3, None), points=8, segments=["upper_arm", "forearm"], phase="top",
                 good_txt="Full pull ({v:.2f} of arm length).", bad_txt="Short pull: {v:.2f} of arm length.",
                 cue="Pull the bar to your belly button."),
            LUMBAR_ROUND(8),
            ECC(1.0, 3.0, 0.5, 4.5, 4),
        ] + COMMON_VELOCITY),
}

ALIASES = {"ohp": "press", "strict_press": "press", "pushpress": "push_press", "bp": "bench",
           "bench_press": "bench", "dl": "deadlift", "bicep_curl": "curl", "barbell_row": "row"}
