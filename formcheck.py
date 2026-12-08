#!/usr/bin/env python3
"""
formcheck.py - lifting form analysis from a (side-view) video.

  formcheck.py <video> --out <dir> [--lift auto|press|push_press|squat|deadlift|bench|curl|row]
               [--height-cm N] [--plate-diameter-cm 45] [--no-plate] [--no-variant]

Outputs in --out: overlay.mp4, report.pdf, metrics.json, summary.md, frames/*.png
Not medical advice. See README.md.
"""
import argparse, json, math, os, subprocess, sys, time, hashlib
import numpy as np
import cv2
from scipy.signal import savgol_filter, find_peaks, medfilt
from scipy.ndimage import map_coordinates

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lifts import LIFTS, ALIASES  # noqa: E402

MODEL = os.path.join(HERE, "models", "pose_landmarker_heavy.task")
VERSION = "1.0"

# MediaPipe landmark ids
NOSE, LEAR, REAR = 0, 7, 8
IDX = dict(sh=(11, 12), el=(13, 14), wr=(15, 16), pk=(17, 18), ix=(19, 20), hip=(23, 24),
           kn=(25, 26), an=(27, 28), heel=(29, 30), toe=(31, 32), ear=(7, 8))
TS = np.linspace(0.0, 0.7, 29)          # trunk profile samples (fraction hip->shoulder)
LUMBAR_ZONE = (0.15, 0.50)              # lumbar window along the trunk (fraction from hip)

# Anthropometric segment lengths as fraction of standing height (Drillis & Contini / Winter)
SEG_FRAC = dict(trunk=0.288, upper_arm=0.186, forearm=0.146, thigh=0.245, shank=0.246)

# BGR colours
TEAL, AMBER, MAGENTA = (180, 200, 0), (0, 176, 255), (200, 0, 255)
ORANGE, WHITE, GREY, DARK = (0, 130, 255), (255, 255, 255), (150, 150, 150), (30, 24, 22)
STATUS_COL = {0: TEAL, 1: AMBER, 2: MAGENTA}


def log(*a):
    print("[formcheck]", *a, file=sys.stderr, flush=True)


# ----------------------------------------------------------------------------- pose pass
def pose_pass(video, cache_path):
    st = os.stat(video)
    key = hashlib.md5(f"{os.path.abspath(video)}|{st.st_size}|{st.st_mtime}|{VERSION}".encode()).hexdigest()
    if os.path.exists(cache_path):
        d = np.load(cache_path, allow_pickle=False)
        if str(d["key"]) == key:
            log("using cached pose data")
            return {k: d[k] for k in d.files}
    import mediapipe as mp
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions
    if not os.path.exists(MODEL):
        sys.exit(f"Model missing: {MODEL}. Run setup.sh")
    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.VIDEO, num_poses=1,
        min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5, output_segmentation_masks=True)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps < 1 or fps > 240:
        fps = 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sc = min(1.0, 1280.0 / max(W, H))
    lms, wlm, prof, axis, plate = [], [], [], [], []
    mtop, mbot = [], []
    t0 = time.time(); i = 0
    with vision.PoseLandmarker.create_from_options(opts) as lm:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[1] != W or frame.shape[0] != H:
                H, W = frame.shape[:2]
            small = cv2.resize(frame, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) if sc < 1 else frame
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            res = lm.detect_for_video(img, int(round(i * 1000.0 / fps)))
            L = np.full((33, 5), np.nan); WL = np.full((33, 3), np.nan)
            pr = np.full((2, len(TS)), np.nan); ax = np.full(4, np.nan); pl = np.full((2, 3), np.nan)
            top = bot = np.nan
            if res.pose_landmarks:
                for j, p in enumerate(res.pose_landmarks[0]):
                    L[j] = (p.x * W, p.y * H, p.z, p.visibility or 0.0, p.presence or 0.0)
                if res.pose_world_landmarks:
                    for j, p in enumerate(res.pose_world_landmarks[0]):
                        WL[j] = (p.x, p.y, p.z)
                if res.segmentation_masks:
                    m = res.segmentation_masks[0].numpy_view()
                    m = m[..., 0] if m.ndim == 3 else m
                    pr, ax, top, bot = trunk_profile(m.astype(np.float32), L, sc)
                pl = plate_candidates(frame, L)
            lms.append(L); wlm.append(WL); prof.append(pr); axis.append(ax); plate.append(pl)
            mtop.append(top); mbot.append(bot)
            i += 1
            if i % 60 == 0:
                log(f"pose: {i} frames ({i / (time.time() - t0):.1f} fps)")
    cap.release()
    if i == 0:
        sys.exit("Could not read any frames from the video.")
    d = dict(key=np.array(key), fps=np.array(fps), W=np.array(W), H=np.array(H),
             lm=np.array(lms), wlm=np.array(wlm), prof=np.array(prof), axis=np.array(axis),
             plate=np.array(plate), mtop=np.array(mtop), mbot=np.array(mbot))
    np.savez_compressed(cache_path, **d)
    log(f"pose done: {i} frames in {time.time() - t0:.0f}s")
    return d


def trunk_profile(mask, L, sc):
    """Distance (orig px) from the hip->shoulder axis to the body outline, both normals."""
    hip = np.nanmean(L[[23, 24], :2], 0); sh = np.nanmean(L[[11, 12], :2], 0)
    out = np.full((2, len(TS)), np.nan)
    u = sh - hip; Ln = np.linalg.norm(u)
    mh, mw = mask.shape
    ys, xs = np.where(mask > 0.5)
    top = ys.min() / sc if len(ys) else np.nan
    bot = ys.max() / sc if len(ys) else np.nan
    if not np.isfinite(Ln) or Ln < 15:
        return out, np.r_[hip, sh], top, bot
    u = u / Ln
    nA = np.array([-u[1], u[0]])
    base = (hip[None, :] + TS[:, None] * Ln * u[None, :]) * sc
    steps = np.arange(0, 0.6 * Ln * sc, 1.0)
    for k, n in enumerate((nA, -nA)):
        pts = base[:, None, :] + steps[None, :, None] * n[None, None, :]
        v = map_coordinates(mask, [pts[..., 1].ravel(), pts[..., 0].ravel()], order=1, mode="constant", cval=0.0)
        v = v.reshape(len(TS), len(steps))
        below = v < 0.5
        has = below.any(1) & (v[:, 0] >= 0.5)
        kk = np.argmax(below, 1)
        for t in range(len(TS)):
            if has[t] and kk[t] > 0:
                a, b = v[t, kk[t] - 1], v[t, kk[t]]
                frac = (a - 0.5) / max(a - b, 1e-6)
                out[k, t] = (steps[kk[t] - 1] + frac) / sc
    return out, np.r_[hip, sh], top, bot


def plate_candidates(frame, L):
    """Hough circle near the hands and near the shoulders: rows (cx, cy, r) in orig px."""
    out = np.full((2, 3), np.nan)
    hip = np.nanmean(L[[23, 24], :2], 0); sh = np.nanmean(L[[11, 12], :2], 0)
    trunk = np.linalg.norm(sh - hip)
    if not np.isfinite(trunk) or trunk < 20:
        return out
    rmin, rmax = 0.28 * trunk, 0.7 * trunk
    gray = None
    for k, prox in enumerate((np.nanmean(L[[15, 16], :2], 0), sh)):
        if not np.all(np.isfinite(prox)):
            continue
        half = int(rmax * 1.4)
        x0, y0 = int(max(0, prox[0] - half)), int(max(0, prox[1] - half))
        x1, y1 = int(min(frame.shape[1], prox[0] + half)), int(min(frame.shape[0], prox[1] + half))
        if x1 - x0 < 2 * rmin or y1 - y0 < 2 * rmin:
            continue
        if gray is None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        roi = gray[y0:y1, x0:x1]
        f = min(1.0, 360.0 / max(roi.shape))
        r2 = cv2.resize(roi, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else roi
        r2 = cv2.GaussianBlur(r2, (5, 5), 1.5)
        c = cv2.HoughCircles(r2, cv2.HOUGH_GRADIENT, dp=1.2, minDist=max(r2.shape),
                             param1=120, param2=38, minRadius=int(rmin * f), maxRadius=int(rmax * f))
        if c is None:
            continue
        c = c[0] / f
        c[:, 0] += x0; c[:, 1] += y0
        dists = np.hypot(c[:, 0] - prox[0], c[:, 1] - prox[1])
        j = int(np.argmin(dists))
        if dists[j] < 0.9 * c[j, 2]:
            out[k] = c[j]
    return out


# ----------------------------------------------------------------------------- helpers
def smooth(x, valid, fps, win_s=0.23, poly=2):
    x = np.asarray(x, float).copy()
    n = len(x)
    ok = valid & np.isfinite(x)
    if ok.sum() < 2:
        return np.where(np.isfinite(x), x, np.nanmean(x) if np.isfinite(x).any() else 0.0)
    idx = np.arange(n)
    x = np.interp(idx, idx[ok], x[ok])
    w = max(5, int(round(win_s * fps)) | 1)
    if w >= n:
        w = n - 1 if (n - 1) % 2 == 1 else n - 2
    if w >= 3:
        x = savgol_filter(x, w, min(poly, w - 1))
    return x


def deriv(x, fps, win_s=0.2):
    n = len(x); w = max(5, int(round(win_s * fps)) | 1)
    if w >= n:
        return np.gradient(x) * fps
    return savgol_filter(x, w, 2, deriv=1) * fps


def angle3(a, b, c):
    v1, v2 = a - b, c - b
    cs = np.sum(v1 * v2, -1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cs, -1, 1)))


def from_vertical(dx, dy):
    """angle (deg) of vector (dx forward, dy up) from straight up"""
    return np.degrees(np.arctan2(np.abs(dx), dy))


def rng(a, lo, hi):
    lo, hi = max(0, int(lo)), min(len(a), int(hi) + 1)
    return a[lo:hi] if hi > lo else a[max(0, min(len(a) - 1, lo)):max(0, min(len(a) - 1, lo)) + 1]


# ----------------------------------------------------------------------------- analysis
class Ctx:
    pass


def build_series(d, args):
    c = Ctx()
    c.fps = float(d["fps"]); c.W = int(d["W"]); c.H = int(d["H"])
    lm = d["lm"]; c.T = T = len(lm)
    c.detected = np.isfinite(lm[:, 0, 0])
    if c.detected.mean() < 0.4:
        sys.exit(f"Person detected in only {c.detected.mean() * 100:.0f}% of frames - film with the whole body in view.")
    vis = np.nan_to_num(lm[:, :, 3])
    margin = 0.01
    inx = (lm[:, :, 0] >= -margin * c.W) & (lm[:, :, 0] <= (1 + margin) * c.W)
    iny = (lm[:, :, 1] >= -margin * c.H) & (lm[:, :, 1] <= (1 - 0.005) * c.H)
    infr = inx & iny & c.detected[:, None]
    c.raw_conf = np.where(infr, vis, vis * 0.35) * c.detected[:, None]

    # side + facing
    z = lm[:, :, 2]
    zl = np.nanmean(z[:, [11, 23, 25, 13]], 1); zr = np.nanmean(z[:, [12, 24, 26, 14]], 1)
    vl = np.nanmean(vis[:, [11, 23, 25, 13, 27]], 1); vr = np.nanmean(vis[:, [12, 24, 26, 14, 28]], 1)
    score_left = np.nanmedian(zr - zl) * 4 + np.nanmedian(vl - vr)
    c.side = "left" if score_left > 0 else "right"
    s = 0 if c.side == "left" else 1
    ear = np.nanmean(lm[:, [7, 8], 0], 1)
    fdir = np.nanmedian(np.sign(lm[:, NOSE, 0] - ear))
    toe_dir = np.nanmedian(np.sign(lm[:, IDX["toe"][s], 0] - lm[:, IDX["heel"][s], 0]))
    c.facing = int(np.sign(fdir if fdir != 0 else (toe_dir if toe_dir != 0 else 1)))

    # view: shoulder separation vs trunk length
    shsep = np.hypot(*(lm[:, 11, :2] - lm[:, 12, :2]).T)
    trunkl = np.hypot(*(np.nanmean(lm[:, [11, 12], :2], 1) - np.nanmean(lm[:, [23, 24], :2], 1)).T)
    ratio = float(np.nanmedian(shsep / np.maximum(trunkl, 1)))
    c.view_ratio = ratio
    c.view = "side" if ratio < 0.33 else ("oblique" if ratio < 0.55 else "front/back")
    c.view_factor = {"side": 1.0, "oblique": 0.7, "front/back": 0.3}[c.view]

    # smoothed near-side points
    c.P, c.C = {}, {}
    for name, (li, ri) in IDX.items():
        j = li if s == 0 else ri
        valid = c.raw_conf[:, j] > 0.3
        if valid.sum() < 5:     # fall back to the other side
            j = ri if s == 0 else li
            valid = c.raw_conf[:, j] > 0.3
        c.P[name] = np.stack([smooth(lm[:, j, 0], valid | c.detected, c.fps), smooth(lm[:, j, 1], valid | c.detected, c.fps)], 1)
        c.C[name] = smooth(c.raw_conf[:, j], np.ones(T, bool), c.fps)
    c.P["nose"] = np.stack([smooth(lm[:, NOSE, 0], c.detected, c.fps), smooth(lm[:, NOSE, 1], c.detected, c.fps)], 1)
    c.C["nose"] = c.raw_conf[:, NOSE]
    for nm, (a, b) in dict(hipm=(23, 24), shm=(11, 12)).items():
        mx = np.nanmean(lm[:, [a, b], 0], 1); my = np.nanmean(lm[:, [a, b], 1], 1)
        c.P[nm] = np.stack([smooth(mx, c.detected, c.fps), smooth(my, c.detected, c.fps)], 1)
    c.P["grip"] = 0.5 * c.P["wr"] + 0.25 * (c.P["ix"] + c.P["pk"])
    c.C["grip"] = np.minimum(c.C["wr"], 0.5 * (c.C["ix"] + c.C["pk"]) + 0.2)
    j_wr = IDX["wr"][s]; j_ix = IDX["ix"][s]; j_pk = IDX["pk"][s]
    c.grip_raw = 0.5 * lm[:, j_wr, :2] + 0.25 * (lm[:, j_ix, :2] + lm[:, j_pk, :2])
    c.grip_raw_conf = np.minimum(c.raw_conf[:, j_wr], 0.5 * (c.raw_conf[:, j_ix] + c.raw_conf[:, j_pk]) + 0.2)
    c.lm = lm; c.d = d
    return c


def classify_lift(c):
    P = c.P
    trunk = np.median(np.hypot(*(P["sh"] - P["hip"]).T))
    leg = np.median(np.hypot(*(P["hip"] - P["kn"]).T) + np.hypot(*(P["kn"] - P["an"]).T))
    lean = np.degrees(np.arctan2(np.abs(P["sh"][:, 0] - P["hip"][:, 0]), P["hip"][:, 1] - P["sh"][:, 1]))
    lean_med = float(np.median(np.abs(lean)))
    hip_exc = float((np.percentile(P["hip"][:, 1], 95) - np.percentile(P["hip"][:, 1], 5)) / max(leg, 1))
    overhead = float(np.mean(P["grip"][:, 1] < P["nose"][:, 1] - 0.15 * trunk))
    hand_sh = float(np.median(np.hypot(*(P["grip"] - P["sh"]).T)) / max(trunk, 1))
    below_hip = float(np.mean(P["grip"][:, 1] > P["hip"][:, 1] - 0.1 * trunk))
    elbow = angle3(P["sh"], P["el"], P["wr"])
    el_rng = float(np.percentile(elbow, 95) - np.percentile(elbow, 5))
    feats = dict(torso_lean_median=lean_med, hip_excursion_vs_leg=hip_exc, frac_overhead=overhead,
                 hand_shoulder_dist_vs_trunk=hand_sh, frac_hands_below_hip=below_hip, elbow_range=el_rng)
    if lean_med > 65 and hip_exc < 0.2:
        lift, conf = "bench", 0.7
    elif overhead > 0.06:
        lift, conf = "press", 0.85
    elif hip_exc > 0.22 and hand_sh < 0.6:
        lift, conf = "squat", 0.8
    elif hip_exc > 0.12 and below_hip > 0.6:
        lift, conf = "deadlift", 0.75
    elif 25 < lean_med < 80 and hip_exc < 0.15 and el_rng > 45:
        lift, conf = "row", 0.6
    elif below_hip > 0.8 and el_rng < 35 and lean_med > 15:
        lift, conf = "deadlift", 0.55
    elif el_rng > 70:
        lift, conf = "curl", 0.6
    else:
        lift, conf = "press", 0.3
    return lift, conf, feats


def calibrate(c, lift, args):
    """returns px-per-cm and a description; also sets c.plate_track"""
    P, fps = c.P, c.fps
    notes = []
    # segment lengths (near side, 90th percentile = least foreshortened)
    segs = dict(trunk=("sh", "hip"), upper_arm=("sh", "el"), forearm=("el", "wr"), thigh=("hip", "kn"), shank=("kn", "an"))
    seg_px = {}
    for k, (a, b) in segs.items():
        cf = np.minimum(c.C[a], c.C[b])
        L = np.hypot(*(P[a] - P[b]).T)
        good = cf > 0.6
        if good.sum() >= max(5, 0.1 * c.T):
            seg_px[k] = float(np.percentile(L[good], 90))
    c.seg_px = seg_px
    H_assumed = args.height_cm or 175.0

    def seg_scale(Hcm):
        vals = [seg_px[k] / (SEG_FRAC[k] * Hcm) for k in seg_px]
        return float(np.median(vals)) if vals else None

    # 1) plate
    plate_k = 1 if LIFTS[lift]["bar"] == "shoulder" else 0
    pl = c.d["plate"][:, plate_k, :]
    c.plate_track = None
    if not args.no_plate:
        ok = np.isfinite(pl[:, 2])
        frac = ok.sum() / max(1, c.detected.sum())
        if ok.sum() >= 8:
            r = pl[ok, 2]; rmed = float(np.median(r))
            keep = ok & (np.abs(pl[:, 2] - rmed) < 0.15 * rmed)
            cv = float(np.std(pl[keep, 2]) / rmed) if keep.sum() > 3 else 1
            s_plate = 2 * rmed / args.plate_diameter_cm
            ss = seg_scale(H_assumed)
            implied_h = (seg_px.get("trunk", 0) / s_plate / SEG_FRAC["trunk"]) if seg_px.get("trunk") else 175
            if keep.sum() / max(1, c.detected.sum()) >= 0.35 and cv < 0.12 and 135 < implied_h < 220:
                c.plate_track = (keep, pl[:, :2])
                notes.append(f"plate seen in {frac * 100:.0f}% of frames (radius {rmed:.0f}px, CV {cv * 100:.0f}%)")
                if ss:
                    notes.append(f"cross-check vs body segments ({H_assumed:.0f} cm): {abs(s_plate / ss - 1) * 100:.0f}% apart")
                return s_plate, "plate", f"standard {args.plate_diameter_cm:g} cm plate", 0.9, notes
            notes.append(f"plate candidates rejected (seen {frac * 100:.0f}%, CV {cv * 100:.0f}%, implied height {implied_h:.0f} cm)")
    # 2) user height + full body visible
    if args.height_cm:
        feet_in = (c.C["heel"] > 0.6) & (c.C["toe"] > 0.6)
        mt, mb = c.d["mtop"], c.d["mbot"]
        hands_low = P["grip"][:, 1] > P["nose"][:, 1]
        knee = angle3(P["hip"], P["kn"], P["an"])
        stand = feet_in & hands_low & (knee > 165) & np.isfinite(mt) & (mb < c.H - 3)
        if stand.sum() >= 5:
            hpx = float(np.percentile((mb - mt)[stand], 75))
            s_h = hpx / args.height_cm
            return s_h, "height", f"your height {args.height_cm:g} cm vs body outline ({hpx:.0f}px)", 0.8, notes
        notes.append("whole body not visible standing (feet/head cut off) - used segment lengths scaled to your height")
        ss = seg_scale(args.height_cm)
        if ss:
            return ss, "height_segments", f"your height {args.height_cm:g} cm via body-segment proportions", 0.65, notes
    ss = seg_scale(175.0)
    if ss:
        notes.append("no plate and no --height-cm: assumed 175 cm adult proportions; cm and m/s values are approximate (+/-10-15%)")
        return ss, "segments", "body-segment proportions of an assumed 175 cm adult", 0.45, notes
    notes.append("calibration failed; assuming the frame is ~200 cm tall")
    return c.H / 200.0, "frame", "frame height ~200 cm (guess)", 0.2, notes


def midfoot(c):
    """midfoot x (px, scalar), method, conf"""
    P, C = c.P, c.C
    ok = (C["heel"] > 0.6) & (C["toe"] > 0.6)
    if ok.mean() > 0.5:
        x = np.median(0.5 * (P["heel"][ok, 0] + P["toe"][ok, 0]))
        return float(x), "heel+toe landmarks", 0.9
    ok = C["an"] > 0.5
    if ok.mean() > 0.4:
        x = np.median(P["an"][ok, 0]) + c.facing * 0.035 * 175 * c.s * (c.Hscale)
        return float(x), "estimated from ankle (feet cropped/unclear)", 0.65
    ok = C["kn"] > 0.5
    x = np.median(P["kn"][ok, 0]) if ok.any() else np.median(P["hip"][:, 0])
    return float(x), "rough guess from knee (feet and ankles not visible)", 0.35


def to_cm(c):
    s = c.s
    X = lambda p: (p[:, 0] - c.mid_x) * c.facing / s
    Y = lambda p: (c.H - p[:, 1]) / s
    c.X = {k: X(v) for k, v in c.P.items()}
    c.Y = {k: Y(v) for k, v in c.P.items()}
    c.barX, c.barY = X(c.bar_px), Y(c.bar_px)
    c.vy = deriv(c.barY, c.fps) / 100.0            # m/s
    c.vx = deriv(c.barX, c.fps) / 100.0
    c.speed = np.hypot(c.vx, c.vy)
    P = c.P
    c.knee = angle3(P["hip"], P["kn"], P["an"])
    c.hipang = angle3(P["sh"], P["hip"], P["kn"])
    c.elbow = angle3(P["sh"], P["el"], P["wr"])
    c.shoulder = angle3(P["hip"], P["sh"], P["el"])
    dX = c.X["sh"] - c.X["hip"]; dY = c.Y["sh"] - c.Y["hip"]
    c.lean = np.degrees(np.arctan2(dX, dY))   # + forward
    c.arm_vert = from_vertical(c.X["wr"] - c.X["sh"], c.Y["wr"] - c.Y["sh"])
    c.forearm_vert = from_vertical(c.X["wr"] - c.X["el"], c.Y["wr"] - c.Y["el"])
    c.uarm_vert = np.degrees(np.arctan2(c.X["el"] - c.X["sh"], c.Y["sh"] - c.Y["el"]))
    c.thigh_h = np.degrees(np.arctan2(c.Y["hip"] - c.Y["kn"], np.abs(c.X["hip"] - c.X["kn"]) + 1e-6))
    lumbar(c)


def lumbar(c):
    """signed lumbar curvature from the back outline only (mm, + = more arch/inward)"""
    prof = c.d["prof"]; ax = c.d["axis"]
    back = 1 if c.facing == 1 else 0     # index of the normal pointing to the back
    z = (TS >= LUMBAR_ZONE[0]) & (TS <= LUMBAR_ZONE[1])
    tz = TS[z]
    val = np.full(c.T, np.nan)
    outline = np.full((c.T, z.sum(), 2), np.nan)
    Lmed = float(np.nanmedian(np.hypot(ax[:, 2] - ax[:, 0], ax[:, 3] - ax[:, 1])))
    for t in range(c.T):
        dd = prof[t, back, :]
        if np.isnan(dd).sum() > 2 or not np.all(np.isfinite(ax[t])):
            continue
        hip, sh = ax[t, :2], ax[t, 2:]
        u = sh - hip; Ln = np.linalg.norm(u)
        if Ln < 15:
            continue
        u /= Ln; nA = np.array([-u[1], u[0]]); nb = nA if back == 0 else -nA
        # fixed lumbar window in absolute length (median trunk length), so raising the arms /
        # shrugging the shoulders does not slide the window up the back
        pos = TS * Ln
        sax = tz * Lmed
        ok = np.isfinite(dd)
        if ok.sum() < 5 or sax[-1] > pos[ok][-1]:
            continue
        dd = np.interp(sax, pos[ok], dd[ok])
        chord = dd[0] + (dd[-1] - dd[0]) * (sax - sax[0]) / (sax[-1] - sax[0])
        dev = chord - dd                 # + = outline caves in (arch)
        mid = slice(int(len(dev) * 0.2), int(len(dev) * 0.8) + 1)
        val[t] = float(np.mean(dev[mid])) / c.s * 10.0   # mm
        outline[t] = hip[None] + sax[:, None] * u[None] + dd[:, None] * nb[None]
    c.lumbar_valid = np.isfinite(val)
    if c.lumbar_valid.sum() > 5:
        v = np.interp(np.arange(c.T), np.where(c.lumbar_valid)[0], val[c.lumbar_valid])
        v = medfilt(v, 7)
        c.lumbar = smooth(v, np.ones(c.T, bool), c.fps, 0.45)
        resid = (val - c.lumbar)[c.lumbar_valid]
        c.lumbar_noise = float(1.4826 * np.median(np.abs(resid - np.median(resid))))
    else:
        c.lumbar = np.full(c.T, np.nan); c.lumbar_noise = np.nan
    c.back_outline = outline


def hampel(x, k=7, n_sig=3.0):
    """replace outliers with the rolling median"""
    x = x.copy()
    from scipy.ndimage import median_filter
    med = median_filter(x, size=k, mode="nearest")
    mad = median_filter(np.abs(x - med), size=k, mode="nearest") * 1.4826 + 1e-6
    bad = np.abs(x - med) > n_sig * mad + 1.0
    x[bad] = med[bad]
    return x, bad


def visual_bar(c, video):
    """Follow the hand/bar with an OpenCV CSRT tracker wherever the pose's hand is unsure.
    Seeds on every frame where the hand is confidently tracked; runs backwards for the frames
    before the first good seed. Returns positions (T,2) and source (0 none, 1 pose, 2 tracker)."""
    T = c.T
    fore = c.seg_px.get("forearm", 0.12 * c.H)
    reach = 1.2 * (c.seg_px.get("forearm", 0.12 * c.H) + c.seg_px.get("upper_arm", 0.14 * c.H))
    half = int(max(14, 0.3 * fore))
    good = c.grip_raw_conf >= 0.75
    out = np.full((T, 2), np.nan); src = np.zeros(T, int)
    cap = cv2.VideoCapture(video)
    sc = min(1.0, 960.0 / max(c.W, c.H))
    mk = lambda: cv2.TrackerCSRT_create()
    tr = None; buf = []; first = None; lost_run = 0
    def bbox(p):
        return (int(p[0] * sc - half * sc), int(p[1] * sc - half * sc), int(2 * half * sc), int(2 * half * sc))
    max_step = 350.0 * getattr(c, "s", c.H / 200.0) / c.fps      # 3.5 m/s per frame, px
    lastp, last_t, streak = None, -1, 0
    for t in range(T):
        ok, fr = cap.read()
        if not ok:
            break
        fs = cv2.resize(fr, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) if sc < 1 else fr
        if first is None:
            buf.append(fs)
            if len(buf) > int(8 * c.fps):
                buf.pop(0)
        g = good[t] and np.all(np.isfinite(c.grip_raw[t]))
        if g and t > 0 and np.all(np.isfinite(c.grip_raw[t - 1])) and \
                np.hypot(*(c.grip_raw[t] - c.grip_raw[t - 1])) < max_step and good[t - 1]:
            streak += 1
        elif g:
            streak = 1
        else:
            streak = 0
        if g and lastp is not None and np.hypot(*(c.grip_raw[t] - lastp)) > max_step * max(1, t - last_t) * 1.5 and streak < 6:
            g = False                                    # implausible jump: trust the tracker
        if g:
            out[t] = c.grip_raw[t]; src[t] = 1; lastp, last_t = out[t], t
            if tr is None or t % 3 == 0 or lost_run:
                tr = mk(); tr.init(fs, bbox(c.grip_raw[t])); lost_run = 0
            else:
                tr.update(fs)
            if first is None:
                first = t
        elif tr is not None:
            ok2, bb = tr.update(fs)
            if ok2:
                p = np.array([(bb[0] + bb[2] / 2) / sc, (bb[1] + bb[3] / 2) / sc])
                if np.hypot(*(p - c.P["sh"][t])) < reach:
                    out[t] = p; src[t] = 2; lastp, last_t = p, t
                else:
                    lost_run += 1
            else:
                lost_run += 1
    cap.release()
    if first is not None and first > 0 and len(buf) > 1:
        frames = buf[:]          # frames up to and including `first` (bounded)
        n0 = first - (len(frames) - 1)
        tr = mk(); tr.init(frames[-1], bbox(c.grip_raw[first]))
        for k in range(len(frames) - 2, -1, -1):
            t = n0 + k
            ok2, bb = tr.update(frames[k])
            if not ok2:
                break
            p = np.array([(bb[0] + bb[2] / 2) / sc, (bb[1] + bb[3] / 2) / sc])
            if src[t] == 0 and np.hypot(*(p - c.P["sh"][t])) < reach:
                out[t] = p; src[t] = 2
    return out, src


def bar_track(c, lift, video=None):
    proxy = c.P["sh"] if LIFTS[lift]["bar"] == "shoulder" else c.P["grip"]
    pconf = c.C["sh"] if LIFTS[lift]["bar"] == "shoulder" else c.C["grip"]
    c.bar_method = "shoulder (bar on back)" if LIFTS[lift]["bar"] == "shoulder" else "hands (wrist/knuckle midpoint)"
    if c.plate_track is not None:
        keep, ctr = c.plate_track
        off = np.median(ctr[keep] - proxy[keep], 0)
        raw = np.where(keep[:, None], ctr, proxy + off)
        c.bar_px = np.stack([smooth(raw[:, 0], np.ones(c.T, bool), c.fps), smooth(raw[:, 1], np.ones(c.T, bool), c.fps)], 1)
        c.bar_conf = np.where(keep, 0.95, pconf * 0.85)
        c.bar_method = f"plate centre ({keep.mean() * 100:.0f}% of frames), else {c.bar_method}"
    elif LIFTS[lift]["bar"] == "hand" and video is not None and np.mean(c.grip_raw_conf < 0.75) > 0.03:
        pos, src = visual_bar(c, video)
        valid = src > 0
        x, by = pos[:, 0].copy(), pos[:, 1].copy()
        if valid.sum() > 5:
            idx = np.arange(c.T)
            x = np.interp(idx, idx[valid], x[valid]); by = np.interp(idx, idx[valid], by[valid])
            x, b1 = hampel(x); by, b2 = hampel(by)
            # physically implausible jumps (> 4 m/s) are tracking glitches: drop and re-interpolate
            vmax_px = 400.0 * c.s / c.fps
            for _ in range(3):
                sp = np.hypot(np.gradient(x), np.gradient(by))
                bad = sp > vmax_px
                if not bad.any():
                    break
                bad = np.convolve(bad.astype(float), np.ones(5), "same") > 0
                good_i = ~bad & valid
                if good_i.sum() < 5:
                    break
                x = np.interp(idx, idx[good_i], x[good_i]); by = np.interp(idx, idx[good_i], by[good_i])
                src = np.where(bad, 0, src)
            c.bar_px = np.stack([smooth(x, np.ones(c.T, bool), c.fps), smooth(by, np.ones(c.T, bool), c.fps)], 1)
            c.bar_conf = np.where(src == 1, 0.9, np.where(src == 2, 0.72, 0.3))
            c.bar_method = (f"hands from pose ({np.mean(src == 1) * 100:.0f}% of frames) + visual tracking of the bar/dumbbell "
                            f"where the hands were unclear ({np.mean(src == 2) * 100:.0f}%)")
            # where the wrist landmark was unsure, use the tracked bar as the wrist for angles
            lowc = c.C["wr"] < 0.6
            off = np.median((c.P["grip"] - c.P["wr"])[~lowc], 0) if (~lowc).sum() > 5 else np.zeros(2)
            c.P["wr"][lowc] = c.bar_px[lowc] - off
            c.C["wr"] = np.where(lowc & (src == 2), 0.62, c.C["wr"])
            c.P["grip"] = c.bar_px.copy(); c.C["grip"] = c.bar_conf
        else:
            c.bar_px = proxy.copy(); c.bar_conf = pconf
    else:
        c.bar_px = proxy.copy(); c.bar_conf = pconf


def rep_signal(c, lift):
    sig = LIFTS[lift]["signal"]
    if sig == "bar_up":
        return c.barY.copy()
    if sig == "bar_down":
        return -c.barY
    if sig == "hip_down":
        return -c.Y["hip"]
    if sig == "elbow_flex":
        return 180 - c.elbow
    raise ValueError(sig)


def find_reps(c, lift):
    x = rep_signal(c, lift)
    lo, hi = np.percentile(x, 3), np.percentile(x, 97)
    span = hi - lo
    unit_min = {"bar_up": 12, "bar_down": 10, "hip_down": 12, "elbow_flex": 40}[LIFTS[lift]["signal"]]
    c.rep_norm = (x - lo) / max(span, 1e-6)
    if span < unit_min:
        return []
    n = c.rep_norm
    pk, _ = find_peaks(n, height=0.55, prominence=0.4, distance=max(1, int(0.5 * c.fps)))
    reps = []
    prev_end = 0
    for i, p in enumerate(pk):
        nxt = pk[i + 1] if i + 1 < len(pk) else len(n) - 1
        a0 = p
        while a0 > prev_end and n[a0] > 0.15:
            a0 -= 1
        b1 = p
        while b1 < nxt and n[b1] > 0.15:
            b1 += 1
        complete = n[a0] <= 0.15 + 1e-9 and n[b1] <= 0.15 + 1e-9
        if not complete and b1 >= nxt and i + 1 < len(pk):
            b1 = p + int(np.argmin(n[p:nxt + 1]))
            complete = True
        # refine to 10% of this rep's own excursion (rest positions are rarely exactly 0)
        lo_s = float(np.min(n[a0:p + 1])); lo_e = float(np.min(n[p:b1 + 1]))
        th_s = lo_s + 0.1 * (n[p] - lo_s); th_e = lo_e + 0.1 * (n[p] - lo_e)
        a0 = p
        while a0 > prev_end and n[a0] > th_s:
            a0 -= 1
        e = p
        while e < b1 and n[e] > th_e:
            e += 1
        b1 = e
        a1 = a0
        while a1 < p and n[a1] < 0.92:
            a1 += 1
        b0 = b1
        while b0 > p and n[b0] < 0.92:
            b0 -= 1
        reps.append(dict(a0=int(a0), a1=int(a1), turn=int(p), b0=int(b0), b1=int(b1), complete=bool(complete)))
        prev_end = b1
    # drop partial reps at the clip edges that never left the rest position
    reps = [r for r in reps if r["b1"] - r["a0"] >= 0.6 * c.fps]
    if len(reps) >= 2:
        amp = np.array([n[r["turn"]] - min(n[r["a0"]], n[r["b1"]]) for r in reps])
        reps = [r for r, a in zip(reps, amp) if a >= 0.6 * np.median(amp)]
    order = LIFTS[lift]["order"]
    sec = int(0.3 * c.fps)
    for k, r in enumerate(reps):
        r["n"] = k + 1
        if order == "concentric_first":
            r["conc"], r["ecc"] = (r["a0"], r["a1"]), (r["b0"], r["b1"])
            r["top"], r["bottom"] = (r["a1"], r["b0"]), (r["a0"] - sec, r["a0"])
        else:
            r["ecc"], r["conc"] = (r["a0"], r["a1"]), (r["b0"], r["b1"])
            r["bottom"], r["top"] = (r["a1"], r["b0"]), (r["b1"], r["b1"] + sec)
        r["start"] = (r["a0"] - sec, r["a0"] + max(1, (r["b1"] - r["a0"]) // 7))
        r["all"] = (r["a0"], r["b1"])
        r["concentric"], r["eccentric"] = r["conc"], r["ecc"]
        i0, i1 = r["conc"]
        seg = c.vy[i0:i1 + 1]
        r["peak_v_idx"] = int(i0 + np.argmax(seg)) if len(seg) else i0
        r["dip"] = (max(0, r["a0"] - int(1.0 * c.fps)), r["peak_v_idx"])
    return reps


# ----------------------------------------------------------------------------- metrics
def W(a, win):
    return rng(a, win[0], win[1])


def wconf(c, names, win, sagittal=True):
    cf = np.ones(c.T)
    for nm in names:
        cf = np.minimum(cf, c.C[nm])
    v = float(np.mean(W(cf, win)))
    return v * (c.view_factor if sagittal else 1.0)


def m_forearm_start(c, r):
    return float(np.median(W(c.forearm_vert, r["start"]))), wconf(c, ["el", "wr"], r["start"]), ""


def m_elbow_max_top(c, r):
    w = (r["top"][0] - 2, r["top"][1] + 2)
    return float(np.percentile(W(c.elbow, w), 90)), wconf(c, ["sh", "el", "wr"], w), ""


def m_arm_vert_top(c, r):
    return float(np.median(W(c.arm_vert, r["top"]))), wconf(c, ["sh", "wr"], r["top"]), ""


def m_bar_mid_top(c, r):
    v = abs(float(np.median(W(c.barX, r["top"]))))
    return v, min(c.mid_conf, float(np.mean(W(c.bar_conf, r["top"])))) * c.view_factor, c.mid_method


def m_lean_back_top(c, r):
    return max(0.0, -float(np.median(W(c.lean, r["top"])))), wconf(c, ["sh", "hip"], r["top"]), ""


def _lumbar_base(c, r):
    """low-back shape at rest before the rep (standing, knees straight, not mid-dip)"""
    lo, hi = max(0, r["a0"] - int(1.2 * c.fps)), r["a0"] + 1
    idx = np.arange(lo, min(hi, c.T))
    rest = idx[(c.knee[idx] > 165) & c.lumbar_valid[idx]]
    if len(rest) >= 3:
        rest = rest[-int(0.5 * c.fps):]
        r["lumbar_base_ok"] = True
        return float(np.median(c.lumbar[rest]))
    r["lumbar_base_ok"] = False
    return float(np.median(W(c.lumbar, (r["a0"] - int(0.5 * c.fps), r["a0"]))))


def _lumbar_conf(c, r):
    v = float(np.mean(W(c.lumbar_valid.astype(float), r["all"])))
    noise_f = 1.0 if c.lumbar_noise < 3 else (0.85 if c.lumbar_noise < 6 else 0.6)
    if not r.get("lumbar_base_ok", True):
        noise_f *= 0.6          # no clean standing frames before this rep to compare against
    hip_min = float(np.min(W(c.hipang, r["all"])))
    if hip_min < 120:           # deep hip flexion: glutes/clothing enter the outline window
        noise_f *= 0.55 if hip_min < 100 else 0.75
    return v * 0.9 * noise_f * c.view_factor * (1.0 if c.s_conf >= 0.6 else 0.9)


def m_lumbar_arch(c, r):
    if np.all(np.isnan(c.lumbar)):
        return np.nan, 0.0, "no segmentation outline"
    base = _lumbar_base(c, r)
    d = W(c.lumbar, r["all"]) - base
    c_rng = (float(np.percentile(d, 10)), float(np.percentile(d, 90)))
    r["lumbar_range_mm"] = c_rng
    return max(0.0, c_rng[1]), _lumbar_conf(c, r), f"outline-only; range {c_rng[0]:+.0f} to {c_rng[1]:+.0f} mm vs start; frame noise ~{c.lumbar_noise:.0f} mm"


def m_lumbar_round(c, r):
    if np.all(np.isnan(c.lumbar)):
        return np.nan, 0.0, "no segmentation outline"
    base = _lumbar_base(c, r)
    d = W(c.lumbar, r["all"]) - base
    c_rng = (float(np.percentile(d, 10)), float(np.percentile(d, 90)))
    r["lumbar_range_mm"] = c_rng
    return max(0.0, -c_rng[0]), _lumbar_conf(c, r), f"outline-only; range {c_rng[0]:+.0f} to {c_rng[1]:+.0f} mm vs start; frame noise ~{c.lumbar_noise:.0f} mm"


def m_bar_drift(c, r):
    x = W(c.barX, r["conc"])
    return float(np.ptp(x)), float(np.mean(W(c.bar_conf, r["conc"]))) * c.view_factor, ""


def m_ecc(c, r):
    if not r["complete"]:
        return np.nan, 0.0, "rep cut off"
    return (r["ecc"][1] - r["ecc"][0]) / c.fps, 0.9, ""


def m_dip_knee(c, r):
    return float(np.min(W(c.knee, r["dip"]))), wconf(c, ["hip", "kn", "an"], r["dip"]) + 0.15 * (c.C["an"].mean() < 0.5), \
        ("ankle out of frame - knee angle uses MediaPipe's estimated ankle" if np.mean(W(c.C["an"], r["dip"])) < 0.5 else "")


def m_dip_torso(c, r):
    w = r["dip"]
    lean = W(c.lean, w)
    base = float(np.median(lean[:3]))
    return max(0.0, float(np.max(lean)) - base), wconf(c, ["sh", "hip"], w), ""


def m_thigh_bottom(c, r):
    return float(np.min(W(c.thigh_h, r["bottom"]))), wconf(c, ["hip", "kn"], r["bottom"]), ""


def m_lean_bottom(c, r):
    return float(np.max(W(c.lean, r["bottom"]))), wconf(c, ["sh", "hip"], r["bottom"]), ""


def m_bar_mid_max(c, r):
    return float(np.max(np.abs(W(c.barX, r["all"])))), min(c.mid_conf, float(np.mean(W(c.bar_conf, r["all"])))) * c.view_factor, c.mid_method


def m_bar_mid_start(c, r):
    w = (r["a0"] - 3, r["a0"])
    return abs(float(np.median(W(c.barX, w)))), min(c.mid_conf, float(np.mean(W(c.bar_conf, w)))) * c.view_factor, c.mid_method


def m_heel_rise(c, r):
    base = float(np.median(W(c.Y["heel"], (r["a0"] - int(0.3 * c.fps), r["a0"]))))
    v = max(0.0, float(np.max(W(c.Y["heel"], r["all"])) - base))
    cf = float(np.mean(W(c.C["heel"], r["all"])))
    return v, min(0.72, cf) if cf > 0.6 else cf * 0.5, "heel landmark (approximate)" if cf > 0.6 else "heel not clearly visible"


def m_hip_max(c, r):
    sec = int(0.3 * c.fps)
    w = (r["a0"] - sec, r["b1"] + sec)
    return float(np.percentile(W(c.hipang, w), 95)), wconf(c, ["sh", "hip", "kn"], w), ""


def m_hips_shoot(c, r):
    i0, i1 = r["conc"]
    k = i0 + max(2, int(0.3 * (i1 - i0)))
    dh = c.Y["hip"][min(k, c.T - 1)] - c.Y["hip"][i0]
    ds = c.Y["sh"][min(k, c.T - 1)] - c.Y["sh"][i0]
    v = float(np.clip(dh / ds, 0, 5)) if ds > 0.5 else (5.0 if dh > 2 else 1.0)
    return v, wconf(c, ["sh", "hip"], (i0, k), sagittal=False), ""


def m_elbow_min(c, r):
    return float(np.percentile(W(c.elbow, r["all"]), 5)), wconf(c, ["sh", "el", "wr"], r["all"]), ""


def m_elbow_max(c, r):
    sec = int(0.3 * c.fps)
    w = (r["a0"] - sec, r["b1"] + sec)
    return float(np.percentile(W(c.elbow, w), 95)), wconf(c, ["sh", "el", "wr"], w), ""


def m_forearm_bottom(c, r):
    return float(np.median(W(c.forearm_vert, r["bottom"]))), wconf(c, ["el", "wr"], r["bottom"]), ""


def m_torso_swing(c, r):
    x = W(c.lean, r["all"])
    return float(np.percentile(x, 95) - np.percentile(x, 5)), wconf(c, ["sh", "hip"], r["all"]), ""


def m_uarm_drift(c, r):
    x = W(c.uarm_vert, r["all"])
    return float(np.percentile(x, 95) - np.percentile(x, 5)), wconf(c, ["sh", "el"], r["all"]), ""


def m_lean_mean(c, r):
    return float(np.median(np.abs(W(c.lean, r["all"])))), wconf(c, ["sh", "hip"], r["all"]), ""


def m_rom(c, r):
    arm = (c.seg_px.get("upper_arm", 0) + c.seg_px.get("forearm", 0)) / c.s
    if arm < 10:
        return np.nan, 0.0, "arm not visible"
    return float(r["travel_cm"] / arm), wconf(c, ["sh", "el", "wr"], r["all"], sagittal=False), ""


def m_vloss(c, r):
    if r.get("speed_glitch") or (c.reps and c.reps[0].get("speed_glitch")):
        return np.nan, 0.0, "speed reading unreliable"
    first = c.reps[0]["peak_v"] if c.reps else np.nan
    if not first or not np.isfinite(first) or first <= 0:
        return np.nan, 0.0, ""
    return max(0.0, (first - r["peak_v"]) / first * 100), 0.8, ""


METRICS = dict(
    forearm_from_vertical_start=m_forearm_start, elbow_max_top=m_elbow_max_top, arm_from_vertical_top=m_arm_vert_top,
    bar_midfoot_top_cm=m_bar_mid_top, lean_back_top=m_lean_back_top, lumbar_arch_increase_mm=m_lumbar_arch,
    lumbar_rounding_mm=m_lumbar_round, bar_drift_concentric_cm=m_bar_drift, eccentric_time=m_ecc,
    dip_knee_min=m_dip_knee, dip_torso_tip=m_dip_torso, thigh_angle_bottom=m_thigh_bottom,
    torso_lean_bottom=m_lean_bottom, bar_midfoot_max_cm=m_bar_mid_max, bar_midfoot_start_cm=m_bar_mid_start,
    heel_rise_cm=m_heel_rise, hip_max_rep=m_hip_max, hips_shoot_ratio=m_hips_shoot, elbow_min_rep=m_elbow_min,
    elbow_max_rep=m_elbow_max, forearm_from_vertical_bottom=m_forearm_bottom, torso_swing=m_torso_swing,
    upper_arm_drift=m_uarm_drift, torso_lean_mean=m_lean_mean, rom_ratio=m_rom, velocity_loss_pct=m_vloss,
)


def deduction(v, chk):
    """returns (points lost, status 0 good / 1 warn / 2 fault)"""
    g_lo, g_hi = chk["good"]; o_lo, o_hi = chk["ok"]
    pts = chk["points"]
    ex, margin = 0.0, 1.0
    if g_lo is not None and v < g_lo:
        ex, margin = g_lo - v, max(1e-6, g_lo - (o_lo if o_lo is not None else g_lo - 1e9))
    elif g_hi is not None and v > g_hi:
        ex, margin = v - g_hi, max(1e-6, (o_hi if o_hi is not None else g_hi + 1e9) - g_hi)
    if ex <= 0:
        return 0.0, 0
    f = min(1.0, ex / margin)
    status = 2 if f >= 1.0 else 1
    return pts * f, status


def rep_basic(c, r):
    i0, i1 = r["conc"]
    r["travel_cm"] = float(np.ptp(W(c.barY, r["all"])))
    r["peak_v"] = float(np.max(W(c.vy, r["conc"])))
    dt = max(1, i1 - i0) / c.fps
    r["mean_v"] = float((c.barY[i1] - c.barY[i0]) / 100.0 / dt)
    r["concentric_s"] = (i1 - i0) / c.fps
    r["eccentric_s"] = (r["ecc"][1] - r["ecc"][0]) / c.fps
    r["hold_s"] = (r["b0"] - r["a1"]) / c.fps
    r["t_start"], r["t_end"] = r["a0"] / c.fps, r["b1"] / c.fps
    r["angles"] = dict(
        knee_min=float(np.min(W(c.knee, r["all"]))), knee_max=float(np.max(W(c.knee, r["all"]))),
        hip_min=float(np.min(W(c.hipang, r["all"]))), hip_max=float(np.max(W(c.hipang, r["all"]))),
        elbow_min=float(np.min(W(c.elbow, r["all"]))), elbow_max=float(np.max(W(c.elbow, r["all"]))),
        shoulder_max=float(np.max(W(c.shoulder, r["all"]))),
        torso_lean_min=float(np.min(W(c.lean, r["all"]))), torso_lean_max=float(np.max(W(c.lean, r["all"]))),
        dip_knee_min=float(np.min(W(c.knee, r["dip"]))))


def score_reps(c, lift):
    checks = LIFTS[lift]["checks"]
    for r in c.reps:
        r["checks"] = []
        total = 0.0
        for chk in checks:
            v, cf, note = METRICS[chk["metric"]](c, r)
            ent = dict(id=chk["id"], label=chk["label"], unit=chk["unit"], value=None if not np.isfinite(v) else round(float(v), 2),
                       confidence=round(float(min(1.0, cf)), 2), note=note, info=bool(chk.get("info")), points_lost=0.0, status="good")
            if not np.isfinite(v) or cf < 0.5:
                ent["status"] = "low_confidence"
            elif not chk.get("info"):
                lost, st = deduction(v, chk)
                ent["points_lost"] = round(lost, 1)
                ent["status"] = ["good", "warn", "fault"][st]
                if cf < 0.75:
                    ent["note"] = (note + "; " if note else "") + "approximate"
                total += lost
            else:
                _, st = deduction(v, dict(chk, points=1))
                ent["status"] = ["good", "warn", "fault"][st]
            r["checks"].append(ent)
        r["score"] = int(round(max(0.0, 100.0 - total)))
        tot_pts = sum(ch["points"] for ch in checks if not ch.get("info"))
        meas = sum(ch["points"] for ch, e in zip(checks, r["checks"]) if not ch.get("info") and e["status"] != "low_confidence")
        r["score_coverage"] = round(meas / tot_pts, 2) if tot_pts else 1.0
        r["score_reliable"] = r["score_coverage"] >= 0.6


def detect_variant(c, lift, args):
    if LIFTS[lift]["family"] != "press" or not c.reps or args.no_variant:
        return lift, None
    knees = [r["angles"]["dip_knee_min"] for r in c.reps]
    km = float(np.median(knees))
    if km < 160 and lift == "press":
        return "push_press", f"knees bent to {min(knees):.0f}-{max(knees):.0f} deg before each press (strict press stays >165): scored as a push press, not counted as an error"
    if km >= 163 and lift == "push_press":
        return "press", f"no leg dip found (knee {km:.0f} deg): scored as a strict press"
    if lift == "push_press":
        return lift, f"dip confirmed: knee {min(knees):.0f}-{max(knees):.0f} deg before each press"
    return lift, f"strict: knees stayed at {km:.0f} deg"


# ----------------------------------------------------------------------------- overlay
SEGMENTS = dict(torso=("sh", "hip"), upper_arm=("sh", "el"), forearm=("el", "wr"), thigh=("hip", "kn"),
                shank=("kn", "an"), foot=("heel", "toe"))


def segment_status(c, lift):
    st = {k: np.zeros(c.T, int) for k in list(SEGMENTS) + ["back"]}
    chk_def = {ch["id"]: ch for ch in LIFTS[lift]["checks"]}
    for r in c.reps:
        for ent in r["checks"]:
            if ent["status"] not in ("warn", "fault") or ent["info"]:
                continue
            ch = chk_def[ent["id"]]
            lo, hi = r[ch["phase"]]
            lo, hi = max(0, lo), min(c.T - 1, hi)
            s = 1 if ent["status"] == "warn" else 2
            for seg in ch["segments"]:
                st[seg][lo:hi + 1] = np.maximum(st[seg][lo:hi + 1], s)
    return st


def ghost_map(c):
    """for each frame: index into best rep (or -1)"""
    g = np.full(c.T, -1)
    off = np.zeros((c.T, 2))
    if len(c.reps) < 2:
        return g, off
    best = max(c.reps, key=lambda r: (r["score"], -r["n"]))
    c.best_rep = best["n"]
    for r in c.reps:
        if r is best:
            continue
        for t in range(r["a0"], r["b1"] + 1):
            if t <= r["turn"]:
                f = (t - r["a0"]) / max(1, r["turn"] - r["a0"])
                m = best["a0"] + f * (best["turn"] - best["a0"])
            else:
                f = (t - r["turn"]) / max(1, r["b1"] - r["turn"])
                m = best["turn"] + f * (best["b1"] - best["turn"])
            g[t] = int(round(m))
        anchor = "an" if c.C["an"].mean() > 0.6 else "hip"
        o = c.P[anchor][r["a0"]] - c.P[anchor][best["a0"]]
        off[r["a0"]:r["b1"] + 1] = o
    return g, off


def put(img, txt, org, scale, col, th=1, bg=None):
    f = cv2.FONT_HERSHEY_SIMPLEX
    if bg is not None:
        (w, h), b = cv2.getTextSize(txt, f, scale, th)
        cv2.rectangle(img, (org[0] - 3, org[1] - h - 3), (org[0] + w + 3, org[1] + b + 1), bg, -1)
    cv2.putText(img, txt, org, f, scale, col, th, cv2.LINE_AA)


def render(c, lift, video, out_dir):
    W0, H0 = c.W, c.H
    k = min(1.0, 1080.0 / W0, 1350.0 / H0)
    Wv, Hv = int(W0 * k) // 2 * 2, int(H0 * k) // 2 * 2
    strip = max(140, int(Hv * 0.17)) // 2 * 2
    Wo, Ho = Wv, Hv + strip
    U = Wv / 560.0                      # ui scale
    path = os.path.join(out_dir, "overlay.mp4")
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{Wo}x{Ho}", "-r", f"{c.fps:.5f}",
           "-i", "-", "-i", video, "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    segst = segment_status(c, lift)
    gmap, goff = ghost_map(c)
    rep_of = np.full(c.T, -1)
    for i, r in enumerate(c.reps):
        rep_of[max(0, r["a0"] - int(0.4 * c.fps)):r["b1"] + 1] = i
    # chart data
    hn = (c.barY - np.percentile(c.barY, 2)) / max(1e-6, np.ptp(np.percentile(c.barY, [2, 98])))
    vmax = max(0.5, float(np.percentile(np.abs(c.vy), 99)) * 1.1)
    xs = (np.arange(c.T) / max(1, c.T - 1) * (Wo - 20 * U) + 10 * U).astype(int)
    y0s, y1s = Hv + int(26 * U), Ho - int(10 * U)
    yh = (y1s - (np.clip(hn, -0.1, 1.1)) * (y1s - y0s)).astype(int)
    yv = (y1s - np.clip(np.abs(c.vy) / vmax, 0, 1) * (y1s - y0s)).astype(int)
    lname = LIFTS[lift]["name"].upper()
    frames_dir = os.path.join(out_dir, "frames"); os.makedirs(frames_dir, exist_ok=True)
    for f in os.listdir(frames_dir):
        if f.endswith(".png"):
            os.remove(os.path.join(frames_dir, f))
    grab = {}
    for r in c.reps:
        grab[r["turn"]] = f"rep{r['n']}_{'top' if LIFTS[lift]['order'] == 'concentric_first' else 'bottom'}.png"
        mid_c = (r["conc"][0] + r["conc"][1]) // 2
        grab.setdefault(mid_c, f"rep{r['n']}_drive.png")
    grab.setdefault(c.T // 2, "middle.png")
    cap = cv2.VideoCapture(video)
    sP = {kk: v * k for kk, v in c.P.items()}
    bar = c.bar_px * k
    mid_x = c.mid_x * k
    outline = c.back_outline * k
    t = 0
    while True:
        ok, fr = cap.read()
        if not ok or t >= c.T:
            break
        fr = cv2.resize(fr, (Wv, Hv), interpolation=cv2.INTER_AREA) if k < 1 or fr.shape[1] != Wv else fr
        canvas = np.zeros((Ho, Wo, 3), np.uint8)
        canvas[:Hv] = fr
        img = canvas[:Hv]
        lay = img.copy()
        ri = rep_of[t]
        # midfoot line
        dash_col = (220, 220, 220)
        for yy in range(int(Hv * 0.12), Hv, int(18 * U)):
            cv2.line(lay, (int(mid_x), yy), (int(mid_x), yy + int(9 * U)), dash_col, max(1, int(2 * U)))
        put(lay, "midfoot" + ("" if c.mid_conf >= 0.85 else " (est.)"), (int(mid_x) + int(6 * U), Hv - int(10 * U)), 0.5 * U, WHITE, 1)
        # ghost
        if gmap[t] >= 0:
            gi = gmap[t]
            for seg, (a, b) in SEGMENTS.items():
                if seg == "foot":
                    continue
                pa = sP[a][gi] + goff[t] * k; pb = sP[b][gi] + goff[t] * k
                cv2.line(lay, tuple(pa.astype(int)), tuple(pb.astype(int)), WHITE, max(2, int(3 * U)), cv2.LINE_AA)
            cv2.circle(lay, tuple((bar[gi] + goff[t] * k).astype(int)), int(7 * U), WHITE, max(1, int(2 * U)), cv2.LINE_AA)
        img[:] = cv2.addWeighted(lay, 0.6, img, 0.4, 0)
        # back outline (lumbar zone)
        ol = outline[t]
        if np.all(np.isfinite(ol)):
            col = STATUS_COL[segst["back"][t]]
            cv2.polylines(img, [ol.astype(np.int32)], False, col, max(2, int(3 * U)), cv2.LINE_AA)
        # bar path: previous reps faint, current rep strobing orange dots
        if ri >= 0:
            r = c.reps[ri]
            for pr in c.reps[:ri]:
                for q in range(pr["a0"], pr["b1"] + 1, 3):
                    cv2.circle(img, tuple(bar[q].astype(int)), max(1, int(2 * U)), (60, 110, 170), -1, cv2.LINE_AA)
            s0 = max(0, r["a0"] - int(0.4 * c.fps))
            for q in range(s0, t + 1, 2):
                ph = 0.5 + 0.5 * math.cos(2 * math.pi * (t - q) / 10.0)
                col = tuple(int(v * (0.35 + 0.65 * ph)) for v in ORANGE)
                cv2.circle(img, tuple(bar[q].astype(int)), max(2, int((2.5 + 2 * ph) * U)), col, -1, cv2.LINE_AA)
        # skeleton
        th = max(3, int(6 * U))
        for seg, (a, b) in SEGMENTS.items():
            cf = min(c.C[a][t], c.C[b][t])
            pa, pb = sP[a][t], sP[b][t]
            col = STATUS_COL[segst[seg][t]] if seg in segst else TEAL
            if cf < 0.5:
                col = GREY
            cv2.line(img, tuple(pa.astype(int)), tuple(pb.astype(int)), col, th, cv2.LINE_AA)
        cv2.line(img, tuple(sP["sh"][t].astype(int)), tuple(sP["ear"][t].astype(int)), TEAL, max(2, th // 2), cv2.LINE_AA)
        labels = [("el", f"{c.elbow[t]:.0f}"), ("kn", f"{c.knee[t]:.0f}"), ("hip", f"{c.hipang[t]:.0f}"), ("sh", f"{c.shoulder[t]:.0f}")]
        for nm, txt in labels:
            p = sP[nm][t].astype(int)
            cv2.circle(img, tuple(p), int(6 * U), WHITE, -1, cv2.LINE_AA)
            cv2.circle(img, tuple(p), int(6 * U), DARK, max(1, int(1.5 * U)), cv2.LINE_AA)
            put(img, txt, (p[0] - c.facing * int(52 * U) - (0 if c.facing > 0 else 0), p[1] + int(5 * U)), 0.55 * U, WHITE, max(1, int(1.5 * U)), bg=DARK)
        # bar
        cv2.circle(img, tuple(bar[t].astype(int)), int(9 * U), ORANGE, -1, cv2.LINE_AA)
        cv2.circle(img, tuple(bar[t].astype(int)), int(9 * U), WHITE, max(1, int(2 * U)), cv2.LINE_AA)
        # HUD
        hud = img[int(8 * U):int(118 * U), int(8 * U):int(330 * U)]
        hud[:] = (hud * 0.35 + np.array(DARK) * 0.65).astype(np.uint8)
        nrep = f"rep {ri + 1}/{len(c.reps)}" if ri >= 0 else f"{len(c.reps)} reps"
        put(img, f"{lname}  {nrep}", (int(16 * U), int(34 * U)), 0.7 * U, WHITE, max(1, int(2 * U)))
        vtxt = f"{abs(c.vy[t]):.2f} m/s " + ("up" if c.vy[t] > 0.05 else ("down" if c.vy[t] < -0.05 else ""))
        put(img, "bar " + vtxt, (int(16 * U), int(64 * U)), 0.62 * U, AMBER, max(1, int(2 * U)))
        put(img, f"knee {c.knee[t]:.0f}  hip {c.hipang[t]:.0f}  elbow {c.elbow[t]:.0f}", (int(16 * U), int(88 * U)), 0.5 * U, WHITE, 1)
        lb = c.lumbar[t] - (_lumbar_base(c, c.reps[ri]) if ri >= 0 else np.nanmedian(c.lumbar[:max(3, int(c.fps * 0.3))]))
        put(img, f"torso {c.lean[t]:+.0f} deg  low back {lb:+.0f} mm", (int(16 * U), int(110 * U)), 0.5 * U, WHITE, 1)
        # rep stamp after each rep
        for r in c.reps:
            if r["b1"] <= t < r["b1"] + int(1.6 * c.fps):
                sc = r["score"]; col = TEAL if sc >= 85 else (AMBER if sc >= 70 else MAGENTA)
                x1 = Wv - int(10 * U); x0 = x1 - int(200 * U)
                cv2.rectangle(img, (x0, int(10 * U)), (x1, int(80 * U)), col, -1)
                put(img, f"REP {r['n']}  {sc}" + ("" if r["score_reliable"] else "*"), (x0 + int(12 * U), int(56 * U)), 1.0 * U, DARK, max(2, int(3 * U)))
                worst = sorted([e for e in r["checks"] if e["points_lost"] > 0], key=lambda e: -e["points_lost"])
                if worst:
                    put(img, worst[0]["label"], (x0, int(102 * U)), 0.5 * U, WHITE, 1, bg=DARK)
        if ri >= 0 and gmap[t] >= 0:
            put(img, f"ghost = rep {c.best_rep} (best)", (int(16 * U), Hv - int(40 * U)), 0.5 * U, WHITE, 1, bg=DARK)
        # chart strip
        st = canvas[Hv:]
        st[:] = (34, 28, 26)
        cv2.line(st, (0, 0), (Wo, 0), (90, 90, 90), 1)
        put(canvas, "bar height", (int(10 * U), Hv + int(18 * U)), 0.45 * U, TEAL, 1)
        put(canvas, f"bar speed (0-{vmax:.1f} m/s)", (int(110 * U), Hv + int(18 * U)), 0.45 * U, AMBER, 1)
        put(canvas, f"{abs(c.vy[t]):.2f} m/s", (Wo - int(110 * U), Hv + int(18 * U)), 0.5 * U, AMBER, 1)
        for r in c.reps:
            if r["a0"] <= t:
                xa, xb = xs[r["a0"]], xs[min(t, r["b1"])]
                ov = canvas[y0s:y1s, xa:xb + 1]
                ov[:] = (ov * 0.7 + np.array((70, 60, 40)) * 0.3).astype(np.uint8)
        if t > 0:
            ptsh = np.stack([xs[:t + 1], yh[:t + 1]], 1).astype(np.int32)
            ptsv = np.stack([xs[:t + 1], yv[:t + 1]], 1).astype(np.int32)
            cv2.polylines(canvas, [ptsv], False, AMBER, max(1, int(1.5 * U)), cv2.LINE_AA)
            cv2.polylines(canvas, [ptsh], False, TEAL, max(2, int(2 * U)), cv2.LINE_AA)
        for r in c.reps:
            if r["b1"] <= t:
                sc = r["score"]; col = TEAL if sc >= 85 else (AMBER if sc >= 70 else MAGENTA)
                xm = xs[r["turn"]]
                cv2.rectangle(canvas, (xm - int(30 * U), y0s), (xm + int(30 * U), y0s + int(22 * U)), col, -1)
                put(canvas, f"R{r['n']} {sc}", (xm - int(26 * U), y0s + int(16 * U)), 0.5 * U, DARK, max(1, int(2 * U)))
        cv2.line(canvas, (xs[t], Hv + 4), (xs[t], Ho - 2), WHITE, 1)
        if t in grab:
            cv2.imwrite(os.path.join(frames_dir, grab[t]), canvas)
        proc.stdin.write(canvas.tobytes())
        t += 1
    cap.release()
    proc.stdin.close(); proc.wait()
    if proc.returncode != 0:
        log("ffmpeg failed")
    return path, sorted(os.listdir(frames_dir))


# ----------------------------------------------------------------------------- report
def summarize(c, lift):
    chk_def = {ch["id"]: ch for ch in LIFTS[lift]["checks"]}
    strengths, faults, cues, lowconf = [], [], [], []
    for cid, ch in chk_def.items():
        ents = [e for r in c.reps for e in r["checks"] if e["id"] == cid]
        vals = [e["value"] for e in ents if e["status"] != "low_confidence" and e["value"] is not None]
        if not ents:
            continue
        if len(vals) < len(ents) / 2:
            lowconf.append(f"{ch['label']}: not scored (low confidence{'; ' + ents[0]['note'] if ents[0]['note'] else ''})")
            continue
        bad = [e for e in ents if e["status"] in ("warn", "fault")]
        lost = sum(e["points_lost"] for e in ents)
        fmt = {"s": "{:.1f}", "x": "{:.2f}"}.get(ch["unit"], "{:.0f}")
        lo_t, hi_t = fmt.format(min(vals)), fmt.format(max(vals))
        rngtxt = lo_t if lo_t == hi_t else f"{lo_t}-{hi_t}"
        if not bad:
            strengths.append(ch["good_txt"].format(v=float(np.median(vals))) + f" [all reps {rngtxt} {ch['unit']}]")
        else:
            worst_e = max(bad, key=lambda e: e["points_lost"] if not e["info"] else 1)
            reps = ",".join(str(r["n"]) for r in c.reps for e in r["checks"] if e["id"] == cid and e in bad)
            faults.append((lost, ch["bad_txt"].format(v=worst_e["value"]) + f" (rep {reps}; all reps {rngtxt} {ch['unit']})"))
            cues.append((lost, ch["cue"]))
    faults.sort(key=lambda x: -x[0]); cues.sort(key=lambda x: -x[0])
    seen = []; cl = []
    for _, q in cues:
        if q not in seen:
            seen.append(q); cl.append(q)
    return strengths, [f for _, f in faults], cl[:3], lowconf


def chart_png(c, lift, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tt = np.arange(c.T) / c.fps
    fig, ax = plt.subplots(3, 1, figsize=(7.2, 4.6), sharex=False, gridspec_kw=dict(height_ratios=[1.2, 1.2, 1]))
    ax[0].plot(tt, c.barY - np.min(c.barY), color="#00b4b4", lw=1.6)
    ax[0].set_ylabel("bar height cm", fontsize=8)
    ax[1].plot(tt, c.vy, color="#ffb000", lw=1.3); ax[1].axhline(0, color="#999", lw=0.6)
    ax[1].set_ylabel("bar speed m/s", fontsize=8)
    for r in c.reps:
        for a in ax[:2]:
            a.axvspan(r["t_start"], r["t_end"], color="#00b4b4", alpha=0.08)
        ax[0].text(tt[r["turn"]], np.ptp(c.barY) * 1.02, f"R{r['n']}", ha="center", fontsize=7)
        ax[1].plot(tt[r["peak_v_idx"]], r["peak_v"], "o", color="#ff00c8", ms=4)
        ax[1].text(tt[r["peak_v_idx"]], r["peak_v"] + 0.05, f"{r['peak_v']:.2f}", ha="center", fontsize=7)
    ax[1].set_xlabel("time (s)", fontsize=8)
    if c.reps:
        sc = [r["score"] for r in c.reps]
        cols = ["#00b4b4" if s >= 85 else ("#ffb000" if s >= 70 else "#ff00c8") for s in sc]
        ax[2].bar([f"Rep {r['n']}" for r in c.reps], sc, color=cols)
        for i, s in enumerate(sc):
            ax[2].text(i, s + 1, str(s), ha="center", fontsize=8)
        ax[2].set_ylim(0, 110)
    ax[2].set_ylabel("score", fontsize=8)
    for a in ax:
        a.tick_params(labelsize=7); a.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(path, dpi=170); plt.close(fig)


def write_pdf(c, lift, res, out_dir, frames):
    from reportlab.lib.pagesizes import letter
    from reportlab.lib import colors
    from reportlab.lib.units import inch
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
    path = os.path.join(out_dir, "report.pdf")
    ss = getSampleStyleSheet()
    sm = ParagraphStyle("sm", parent=ss["BodyText"], fontSize=8.2, leading=10.2)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12, spaceBefore=6, spaceAfter=3)
    doc = SimpleDocTemplate(path, pagesize=letter, leftMargin=0.55 * inch, rightMargin=0.55 * inch, topMargin=0.5 * inch, bottomMargin=0.5 * inch)
    E = []
    teal, amber, mag = colors.HexColor("#00a0a0"), colors.HexColor("#f0a000"), colors.HexColor("#e000b0")
    scores = [r["score"] for r in c.reps]
    E.append(Paragraph(f"Form check: {LIFTS[lift]['name']}", ss["Title"]))
    meta = (f"<b>Video</b> {os.path.basename(res['input'])} ({c.T / c.fps:.1f} s, {c.fps:.0f} fps, {c.W}x{c.H}) &nbsp; "
            f"<b>Reps</b> {len(c.reps)} &nbsp; <b>Scores</b> {', '.join(map(str, scores)) or '-'} &nbsp; "
            f"<b>Average</b> {np.mean(scores):.0f}" if scores else f"<b>Video</b> {os.path.basename(res['input'])}: no reps found")
    E.append(Paragraph(meta, sm))
    E.append(Paragraph(f"<b>Lift</b> {res['lift']['detected_as']} ({res['lift']['how']})"
                       + (f"; <b>variant</b>: {res['lift']['variant_note']}" if res['lift'].get('variant_note') else ""), sm))
    E.append(Paragraph(f"<b>View</b> {c.view} (filmed from the lifter's {c.side} side, facing {'right' if c.facing > 0 else 'left'}). "
                       f"<b>Calibration</b>: {res['calibration']['description']} ({c.s:.2f} px/cm, confidence {res['calibration']['confidence']}). "
                       f"<b>Bar</b>: {c.bar_method}. <b>Midfoot</b>: {c.mid_method}.", sm))
    E.append(Spacer(1, 4))
    hdr = ["Rep", "Score", "Travel cm", "Peak m/s", "Mean m/s", "Speed loss", "Up s", "Down s", "Knee min", "Elbow max", "Torso lean"]
    rows = [hdr]
    v1 = c.reps[0]["peak_v"] if c.reps else 1
    for r in c.reps:
        a = r["angles"]
        rows.append([r["n"], f"{r['score']}" + ("" if r["score_reliable"] else "*"), f"{r['travel_cm']:.0f}", f"{r['peak_v']:.2f}", f"{r['mean_v']:.2f}",
                     f"{(v1 - r['peak_v']) / v1 * 100:+.0f}%" if r["n"] > 1 else "-", f"{r['concentric_s']:.1f}", f"{r['eccentric_s']:.1f}",
                     f"{min(a['knee_min'], a['dip_knee_min']):.0f}", f"{a['elbow_max']:.0f}", f"{a['torso_lean_min']:+.0f}/{a['torso_lean_max']:+.0f}"])
    t = Table(rows, repeatRows=1)
    sty = [("FONT", (0, 0), (-1, -1), "Helvetica", 7.8), ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 7.8),
           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e2430")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
           ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#bbbbbb")), ("ALIGN", (0, 0), (-1, -1), "CENTER")]
    for i, r in enumerate(c.reps, 1):
        sty.append(("BACKGROUND", (1, i), (1, i), teal if r["score"] >= 85 else (amber if r["score"] >= 70 else mag)))
    t.setStyle(TableStyle(sty)); E.append(t)
    if any(not r["score_reliable"] for r in c.reps):
        E.append(Paragraph("* partial score: fewer than 60% of the checks could be measured from this camera angle.", sm))
    E.append(Spacer(1, 5))
    cp = os.path.join(out_dir, "frames", "chart.png"); chart_png(c, lift, cp)
    best = getattr(c, "best_rep", c.reps[0]["n"] if c.reps else None)
    fimg = None
    if best is not None:
        cand = [f for f in frames if f.startswith(f"rep{best}_") and ("top" in f or "bottom" in f)]
        if cand:
            fimg = os.path.join(out_dir, "frames", cand[0])
    if fimg:
        im = cv2.imread(fimg); h, w = im.shape[:2]
        iw = 2.55 * inch; ih = iw * h / w
        if ih > 4.6 * inch:
            ih = 4.6 * inch; iw = ih * w / h
        tb = Table([[Image(cp, width=4.5 * inch, height=4.5 * inch * 4.6 / 7.2), Image(fimg, width=iw, height=ih)]], colWidths=[4.6 * inch, 2.8 * inch])
        tb.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")])); E.append(tb)
    else:
        E.append(Image(cp, width=6.5 * inch, height=6.5 * inch * 4.6 / 7.2))
    E.append(Paragraph(f"Velocity: peak bar speed {', '.join(f'{r['peak_v']:.2f}' for r in c.reps)} m/s"
                       + (f"; rep {len(c.reps)} is {res['set']['velocity_loss_pct']:.0f}% slower than rep 1." if len(c.reps) > 1 else "."), sm))
    if c.calib_notes:
        E.append(Paragraph("Calibration notes: " + "; ".join(c.calib_notes), sm))
    E.append(PageBreak())
    E.append(Paragraph("Rep-by-rep checks", h2))
    rows = [["Check", "Ideal"] + [f"Rep {r['n']}" for r in c.reps]]
    sty = [("FONT", (0, 0), (-1, -1), "Helvetica", 7.6), ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 7.6),
           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e2430")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
           ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#bbbbbb")), ("ALIGN", (2, 0), (-1, -1), "CENTER")]
    for i, ch in enumerate(LIFTS[lift]["checks"], 1):
        g = ch["good"]
        ideal = (f"{g[0]}-{g[1]}" if g[0] is not None and g[1] is not None else (f">= {g[0]}" if g[0] is not None else f"<= {g[1]}")) + f" {ch['unit']}"
        row = [ch["label"] + (" (info)" if ch.get("info") else ""), ideal]
        for j, r in enumerate(c.reps):
            e = next(x for x in r["checks"] if x["id"] == ch["id"])
            if e["status"] == "low_confidence":
                row.append("n/a (low conf.)")
                sty.append(("TEXTCOLOR", (2 + j, i), (2 + j, i), colors.grey))
            else:
                v = e["value"]
                vs = f"{v:.2f}" if ch["unit"] == "x" else (f"{v:.1f}" if ch["unit"] in ("s", "cm") else f"{v:.0f}")
                row.append(vs + (f"  -{e['points_lost']:.0f}" if e["points_lost"] >= 0.5 else "") + ("*" if "approx" in e["note"] else ""))
                col = {"good": colors.HexColor("#d9f5f2"), "warn": colors.HexColor("#ffefc7"), "fault": colors.HexColor("#ffd3f3")}[e["status"]]
                sty.append(("BACKGROUND", (2 + j, i), (2 + j, i), col))
        rows.append(row)
    rows.append(["Score", ""] + [str(r["score"]) for r in c.reps])
    sty.append(("FONT", (0, len(rows) - 1), (-1, len(rows) - 1), "Helvetica-Bold", 8))
    t = Table(rows, repeatRows=1); t.setStyle(TableStyle(sty)); E.append(t)
    E.append(Paragraph("Cells show the measured value and points lost (-n). * = approximate (medium confidence). Teal = good, amber = minor, magenta = fault.", sm))
    st, fa, cu, lc = res["strengths"], res["faults"], res["cues"], res["low_confidence"]
    E.append(Paragraph("Strengths", h2))
    for s in st or ["-"]:
        E.append(Paragraph("&bull; " + s, sm))
    E.append(Paragraph("Faults", h2))
    for s in fa or ["None that cost points."]:
        E.append(Paragraph("&bull; " + s, sm))
    E.append(Paragraph("Top cues", h2))
    for s in cu or ["Keep doing what you're doing."]:
        E.append(Paragraph("&bull; " + s, sm))
    E.append(Paragraph("Confidence and limits", h2))
    for s in lc + res["warnings"]:
        E.append(Paragraph("&bull; " + s, sm))
    E.append(Paragraph("&bull; Single-camera 2D estimate from MediaPipe Pose (heavy). Angles are projected onto the image plane; "
                       "cm and m/s depend on calibration. Coaching feedback only, not medical advice.", sm))
    doc.build(E)
    return path


def write_summary(c, lift, res, out_dir):
    L = []
    sc = [r["score"] for r in c.reps]
    L.append(f"# Form check: {LIFTS[lift]['name']}\n")
    if not c.reps:
        L.append("No complete reps were found. Check that the whole body and bar are in frame (side view).\n")
    else:
        part = any(not r["score_reliable"] for r in c.reps)
        L.append(f"**{len(c.reps)} reps**, scores {', '.join(str(r['score']) + ('' if r['score_reliable'] else '*') for r in c.reps)} (average {np.mean(sc):.0f}/100). Best rep: {getattr(c, 'best_rep', 1)}."
                 + (" \\* = partial score: most checks could not be measured from this camera angle." if part else "") + "\n")
        L.append(f"- Lift: {res['lift']['detected_as']} ({res['lift']['how']})" + (f". {res['lift']['variant_note'].capitalize()}." if res['lift'].get('variant_note') else ""))
        L.append(f"- Camera: {c.view} view, {c.side} side toward camera. Calibration: {res['calibration']['description']} (confidence {res['calibration']['confidence']}).")
        L.append("- Peak bar speed by rep: " + ", ".join(f"{r['peak_v']:.2f}" for r in c.reps) + " m/s"
                 + (f" ({res['set']['velocity_loss_pct']:.0f}% drop from rep 1 to the last rep)." if len(c.reps) > 1 else "."))
        L.append("- Bar travel: " + ", ".join(f"{r['travel_cm']:.0f}" for r in c.reps) + " cm; up/down time: "
                 + ", ".join(f"{r['concentric_s']:.1f}/{r['eccentric_s']:.1f}s" for r in c.reps) + ".\n")
        L.append("## Rep by rep\n")
        L.append("| Rep | Score | Points lost on |\n|---|---|---|")
        for r in c.reps:
            lost = [f"{e['label']} ({e['value']:.1f} {e['unit']}, -{e['points_lost']:.0f})" for e in r["checks"] if e["points_lost"] >= 0.5]
            L.append(f"| {r['n']} | {r['score']} | {'; '.join(lost) or 'nothing'} |")
        L.append("\n## Strengths\n" + "\n".join("- " + s for s in res["strengths"] or ["-"]))
        L.append("\n## Faults\n" + "\n".join("- " + s for s in res["faults"] or ["None that cost points."]))
        L.append("\n## Cues for next set\n" + "\n".join("- " + s for s in res["cues"] or ["Keep it up."]))
    if res["low_confidence"] or res["warnings"]:
        L.append("\n## Confidence notes\n" + "\n".join("- " + s for s in res["low_confidence"] + res["warnings"]))
    L.append("\n_Video-based estimate (MediaPipe Pose heavy, 2D). Coaching feedback, not medical advice._\n")
    p = os.path.join(out_dir, "summary.md")
    open(p, "w").write("\n".join(L))
    return p


def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 3)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Lifting form analysis from video (side view).")
    ap.add_argument("video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lift", default="auto")
    ap.add_argument("--height-cm", type=float, default=None)
    ap.add_argument("--plate-diameter-cm", type=float, default=45.0)
    ap.add_argument("--no-plate", action="store_true", help="skip plate detection")
    ap.add_argument("--no-variant", action="store_true", help="do not auto-switch press <-> push press")
    ap.add_argument("--no-video", action="store_true", help="skip overlay.mp4 (faster)")
    ap.add_argument("--skip-reps", default="", help="comma list of detected rep numbers to ignore, e.g. 3 (walking around between sets)")
    args = ap.parse_args()
    lift_arg = ALIASES.get(args.lift.lower(), args.lift.lower())
    if lift_arg != "auto" and lift_arg not in LIFTS:
        sys.exit(f"Unknown lift {args.lift}. Use auto or one of: {', '.join(LIFTS)}")
    os.makedirs(args.out, exist_ok=True)
    d = pose_pass(args.video, os.path.join(args.out, "pose_cache.npz"))
    c = build_series(d, args)
    warnings = []
    feats = {}
    if lift_arg == "auto":
        lift, lconf, feats = classify_lift(c)
        how = f"auto-detected, confidence {lconf:.1f}"
        if lconf < 0.5:
            warnings.append("Lift type was hard to recognise - rerun with --lift to be sure.")
    else:
        lift, how = lift_arg, "given with --lift"
    c.s, c.s_method, c.s_desc, c.s_conf, c.calib_notes = calibrate(c, lift, args)
    c.Hscale = 1.0
    c.mid_x, c.mid_method, c.mid_conf = midfoot(c)
    bar_track(c, lift, args.video)
    to_cm(c)
    c.reps = find_reps(c, lift)
    for r in c.reps:
        rep_basic(c, r)
    lift2, vnote = detect_variant(c, lift, args)
    if lift2 != lift:
        lift = lift2
        c.reps = find_reps(c, lift)
        for r in c.reps:
            rep_basic(c, r)
    if args.skip_reps:
        drop = {int(x) for x in args.skip_reps.split(",") if x.strip().isdigit()}
        c.reps = [r for r in c.reps if r["n"] not in drop]
        for k, r in enumerate(c.reps):
            r["n"] = k + 1
        warnings.append(f"Ignored detected rep(s) {sorted(drop)} as requested (--skip-reps); remaining reps renumbered.")
    # implausible bar speeds = tracking glitches
    if c.reps:
        pv = np.array([r["peak_v"] for r in c.reps])
        for i, r in enumerate(c.reps):
            others = float(np.median(np.delete(pv, i))) if len(pv) > 1 else r["peak_v"]
            if r["peak_v"] > 2.5 or (len(pv) > 2 and r["peak_v"] > 1.8 * others):
                r["speed_glitch"] = True
                warnings.append(f"Rep {r['n']}: bar speed reading ({r['peak_v']:.2f} m/s) looks like a tracking glitch; treat its speed numbers as unreliable.")
    score_reps(c, lift)
    if c.view == "front/back":
        warnings.append(f"Camera looks {c.view} (shoulder width {c.view_ratio:.2f}x trunk length). Side-view checks (angles, bar vs midfoot, low back) can't be measured from this angle and were not scored; film from the side for full scoring.")
    elif c.view == "oblique":
        warnings.append(f"Camera is at an angle (shoulder width {c.view_ratio:.2f}x trunk length). Angles and horizontal distances are distorted, so they are marked approximate; film square from the side for best accuracy.")
    unrel = [r["n"] for r in c.reps if not r["score_reliable"]]
    if unrel:
        warnings.append(f"Scores for rep(s) {unrel} cover only {min(r['score_coverage'] for r in c.reps) * 100:.0f}% of the checks (the rest could not be measured), so treat them as partial, not as perfect form.")
    if c.C["an"].mean() < 0.5 or c.C["heel"].mean() < 0.5:
        warnings.append("Feet/ankles cut off or hidden in much of the clip - midfoot is " + c.mid_method + ".")
    if np.mean(c.detected) < 0.95:
        warnings.append(f"Pose lost in {100 - 100 * np.mean(c.detected):.0f}% of frames (occlusion); those frames were interpolated.")
    incomplete = [r["n"] for r in c.reps if not r["complete"]]
    if incomplete:
        warnings.append(f"Rep(s) {incomplete} look cut off at the clip edge.")
    if not c.reps:
        warnings.append("No complete reps found.")
    for cn in c.calib_notes:
        if "assumed" in cn or "failed" in cn:
            warnings.append(cn)
    strengths, faults, cues, lowconf = summarize(c, lift) if c.reps else ([], [], [], [])
    okv = [r for r in c.reps if not r.get("speed_glitch")]
    vl = (okv[0]["peak_v"] - okv[-1]["peak_v"]) / okv[0]["peak_v"] * 100 if len(okv) > 1 and okv[0]["peak_v"] > 0 else 0.0
    res = dict(
        tool="formcheck.py", version=VERSION, input=os.path.abspath(args.video),
        video=dict(fps=c.fps, frames=c.T, width=c.W, height=c.H, duration_s=c.T / c.fps, pose_detected_frac=float(np.mean(c.detected))),
        lift=dict(requested=args.lift, detected_as=LIFTS[lift]["name"], key=lift, how=how, variant_note=vnote, features=feats),
        camera=dict(view=c.view, view_ratio=c.view_ratio, near_side=c.side, facing="right" if c.facing > 0 else "left"),
        calibration=dict(method=c.s_method, description=c.s_desc, px_per_cm=c.s, confidence=round(c.s_conf, 2), notes=c.calib_notes,
                         segment_px=c.seg_px),
        bar=dict(method=c.bar_method), midfoot=dict(method=c.mid_method, confidence=c.mid_conf),
        set=dict(reps=len(c.reps), scores=[r["score"] for r in c.reps], average_score=float(np.mean([r["score"] for r in c.reps])) if c.reps else None,
                 peak_velocity_mps=[r["peak_v"] for r in c.reps], velocity_loss_pct=vl),
        reps=[{k: v for k, v in r.items()} for r in c.reps],
        strengths=strengths, faults=faults, cues=cues, low_confidence=lowconf, warnings=warnings)
    ov, frames = (None, [])
    if not args.no_video:
        ov, frames = render(c, lift, args.video, args.out)
    else:
        os.makedirs(os.path.join(args.out, "frames"), exist_ok=True)
    res["best_rep"] = getattr(c, "best_rep", 1 if c.reps else None)
    res["outputs"] = dict(overlay=ov, frames=[os.path.join(args.out, "frames", f) for f in frames])
    pdf = write_pdf(c, lift, res, args.out, frames)
    md = write_summary(c, lift, res, args.out)
    res["outputs"].update(report=pdf, summary=md, metrics=os.path.join(args.out, "metrics.json"))
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(jsonable(res), f, indent=1)
    print(json.dumps(jsonable(dict(lift=res["lift"]["detected_as"], reps=len(c.reps), scores=res["set"]["scores"],
                                   peak_v=res["set"]["peak_velocity_mps"], outputs=res["outputs"])), indent=1))


if __name__ == "__main__":
    main()
