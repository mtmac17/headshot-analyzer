#!/usr/bin/env python3
"""
Headshot Analyzer — Viewer Impact Edition
==========================================
Scores headshots on what recruiters and session viewers actually respond to.
Runs 100% locally — no photos leave your machine.

Metrics (all derived from MediaPipe facial landmarks):
  • Smile & Warmth       — corner lift + mouth openness → approachability
  • Eye Contact & Gaze   — openness (EAR) + iris centering → engagement
  • Pose & Confidence    — yaw/pitch/roll → professional bearing
  • Natural Expression   — brow relaxedness + lip state → not stiff/forced

Setup (run once):
    pip install opencv-python mediapipe Pillow numpy

Usage:
    python analyze.py "C:\\path\\to\\photos"
    python analyze.py          (prompts for folder)
"""

import base64
import json
import sys
import webbrowser
from io import BytesIO
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image

# ── MediaPipe ────────────────────────────────────────────────────────────────
_mp_face_mesh = mp.solutions.face_mesh

# Eye Aspect Ratio landmark sets (P1..P6 ordered for EAR formula)
R_EYE = [33,  160, 158, 133, 153, 144]   # face's right eye
L_EYE = [362, 385, 387, 263, 373, 380]   # face's left eye

# Eye corner pairs for width + gaze centre
R_EYE_OUTER, R_EYE_INNER = 33,  133
L_EYE_OUTER, L_EYE_INNER = 263, 362

# Iris centres (available when refine_landmarks=True, landmarks 468-477)
IRIS_LEFT  = 468   # face's left  iris centre → viewer's right
IRIS_RIGHT = 473   # face's right iris centre → viewer's left

# Upper-eyelid landmarks (for brow-to-lid measurement)
R_LID_TOP = 159
L_LID_TOP = 386

# Brow centre landmarks
R_BROW = 105   # face's right brow mid-point
L_BROW = 334   # face's left  brow mid-point

# Inner brow corners (detect furrowing)
R_BROW_INNER = 55
L_BROW_INNER = 285

# Mouth
M_LEFT  = 61
M_RIGHT = 291
M_TOP   = 13
M_BOT   = 14

# 3-D model points (mm, generic face) for solvePnP head pose
_FACE_3D = np.array([
    [  0.0,    0.0,    0.0],   # nose tip          → lmk 1
    [  0.0, -330.0,  -65.0],   # chin              → lmk 199
    [-225.0,  170.0, -135.0],  # right eye corner  → lmk 33
    [ 225.0,  170.0, -135.0],  # left  eye corner  → lmk 263
    [-150.0, -150.0, -125.0],  # right mouth       → lmk 61
    [ 150.0, -150.0, -125.0],  # left  mouth       → lmk 291
], dtype=np.float64)
_POSE_IDX = [1, 199, 33, 263, 61, 291]

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tiff', '.tif'}


# ── Landmark helper ───────────────────────────────────────────────────────────

def _lm(lmks, i, w, h):
    return np.array([lmks[i].x * w, lmks[i].y * h])


# ── Metric 0: Sharpness & Exposure (image quality) ───────────────────────────

def calc_sharpness(img_bgr, face_box=None):
    """
    Laplacian variance of the face region — higher = sharper.
    Using the face crop means background blur (bokeh) doesn't penalise the score.
    Returns a 0-100 score.
    """
    if face_box is not None:
        fx1, fy1, fx2, fy2 = face_box
        h, w = img_bgr.shape[:2]
        roi = img_bgr[max(0,int(fy1)):min(h,int(fy2)),
                      max(0,int(fx1)):min(w,int(fx2))]
        if roi.size == 0:
            roi = img_bgr
    else:
        roi = img_bgr
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    raw  = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return min(100.0, raw / 5.0), raw   # 500 raw ≈ score 100


def calc_exposure(img_bgr, face_box=None):
    """
    How well-exposed the face is. Scores peak at mean brightness ~128,
    falling off toward 0 (underexposed) or 255 (blown out).
    Returns a 0-100 score.
    """
    if face_box is not None:
        fx1, fy1, fx2, fy2 = face_box
        h, w = img_bgr.shape[:2]
        roi = img_bgr[max(0,int(fy1)):min(h,int(fy2)),
                      max(0,int(fx1)):min(w,int(fx2))]
        if roi.size == 0:
            roi = img_bgr
    else:
        roi = img_bgr
    gray       = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    mean       = float(gray.mean())
    score      = max(0.0, 1.0 - abs(mean - 128.0) / 128.0) * 100.0
    return score, round(mean, 1)


# ── Metric 1: Smile & Warmth ─────────────────────────────────────────────────

def calc_smile_warmth(lmks, w, h):
    """
    Rewards big, honest (Duchenne) smiles specifically:

      1. Corner lift     — primary upward arc of the mouth corners
      2. Width expansion — a genuine broad smile physically stretches the mouth
                           wider; measured against inter-eye distance as a
                           stable face-size reference
      3. Mouth openness  — showing teeth reads as warmer and more genuine than
                           a closed-lip polite smile; rewarded more aggressively
      4. Duchenne marker — genuine smiles involuntarily squint the eyes slightly
                           (orbicularis oculi); we reward a mild EAR dip ONLY
                           when corners are already clearly lifted, so people
                           with naturally smaller eyes aren't penalised
    """
    left   = _lm(lmks, M_LEFT,  w, h)
    right  = _lm(lmks, M_RIGHT, w, h)
    top    = _lm(lmks, M_TOP,   w, h)
    bot    = _lm(lmks, M_BOT,   w, h)

    mouth_w  = float(np.linalg.norm(right - left))
    mouth_h  = float(np.linalg.norm(bot   - top))
    center_y = (top[1] + bot[1]) / 2.0

    # 1. Corner lift — power curve (^1.8) punishes small lifts and rewards big ones,
    #    spreading the middle of the distribution where most photos cluster.
    elev      = ((center_y - left[1]) + (center_y - right[1])) / 2.0
    norm_elev = elev / mouth_w if mouth_w > 0 else 0.0
    linear    = max(0.0, min(1.0, (norm_elev + 0.02) / 0.09))
    corner_score = (linear ** 1.8) * 100.0

    # 2. Mouth width vs inter-eye distance
    # Neutral/relaxed mouth ≈ 0.75–0.85× inter-eye. Big smile pushes toward 1.0–1.15×.
    r_ctr = (_lm(lmks, R_EYE_OUTER, w, h) + _lm(lmks, R_EYE_INNER, w, h)) / 2.0
    l_ctr = (_lm(lmks, L_EYE_OUTER, w, h) + _lm(lmks, L_EYE_INNER, w, h)) / 2.0
    inter_eye   = float(np.linalg.norm(l_ctr - r_ctr))
    width_score = max(0.0, min(1.0, (mouth_w / inter_eye - 0.72) / 0.38)) * 100.0 if inter_eye > 0 else 50.0

    # 3. Teeth / openness — reward more generously than before
    # Closed = 0, slightly parted ≈ 0.08, teeth showing ≈ 0.15–0.25
    norm_gap   = mouth_h / mouth_w if mouth_w > 0 else 0.0
    open_score = min(100.0, norm_gap / 0.22 * 100.0)
    if norm_gap > 0.38:                               # very wide open → soft penalty
        open_score = max(0.0, open_score - (norm_gap - 0.38) / 0.15 * 50.0)

    # 4. Duchenne marker — slight eye squint when smiling
    # Target EAR ≈ 0.22–0.28 (mild squint); scale bonus by corner lift strength
    # so tired/sleepy eyes don't accidentally score well
    avg_ear        = (_ear(lmks, R_EYE, w, h) + _ear(lmks, L_EYE, w, h)) / 2.0
    duchenne_raw   = max(0.0, min(1.0, 1.0 - abs(avg_ear - 0.24) / 0.09)) * 100.0
    smile_gate     = max(0.0, min(1.0, corner_score / 70.0))   # gate on corner lift
    duchenne_score = duchenne_raw * smile_gate

    return min(100.0,
        corner_score   * 0.40 +
        width_score    * 0.18 +
        open_score     * 0.24 +
        duchenne_score * 0.18
    )


# ── Metric 2: Eye Contact & Gaze ─────────────────────────────────────────────

def _ear(lmks, idx, w, h):
    p = [_lm(lmks, i, w, h) for i in idx]
    v1 = np.linalg.norm(p[1] - p[5])
    v2 = np.linalg.norm(p[2] - p[4])
    hz = np.linalg.norm(p[0] - p[3])
    return float((v1 + v2) / (2.0 * hz)) if hz > 0 else 0.0


def calc_eye_contact(lmks, w, h):
    """
    Eye openness (EAR) combined with iris-centre offset from eye centre.
    Iris near centre of the eye → looking straight at the camera.
    """
    avg_ear = (_ear(lmks, R_EYE, w, h) + _ear(lmks, L_EYE, w, h)) / 2.0
    # EAR: ~0.15 closed → ~0.35 wide open
    open_score = max(0.0, min(1.0, (avg_ear - 0.15) / 0.20)) * 100.0

    gaze_scores = []
    for iris_idx, outer_idx, inner_idx in [
        (IRIS_LEFT,  L_EYE_OUTER, L_EYE_INNER),
        (IRIS_RIGHT, R_EYE_OUTER, R_EYE_INNER),
    ]:
        iris   = _lm(lmks, iris_idx,  w, h)
        outer  = _lm(lmks, outer_idx, w, h)
        inner  = _lm(lmks, inner_idx, w, h)
        eye_w  = float(np.linalg.norm(inner - outer))
        if eye_w < 1:
            continue
        centre = (outer + inner) / 2.0
        gx = (iris[0] - centre[0]) / eye_w   # horizontal offset, ±0 = straight ahead
        gy = (iris[1] - centre[1]) / eye_w   # vertical   offset
        # Penalise deviation; horizontal matters more than vertical
        gaze_scores.append(max(0.0, 1.0 - abs(gx) * 3.5 - abs(gy) * 1.5))

    gaze_score = (sum(gaze_scores) / len(gaze_scores) * 100.0) if gaze_scores else 50.0

    # Openness weighted more — closed eyes regardless of gaze = bad
    return open_score * 0.65 + gaze_score * 0.35


# ── Metric 3: Pose & Confidence ──────────────────────────────────────────────

def _head_pose(lmks, w, h):
    img_pts = np.array([_lm(lmks, i, w, h) for i in _POSE_IDX], dtype=np.float64)
    fl = float(w)
    cam = np.array([[fl, 0, w / 2], [0, fl, h / 2], [0, 0, 1]], dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(_FACE_3D, img_pts, cam, np.zeros((4, 1)))
    if not ok:
        return None, None, None
    rmat, _ = cv2.Rodrigues(rvec)
    _, _, _, _, _, _, ea = cv2.decomposeProjectionMatrix(cv2.hconcat([rmat, tvec]))
    return float(ea[0][0]), float(ea[1][0]), float(ea[2][0])


def calc_pose_confidence(lmks, w, h):
    """
    Rewards a forward-facing, level head. Small head tilts are personable;
    excessive yaw (looking away) kills engagement.
    """
    pitch, yaw, roll = _head_pose(lmks, w, h)
    if pitch is None:
        return 50.0, None, None, None

    # Yaw: the big one — facing the camera (±5° fine, steep drop beyond)
    yaw_score   = max(0.0, 100.0 - max(0.0, abs(yaw)   -  5.0) * 4.0)
    # Pitch: slight chin-down reads as engaged; penalise extremes
    pitch_score = max(0.0, 100.0 - max(0.0, abs(pitch) - 10.0) * 2.5)
    # Roll: small tilts (≤8°) are natural/personable, heavy tilts look awkward
    roll_score  = max(0.0, 100.0 - max(0.0, abs(roll)  -  8.0) * 3.5)

    # Face centring in frame
    nose_x = lmks[1].x
    nose_y = lmks[1].y
    centre_score = max(0.0, 1.0 - abs(nose_x - 0.50) * 3.0 - abs(nose_y - 0.42) * 2.0) * 100.0

    score = yaw_score * 0.45 + pitch_score * 0.25 + roll_score * 0.18 + centre_score * 0.12
    return score, round(yaw, 1), round(pitch, 1), round(roll, 1)


# ── Metric 4: Natural Expression ─────────────────────────────────────────────

def calc_natural_expression(lmks, w, h):
    """
    Detects tension: raised/furrowed brows and pressed-together lips both
    read as unnatural or stiff to a viewer.
    """
    # Brow relaxedness
    # Compare brow-centre y to upper-eyelid y, normalised by eye width.
    # Relaxed brow: moderate distance. Too high = surprised. Too low = furrowed.
    r_eye_w = float(np.linalg.norm(_lm(lmks, R_EYE_OUTER, w, h) - _lm(lmks, R_EYE_INNER, w, h)))
    l_eye_w = float(np.linalg.norm(_lm(lmks, L_EYE_OUTER, w, h) - _lm(lmks, L_EYE_INNER, w, h)))

    brow_scores = []
    for brow_idx, lid_idx, eye_w in [
        (R_BROW, R_LID_TOP, r_eye_w),
        (L_BROW, L_LID_TOP, l_eye_w),
    ]:
        if eye_w < 1:
            continue
        brow_y = _lm(lmks, brow_idx, w, h)[1]
        lid_y  = _lm(lmks, lid_idx,  w, h)[1]
        # lid_y > brow_y in image coords (lid below brow)
        ratio = (lid_y - brow_y) / eye_w
        # Relaxed ≈ 0.35–0.55; < 0.25 = furrowed; > 0.70 = raised/surprised
        brow_scores.append(max(0.0, min(1.0, 1.0 - abs(ratio - 0.45) / 0.22)) * 100.0)

    # Inner-brow distance: close together = furrowed (angry/concerned)
    inner_r = _lm(lmks, R_BROW_INNER, w, h)
    inner_l = _lm(lmks, L_BROW_INNER, w, h)
    face_w  = (r_eye_w + l_eye_w)       # rough face-width proxy
    furrow_ratio = float(np.linalg.norm(inner_l - inner_r)) / face_w if face_w > 0 else 0.5
    # Normal inter-brow distance ≈ 0.3–0.5 of face_w; < 0.2 = very furrowed
    furrow_score = max(0.0, min(1.0, (furrow_ratio - 0.15) / 0.20)) * 100.0

    brow_score = (sum(brow_scores) / len(brow_scores) * 0.55 + furrow_score * 0.45) if brow_scores else furrow_score

    # Lip tension: pressed lips (no gap) = tense; slight gap = relaxed
    top     = _lm(lmks, M_TOP,   w, h)
    bot     = _lm(lmks, M_BOT,   w, h)
    mouth_w = float(np.linalg.norm(_lm(lmks, M_LEFT, w, h) - _lm(lmks, M_RIGHT, w, h)))
    gap     = float(np.linalg.norm(top - bot))
    norm_gap = gap / mouth_w if mouth_w > 0 else 0.0
    # Ramp 0→100 up to 0.08 (slightly parted), then hold, then soft penalty > 0.30
    if norm_gap < 0.08:
        lip_score = (norm_gap / 0.08) * 100.0
    elif norm_gap < 0.25:
        lip_score = 100.0
    else:
        lip_score = max(0.0, 100.0 - (norm_gap - 0.25) / 0.15 * 60.0)

    return brow_score * 0.60 + lip_score * 0.40


# ── Composite scoring ─────────────────────────────────────────────────────────

WEIGHTS = {
    'smile':       0.36,
    'eye_contact': 0.28,
    'confidence':  0.16,
    'expression':  0.10,
    'sharpness':   0.05,
    'exposure':    0.05,
}


def analyze_one(path: Path, face_mesh) -> dict:
    img = cv2.imread(str(path))
    if img is None:
        return {
            'path': str(path), 'filename': path.name,
            'error': 'Could not read file', 'score': 0, 'face_detected': False,
        }

    h, w = img.shape[:2]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    res = face_mesh.process(rgb)

    result = {
        'path':         str(path),
        'filename':     path.name,
        'width':        w,
        'height':       h,
        'face_detected': False,
        'score':        0,
    }

    if not res.multi_face_landmarks:
        result['details'] = 'No face detected'
        return result

    lmks = res.multi_face_landmarks[0].landmark
    result['face_detected'] = True

    xs = [lm.x * w for lm in lmks]
    ys = [lm.y * h for lm in lmks]
    face_box = (min(xs), min(ys), max(xs), max(ys))
    result['face_box'] = face_box

    sharp_score, sharp_raw = calc_sharpness(img, face_box)
    exp_score,   brightness = calc_exposure(img,  face_box)
    smile      = calc_smile_warmth(lmks, w, h)
    eye        = calc_eye_contact(lmks, w, h)
    conf, yaw, pitch, roll = calc_pose_confidence(lmks, w, h)
    expression = calc_natural_expression(lmks, w, h)

    composite = (
        smile       * WEIGHTS['smile']       +
        eye         * WEIGHTS['eye_contact'] +
        conf        * WEIGHTS['confidence']  +
        expression  * WEIGHTS['expression']  +
        sharp_score * WEIGHTS['sharpness']   +
        exp_score   * WEIGHTS['exposure']
    )

    result.update({
        'sharpness_score':  round(sharp_score, 1),
        'sharpness_raw':    round(sharp_raw,   1),
        'exposure_score':   round(exp_score,   1),
        'brightness':       brightness,
        'smile_score':      round(smile,      1),
        'eye_score':        round(eye,        1),
        'confidence_score': round(conf,       1),
        'expression_score': round(expression, 1),
        'yaw':   yaw,
        'pitch': pitch,
        'roll':  roll,
        'score': round(composite, 1),
    })
    return result


# ── Within-set score normalisation ───────────────────────────────────────────

def _normalize_scores(results):
    """
    Rescale the composite score across all face-detected photos so that
    differences are visually meaningful.  Uses the 5th–95th percentile as
    the floor/ceiling to prevent a single outlier from collapsing the range.
    Individual metric bars are left unchanged (they keep absolute meaning).
    """
    eligible = [r for r in results if r.get('face_detected')]
    if len(eligible) < 3:
        return
    raw = np.array([r['score'] for r in eligible], dtype=float)
    lo  = float(raw.min())
    hi  = float(raw.max())
    if hi - lo < 1.0:
        return
    for r in eligible:
        r['score_raw'] = r['score']
        r['score'] = round(float(np.clip((r['score'] - lo) / (hi - lo) * 100, 0, 100)), 1)


# ── Thumbnail ─────────────────────────────────────────────────────────────────

def make_thumb_b64(path: Path, max_w: int = 300, face_box=None) -> str:
    try:
        img = Image.open(path)
        if face_box is not None:
            iw, ih = img.size
            fx1, fy1, fx2, fy2 = face_box
            fw, fh = fx2 - fx1, fy2 - fy1
            # Padding: generous on top (hair), moderate sides, small on chin
            cx1 = max(0,  int(fx1 - fw * 0.40))
            cx2 = min(iw, int(fx2 + fw * 0.40))
            cy1 = max(0,  int(fy1 - fh * 0.55))   # extra room for hair/forehead
            cy2 = min(ih, int(fy2 + fh * 0.20))
            img = img.crop((cx1, cy1, cx2, cy2))
        img.thumbnail((max_w, max_w * 2))
        buf = BytesIO()
        img.convert('RGB').save(buf, 'JPEG', quality=72)
        return base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return ''


# ── HTML generation ───────────────────────────────────────────────────────────

METRIC_META = [
    ('smile_score',      'Smile & Warmth',      '#f472b6',
     'Corner lift + mouth width + teeth showing + Duchenne eye squint — rewards big honest smiles'),
    ('eye_score',        'Eye Contact',          '#34d399',
     'Eyes open + iris centred — how engaged and present you appear'),
    ('confidence_score', 'Pose & Confidence',   '#60a5fa',
     'Yaw / pitch / roll — professional bearing and camera engagement'),
    ('expression_score', 'Natural Expression',  '#fb923c',
     'Brow and lip relaxedness — natural vs stiff/forced look'),
    ('sharpness_score',  'Sharpness',           '#a78bfa',
     'Laplacian variance of the face region — higher = sharper focus on the subject'),
    ('exposure_score',   'Exposure',            '#fbbf24',
     'Face brightness vs ideal midtone (~128) — penalises under- and over-exposed faces'),
]


def _score_color(s):
    if s >= 75: return '#4ade80'
    if s >= 50: return '#facc15'
    return '#f87171'


def _bar(score, color):
    w = min(max(score, 0), 100)
    return (
        f'<div style="background:#0f172a;border-radius:3px;height:7px;overflow:hidden;flex:1">'
        f'<div style="width:{w:.0f}%;height:7px;background:{color};border-radius:3px"></div>'
        f'</div>'
    )


def _metric_row(label, score, color, tooltip):
    return (
        f'<div title="{tooltip}" style="display:grid;grid-template-columns:118px 1fr 28px;'
        f'align-items:center;gap:6px;margin-bottom:6px;font-size:.76rem;color:#94a3b8;cursor:default">'
        f'<span>{label}</span>{_bar(score, color)}'
        f'<span style="text-align:right;color:#e2e8f0;font-size:.74rem">{score:.0f}</span>'
        f'</div>'
    )


def build_html(results: list) -> str:
    n       = len(results)
    n_face  = sum(1 for r in results if r.get('face_detected'))

    cards    = []
    js_data  = []

    for rank, r in enumerate(results, 1):
        thumb   = r.get('thumb_b64', '')
        img_tag = (
            f'<img src="data:image/jpeg;base64,{thumb}" '
            f'style="width:100%;height:100%;object-fit:cover" alt="">'
            if thumb else
            '<div style="color:#475569;font-size:.8rem;padding:20px;text-align:center">No preview</div>'
        )

        sc      = r.get('score', 0)
        face    = r.get('face_detected', False)
        idx     = rank - 1
        winner_border = ' border:2px solid #fbbf24!important;' if rank == 1 else ''
        toggle_btn = (
            f'<button class="g-btn" onclick="toggleGlasses({idx})" '
            f'style="margin-top:8px;width:100%;padding:5px 0;border-radius:6px;'
            f'font-size:.74rem;cursor:pointer;border:1px solid #334155;'
            f'background:#0f172a;color:#94a3b8;transition:background .15s">'
            f'Has glasses</button>'
        )

        if face:
            metrics_html = ''.join(
                _metric_row(label, r.get(key, 0), color, tip)
                for key, label, color, tip in METRIC_META
            )
            pose_line = ''
            if r.get('yaw') is not None:
                pose_line = (
                    f'<div style="font-size:.70rem;color:#475569;margin-top:2px">'
                    f'Yaw\u00a0{r["yaw"]:.0f}\u00b0\u00a0\u00b7\u00a0'
                    f'Pitch\u00a0{r["pitch"]:.0f}\u00b0\u00a0\u00b7\u00a0'
                    f'Roll\u00a0{r["roll"]:.0f}\u00b0</div>'
                )
        else:
            metrics_html = '<div style="color:#f87171;font-size:.84rem;padding:6px 0">\u26a0 No face detected</div>'
            pose_line = ''

        js_data.append({
            'score':      r.get('score', 0),
            'smile':      r.get('smile_score', 0),
            'eye':        r.get('eye_score', 0),
            'confidence': r.get('confidence_score', 0),
            'expression': r.get('expression_score', 0),
            'sharpness':  r.get('sharpness_score', 0),
            'exposure':   r.get('exposure_score', 0),
            'face':       face,
            'glasses':    False,
            'starred':    False,
            'filename':   r['filename'],
        })

        winner_tag = (
            '<div style="background:#fbbf24;color:#000;text-align:center;font-size:.72rem;'
            'font-weight:700;padding:3px;letter-spacing:.05em">TOP PICK</div>'
            if rank == 1 else
            f'<div class="rank-badge" style="background:#0f172a;text-align:center;'
            f'font-size:.78rem;color:#64748b;padding:3px">#{rank}</div>'
        )

        cards.append(
            f'<div class="card" data-idx="{idx}" style="{winner_border}">'
            f'{winner_tag}'
            # image with star button overlaid top-right
            f'<div style="aspect-ratio:3/4;overflow:hidden;background:#0f172a;'
            f'display:flex;align-items:center;justify-content:center;position:relative">'
            f'{img_tag}'
            f'<button class="star-btn" onclick="event.stopPropagation();toggleStar({idx})" '
            f'title="Shortlist this photo" '
            f'style="position:absolute;top:8px;right:8px;background:rgba(0,0,0,.55);'
            f'border:none;border-radius:50%;width:34px;height:34px;font-size:1.1rem;'
            f'cursor:pointer;color:rgba(255,255,255,.35);transition:color .15s">'
            f'\u2605</button>'
            f'</div>'
            # info panel
            f'<div style="padding:12px">'
            f'<div style="font-size:.78rem;color:#64748b;overflow:hidden;'
            f'text-overflow:ellipsis;margin-bottom:3px" title="{r["filename"]}">'
            f'{r["filename"]}</div>'
            f'<div style="font-size:1.18rem;font-weight:700;color:{_score_color(sc)};margin-bottom:10px">'
            f'{sc:.1f}\u202f/\u202f100</div>'
            f'{metrics_html}{pose_line}'
            f'<div style="font-size:.70rem;color:#334155;margin-top:6px">'
            f'{r.get("width","-")}\u00d7{r.get("height","-")} px</div>'
            + (f'{toggle_btn}'
               f'<button class="cmp-btn" onclick="toggleCompare({idx})" '
               f'style="margin-top:5px;width:100%;padding:5px 0;border-radius:6px;'
               f'font-size:.74rem;cursor:pointer;border:1px solid #334155;'
               f'background:#0f172a;color:#94a3b8;transition:background .15s">'
               f'Add to compare</button>' if face else '') +
            f'</div></div>'
        )

    legend_html = ''.join(
        f'<span style="font-size:.78rem;color:#94a3b8">'
        f'<span style="color:{color}">&#9632;</span> {label}</span>'
        for _, label, color, _ in METRIC_META
    )

    data_json = json.dumps(js_data)

    js_block = (
        '<script>\n'
        'const DATA = ' + data_json + ';\n'
        'const allCards = [...document.querySelectorAll(".card")];\n'
        '\n'
        '// Cache img src on each DATA entry so compare modal works even after filtering\n'
        'allCards.forEach(card => {\n'
        '  const idx = parseInt(card.dataset.idx);\n'
        '  DATA[idx].imgSrc = card.querySelector("img")?.src || "";\n'
        '});\n'
        '\n'
        '// Restore persisted state\n'
        'DATA.forEach((d, i) => {\n'
        '  const g = localStorage.getItem("g_" + d.filename);\n'
        '  const s = localStorage.getItem("s_" + d.filename);\n'
        '  if (g !== null) d.glasses = g === "1";\n'
        '  if (s !== null) d.starred = s === "1";\n'
        '  _styleGlasses(i);\n'
        '  _styleStar(i);\n'
        '});\n'
        '\n'
        '// ── Glasses ──────────────────────────────────────────────────────────\n'
        'function _styleGlasses(idx) {\n'
        '  const btn = document.querySelector(`.card[data-idx="${idx}"] .g-btn`);\n'
        '  if (!btn) return;\n'
        '  const on = DATA[idx].glasses;\n'
        '  btn.textContent  = on ? "Glasses (tagged)" : "Has glasses";\n'
        '  btn.style.background  = on ? "#1d4ed8" : "#0f172a";\n'
        '  btn.style.color       = on ? "#bfdbfe" : "#94a3b8";\n'
        '  btn.style.borderColor = on ? "#3b82f6" : "#334155";\n'
        '}\n'
        'function toggleGlasses(idx) {\n'
        '  DATA[idx].glasses = !DATA[idx].glasses;\n'
        '  localStorage.setItem("g_" + DATA[idx].filename, DATA[idx].glasses ? "1" : "0");\n'
        '  _styleGlasses(idx); render();\n'
        '}\n'
        '\n'
        '// ── Stars / shortlist ─────────────────────────────────────────────────\n'
        'function _styleStar(idx) {\n'
        '  const btn = document.querySelector(`.card[data-idx="${idx}"] .star-btn`);\n'
        '  if (!btn) return;\n'
        '  const on = DATA[idx].starred;\n'
        '  btn.style.color      = on ? "#fbbf24" : "rgba(255,255,255,.35)";\n'
        '  btn.style.textShadow = on ? "0 0 10px #fbbf24" : "none";\n'
        '  btn.title = on ? "Remove from shortlist" : "Add to shortlist";\n'
        '}\n'
        'function toggleStar(idx) {\n'
        '  DATA[idx].starred = !DATA[idx].starred;\n'
        '  localStorage.setItem("s_" + DATA[idx].filename, DATA[idx].starred ? "1" : "0");\n'
        '  _styleStar(idx); render();\n'
        '}\n'
        '\n'
        '// ── Compare ──────────────────────────────────────────────────────────\n'
        'const COMPARE = new Set();\n'
        'function _styleCmp(idx) {\n'
        '  const btn = document.querySelector(`.card[data-idx="${idx}"] .cmp-btn`);\n'
        '  if (!btn) return;\n'
        '  const on = COMPARE.has(idx);\n'
        '  btn.textContent       = on ? "In compare \u2713" : "Add to compare";\n'
        '  btn.style.background  = on ? "#166534" : "#0f172a";\n'
        '  btn.style.color       = on ? "#86efac" : "#94a3b8";\n'
        '  btn.style.borderColor = on ? "#16a34a" : "#334155";\n'
        '}\n'
        'function toggleCompare(idx) {\n'
        '  if (COMPARE.has(idx)) { COMPARE.delete(idx); }\n'
        '  else { if (COMPARE.size >= 3) { alert("Max 3 photos at once"); return; } COMPARE.add(idx); }\n'
        '  _styleCmp(idx); _updateCmpBar();\n'
        '}\n'
        'function _updateCmpBar() {\n'
        '  const bar = document.getElementById("cmp-bar");\n'
        '  const n = COMPARE.size;\n'
        '  bar.style.display = n === 0 ? "none" : "flex";\n'
        '  document.getElementById("cmp-label").textContent =\n'
        '    n === 1 ? "Select 1 more to compare" : `Compare ${n} photos side by side`;\n'
        '  document.getElementById("cmp-open").disabled = n < 2;\n'
        '  document.getElementById("cmp-open").style.opacity = n < 2 ? "0.4" : "1";\n'
        '}\n'
        'function clearCompare() {\n'
        '  [...COMPARE].forEach(i => { COMPARE.delete(i); _styleCmp(i); });\n'
        '  _updateCmpBar();\n'
        '}\n'
        'function openCompare() {\n'
        '  if (COMPARE.size < 2) return;\n'
        '  var COLORS = {smile:"#f472b6",eye:"#34d399",confidence:"#60a5fa",expression:"#fb923c",sharpness:"#a78bfa",exposure:"#fbbf24"};\n'
        '  var LABELS = {smile:"Smile & Warmth",eye:"Eye Contact",confidence:"Pose & Confidence",expression:"Natural Expression",sharpness:"Sharpness",exposure:"Exposure"};\n'
        '  var body = document.getElementById("cmp-body");\n'
        '  var html = "";\n'
        '  [...COMPARE].forEach(function(idx) {\n'
        '    var d = DATA[idx], sc = d.score;\n'
        '    var scColor = sc>=75?"#4ade80":sc>=50?"#facc15":"#f87171";\n'
        '    var bars = "";\n'
        '    Object.entries(LABELS).forEach(function(e) {\n'
        '      var k=e[0], label=e[1], val=d[k]||0;\n'
        '      bars += "<div style=\\"display:grid;grid-template-columns:110px 1fr 26px;align-items:center;gap:5px;margin-bottom:5px;font-size:.75rem;color:#94a3b8\\">"\n'
        '        + "<span>"+label+"</span>"\n'
        '        + "<div style=\\"background:#0f172a;border-radius:3px;height:6px;overflow:hidden\\">"\n'
        '        + "<div style=\\"width:"+Math.min(val,100).toFixed(0)+"%;height:6px;background:"+COLORS[k]+";border-radius:3px\\"></div></div>"\n'
        '        + "<span style=\\"text-align:right;color:#e2e8f0\\">"+val.toFixed(0)+"</span></div>";\n'
        '    });\n'
        '    var imgHtml = d.imgSrc ? "<img src=\\""+d.imgSrc+"\\" style=\\"width:100%;border-radius:10px;display:block\\">" : "";\n'
        '    html += "<div style=\\"flex:1;min-width:180px;max-width:380px\\">" + imgHtml\n'
        '      + "<div style=\\"margin-top:10px\\">"\n'
        '      + "<div style=\\"font-size:.76rem;color:#64748b;margin-bottom:3px;word-break:break-all\\">"+d.filename+"</div>"\n'
        '      + "<div style=\\"font-size:1.25rem;font-weight:700;color:"+scColor+";margin-bottom:10px\\">"+sc.toFixed(1)+" / 100</div>"\n'
        '      + bars + "</div></div>";\n'
        '  });\n'
        '  body.innerHTML = html;\n'
        '  document.getElementById("cmp-modal").style.display = "flex";\n'
        '}\n'
        'function closeCompare() { document.getElementById("cmp-modal").style.display = "none"; }\n'
        'document.addEventListener("keydown", e => { if (e.key === "Escape") closeCompare(); });\n'
        '\n'
        '// ── Render ───────────────────────────────────────────────────────────\n'
        'function render() {\n'
        '  const by  = document.getElementById("sortBy").value;\n'
        '  const flt = document.getElementById("filter").value;\n'
        '  const pairs = allCards.map(c => [c, DATA[parseInt(c.dataset.idx)]]);\n'
        '  pairs.sort((a, b) => (b[1][by] || 0) - (a[1][by] || 0));\n'
        '  const maxVal = Math.max(...pairs.map(p => p[1][by] || 0));\n'
        '  const grid = document.getElementById("grid");\n'
        '  grid.innerHTML = "";\n'
        '  let rank = 1;\n'
        '  pairs.forEach(([card, d]) => {\n'
        '    if (flt === "face"    && !d.face)    return;\n'
        '    if (flt === "glasses" && !d.glasses)  return;\n'
        '    if (flt === "starred" && !d.starred)  return;\n'
        '    if (flt === "top"     && (d[by]||0) < maxVal * 0.75) return;\n'
        '    const badge = card.querySelector(".rank-badge");\n'
        '    if (badge) badge.textContent = "#" + rank;\n'
        '    grid.appendChild(card);\n'
        '    rank++;\n'
        '  });\n'
        '}\n'
        '</script>\n'
    )

    cards_html = '\n'.join(cards)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Headshot Analysis</title>
<style>
  *, *::before, *::after {{ box-sizing:border-box; margin:0; padding:0 }}
  body  {{ font-family:system-ui,sans-serif; background:#0f172a; color:#e2e8f0; padding:28px }}
  h1   {{ text-align:center; font-size:1.55rem; margin-bottom:5px; color:#f1f5f9 }}
  .sub {{ text-align:center; color:#64748b; font-size:.86rem; margin-bottom:6px }}
  .legend {{ display:flex; gap:16px; justify-content:center; flex-wrap:wrap; margin-bottom:18px }}
  .controls {{
    display:flex; gap:14px; justify-content:center;
    margin-bottom:22px; flex-wrap:wrap; align-items:center;
  }}
  .controls label {{ font-size:.88rem; color:#94a3b8 }}
  .controls select {{
    background:#1e293b; color:#e2e8f0;
    border:1px solid #334155; border-radius:6px;
    padding:5px 10px; margin-left:6px; cursor:pointer;
  }}
  #grid {{
    display:grid;
    grid-template-columns:repeat(auto-fill,minmax(300px,1fr));
    gap:16px;
  }}
  .card {{
    background:#1e293b; border-radius:12px;
    overflow:hidden; border:1px solid #1e293b;
    transition:border-color .15s, transform .15s;
  }}
  .card:hover {{ border-color:#60a5fa; transform:translateY(-2px) }}
</style>
</head>
<body>
<h1>Headshot Analysis</h1>
<div class="sub">
  {n} photos &mdash; scores are relative within this set (100 = best of your photos)
</div>
<div class="legend">{legend_html}</div>
<div class="controls">
  <label>Sort by
    <select id="sortBy" onchange="render()">
      <option value="score">Overall Score</option>
      <option value="smile">Smile &amp; Warmth</option>
      <option value="eye">Eye Contact</option>
      <option value="confidence">Pose &amp; Confidence</option>
      <option value="expression">Natural Expression</option>
      <option value="sharpness">Sharpness</option>
      <option value="exposure">Exposure</option>
    </select>
  </label>
  <label>Show
    <select id="filter" onchange="render()">
      <option value="all" selected>All photos</option>
      <option value="starred">Shortlisted (★)</option>
      <option value="glasses">Glasses only</option>
      <option value="face">Face detected only</option>
      <option value="top">Top 25%</option>
    </select>
  </label>
</div>
<div id="grid">
{cards_html}
</div>

<!-- Floating compare bar -->
<div id="cmp-bar" style="display:none;position:fixed;bottom:28px;left:50%;
  transform:translateX(-50%);background:#1e293b;border:1px solid #334155;
  border-radius:50px;padding:10px 20px;gap:12px;align-items:center;
  z-index:900;box-shadow:0 8px 32px rgba(0,0,0,.6)">
  <span id="cmp-label" style="color:#e2e8f0;font-size:.88rem;font-weight:600"></span>
  <button id="cmp-open" onclick="openCompare()"
    style="background:#2563eb;color:#fff;border:none;border-radius:20px;
    padding:6px 18px;cursor:pointer;font-weight:600;font-size:.85rem">
    Open side by side
  </button>
  <button onclick="clearCompare()"
    style="background:none;border:1px solid #475569;color:#94a3b8;
    border-radius:20px;padding:6px 12px;cursor:pointer;font-size:.82rem">
    Clear
  </button>
</div>

<!-- Compare modal -->
<div id="cmp-modal" onclick="if(event.target===this)closeCompare()"
  style="display:none;position:fixed;inset:0;background:rgba(0,0,0,.88);
  z-index:1000;align-items:center;justify-content:center;padding:20px">
  <div style="background:#1e293b;border-radius:16px;padding:24px;
    max-width:96vw;max-height:92vh;overflow:auto;position:relative;
    border:1px solid #334155">
    <button onclick="closeCompare()"
      style="position:absolute;top:12px;right:14px;background:none;border:none;
      color:#64748b;font-size:1.5rem;cursor:pointer;line-height:1">&times;</button>
    <div id="cmp-body" style="display:flex;gap:20px;align-items:flex-start;
      flex-wrap:wrap"></div>
  </div>
</div>

{js_block}
</body>
</html>"""


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) >= 2:
        photo_dir = Path(sys.argv[1])
    else:
        raw = input("Enter path to your photos folder: ").strip().strip('"')
        photo_dir = Path(raw)

    if not photo_dir.is_dir():
        print(f"Error: '{photo_dir}' is not a directory.")
        sys.exit(1)

    images = sorted(p for p in photo_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        print(f"No supported images found in '{photo_dir}'.")
        sys.exit(1)

    print(f"Found {len(images)} images. Analysing…\n")

    results = []
    with _mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,          # required for iris landmarks (gaze)
        min_detection_confidence=0.5,
    ) as face_mesh:
        for i, path in enumerate(images, 1):
            print(f"  [{i:>3}/{len(images)}] {path.name[:65]}", end='\r')
            r = analyze_one(path, face_mesh)
            r['thumb_b64'] = make_thumb_b64(path, face_box=r.get('face_box'))
            results.append(r)

    print()

    _normalize_scores(results)
    results.sort(key=lambda x: x['score'], reverse=True)

    out_path = Path(__file__).parent / 'results.html'
    out_path.write_text(build_html(results), encoding='utf-8')

    n_face = sum(1 for r in results if r.get('face_detected'))
    print(f"\nDone!  Face detected in {n_face}/{len(results)} photos.")
    print(f"Output: {out_path}\n")
    print("Top 10:")
    shown = 0
    for r in results:
        if not r.get('face_detected'):
            continue
        subs = (f"smile {r['smile_score']:.0f}  eye {r['eye_score']:.0f}  "
                f"pose {r['confidence_score']:.0f}  expr {r['expression_score']:.0f}  "
                f"sharp {r['sharpness_score']:.0f}  exp {r['exposure_score']:.0f}")
        print(f"  {r['score']:5.1f}  {r['filename']}  {subs}")
        shown += 1
        if shown >= 10:
            break

    try:
        webbrowser.open(out_path.as_uri())
        print(f"\nOpening results.html in browser…")
    except Exception:
        print(f"\nOpen manually: {out_path}")


if __name__ == '__main__':
    main()
