"""Full-video perception oracle for Member 3 (every frame is decoded and analysed).

Per video this module produces objective, reproducible measurements:

* Media integrity ......... SHA-256, ffprobe metadata (codec, WxH, FPS, frame count,
                            duration, audio streams) and a full ffmpeg decode pass.
* Frame decode ............ every frame decoded with OpenCV; decoded count checked.
* Student tracking ........ YOLOv8n + ByteTrack (person/backpack/handbag/book) on every
                            frame; the student is the tracked person whose torso is
                            lavender (the prompt's continuity anchor).
* Identity ................ YuNet face detection + SFace embeddings on every frame;
                            the student's face is compared with her face in the
                            reference frame(s).
* Pose / facing ........... MediaPipe Pose Landmarker on the student crop: facing
                            toward/away from camera and body-proportion stability.
* Object persistence ...... per-frame presence of a backpack and a book/notebook
                            attached to the student track; appear/disappear events.
* Temporal ................ SSIM between consecutive frames, PySceneDetect content and
                            adaptive detectors, plus video_checks.temporal_continuity
                            (cuts, crossfade/ghost, freeze, lighting, optical flow).
* Reference adherence ..... NCC between first/last video frames and reference frames.

The module never reads historical verdicts.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from image_checks.oracle import SFACE, SFACE_COSINE_THRESHOLD, YUNET
from video_checks import temporal_continuity as tc

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(__file__).resolve().parent / "models"
YOLO_WEIGHTS = MODEL_DIR / "yolov8n.pt"
POSE_MODEL = MODEL_DIR / "pose_landmarker_lite.task"

COCO_PERSON, COCO_BACKPACK, COCO_HANDBAG, COCO_BOOK = 0, 24, 26, 73
ANALYSIS_W, ANALYSIS_H = 960, 540

# Lavender T-shirt (continuity anchor) in OpenCV HSV.
LAVENDER_LO = (120, 15, 120)
LAVENDER_HI = (165, 130, 255)
STUDENT_MIN_LAVENDER = 0.15

PERCEPTION_THRESHOLDS = {
    "student_min_lavender_frac": STUDENT_MIN_LAVENDER,
    "duplicate_student_min_lavender": 0.18,
    "duplicate_student_min_frames": 3,
    "teleport_jump_frac_of_width": 0.15,
    "approach_camera_growth": 1.25,
    "approach_camera_min_frames": 24,
    "object_gap_min_s": 1.0,
    "object_return_min_s": 0.5,
    "reference_ncc_pass": 0.75,
    "reference_ncc_fail": 0.50,
    "identity_cosine_same": SFACE_COSINE_THRESHOLD,
    "identity_cosine_mismatch": 0.20,
    "identity_min_observations": 4,
    "face_max_yaw_offset": 0.35,
    "ssim_dip_abs": 0.60,
    "ssim_dip_mad_k": 6.0,
    "unexplained_spike_k": 4.0,
    "metadata_duration_tolerance_s": 0.1,
    "metadata_fps_tolerance": 0.05,
}


# ----------------------------------------------------------------------------- media

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for cand in (f"/opt/homebrew/bin/{name}", f"/usr/local/bin/{name}"):
        if os.path.exists(cand):
            return cand
    return None


def ffprobe(path: Path) -> dict:
    exe = _tool("ffprobe")
    if exe is None:
        return {"available": False, "error": "ffprobe not installed"}
    cmd = [exe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return {"available": True, "ok": False, "error": proc.stderr.strip()[:500]}
    data = json.loads(proc.stdout or "{}")
    video = [s for s in data.get("streams", []) if s.get("codec_type") == "video"]
    audio = [s for s in data.get("streams", []) if s.get("codec_type") == "audio"]
    if not video:
        return {"available": True, "ok": False, "error": "no video stream"}
    v = video[0]
    num, den = (v.get("r_frame_rate") or "0/1").split("/")
    fps = float(num) / float(den) if float(den) else 0.0
    return {
        "available": True,
        "ok": True,
        "codec": v.get("codec_name"),
        "width": int(v.get("width", 0)),
        "height": int(v.get("height", 0)),
        "fps": round(fps, 4),
        "nb_frames": int(v.get("nb_frames", 0) or 0),
        "duration_s": round(float(data.get("format", {}).get("duration", 0.0)), 4),
        "bit_rate": int(data.get("format", {}).get("bit_rate", 0) or 0),
        "audio_streams": len(audio),
        "pix_fmt": v.get("pix_fmt"),
    }


def ffmpeg_decode_errors(path: Path) -> dict:
    exe = _tool("ffmpeg")
    if exe is None:
        return {"available": False, "error": "ffmpeg not installed"}
    proc = subprocess.run([exe, "-v", "error", "-i", str(path), "-f", "null", "-"], capture_output=True, text=True)
    errors = [ln for ln in proc.stderr.splitlines() if ln.strip()]
    return {"available": True, "returncode": proc.returncode, "error_lines": errors[:20], "ok": proc.returncode == 0 and not errors}


def check_metadata(probe: dict, decode: dict, decoded_frames: int, expected: dict) -> dict:
    """Compare measured media properties with the documented generation settings."""
    th = PERCEPTION_THRESHOLDS
    checks = {}
    if not probe.get("ok"):
        return {"status": "FAIL", "checks": {"ffprobe": {"pass": False, "detail": probe.get("error")}}}
    checks["codec_readable"] = {"pass": probe["codec"] is not None, "measured": probe["codec"]}
    checks["resolution_1080p"] = {
        "pass": probe["width"] == expected["width"] and probe["height"] == expected["height"],
        "measured": f"{probe['width']}x{probe['height']}", "expected": f"{expected['width']}x{expected['height']}"}
    ratio = probe["width"] / probe["height"] if probe["height"] else 0
    checks["aspect_16_9"] = {"pass": abs(ratio - 16 / 9) < 0.01, "measured": round(ratio, 4)}
    checks["fps_24"] = {"pass": abs(probe["fps"] - expected["fps"]) <= th["metadata_fps_tolerance"], "measured": probe["fps"], "expected": expected["fps"]}
    checks["duration"] = {"pass": abs(probe["duration_s"] - expected["duration_s"]) <= th["metadata_duration_tolerance_s"],
                          "measured": probe["duration_s"], "expected": expected["duration_s"]}
    exp_frames = int(round(expected["duration_s"] * expected["fps"]))
    checks["frame_count"] = {"pass": probe["nb_frames"] == exp_frames and decoded_frames == exp_frames,
                             "container_frames": probe["nb_frames"], "decoded_frames": decoded_frames, "expected": exp_frames}
    checks["audio_disabled"] = {"pass": probe["audio_streams"] == 0, "measured_audio_streams": probe["audio_streams"]}
    checks["ffmpeg_full_decode"] = {"pass": bool(decode.get("ok")), "errors": decode.get("error_lines", decode.get("error"))}
    status = "PASS" if all(c["pass"] for c in checks.values()) else "FAIL"
    return {"status": status, "checks": checks}


def decode_video(path: Path) -> tuple[list[np.ndarray], list[np.ndarray], float]:
    """Decode every frame. Returns (full-resolution frames, 960x540 frames, fps)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"OpenCV cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    full, small = [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        full.append(frame)
        small.append(cv2.resize(frame, (ANALYSIS_W, ANALYSIS_H), interpolation=cv2.INTER_AREA))
    cap.release()
    return full, small, float(fps)


# ----------------------------------------------------------------------------- helpers

def lavender_frac(img_bgr: np.ndarray, box: tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = box
    h = y2 - y1
    roi = img_bgr[max(0, y1 + h // 6): max(0, y1 + h // 2), max(0, x1): max(0, x2)]
    if roi.size == 0:
        return 0.0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    return float(cv2.inRange(hsv, LAVENDER_LO, LAVENDER_HI).mean() / 255.0)


def iou(a, b) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _expand(box, frac, w, h):
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * frac, (y2 - y1) * frac
    return (max(0, x1 - dx), max(0, y1 - dy), min(w, x2 + dx), min(h, y2 + dy))


def _overlaps(obj, person) -> bool:
    return iou(obj, person) > 0 and (min(obj[2], person[2]) - max(obj[0], person[0])) > 0


def ssim_gray(a: np.ndarray, b: np.ndarray) -> float:
    from skimage.metrics import structural_similarity
    return float(structural_similarity(a, b, data_range=255))


@dataclass
class Perceivers:
    yolo: object
    face_detector: object
    face_recognizer: object
    pose: object
    versions: dict = field(default_factory=dict)


def load_perceivers() -> Perceivers:
    missing = [str(p) for p in (YUNET, SFACE, YOLO_WEIGHTS, POSE_MODEL) if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing model files: {missing}")
    from ultralytics import YOLO
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    import scenedetect
    import skimage
    import ultralytics

    yolo = YOLO(str(YOLO_WEIGHTS))
    det = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), 0.8, 0.3, 5000)
    rec = cv2.FaceRecognizerSF.create(str(SFACE), "")
    pose = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(POSE_MODEL)),
                                     running_mode=vision.RunningMode.IMAGE, num_poses=1))
    versions = {
        "opencv": cv2.__version__, "numpy": np.__version__, "ultralytics": ultralytics.__version__,
        "mediapipe": mp.__version__, "scenedetect": scenedetect.__version__, "scikit-image": skimage.__version__,
        "models": {p.name: sha256(p)[:16] for p in (YUNET, SFACE, YOLO_WEIGHTS, POSE_MODEL)},
    }
    return Perceivers(yolo, det, rec, pose, versions)


def _yolo_device() -> str:
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:  # noqa: BLE001
        pass
    return "cpu"


def detect_objects(perc: Perceivers, frame_small: np.ndarray, track: bool) -> list[dict]:
    kwargs = dict(classes=[COCO_PERSON, COCO_BACKPACK, COCO_HANDBAG, COCO_BOOK], conf=0.25, verbose=False,
                  imgsz=640, device=_yolo_device())
    res = perc.yolo.track(frame_small, persist=True, tracker="bytetrack.yaml", **kwargs)[0] if track \
        else perc.yolo(frame_small, **kwargs)[0]
    out = []
    ids = res.boxes.id.cpu().numpy().astype(int).tolist() if res.boxes.id is not None else [None] * len(res.boxes)
    for box, cls, conf, tid in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy(),
                                   res.boxes.conf.cpu().numpy(), ids):
        out.append({"cls": int(cls), "box": tuple(float(v) for v in box), "conf": float(conf), "track_id": tid})
    return out


def find_student(frame_small: np.ndarray, dets: list[dict]) -> tuple[dict | None, list[float]]:
    persons = [d for d in dets if d["cls"] == COCO_PERSON]
    scores = [lavender_frac(frame_small, tuple(int(v) for v in d["box"])) for d in persons]
    for d, s in zip(persons, scores):
        d["lavender"] = round(s, 4)
    if not persons:
        return None, []
    best = int(np.argmax(scores))
    return (persons[best] if scores[best] >= STUDENT_MIN_LAVENDER else None), scores


def student_face_embedding(perc: Perceivers, frame_full: np.ndarray, student_box_small) -> tuple[np.ndarray | None, float]:
    """Embedding of the face that lies in the top part of the student's person box."""
    H, W = frame_full.shape[:2]
    sx, sy = W / ANALYSIS_W, H / ANALYSIS_H
    x1, y1, x2, y2 = student_box_small
    region = (x1 * sx, y1 * sy, x2 * sx, (y1 + 0.4 * (y2 - y1)) * sy)
    perc.face_detector.setInputSize((W, H))
    _, faces = perc.face_detector.detect(frame_full)
    if faces is None:
        return None, 0.0
    best, best_area = None, 0.0
    for f in faces:
        cx, cy = f[0] + f[2] / 2, f[1] + f[3] / 2
        if not (region[0] <= cx <= region[2] and region[1] <= cy <= region[3]):
            continue
        # face must plausibly belong to this body: horizontally central and proportionate in size
        bw = (x2 - x1) * sx
        if not (x1 * sx + 0.2 * bw <= cx <= x2 * sx - 0.2 * bw) or f[2] < 0.12 * bw:
            continue
        # SFace is a frontal-face recogniser: require the nose to sit between the eyes
        rex, lex, nx = f[4], f[6], f[8]
        eye_dist = abs(lex - rex)
        if eye_dist < 1 or abs(nx - (rex + lex) / 2) / eye_dist > PERCEPTION_THRESHOLDS["face_max_yaw_offset"]:
            continue
        if f[2] * f[3] > best_area:
            best, best_area = f, float(f[2] * f[3])
    if best is None or best[2] < 24:
        return None, 0.0
    try:
        emb = perc.face_recognizer.feature(perc.face_recognizer.alignCrop(frame_full, best))
    except cv2.error:
        return None, 0.0
    return emb, float(best[2])


def pose_facing(perc: Perceivers, frame_small: np.ndarray, box) -> dict | None:
    import mediapipe as mp
    x1, y1, x2, y2 = (int(v) for v in _expand(box, 0.1, ANALYSIS_W, ANALYSIS_H))
    crop = frame_small[y1:y2, x1:x2]
    if crop.size == 0 or crop.shape[0] < 40 or crop.shape[1] < 20:
        return None
    res = perc.pose.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))))
    if not res.pose_landmarks:
        return None
    lm = res.pose_landmarks[0]
    nose, ls, rs, lh, rh = lm[0], lm[11], lm[12], lm[23], lm[24]
    toward = (ls.x > rs.x) and (nose.visibility or 0) > 0.5
    shoulder_w = abs(ls.x - rs.x) * crop.shape[1]
    torso_len = abs(((lh.y + rh.y) / 2) - ((ls.y + rs.y) / 2)) * crop.shape[0]
    vis = lambda *ids: min((lm[k].visibility or 0) for k in ids)  # noqa: E731
    return {"facing": "toward_camera" if toward else "away_or_side",
            "shoulder_torso_ratio": round(shoulder_w / torso_len, 3) if torso_len > 1 else None,
            "legs_visible": vis(23, 24, 25, 26) >= 0.6,
            "feet_visible": vis(27, 28) >= 0.6 and y2 < ANALYSIS_H - 3}


def reference_student(perc: Perceivers, ref_path: Path) -> dict:
    img = cv2.imread(str(ref_path))
    if img is None:
        return {"path": str(ref_path), "readable": False}
    small = cv2.resize(img, (ANALYSIS_W, ANALYSIS_H), interpolation=cv2.INTER_AREA)
    dets = detect_objects(perc, small, track=False)
    student, _ = find_student(small, dets)
    emb = None
    if student is not None:
        emb, _ = student_face_embedding(perc, img, student["box"])
    return {"path": str(ref_path.relative_to(ROOT)) if ref_path.is_relative_to(ROOT) else str(ref_path),
            "readable": True, "image": img, "small": small, "student_box": student["box"] if student else None,
            "student_found": student is not None,
            "face_found": emb is not None, "embedding": emb}


# ----------------------------------------------------------------------------- analysis

def _runs(flags: list[bool]) -> list[tuple[int, int]]:
    out, i = [], 0
    while i < len(flags):
        if flags[i]:
            s = i
            while i < len(flags) and flags[i]:
                i += 1
            out.append((s, i - 1))
        else:
            i += 1
    return out


def object_events(present: list[bool | None], fps: float, name: str) -> list[dict]:
    """Appear/disappear events for an object attached to the student (None = student not visible)."""
    th = PERCEPTION_THRESHOLDS
    gap_min, ret_min = int(th["object_gap_min_s"] * fps), int(th["object_return_min_s"] * fps)
    seq = [bool(p) if p is not None else None for p in present]
    events = []
    known = [(i, p) for i, p in enumerate(seq) if p is not None]
    if not known:
        return events
    vals = [p for _, p in known]
    idxs = [i for i, _ in known]
    # absent stretch followed by sustained presence
    for s, e in _runs([not v for v in vals]):
        if e - s + 1 < gap_min:
            continue
        after = vals[e + 1: e + 1 + ret_min]
        before = vals[max(0, s - ret_min): s]
        if len(after) >= ret_min and all(after):
            kind = "appears" if not before or not any(before) else "reappears"
            events.append({"object": name, "event": kind, "t_s": round(idxs[min(e + 1, len(idxs) - 1)] / fps, 3),
                           "absent_from_s": round(idxs[s] / fps, 3), "absent_frames": e - s + 1})
        elif before and all(before) and e == len(vals) - 1:
            events.append({"object": name, "event": "disappears", "t_s": round(idxs[s] / fps, 3),
                           "absent_frames": e - s + 1})
    return events


def analyse_video(perc: Perceivers, case: dict, video_path: Path, ref_dir: Path, expected: dict) -> dict:
    th = PERCEPTION_THRESHOLDS
    t0 = time.time()
    result: dict = {"video_path": str(video_path.relative_to(ROOT)) if video_path.is_relative_to(ROOT) else str(video_path)}
    if not video_path.is_file():
        result.update({"exists": False, "status": "BLOCKED", "reason": f"missing media file: {video_path}"})
        return result
    result["exists"] = True
    result["sha256"] = sha256(video_path)
    result["size_bytes"] = video_path.stat().st_size
    probe = ffprobe(video_path)
    decode = ffmpeg_decode_errors(video_path)
    try:
        full, small, fps = decode_video(video_path)
    except Exception as exc:  # noqa: BLE001
        full, small, fps = [], [], 0.0
        result["decode_error"] = str(exc)
    result["ffprobe"] = probe
    result["ffmpeg_decode"] = decode
    result["decoded_frames"] = len(full)
    result["metadata"] = check_metadata(probe, decode, len(full), expected)
    if len(full) < 2:
        result.update({"status": "FAIL", "reason": "video could not be decoded"})
        return result
    n = len(full)
    result["fps_measured"] = fps

    # references
    refs = {}
    for key in ("first_frame", "last_frame"):
        if case.get(key):
            refs[key] = reference_student(perc, ref_dir / case[key])
    ref_embs = [r["embedding"] for r in refs.values() if r.get("embedding") is not None]
    ref_check = {}
    for key, frame in (("first_frame", small[0]), ("last_frame", small[-1])):
        r = refs.get(key)
        if r is None:
            ref_check[key] = {"applicable": False}
        elif not r["readable"]:
            ref_check[key] = {"applicable": True, "readable": False}
        else:
            ref_check[key] = {"applicable": True, "readable": True, "ncc": round(tc.ncc(frame, r["image"]), 4),
                              "reference_student_found": r["student_found"], "reference_face_found": r["face_found"]}
    result["reference_adherence"] = ref_check

    # per-frame perception (every frame)
    perc.yolo.predictor = None  # reset tracker state between videos
    frames_info = []
    face_sims: list[tuple[int, float]] = []
    student_present, backpack_present, book_present = [], [], []
    student_track_id = None
    for i in range(n):
        dets = detect_objects(perc, small[i], track=True)
        student, lav_scores = find_student(small[i], dets)
        same = [d for d in dets if d["cls"] == COCO_PERSON and student_track_id is not None
                and d["track_id"] == student_track_id]
        if same:
            # keep following the person ByteTrack already identified as the student: her shirt can be
            # hidden when she turns, and background people may wear similar colours
            student = same[0]
        elif student is not None and student["track_id"] is not None:
            student_track_id = student["track_id"]
        info = {"i": i, "persons": sum(d["cls"] == COCO_PERSON for d in dets)}
        if student is None:
            student_present.append(False)
            backpack_present.append(None)
            book_present.append(None)
            frames_info.append(info)
            continue
        student_present.append(True)
        sb = student["box"]
        x1, y1, x2, y2 = sb
        info.update({"student_box": [round(v, 1) for v in sb], "student_track": student["track_id"],
                     "student_cx": round((x1 + x2) / 2 / ANALYSIS_W, 4), "student_h": round((y2 - y1) / ANALYSIS_H, 4),
                     "lavender": student["lavender"]})
        near = _expand(sb, 0.2, ANALYSIS_W, ANALYSIS_H)
        bp = any(d["cls"] in (COCO_BACKPACK, COCO_HANDBAG) and _overlaps(d["box"], near) for d in dets)
        bk = any(d["cls"] == COCO_BOOK and _overlaps(d["box"], _expand(sb, 0.3, ANALYSIS_W, ANALYSIS_H)) for d in dets)
        backpack_present.append(bp)
        book_present.append(bk)
        info["backpack_yolo"], info["book_yolo"] = bp, bk
        # duplicate lavender persons (possible double-image of the student)
        strong = [s for s in lav_scores if s >= th["duplicate_student_min_lavender"] and s >= 0.6 * max(lav_scores)]
        persons = [d for d in dets if d["cls"] == COCO_PERSON and d.get("lavender", 0) in strong]
        info["lavender_persons"] = len([p for p in persons if all(iou(p["box"], q["box"]) < 0.3 for q in persons if q is not p)]) if len(persons) > 1 else len(persons)
        emb, fw = student_face_embedding(perc, full[i], sb)
        info["frontal_face"] = emb is not None
        if student["lavender"] < STUDENT_MIN_LAVENDER:
            emb = None  # identity is only scored on a confirmed student box
        if emb is not None and ref_embs:
            sim = max(float(perc.face_recognizer.match(r, emb, cv2.FaceRecognizerSF_FR_COSINE)) for r in ref_embs)
            face_sims.append((i, sim))
            info["face_sim"] = round(sim, 4)
        if i % 2 == 0:
            pf = pose_facing(perc, small[i], sb)
            if pf:
                info.update(pf)
        frames_info.append(info)
    # facing fusion: "toward_camera" needs MediaPipe pose AND a YuNet frontal face within +/-2 frames
    for k, f in enumerate(frames_info):
        if f.get("facing") == "toward_camera":
            near = frames_info[max(0, k - 2): k + 3]
            if not any(x.get("frontal_face") for x in near):
                f["facing"] = "away_or_side"
                f["facing_note"] = "pose toward camera but no frontal face"

    # identity summary
    sims = np.array([s for _, s in face_sims]) if face_sims else np.array([])
    identity = {
        "reference_faces": len(ref_embs),
        "observations": int(len(sims)),
        "median_similarity": round(float(np.median(sims)), 4) if len(sims) else None,
        "min_similarity": round(float(sims.min()), 4) if len(sims) else None,
        "frac_at_or_above_threshold": round(float((sims >= th["identity_cosine_same"]).mean()), 4) if len(sims) else None,
        "threshold": th["identity_cosine_same"],
        "low_similarity_runs": [],
    }
    if len(sims):
        low = [s < th["identity_cosine_mismatch"] for _, s in face_sims]
        identity["low_similarity_runs"] = [
            {"start_s": round(face_sims[s][0] / fps, 3), "end_s": round(face_sims[e][0] / fps, 3), "observations": e - s + 1}
            for s, e in _runs(low) if e - s + 1 >= 3]

    # appearance / tracking summary
    lav = [f.get("lavender") for f in frames_info if f.get("lavender") is not None]
    present_frac = float(np.mean(student_present))
    teleports = []
    prev = None
    for f in frames_info:
        if "student_cx" in f:
            if prev is not None and f["i"] - prev["i"] == 1 and f.get("student_track") == prev.get("student_track"):
                jump = abs(f["student_cx"] - prev["student_cx"])
                if jump >= th["teleport_jump_frac_of_width"]:
                    teleports.append({"t_s": round(f["i"] / fps, 3), "jump_frac": round(jump, 4)})
            prev = f
    dup_runs = [(s, e) for s, e in _runs([f.get("lavender_persons", 0) >= 2 for f in frames_info])
                if e - s + 1 >= th["duplicate_student_min_frames"]]
    heights = np.array([f.get("student_h", np.nan) for f in frames_info], dtype=float)
    approach = None
    valid = np.where(~np.isnan(heights))[0]
    if len(valid) >= 10:
        h_s = np.array([np.nanmedian(w) if np.any(~np.isnan(w)) else np.nan
                        for w in (heights[max(0, i - 4): i + 5] for i in range(n))])
        base = np.nanmedian(h_s[valid[:6]])
        growth = h_s / base if base > 0 else np.ones(n)
        grow_flags = [bool(g >= th["approach_camera_growth"]) if not np.isnan(g) else False for g in growth]
        runs = [(s, e) for s, e in _runs(grow_flags) if e - s + 1 >= th["approach_camera_min_frames"]]
        facing = [f.get("facing") for f in frames_info if f.get("facing")]
        approach = {
            "baseline_height_frac": round(float(base), 4),
            "max_growth": round(float(np.nanmax(growth)), 4),
            "min_growth": round(float(np.nanmin(growth)), 4),
            "growth_runs": [{"start_s": round(s / fps, 3), "end_s": round(e / fps, 3)} for s, e in runs],
            "facing_toward_camera_frac": round(facing.count("toward_camera") / len(facing), 4) if facing else None,
        }
        if runs:
            s, e = runs[0]
            fac = [frames_info[i].get("facing") for i in range(s, e + 1) if frames_info[i].get("facing")]
            approach["facing_toward_camera_during_growth"] = round(fac.count("toward_camera") / len(fac), 4) if fac else None
    ratios = [f["shoulder_torso_ratio"] for f in frames_info if f.get("shoulder_torso_ratio")]
    pose_summary = {
        "frames_with_pose": len(ratios),
        "shoulder_torso_ratio_median": round(float(np.median(ratios)), 3) if ratios else None,
        "shoulder_torso_ratio_iqr": round(float(np.percentile(ratios, 75) - np.percentile(ratios, 25)), 3) if ratios else None,
    }
    objects = {
        "backpack_present_frac": round(float(np.mean([p for p in backpack_present if p is not None])), 4) if any(p is not None for p in backpack_present) else None,
        "book_present_frac": round(float(np.mean([p for p in book_present if p is not None])), 4) if any(p is not None for p in book_present) else None,
        "events": object_events(backpack_present, fps, "backpack") + object_events(book_present, fps, "book/notebook"),
    }
    result["student_tracking"] = {
        "present_frac": round(present_frac, 4),
        "lavender_median": round(float(np.median(lav)), 4) if lav else None,
        "track_ids": sorted({f.get("student_track") for f in frames_info if f.get("student_track") is not None}),
        "teleports": teleports,
        "duplicate_student_runs": [{"start_s": round(s / fps, 3), "end_s": round(e / fps, 3), "frames": e - s + 1} for s, e in dup_runs],
        "approach": approach,
    }
    result["identity"] = identity
    result["pose"] = pose_summary
    result["objects"] = objects

    # temporal (SSIM, PySceneDetect, custom detectors)
    grays = [tc.to_analysis_gray(f) for f in small]
    ssim_series = [1.0] + [ssim_gray(grays[i - 1].astype(np.uint8), grays[i].astype(np.uint8)) for i in range(1, n)]
    s_arr = np.array(ssim_series[1:])
    med = float(np.median(s_arr))
    mad = float(np.median(np.abs(s_arr - med))) or 1e-3
    dips = [{"t_s": round((i + 1) / fps, 3), "ssim": round(float(v), 4)} for i, v in enumerate(s_arr)
            if v < th["ssim_dip_abs"] and v < med - th["ssim_dip_mad_k"] * mad]
    temporal = tc.analyse_temporal(small, fps)
    temporal["ssim"] = {"median": round(med, 4), "min": round(float(s_arr.min()), 4), "dips": dips,
                        "series": [round(x, 4) for x in ssim_series[:: max(1, int(fps // 4))]],
                        "_full": [round(x, 4) for x in ssim_series]}
    temporal["pyscenedetect"] = pyscenedetect_cuts(video_path)
    un = temporal["optical_flow"]
    temporal["unexplained_spike"] = un["max_unexplained_change"] > th["unexplained_spike_k"] * max(un["median_unexplained_change"], 0.5)
    result["temporal"] = temporal
    result["frames"] = frames_info
    result["fps"] = fps
    result["n_frames"] = n
    result["timings_s"] = {"perception": round(time.time() - t0, 2)}
    result["_frames_small"] = small  # in-memory only, removed before serialisation
    return result


def pyscenedetect_cuts(path: Path) -> dict:
    from scenedetect import AdaptiveDetector, ContentDetector, detect
    content = detect(str(path), ContentDetector())
    adaptive = detect(str(path), AdaptiveDetector())
    fmt = lambda scenes: [round(s[0].get_seconds(), 3) for s in scenes[1:]]  # noqa: E731
    return {"content_detector_cuts_s": fmt(content), "adaptive_detector_cuts_s": fmt(adaptive)}


def suspicious_windows(res: dict, max_windows: int = 4, half_s: float = 0.5) -> list[dict]:
    """Times that deserve dense (every-frame) inspection."""
    if "temporal" not in res:
        return []
    fps, dur = res["fps"], res["n_frames"] / res["fps"]
    t = res["temporal"]
    cands: list[tuple[float, float, str]] = []
    for e in t["crossfade_events"]:
        cands.append(((e["start_s"] + e["end_s"]) / 2, 3.0, "blend-like frames"))
    for e in t["hard_cuts"]:
        cands.append((e["end_s"], 3.0, "large frame change"))
    for c in t["pyscenedetect"]["content_detector_cuts_s"] + t["pyscenedetect"]["adaptive_detector_cuts_s"]:
        cands.append((c, 2.5, "scene-detector boundary"))
    for d in t["ssim"]["dips"]:
        cands.append((d["t_s"], 2.0, "SSIM dip"))
    if t.get("unexplained_spike"):
        cands.append((t["optical_flow"]["max_unexplained_t_s"], 1.5, "optical-flow residual spike"))
    for tp in res["student_tracking"]["teleports"]:
        cands.append((tp["t_s"], 2.0, "student position jump"))
    for d in res["student_tracking"]["duplicate_student_runs"]:
        cands.append(((d["start_s"] + d["end_s"]) / 2, 2.0, "two lavender-shirt persons"))
    for ev in res["objects"].get("fused_events", res["objects"]["events"]):
        cands.append((ev["t_s"], 1.5, f"{ev['object']} {ev['event']}"))
    for r in res["identity"]["low_similarity_runs"]:
        cands.append(((r["start_s"] + r["end_s"]) / 2, 1.5, "face similarity drop"))
    cands.sort(key=lambda c: -c[1])
    windows: list[dict] = []
    for center, score, why in cands:
        s, e = max(0.0, center - half_s), min(dur, center + half_s)
        merged = False
        for w in windows:
            if s <= w["end_s"] and e >= w["start_s"]:
                w["start_s"], w["end_s"] = min(w["start_s"], s), max(w["end_s"], e)
                w["reasons"].append(why)
                w["score"] += score
                merged = True
                break
        if not merged and len(windows) < max_windows:
            windows.append({"start_s": round(s, 3), "end_s": round(e, 3), "score": score, "reasons": [why]})
    for w in windows:
        w["start_frame"], w["end_frame"] = int(w["start_s"] * fps), min(res["n_frames"] - 1, int(w["end_s"] * fps))
        w["reasons"] = sorted(set(w["reasons"]))
    return sorted(windows, key=lambda w: w["start_s"])
